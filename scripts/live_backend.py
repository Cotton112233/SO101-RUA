"""SO-101 live skills. All servo and wrist operations run on the server's hardware worker."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from trajectory import JointExecutor, MotionInterrupted, MotionStopped, check_stop, jaw_ramp
import threading
import time
from typing import Any

import numpy as np

import aim_wrist as high
import locate as loc
import tool_geometry as tcp_geometry
import pose_planner as pp
from check_joints import Monitor, NAMES

BODY = NAMES[:5]
from motion_observer import MotionObserver
from scene_manager import SceneManager
from scene_state import StereoGrounder
from world_view import WorldFeed
from motion_planning import (
    MOVE_TOL_MM, SWEEP_TOL_MM, VIEW_TOL_MM, HIGH_STANDBY_LR5, _workspace_min_z,
    is_park_pose, resolve_delta_pose,
    plan_safe_park_route, plan_safe_tcp_motion,
)


def planning_failure(exc):
    return {"ok": False, "verified": False, "error_code": "UNREACHABLE_TRAJECTORY",
            "retryable": True, "message": str(exc), "result": getattr(exc, "suggestion", {})}


def stopped_result():
    return {"ok": False, "verified": False, "error_code": "STOP_REQUESTED",
            "retryable": False, "message": "已停止发送运动指令，未自动归位"}


class LiveBackendAdapter:
    """Resident live SO-101 hardware adapter (opened ONLY when server starts with `--mode live`).

    WorldFeed owns both fixed cameras. The worker owns the wrist camera and arm.
    """

    def __init__(
        self,
        reg: dict,
        planes: list[dict],
        poses: list[dict],
        *,
        florence_client: StereoGrounder | None = None,
        continuous_standby: bool = True,
        idle_park_timeout_s: float = 25.0,
        auto_park: bool = True,
    ):
        self.mode = "live"
        self.reg = reg
        self.planes = planes
        self.poses = poses
        self.detector = florence_client
        self.static_obstacles = pp.fixed_obstacles()
        self.continuous_standby = bool(continuous_standby)
        self.idle_park_timeout_s = float(idle_park_timeout_s)
        self.auto_park = auto_park
        self._cameras = ExitStack()
        self.world: WorldFeed | None = None
        self.wrist = None
        self.parked = True
        self.torque_enabled = False
        self.last_status_text = ""
        self._active_monitor: Monitor | None = None
        self._standby_active: bool = False
        self._idle_timer: threading.Timer | None = None
        self.submit = None
        self.stop_event = threading.Event()
        self.steer_event: threading.Event | None = None
        self.on_observer_event = None
        self.last_observer_event: dict[str, Any] | None = None

    def tracking(self):
        feed = self.world
        return feed.tracking() if feed else None

    def start_world(self) -> None:
        if self.world is None:
            self.world = self._cameras.enter_context(WorldFeed(self.planes, self.poses))

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _arm_idle_timer(self) -> None:
        self._cancel_idle_timer()
        if self.auto_park and not self.stop_event.is_set() and self._standby_active and self.submit is not None and self.idle_park_timeout_s > 0:
            def park_if_idle():
                if self._idle_timer is timer and not self.stop_event.is_set():
                    self._park_active_monitor_safe()

            timer = threading.Timer(self.idle_park_timeout_s, self.submit, args=(park_if_idle,))
            timer.daemon = True
            self._idle_timer = timer
            timer.start()

    def _drive_to_park_and_release(
        self,
        m: Monitor,
        *,
        allow_motion: bool = True,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Unified safe park routine: inspect live pose -> plan safe route -> move to PARK -> release torque ONLY at PARK."""
        stop_event = stop_event or self.stop_event
        f = m.sample()
        q_cur = np.array([f["units"][n] for n in BODY], dtype=float)
        jaw = float(np.clip(f["units"]["gripper"], 0.0, pp.MAX_OPEN_PCT))
        at_park = is_park_pose(self.reg, q_cur, allow_sag=not any(f["torque"].values()))
        strategy = "already_at_park"

        if not at_park:
            if not allow_motion:
                any_on = any(f["torque"].values())
                self.torque_enabled = bool(any_on)
                self.parked = False
                return {
                    "ok": False,
                    "verified": False,
                    "error_code": "NOT_AT_PARK",
                    "retryable": False,
                    "message": (
                        f"当前关节 {q_cur.round(1).tolist()} 不在安全停靠位 PARK"
                        f"（力矩={'开启' if any_on else '关闭'}，故障锁定核查模式未自动驱动），请人工核查后再继续"
                    ),
                    "result": {"torque_enabled": bool(any_on), "parked": False, "q_deg": q_cur.round(2).tolist()},
                }

            # Verify servo temperature & operating mode before driving
            if m.meta.get("mismatches") or any(m.read("Operating_Mode").values()):
                any_on = any(f["torque"].values())
                self.torque_enabled = bool(any_on)
                self.parked = False
                return {
                    "ok": False,
                    "verified": False,
                    "error_code": "HARDWARE_ERROR",
                    "retryable": False,
                    "message": "从臂运行模式或参数不符，拒绝驱动归位（未在空中强行卸力）",
                    "result": {"torque_enabled": bool(any_on), "parked": False, "q_deg": q_cur.round(2).tolist()},
                }
            if max(m.read("Present_Temperature").values()) > 55:
                any_on = any(f["torque"].values())
                self.torque_enabled = bool(any_on)
                self.parked = False
                return {
                    "ok": False,
                    "verified": False,
                    "error_code": "HARDWARE_ERROR",
                    "retryable": False,
                    "message": "舵机温度高于 55°C 安全阈值，拒绝驱动归位",
                    "result": {"torque_enabled": bool(any_on), "parked": False, "q_deg": q_cur.round(2).tolist()},
                }

            try:
                plan_info = plan_safe_park_route(self.reg, q_cur)
                route = plan_info["route"]
                strategy = str(plan_info["strategy"])
            except ValueError as exc:
                any_on = any(f["torque"].values())
                self.torque_enabled = bool(any_on)
                self.parked = False
                return {
                    "ok": False,
                    "verified": False,
                    "error_code": "PARK_PLAN_FAILED",
                    "retryable": False,
                    "message": f"无法规划安全归位轨迹（已保持当前力矩状态，未在空中强行卸力）: {exc}",
                    "result": {"torque_enabled": bool(any_on), "parked": False, "q_deg": q_cur.round(2).tolist()},
                }

            if len(route) > 0:
                check_stop(stop_event)
                # Initialize the goal to current ticks before enabling torque.
                if not all(v == 1 for v in f["torque"].values()):
                    raw_now = m.read("Present_Position")
                    check_stop(stop_event)
                    m.bus.sync_write("Goal_Position", {k: raw_now[k] for k in NAMES}, normalize=False)
                    m.bus.enable_torque(num_retry=1)
                    time.sleep(0.08)
                self.torque_enabled = True
                self.parked = False

                def park_samples():
                    for idx, q in enumerate(route):
                        if idx % 6 == 0:
                            units = m.sample()["units"]
                            err = np.max(np.abs(q - [units[n] for n in BODY]))
                            if err > 12.0:
                                raise RuntimeError(f"归位跟随误差过大 {err:.1f}°")
                        yield q, jaw

                JointExecutor(m, stop_event).run(park_samples(), .025)
                time.sleep(0.18)
                f = m.sample()
                q_cur = np.array([f["units"][n] for n in BODY], dtype=float)
                at_park = is_park_pose(self.reg, q_cur)

        if allow_motion:
            check_stop(stop_event)
        if not at_park:
            any_on = any(f["torque"].values())
            self.torque_enabled = bool(any_on)
            self.parked = False
            return {
                "ok": False,
                "verified": False,
                "error_code": "NOT_AT_PARK",
                "retryable": False,
                "message": f"归位轨迹执行后仍未到达停靠位 PARK (q={q_cur.round(1).tolist()})，未执行空中卸力",
                "result": {"torque_enabled": bool(any_on), "parked": False, "q_deg": q_cur.round(2).tolist(), "strategy": strategy},
            }

        # Verified at PARK -> now safe to release torque!
        if any(f["torque"].values()):
            m.bus.disable_torque(num_retry=2)
            time.sleep(0.15)
            f = m.sample()
            q_cur = np.array([f["units"][n] for n in BODY], dtype=float)
        if any(f["torque"].values()):
            self.torque_enabled = True
            self.parked = True
            return {
                "ok": False,
                "verified": False,
                "error_code": "TORQUE_RELEASE_FAILED",
                "retryable": False,
                "message": f"已到达 PARK，但卸力失败：部分舵机仍处于上电状态 {f['torque']}",
                "result": {"torque_enabled": True, "parked": True, "q_deg": q_cur.round(2).tolist(), "strategy": strategy},
            }

        if not is_park_pose(self.reg, q_cur, allow_sag=True):
            self.torque_enabled = self.parked = False
            return {
                "ok": False,
                "verified": False,
                "error_code": "NOT_AT_PARK",
                "message": "卸力后姿态下垂离开 PARK 安全范围，停止后续动作",
                "result": {"torque_enabled": False, "parked": False, "q_deg": q_cur.round(2).tolist(), "strategy": strategy},
            }

        self.torque_enabled = False
        self.parked = True
        return {
            "ok": True,
            "verified": True,
            "error_code": None,
            "retryable": False,
            "message": f"COM8 已通过安全轨迹({strategy})到达停靠位 PARK 并关闭力矩",
            "result": {"torque_enabled": False, "parked": True, "q_deg": q_cur.round(2).tolist(), "strategy": strategy},
        }

    def _park_active_monitor_safe(self) -> dict[str, Any] | None:
        """Smoothly park and release torque if holding an energized continuous standby session."""
        self._cancel_idle_timer()
        if self.stop_event.is_set():
            return None
        m = self._active_monitor
        self._active_monitor = None
        self._standby_active = False
        if m is None:
            return None
        try:
            return self._drive_to_park_and_release(m, allow_motion=True)
        except MotionStopped:
            return stopped_result()
        except Exception as exc:
            # Never falsely claim parked=True / torque_enabled=False when communication failed!
            self.parked = False
            return {
                "ok": False,
                "verified": False,
                "error_code": "HARDWARE_ERROR",
                "retryable": False,
                "message": f"自动停靠通信失败（状态未知，未标记安全停靠）: {exc}",
            }
        finally:
            try:
                m.close()
            except Exception:
                pass

    def _preflight_monitor(self) -> tuple[Monitor, np.ndarray, dict]:
        m = Monitor()
        if m.port != "COM8" or m.cfg != self.reg["cached"]:
            raise ValueError("从臂端口或配置与标定不符")
        m.open()
        try:
            if m.meta["mismatches"] or any(m.read("Operating_Mode").values()):
                raise ValueError("从臂运行模式或参数不符")
            if max(m.read("Present_Temperature").values()) > 55:
                raise ValueError("舵机温度高于 55°C 安全阈值")
            if m.read("Max_Torque_Limit")["gripper"] > 500 or m.read("Protection_Current")["gripper"] > 250:
                raise ValueError("夹爪保护参数不符")
            f = m.sample()
            home = np.array([f["units"][n] for n in BODY], dtype=float)
            if any(f["torque"].values()):
                if is_park_pose(self.reg, home):
                    m.bus.disable_torque(num_retry=2)
                    time.sleep(0.2)
                    f = m.sample()
                    home = np.array([f["units"][n] for n in BODY], dtype=float)
                    if any(f["torque"].values()) or not is_park_pose(self.reg, home, allow_sag=True):
                        raise ValueError("卸力后未确认安全停靠姿态")
                else:
                    raise ValueError(f"初始力矩未关闭且不在停靠位: home={home.round(1).tolist()}")
            if not -4.0 <= f["units"]["gripper"] <= pp.MAX_OPEN_PCT + 0.5:
                raise ValueError(f"初始夹爪开度不符: {f['units']['gripper']:.1f}%")
            return m, home, f
        except Exception:
            m.close()
            raise

    def observe(
        self,
        scene_mgr: SceneManager,
        *,
        vantage: str = "default",
        detect_phrases: list[str] | None = None,
        since: float | None = None,
        prefetched_view=None,
    ) -> dict[str, Any]:
        if prefetched_view is not None:
            view = prefetched_view
        else:
            self.start_world()
            view = self.world.snapshot(since=since)
        return scene_mgr.observe_pair(view.frames, view.stamp, self.detector,
                                      detect_phrases, self.planes, self.poses)

    def _acquire_live_monitor_for_primitive(self) -> tuple[Monitor, np.ndarray, float, bool]:
        """Reuse energized standby monitor or preflight-open COM8 safely for Cartesian/gripper/push primitives."""
        self._cancel_idle_timer()
        if self._standby_active and self._active_monitor is not None:
            try:
                m = self._active_monitor
                if max(m.read("Present_Temperature").values()) > 55:
                    raise ValueError("舵机温度高于 55°C 安全阈值")
                f_cur = m.sample()
                if all(v == 1 for v in f_cur["torque"].values()):
                    q_cur = np.array([f_cur["units"][n] for n in BODY], dtype=float)
                    jaw_cur = float(np.clip(f_cur["units"]["gripper"], 0.0, 36.0))
                    return m, q_cur, jaw_cur, True
                self._park_active_monitor_safe()
            except Exception:
                self._park_active_monitor_safe()
        m, home, f_init = self._preflight_monitor()
        jaw_cur = float(np.clip(f_init["units"]["gripper"], 0.0, 36.0))
        return m, home, jaw_cur, False

    def _keep_live_standby(self, m: Monitor) -> None:
        self._active_monitor = m
        self._standby_active = True
        self.torque_enabled = True
        self.parked = False
        self._arm_idle_timer()

    @contextmanager
    def _primitive(self, stop_event, *, interrupt_event: threading.Event | None = None):
        event = stop_event or self.stop_event
        check_stop(event)
        m, q, jaw, active = self._acquire_live_monitor_for_primitive()
        motion = JointExecutor(m, event, interrupt_event=interrupt_event)

        def start():
            nonlocal active
            check_stop(event)
            if not active:
                raw = m.read("Present_Position")
                check_stop(event)
                m.bus.sync_write("Goal_Position", raw, normalize=False)
                active = True
                m.bus.enable_torque()
                time.sleep(.06)
            self.torque_enabled, self.parked = True, False
            return motion

        try:
            yield q, jaw, start
        finally:
            if active:
                self._keep_live_standby(m)
            else:
                m.close()

    image_source = "live"

    def camera_frames(self):
        if self.world is None:
            self.world = self._cameras.enter_context(WorldFeed(self.planes, self.poses))
        # Wait for a new pair without invoking scene fusion or updating object memory.
        pair = self.world.recent(self.world.recent()[-1].seq)[-1]
        return pair.views  # rectified, unannotated, same intrinsics as desk_geometry

    def capture_wrist(self, scene_mgr, tcp=None, plan=None):
        try:
            if self.wrist is None:
                self.wrist, _ = loc.open_camera("wrist")
                self._cameras.callback(self.wrist.release)
            ok, frame = False, None
            for _ in range(4):
                ok, frame = self.wrist.read()
        except Exception:
            self.wrist = None
            return None
        if not ok or frame is None:
            return None
        if tcp is None:
            pose_tag = "PARKED (not near object)" if self.parked else "STANDBY"
            caption = f"Wrist [{pose_tag}]"
        else:
            caption = f"Wrist @ TCP={tcp.round(1).tolist()} p={plan['pitch_deg']} r={plan['roll_deg']}"
        scene_mgr.update_wrist_frame(frame, caption=caption)
        return scene_mgr.encode_wrist_jpeg_b64(quality=84, max_width=640)

    def _execute_tcp_request(
        self,
        scene_mgr: SceneManager,
        *,
        xyz_mm: list[float] | None = None,
        pitch_deg: float | None = None,
        roll_deg: float = 0.0,
        delta_spec: dict[str, Any] | None = None,
        linear: bool = False,
        avoid_objects: bool = True,
        capture_wrist: bool = False,
        stop_event: threading.Event | None = None,
        steer_event: threading.Event | None = None,
        watch_targets: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if stop_event is not None and stop_event.is_set():
            return {"ok": False, "verified": False, "error_code": "STOP_REQUESTED", "retryable": True, "message": "急停已激活，拒绝执行"}
        if delta_spec is not None:
            # Validate delta magnitudes early before touching hardware or cameras
            resolve_delta_pose(
                self.reg,
                high.PARK,
                delta_spec.get("dxyz_mm"),
                dpitch_deg=float(delta_spec.get("dpitch_deg", 0.0)),
                droll_deg=float(delta_spec.get("droll_deg", 0.0)),
            )
        all_obs = scene_mgr.motion_obstacles()
        obstacles = all_obs if avoid_objects else [ob for ob in all_obs if ob.get("id") == "__lamp_base__"]
        is_delta = delta_spec is not None
        is_sweep = bool(linear and (not is_delta or not avoid_objects))
        delta_resolved: dict[str, Any] | None = None
        eff_steer = steer_event if steer_event is not None else self.steer_event
        observer = MotionObserver(
            self.tracking,
            steer_event=eff_steer,
            on_interrupt=self.on_observer_event,
        )
        if watch_targets:
            observer.set_phase("tcp", watch_targets=watch_targets, active=True)
        elif eff_steer is not None:
            observer.set_phase("tcp", watch_targets={}, active=True)
        try:
            with self._primitive(stop_event, interrupt_event=observer.interrupt_event) as (q, jaw, start):
                req_xyz = xyz_mm
                req_pitch = pitch_deg
                req_roll = roll_deg
                if delta_spec is not None:
                    delta_resolved = resolve_delta_pose(
                        self.reg,
                        q,
                        delta_spec.get("dxyz_mm"),
                        dpitch_deg=float(delta_spec.get("dpitch_deg", 0.0)),
                        droll_deg=float(delta_spec.get("droll_deg", 0.0)),
                    )
                    req_xyz = delta_resolved["target_xyz_mm"]
                    req_pitch = delta_resolved["target_pitch_deg"]
                    req_roll = delta_resolved["target_roll_deg"]
                plan = plan_safe_tcp_motion(
                    self.reg, q, req_xyz, pitch_deg=req_pitch, roll_deg=req_roll, opening_pct=jaw,
                    obstacles=obstacles, linear=linear,
                )
                motion = start()
                observer.start()
                try:
                    motion.follow(plan["route"], jaw, .034 if is_sweep else .028)
                finally:
                    observer.stop()
                time.sleep(.15)
                units = motion.monitor.sample()["units"]
                q_end = np.array([units[n] for n in BODY])
                guard = high.Workspace(self.reg)
                T = guard.X @ guard.arm.forward(q_end + guard.off)
                actual = (T @ np.r_[tcp_geometry.TCP_GF_MM, 1.])[:3]
                err = float(np.linalg.norm(actual - plan["target_xyz_mm"]))
                tolerance = SWEEP_TOL_MM if is_sweep else (VIEW_TOL_MM if capture_wrist else MOVE_TOL_MM)
                arrived = err <= tolerance
                image = self.capture_wrist(scene_mgr, actual, plan) if capture_wrist else None
        except MotionStopped:
            return stopped_result()
        except MotionInterrupted as exc:
            obs_ev = observer.triggered_event or exc.event or {
                "type": "user_steer" if (eff_steer is not None and eff_steer.is_set()) else "observer_interrupt",
                "reason": str(exc),
            }
            self.last_observer_event = obs_ev
            try:
                self.observe(scene_mgr, since=time.monotonic())
            except Exception:
                pass
            is_steer = obs_ev.get("type") == "user_steer"
            return {
                "ok": False,
                "verified": False,
                "error_code": "STEER_INTERRUPTED" if is_steer else "OBSERVER_INTERRUPTED",
                "retryable": True,
                "message": str(obs_ev.get("reason") or "运动被实时监控软中止，已保持力矩并更新场景"),
                "result": {
                    "interrupted": True,
                    "observer_event": obs_ev,
                    "scene": scene_mgr.summary_for_llm(),
                },
            }
        except ValueError as exc:
            return planning_failure(exc)

        extra: dict[str, Any] = {}
        if image:
            extra["wrist_image_b64"] = image
        ok = arrived and (not capture_wrist or bool(image))
        res_payload: dict[str, Any] = {
            "source": self.image_source,
            "target_xyz_mm": plan["target_xyz_mm"], "actual_tcp_mm": actual.round(2).tolist(),
            "motion_verified": arrived, "tolerance_mm": tolerance,
            "target_error_mm": round(err, 2), "pitch_deg": plan["pitch_deg"],
            "roll_deg": plan["roll_deg"], "min_jaw_z_mm": plan["min_jaw_z_mm"],
            "wrist_captured": bool(image), "actual_opening_pct": round(float(units["gripper"]), 2),
            "avoid_objects": bool(avoid_objects),
        }
        if delta_resolved is not None:
            start_tcp = np.asarray(delta_resolved["start_tcp_mm"], dtype=float)
            res_payload.update(
                start_tcp_mm=start_tcp.round(2).tolist(),
                delta_requested_mm=delta_resolved["delta_requested_mm"],
                actual_delta_mm=(actual - start_tcp).round(2).tolist(),
                start_pitch_deg=delta_resolved["start_pitch_deg"],
                start_roll_deg=delta_resolved["start_roll_deg"],
            )
        return {
            "ok": ok, "verified": ok, "retryable": False,
            "error_code": None if ok else ("WRIST_UNAVAILABLE" if arrived else "TCP_TARGET_MISSED"),
            "message": f"末端实测 {actual.round(1).tolist()} mm，目标偏差 {err:.1f} mm（容差 {tolerance:g} mm，p={plan['pitch_deg']}°）"
                       + ("，未取得腕部图像" if capture_wrist and not image else ""),
            "result": res_payload,
            "extra": extra,
        }

    def move_tcp(
        self,
        scene_mgr: SceneManager,
        xyz_mm: list[float] | None = None,
        *,
        pitch_deg: float | None = None,
        roll_deg: float = 0.0,
        linear: bool = False,
        avoid_objects: bool = True,
        capture_wrist: bool = False,
        stop_event: threading.Event | None = None,
        steer_event: threading.Event | None = None,
        watch_targets: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._execute_tcp_request(
            scene_mgr,
            xyz_mm=xyz_mm,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            linear=linear,
            avoid_objects=avoid_objects,
            capture_wrist=capture_wrist,
            stop_event=stop_event,
            steer_event=steer_event,
            watch_targets=watch_targets,
        )

    def move_delta(
        self,
        scene_mgr: SceneManager,
        dxyz_mm: list[float] | None = None,
        *,
        dpitch_deg: float = 0.0,
        droll_deg: float = 0.0,
        linear: bool = True,
        avoid_objects: bool = True,
        capture_wrist: bool = False,
        stop_event: threading.Event | None = None,
        steer_event: threading.Event | None = None,
        watch_targets: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._execute_tcp_request(
            scene_mgr,
            delta_spec={"dxyz_mm": dxyz_mm, "dpitch_deg": dpitch_deg, "droll_deg": droll_deg},
            linear=linear,
            avoid_objects=avoid_objects,
            capture_wrist=capture_wrist,
            stop_event=stop_event,
            steer_event=steer_event,
            watch_targets=watch_targets,
        )

    def set_gripper(
        self,
        scene_mgr: SceneManager,
        opening_pct: float,
        *,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if stop_event is not None and stop_event.is_set():
            return {"ok": False, "verified": False, "error_code": "STOP_REQUESTED", "retryable": True, "message": "急停已激活，拒绝执行"}
        target = float(np.clip(opening_pct, 0., 36.))
        try:
            with self._primitive(stop_event) as (q, jaw, start):
                motion = start()
                motion.run(jaw_ramp(q, jaw, target))
                time.sleep(.15)
                actual = float(motion.monitor.sample()["units"]["gripper"])
        except MotionStopped:
            return stopped_result()
        # Motion completion is observable. Contact and grasp success are model decisions.
        return {
            "ok": True, "verified": True, "retryable": False, "error_code": None,
            "message": f"夹爪指令已执行，目标 {target:.1f}%，实测 {actual:.1f}%。夹持状态待判断。",
            "result": {"target_opening_pct": round(target, 2), "actual_opening_pct": round(actual, 2),
                       "previous_opening_pct": round(jaw, 2), "actual_minus_target_pct": round(actual - target, 2),
                       "grasp_verified": None},
        }

    def preview_pose(self):
        if self._standby_active and self._active_monitor is not None:
            units = self._active_monitor.sample()["units"]
            return np.array([units[n] for n in BODY], float), "encoder"
        return high.PARK.copy(), "assumed_park"

    def recover(self, scene_mgr: SceneManager, reason: str = "") -> dict[str, Any]:
        home_res = self.home()
        if not home_res.get("ok"):
            return {
                "ok": False,
                "verified": False,
                "error_code": home_res.get("error_code") or "RECOVER_FAILED",
                "retryable": False,
                "message": f"实机恢复失败（安全停靠/卸力校验未通过）: {home_res.get('message')}",
                "result": {"home": home_res},
            }
        try:
            obs_res = self.observe(scene_mgr, vantage="default")
        except Exception as exc:
            return {
                "ok": False,
                "verified": False,
                "error_code": "OBSERVE_FAILED",
                "retryable": True,
                "message": f"实机已停靠卸力，但重扫场景失败: {exc}",
                "result": {"home": home_res},
            }
        return {
            "ok": True,
            "verified": True,
            "error_code": None,
            "retryable": False,
            "message": f"实机已确认停靠卸力并重扫场景: {reason}",
            "result": {"home": home_res, "observe": obs_res},
        }

    def home(self, *, allow_motion: bool = True) -> dict[str, Any]:
        """Inspect live pose -> plan safe trajectory to PARK -> drive smoothly -> release torque ONLY once verified at PARK."""
        # If holding an active continuous standby connection, park directly over that live monitor!
        if self._standby_active or self._active_monitor is not None:
            self._cancel_idle_timer()
            m_active = self._active_monitor
            self._active_monitor = None
            self._standby_active = False
            if m_active is not None:
                try:
                    return self._drive_to_park_and_release(m_active, allow_motion=allow_motion)
                except MotionStopped:
                    return stopped_result()
                except Exception as exc:
                    self.parked = False
                    return {
                        "ok": False,
                        "verified": False,
                        "error_code": "HARDWARE_ERROR",
                        "retryable": False,
                        "message": f"热待机归位/卸力失败: {exc}",
                    }
                finally:
                    try:
                        m_active.close()
                    except Exception:
                        pass

        try:
            m = Monitor()
            if m.port != "COM8":
                return {
                    "ok": False,
                    "verified": False,
                    "error_code": "HARDWARE_ERROR",
                    "retryable": False,
                    "message": f"未检测到 COM8 从臂（当前 {m.port}）",
                }
            if m.cfg != self.reg["cached"]:
                return {
                    "ok": False,
                    "verified": False,
                    "error_code": "HARDWARE_ERROR",
                    "retryable": False,
                    "message": "从臂标定配置与当前文件不符，拒绝归位",
                }
            m.open()
            try:
                return self._drive_to_park_and_release(m, allow_motion=allow_motion)
            except MotionStopped:
                return stopped_result()
            finally:
                m.close()
        except Exception as exc:
            self.parked = False
            return {
                "ok": False,
                "verified": False,
                "error_code": "HARDWARE_ERROR",
                "retryable": False,
                "message": f"归位/卸力检查失败: {exc}",
            }

    def close(self) -> None:
        self._cancel_idle_timer()
        if (self.stop_event.is_set() or not self.auto_park) and self._active_monitor is not None:
            self._active_monitor.close()  # Monitor.close leaves torque unchanged.
            self._active_monitor = None
            self._standby_active = False
        else:
            self._park_active_monitor_safe()
        self._cameras.close()
        self.world = self.wrist = None
