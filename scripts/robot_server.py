"""Resident SO-101 Robot Server: standardized decoupled skills, in-memory SceneManager,
single-thread hardware worker, 3-mode recording (`memory` / `debug` / `dataset`),
and unified HTTP/JSON + stdio MCP interfaces.

Design highlights:
- Default mode is `--mode sim` and `--record-mode memory` (ZERO disk writes, ZERO serial access).
- `--mode live` serializes arm and wrist operations. One background reader owns both world cameras.
- Exposes identical OpenAI Function-Calling / MCP tool schemas so local Qwen3.5-9B, Codex,
  and human CLIs share one single standardized control plane.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict, deque
from concurrent.futures import Future
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

import cv2 as cv
import numpy as np


import aim_wrist as high
import experiment_recorder as er
import kinematics as kin
from live_monitor import MONITOR_HTML, encode_monitor_jpeg
from llm_goal_parser import (
    IllegalModelRequestError,
    _scan_forbidden,
)
from scene_manager import SceneManager
from scene_state import (DEFAULT_DINO_URL, Florence2Client,
                         GroundingDinoClient, StereoGrounder)
from check_joints import PROJECT
from live_backend import LiveBackendAdapter
from motion_planning import plan_safe_tcp_motion, resolve_delta_pose


VALID_RECORD_MODES = ("memory", "debug", "dataset")


# ---------------------------------------------------------------------------
# Standardized Tool Schemas (OpenAI Function Calling + MCP compatible)
# ---------------------------------------------------------------------------

import desk_geometry
import locate
from camera_tools import IMAGE_KEYS, IMAGE_TOOL, get_image

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    IMAGE_TOOL,
    *desk_geometry.GEOMETRY.values(),
    {
        "name": "get_robot_state",
        "description": "查询机械臂当前运行模式（sim/live）、是否忙碌、是否持物、力矩状态、场景版本号及录制模式。",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "move_tcp",
        "description": "单步末端移动。给一个绝对 xyz_mm 或相对增量。相对移动基于实测姿态，默认直线。返回实际位置和误差。",
        "parameters": {
            "type": "object",
            "properties": {
                "xyz_mm": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                    "description": "单目标末端坐标 [x_mm, y_mm, z_mm]（X∈[-125,170], Y∈[-135,150], Z∈[12,175]）。",
                },
                "pitch_deg": {
                    "type": "number",
                    "description": "可选：俯仰角（-10..85°；0~20° 为水平前伸推扫，45° 斜推，66~75° 俯视近拍）。",
                },
                "roll_deg": {
                    "type": "number",
                    "description": "可选：末端旋转角（-110..110°，0° 或 90° 可切换夹爪横/竖接触面，默认 0°）。",
                },
                "dxyz_mm": {
                    "type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                    "description": "桌面坐标系内相对当前实测 TCP 的 [dx,dy,dz] 增量，单位 mm。",
                },
                "dpitch_deg": {"type": "number", "description": "相对当前俯仰角的增量，也可单独使用。"},
                "droll_deg": {"type": "number", "description": "相对当前腕部旋转角的增量，也可单独使用。"},
                "linear": {
                    "type": "boolean",
                    "description": "单点运动默认 false，相对运动默认 true。设为 true 时从当前位置直线到目标。",
                },
                "avoid_objects": {
                    "type": "boolean",
                    "description": "可选：是否避让上次动作后已定位目标的估计范围。需要接触时可设 false。保留固定障碍、桌面与关节保护。",
                },
                "capture_wrist": {
                    "type": "boolean",
                    "description": "到位后是否拍摄腕部相机近景图传回视觉检查（默认 false）。",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "set_gripper",
            "description": "设置一次开度，返回目标、实测及两者之差。夹持结果由你结合图像和反馈判断。",
        "parameters": {
            "type": "object",
            "properties": {
                "opening_pct": {
                    "type": "number",
                    "description": "目标开度百分比，0 至 36，0 为闭合。",
                },
            },
            "required": ["opening_pct"],
            "additionalProperties": False,
        },
    },
    {
        "name": "home",
        "description": "读取当前机械臂实时姿态，自动规划安全归位轨迹平滑回到停靠位 PARK，确认到位后再关闭舵机力矩。",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "stop",
        "description": "停止发送运动指令，保持当前力矩状态。归位和卸力由显式 home 请求处理。",
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


# Keep the operator API separate from the five model primitives.
TOOL_PARAMS = {t["name"]: t["parameters"]["properties"] for t in TOOL_DEFINITIONS}
_tcp = TOOL_PARAMS["move_tcp"]
_motion = {k: _tcp[k] for k in ("linear", "avoid_objects", "capture_wrist")}
_query = {"type": "string", "description": "简短英文物体或可见部位描述，双目定位其中心。"}

def _primitive(name, description, properties, required=()):
    return dict(name=name, description=description, parameters=dict(
        type="object", properties=properties, required=list(required), additionalProperties=False))


TOOL_DEFINITIONS = [
    _primitive("ground", "查看现场、末端位姿和图像。提供 query 时返回本次定位的 xyz_mm，不移动。",
               {"query": _query, "raw_camera": {"type": "string", "enum": ["world", "aux", "both", "wrist"]}}),
    _primitive("move_pose", "重新定位 query，移动到实测中心加桌面系偏移量的单个位姿。定位失败时不移动。",
               {"query": _query, "offset_mm": dict(_tcp["dxyz_mm"], description="相对目标的 [dx,dy,dz] 毫米，+Z 向上。"),
                "pitch_deg": _tcp["pitch_deg"], "roll_deg": _tcp["roll_deg"], **_motion},
               ("query", "offset_mm")),
    _primitive("move_delta", "从当前末端位姿平移或旋转一次，默认直线。",
               {**{k: _tcp[k] for k in ("dxyz_mm", "dpitch_deg", "droll_deg")}, **_motion}),
    next(t for t in TOOL_DEFINITIONS if t["name"] == "set_gripper"),
    _primitive("finish", "报告任务结果并结束。success 表示目标已达成，blocked 表示无法继续。",
               {"status": {"type": "string", "enum": ["success", "blocked"]},
                "reason": {"type": "string", "description": "简述完成证据或受阻原因。"}}, ("status", "reason")),
]
MODEL_TOOLS = frozenset(t["name"] for t in TOOL_DEFINITIONS)
TOOL_PARAMS.update({t["name"]: t["parameters"]["properties"] for t in TOOL_DEFINITIONS})
TOOL_NAMES = frozenset(TOOL_PARAMS) | {"recover"}
MOTION_TOOLS = MODEL_TOOLS - {"ground", "finish"}


def get_openai_tools_schema() -> list[dict[str, Any]]:
    """Return OpenAI-compatible `tools` schema array for Qwen3.5-9B function calling."""
    out = []
    for t in TOOL_DEFINITIONS:
        # Normalize union types like ["string", "integer"] to "string" for strictest OpenAI/llama.cpp Jinja templates
        params = json.loads(json.dumps(t["parameters"]))
        for prop in params.get("properties", {}).values():
            if isinstance(prop.get("type"), list):
                prop["type"] = "string"
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": params,
                },
            }
        )
    return out


def get_mcp_tools_schema() -> list[dict[str, Any]]:
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "inputSchema": t["parameters"],
        }
        for t in TOOL_DEFINITIONS
    ]


# ---------------------------------------------------------------------------
# Single-Thread Serialized Hardware Worker
# ---------------------------------------------------------------------------

class HardwareWorker:
    """Executes all hardware/backend mutations serially on one dedicated thread."""

    def __init__(self, name: str = "SO101-HardwareWorker"):
        self._q: queue.Queue[tuple[Any, Future] | None] = queue.Queue()
        self._closed = False
        self._busy = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._busy

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            fn, fut = item
            with self._lock:
                self._busy = True
            try:
                res = fn()
                if not fut.done():
                    fut.set_result(res)
            except BaseException as exc:
                if not fut.done():
                    fut.set_exception(exc)
            finally:
                with self._lock:
                    self._busy = False
                self._q.task_done()

    def submit(self, fn, timeout_s: float | None = 180.0):
        if self._closed:
            raise RuntimeError("HardwareWorker 已关闭")
        fut: Future = Future()
        self._q.put((fn, fut))
        return fut.result(timeout=timeout_s)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._q.put(None)
            self._thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Backend Adapters (Sim + Live)
# ---------------------------------------------------------------------------

class SimBackendAdapter:
    """Simulate motion with optional paired image replay or user-supplied object coordinates."""

    def __init__(
        self,
        reg: dict,
        planes: list[dict],
        poses: list[dict],
        *,
        initial_blocks: dict[str, list[float]] | None = None,
        initial_objects: dict[str, list[float]] | None = None,
        static_obstacles: list[dict] | None = None,
        faults: list[dict] | None = None,
        simulate_overhead_occlusion: bool = True,
        replay_world_bgr: np.ndarray | None = None,
        replay_aux_bgr: np.ndarray | None = None,
        florence_client: StereoGrounder | None = None,
    ):
        self.mode = "sim"
        self.reg = reg
        self.planes = planes
        self.poses = poses
        self.detector = florence_client
        self.replay_world_bgr = None if replay_world_bgr is None else replay_world_bgr.copy()
        self.replay_aux_bgr = None if replay_aux_bgr is None else replay_aux_bgr.copy()
        self.objects = dict(initial_objects if initial_objects is not None else initial_blocks or {})
        self.static_obstacles = list(static_obstacles or [])
        self.parked = True
        self.torque_enabled = False
        self.sim_q_lr5 = high.PARK.copy()
        self.sim_jaw_pct = 2.0
        self.steer_event: threading.Event | None = None
        self.on_observer_event = None
        self.last_observer_event: dict[str, Any] | None = None
        self._observer_sim_tracking_fn = None

    def tracking(self):
        if self._observer_sim_tracking_fn is not None:
            return self._observer_sim_tracking_fn()
        return None  # Simulation has no continuous camera stream unless a tracking feed is injected.

    image_source = "replay"

    def camera_frames(self):
        return self.replay_world_bgr, self.replay_aux_bgr

    def preview_pose(self):
        return self.sim_q_lr5.copy(), "simulation"

    def capture_wrist(self, scene_mgr):
        return None  # No live camera or fresh wrist replay in simulation.

    def observe(
        self,
        scene_mgr: SceneManager,
        *,
        vantage: str = "default",
        detect_phrases: list[str] | None = None,
    ) -> dict[str, Any]:
        return scene_mgr.observe_pair(self.camera_frames(), time.monotonic(), self.detector,
                                      detect_phrases, self.planes, self.poses, simulated=self.objects)

    def recover(self, scene_mgr: SceneManager, reason: str = "") -> dict[str, Any]:
        result = self.home()
        self.observe(scene_mgr)
        return result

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
        if stop_event is not None and stop_event.is_set():
            return {"ok": False, "verified": False, "error_code": "STOP_REQUESTED", "retryable": True, "message": "急停已激活"}
        eff_steer = steer_event if steer_event is not None else self.steer_event
        if eff_steer is not None and eff_steer.is_set():
            return {"ok": False, "verified": False, "error_code": "STEER_INTERRUPTED", "retryable": True, "message": "收到中途用户纠偏指令 (/steer)"}
        all_obs = scene_mgr.motion_obstacles()
        obstacles = all_obs if avoid_objects else [ob for ob in all_obs if ob.get("id") == "__lamp_base__"]
        try:
            plan = plan_safe_tcp_motion(
                self.reg, self.sim_q_lr5, xyz_mm, pitch_deg=pitch_deg, roll_deg=roll_deg,
                opening_pct=self.sim_jaw_pct, obstacles=obstacles, linear=linear,
            )
        except ValueError as exc:
            return {"ok": False, "verified": False, "error_code": "UNREACHABLE_TRAJECTORY", "retryable": True, "message": str(exc)}
        self.sim_q_lr5 = np.asarray(plan["route"][-1], dtype=float).copy()
        self.parked = False
        self.torque_enabled = True
        extra: dict[str, Any] = {}
        wrist_captured = False
        if capture_wrist:
            # Render clean synthetic wrist close-up centered on target XY so multimodal brain can inspect offline too
            canvas = np.full((360, 480, 3), (34, 34, 38), dtype=np.uint8)
            tx, ty, tz = [float(v) for v in plan["target_xyz_mm"]]
            cv.circle(canvas, (240, 180), 4, (0, 240, 220), -1)
            for oid, obj in scene_mgr.state.objects.items():
                if obj.xyz_mm is None:
                    continue
                dx = float(obj.xyz_mm[0]) - tx
                dy = float(obj.xyz_mm[1]) - ty
                if abs(dx) <= 65.0 and abs(dy) <= 50.0:
                    px = int(round(240 + dx * 3.2))
                    py = int(round(180 - dy * 3.2))
                    cv.drawMarker(canvas, (px, py), (210, 190, 90), cv.MARKER_CROSS, 15, 2)
                    cv.putText(canvas, f"{obj.obj_id} z={obj.xyz_mm[2]:.0f}", (max(8, px - 42), max(40, py - 42)), cv.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv.LINE_AA)
            scene_mgr.update_wrist_frame(canvas, caption=f"Sim Wrist @ TCP={plan['target_xyz_mm']} p={plan['pitch_deg']}")
            b64 = scene_mgr.encode_wrist_jpeg_b64(quality=80, max_width=448)
            if b64:
                extra["wrist_image_b64"] = b64
                wrist_captured = True
        res_payload: dict[str, Any] = {
            "source": self.image_source,
            "target_xyz_mm": plan["target_xyz_mm"],
            "actual_tcp_mm": plan["target_xyz_mm"],
            "motion_verified": True,
            "pitch_deg": plan["pitch_deg"],
            "roll_deg": plan["roll_deg"],
            "min_jaw_z_mm": plan["min_jaw_z_mm"],
            "wrist_captured": wrist_captured,
            "actual_opening_pct": self.sim_jaw_pct,
            "avoid_objects": bool(avoid_objects),
        }
        return {
            "ok": True,
            "verified": True,
            "error_code": None,
            "retryable": False,
            "message": f"末端已移至 TCP={plan['target_xyz_mm']} mm (p={plan['pitch_deg']}°, r={plan['roll_deg']}°" + (", 已拍摄腕部近景" if wrist_captured else "") + ")",
            "result": res_payload,
            "extra": extra,
        }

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
        if stop_event is not None and stop_event.is_set():
            return {"ok": False, "verified": False, "error_code": "STOP_REQUESTED", "retryable": True, "message": "急停已激活"}
        try:
            delta_resolved = resolve_delta_pose(
                self.reg,
                self.sim_q_lr5,
                dxyz_mm,
                dpitch_deg=float(0.0 if dpitch_deg is None else dpitch_deg),
                droll_deg=float(0.0 if droll_deg is None else droll_deg),
            )
        except ValueError as exc:
            return {"ok": False, "verified": False, "error_code": "INVALID_ARGS", "retryable": False, "message": str(exc)}
        out = self.move_tcp(
            scene_mgr,
            delta_resolved["target_xyz_mm"],
            pitch_deg=delta_resolved["target_pitch_deg"],
            roll_deg=delta_resolved["target_roll_deg"],
            linear=linear,
            avoid_objects=avoid_objects,
            capture_wrist=capture_wrist,
            stop_event=stop_event,
            steer_event=steer_event,
            watch_targets=watch_targets,
        )
        if isinstance(out.get("result"), dict):
            start_tcp = np.asarray(delta_resolved["start_tcp_mm"], dtype=float)
            actual = np.asarray(out["result"].get("actual_tcp_mm", delta_resolved["target_xyz_mm"]), dtype=float)
            out["result"].update(
                start_tcp_mm=start_tcp.round(2).tolist(),
                delta_requested_mm=delta_resolved["delta_requested_mm"],
                actual_delta_mm=(actual - start_tcp).round(2).tolist(),
                start_pitch_deg=delta_resolved["start_pitch_deg"],
                start_roll_deg=delta_resolved["start_roll_deg"],
            )
        return out

    def set_gripper(
        self,
        scene_mgr: SceneManager,
        opening_pct: float,
        *,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if stop_event is not None and stop_event.is_set():
            return {"ok": False, "verified": False, "error_code": "STOP_REQUESTED", "retryable": True, "message": "急停已激活"}
        target_pct = float(np.clip(opening_pct, 0.0, 36.0))
        previous = self.sim_jaw_pct
        self.sim_jaw_pct = target_pct
        return {
            "ok": True,
            "verified": True,
            "error_code": None,
            "retryable": False,
            "message": f"夹爪已调至 {target_pct:.1f}%",
            "result": {
                "target_opening_pct": round(target_pct, 1),
                "actual_opening_pct": round(target_pct, 1),
                "previous_opening_pct": previous, "actual_minus_target_pct": 0.0,
                "simulated": True, "grasp_verified": None,
            },
        }

    def home(self, *, allow_motion: bool = True) -> dict[str, Any]:
        if not allow_motion and not self.parked:
            return {"ok": False, "verified": False, "error_code": "NOT_AT_PARK", "message": "未在停靠位"}
        self.sim_q_lr5 = high.PARK.copy()
        self.parked = True
        self.torque_enabled = False
        return {"ok": True, "verified": True, "error_code": None, "retryable": False, "message": "机械臂已通过安全轨迹回到停靠位 PARK 并关闭力矩"}

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Resident RobotServer Core (Protocol-Agnostic!)
# ---------------------------------------------------------------------------

class RobotServer:
    """Protocol-agnostic resident robot runtime serving both HTTP/JSON and stdio MCP."""

    def __init__(
        self,
        backend: SimBackendAdapter | LiveBackendAdapter,
        *,
        record_mode: str = "memory",
        debug_dir: Path | None = None,
        dataset_dir: Path | None = None,
        florence_url: str | None = None,
        dino_url: str | None = None,
    ):
        if record_mode not in VALID_RECORD_MODES:
            raise ValueError(f"无效 record_mode={record_mode!r}，仅支持 {VALID_RECORD_MODES}")
        self.backend = backend
        self.reg = backend.reg
        self.planes = backend.planes
        self.poses = backend.poses
        self.scene_mgr = SceneManager(
            static_obstacles=getattr(backend, "static_obstacles", None)
        )
        self.record_mode = record_mode
        self.debug_dir = Path(debug_dir) if debug_dir is not None else (PROJECT / "diagnostics" / "server_debug")
        self.dataset_dir = Path(dataset_dir) if dataset_dir is not None else er.DEFAULT_DATASET_DIR
        self.florence_url = florence_url
        self.detector = getattr(backend, "detector", None)
        self.detector_name = getattr(self.detector, "model_name", None)
        self.worker = HardwareWorker()
        self.stop_event = threading.Event()
        self._stop_seq = 0
        self.steer_event = threading.Event()
        self._pending_steer: str | None = None
        self.last_observer_event: dict[str, Any] | None = None
        self.active_intent: dict[str, Any] | None = None
        self._state_lock = threading.Lock()
        self._cmd_counter = 0
        self.history: deque[dict[str, Any]] = deque(maxlen=120)
        self.last_error: str | None = None
        self.fault_reason: str | None = None
        # Bounded in-memory command-ID idempotency cache (ZERO disk writes!)
        self._idempotency_max: int = 256
        self._idempotency_cache: OrderedDict[str, tuple[str, str, dict[str, Any]]] = OrderedDict()
        self._inflight_cmds: dict[str, tuple[str, str, threading.Event]] = {}
        self.arm = kin.Arm()
        if hasattr(self.backend, "steer_event"):
            self.backend.steer_event = self.steer_event
        if hasattr(self.backend, "on_observer_event"):
            self.backend.on_observer_event = self._on_observer_interrupt
        if isinstance(self.backend, LiveBackendAdapter):
            self.backend.submit = self.worker.submit
            self.backend.stop_event = self.stop_event

    def _on_observer_interrupt(self, event: dict[str, Any]) -> None:
        with self._state_lock:
            self.last_observer_event = dict(event)

    def _next_cmd_id(self, provided: str | None) -> str:
        with self._state_lock:
            self._cmd_counter += 1
            return str(provided) if provided else f"cmd_{self._cmd_counter:04d}"

    def set_record_mode(self, mode: str) -> dict[str, Any]:
        if mode not in VALID_RECORD_MODES:
            raise ValueError(f"无效 record_mode={mode!r}，仅支持 {VALID_RECORD_MODES}")
        with self._state_lock:
            self.record_mode = mode
        return {"record_mode": self.record_mode}

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            rmode = self.record_mode
            lerr = self.last_error
            freason = self.fault_reason
            intent = dict(self.active_intent) if isinstance(self.active_intent, dict) else None
            p_steer = self._pending_steer
            obs_ev = dict(self.last_observer_event) if isinstance(self.last_observer_event, dict) else None
        detector_ok = self.detector is not None and self.detector.health() is not None
        summary = self.scene_mgr.summary_for_llm()
        return {
            "tracking": self.backend.tracking(),
            "mode": self.backend.mode,
            "busy": self.worker.busy,
            "stop_requested": self.stop_event.is_set(),
            "steer_requested": self.steer_event.is_set(),
            "pending_steer": p_steer,
            "last_observer_event": obs_ev,
            "active_intent": intent,
            "fault_locked": freason is not None,
            "fault_reason": freason,
            "parked": bool(getattr(self.backend, "parked", True)),
            "torque_enabled": bool(getattr(self.backend, "torque_enabled", False)),
            "held_object": self.scene_mgr.state.held_object_id,
            "scene_version": self.scene_mgr.scene_version,
            "image_scene_version": self.scene_mgr.latest_image_scene_version,
            "image_is_fresh_camera": self.scene_mgr.has_fresh_camera_frame(),
            "record_mode": rmode,
            "last_error": lerr,
            "detector_model": self.detector_name,
            "detector_available": detector_ok,
            "florence_available": isinstance(self.detector, Florence2Client) and detector_ok,
            "relations": summary.get("relations", {}),
            "scene": summary,
        }

    def request_steer(self, instruction: str) -> dict[str, Any]:
        """Out-of-band Skydive-style mid-task steering: interrupts active plans without leaving stale idle latch."""
        text = str(instruction or "").strip()
        if not text:
            return {"status": "failed", "error_code": "INVALID_ARGS", "message": "纠偏指令不能为空"}
        with self._state_lock:
            is_active = bool(self.worker.busy or self.active_intent is not None)
            if not is_active:
                self._pending_steer = None
                self.steer_event.clear()
                return {
                    "status": "ignored",
                    "steer_requested": False,
                    "instruction": text,
                    "message": "当前机械臂空闲（无运行中计划可纠偏），未挂起残留指令；请直接在对话终端输入任务。",
                }
            self._pending_steer = text
            self.steer_event.set()
        return {
            "status": "success",
            "steer_requested": True,
            "instruction": text,
            "message": f"已接收中途纠偏指令（将在当前安全节点切换重规划）：{text}",
        }

    def consume_pending_steer(self) -> str | None:
        with self._state_lock:
            text = self._pending_steer
            self._pending_steer = None
            self.steer_event.clear()
            return text

    def _build_intent_preview(
        self,
        tool: str,
        args: dict[str, Any],
        *,
        step_index: int | None = None,
        total_steps: int | None = None,
    ) -> dict[str, Any]:
        """Build compact visual intent geometry (from_xy -> to_xy) for the live Co-Pilot monitor overlay."""
        intent: dict[str, Any] = {
            "action": tool,
            "summary": f"{tool}({json.dumps(args, ensure_ascii=False)[:48]})",
            "step_index": step_index,
            "total_steps": total_steps,
        }
        try:
            if tool == "move_tcp" and isinstance(args.get("xyz_mm"), list) and len(args["xyz_mm"]) >= 3:
                intent["to_xy_mm"] = [float(args["xyz_mm"][0]), float(args["xyz_mm"][1])]
                intent["target_z_mm"] = float(args["xyz_mm"][2])
                intent["target_label"] = "WRIST LOOK" if args.get("capture_wrist") else "TCP TARGET"
            elif tool == "move_delta" or (
                tool == "move_tcp" and any(k in args for k in ("dxyz_mm", "dpitch_deg", "droll_deg"))
            ):
                dxyz = args.get("dxyz_mm") or [0.0, 0.0, 0.0]
                if isinstance(dxyz, list) and len(dxyz) >= 2:
                    q_cur, _ = self.backend.preview_pose()
                    from motion_planning import _current_tcp_pose
                    start_tcp, _, _ = _current_tcp_pose(high.Workspace(self.reg), q_cur)
                    intent["from_xy_mm"] = [round(float(start_tcp[0]), 1), round(float(start_tcp[1]), 1)]
                    intent["to_xy_mm"] = [round(float(start_tcp[0]) + float(dxyz[0]), 1), round(float(start_tcp[1]) + float(dxyz[1]), 1)]
                    if len(dxyz) >= 3:
                        intent["target_z_mm"] = round(float(start_tcp[2]) + float(dxyz[2]), 1)
                    intent["target_label"] = f"DELTA {np.round(dxyz, 1).tolist()}"
        except Exception:
            pass
        return intent

    def _maybe_record_event(self, req: dict[str, Any], resp: dict[str, Any]) -> None:
        self.history.append({"request": req, "response": {k: v for k, v in resp.items() if k not in IMAGE_KEYS}})
        mode = self.record_mode
        if mode == "memory":
            return  # Strictly ZERO disk writes!
        if mode == "debug" and resp.get("status") == "success":
            return  # Debug mode persists ONLY on error / failure!

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if mode == "debug":
            folder = self.debug_dir / f"{ts}_{resp.get('tool', 'tool')}_{resp.get('error_code') or resp.get('status')}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "event.json").write_text(
                json.dumps({"request": req, "response": {k: v for k, v in resp.items() if k not in IMAGE_KEYS}}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if self.scene_mgr.scene_version > 0:
                (folder / "som.jpg").write_bytes(self.scene_mgr.encode_som_jpeg())
        elif mode == "dataset":
            self.dataset_dir.mkdir(parents=True, exist_ok=True)
            row = {
                "timestamp": ts,
                "mode": self.backend.mode,
                "tool": resp.get("tool"),
                "status": resp.get("status"),
                "verified": resp.get("verified"),
                "error_code": resp.get("error_code"),
                "scene_version": resp.get("scene_version"),
                "elapsed_s": resp.get("elapsed_s"),
                "args": req.get("args"),
                "result": resp.get("result"),
            }
            with (self.dataset_dir / "server_events.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _latch_fault_if_critical(self, tname: str, out: dict[str, Any]) -> None:
        """Synchronously latch critical fault lock INSIDE HardwareWorker before next queued command can start!"""
        if out.get("ok"):
            return
        err_code = out.get("error_code")
        retryable = bool(out.get("retryable", False))
        msg = str(out.get("message", ""))
        critical_codes = {
            "RELEASE_DETACH_FAILED",
            "HARDWARE_ERROR",
            "TORQUE_RELEASE_FAILED",
            "NOT_AT_PARK",
            "FAULT_LOCKED",
        }
        with self._state_lock:
            self.last_error = f"{tname}: {err_code or 'failed'} - {msg}"
            if err_code in critical_codes:
                if self.fault_reason is None:
                    self.fault_reason = self.last_error
                self.stop_event.set()

    def operator_unlock(self, operator_note: str = "") -> dict[str, Any]:
        """Operator-only explicit unlock after physical inspection (NOT exposed to LLM tools!).

        Verifies hardware safe stop/park via `backend.home()` inside HardwareWorker before
        clearing critical `fault_reason` and `stop_event`.
        """
        t0 = time.monotonic()

        def _do_unlock() -> dict[str, Any]:
            home_res = self.backend.home(allow_motion=False) if self.backend.mode == "live" else self.backend.home()
            if not home_res.get("ok"):
                self._latch_fault_if_critical("home", home_res)
                return {
                    "ok": False,
                    "verified": False,
                    "error_code": home_res.get("error_code") or "UNLOCK_CHECK_FAILED",
                    "message": f"人工解锁拒绝：安全停靠/卸力检查未通过（{home_res.get('message')}）",
                    "result": {"home": home_res},
                }
            with self._state_lock:
                prev_fault = self.fault_reason
                self.fault_reason = None
            self.stop_event.clear()
            return {
                "ok": True,
                "verified": True,
                "error_code": None,
                "message": f"人工已确认解锁（原故障: {prev_fault or 'none'}；备注: {operator_note or 'ok'}）",
                "result": {"cleared_fault": prev_fault, "home": home_res},
            }

        out = self.worker.submit(_do_unlock)
        return {
            "tool": "operator_unlock",
            "status": "success" if out["ok"] else "failed",
            "verified": bool(out["verified"]),
            "error_code": out.get("error_code"),
            "message": out["message"],
            "result": out.get("result"),
            "fault_locked": self.fault_reason is not None,
            "stop_requested": self.stop_event.is_set(),
            "elapsed_s": round(time.monotonic() - t0, 3),
        }

    def _ground(self, query, raw_camera=None):
        """Resolve a single target from the new stereo scan, never from object memory."""
        scan = self.backend.observe(self.scene_mgr, detect_phrases=[query] if query else None)
        if not scan.get("ok"):
            return scan
        scene = self.scene_mgr.summary_for_llm()
        data = dict(mode=self.backend.mode, scene=scene, query=query)
        q, source = self.backend.preview_pose()
        from motion_planning import _current_tcp_pose
        tcp, pitch, roll = _current_tcp_pose(high.Workspace(self.reg), q)
        data.update(tcp_mm=tcp.round(2).tolist(), pitch_deg=round(pitch, 2),
                    roll_deg=round(roll, 2), pose_source=source)
        extra = {"som_image_b64": self.scene_mgr.encode_som_jpeg_b64(max_width=640)}
        if raw_camera:
            image = get_image(self.backend, self.scene_mgr, raw_camera)
            extra.update(image.get("extra") or {})
            data["camera_info"] = image.get("message")
        if query:
            oid = "obj_" + query.lower().replace(" ", "_")
            obj = next((o for o in scene["objects"] if o["obj_id"] == oid), None)
            if not obj or obj["xyz_mm"] is None or oid not in scan.get("detected", []):
                return dict(ok=False, verified=False, error_code="GROUND_FAILED", retryable=True,
                            message=scan.get("detector_error") or f"本次未定位到 {query}，未移动",
                            result=data, extra=extra)
            data.update(obj_id=oid, xyz_mm=obj["xyz_mm"])
        return dict(ok=True, verified=True, message=f"{query} {data['xyz_mm']} mm" if query else "已观察现场",
                    result=data, extra=extra)

    def _post_motion_view(self, out):
        """A missing camera frame must not change the reported outcome of a completed action."""
        self.scene_mgr.invalidate_motion_obstacles()
        try:
            options = {"since": time.monotonic()} if self.backend.mode == "live" else {}
            scan = self.backend.observe(self.scene_mgr, **options)
            if not scan.get("ok"):
                raise ValueError(scan.get("message"))
            out.setdefault("extra", {})["som_image_b64"] = self.scene_mgr.encode_som_jpeg_b64(max_width=640)
        except Exception as exc:
            out.setdefault("extra", {})["observation_error"] = str(exc)

    def execute_tool(self, tool: str, args: dict[str, Any] | None = None, *, cmd_id: str | None = None) -> dict[str, Any]:
        """Execute a standardized tool call with strict sandbox validation, command-ID idempotency,
        worker-serialized fault locking, and uniform JSON response.
        """
        t0 = time.monotonic()
        explicit_id = None if cmd_id is None or not str(cmd_id).strip() else str(cmd_id).strip()
        cid = explicit_id if explicit_id is not None else self._next_cmd_id(None)
        tname = str(tool).strip().lower()
        params = dict(args or {})
        args_sig = json.dumps(params, sort_keys=True, ensure_ascii=False)
        req_record = {"id": cid, "tool": tname, "args": params}

        # 0) In-memory command-ID idempotency check (applies whenever caller provides explicit `id`;
        #    never blocks urgent `stop` calls!)
        inflight_ev: threading.Event | None = None
        if explicit_id is not None and tname != "stop":
            while True:
                wait_ev: threading.Event | None = None
                with self._state_lock:
                    cached = self._idempotency_cache.get(explicit_id)
                    if cached is not None:
                        c_tool, c_sig, c_resp = cached
                        self._idempotency_cache.move_to_end(explicit_id)
                        if c_tool != tname or c_sig != args_sig:
                            return {
                                "id": cid,
                                "tool": tname,
                                "status": "rejected",
                                "verified": False,
                                "error_code": "IDEMPOTENCY_CONFLICT",
                                "retryable": False,
                                "message": f"命令 ID `{explicit_id}` 已被用于不同命令 `{c_tool}`，拒绝冲突重放",
                                "result": None,
                                "scene_version": self.scene_mgr.scene_version,
                                "elapsed_s": round(time.monotonic() - t0, 3),
                            }
                        dup = dict(c_resp)
                        dup["deduplicated"] = True
                        return dup
                    inflight = self._inflight_cmds.get(explicit_id)
                    if inflight is not None:
                        i_tool, i_sig, wait_ev = inflight
                        if i_tool != tname or i_sig != args_sig:
                            return {
                                "id": cid,
                                "tool": tname,
                                "status": "rejected",
                                "verified": False,
                                "error_code": "IDEMPOTENCY_CONFLICT",
                                "retryable": False,
                                "message": f"命令 ID `{explicit_id}` 正在执行不同命令 `{i_tool}`，拒绝冲突重放",
                                "result": None,
                                "scene_version": self.scene_mgr.scene_version,
                                "elapsed_s": round(time.monotonic() - t0, 3),
                            }
                    else:
                        inflight_ev = threading.Event()
                        self._inflight_cmds[explicit_id] = (tname, args_sig, inflight_ev)
                        break
                if wait_ev is not None:
                    wait_ev.wait(timeout=180.0)

        def _finalize_idempotency(resp: dict[str, Any]) -> dict[str, Any]:
            if explicit_id is not None and inflight_ev is not None:
                with self._state_lock:
                    # Cache clean copy without transient large base64 images
                    stored = {k: v for k, v in resp.items() if k not in IMAGE_KEYS}
                    self._idempotency_cache[explicit_id] = (tname, args_sig, stored)
                    self._idempotency_cache.move_to_end(explicit_id)
                    while len(self._idempotency_cache) > self._idempotency_max:
                        self._idempotency_cache.popitem(last=False)
                    self._inflight_cmds.pop(explicit_id, None)
                inflight_ev.set()
            return resp

        def _make_resp(
            *,
            ok: bool,
            verified: bool,
            message: str,
            result: Any = None,
            error_code: str | None = None,
            retryable: bool = False,
            status_override: str | None = None,
            extra: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            status = status_override or ("success" if ok else "failed")
            resp: dict[str, Any] = {
                "id": cid,
                "tool": tname,
                "status": status,
                "verified": bool(verified),
                "error_code": error_code,
                "retryable": bool(retryable),
                "message": message,
                "result": result,
                "scene_version": self.scene_mgr.scene_version,
                "elapsed_s": round(time.monotonic() - t0, 3),
                "deduplicated": False,
            }
            if extra:
                resp.update(extra)
            if not ok:
                with self._state_lock:
                    self.last_error = f"{tname}: {error_code or status} - {message}"
            self._maybe_record_event(req_record, resp)
            return _finalize_idempotency(resp)

        try:
            # 1) Safety sandbox check (strictly blocks joint commands, code injection, safety overrides)
            if tname not in TOOL_NAMES:
                return _make_resp(
                    ok=False, verified=False, status_override="rejected",
                    error_code="ILLEGAL_REQUEST", retryable=False,
                    message=f"未知或禁止的工具 `{tname}`，仅允许 {sorted(TOOL_NAMES)}",
                )
            if tname in MODEL_TOOLS or tname == "move_tcp":
                unsupported = set(params) - TOOL_PARAMS[tname].keys()
                if unsupported:
                    return _make_resp(ok=False, verified=False, error_code="INVALID_ARGS", retryable=True,
                                      message=f"单步原语不支持 {sorted(unsupported)}")
            try:
                _scan_forbidden(params, f"tool.{tname}.args")
            except IllegalModelRequestError as exc:
                return _make_resp(
                    ok=False, verified=False, status_override="rejected",
                    error_code="ILLEGAL_REQUEST", retryable=False,
                    message=str(exc),
                )

            # 2) Out-of-band high-priority tools (never wait behind hardware queue!)
            if tname == "stop":
                with self._state_lock:
                    self._stop_seq += 1
                    self.stop_event.set()
                return _make_resp(ok=True, verified=True, message="已立即触发急停信号（stop_event=True）", result={"stop_requested": True})

            if tname == "finish":
                status, reason = params.get("status"), params.get("reason")
                if status not in ("success", "blocked") or not isinstance(reason, str) or not reason.strip():
                    return _make_resp(ok=False, verified=False, error_code="INVALID_ARGS", retryable=True,
                                      message="finish 需要 status (success/blocked) 和非空 reason")
                return _make_resp(ok=True, verified=False, message=reason, result=params)

            if tname == "get_robot_state":
                return _make_resp(ok=True, verified=True, message="ok", result=self.get_state_snapshot())

            # A queued recovery must not clear a newer stop or unstop a running trajectory.
            stop_seq = self._stop_seq

            # 3) Serialized hardware-worker tools (fault latching happens SYNCHRONOUSLY inside worker!)
            def _run_on_worker() -> dict[str, Any]:
                try:
                    out = _run_worker_body()
                except ValueError as exc:
                    out = {"ok": False, "verified": False, "error_code": "INVALID_ARGS", "retryable": False, "message": str(exc)}
                except Exception as exc:
                    out = {"ok": False, "verified": False, "error_code": "HARDWARE_ERROR", "retryable": False, "message": f"执行异常: {exc}"}
                self._latch_fault_if_critical(tname, out)
                if tname in MOTION_TOOLS and not self.stop_event.is_set() and (
                    out.get("ok") or out.get("error_code") in ("TCP_TARGET_MISSED", "WRIST_UNAVAILABLE")
                ):
                    self._post_motion_view(out)
                return out

            def _run_worker_body() -> dict[str, Any]:
                if tname in ("home", "recover"):
                    with self._state_lock:
                        if stop_seq != self._stop_seq:
                            return {"ok": False, "verified": False, "error_code": "STOP_REQUESTED", "message": "已停止"}
                        if self.fault_reason is None:
                            self.stop_event.clear()
                if tname in desk_geometry.GEOMETRY:
                    result = desk_geometry.convert(tname, params, self.poses)
                    return {"ok": True, "verified": True, "message": "几何换算完成，未更新物体定位", "result": result}
                if tname == "get_image":
                    return get_image(self.backend, self.scene_mgr, params.get("camera"))
                if tname == "ground":
                    return self._ground(str(params.get("query") or "").strip(), params.get("raw_camera"))
                if tname == "recover":
                    with self._state_lock:
                        freason = self.fault_reason
                    if freason is not None:
                        return {
                            "ok": False,
                            "verified": False,
                            "error_code": "OPERATOR_UNLOCK_REQUIRED",
                            "retryable": False,
                            "message": (
                                f"严重故障保护锁定中（{freason}），禁止模型自行调用 recover() 解锁。"
                                f"请人工检查现场并回停靠位后，通过管理员接口 POST /unlock 或 operator_unlock() 显式解锁。"
                            ),
                        }
                    rec_out = self.backend.recover(self.scene_mgr, reason=str(params.get("reason", "")))
                    return rec_out

                if tname == "home":
                    with self._state_lock:
                        freason = self.fault_reason
                    if freason is not None:
                        # Under critical fault lock, NEVER auto-drive arm; only inspect park/torque state!
                        home_out = self.backend.home(allow_motion=False)
                        return {
                            "ok": False,
                            "verified": False,
                            "error_code": "OPERATOR_UNLOCK_REQUIRED",
                            "retryable": False,
                            "message": (
                                f"严重故障保护锁定中（{freason}），已执行停靠/卸力核查（{home_out.get('message')}），"
                                f"但禁止模型自行解锁，请人工核查后调用 POST /unlock。"
                            ),
                            "result": {"home": home_out, "fault_locked": True},
                        }
                    return self.backend.home()

                # Motion tools require stop_event / fault lock not active
                if self.stop_event.is_set():
                    with self._state_lock:
                        freason = self.fault_reason
                    if freason:
                        return {
                            "ok": False, "verified": False, "error_code": "FAULT_LOCKED", "retryable": False,
                            "message": f"严重故障保护锁定中（{freason}），禁止继续下发运动命令，请人工核查后通过 POST /unlock 解锁",
                        }
                    return {"ok": False, "verified": False, "error_code": "STOP_REQUESTED", "retryable": True, "message": "急停状态激活中，请先调用 recover() 或 home()"}

                if tname in ("move_pose", "move_delta", "move_tcp"):
                    anchor = None
                    if tname == "move_pose":
                        query = str(params.get("query") or "").strip()
                        offset = np.asarray(params.get("offset_mm"), dtype=float)
                        if not query or offset.shape != (3,) or not np.isfinite(offset).all():
                            raise ValueError("move_pose 需要 query 和 offset_mm=[dx,dy,dz]")
                        scan = self._ground(query)
                        if not scan.get("ok"):
                            return scan
                        anchor = scan["result"]["xyz_mm"]
                        target = (np.asarray(anchor) + offset).round(3).tolist()
                        if self.active_intent is not None:
                            self.active_intent.update(to_xy_mm=target[:2], target_z_mm=target[2], target_label=query)
                    else:
                        target = params.get("xyz_mm")
                    relative = any(k in params for k in ("dxyz_mm", "dpitch_deg", "droll_deg"))
                    if relative and any(k in params for k in ("xyz_mm", "pitch_deg", "roll_deg")):
                        raise ValueError("绝对位置和相对增量不能混用")
                    if not relative and target is None:
                        raise ValueError("请给出 xyz_mm 或相对增量")
                    options = dict(
                        avoid_objects=params.get("avoid_objects", True) is not False,
                        capture_wrist=bool(params.get("capture_wrist", False)),
                        stop_event=self.stop_event,
                        steer_event=self.steer_event,
                    )
                    if relative:
                        tcp_out = self.backend.move_delta(
                            self.scene_mgr,
                            params.get("dxyz_mm"),
                            dpitch_deg=float(params.get("dpitch_deg", 0.0) or 0.0),
                            droll_deg=float(params.get("droll_deg", 0.0) or 0.0),
                            linear=params.get("linear", True) is not False,
                            **options,
                        )
                    else:
                        tcp_out = self.backend.move_tcp(
                            self.scene_mgr,
                            target,
                            pitch_deg=params.get("pitch_deg"),
                            roll_deg=float(params.get("roll_deg", 0.0)),
                            linear=bool(params.get("linear", False)),
                            **options,
                        )
                    if anchor is not None:
                        tcp_out["result"] = dict(tcp_out.get("result") or {}, anchor_xyz_mm=anchor, target_xyz_mm=target)
                    if tcp_out.get("error_code") == "STEER_INTERRUPTED" and self.steer_event.is_set():
                        st_txt = self.consume_pending_steer()
                        if st_txt and isinstance(tcp_out.get("result"), dict):
                            tcp_out["result"]["steering_instruction"] = st_txt
                    return tcp_out

                if tname == "set_gripper":
                    if "opening_pct" not in params:
                        return {"ok": False, "verified": False, "error_code": "INVALID_ARGS", "retryable": False, "message": "set_gripper 需提供 opening_pct"}
                    return self.backend.set_gripper(
                        self.scene_mgr,
                        float(params["opening_pct"]),
                        stop_event=self.stop_event,
                    )

                return {"ok": False, "verified": False, "error_code": "INVALID_ARGS", "retryable": False, "message": f"未实现工具 {tname}"}

            own_intent = False
            if (tname in MOTION_TOOLS or tname == "move_tcp") and self.active_intent is None:
                with self._state_lock:
                    if self.active_intent is None:
                        self.active_intent = self._build_intent_preview(tname, params)
                        own_intent = True
            try:
                out = self.worker.submit(_run_on_worker)
            finally:
                if own_intent:
                    with self._state_lock:
                        self.active_intent = None
            return _make_resp(
                ok=bool(out.get("ok")),
                verified=bool(out.get("verified")),
                error_code=out.get("error_code"),
                retryable=bool(out.get("retryable", False)),
                message=str(out.get("message", "")),
                result=out.get("result"),
                extra=out.get("extra"),
            )
        except BaseException:
            # Never leave inflight waiters deadlocked on unexpected base exception
            if explicit_id is not None and inflight_ev is not None:
                with self._state_lock:
                    self._inflight_cmds.pop(explicit_id, None)
                inflight_ev.set()
            raise

    def close(self) -> None:
        if self.worker.busy:
            self.stop_event.set()
        try:
            self.worker.submit(self.backend.close, timeout_s=5.0)
        except Exception:
            pass
        self.worker.close()


# ---------------------------------------------------------------------------
# HTTP/JSON Server (Zero External Dependencies)
# ---------------------------------------------------------------------------

def create_http_server(robot: RobotServer, host: str = "127.0.0.1", port: int = 18100) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return  # Keep stdout clean

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            raw = self.rfile.read(n).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"status": "ok", "mode": robot.backend.mode, "scene_version": robot.scene_mgr.scene_version,
                                      "detector_model": robot.detector_name})
            elif path == "/tools":
                self._send_json(200, {"openai_tools": get_openai_tools_schema(), "mcp_tools": get_mcp_tools_schema()})
            elif path == "/state":
                self._send_json(200, robot.get_state_snapshot())
            elif path == "/tracking":
                self._send_json(200, robot.backend.tracking())
            elif path == "/history":
                self._send_json(200, {"history": list(robot.history)})
            elif path == "/scene/som.jpg":
                qs = parse_qs(urlsplit(self.path).query)
                mw = int(qs["max_width"][0]) if "max_width" in qs and qs["max_width"][0].isdigit() else None
                qual = int(qs["quality"][0]) if "quality" in qs and qs["quality"][0].isdigit() else 82
                data = robot.scene_mgr.encode_som_jpeg(quality=qual, max_width=mw)
                fresh = robot.scene_mgr.has_fresh_camera_frame()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Scene-Version", str(robot.scene_mgr.scene_version))
                self.send_header("X-Image-Scene-Version", str(robot.scene_mgr.scene_version if fresh else robot.scene_mgr.latest_image_scene_version))
                self.send_header("X-Image-Source", "camera" if fresh else "schematic")
                self.end_headers()
                self.wfile.write(data)
            elif path == "/monitor":
                body = MONITOR_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/scene/monitor.jpg":
                qs = parse_qs(urlsplit(self.path).query)
                mw = int(qs["max_width"][0]) if "max_width" in qs and qs["max_width"][0].isdigit() else None
                qual = int(qs["quality"][0]) if "quality" in qs and qs["quality"][0].isdigit() else 80
                with robot._state_lock:
                    intent = dict(robot.active_intent) if isinstance(robot.active_intent, dict) else None
                    p_steer = robot._pending_steer
                data = encode_monitor_jpeg(
                    robot.scene_mgr, intent, pose_world=robot.poses[0] if robot.poses else None,
                    stop_requested=robot.stop_event.is_set(), steer_pending=p_steer,
                    quality=qual, max_width=mw,
                )
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif path == "/scene/wrist.jpg":
                qs = parse_qs(urlsplit(self.path).query)
                mw = int(qs["max_width"][0]) if "max_width" in qs and qs["max_width"][0].isdigit() else 448
                qual = int(qs["quality"][0]) if "quality" in qs and qs["quality"][0].isdigit() else 80
                data = robot.scene_mgr.encode_wrist_jpeg(quality=qual, max_width=mw)
                if data is None:
                    self._send_json(404, {"error": "No wrist image captured yet"})
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            else:
                self._send_json(404, {"error": f"Unknown path {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if path == "/tool":
                tool = body.get("tool") or body.get("name")
                if not tool:
                    self._send_json(400, {"error": "Missing `tool` field"})
                    return
                resp = robot.execute_tool(str(tool), body.get("args") or body.get("arguments") or {}, cmd_id=body.get("id"))
                code = 200 if resp["status"] == "success" else (403 if resp["status"] == "rejected" else 200)
                self._send_json(code, resp)
            elif path == "/stop":
                resp = robot.execute_tool("stop", {}, cmd_id=body.get("id"))
                self._send_json(200, resp)
            elif path == "/steer":
                resp = robot.request_steer(str(body.get("instruction", "")))
                self._send_json(200 if resp["status"] in ("success", "ignored") else 400, resp)
            elif path == "/unlock":
                resp = robot.operator_unlock(operator_note=str(body.get("note", "")))
                self._send_json(200 if resp["status"] == "success" else 409, resp)
            elif path == "/record_mode":
                try:
                    res = robot.set_record_mode(str(body.get("mode", "")))
                    self._send_json(200, res)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
            else:
                self._send_json(404, {"error": f"Unknown path {path}"})

    return ThreadingHTTPServer((host, int(port)), Handler)


# ---------------------------------------------------------------------------
# Lightweight Stdio MCP Bridge (JSON-RPC 2.0 over stdin/stdout)
# ---------------------------------------------------------------------------

def serve_mcp_stdio(robot: RobotServer) -> None:
    """Expose the exact same RobotServer tools over MCP JSON-RPC 2.0 stdio protocol.

    Redirects `sys.stdout` to `sys.stderr` during tool execution so legacy print statements
    from kinematic/planning helpers can never corrupt the JSON-RPC stdio stream.
    """
    real_stdout = sys.stdout
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}

        if method == "notifications/initialized":
            continue
        if method == "ping":
            reply = {"jsonrpc": "2.0", "id": req_id, "result": {}}
        elif method == "initialize":
            reply = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "so101-geograsp-robot-server", "version": "1.0.0"},
                },
            }
        elif method == "tools/list":
            reply = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": get_mcp_tools_schema()}}
        elif method == "tools/call":
            tname = params.get("name", "")
            targs = params.get("arguments") or {}
            sys.stdout = sys.stderr
            try:
                if str(tname) in MODEL_TOOLS:
                    res = robot.execute_tool(str(tname), targs)
                else:
                    res = dict(status="rejected", error_code="ILLEGAL_REQUEST",
                               message="可用工具为 ground、move_pose、move_delta、set_gripper、finish。")
            finally:
                sys.stdout = real_stdout
            som_b64 = res.pop("som_image_b64", None)
            content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}]
            if som_b64:
                content.append({"type": "image", "data": som_b64, "mimeType": "image/jpeg"})
            reply = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": content, "isError": res["status"] != "success"},
            }
        else:
            reply = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        if req_id is not None:
            real_stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            real_stdout.flush()


# ---------------------------------------------------------------------------
# Factory & CLI Entrypoint
# ---------------------------------------------------------------------------

def add_vision_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--astra", action="store_true", help="用 rua.local.json 配置的多模态 Responses API 做双目识别和对话")
    parser.add_argument("--dino-url", default=None,
                        help=f"Grounding DINO 双目物体定位服务（默认 {DEFAULT_DINO_URL}）")
    parser.add_argument("--florence-url", default=None,
                        help="兼容旧版，显式指定时用 Florence-2 检测物体")
    parser.add_argument("--no-detector", action="store_true", help="仅查看画面，禁用物体检测")


def vision_options(args: argparse.Namespace) -> dict:
    if args.no_detector:
        return {"florence_url": None, "dino_url": None}
    if args.astra:
        return {"astra": True}
    opts = {}
    if args.florence_url is not None:
        opts["florence_url"] = args.florence_url or None
    if args.dino_url is not None:
        opts["dino_url"] = args.dino_url or None
        opts.setdefault("florence_url", None)
    return opts


# A caller passing florence_url=None explicitly requested offline geometry in earlier releases.
_DEFAULT_VISION = object()


def build_robot_server(
    *,
    mode: str = "sim",
    record_mode: str = "memory",
    florence_url: str | None | object = _DEFAULT_VISION,
    dino_url: str | None = None,
    astra: bool = False,
    auto_park: bool = True,
    initial_blocks: dict[str, list[float]] | None = None,
    initial_objects: dict[str, list[float]] | None = None,
    static_obstacles: list[dict] | None = None,
    simulate_overhead_occlusion: bool = True,
    replay_world_path: str | None = None,
    replay_aux_path: str | None = None,
    faults: list[dict] | None = None,
) -> RobotServer:
    reg, planes, poses = high.setup()
    if astra:
        florence_url = dino_url = None
    elif florence_url is _DEFAULT_VISION:
        florence_url = None
        if dino_url is None:
            dino_url = DEFAULT_DINO_URL
    detector = None
    if astra:
        from astra import AstraDetector, endpoint
        endpoint()
        detector = AstraDetector()
    elif florence_url:
        detector = Florence2Client(florence_url)
    elif dino_url:
        detector = GroundingDinoClient(dino_url)
    if mode == "live":
        backend: SimBackendAdapter | LiveBackendAdapter = LiveBackendAdapter(
            reg, planes, poses, florence_client=detector, auto_park=auto_park,
        )
        backend.start_world()
    elif mode == "sim":
        wbgr = cv.imread(replay_world_path) if replay_world_path else None
        abgr = cv.imread(replay_aux_path) if replay_aux_path else None
        if (replay_world_path and wbgr is None) or (replay_aux_path and abgr is None):
            raise ValueError("无法读取双目回放图像")
        if wbgr is not None:
            wbgr = locate.undistort_frame(wbgr, planes[0]["intrinsics"])
        if abgr is not None:
            abgr = locate.undistort_frame(abgr, planes[1]["intrinsics"])
        backend = SimBackendAdapter(
            reg, planes, poses,
            initial_blocks=initial_blocks, initial_objects=initial_objects,
            static_obstacles=static_obstacles,
            faults=faults,
            simulate_overhead_occlusion=simulate_overhead_occlusion,
            replay_world_bgr=wbgr,
            replay_aux_bgr=abgr,
            florence_client=detector,
        )
    else:
        raise ValueError(f"不支持的运行模式: {mode}")
    return RobotServer(backend, record_mode=record_mode, florence_url=florence_url, dino_url=dino_url)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sim", "live"), default="sim", help="sim（离线运动学仿真，默认）或 live（实机 COM8+三路相机）")
    parser.add_argument("--record-mode", choices=VALID_RECORD_MODES, default="memory", help="记录模式：memory（默认零落盘）/ debug / dataset")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18100)
    add_vision_arguments(parser)
    parser.add_argument("--no-auto-park", action="store_true", help="实机抓放结束或关闭服务时保持当前位置")
    parser.add_argument("--replay-world", default=None, help="sim 模式下可选挂载的世界相机实拍图（供 SoM/双目检测联调）")
    parser.add_argument("--replay-aux", default=None, help="sim 模式下可选挂载的辅世界相机实拍图")
    parser.add_argument("--mcp-stdio", action="store_true", help="以 MCP JSON-RPC stdio 模式运行（不启 HTTP 端口）")
    args = parser.parse_args()

    robot = build_robot_server(
        mode=args.mode,
        record_mode=args.record_mode,
        **vision_options(args),
        auto_park=not args.no_auto_park,
        replay_world_path=args.replay_world,
        replay_aux_path=args.replay_aux,
    )
    try:
        if args.mcp_stdio:
            serve_mcp_stdio(robot)
        else:
            httpd = create_http_server(robot, host=args.host, port=args.port)
            print(
                f"SO-101 RobotServer READY | mode={args.mode} | detector={robot.detector_name} | record_mode={args.record_mode} | "
                f"http://{args.host}:{args.port} (GET /health /tools /state /tracking /scene/som.jpg | POST /tool /stop)",
                flush=True,
            )
            httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        robot.close()


if __name__ == "__main__":
    main()
