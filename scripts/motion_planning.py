"""Pose and path planning shared by the simulated and live backends. No device I/O."""
from __future__ import annotations

from typing import Any
import numpy as np

import aim_wrist as high
import grasp_tolerances as gt
import tool_geometry as tcp_geometry
import pose_planner as pp

HIGH_STANDBY_LR5 = np.array([0.0, -80.0, 90.0, 10.0, 0.0], dtype=float)
# End-point feedback tolerance in mm, independent of IK and collision checks.
MOVE_TOL_MM = 12.0
VIEW_TOL_MM = 20.0
SWEEP_TOL_MM = 25.0
TCP_MARGIN_DEG = 1.0
PUSH_MARGIN_DEG = 1.0
DESK_FLOOR_MM = 1.0
TCP_X_MAX = 150.0
TCP_FREE_X_BOUNDS = (-125.0, 170.0)
TCP_FREE_Y_BOUNDS = (-135.0, 150.0)
TCP_FREE_Z_BOUNDS = (12.0, 175.0)


class ShorterPush(ValueError):
    """A candidate only. The caller decides whether a shorter move fits the goal."""
    def __init__(self, end, target, distance, reason: str | None = None):
        self.suggestion = {"suggested_target_xy_mm": target.round(2).tolist(),
                           "suggested_distance_mm": round(float(distance), 2)}
        prefix = reason or f"末端终点 {end.round(1).tolist()} 超出轨迹范围"
        super().__init__(f"{prefix}。同方向 {distance:.1f} mm 预检通过，尚未执行。")


PARK_TOL_DEG = np.array([15.0, 18.0, 12.0, 28.0, 15.0], dtype=float)


def _subdivide_joint_path(route: np.ndarray, max_step_deg: float = 1.1) -> np.ndarray:
    """Ensure every consecutive joint step stays smooth (<= max_step_deg per tick)."""
    arr = np.asarray(route, dtype=float)
    if len(arr) <= 1:
        return arr.copy()
    out = [arr[0]]
    for nxt in arr[1:]:
        diff = float(np.max(np.abs(nxt - out[-1])))
        if diff > max_step_deg:
            n = int(np.ceil(diff / max_step_deg))
            for k in range(1, n + 1):
                out.append(out[-1] + (nxt - out[-1]) * (k / n))
        else:
            out.append(nxt)
    return np.asarray(out, dtype=float)


def _workspace_min_z(guard: high.Workspace, q_lr5: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    chain = guard.X @ guard.arm.chain(q_lr5 + guard.off)
    T = chain[-1]
    pts = np.array([[0, 0, 0], [7, 0, -6], [7, 0, 10], [-32, 0, -10]], dtype=float) @ T[:3, :3].T + T[:3, 3]
    return float(pts[:, 2].min()), T, chain


def is_park_pose(reg: dict, q_lr5: np.ndarray, *, allow_sag: bool = False) -> bool:
    """Check the high PARK envelope. Only a de-energized arm may use sag allowances."""
    if not np.all(np.abs(q_lr5 - high.PARK) <= PARK_TOL_DEG):
        return False
    try:
        high.Workspace(reg).check(q_lr5, measured=allow_sag)
    except ValueError:
        return False
    return True


def plan_safe_park_route(reg: dict, q_cur_lr5: np.ndarray) -> dict[str, Any]:
    """Read current joint pose -> analyze 3D end-effector position -> plan collision-safe route to PARK.

    Works uniformly from ANY safe pose:
      1) Already near PARK -> no motion needed.
      2) High pose (including gravity-sagged hover z >= 62 mm) -> standard `Workspace.preflight(..., allow_high_start=True)`.
      3) Low pose (e.g. near desk z < 62 mm) -> first lift vertically (IK) or monotonically in joint space
         to a verified high clearance pose (z >= 84 mm), then follow standard `preflight` to PARK.
    """
    q_cur = np.asarray(q_cur_lr5, dtype=float).ravel()
    if q_cur.shape != (5,) or not np.isfinite(q_cur).all():
        raise ValueError(f"当前关节读数无效: {q_cur}")
    if is_park_pose(reg, q_cur):
        return {"strategy": "already_at_park", "route": np.empty((0, 5), dtype=float)}

    guard = high.Workspace(reg)
    lo_lr = guard.limits[0] - guard.off
    hi_lr = guard.limits[1] - guard.off
    if np.any(q_cur < lo_lr - 0.8) or np.any(q_cur > hi_lr + 0.8):
        raise ValueError(f"当前关节超出安全限位，拒绝自动归位: {q_cur.round(1).tolist()}")
    q_start = np.clip(q_cur, lo_lr + 0.02, hi_lr - 0.02)
    z_cur, T_cur, _ = _workspace_min_z(guard, q_start)

    # Case 1: Already in validated high airspace (including gravity-sagged hover >= 62 mm)
    try:
        floor, route = guard.preflight(q_cur, high.PARK, allow_high_start=True)
        return {
            "strategy": "high_direct",
            "start_z_mm": round(z_cur, 1),
            "min_z_mm": round(float(floor), 1),
            "route": _subdivide_joint_path(route),
        }
    except ValueError:
        pass

    # Case 2: Currently in lower airspace -> lift safely above obstacles first, then transit to PARK
    if z_cur < -5.0 or not (-105.0 <= float(T_cur[0, 3]) <= 165.0 and -125.0 <= float(T_cur[1, 3]) <= 125.0):
        raise ValueError(
            f"当前末端位姿异常 (xyz={T_cur[:3, 3].round(1).tolist()}, z_min={z_cur:.1f}mm)，拒绝盲目驱动归位"
        )

    # 2a) Primary: pure vertical IK lift along +Z_desk at current XY preserving current attitude
    R = T_cur[:3, :3]
    vx, vy, vz = R[:, 0], R[:, 1], R[:, 2]
    cur_pitch = float(np.rad2deg(np.arcsin(np.clip(-vx[2], -1.0, 1.0))))
    cur_roll = float(np.rad2deg(np.arctan2(vy[2], vz[2])))
    limits_m = (guard.limits[0] + 0.5, guard.limits[1] - 0.5)
    z_goal_ref = max(115.0, float(T_cur[2, 3]) + 65.0)
    n_lift = max(8, int(np.ceil((z_goal_ref - float(T_cur[2, 3])) / 2.0)))
    q_prev_m = q_start + guard.off
    ik_lift = [q_start.copy()]
    q_high_ik: np.ndarray | None = None
    for k in range(1, n_lift + 1):
        s = k / float(n_lift)
        z_k = float(T_cur[2, 3]) + s * (z_goal_ref - float(T_cur[2, 3]))
        p_k = cur_pitch + s * (min(cur_pitch, 66.0) - cur_pitch)
        r_k = cur_roll * (1.0 - s)
        sol = guard.arm.solve_ik_desk(
            np.array([float(T_cur[0, 3]), float(T_cur[1, 3]), z_k], dtype=float),
            guard.X,
            tcp_in_gf_mm=(0.0, 0.0, 0.0),
            pitch_deg=p_k,
            roll_deg=r_k,
            q_init_model_deg=q_prev_m,
            limits_model_deg=limits_m,
        )
        if not sol.get("ok"):
            ik_lift = []
            break
        q_next_m = np.asarray(sol["q_model_deg"], dtype=float)
        q_next_lr = q_next_m - guard.off
        if float(np.max(np.abs(q_next_lr - ik_lift[-1]))) > 6.0:
            ik_lift = []
            break
        z_next, _, _ = _workspace_min_z(guard, q_next_lr)
        if z_next < z_cur - 2.0:
            ik_lift = []
            break
        ik_lift.append(q_next_lr)
        q_prev_m = q_next_m
        try:
            if guard.check(q_next_lr) >= 84.0:
                q_high_ik = q_next_lr
                break
        except ValueError:
            continue

    if q_high_ik is not None and len(ik_lift) >= 2:
        try:
            floor2, park_route = guard.preflight(q_high_ik, high.PARK, allow_high_start=True)
            full = np.vstack([_subdivide_joint_path(np.asarray(ik_lift)), _subdivide_joint_path(park_route)[1:]])
            return {
                "strategy": "vertical_lift_then_park",
                "start_z_mm": round(z_cur, 1),
                "min_z_mm": round(min(z_cur, float(floor2)), 1),
                "route": full,
            }
        except ValueError:
            pass

    # 2b) Fallback: monotonic upward joint retreat toward HIGH_STANDBY until reaching safe airspace >= 84 mm
    joint_lift = [q_start.copy()]
    q_high_j: np.ndarray | None = None
    z_floor_seen = z_cur
    for s in np.linspace(0.0, 1.0, 81)[1:]:
        qk = q_start + s * (HIGH_STANDBY_LR5 - q_start)
        if np.any(qk < lo_lr + 0.01) or np.any(qk > hi_lr - 0.01):
            joint_lift = []
            break
        zk, _, _ = _workspace_min_z(guard, qk)
        # Strictly forbid dipping below starting height while lifting off desk
        if zk < z_cur - 2.0:
            joint_lift = []
            break
        z_floor_seen = min(z_floor_seen, zk)
        joint_lift.append(qk)
        try:
            if guard.check(qk) >= 84.0:
                q_high_j = qk
                break
        except ValueError:
            continue

    if q_high_j is not None and len(joint_lift) >= 2:
        floor2, park_route = guard.preflight(q_high_j, high.PARK, allow_high_start=True)
        full = np.vstack([_subdivide_joint_path(np.asarray(joint_lift)), _subdivide_joint_path(park_route)[1:]])
        return {
            "strategy": "monotonic_joint_lift_then_park",
            "start_z_mm": round(z_cur, 1),
            "min_z_mm": round(min(z_floor_seen, float(floor2)), 1),
            "route": full,
        }

    raise ValueError(
        f"无法从当前姿态 (q={q_cur.round(1).tolist()}, z_min={z_cur:.1f}mm) 生成无碰撞安全归位轨迹"
    )


def _solve_cartesian_segment_lr5(
    guard: high.Workspace,
    gripper: pp.GripperModel,
    p_start: np.ndarray,
    p_end: np.ndarray,
    pitch_deg: float,
    roll_deg: float,
    q_seed_model: np.ndarray,
    *,
    pitch_end_deg: float | None = None,
    roll_end_deg: float | None = None,
    opening_pct: float = 2.0,
    step_mm: float = 2.5,
    min_margin_deg: float = TCP_MARGIN_DEG,
    min_jaw_z_mm: float = DESK_FLOOR_MM,
    max_body_step_deg: float = 4.5,
    pos_err_tol_mm: float = 1.4,
    x_bounds: tuple[float, float] = TCP_FREE_X_BOUNDS,
    y_bounds: tuple[float, float] = TCP_FREE_Y_BOUNDS,
) -> tuple[bool, np.ndarray, float, float, str]:
    """Solve a smooth straight-line 3D TCP Cartesian path with desk-clearance & calibrated-stop guards."""
    dist = float(np.linalg.norm(p_end - p_start))
    p_e = float(pitch_deg if pitch_end_deg is None else pitch_end_deg)
    r_e = float(roll_deg if roll_end_deg is None else roll_end_deg)
    ang_span = max(abs(p_e - float(pitch_deg)), abs(r_e - float(roll_deg)))
    n = max(2, int(np.ceil(max(dist / max(0.5, float(step_mm)), ang_span / 3.0))))
    qs_lr: list[np.ndarray] = []
    prev_m = np.asarray(q_seed_model, dtype=float).copy()
    min_m = 999.0
    min_z = 999.0
    for i in range(n + 1):
        s = i / n
        xyz = p_start + s * (p_end - p_start)
        p_cur = float(pitch_deg) + s * (p_e - float(pitch_deg))
        r_cur = float(roll_deg) + s * (r_e - float(roll_deg))
        if not (x_bounds[0] <= xyz[0] <= x_bounds[1] and y_bounds[0] <= xyz[1] <= y_bounds[1] and TCP_FREE_Z_BOUNDS[0] <= xyz[2] <= TCP_FREE_Z_BOUNDS[1]):
            return False, np.empty((0, 5)), 0.0, 0.0, f"超出工作区 {xyz.round(1).tolist()}"
        sol = guard.arm.solve_ik_desk(
            xyz, guard.X, tcp_in_gf_mm=tcp_geometry.TCP_GF_MM, pitch_deg=p_cur, roll_deg=r_cur,
            q_init_model_deg=prev_m, limits_model_deg=guard.limits,
        )
        if not sol["ok"] or float(sol["pos_err_mm"]) > pos_err_tol_mm:
            return False, np.empty((0, 5)), 0.0, 0.0, f"IK不可达(err={sol.get('pos_err_mm', 99):.2f}mm)"
        q_m = np.asarray(sol["q_model_deg"], dtype=float)
        if i > 0 and float(np.max(np.abs(q_m[:4] - prev_m[:4]))) > max_body_step_deg:
            return False, np.empty((0, 5)), 0.0, 0.0, "关节跳变过大"
        margin = float(sol["margin_deg"])
        if margin < min_margin_deg:
            return False, np.empty((0, 5)), margin, min_z, f"关节余量不足({margin:.3f}°<{min_margin_deg:.1f}°)"
        T = guard.X @ guard.arm.forward(q_m)
        jz = float(pp.min_jaw_z_from_transform(T, gripper, opening_pct=opening_pct))
        if jz < min_jaw_z_mm:
            return False, np.empty((0, 5)), margin, jz, f"夹指离桌余量不足({jz:.1f}mm<{min_jaw_z_mm:.1f}mm)"
        min_m = min(min_m, margin)
        min_z = min(min_z, jz)
        qs_lr.append(q_m - guard.off)
        prev_m = q_m
    return True, np.asarray(qs_lr, dtype=float), min_m, min_z, "ok"


def _lift_to_safe_airspace(guard: high.Workspace, q_cur_lr5: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Ensure starting joint pose is safely lifted into high airspace (z >= 75 mm) before horizontal transit."""
    q_cur = np.asarray(q_cur_lr5, dtype=float).ravel()
    z_cur, T_cur, _ = _workspace_min_z(guard, q_cur)
    if z_cur >= 64.0:
        return q_cur, [q_cur]
    tcp_cur, p_cur, r_cur = _current_tcp_pose(guard, q_cur)
    p_cur = float(np.clip(p_cur, -10.0, 85.0))
    r_cur = float(np.clip(r_cur, -110.0, 110.0))
    gripper = pp.GripperModel()
    jz_cur = float(pp.min_jaw_z_from_transform(T_cur, gripper, opening_pct=2.0))
    jz_floor = min(jz_cur - 2.0, DESK_FLOOR_MM)
    lo_lr = guard.limits[0] - guard.off
    hi_lr = guard.limits[1] - guard.off
    # Try vertical Cartesian IK lift first
    q_prev_m = q_cur + guard.off
    lift_pts = [q_cur.copy()]
    for dz in range(4, 96, 4):
        sol = guard.arm.solve_ik_desk(
            tcp_cur + np.array([0.0, 0.0, float(dz)]),
            guard.X, tcp_in_gf_mm=tcp_geometry.TCP_GF_MM, pitch_deg=p_cur, roll_deg=r_cur,
            q_init_model_deg=q_prev_m, limits_model_deg=guard.limits,
        )
        if not sol["ok"] or float(sol["pos_err_mm"]) > 1.2:
            lift_pts = []
            break
        q_next_lr = np.asarray(sol["q_model_deg"], dtype=float) - guard.off
        if float(np.max(np.abs(q_next_lr[:4] - lift_pts[-1][:4]))) > 8.0:
            lift_pts = []
            break
        zn, T_next, _ = _workspace_min_z(guard, q_next_lr)
        jz_next = float(pp.min_jaw_z_from_transform(T_next, gripper, opening_pct=2.0))
        if zn < z_cur - 2.0 or jz_next < jz_floor:
            lift_pts = []
            break
        lift_pts.append(q_next_lr)
        q_prev_m = np.asarray(sol["q_model_deg"], dtype=float)
        if zn >= 84.0:
            return q_next_lr, lift_pts
    # Fallback: monotonic joint blend toward HIGH_STANDBY
    lift_pts = [q_cur.copy()]
    for s in np.linspace(0.0, 1.0, 61)[1:]:
        qk = q_cur + s * (HIGH_STANDBY_LR5 - q_cur)
        if np.any(qk < lo_lr + 0.01) or np.any(qk > hi_lr - 0.01):
            break
        zk, T_k, _ = _workspace_min_z(guard, qk)
        jz_k = float(pp.min_jaw_z_from_transform(T_k, gripper, opening_pct=2.0))
        if zk < z_cur - 2.0 or jz_k < jz_floor:
            break
        lift_pts.append(qk)
        if zk >= 84.0:
            return qk, lift_pts
    raise ValueError(f"无法从低位姿态 z={z_cur:.1f}mm 安全抬升至高位过渡区")


def _check_route(guard, gripper, route, jaw, obstacles, *, min_desk_z_mm: float = DESK_FLOOR_MM):
    q_m = route + guard.off
    lo, hi = guard.limits
    if not np.isfinite(q_m).all() or np.any(q_m < lo - 0.5) or np.any(q_m > hi + 0.5):
        raise ValueError("轨迹超出标定关节物理限位")
    ok, min_z, _, reason = pp._check_swept_clearance(
        q_m, guard.arm, guard.X, gripper,
        opening_pct=jaw, held_cube_mm=None, T_gf_block=None,
        obstacles=obstacles, min_desk_z_mm=min_desk_z_mm,
    )
    if not ok:
        raise ValueError(f"轨迹受阻 {reason}")
    return round(min_z, 2)


def _check_push_corridor(start, end, radius, z_bottom, z_top, obstacles):
    """The pushed object sweeps a disk at its physical Z band [z_bottom, z_top], ignoring lower supports."""
    delta = end - start
    for ob in obstacles:
        ob_bot = float(ob.get("z_bottom_mm", 0.0))
        ob_top = float(ob.get("z_top_mm", 30.0))
        # Ignore obstacles strictly below or above the pushed object's Z slice (e.g. L1/L2 under an L3 block!)
        if ob_bot >= float(z_top) - 2.0 or ob_top <= float(z_bottom) + 2.0:
            continue
        center = np.asarray(ob["xy_mm"][:2], float)
        t = np.clip((center - start) @ delta / (delta @ delta), 0., 1.)
        if np.linalg.norm(center - (start + t * delta)) < radius + ob.get("radius_mm", 21.):
            raise ValueError(f"被推物体路径与 {ob['id']} 相交")


def _current_tcp_pose(guard: high.Workspace, q_cur_lr5: np.ndarray) -> tuple[np.ndarray, float, float]:
    T = guard.X @ guard.arm.forward(np.asarray(q_cur_lr5, dtype=float) + guard.off)
    tcp = (T @ np.r_[tcp_geometry.TCP_GF_MM, 1.0])[:3]
    R = T[:3, :3]
    vx, vy, vz = R[:, 0], R[:, 1], R[:, 2]
    pitch = float(np.degrees(np.arcsin(np.clip(-float(vx[2]), -1.0, 1.0))))
    roll = float(np.degrees(np.arctan2(float(vy[2]), float(vz[2]))))
    return tcp, pitch, roll


def resolve_delta_pose(
    reg: dict,
    q_cur_lr5: np.ndarray,
    dxyz_mm: list[float] | np.ndarray | None = None,
    *,
    dpitch_deg: float = 0.0,
    droll_deg: float = 0.0,
) -> dict[str, Any]:
    """Compute absolute Cartesian target from live FK pose plus bounded incremental deltas."""
    dxyz = np.zeros(3, dtype=float) if dxyz_mm is None else np.asarray(dxyz_mm, dtype=float).ravel()
    if dxyz.shape != (3,) or not np.isfinite(dxyz).all():
        raise ValueError(f"move_delta 的 dxyz_mm 需为 3 个有限数字，收到 {dxyz_mm}")
    dp = float(0.0 if dpitch_deg is None else dpitch_deg)
    dr = float(0.0 if droll_deg is None else droll_deg)
    if not (np.isfinite(dp) and np.isfinite(dr)):
        raise ValueError("move_delta 的 dpitch_deg / droll_deg 必须为有限数字")
    dist_mm = float(np.linalg.norm(dxyz))
    if dist_mm < 0.5 and abs(dp) < 0.5 and abs(dr) < 0.5:
        raise ValueError("move_delta 位移/角度增量过小（至少需 0.5 mm 或 0.5°）")
    if dist_mm > 220.0 or np.any(np.abs(dxyz) > 160.0):
        raise ValueError(f"move_delta 单步增量过大 ({dxyz.round(1).tolist()} mm)")
    if abs(dp) > 75.0 or abs(dr) > 120.0:
        raise ValueError(f"move_delta 单步角度增量过大 (dpitch={dp:.1f}°, droll={dr:.1f}°)")

    guard = high.Workspace(reg)
    start_tcp, cur_pitch, cur_roll = _current_tcp_pose(guard, q_cur_lr5)
    target_xyz = start_tcp + dxyz
    target_pitch = float(np.clip(cur_pitch + dp, -10.0, 85.0))
    target_roll = float(np.clip(cur_roll + dr, -110.0, 110.0))
    return {
        "start_tcp_mm": start_tcp,
        "start_pitch_deg": round(cur_pitch, 1),
        "start_roll_deg": round(cur_roll, 1),
        "delta_requested_mm": dxyz.round(2).tolist(),
        "target_xyz_mm": target_xyz.tolist(),
        "target_pitch_deg": round(target_pitch, 1),
        "target_roll_deg": round(target_roll, 1),
    }


def _plan_retreat_to_standby(guard: high.Workspace, gripper: pp.GripperModel, q_end_lr5: np.ndarray, jaw: float, obstacles) -> np.ndarray | None:
    try:
        q_air, lift_pts = _lift_to_safe_airspace(guard, q_end_lr5)
        _, ret_arc = guard.preflight(q_air, HIGH_STANDBY_LR5, allow_high_start=True)
        ret = np.vstack([_subdivide_joint_path(np.asarray(lift_pts), max_step_deg=1.1), _subdivide_joint_path(ret_arc, max_step_deg=1.1)[1:]])
        _check_route(guard, gripper, ret, jaw, obstacles, min_desk_z_mm=DESK_FLOOR_MM)
        return ret
    except ValueError:
        try:
            direct = _subdivide_joint_path(high.path(q_end_lr5, HIGH_STANDBY_LR5), max_step_deg=1.1)
            _check_route(guard, gripper, direct, jaw, obstacles, min_desk_z_mm=DESK_FLOOR_MM)
            return direct
        except ValueError:
            return None


def plan_safe_tcp_motion(
    reg: dict,
    q_cur_lr5: np.ndarray,
    target_xyz_mm: list[float] | np.ndarray,
    *,
    pitch_deg: float | None = None,
    roll_deg: float = 0.0,
    opening_pct: float = 2.0,
    obstacles=(),
    linear: bool = False,
) -> dict[str, Any]:
    """Plan a desk-guarded Cartesian TCP trajectory (supports horizontal -10..85° pitch and direct linear moves)."""
    xyz = np.asarray(target_xyz_mm, dtype=float).ravel()
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError(f"无效目标 3D 坐标: {target_xyz_mm}")
    if not (TCP_FREE_X_BOUNDS[0] <= xyz[0] <= TCP_FREE_X_BOUNDS[1] and TCP_FREE_Y_BOUNDS[0] <= xyz[1] <= TCP_FREE_Y_BOUNDS[1] and TCP_FREE_Z_BOUNDS[0] <= xyz[2] <= TCP_FREE_Z_BOUNDS[1]):
        raise ValueError(
            f"目标 3D 坐标 {xyz.round(1).tolist()} 超出工作区 "
            f"(X{list(TCP_FREE_X_BOUNDS)}, Y{list(TCP_FREE_Y_BOUNDS)}, Z{list(TCP_FREE_Z_BOUNDS)})"
        )
    r_req = float(np.clip(roll_deg, -110.0, 110.0))
    jaw = float(np.clip(opening_pct, 0.0, 36.0))

    guard = high.Workspace(reg)
    gripper = pp.GripperModel()
    q_cur = np.asarray(q_cur_lr5, dtype=float).ravel()

    # Optional direct straight-line Cartesian move from current pose (ideal for pushing/sweeping/lifting)
    if linear:
        p_cur, cur_pitch, cur_roll = _current_tcp_pose(guard, q_cur)
        p_goal = cur_pitch if pitch_deg is None else float(np.clip(pitch_deg, -10.0, 85.0))
        ok_lin, lin_lr, min_m, _, reason = _solve_cartesian_segment_lr5(
            guard, gripper, p_cur, xyz, cur_pitch, cur_roll, q_cur + guard.off,
            pitch_end_deg=p_goal, roll_end_deg=r_req, opening_pct=jaw, step_mm=2.5,
            min_margin_deg=TCP_MARGIN_DEG, min_jaw_z_mm=DESK_FLOOR_MM,
        )
        if ok_lin:
            route = _subdivide_joint_path(lin_lr, max_step_deg=0.9)
            return {
                "route": route,
                "target_xyz_mm": xyz.round(2).tolist(),
                "pitch_deg": round(p_goal, 1),
                "roll_deg": round(r_req, 1),
                "min_jaw_z_mm": _check_route(guard, gripper, route, jaw, obstacles, min_desk_z_mm=DESK_FLOOR_MM),
                "min_margin_deg": round(float(min_m), 2),
                "linear": True,
            }

    q_air, lift_pts = _lift_to_safe_airspace(guard, q_cur)
    pitches = (float(np.clip(pitch_deg, -10.0, 85.0)),) if pitch_deg is not None else (66.0, 58.0, 45.0, 30.0, 20.0, 74.0, 10.0)
    last_err = "目标姿态不可达"
    for p_try in pitches:
        # 1) Solve target pose directly
        sol_tgt = guard.arm.solve_ik_desk(
            xyz, guard.X, tcp_in_gf_mm=tcp_geometry.TCP_GF_MM, pitch_deg=p_try, roll_deg=r_req,
            q_init_model_deg=q_air + guard.off, limits_model_deg=guard.limits,
        )
        if not sol_tgt["ok"] or float(sol_tgt["pos_err_mm"]) > 1.4 or float(sol_tgt["margin_deg"]) < TCP_MARGIN_DEG:
            last_err = f"p={p_try}° IK不可达或余量不足(err={sol_tgt.get('pos_err_mm', 99):.2f}mm, margin={sol_tgt.get('margin_deg', 0):.1f}°)"
            continue
        q_tgt_m = np.asarray(sol_tgt["q_model_deg"], dtype=float)
        q_tgt_lr = q_tgt_m - guard.off
        T_tgt = guard.X @ guard.arm.forward(q_tgt_m)
        jz_tgt = float(pp.min_jaw_z_from_transform(T_tgt, gripper, opening_pct=jaw))
        if jz_tgt < DESK_FLOOR_MM:
            need_z = round(float(xyz[2]) + (DESK_FLOOR_MM - jz_tgt) + 3.0, 0)
            last_err = f"p={p_try}° 夹指离桌余量不足({jz_tgt:.1f}mm)，请提高 Z 至 >= {need_z:.0f}mm 或加大俯仰角"
            continue

        # 2) If target is already high (z >= 82 mm and passes guard.check), transit directly at high altitude
        try:
            if xyz[2] >= 82.0 and guard.check(q_tgt_lr) >= 75.0:
                _, arc = guard.preflight(q_air, q_tgt_lr, allow_high_start=True)
                route = np.vstack([_subdivide_joint_path(np.asarray(lift_pts)), _subdivide_joint_path(arc)[1:]])
                return {
                    "route": route,
                    "target_xyz_mm": xyz.round(2).tolist(),
                    "pitch_deg": round(p_try, 1),
                    "roll_deg": round(r_req, 1),
                    "min_jaw_z_mm": _check_route(guard, gripper, route, jaw, obstacles, min_desk_z_mm=DESK_FLOOR_MM),
                    "min_margin_deg": round(float(sol_tgt["margin_deg"]), 2),
                }
        except ValueError:
            pass

        # 3) Overhead transit then vertical descent (when overhead point is reachable at this pitch)
        z_transit = float(min(160.0, max(108.0, xyz[2] + 32.0)))
        p_above = np.array([xyz[0], xyz[1], z_transit], dtype=float)
        sol_above = guard.arm.solve_ik_desk(
            p_above, guard.X, tcp_in_gf_mm=tcp_geometry.TCP_GF_MM, pitch_deg=p_try, roll_deg=r_req,
            q_init_model_deg=q_tgt_m, limits_model_deg=guard.limits,
        )
        if sol_above["ok"] and float(sol_above["pos_err_mm"]) <= 1.4:
            q_above_m = np.asarray(sol_above["q_model_deg"], dtype=float)
            q_above_lr = q_above_m - guard.off
            try:
                _, arc = guard.preflight(q_air, q_above_lr, allow_high_start=True)
                ok_d, desc_lr, min_m, _, reason = _solve_cartesian_segment_lr5(
                    guard, gripper, p_above, xyz, p_try, r_req, q_above_m,
                    opening_pct=jaw, step_mm=2.5, min_margin_deg=TCP_MARGIN_DEG, min_jaw_z_mm=DESK_FLOOR_MM,
                )
                if ok_d:
                    route = np.vstack([
                        _subdivide_joint_path(np.asarray(lift_pts)),
                        _subdivide_joint_path(arc)[1:],
                        _subdivide_joint_path(desc_lr)[1:],
                    ])
                    return {
                        "route": route,
                        "target_xyz_mm": xyz.round(2).tolist(),
                        "pitch_deg": round(p_try, 1),
                        "roll_deg": round(r_req, 1),
                        "min_jaw_z_mm": _check_route(guard, gripper, route, jaw, obstacles, min_desk_z_mm=DESK_FLOOR_MM),
                        "min_margin_deg": round(min(float(sol_tgt["margin_deg"]), min_m), 2),
                    }
                last_err = f"p={p_try}° 垂直下探失败: {reason}"
            except ValueError as exc:
                last_err = f"p={p_try}° 高空过渡受阻: {exc}"

        # 4) Smooth arched joint-space approach (unlocks true horizontal pitch -10..30° anywhere on desk!)
        try:
            arc_direct = high.path(q_air, q_tgt_lr)
            route = np.vstack([_subdivide_joint_path(np.asarray(lift_pts)), _subdivide_joint_path(arc_direct, max_step_deg=1.0)[1:]])
            return {
                "route": route,
                "target_xyz_mm": xyz.round(2).tolist(),
                "pitch_deg": round(p_try, 1),
                "roll_deg": round(r_req, 1),
                "min_jaw_z_mm": _check_route(guard, gripper, route, jaw, obstacles, min_desk_z_mm=DESK_FLOOR_MM),
                "min_margin_deg": round(float(sol_tgt["margin_deg"]), 2),
            }
        except ValueError as exc:
            last_err = f"p={p_try}° 直接接近受阻: {exc}"
    raise ValueError(f"无法规划至 {xyz.round(1).tolist()} 的安全轨迹: {last_err}")


def plan_safe_tcp_path(
    reg: dict,
    q_cur_lr5: np.ndarray,
    waypoints: list[list[float]],
    *,
    pitch_deg: float | None = None,
    roll_deg: float = 0.0,
    opening_pct: float = 2.0,
    obstacles=(),
    linear_first: bool = False,
    retreat: bool = False,
) -> dict[str, Any]:
    """Plan a continuous multi-waypoint TCP path: safe approach to wp[0], linear Cartesian sweeps through wp[1..N-1], optional retreat."""
    if not isinstance(waypoints, list) or not (1 <= len(waypoints) <= gt.TCP_WAYPOINTS):
        raise ValueError(f"waypoints 需要包含 1 至 {gt.TCP_WAYPOINTS} 个路点 ([x,y,z] 或 [x,y,z,pitch] 或 [x,y,z,pitch,roll])")
    parsed: list[tuple[np.ndarray, float | None, float]] = []
    for idx, wp in enumerate(waypoints):
        arr = np.asarray(wp, dtype=float).ravel()
        if arr.size not in (3, 4, 5) or not np.isfinite(arr).all():
            raise ValueError(f"路点 #{idx + 1} 格式无效: {wp}（需 3~5 个有限数字）")
        wp_p = float(np.clip(arr[3], -10.0, 85.0)) if arr.size >= 4 else pitch_deg
        wp_r = float(np.clip(arr[4], -110.0, 110.0)) if arr.size >= 5 else float(roll_deg)
        parsed.append((arr[:3], wp_p, wp_r))

    first = plan_safe_tcp_motion(
        reg, q_cur_lr5, parsed[0][0],
        pitch_deg=parsed[0][1], roll_deg=parsed[0][2],
        opening_pct=opening_pct, obstacles=obstacles, linear=linear_first,
    )
    guard = high.Workspace(reg)
    gripper = pp.GripperModel()
    jaw = float(np.clip(opening_pct, 0.0, 36.0))
    segments = [first["route"]]
    cur_xyz = parsed[0][0]
    cur_p = float(first["pitch_deg"])
    cur_r = float(first["roll_deg"])
    min_m = float(first["min_margin_deg"])

    for idx in range(1, len(parsed)):
        nxt_xyz, nxt_p_opt, nxt_r = parsed[idx]
        nxt_p = cur_p if nxt_p_opt is None else float(nxt_p_opt)
        if float(np.linalg.norm(nxt_xyz - cur_xyz)) < 1.0 and abs(nxt_p - cur_p) < 1.0 and abs(nxt_r - cur_r) < 1.0:
            raise ValueError(f"路点 #{idx} 与 #{idx + 1} 完全相同 ({cur_xyz.round(1).tolist()})，请给出不同的起点和终点")
        q_seed = segments[-1][-1] + guard.off
        ok_s, seg_lr, seg_m, _, reason = _solve_cartesian_segment_lr5(
            guard, gripper, cur_xyz, nxt_xyz, cur_p, cur_r, q_seed,
            pitch_end_deg=nxt_p, roll_end_deg=nxt_r, opening_pct=jaw, step_mm=2.5,
            min_margin_deg=TCP_MARGIN_DEG, min_jaw_z_mm=DESK_FLOOR_MM,
        )
        if not ok_s:
            raise ValueError(f"路点 #{idx}->{idx + 1} ({cur_xyz.round(1).tolist()} -> {nxt_xyz.round(1).tolist()}, p={nxt_p:.0f}°) 直线段规划失败: {reason}")
        segments.append(_subdivide_joint_path(seg_lr, max_step_deg=0.9)[1:])
        cur_xyz, cur_p, cur_r = nxt_xyz, nxt_p, nxt_r
        min_m = min(min_m, float(seg_m))

    route = np.vstack(segments)
    min_z = _check_route(guard, gripper, route, jaw, obstacles, min_desk_z_mm=DESK_FLOOR_MM)
    ret_route = _plan_retreat_to_standby(guard, gripper, route[-1], jaw, obstacles) if retreat else None
    return {
        "route": route,
        "retreat": ret_route,
        "target_xyz_mm": cur_xyz.round(2).tolist(),
        "waypoints_count": len(parsed),
        "pitch_deg": round(cur_p, 1),
        "roll_deg": round(cur_r, 1),
        "min_jaw_z_mm": min_z,
        "min_margin_deg": round(min_m, 2),
    }


def _suggest_shorter_push(
    reg: dict,
    q_cur_lr5: np.ndarray,
    o_xy: np.ndarray,
    u: np.ndarray,
    p_end_xy: np.ndarray,
    dist: float,
    rad: float,
    pz: float,
    obstacles,
    lengths,
    reason: str | None = None,
) -> None:
    """Search verified shorter pushes along the same direction and raise ShorterPush if one succeeds."""
    for length in dict.fromkeys(lengths):
        if length < 15 or length >= dist:
            continue
        candidate = o_xy + float(length) * u
        try:
            plan_safe_push_trajectory(
                reg, q_cur_lr5, o_xy, candidate, obj_radius_mm=rad,
                push_z_mm=pz, obstacles=obstacles, _allow_suggest=False,
            )
        except ValueError:
            continue
        raise ShorterPush(p_end_xy, candidate, float(length), reason=reason)


def plan_safe_push_trajectory(
    reg: dict,
    q_cur_lr5: np.ndarray,
    obj_xy_mm: list[float] | np.ndarray,
    target_xy_mm: list[float] | np.ndarray,
    *,
    obj_radius_mm: float = 24.0,
    push_z_mm: float = 20.0,
    obstacles=(),
    _allow_suggest: bool = True,
) -> dict[str, Any]:
    """Plan a safe closed-jaw tabletop push trajectory: high transit -> descend behind object -> linear push -> vertical lift."""
    o_xy = np.asarray(obj_xy_mm[:2], dtype=float)
    t_xy = np.asarray(target_xy_mm[:2], dtype=float)
    delta = t_xy - o_xy
    dist = float(np.linalg.norm(delta))
    if dist < 12.0:
        raise ValueError(f"推动距离过短 ({dist:.1f} mm < 12 mm)")
    if dist > 135.0:
        raise ValueError(f"单次推动距离过长 ({dist:.1f} mm > 135 mm)，请分段推动")
    u = delta / dist
    rad = float(np.clip(obj_radius_mm, 14.0, 58.0))
    pz = float(np.clip(push_z_mm, 16.0, 88.0))
    z_bot_obj = max(0.0, pz - 15.0)
    z_top_obj = pz + 16.0
    z_high = max(108.0, pz + 32.0)

    p_start_xy = o_xy - u * (rad + 22.0)
    p_end_xy = t_xy - u * (rad + 4.0)
    # Check the requested endpoint before the angle search can obscure the cause.
    if not (-115. <= p_end_xy[0] <= TCP_X_MAX and -130. <= p_end_xy[1] <= 140.):
        if _allow_suggest:
            limit = min((bound - pos) / step for pos, step, bound in zip(
                o_xy, u, (TCP_X_MAX if u[0] > 0 else -115., 140. if u[1] > 0 else -130.))
                if abs(step) > 1e-8) + rad + 4.
            longest = 5 * int((limit - 1.) // 5)
            _suggest_shorter_push(
                reg, q_cur_lr5, o_xy, u, p_end_xy, dist, rad, pz, obstacles,
                (longest, min(longest, 40), min(longest, 25)),
            )
        raise ValueError(f"末端终点 {p_end_xy.round(1).tolist()} 超出推动轨迹范围，试过的短推方案均未通过")
    _check_push_corridor(o_xy, t_xy, rad, z_bot_obj, z_top_obj, obstacles)
    p_above_start = np.array([p_start_xy[0], p_start_xy[1], z_high], dtype=float)
    p_start = np.array([p_start_xy[0], p_start_xy[1], pz], dtype=float)
    p_end = np.array([p_end_xy[0], p_end_xy[1], pz], dtype=float)
    p_above_end = np.array([p_end_xy[0], p_end_xy[1], z_high], dtype=float)

    guard = high.Workspace(reg)
    gripper = pp.GripperModel()
    q_air, lift_pts = _lift_to_safe_airspace(guard, q_cur_lr5)

    last_err = "推动路径运动学不可达"
    push_pitches = (18.0, 26.0, 36.0, 48.0, 62.0) if pz >= 40.0 else (38.0, 46.0, 54.0, 62.0, 30.0, 22.0)
    for p_try in push_pitches:
        for r_try in (0.0, 45.0, -45.0, 90.0):
            sol_as = guard.arm.solve_ik_desk(
                p_above_start, guard.X, tcp_in_gf_mm=tcp_geometry.TCP_GF_MM, pitch_deg=p_try, roll_deg=r_try,
                q_init_model_deg=q_air + guard.off, limits_model_deg=guard.limits,
            )
            if not sol_as["ok"] or float(sol_as["pos_err_mm"]) > 0.9 or float(sol_as["margin_deg"]) < PUSH_MARGIN_DEG:
                last_err = f"起点上方 {p_above_start.round(1).tolist()} p={p_try}° 不可达"
                continue
            q_as_m = np.asarray(sol_as["q_model_deg"], dtype=float)
            q_as_lr = q_as_m - guard.off
            try:
                _, arc = guard.preflight(q_air, q_as_lr, allow_high_start=True)
            except ValueError as exc:
                last_err = f"接近起点受阻: {exc}"
                continue
            ok1, desc_lr, m1, z1, r1 = _solve_cartesian_segment_lr5(
                guard, gripper, p_above_start, p_start, p_try, r_try, q_as_m,
                opening_pct=2.0, step_mm=3.0, min_margin_deg=PUSH_MARGIN_DEG,
            )
            if not ok1:
                last_err = f"下探起点失败: {r1}"
                continue
            ok2, push_lr, m2, z2, r2 = _solve_cartesian_segment_lr5(
                guard, gripper, p_start, p_end, p_try, r_try, desc_lr[-1] + guard.off,
                opening_pct=2.0, step_mm=2.5, min_margin_deg=PUSH_MARGIN_DEG,
            )
            if not ok2:
                last_err = f"推动段失败: {r2}"
                continue
            ok3, asc_lr, m3, z3, r3 = _solve_cartesian_segment_lr5(
                guard, gripper, p_end, p_above_end, p_try, r_try, push_lr[-1] + guard.off,
                opening_pct=2.0, step_mm=3.0, min_margin_deg=PUSH_MARGIN_DEG,
            )
            if not ok3:
                last_err = f"抬升退出失败: {r3}"
                continue
            approach_full = np.vstack([_subdivide_joint_path(np.asarray(lift_pts)), _subdivide_joint_path(arc)[1:]])
            plan = {
                "approach": approach_full,
                "descent": _subdivide_joint_path(desc_lr, max_step_deg=0.9),
                "push": _subdivide_joint_path(push_lr, max_step_deg=0.8),
                "ascent": _subdivide_joint_path(asc_lr, max_step_deg=1.0),
                "pitch_deg": round(p_try, 1),
                "roll_deg": round(r_try, 1),
                "p_start_mm": p_start.round(1).tolist(),
                "p_end_mm": p_end.round(1).tolist(),
                "push_dist_mm": round(dist, 1),
                "min_margin_deg": round(min(float(sol_as["margin_deg"]), m1, m2, m3), 2),
            }
            path = np.vstack([plan[k] for k in ("approach", "descent", "push", "ascent")])
            try:
                plan["min_jaw_z_mm"] = _check_route(guard, gripper, path, 2., obstacles)
                retreat = None
                try:
                    _, ret_arc = guard.preflight(asc_lr[-1], HIGH_STANDBY_LR5, allow_high_start=True)
                    ret_sub = _subdivide_joint_path(ret_arc, max_step_deg=1.1)
                    _check_route(guard, gripper, ret_sub, 2., obstacles)
                    retreat = ret_sub
                except ValueError:
                    retreat = None
                plan["retreat"] = retreat
                return plan
            except ValueError as exc:
                last_err = str(exc)
    if _allow_suggest and dist > 20.0 and "轨迹受阻" not in last_err:
        cands = [5 * int((dist * frac) // 5) for frac in (0.75, 0.55, 0.4)] + [40, 30, 20, 15]
        _suggest_shorter_push(
            reg, q_cur_lr5, o_xy, u, p_end_xy, dist, rad, pz, obstacles, cands,
            reason=f"原推动距离 {dist:.0f} mm 规划受限 ({last_err})",
        )
    raise ValueError(f"无法规划安全推动轨迹 ({o_xy.round(1).tolist()} -> {t_xy.round(1).tolist()}): {last_err}")


def push_request(state, obj_id, target_xy, direction, distance_mm, *, start_xy=None, push_z_mm=None):
    """Resolve a named object (or explicit fallback start_xy) and a desired displacement in desk coordinates."""
    obj = state.objects.get(obj_id) if obj_id else None
    fixed = next((ob for ob in state.static_obstacles if ob.get("id") == obj_id), None) if obj_id else None
    if obj_id == "__lamp_base__":
        raise ValueError("固定底座不可推动")
    if start_xy is not None:
        start = np.asarray(start_xy, float)
        if start.shape != (2,) or not np.isfinite(start).all():
            raise ValueError("推动起点 start_xy_mm 需要两个有限坐标")
        if not (-110. <= start[0] <= TCP_X_MAX and -125. <= start[1] <= 135.):
            raise ValueError(f"推动起点 {start.round(1).tolist()} 超出桌面可达范围")
        if obj and obj.color in ("red", "green", "blue"):
            radius = 19.
        elif fixed:
            radius = float(fixed.get("radius_mm", 45.))
        else:
            radius = 22.
        fallback_h = 22.
        if obj and obj.xyz_mm is not None:
            fallback_h = float(obj.xyz_mm[2])
        elif obj and obj.last_observed_xyz_mm is not None:
            fallback_h = float(obj.last_observed_xyz_mm[2])
        elif fixed:
            fallback_h = 24.
        height = float(np.clip(fallback_h if push_z_mm is None else push_z_mm, 16., 88.))
    elif obj and obj.is_currently_measured():
        start = np.array(obj.xyz_mm[:2], float)
        radius = 19. if obj.color in ("red", "green", "blue") else 30.
        height = float(np.clip(obj.xyz_mm[2] if push_z_mm is None else push_z_mm, 18., 88.))
    elif fixed:
        start = np.array(fixed["xy_mm"], float)
        radius = float(fixed.get("radius_mm", 45.))
        height = float(np.clip(24. if push_z_mm is None else push_z_mm, 16., 88.))
    else:
        raise ValueError(f"缺少 {obj_id or '目标物体'} 的当前位置")

    if target_xy is None:
        axes = {name: vec for names, vec in (
            (("right", "+x", "右"), (1, 0)), (("left", "-x", "左"), (-1, 0)),
            (("forward", "+y", "前", "远"), (0, 1)), (("backward", "-y", "后", "近"), (0, -1))
        ) for name in names}
        vec = axes.get(str(direction).strip().lower())
        if vec is None:
            raise ValueError("请提供目标坐标或推动方向")
        target_xy = start + np.array(vec) * np.clip(distance_mm, 15., 120.)
    goal = np.asarray(target_xy, float)
    if goal.shape != (2,) or not np.isfinite(goal).all():
        raise ValueError("推动目标需要两个有限坐标")
    return start, goal, radius, height


def push_result(obj_id, start, goal, after, plan):
    """A push needs a fresh measurement close to the goal and progress along the requested line."""
    shift = error = None
    ok = False
    if after is not None:
        moved = np.asarray(after) - start
        delta = goal - start
        shift = float(np.linalg.norm(moved))
        error = float(np.linalg.norm(goal - after))
        ok = bool(error <= 12. and moved @ delta >= .5 * (delta @ delta))
    return {
        "ok": ok, "verified": ok, "retryable": False,
        "error_code": None if ok else "PUSH_UNVERIFIED",
        "message": f"{obj_id} 推动" + ("已确认" if ok else "未确认，请重新观察"),
        "result": {
            "object": obj_id, "start_xy_mm": start.round(1).tolist(), "target_xy_mm": goal.round(1).tolist(),
            "after_xy_mm": None if after is None else np.round(after, 1).tolist(),
            "object_goal_matched": ok if after is not None else None,
            "actual_shift_mm": None if shift is None else round(shift, 1),
            "target_error_mm": None if error is None else round(error, 1),
            "pitch_deg": plan["pitch_deg"], "min_jaw_z_mm": plan["min_jaw_z_mm"],
            "retreated_to_standby": bool(plan.get("retreat") is not None),
        },
    }


def cartesian_push_result(obj_id, start, goal, after, plan, actual_tcp_end, tcp_err_mm):
    """Keep encoder evidence independent of the observed change in the scene."""
    out = push_result(obj_id, start, goal, after, plan)
    reached = bool(tcp_err_mm <= SWEEP_TOL_MM)
    out["result"].update(
        verification_mode="cartesian_tcp_feedback",
        motion_verified=reached, tolerance_mm=SWEEP_TOL_MM,
        p_end_mm=plan["p_end_mm"],
        actual_tcp_end_mm=np.round(actual_tcp_end, 2).tolist(),
        tcp_end_error_mm=round(float(tcp_err_mm), 2),
    )
    if not reached:
        out.update(ok=False, verified=False, error_code="PUSH_TCP_MISSED",
                   message=f"推扫末端偏差 {tcp_err_mm:.1f} mm（容差 {SWEEP_TOL_MM:g} mm），未到位")
    elif not out["verified"]:
        reason = "目标无自动 3D 追踪" if after is None else "物体未到指定位置"
        out.update(ok=True, message=f"推扫动作已执行（末端偏差 {tcp_err_mm:.1f} mm），{reason}，请结合最新画面与 scene_delta 判断任务效果")
    return out
