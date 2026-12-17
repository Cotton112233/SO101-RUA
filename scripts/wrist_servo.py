"""Minimal wrist-camera XY visual servoing for SO-101 vertical grasps.

Pure geometry, Jacobian projection, and safety-checked shifted-column planning.
No hardware I/O: all safety gates (joint limits, desk floor, swept obstacles)
are verified before any micro-shift is returned to `VerticalPickTest`.

Wrist camera frame relative to `gripperframe` (verified on SO-101 hardware):
  +u (image right, fixed -> moving jaw axis)  = +Z_gf
  +v (image down,  normal to jaw tip axis)    = -Y_gf
  +w (optical axis, forward toward fingertips) = +X_gf = (+Z_gf) x (-Y_gf)
"""
from __future__ import annotations

from typing import Any
import numpy as np

import tool_geometry as tcp_geometry
import pose_planner as pp
import wrist_geometry as wrist


# Moving jaw opens 1.62 mm/% in GripperModel and 8.14 px/% in wrist_geometry.tips -> ~0.199 mm/px at tips.
MM_PER_PX_AT_TIPS = 1.62 / 8.14
CAMERA_TO_TIPS_MM = 95.0
HOLD_OPENING_PCT = 16.5
TARGET_NORMAL_PX = 22.0
# Empirically measured wrist-camera parallax across dz = 28 mm -> 0 mm (camera sits below & behind tips).
PARALLAX_DU_PER_MM = -1.25
PARALLAX_DV_PER_MM = -2.07
MAX_PARALLAX_DZ_MM = 35.0
DEFAULT_DEADBAND_PX = 14.0
DEFAULT_GAIN = 0.65
DEFAULT_MAX_STEP_MM = 8.0
DEFAULT_MAX_TOTAL_SHIFT_MM = 16.0
MIN_STEP_MM = 1.0


def target_offset_px(opening_pct: float, dz_mm: float = 0.0) -> np.ndarray:
    """Ideal block-centroid offset_px in the single-moving-jaw wrist image.

    Because only the right (+u / +Z_gf) jaw swings when closing, a 30 mm cube
    centered on the pinch axis sits shifted toward the fixed left jaw (-u)
    when the gripper is wide open, and approaches 0 as opening approaches
    the nominal held width (~16.5%). Above the grasp depth (dz_mm > 0), also
    accounts for the calibrated wrist camera parallax so near alignment lands
    on the pre-close sweet spot without lateral over-pull.
    """
    t_open = wrist.tips(float(opening_pct))
    t_hold = wrist.tips(HOLD_OPENING_PCT)
    dz = float(np.clip(dz_mm, 0.0, MAX_PARALLAX_DZ_MM))
    if t_open is None or t_hold is None:
        return np.array([-36.0 + PARALLAX_DU_PER_MM * dz, TARGET_NORMAL_PX + PARALLAX_DV_PER_MM * dz], dtype=float)
    gap_open = float(np.linalg.norm(t_open[1] - t_open[0]))
    gap_hold = float(np.linalg.norm(t_hold[1] - t_hold[0]))
    u_target = -0.25 * max(0.0, gap_open - gap_hold) + PARALLAX_DU_PER_MM * dz
    v_target = TARGET_NORMAL_PX + PARALLAX_DV_PER_MM * dz
    return np.array([u_target, v_target], dtype=float)


def offset_error_px(wrist_hit: dict[str, Any] | None, opening_pct: float, dz_mm: float = 0.0) -> np.ndarray | None:
    """Return pixel error [du, dv] = observed offset_px - ideal grasp target, or None if invalid."""
    if not isinstance(wrist_hit, dict):
        return None
    if wrist_hit.get("state") not in ("visible", "offset", "between"):
        return None
    if int(wrist_hit.get("count", 0)) < 4:
        return None
    off = wrist_hit.get("offset_px")
    if off is None or len(off) < 2:
        return None
    vec = np.asarray(off[:2], dtype=float)
    if not np.isfinite(vec).all():
        return None
    return vec - target_offset_px(opening_pct, dz_mm=dz_mm)


def needs_servo(
    wrist_hit: dict[str, Any] | None,
    opening_pct: float,
    *,
    dz_mm: float = 0.0,
    deadband_px: float = DEFAULT_DEADBAND_PX,
) -> bool:
    """Return True when the wrist camera sees the target clearly enough to align and it is off-center."""
    err = offset_error_px(wrist_hit, opening_pct, dz_mm=dz_mm)
    if err is None:
        return False
    if (
        (dz_mm > 5.0 or wrist_hit.get("state") == "between")
        and float(np.linalg.norm(err)) <= deadband_px
    ):
        return False
    return True


def compute_xy_step_mm(
    T_dg: np.ndarray,
    offset_px: list[float] | np.ndarray,
    opening_pct: float,
    *,
    dz_mm: float = 0.0,
    gain: float = DEFAULT_GAIN,
    max_step_mm: float = DEFAULT_MAX_STEP_MM,
) -> dict[str, Any]:
    """Map wrist pixel error to a damped, bounded horizontal desk XY correction (mm).

    Keeps Z fixed by solving the exact 2x2 horizontal-plane projection of
    (+Z_gf, -Y_gf) from the actual forward-kinematics rotation matrix `T_dg`,
    so any shoulder yaw, pitch, and wrist roll are handled automatically.
    """
    T = np.asarray(T_dg, dtype=float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return {"ok": False, "reason": "invalid_transform"}
    off = np.asarray(offset_px, dtype=float).ravel()
    if off.shape[0] < 2 or not np.isfinite(off[:2]).all():
        return {"ok": False, "reason": "invalid_offset_px"}

    target = target_offset_px(opening_pct, dz_mm=dz_mm)
    err_px = off[:2] - target
    mm_per_px = MM_PER_PX_AT_TIPS * (1.0 + max(0.0, float(dz_mm)) / CAMERA_TO_TIPS_MM)

    # Moving the gripper by (dx, dy) on the horizontal desk shifts the target in (+Z_gf, -Y_gf)
    # by M @ [dx, dy]. To bring the gripper over the target at +err_px * mm_per_px, solve M @ dxy = err_mm.
    M = np.array(
        [
            [float(T[0, 2]), float(T[1, 2])],
            [-float(T[0, 1]), -float(T[1, 1])],
        ],
        dtype=float,
    )
    det = float(np.linalg.det(M))
    if abs(det) < 0.25:
        return {
            "ok": False,
            "reason": f"singular_projection(det={det:.3f})",
            "err_px": [round(float(err_px[0]), 2), round(float(err_px[1]), 2)],
            "err_norm_px": round(float(np.linalg.norm(err_px)), 2),
        }

    raw_dxy = np.linalg.solve(M, err_px * mm_per_px) * float(gain)
    raw_norm = float(np.linalg.norm(raw_dxy))
    if raw_norm > float(max_step_mm):
        dxy = raw_dxy * (float(max_step_mm) / raw_norm)
    else:
        dxy = raw_dxy

    return {
        "ok": True,
        "dxy_mm": [round(float(dxy[0]), 2), round(float(dxy[1]), 2)],
        "step_norm_mm": round(float(np.linalg.norm(dxy)), 2),
        "err_px": [round(float(err_px[0]), 2), round(float(err_px[1]), 2)],
        "err_norm_px": round(float(np.linalg.norm(err_px)), 2),
        "target_offset_px": [round(float(target[0]), 2), round(float(target[1]), 2)],
        "mm_per_px": round(float(mm_per_px), 4),
    }


def plan_shifted_column(
    plan: Any,
    shift_xy_mm: list[float] | np.ndarray,
    *,
    current_q_lr5: np.ndarray,
    orig_goal_xy: np.ndarray,
    orig_grid_lr5: np.ndarray,
    at_d_mm: float,
    max_total_shift_mm: float = DEFAULT_MAX_TOTAL_SHIFT_MM,
    min_margin_deg: float = 1.0,
    min_desk_z_mm: float = 3.5,
) -> dict[str, Any]:
    """Re-solve and safety-check a shifted vertical grasp column plus horizontal micro-transit."""
    shift = np.asarray(shift_xy_mm, dtype=float).ravel()[:2]
    if not np.isfinite(shift).all():
        return {"ok": False, "reason": "invalid_shift"}
    total_norm = float(np.linalg.norm(shift))
    if total_norm > float(max_total_shift_mm) + 1e-6:
        return {"ok": False, "reason": f"total_shift_exceeds_limit({total_norm:.1f}>{max_total_shift_mm:.1f}mm)"}

    orig_xy = np.asarray(orig_goal_xy, dtype=float).ravel()[:2]
    orig_grid = np.asarray(orig_grid_lr5, dtype=float)
    q_cur = np.asarray(current_q_lr5, dtype=float).ravel()[:5]
    target_xy = orig_xy + shift

    high_dz = len(orig_grid) - 1
    lift_idx = int(round(min(float(plan.lift_mm), float(high_dz))))
    at_idx = int(round(float(np.clip(at_d_mm, 0.0, float(lift_idx)))))

    lo_lr = np.asarray(plan.low, dtype=float)
    hi_lr = np.asarray(plan.upper, dtype=float)
    limits_m = (lo_lr + plan.off, hi_lr + plan.off)

    new_grid_model = (orig_grid + plan.off).copy()
    min_m = 999.0
    min_z = 999.0
    prev_m: np.ndarray | None = None

    for d in range(lift_idx + 1):
        seed_m = (orig_grid[d] + plan.off) if prev_m is None else prev_m
        xyz = np.array([float(target_xy[0]), float(target_xy[1]), float(plan.grasp_z_mm) + float(d)], dtype=float)
        sol = plan.arm.solve_ik_desk(
            xyz,
            plan.X,
            tcp_in_gf_mm=tcp_geometry.TCP_GF_MM,
            pitch_deg=float(plan.pitch_deg),
            roll_deg=float(plan.roll_deg),
            q_init_model_deg=seed_m,
            limits_model_deg=limits_m,
        )
        if not sol.get("ok") or float(sol.get("pos_err_mm", 99.0)) > 1.4:
            return {"ok": False, "reason": f"ik_failed_at_d{d}(err={sol.get('pos_err_mm', 99):.2f}mm)"}
        q_m = np.asarray(sol["q_model_deg"], dtype=float)
        if prev_m is not None and float(np.max(np.abs(q_m[:4] - prev_m[:4]))) > 4.0:
            return {"ok": False, "reason": f"joint_jump_at_d{d}"}
        margin = float(sol.get("margin_deg", 0.0))
        if margin < float(min_margin_deg):
            return {"ok": False, "reason": f"margin_too_low_at_d{d}({margin:.2f}<{min_margin_deg:.1f})"}
        T = plan.X @ plan.arm.forward(q_m)
        jz = float(pp.min_jaw_z_from_transform(T, plan.gripper, opening_pct=pp.MAX_OPEN_PCT))
        if jz < float(min_desk_z_mm):
            return {"ok": False, "reason": f"desk_clearance_at_d{d}({jz:.2f}<{min_desk_z_mm:.1f}mm)"}
        new_grid_model[d] = q_m
        prev_m = q_m
        min_m = min(min_m, margin)
        min_z = min(min_z, jz)

    # Smoothly blend upper column (lift_idx .. high_dz) back into original high pose so return_route stays intact.
    delta_top_m = new_grid_model[lift_idx] - (orig_grid[lift_idx] + plan.off)
    if high_dz > lift_idx:
        for d in range(lift_idx + 1, high_dz + 1):
            alpha = 1.0 - float(d - lift_idx) / float(high_dz - lift_idx)
            q_m = (orig_grid[d] + plan.off) + alpha * delta_top_m
            q_lr = q_m - plan.off
            if np.any(q_lr < lo_lr + 0.02) or np.any(q_lr > hi_lr - 0.02):
                return {"ok": False, "reason": f"upper_blend_limit_at_d{d}"}
            T = plan.X @ plan.arm.forward(q_m)
            jz = float(pp.min_jaw_z_from_transform(T, plan.gripper, opening_pct=pp.MAX_OPEN_PCT))
            if jz < float(min_desk_z_mm):
                return {"ok": False, "reason": f"upper_blend_desk_at_d{d}({jz:.2f}mm)"}
            new_grid_model[d] = q_m

    # Full swept clearance check (open descent + held lift) against all obstacles
    ok_obs, obs_min_z, _, obs_reason = pp.check_vertical_grid_obstacles(
        new_grid_model,
        plan.arm,
        plan.X,
        plan.gripper,
        plan.obstacles,
        target_key=plan.block_key,
        target_xy=target_xy,
        grasp_z_mm=float(plan.grasp_z_mm),
        pick_support_top_z_mm=float(plan.pick_support_top_z_mm),
        lift_mm=float(plan.lift_mm),
        open_jaw_pct=pp.MAX_OPEN_PCT,
        hold_jaw_pct=16.0,
        min_desk_z_mm=float(min_desk_z_mm),
    )
    if not ok_obs:
        return {"ok": False, "reason": f"swept_obstacle:{obs_reason}"}

    new_grid_lr5 = new_grid_model - plan.off
    q_goal_at = new_grid_lr5[at_idx]
    max_diff = float(np.max(np.abs(q_goal_at - q_cur)))
    n_ticks = max(2, int(np.ceil(max_diff / 0.8)))
    transit_lr5 = np.linspace(q_cur, q_goal_at, n_ticks + 1)
    for q_t in transit_lr5:
        if np.any(q_t < lo_lr + 0.02) or np.any(q_t > hi_lr - 0.02):
            return {"ok": False, "reason": "transit_joint_limit"}
        T_t = plan.X @ plan.arm.forward(q_t + plan.off)
        jz_t = float(pp.min_jaw_z_from_transform(T_t, plan.gripper, opening_pct=pp.MAX_OPEN_PCT))
        if jz_t < float(min_desk_z_mm):
            return {"ok": False, "reason": f"transit_desk_clearance({jz_t:.2f}mm)"}

    return {
        "ok": True,
        "grid_lr5": new_grid_lr5,
        "grid_model": new_grid_model,
        "transit_lr5": transit_lr5,
        "shifted_xy_mm": [round(float(target_xy[0]), 2), round(float(target_xy[1]), 2)],
        "total_shift_mm": round(total_norm, 2),
        "min_margin_deg": round(float(min_m), 2),
        "min_jaw_z_mm": round(float(min(min_z, obs_min_z)), 2),
        "at_idx": at_idx,
        "lift_idx": lift_idx,
    }
