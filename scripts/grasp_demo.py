"""Shared calibration, observation and offline geometry utilities."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Callable

import cv2 as cv
import numpy as np

import grasp_tolerances as gt
import yaml

import arm_registration as ar
from check_gripper_tag import inspect_frame
from check_joints import LABELS, NAMES, PROJECT, ROOT
import kinematics as kin
import locate as loc
import verify_powered as vp
import wrist_geometry as wrist

REG_PATH = PROJECT / "calibration" / "arm_registration.json"
TCP_PATH = PROJECT / "calibration" / "arm_tcp.json"
DIAG_DIR = PROJECT / "diagnostics"

# Hard physical safety bounds in desk coordinates (mm)
Z_MIN_MM = 12.0
WORK_X_MM = (-120.0, 155.0)
WORK_Y_MM = (-130.0, 145.0)
WORK_Z_MM = (Z_MIN_MM, 220.0)

# Pick-and-place vertical heights (mm above desk Z = 0)
TRANSIT_Z_MM = 115.0
PREGRASP_BACKOFF_MM = 55.0
PREGRASP_MIN_Z_MM = 58.0
GRASP_Z_MM = 16.0       # 30 mm cube midpoint (15 mm) + 1 mm safety clearance
RING_HOVER_Z_MM = 115.0
RING_DROP_Z_MM = 58.0   # Above 50 mm tape ring rim / cleanly inside opening

BLOCK_PITCHES = (72.0, 65.0, 58.0, 50.0, 42.0, 34.0, 25.0)
BLOCK_ROLLS = (0.0, 90.0, -90.0)
RING_PITCHES = (60.0, 52.0, 45.0, 38.0, 30.0, 22.0)

DEFAULT_SPEED_DEG_S = 32.0
DROOP_TOL_DEG = 0.40
DROOP_MAX_TRIM_DEG = 10.0
DROOP_STEP_GAIN = 0.32
DROOP_STEP_CLIP_DEG = 1.2
VISUAL_TRIM_MAX_MM = 12.0
VISUAL_OUTLIER_MM = 18.0
VISUAL_TOL_MM = 1.5


def validate_desk_target(xyz_mm: list[float] | np.ndarray, label: str = "target") -> np.ndarray:
    p = np.asarray(xyz_mm, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError(f"{label} 坐标无效: {xyz_mm}")
    if not (WORK_X_MM[0] <= p[0] <= WORK_X_MM[1]):
        raise ValueError(f"{label} X={p[0]:.1f} mm 超出安全工作区 {WORK_X_MM}")
    if not (WORK_Y_MM[0] <= p[1] <= WORK_Y_MM[1]):
        raise ValueError(f"{label} Y={p[1]:.1f} mm 超出安全工作区 {WORK_Y_MM}")
    if not (WORK_Z_MM[0] <= p[2] <= WORK_Z_MM[1]):
        raise ValueError(f"{label} Z={p[2]:.1f} mm 超出安全高度限制 {WORK_Z_MM}（防撞桌面底线 {Z_MIN_MM} mm）")
    return p


def load_calibrations(
    reg_path: Path = REG_PATH,
    tcp_path: Path = TCP_PATH,
    *,
    allow_nominal_tcp: bool = False,
) -> tuple[dict, dict, list[dict], list[dict]]:
    if not reg_path.is_file():
        raise FileNotFoundError(f"缺少正式外参 {reg_path}，请先运行 09D-通电标定验证.cmd")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    planes, poses, hashes = ar.geometry()
    if reg.get("inputs") != hashes:
        raise ValueError("当前桌面标定/模型与 arm_registration.json 哈希不一致")

    if tcp_path.is_file():
        tcp = json.loads(tcp_path.read_text(encoding="utf-8"))
        if tcp.get("inputs") != hashes:
            raise ValueError("当前桌面标定与 arm_tcp.json 哈希不一致")
    elif allow_nominal_tcp:
        Y = np.asarray(reg["carrier_from_tag"], dtype=float)
        tcp_gf = np.zeros(3)
        tcp_tag = Y[:3, :3].T @ (tcp_gf - Y[:3, 3])
        tcp = {
            "nominal_fallback": True,
            "tcp_in_gripperframe_mm": [0.0, 0.0, 0.0],
            "tcp_in_tag_mm": tcp_tag.tolist(),
            "grip_block_pct": 30.0,
            "recommended_open_pct": 75.0,
        }
    else:
        raise FileNotFoundError(f"缺少夹爪 TCP 标定 {tcp_path}，请先运行 10-夹爪中心标定.cmd")
    return reg, tcp, planes, poses


def scan_scene_dual_cam(
    caps: list,
    planes: list[dict],
    poses: list[dict],
    *,
    n_frames: int = 8,
    block_height_mm: float = 30.0,
    ring_height_mm: float = 50.0,
    airborne: bool = False,
) -> tuple[dict, list[np.ndarray]]:
    """Capture synchronized dual-world frames and robustly fuse red/green/blue blocks + tape ring."""
    samples: dict[str, list[dict]] = {k: [] for k in ("red_block", "green_block", "blue_block", "tape_ring")}
    last_procs: list[np.ndarray] = []

    for _ in range(15):
        if not all(c.grab() for c in caps) or not all(c.retrieve()[0] for c in caps):
            raise RuntimeError("双目刷新失败")
    for _ in range(n_frames):
        if not all(c.grab() for c in caps):
            raise RuntimeError("双世界相机取帧失败")
        imgs = [c.retrieve()[1] for c in caps]
        if any(im is None or im.shape[:2] != (480, 640) for im in imgs):
            raise RuntimeError("相机画面尺寸异常")
        res_w, _, proc_w, _ = loc.locate_from_plane(
            imgs[0], planes[0], block_height_mm=block_height_mm, ring_height_mm=ring_height_mm, servo_tag_id=0
        )
        res_a, _, proc_a, _ = loc.locate_from_plane(
            imgs[1], planes[1], block_height_mm=block_height_mm, ring_height_mm=ring_height_mm, servo_tag_id=0
        )
        last_procs = [proc_w, proc_a]
        hw = res_w.get("approximate_color_projections", {})
        ha = res_a.get("approximate_color_projections", {})
        for color in ("red", "green", "blue"):
            fused = loc._fuse_object(hw.get(color), ha.get(color), poses[0], poses[1], max_z_mm=180.0 if airborne else block_height_mm + 18.0)
            if fused is not None:
                samples[f"{color}_block"].append(fused)
        ring = loc._fuse_object(res_w.get("tape_ring"), res_a.get("tape_ring"), poses[0], poses[1], max_z_mm=ring_height_mm + 20.0)
        if ring is not None:
            samples["tape_ring"].append(ring)
        time.sleep(0.03)

    return fuse_scene_samples(samples, n_frames), last_procs


def fuse_scene_samples(samples: dict[str, list[dict]], n_frames: int) -> dict[str, dict]:
    """Use the same stereo and dispersion criteria for scans and rolling observations."""
    scene: dict[str, dict] = {}
    for key, items in samples.items():
        if len(items) < max(2, n_frames // 2):
            continue
        stereo_items = [x for x in items if x["method"] == "stereo_3d"]
        stereo_ok = len(stereo_items) >= max(2, n_frames // 2 + 1)
        # A stray stereo frame must not promote a monocular position to a 3D fix.
        use = stereo_items if stereo_ok else [x for x in items if x["method"] != "stereo_3d"]
        if not use:
            continue
        xy_med = np.median([x["xy_mm"] for x in use], axis=0)
        spread = float(np.max(np.linalg.norm(np.array([x["xy_mm"] for x in use])-xy_med,axis=1)))
        gaps = [x["ray_gap_mm"] for x in use if x.get("ray_gap_mm") is not None]
        xyz=np.asarray([x["xyz_mm"] for x in stereo_items],float) if stereo_ok else None
        scene[key] = {
            "xy_mm": [round(float(xy_med[0]), 2), round(float(xy_med[1]), 2)],
            "method": "stereo_3d" if stereo_ok else "mono_estimate",
            "xyz_mm": np.median(xyz,axis=0).round(2).tolist() if stereo_ok else None,
            "z_span_mm": round(float(np.ptp(xyz[:,2])),2) if stereo_ok else None,
            "stereo_xyz_samples_mm": xyz.tolist() if stereo_ok else [],
            "max_xy_deviation_mm": round(spread,2),
            "stereo_frames": len(stereo_items),
            "ray_gap_mm": round(float(np.median(gaps)), 2) if gaps else None,
            "frames": len(use),
        }
    return scene


def _z_span_ok(item: dict) -> bool:
    zs = item.get("z_span_mm")
    if zs is None or not np.isfinite(zs) or zs < 0:
        return False
    if zs <= gt.Z_SPAN_MM:
        return True
    # Allow a single noisy frame when >= 5 stereo samples have a tight trimmed Z span
    samples = item.get("stereo_xyz_samples_mm")
    if zs <= 10.0 and isinstance(samples, list) and len(samples) >= 5:
        z_vals = sorted(float(p[2]) for p in samples if len(p) >= 3 and np.isfinite(p[2]))
        if len(z_vals) >= 5 and (z_vals[-2] - z_vals[1]) <= gt.Z_SPAN_MM:
            return True
    return False


def require_stereo(item):
    if (not item or item.get("method")!="stereo_3d" or item.get("stereo_frames",0)<4
            or not np.isfinite(item["xyz_mm"]).all() or not _z_span_ok(item)
            or not np.isfinite(item["xy_mm"]).all() or not 0<=item["ray_gap_mm"]<=gt.STEREO_GAP_MM
            or not 0<=item["max_xy_deviation_mm"]<=gt.XY_SPREAD_MM):
        raise ValueError("双目定位不稳定，停止规划。请保持桌面无遮挡并重扫。")
    return np.asarray(item["xyz_mm"],float)


def cube_reference(item, height=30.0):
    """Only for a single layer on the registered desk. Silhouette depth is a consistency check."""
    xyz=require_stereo(item)
    if not 0.15*height <= xyz[2] <= 1.12*height:
        raise ValueError(f"双目 Z={xyz[2]:.1f} mm 不符合单层方块，请检查遮挡或堆叠")
    return np.array([xyz[0],xyz[1],height/2])


def lift_evidence(item, expected_xyz, contact, before_pct, after_pct):
    """Treat occlusion and monocular fallbacks as unknown, never as a success."""
    try:
        xyz=require_stereo(item)
    except ValueError:
        return "unknown"
    if xyz[2]<35:
        return "observed_low"
    if (contact and 10<=after_pct<=35 and abs(after_pct-before_pct)<=3
            and xyz[2]>55 and np.linalg.norm(xyz-np.asarray(expected_xyz))<=30):
        return "lift_supported"
    return "unknown"


def measure_visual_tcp(
    caps: list,
    planes: list[dict],
    poses: list[dict],
    tcp_in_tag_mm: np.ndarray,
    *,
    n_frames: int = 5,
    flush_frames: int = 5,
) -> dict | None:
    """Measure current TCP 3D desk coordinates directly from stereo ID 46 detections."""
    for _ in range(flush_frames):
        for c in caps:
            c.grab()
        time.sleep(0.015)
    tcps = []
    gaps = []
    for _ in range(n_frames):
        if not all(c.grab() for c in caps):
            continue
        imgs = [c.retrieve()[1] for c in caps]
        if any(im is None for im in imgs):
            continue
        _, pts, _ = zip(*(inspect_frame(im, p) for im, p in zip(imgs, planes)))
        if all(pt is not None for pt in pts):
            tag = loc.solve_servo_tag_stereo(pts[0], poses[0], pts[1], poses[1])
            if tag is not None and tag["ray_gap_mm"] <= 3.5:
                p_tcp = tag["center_xyz_mm"] + tag["R_desk_tag"] @ tcp_in_tag_mm
                tcps.append(p_tcp)
                gaps.append(float(tag["ray_gap_mm"]))
        time.sleep(0.025)
    if len(tcps) < 2:
        return None
    return {
        "tcp_xyz_mm": np.median(np.vstack(tcps), axis=0),
        "ray_gap_mm": float(np.median(gaps)),
        "frames": len(tcps),
    }


def _scene_obstacles(scene: dict, exclude_key: str) -> list[dict]:
    """Build 2.5D cylindrical obstacle list from other detected cubes and the 50 mm tape ring."""
    obs = []
    for k, info in scene.items():
        if k == exclude_key:
            continue
        if k == "tape_ring":
            obs.append({"name": k, "xy": info["xy_mm"], "radius_mm": 50.0, "height_mm": 54.0})
        elif k.endswith("_block"):
            obs.append({"name": k, "xy": info["xy_mm"], "radius_mm": 22.0, "height_mm": 34.0})
    return obs


def _check_tag_visibility(q_model_deg: np.ndarray, reg: dict, poses: list[dict] | None, arm: kin.Arm) -> int:
    """Count how many calibrated world cameras (0..2) clearly see ID 46 inside (640, 480)."""
    if not poses:
        return 0
    X = np.asarray(reg["desk_from_base"], dtype=float)
    Y = np.asarray(reg["carrier_from_tag"], dtype=float)
    T_dt = X @ arm.forward(q_model_deg) @ Y
    p_tag = T_dt[:3, 3]
    n_tag = T_dt[:3, 2]
    vis = 0
    for pose in poses:
        cam_pos = np.asarray(pose["cam_pos_mm"], dtype=float)
        view_dir = cam_pos - p_tag
        view_dir = view_dir / max(1e-6, float(np.linalg.norm(view_dir)))
        if float(np.dot(n_tag, view_dir)) < 0.25:
            continue
        cam_pt = pose["R"] @ p_tag + pose["tvec"].ravel()
        if cam_pt[2] <= 10.0:
            continue
        uv = (pose["K"] @ cam_pt)[:2] / cam_pt[2]
        if 25.0 <= uv[0] <= 615.0 and 25.0 <= uv[1] <= 455.0:
            vis += 1
    return vis


def _min_obstacle_clearance(
    p_grasp: np.ndarray,
    p_pre: np.ndarray,
    T_dg: np.ndarray,
    obstacles: list[dict] | None,
) -> float:
    """Estimate signed clearance (mm) between open jaws / approach corridor and scene obstacles."""
    if not obstacles:
        return 999.0
    vz = T_dg[:3, 2]  # Jaw opening axis (moving jaw swings toward +vz, fixed jaw on -vz)
    vx = T_dg[:3, 0]
    probe_pts = [
        p_grasp + 34.0 * vz,          # open moving jaw cheek
        p_grasp - 18.0 * vz,          # fixed jaw cheek
        p_grasp - 25.0 * vx + 25.0 * vz,  # gripper body above open jaw
        0.5 * (p_grasp + p_pre),      # midpoint of approach corridor
    ]
    min_clr = 999.0
    for ob in obstacles:
        oxy = np.asarray(ob["xy"], dtype=float)
        r_ob = float(ob["radius_mm"])
        h_ob = float(ob["height_mm"])
        for pt in probe_pts:
            if pt[2] <= h_ob + 8.0:
                clr = float(np.linalg.norm(pt[:2] - oxy)) - (r_ob + 10.0)
                min_clr = min(min_clr, clr)
    return min_clr


def generate_grasp_candidates(
    target_xy: list[float] | np.ndarray,
    reg: dict,
    tcp_cfg: dict,
    arm: kin.Arm,
    limits_model_deg: tuple[np.ndarray, np.ndarray],
    *,
    target_z: float = GRASP_Z_MM,
    pitches: tuple[float, ...] = BLOCK_PITCHES,
    rolls: tuple[float, ...] = BLOCK_ROLLS,
    backoff_mm: float = PREGRASP_BACKOFF_MM,
    min_pre_z: float = PREGRASP_MIN_Z_MM,
    obstacles: list[dict] | None = None,
    poses: list[dict] | None = None,
    q_seed=None,
) -> list[dict]:
    """Generate and rank reachable (pitch, roll) gripper pose candidates with collision & visibility scoring."""
    X = np.asarray(reg["desk_from_base"], dtype=float)
    tcp_gf = np.asarray(tcp_cfg["tcp_in_gripperframe_mm"], dtype=float)
    cached = reg["cached"]
    p_target = validate_desk_target([float(target_xy[0]), float(target_xy[1]), float(target_z)], "grasp_target")

    candidates: list[dict] = []
    for p_deg in pitches:
        for r_deg in rolls:
            sol_g = arm.solve_ik_desk(
                p_target,
                X,
                tcp_in_gf_mm=tcp_gf,
                pitch_deg=p_deg,
                roll_deg=r_deg,
                q_init_model_deg=q_seed,
                limits_model_deg=limits_model_deg,
            )
            if not sol_g["ok"] or sol_g["pos_err_mm"] > 1.5:
                continue
            approach_axis = sol_g["T_desk_gf"][:3, 0]
            p_pre = p_target - backoff_mm * approach_axis
            p_pre[2] = max(float(p_pre[2]), float(min_pre_z))
            try:
                p_pre = validate_desk_target(p_pre, "pre_grasp")
            except ValueError:
                continue
            sol_pre = arm.solve_ik_desk(
                p_pre,
                X,
                tcp_in_gf_mm=tcp_gf,
                pitch_deg=p_deg,
                roll_deg=r_deg,
                q_init_model_deg=sol_g["q_model_deg"],
                limits_model_deg=limits_model_deg,
            )
            if not sol_pre["ok"] or sol_pre["pos_err_mm"] > 1.5:
                continue

            clr_mm = _min_obstacle_clearance(p_target, p_pre, sol_g["T_desk_gf"], obstacles)
            collision_free = bool(clr_mm >= 0.0)
            vis_cams = _check_tag_visibility(sol_pre["q_model_deg"], reg, poses, arm)
            J_lin, _ = arm.tcp_jacobian_desk(sol_g["q_model_deg"], X, tcp_gf)
            min_sv = float(np.linalg.svd(J_lin, compute_uv=False)[-1])
            min_margin = min(float(sol_g["margin_deg"]), float(sol_pre["margin_deg"]))

            score = (
                1.0 * min(min_margin, 35.0)
                + 0.35 * float(p_deg)
                + (8.0 if abs(r_deg) < 1e-3 else 0.0)
                + 6.0 * vis_cams
                + 0.25 * min(min_sv, 60.0)
                + 0.3 * min(max(clr_mm, -50.0), 40.0)
                - (200.0 if not collision_free else 0.0)
            )
            candidates.append(
                {
                    "pitch_deg": float(p_deg),
                    "roll_deg": float(r_deg),
                    "score": round(score, 2),
                    "collision_free": collision_free,
                    "min_clearance_mm": round(clr_mm, 1),
                    "tag_visible_cams": vis_cams,
                    "margin_deg": round(min_margin, 1),
                    "manipulability_sv": round(min_sv, 1),
                    "ik_err_mm": float(max(sol_g["pos_err_mm"], sol_pre["pos_err_mm"])),
                    "p_pre_mm": p_pre.tolist(),
                    "q_pre_model_deg": sol_pre["q_model_deg"].tolist(),
                    "q_pre_lerobot_deg": kin.model_to_lerobot_deg(sol_pre["q_model_deg"], cached).tolist(),
                    "q_grasp_model_deg": sol_g["q_model_deg"].tolist(),
                    "q_grasp_lerobot_deg": kin.model_to_lerobot_deg(sol_g["q_model_deg"], cached).tolist(),
                }
            )
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates


def _choose_grasp_and_approach(
    target_xy: list[float] | np.ndarray,
    target_z: float,
    pitches: tuple[float, ...],
    reg: dict,
    tcp_cfg: dict,
    arm: kin.Arm,
    limits_model_deg: tuple[np.ndarray, np.ndarray],
    *,
    rolls: tuple[float, ...] = BLOCK_ROLLS,
    backoff_mm: float = PREGRASP_BACKOFF_MM,
    min_pre_z: float = PREGRASP_MIN_Z_MM,
    obstacles: list[dict] | None = None,
    poses: list[dict] | None = None,
    q_seed=None,
) -> tuple[dict, np.ndarray, tuple[float, ...], float, list[dict]]:
    """Select the highest-scoring collision-free (pitch, roll) candidate."""
    cands = generate_grasp_candidates(
        target_xy,
        reg,
        tcp_cfg,
        arm,
        limits_model_deg,
        target_z=target_z,
        pitches=pitches,
        rolls=rolls,
        backoff_mm=backoff_mm,
        min_pre_z=min_pre_z,
        obstacles=obstacles,
        poses=poses,
        q_seed=q_seed,
    )
    cands = [c for c in cands if c["collision_free"]]
    if not cands:
        raise ValueError(f"目标 ({target_xy[0]:.1f}, {target_xy[1]:.1f}, {target_z:.1f}) 无可达夹爪候选姿态")
    best = cands[0]
    p_pre = np.asarray(best["p_pre_mm"], dtype=float)
    matched_pitches = (float(best["pitch_deg"]),) + tuple(p for p in pitches if p != best["pitch_deg"])
    return best, p_pre, matched_pitches, float(best["roll_deg"]), cands


def plan_pick_and_place(
    block_xy: list[float] | np.ndarray,
    ring_xy: list[float] | np.ndarray | None,
    reg: dict,
    tcp_cfg: dict,
    arm: kin.Arm,
    limits_model_deg: tuple[np.ndarray, np.ndarray],
    *,
    hover_only: bool = False,
    obstacles: list[dict] | None = None,
    poses: list[dict] | None = None,
    q_seed_model_deg=None,
) -> list[dict]:
    """Plan validated IK waypoints using top-ranked grasp pose candidates."""
    X = np.asarray(reg["desk_from_base"], dtype=float)
    tcp_gf = np.asarray(tcp_cfg["tcp_in_gripperframe_mm"], dtype=float)
    cached = reg["cached"]
    open_pct = float(tcp_cfg.get("recommended_open_pct", 75.0))
    close_pct = float(max(0.0, float(tcp_cfg.get("grip_block_pct", 30.0)) - 6.0))

    bx, by = float(block_xy[0]), float(block_xy[1])
    best_blk, p_pre_block, blk_pitches, blk_roll, blk_cands = _choose_grasp_and_approach(
        [bx, by], GRASP_Z_MM, BLOCK_PITCHES, reg, tcp_cfg, arm, limits_model_deg,
        rolls=BLOCK_ROLLS, obstacles=obstacles, poses=poses, q_seed=q_seed_model_deg,
    )
    p_transit_block = [float(p_pre_block[0]), float(p_pre_block[1]), TRANSIT_Z_MM]

    p_hover_ring = None
    ring_pitches = RING_PITCHES
    ring_roll = 0.0
    if ring_xy is not None:
        rx, ry = float(ring_xy[0]), float(ring_xy[1])
        _, p_pre_ring, ring_pitches, ring_roll, _ = _choose_grasp_and_approach(
            [rx, ry], RING_DROP_Z_MM, RING_PITCHES, reg, tcp_cfg, arm, limits_model_deg,
            rolls=(0.0,), backoff_mm=55.0, min_pre_z=RING_HOVER_Z_MM, poses=poses,
        )
        p_hover_ring = p_pre_ring.tolist()

    raw_specs: list[dict] = []
    if hover_only:
        raw_specs.append(
            {
                "name": "block_pregrasp",
                "xyz_mm": p_pre_block.tolist(),
                "jaw_pct": open_pct,
                "pitches": blk_pitches,
                "roll_deg": blk_roll,
                "visual_trim": True,
                "pause_s": 2.0,
                "candidate_count": len(blk_cands),
                "candidate_score": best_blk["score"],
            }
        )
        if p_hover_ring is not None:
            raw_specs.append(
                {
                    "name": "ring_hover",
                    "xyz_mm": p_hover_ring,
                    "jaw_pct": open_pct,
                    "pitches": ring_pitches,
                    "roll_deg": ring_roll,
                    "visual_trim": True,
                    "pause_s": 2.0,
                }
            )
    else:
        if ring_xy is None or p_hover_ring is None:
            raise ValueError("完整抓放模式需要检测到胶带圈位置")
        rx, ry = float(ring_xy[0]), float(ring_xy[1])
        raw_specs.extend(
            [
                {"name": "safe_transit", "xyz_mm": p_transit_block, "jaw_pct": open_pct, "pitches": blk_pitches, "roll_deg": blk_roll},
                {"name": "pre_grasp_approach", "xyz_mm": p_pre_block.tolist(), "jaw_pct": open_pct, "pitches": blk_pitches, "roll_deg": blk_roll, "visual_trim": True, "candidate_count": len(blk_cands), "candidate_score": best_blk["score"]},
                {"name": "grasp_advance", "xyz_mm": [bx, by, GRASP_Z_MM], "jaw_pct": open_pct, "pitches": blk_pitches, "roll_deg": blk_roll, "use_hover_ff": True},
                {"name": "close_jaw", "action": "jaw", "jaw_pct": close_pct, "hold_s": 0.45},
                {"name": "lift_clear", "xyz_mm": p_transit_block, "jaw_pct": close_pct, "pitches": blk_pitches, "roll_deg": blk_roll},
                {"name": "ring_hover", "xyz_mm": p_hover_ring, "jaw_pct": close_pct, "pitches": ring_pitches, "roll_deg": ring_roll, "visual_trim": True},
                {"name": "ring_drop", "xyz_mm": [rx, ry, RING_DROP_Z_MM], "jaw_pct": close_pct, "pitches": ring_pitches, "roll_deg": ring_roll, "use_hover_ff": True},
                {"name": "open_jaw", "action": "jaw", "jaw_pct": open_pct, "hold_s": 0.35},
                {"name": "ring_retreat", "xyz_mm": p_hover_ring, "jaw_pct": open_pct, "pitches": ring_pitches, "roll_deg": ring_roll},
            ]
        )

    planned: list[dict] = []
    q_prev = q_seed_model_deg
    for spec in raw_specs:
        if spec.get("action") == "jaw":
            planned.append(dict(spec))
            continue
        p = validate_desk_target(spec["xyz_mm"], spec["name"])
        sol = arm.solve_ik_desk(
            p,
            X,
            tcp_in_gf_mm=tcp_gf,
            pitch_deg=None,
            pitch_candidates=spec["pitches"],
            roll_deg=float(spec.get("roll_deg", 0.0)),
            q_init_model_deg=q_prev,
            limits_model_deg=limits_model_deg,
        )
        if not sol["ok"] or sol["pos_err_mm"] > 1.5:
            raise ValueError(f"路径点 {spec['name']} {p.tolist()} 逆运动学不可达: err={sol['pos_err_mm']:.2f} mm")
        q_prev = sol["q_model_deg"]
        reg_offs = np.asarray(reg.get("midpoint_offsets_deg", kin.midpoint_offsets_deg(cached)), dtype=float)
        q_lr = sol["q_model_deg"] - reg_offs
        planned.append(
            {
                **spec,
                "xyz_mm": p.tolist(),
                "q_model_deg": sol["q_model_deg"].tolist(),
                "q_lerobot_deg": q_lr.tolist(),
                "ik_err_mm": float(sol["pos_err_mm"]),
                "pitch_deg": float(sol["pitch_deg"]),
                "roll_deg": float(sol["roll_deg"]),
                "margin_deg": float(sol["margin_deg"]),
            }
        )
    return planned


def settle_encoder_droop(
    q_des_lr5: list[float] | np.ndarray,
    jaw_pct: float,
    read_obs6: Callable[[], np.ndarray],
    send_cmd6: Callable[[np.ndarray], None],
    *,
    lo_lr5: np.ndarray,
    hi_lr5: np.ndarray,
    tol_deg: float = DROOP_TOL_DEG,
    max_iters: int = 32,
    dt_s: float = 0.10,
) -> dict:
    """Outer-loop integral trim eliminating steady-state P-controller gravity sag without overshoot."""
    q_des = np.asarray(q_des_lr5, dtype=float)
    trim = np.zeros(5, dtype=float)
    stable_hits = 0
    err = np.zeros(5, dtype=float)

    for it in range(1, max_iters + 1):
        t0 = time.monotonic()
        obs6 = np.asarray(read_obs6(), dtype=float)
        err = q_des - obs6[:5]
        if float(np.max(np.abs(err))) <= tol_deg:
            stable_hits += 1
            if stable_hits >= 3:
                return {
                    "converged": True,
                    "iters": it,
                    "final_err_deg": err.tolist(),
                    "max_err_deg": float(np.max(np.abs(err))),
                    "trim_deg": trim.tolist(),
                }
        else:
            stable_hits = 0
            step = np.clip(DROOP_STEP_GAIN * err, -DROOP_STEP_CLIP_DEG, DROOP_STEP_CLIP_DEG)
            trim = np.clip(trim + step, -DROOP_MAX_TRIM_DEG, DROOP_MAX_TRIM_DEG)
            cmd5 = np.clip(q_des + trim, lo_lr5, hi_lr5)
            send_cmd6(np.append(cmd5, float(jaw_pct)))
        if dt_s > 0:
            time.sleep(max(0.0, dt_s - (time.monotonic() - t0)))

    return {
        "converged": False,
        "iters": max_iters,
        "final_err_deg": err.tolist(),
        "max_err_deg": float(np.max(np.abs(err))),
        "trim_deg": trim.tolist(),
    }


def visual_hover_trim(
    desired_xyz_mm: list[float] | np.ndarray,
    jaw_pct: float,
    reg: dict,
    tcp_cfg: dict,
    arm: kin.Arm,
    limits_model_deg: tuple[np.ndarray, np.ndarray],
    measure_tcp_fn: Callable[[], dict | None],
    move_and_settle_fn: Callable[[np.ndarray, float], None],
    *,
    pitches: tuple[float, ...] = (65.0, 58.0, 50.0, 42.0),
    roll_deg: float = 0.0,
    q_seed_model_deg=None,
    max_iters: int = 2,
) -> dict:
    """Iterative stereo ID 46 visual servoing trim at a hover point."""
    p_des = np.asarray(desired_xyz_mm, dtype=float)
    X = np.asarray(reg["desk_from_base"], dtype=float)
    tcp_gf = np.asarray(tcp_cfg["tcp_in_gripperframe_mm"], dtype=float)
    cached = reg["cached"]
    reg_offs = np.asarray(reg.get("midpoint_offsets_deg", kin.midpoint_offsets_deg(cached)), dtype=float)

    accum_delta = np.zeros(3, dtype=float)
    q_curr = q_seed_model_deg
    history = []

    verified = False
    for it in range(max_iters+1):
        vis = measure_tcp_fn()
        if vis is None:
            history.append({"iter": it + 1, "status": "tag_not_visible"})
            break
        p_vis = np.asarray(vis["tcp_xyz_mm"], dtype=float)
        delta = p_des - p_vis
        dist = float(np.linalg.norm(delta))
        history.append({"iter": it + 1, "measured_xyz_mm": p_vis.tolist(), "err_mm": dist})
        if dist <= VISUAL_TOL_MM:
            verified = True
            break
        if dist > VISUAL_OUTLIER_MM:
            history[-1]["status"] = "outlier_ignored"
            break
        if it==max_iters:
            verified = dist<=4.0
            break
        step = delta * min(1.0, VISUAL_TRIM_MAX_MM / max(dist, 1e-6))
        cand_delta = accum_delta + step
        cand_norm = float(np.linalg.norm(cand_delta))
        if cand_norm > VISUAL_TRIM_MAX_MM:
            cand_delta = cand_delta * (VISUAL_TRIM_MAX_MM / cand_norm)
        corrected_target = validate_desk_target(p_des + cand_delta, "visual_trim")
        sol = arm.solve_ik_desk(
            corrected_target,
            X,
            tcp_in_gf_mm=tcp_gf,
            pitch_deg=None,
            pitch_candidates=pitches,
            roll_deg=roll_deg,
            q_init_model_deg=q_curr,
            limits_model_deg=limits_model_deg,
        )
        if not sol["ok"]:
            history[-1]["status"] = "ik_rejected"
            break
        accum_delta = cand_delta
        q_curr = sol["q_model_deg"]
        q_lr = q_curr - reg_offs
        settled=move_and_settle_fn(q_lr, jaw_pct)
        if settled is not None and not settled["converged"]:
            history[-1]["status"]="not_settled"
            break

    return {
        "feedforward_xyz_mm": accum_delta.tolist(),
        "verified": verified,
        "q_model_deg": q_curr.tolist() if q_curr is not None else None,
        "history": history,
    }


def _move_smooth_live(
    follower,
    q_target_lr5: np.ndarray,
    jaw_pct: float,
    *,
    max_speed_deg_s: float = DEFAULT_SPEED_DEG_S,
    fps: float = 50.0,
) -> None:
    obs0 = np.asarray(vp._action_dict_to_vec(follower.get_observation()), dtype=float)
    tgt6 = np.append(np.asarray(q_target_lr5, dtype=float), float(jaw_pct))
    max_delta = float(np.max(np.abs(tgt6[:5] - obs0[:5])))
    jaw_delta = abs(tgt6[5] - obs0[5])
    if not np.isfinite(max_speed_deg_s) or max_speed_deg_s<=0:
        raise ValueError("Invalid speed")
    # Peak derivative of the cosine blend is pi/2 times its mean speed.
    duration = max(0.45, np.pi/2 * max_delta / max_speed_deg_s, np.pi/2 * jaw_delta / 120.0)
    steps = max(1, int(np.ceil(duration * fps)))
    period = 1.0 / fps
    for k in range(1, steps + 1):
        t0 = time.monotonic()
        # Smooth cosine easing (zero velocity at start and end)
        s = 0.5 * (1.0 - np.cos(np.pi * k / steps))
        cmd = (1.0 - s) * obs0 + s * tgt6
        follower.send_action(vp._vec_to_action_dict(cmd.tolist()))
        time.sleep(max(0.0, period - (time.monotonic() - t0)))


