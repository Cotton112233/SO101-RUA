"""Automated hands-free multi-pose self-calibration for SO-101 + dual world cameras.

Drives COM8 smoothly across 18 pre-verified safe aerial poses (Z >= 60 mm, strictly inside
both world & aux camera FOVs, spanning X/Y/Z, pitch, and wide wrist roll), collects
stationary 10-frame stereo ID 46 + encoder readings at each pose, evaluates against the
existing registration, refits with full LOOCV, optionally promotes to
`calibration/arm_registration.json` (backing up prior version to `calibration/history/`),
and verifies 4 independent closed-loop target poses with anti-windup droop control.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import time

import cv2 as cv
import numpy as np

import arm_registration as ar
from check_gripper_tag import inspect_frame
from check_joints import PROJECT
import grasp_demo as gd
import kinematics as kin
import locate as loc
from register_arm import save
import verify_powered as vp

REG_PATH = PROJECT / "calibration" / "arm_registration.json"
AUX_PLANE_PATH = PROJECT / "calibration" / "aux_plane.json"
HISTORY_DIR = PROJECT / "calibration" / "history"
AUTO_DIAG_DIR = PROJECT / "diagnostics" / "auto_calibration"

# 18 diverse safe aerial poses (all Z >= 60 mm, Y <= +50 mm clear of top tape ring, X >= -60 mm clear of lamp)
# Format: (name, [X, Y, Z]_mm, pitch_deg, roll_deg)
AUTO_POSE_SPECS: list[tuple[str, list[float], float, float]] = [
    ("C01_center_mid",     [-15.0,   0.0,  82.0], 35.0,   0.0),
    ("C02_center_low",     [-10.0,   0.0,  62.0], 45.0,   0.0),
    ("C03_center_high",    [-20.0,   5.0, 108.0], 22.0,   0.0),
    ("C04_near_plusY",     [ 18.0,  38.0,  72.0], 48.0,   0.0),
    ("C05_mid_plusY",      [-18.0,  42.0,  76.0], 42.0,   0.0),
    ("C06_far_plusY",      [-52.0,  35.0,  88.0], 32.0,   0.0),
    ("C07_near_minusY",    [ 18.0, -48.0,  72.0], 48.0,   0.0),
    ("C08_mid_minusY",     [-20.0, -52.0,  78.0], 40.0,   0.0),
    ("C09_far_minusY",     [-55.0, -32.0,  88.0], 30.0,   0.0),
    ("C10_far_center",     [-60.0,   0.0,  86.0], 28.0,   0.0),
    ("C11_steep_center",   [  8.0,  -5.0,  62.0], 54.0,   0.0),
    ("C12_flat_center",    [-35.0,   8.0, 105.0], 16.0,   0.0),
    ("C13_roll_p25_mid",   [-18.0,  -8.0,  84.0], 35.0,  25.0),
    ("C14_roll_m18_mid",   [-18.0,  -8.0,  84.0], 35.0, -18.0),
    ("C15_roll_p35_far",   [-40.0,  15.0,  90.0], 30.0,  35.0),
    ("C16_roll_m22_far",   [-40.0, -10.0,  90.0], 30.0, -22.0),
    ("C17_roll_p22_low",   [  5.0,  25.0,  68.0], 46.0,  22.0),
    ("C18_roll_m16_low",   [  5.0, -15.0,  68.0], 46.0, -16.0),
]

VERIFY_SPECS: list[tuple[str, list[float], float, float]] = [
    ("V1_center_low",   [  0.0,  10.0, 68.0], 45.0,   0.0),
    ("V2_minusY_mid",   [-30.0, -40.0, 78.0], 38.0,   0.0),
    ("V3_far_center",   [-50.0,  12.0, 86.0], 32.0,   0.0),
    ("V4_rolled_check", [-12.0, -15.0, 82.0], 38.0,  18.0),
]


def plan_safe_auto_poses(reg: dict, poses: list[dict], specs=AUTO_POSE_SPECS) -> list[dict]:
    """Pre-verify IK reachability, joint margin >= 15 deg, and dual-cam ID 46 FOV for every pose."""
    arm = kin.Arm()
    X = np.asarray(reg["desk_from_base"], dtype=float)
    Y = np.asarray(reg["carrier_from_tag"], dtype=float)
    cached = reg["cached"]
    reg_offs = np.asarray(reg.get("midpoint_offsets_deg", kin.midpoint_offsets_deg(cached)), dtype=float)
    limits = kin.calibrated_model_limits_deg(cached, arm, margin_deg=3.0)

    planned: list[dict] = []
    for name, xyz, pitch, roll in specs:
        gd.validate_desk_target(xyz, name)
        sol = arm.solve_ik_desk(xyz, X, pitch_deg=pitch, roll_deg=roll, limits_model_deg=limits)
        if not sol["ok"] or sol["pos_err_mm"] > 0.1 or sol["margin_deg"] < 15.0:
            raise ValueError(f"姿态 {name} 未通过 IK/余量安全检查: ok={sol['ok']}, err={sol['pos_err_mm']:.3f}, margin={sol['margin_deg']:.1f}")
        T_dt = sol["T_desk_gf"] @ Y
        p_tag = T_dt[:3, 3]
        n_tag = T_dt[:3, 2]
        cam_uvs = {}
        for role, pose in zip(ar.ROLES, poses):
            cpos = np.asarray(pose["cam_pos_mm"], dtype=float)
            vdir = (cpos - p_tag) / np.linalg.norm(cpos - p_tag)
            dot = float(np.dot(n_tag, vdir))
            cp = pose["R"] @ p_tag + pose["tvec"].ravel()
            uv = (pose["K"] @ cp)[:2] / cp[2]
            if not (35.0 <= uv[0] <= 605.0 and 35.0 <= uv[1] <= 445.0 and dot >= 0.35):
                raise ValueError(
                    f"姿态 {name} 在 {role} 相机视野或视角不达标: uv=({uv[0]:.1f},{uv[1]:.1f}), dot={dot:.2f}"
                )
            cam_uvs[role] = [round(float(uv[0]), 1), round(float(uv[1]), 1), round(dot, 2)]

        planned.append(
            {
                "name": name,
                "xyz_mm": xyz,
                "pitch_deg": pitch,
                "roll_deg": roll,
                "q_model_deg": sol["q_model_deg"].tolist(),
                "q_lerobot_deg": (sol["q_model_deg"] - reg_offs).tolist(),
                "margin_deg": round(float(sol["margin_deg"]), 1),
                "cam_uvs": cam_uvs,
            }
        )
    return planned


def _capture_stationary_pose(
    follower,
    caps: list,
    planes: list[dict],
    poses: list[dict],
    *,
    n_frames: int = 10,
    flush_frames: int = 5,
    return_last_imgs: bool = False,
) -> dict | None:
    """Flush stale camera buffers, then capture a stationary window of encoders + stereo ID 46."""
    for _ in range(flush_frames):
        for c in caps:
            c.grab()
        time.sleep(0.015)

    qs, uvs = [], []
    last_imgs = None
    for _ in range(n_frames):
        if not all(c.grab() for c in caps):
            continue
        imgs = [c.retrieve()[1] for c in caps]
        last_imgs = imgs
        obs = vp._action_dict_to_vec(follower.get_observation())
        _, pts, _ = zip(*(inspect_frame(im, p) for im, p in zip(imgs, planes)))
        if all(pt is not None for pt in pts):
            qs.append(obs[:5])
            uvs.append(np.stack(pts))
        time.sleep(0.035)
    if len(qs) < 6:
        return None
    qs_arr = np.asarray(qs, dtype=float)
    uv_arr = np.asarray(uvs, dtype=float)
    if float(np.ptp(qs_arr, axis=0).max()) > 0.6:
        return None
    q_med = np.median(qs_arr, axis=0)
    uv_med = np.median(uv_arr, axis=0)
    tag = loc.solve_servo_tag_stereo(uv_med[0], poses[0], uv_med[1], poses[1])
    if tag is None or tag["ray_gap_mm"] > 2.5 or abs(tag["measured_size_mm"] - 20.0) > 2.5:
        return None
    out = {
        "q_deg": q_med.tolist(),
        "rectified_px": uv_med.tolist(),
        "corners_mm": tag["corners_3d_mm"].tolist(),
        "center_mm": tag["center_xyz_mm"].tolist(),
        "measured_tag_mm": float(tag["measured_size_mm"]),
        "gap_mm": float(tag["ray_gap_mm"]),
        "frames": len(qs),
        "joint_span_deg": np.ptp(qs_arr, axis=0).tolist(),
    }
    if return_last_imgs:
        out["_imgs"] = last_imgs
    return out


def _eval_rows(rows: list[dict], X: np.ndarray, Y: np.ndarray, offsets: np.ndarray, poses: list[dict], carrier: str = "gripperframe") -> dict:
    shifted = [dict(r, q_deg=(np.asarray(r["q_deg"], float) + offsets).tolist()) for r in rows]
    s = ar.score(shifted, poses, X, Y, carrier)
    fk, _, xyz = ar.data(shifted, carrier)
    pred = ar.predict(fk, X, Y)
    diff = (pred - xyz).mean(axis=1)
    return {
        "n": len(rows),
        "center_rms_mm": s["center_rms_mm"],
        "center_median_mm": s["center_median_mm"],
        "center_max_mm": s["center_max_mm"],
        "corner_rms_px": s["corner_rms_px"],
        "xy_rms_mm": float(np.sqrt(np.mean(np.sum(diff[:, :2] ** 2, axis=1)))),
        "z_rms_mm": float(np.sqrt(np.mean(diff[:, 2] ** 2))),
        "mean_dxyz_mm": diff.mean(axis=0).tolist(),
        "center_errors_mm": s["center_errors_mm"],
    }


def _fit_with_loocv(rows: list[dict], offsets: np.ndarray, poses: list[dict]) -> dict:
    shifted = [dict(r, q_deg=(np.asarray(r["q_deg"], float) + offsets).tolist()) for r in rows]
    fit_res = ar.fit(shifted, poses)
    loo_errs = []
    for k in range(len(shifted)):
        mk = ar.fit(shifted[:k] + shifted[k + 1 :], poses)
        sk = ar.score([shifted[k]], poses, np.asarray(mk["desk_from_base"]), np.asarray(mk["carrier_from_tag"]), mk["carrier"])
        loo_errs.append(float(sk["center_errors_mm"][0]))
    return {
        "fit": fit_res,
        "loocv": {
            "n": len(loo_errs),
            "center_rms_mm": float(np.sqrt(np.mean(np.square(loo_errs)))),
            "center_max_mm": float(max(loo_errs)),
            "center_errors_mm": loo_errs,
        },
    }


def _fit_residual_joint_offsets(rows: list[dict], base_offsets: np.ndarray, poses: list[dict]) -> dict:
    """Test whether small residual homing zero-offsets (lift, elbow, wrist_flex) improve LOOCV."""
    # Coordinate-descent polish on (shoulder_lift, elbow_flex, wrist_flex) bounded within +-3.0 deg
    best_dq = np.zeros(5, dtype=float)
    best_m = ar.fit([dict(r, q_deg=(np.asarray(r["q_deg"], float) + base_offsets).tolist()) for r in rows], poses)
    best_px = float(best_m["train"]["corner_rms_px"])

    for step in (0.6, 0.25, 0.10):
        improved = True
        while improved:
            improved = False
            for axis in (1, 2, 3):  # shoulder_lift, elbow_flex, wrist_flex
                for sgn in (-1.0, 1.0):
                    cand_dq = best_dq.copy()
                    cand_dq[axis] += sgn * step
                    if abs(cand_dq[axis]) > 3.0:
                        continue
                    offs = base_offsets + cand_dq
                    try:
                        m = ar.fit([dict(r, q_deg=(np.asarray(r["q_deg"], float) + offs).tolist()) for r in rows], poses)
                    except ValueError:
                        continue
                    px = float(m["train"]["corner_rms_px"])
                    if px < best_px - 0.005:
                        best_px, best_dq, best_m = px, cand_dq, m
                        improved = True

    # Strict LOOCV at best_dq (note: evaluating fixed offset generalization across folds)
    res_fixed_dq = _fit_with_loocv(rows, base_offsets + best_dq, poses)
    return {
        "delta_q_deg": best_dq.tolist(),
        "total_offsets_deg": (base_offsets + best_dq).tolist(),
        "fit": res_fixed_dq["fit"],
        "loocv": res_fixed_dq["loocv"],
    }


def run_auto_calibrate(*, dry_run: bool = False, speed_deg_s: float = 28.0) -> dict:
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    planes, poses, hashes = ar.geometry()
    if reg.get("inputs") != hashes:
        raise ValueError("当前桌面标定与 arm_registration.json 哈希不一致")

    planned_cal = plan_safe_auto_poses(reg, poses, AUTO_POSE_SPECS)
    planned_ver = plan_safe_auto_poses(reg, poses, VERIFY_SPECS)
    print(f"离线安全预检通过: 校准点 {len(planned_cal)} 组 + 独立复核点 {len(planned_ver)} 组（全部 Z>=62mm 且双目居中可见）")
    if dry_run:
        for p in planned_cal:
            print(f"  {p['name']:18s} xyz={p['xyz_mm']} p={p['pitch_deg']}° r={p['roll_deg']}° margin={p['margin_deg']}° cams={p['cam_uvs']}")
        return {"dry_run": True, "cal_count": len(planned_cal), "ver_count": len(planned_ver)}

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    cached = reg["cached"]
    base_offsets = kin.midpoint_offsets_deg(cached)
    arm = kin.Arm()
    caps = [loc.open_camera(r)[0] for r in ar.ROLES]
    follower = SO101Follower(
        SO101FollowerConfig(
            port="COM8",
            id="my_awesome_follower_arm",
            use_degrees=True,
            max_relative_target=None,
            disable_torque_on_disconnect=True,
        )
    )
    powered = False
    park_obs = None
    captured: list[dict] = []
    verify_results: list[dict] = []

    try:
        follower.bus.connect()
        vp.verify_bus_calibration(follower.bus, cached, "COM8")
        park_obs = np.asarray(vp._raw_dict_to_vec(follower.bus.sync_read("Present_Position", num_retry=1)), dtype=float)
        jaw_hold = float(park_obs[5])
        print(f"已连接 COM8，初始停靠角: {np.round(park_obs, 2).tolist()}")

        follower.configure()
        powered = True
        follower.send_action(vp._vec_to_action_dict(park_obs.tolist()))
        time.sleep(0.3)

        # Phase 1: Autonomous 18-pose capture
        for idx, p in enumerate(planned_cal, 1):
            gd._move_smooth_live(follower, np.asarray(p["q_lerobot_deg"], dtype=float), jaw_hold, max_speed_deg_s=speed_deg_s)
            time.sleep(0.55)
            row = _capture_stationary_pose(follower, caps, planes, poses, n_frames=10)
            if row is None:
                print(f"  [{idx:02d}/{len(planned_cal)}] {p['name']} 跳过（视觉不稳定或遮挡）")
                continue
            row["name"] = p["name"]
            row["cmd_xyz_mm"] = p["xyz_mm"]
            row["cmd_pitch_deg"] = p["pitch_deg"]
            row["cmd_roll_deg"] = p["roll_deg"]
            captured.append(row)
            print(
                f"  [{idx:02d}/{len(planned_cal)}] {p['name']:18s} OK | "
                f"tag=({row['center_mm'][0]:+5.1f},{row['center_mm'][1]:+5.1f},{row['center_mm'][2]:+5.1f}) "
                f"gap={row['gap_mm']:.2f}mm size={row['measured_tag_mm']:.2f}mm span={max(row['joint_span_deg']):.2f}°"
            )

        if len(captured) < 12:
            raise RuntimeError(f"有效采点数不足 ({len(captured)} < 12)，中止校准")

        # Phase 2: Offline comparison & promotion decision BEFORE Phase 3 live verification!
        old_X = np.asarray(reg["desk_from_base"], dtype=float)
        old_Y = np.asarray(reg["carrier_from_tag"], dtype=float)
        old_offs = np.asarray(reg["midpoint_offsets_deg"], dtype=float)
        old_on_new = _eval_rows(captured, old_X, old_Y, old_offs, poses, reg["carrier"])

        # Candidate A: Refit on new autonomous poses alone (0 extra joint params)
        auto_only = _fit_with_loocv(captured, base_offsets, poses)

        # Candidate B: Combine previous 09C + 09D powered poses + new autonomous poses (0 extra joint params)
        p9c = json.loads((PROJECT / "diagnostics/powered/powered_20261212_202223_913563.json").read_text(encoding="utf-8"))["holdout"]
        p9d = json.loads((PROJECT / "diagnostics/powered/reg_validation_20261212_204719_460510.json").read_text(encoding="utf-8"))["holdout"]
        combined_rows = list(p9c) + list(p9d) + list(captured)
        comb_res = _fit_with_loocv(combined_rows, base_offsets, poses)
        comb_fit = comb_res["fit"]
        comb_loocv = comb_res["loocv"]
        comb_on_auto = _eval_rows(captured, np.asarray(comb_fit["desk_from_base"]), np.asarray(comb_fit["carrier_from_tag"]), base_offsets, poses)
        comb_on_09d = _eval_rows(p9d, np.asarray(comb_fit["desk_from_base"]), np.asarray(comb_fit["carrier_from_tag"]), base_offsets, poses)

        # Candidate C: Small residual homing zero-offset fit on autonomous poses, strictly checked on 09D holdout!
        res_fit = _fit_residual_joint_offsets(captured, base_offsets, poses)
        res_on_09d = _eval_rows(
            p9d,
            np.asarray(res_fit["fit"]["desk_from_base"]),
            np.asarray(res_fit["fit"]["carrier_from_tag"]),
            np.asarray(res_fit["total_offsets_deg"]),
            poses,
        )
        # Candidate D: If residual dq generalizes, also check combined 46-pt fit at that verified dq!
        comb_dq_res = _fit_with_loocv(combined_rows, np.asarray(res_fit["total_offsets_deg"]), poses)
        auto_on_09d = _eval_rows(
            p9d,
            np.asarray(auto_only["fit"]["desk_from_base"]),
            np.asarray(auto_only["fit"]["carrier_from_tag"]),
            base_offsets,
            poses,
        )

        print("\n=== 自校准模型对比 ===")
        print(f"  [现有 28 点旧标定] 在本次 {len(captured)} 自动新点: RMS={old_on_new['center_rms_mm']:.2f} mm, MAX={old_on_new['center_max_mm']:.2f} mm, px={old_on_new['corner_rms_px']:.2f}")
        print(f"  [A: 纯自动 {len(captured)} 点, 0自由偏置] train={auto_only['fit']['train']['center_rms_mm']:.2f} mm, LOOCV={auto_only['loocv']['center_rms_mm']:.2f} mm (max {auto_only['loocv']['center_max_mm']:.2f}), 验09D={auto_on_09d['center_rms_mm']:.2f} mm, px={auto_only['fit']['train']['corner_rms_px']:.2f}")
        print(f"  [B: 合并 {len(combined_rows)} 点, 0自由偏置] train={comb_fit['train']['center_rms_mm']:.2f} mm, LOOCV={comb_loocv['center_rms_mm']:.2f} mm (max {comb_loocv['center_max_mm']:.2f}), 自动点={comb_on_auto['center_rms_mm']:.2f} mm, 09D={comb_on_09d['center_rms_mm']:.2f} mm, px={comb_fit['train']['corner_rms_px']:.2f}")
        print(f"  [C: 纯自动 {len(captured)} 点 + 微调零偏 {np.round(res_fit['delta_q_deg'],2).tolist()}] train={res_fit['fit']['train']['center_rms_mm']:.2f} mm, LOOCV={res_fit['loocv']['center_rms_mm']:.2f} mm, 验09D={res_on_09d['center_rms_mm']:.2f} mm, px={res_fit['fit']['train']['corner_rms_px']:.2f}")
        print(f"  [D: 合并 {len(combined_rows)} 点 + 同组零偏] train={comb_dq_res['fit']['train']['center_rms_mm']:.2f} mm, LOOCV={comb_dq_res['loocv']['center_rms_mm']:.2f} mm (max {comb_dq_res['loocv']['center_max_mm']:.2f}), px={comb_dq_res['fit']['train']['corner_rms_px']:.2f}")

        # Pick best generalizing model strictly by out-of-sample performance on 09D + LOOCV!
        promoted = None
        use_reg = reg
        # Prefer verified residual zero-offset (D on all 46 pts) ONLY if C strictly beats A on BOTH auto LOOCV (>= 0.25 mm) AND unseen 09D (>= 0.20 mm)!
        if (
            res_fit["loocv"]["center_rms_mm"] <= auto_only["loocv"]["center_rms_mm"] - 0.25
            and res_on_09d["center_rms_mm"] <= auto_on_09d["center_rms_mm"] - 0.20
            and comb_dq_res["loocv"]["center_rms_mm"] <= 2.5
            and comb_dq_res["fit"]["train"]["corner_rms_px"] <= 3.0
        ):
            chosen_label = "powered_combined_with_residual_zero_offset"
            chosen_fit = comb_dq_res["fit"]
            chosen_offs = res_fit["total_offsets_deg"]
            chosen_loocv = comb_dq_res["loocv"]
            chosen_09d = res_on_09d
            chosen_dq = res_fit["delta_q_deg"]
        elif comb_loocv["center_rms_mm"] <= 2.5 and comb_fit["train"]["corner_rms_px"] <= 3.0:
            chosen_label = "powered_combined_with_auto"
            chosen_fit = comb_fit
            chosen_offs = base_offsets.tolist()
            chosen_loocv = comb_loocv
            chosen_09d = comb_on_09d
            chosen_dq = [0.0] * 5
        else:
            chosen_label = None

        if chosen_label is not None:
            HISTORY_DIR.mkdir(parents=True, exist_ok=True)
            backup = HISTORY_DIR / f"arm_registration_before_auto_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            shutil.copy2(REG_PATH, backup)
            new_reg = dict(
                reg,
                promoted_at=datetime.now().astimezone().isoformat(),
                mode=chosen_label,
                desk_from_base=chosen_fit["desk_from_base"],
                carrier_from_tag=chosen_fit["carrier_from_tag"],
                condition=chosen_fit["condition"],
                midpoint_offsets_deg=chosen_offs,
                residual_zero_offset_deg=chosen_dq,
                train=chosen_fit["train"],
                auto_calibration_summary={
                    "auto_pose_count": len(captured),
                    "combined_pose_count": len(combined_rows),
                    "old_reg_on_auto_rms_mm": old_on_new["center_rms_mm"],
                    "auto_loocv_rms_mm": chosen_loocv["center_rms_mm"],
                    "auto_loocv_max_mm": chosen_loocv["center_max_mm"],
                    "check_on_09d_rms_mm": chosen_09d["center_rms_mm"],
                    "backup_previous": str(backup),
                },
            )
            save(REG_PATH, new_reg)
            promoted = chosen_label
            use_reg = new_reg
            print(f"\n>>> 已备份旧标定至 {backup.name}，并自动升级正式标定 ({chosen_label})！")

        # Phase 3: Live 4-pose independent verification using UPDATED registration + new 10 Hz anti-windup droop loop!
        print("\n=== 用新标定 + 10Hz 防超调闭环实测 4 个独立复核点 ===")
        X_use = np.asarray(use_reg["desk_from_base"], dtype=float)
        Y_use = np.asarray(use_reg["carrier_from_tag"], dtype=float)
        offs_use = np.asarray(use_reg["midpoint_offsets_deg"], dtype=float)
        tcp_gf = np.zeros(3, dtype=float)
        tcp_tag = Y_use[:3, :3].T @ (tcp_gf - Y_use[:3, 3])
        limits_use = kin.calibrated_model_limits_deg(cached, arm, margin_deg=3.0)
        lo_lr5 = limits_use[0] - offs_use - 5.0
        hi_lr5 = limits_use[1] - offs_use + 5.0

        def read_obs6():
            return np.asarray(vp._action_dict_to_vec(follower.get_observation()), dtype=float)

        def send_cmd6(v6):
            follower.send_action(vp._vec_to_action_dict(np.asarray(v6, dtype=float).tolist()))

        AUTO_DIAG_DIR.mkdir(parents=True, exist_ok=True)
        for vname, vxyz, vpitch, vroll in VERIFY_SPECS:
            t_xyz = np.asarray(vxyz, dtype=float)
            sol = arm.solve_ik_desk(t_xyz, X_use, tcp_in_gf_mm=tcp_gf, pitch_deg=vpitch, roll_deg=vroll, limits_model_deg=limits_use)
            q_des_lr = sol["q_model_deg"] - offs_use
            gd._move_smooth_live(follower, q_des_lr, jaw_hold, max_speed_deg_s=speed_deg_s)
            time.sleep(0.25)
            st = gd.settle_encoder_droop(q_des_lr, jaw_hold, read_obs6, send_cmd6, lo_lr5=lo_lr5, hi_lr5=hi_lr5)
            time.sleep(0.25)
            row = _capture_stationary_pose(follower, caps, planes, poses, n_frames=8, return_last_imgs=True)
            obs_enc = read_obs6()[:5]
            T_dg = X_use @ arm.forward(obs_enc + offs_use)
            p_fk = T_dg[:3, 3]
            snap_path = None
            if row is not None:
                # Recompute stereo R_desk_tag cleanly
                tag = loc.solve_servo_tag_stereo(np.asarray(row["rectified_px"][0]), poses[0], np.asarray(row["rectified_px"][1]), poses[1])
                p_vis = tag["center_xyz_mm"] + tag["R_desk_tag"] @ tcp_tag
                err_vis = float(np.linalg.norm(p_vis - t_xyz))
                err_fk_vis = float(np.linalg.norm(p_fk - p_vis))
                dxyz = (p_vis - t_xyz).tolist()
                if row.get("_imgs") is not None:
                    panels = []
                    T_tag_fk = T_dg @ Y_use
                    tag_fk_corners = (T_tag_fk[:3, :3] @ ar.SQUARE.T).T + T_tag_fk[:3, 3]
                    for role, im, plane, pose in zip(ar.ROLES, row["_imgs"], planes, poses):
                        rect = loc.undistort_frame(im, plane["intrinsics"]).copy()
                        def _proj(pt3):
                            cp = pose["R"] @ np.asarray(pt3, float) + pose["tvec"].ravel()
                            uv = (pose["K"] @ cp)[:2] / cp[2]
                            return (int(round(uv[0])), int(round(uv[1])))
                        pts_fk = np.array([_proj(c) for c in tag_fk_corners], dtype=np.int32)
                        cv.polylines(rect, [pts_fk], True, (255, 255, 0), 2)
                        ut, ufk, uvis = _proj(t_xyz), _proj(p_fk), _proj(p_vis)
                        cv.drawMarker(rect, ut, (0, 0, 255), cv.MARKER_CROSS, 18, 2)
                        cv.circle(rect, ufk, 5, (255, 255, 0), -1)
                        cv.circle(rect, uvis, 5, (0, 255, 255), 2)
                        cv.putText(rect, f"{role} {vname} err={err_vis:.2f}mm", (10, 26), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                        panels.append(rect)
                    snap = AUTO_DIAG_DIR / f"verify_{vname}.png"
                    cv.imwrite(str(snap), np.hstack(panels))
                    snap_path = str(snap)
            else:
                err_vis, err_fk_vis, dxyz = None, None, None
            err_fk_tgt = float(np.linalg.norm(p_fk - t_xyz))
            verify_results.append(
                {
                    "name": vname,
                    "target_xyz_mm": vxyz,
                    "pitch_deg": vpitch,
                    "roll_deg": vroll,
                    "droop_converged": st["converged"],
                    "droop_iters": st["iters"],
                    "droop_max_err_deg": round(st["max_err_deg"], 2),
                    "fk_vs_target_mm": round(err_fk_tgt, 2),
                    "fk_vs_vision_mm": round(err_fk_vis, 2) if err_fk_vis is not None else None,
                    "vis_err_mm": round(err_vis, 2) if err_vis is not None else None,
                    "vis_dxyz_mm": [round(x, 2) for x in dxyz] if dxyz is not None else None,
                    "snapshot": snap_path,
                }
            )
            fv_s = f"{err_fk_vis:.2f}mm" if err_fk_vis is not None else "N/A"
            ev_s = f"{err_vis:.2f}mm" if err_vis is not None else "N/A"
            print(
                f"  [{vname:15s}] droop={st['max_err_deg']:.2f}°({st['iters']}步) | "
                f"FK-tgt={err_fk_tgt:.2f}mm | FK-vis={fv_s} | "
                f"实测到位误差={ev_s} dXYZ={np.round(dxyz,2).tolist() if dxyz else None}"
            )

        print("\n正在慢速回到初始停靠位…")
        gd._move_smooth_live(follower, park_obs[:5], jaw_hold, max_speed_deg_s=25.0)
        time.sleep(0.3)

    finally:
        if getattr(follower.bus, "is_connected", False):
            if powered:
                follower.disconnect()
            else:
                follower.bus.disconnect(disable_torque=False)
        for c in caps:
            c.release()

    AUTO_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "captured_count": len(captured),
        "promoted_mode": promoted,
        "old_on_new": old_on_new,
        "auto_only_loocv": auto_only["loocv"],
        "auto_only_on_09d": auto_on_09d,
        "combined_train": comb_fit["train"],
        "combined_loocv": comb_loocv,
        "combined_on_auto": comb_on_auto,
        "combined_on_09d": comb_on_09d,
        "residual_zero_offset": {
            "delta_q_deg": res_fit["delta_q_deg"],
            "loocv": res_fit["loocv"],
            "on_09d": res_on_09d,
            "combined_loocv": comb_dq_res["loocv"],
        },
        "live_verify_10hz": verify_results,
        "captured": captured,
    }
    out_file = AUTO_DIAG_DIR / f"auto_cal_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    save(out_file, report)
    print(f"REPORT_SAVED: {out_file}")
    return report


def solve_joint_ba_with_aux_tilt(
    p9c: list[dict],
    p9d: list[dict],
    auto_rows: list[dict],
    pose_world: dict,
    pose_aux_base: dict,
    base_offsets: np.ndarray,
    X_init: np.ndarray,
    Y_init: np.ndarray,
) -> dict:
    """Jointly optimize (desk_from_base, carrier_from_tag, 3-DOF aux mount tilt) using:
    - 09C (20:22, gap=0.35 mm): world + original aux
    - 09D (20:47, aux mid-drift): unmoved world camera only
    - AUTO (current): unmoved world camera + tilted current aux
    Also computes strict N-fold LOOCV on AUTO.
    """
    sh9c = [dict(r, q_deg=(np.asarray(r["q_deg"], float) + base_offsets).tolist()) for r in p9c]
    sh9d = [dict(r, q_deg=(np.asarray(r["q_deg"], float) + base_offsets).tolist()) for r in p9d]
    shau = [dict(r, q_deg=(np.asarray(r["q_deg"], float) + base_offsets).tolist()) for r in auto_rows]
    fk9c, uv9c, _ = ar.data(sh9c, "gripperframe")
    fk9d, uv9d, _ = ar.data(sh9d, "gripperframe")
    fkau, uvau, _ = ar.data(shau, "gripperframe")

    def unpack15(p: np.ndarray):
        rx, _ = cv.Rodrigues(p[:3])
        ry, _ = cv.Rodrigues(p[6:9])
        ra, _ = cv.Rodrigues(p[12:15])
        X = ar.transform(rx, p[3:6])
        Y = ar.transform(ry, p[9:12])
        pa = dict(pose_aux_base)
        pa["R"] = ra @ pose_aux_base["R"]
        pa["tvec"] = ra @ pose_aux_base["tvec"].reshape(3, 1)
        pa["rvec"], _ = cv.Rodrigues(pa["R"])
        pa["cam_pos_mm"] = (-pa["R"].T @ pa["tvec"]).ravel()
        return X, Y, pa, ra

    def pack15(X: np.ndarray, Y: np.ndarray, dr: np.ndarray) -> np.ndarray:
        rx, _ = cv.Rodrigues(X[:3, :3])
        ry, _ = cv.Rodrigues(Y[:3, :3])
        return np.concatenate([rx.ravel(), X[:3, 3], ry.ravel(), Y[:3, 3], dr])

    def _fit_subset(fk_a: np.ndarray, uv_a: np.ndarray):
        p = pack15(X_init, Y_init, np.zeros(3))
        lam, eps = 1e-3, 1e-6

        def resid(pv: np.ndarray) -> np.ndarray:
            X, Y, pa, _ = unpack15(pv)
            r1 = (ar.project(ar.predict(fk9c, X, Y), [pose_world, pose_aux_base]) - uv9c).ravel()
            r2 = (ar.project(ar.predict(fk9d, X, Y), [pose_world])[:, 0] - uv9d[:, 0]).ravel()
            r3 = (ar.project(ar.predict(fk_a, X, Y), [pose_world, pa]) - uv_a).ravel()
            return np.concatenate([r1, r2, r3])

        for _ in range(40):
            r = resid(p)
            cost = float(r @ r)
            J = np.empty((r.size, p.size))
            for k in range(p.size):
                dp = np.zeros_like(p)
                dp[k] = eps
                J[:, k] = (resid(p + dp) - r) / eps
            H = J.T @ J
            step = -np.linalg.solve(H + lam * np.diag(np.maximum(np.diag(H), 1e-6)), J.T @ r)
            p2 = p + step
            r2 = resid(p2)
            if float(r2 @ r2) < cost:
                p = p2
                lam = max(lam * 0.5, 1e-7)
                if np.linalg.norm(step) < 1e-7:
                    break
            else:
                lam *= 5.0
        return unpack15(p)

    Xj, Yj, paj, raj = _fit_subset(fkau, uvau)
    drv_j, _ = cv.Rodrigues(raj)
    tilt_deg = float(np.linalg.norm(drv_j) * 180.0 / np.pi)

    # Re-triangulate AUTO with corrected aux pose and compute exact metrics + condition number
    auto_re = []
    gaps_old, gaps_new, sz_new = [], [], []
    for r in auto_rows:
        uv0, uv1 = np.asarray(r["rectified_px"][0]), np.asarray(r["rectified_px"][1])
        tg_old = loc.solve_servo_tag_stereo(uv0, pose_world, uv1, pose_aux_base)
        tg_new = loc.solve_servo_tag_stereo(uv0, pose_world, uv1, paj)
        gaps_old.append(float(tg_old["ray_gap_mm"]))
        gaps_new.append(float(tg_new["ray_gap_mm"]))
        sz_new.append(float(tg_new["measured_size_mm"]))
        auto_re.append(
            dict(
                r,
                q_deg=(np.asarray(r["q_deg"], float) + base_offsets).tolist(),
                corners_mm=tg_new["corners_3d_mm"].tolist(),
                center_mm=tg_new["center_xyz_mm"].tolist(),
            )
        )

    sc_auto = ar.score(auto_re, [pose_world, paj], Xj, Yj, "gripperframe")
    pr_auto = ar.project(ar.predict(fkau, Xj, Yj), [pose_world, paj])
    world_px = float(np.sqrt(np.mean(np.sum((pr_auto[:, 0] - uvau[:, 0]) ** 2, axis=-1))))
    aux_px = float(np.sqrt(np.mean(np.sum((pr_auto[:, 1] - uvau[:, 1]) ** 2, axis=-1))))

    # Strict N-fold LOOCV on AUTO
    loo_errs = []
    for k in range(len(auto_rows)):
        idx = [i for i in range(len(auto_rows)) if i != k]
        Xk, Yk, pak, _ = _fit_subset(fkau[idx], uvau[idx])
        tg = loc.solve_servo_tag_stereo(
            np.asarray(auto_rows[k]["rectified_px"][0]),
            pose_world,
            np.asarray(auto_rows[k]["rectified_px"][1]),
            pak,
        )
        c_fk = ar.predict(fkau[k : k + 1], Xk, Yk)[0].mean(axis=0)
        loo_errs.append(float(np.linalg.norm(c_fk - tg["center_xyz_mm"])))

    # Condition number on combined 44-pose kinematics
    all_fk = np.concatenate([fk9c, fk9d, fkau], axis=0)
    _, svals, _ = np.linalg.svd(all_fk[:, :3, :3].reshape(-1, 3))
    cond = float(svals[0] / max(svals[-1], 1e-9))

    return {
        "desk_from_base": Xj.tolist(),
        "carrier_from_tag": Yj.tolist(),
        "aux_pose": paj,
        "aux_tilt_deg": tilt_deg,
        "aux_tilt_axis_deg": (drv_j.ravel() * 180.0 / np.pi).tolist(),
        "ray_gap_old_med_mm": float(np.median(gaps_old)),
        "ray_gap_new_med_mm": float(np.median(gaps_new)),
        "ray_gap_new_max_mm": float(max(gaps_new)),
        "tag_size_new_med_mm": float(np.median(sz_new)),
        "world_rms_px": world_px,
        "aux_rms_px": aux_px,
        "train": sc_auto,
        "condition": cond,
        "loocv": {
            "n": len(loo_errs),
            "center_rms_mm": float(np.sqrt(np.mean(np.square(loo_errs)))),
            "center_max_mm": float(max(loo_errs)),
            "center_errors_mm": loo_errs,
        },
    }


def apply_joint_ba_from_report(report_path: Path) -> dict:
    """Apply Joint BA (aux tilt fix + 44-pose registration) from a saved auto_cal JSON report."""
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    auto_rows = rep["captured"]
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    aux_plane = json.loads(AUX_PLANE_PATH.read_text(encoding="utf-8"))

    # Use original Step-05 aux_plane if already tilt-corrected previously (idempotent)
    if "aux_tilt_self_calibration" in aux_plane and Path(aux_plane["aux_tilt_self_calibration"]["backup_previous"]).is_file():
        orig_aux_plane_path = Path(aux_plane["aux_tilt_self_calibration"]["backup_previous"])
        orig_aux_plane = json.loads(orig_aux_plane_path.read_text(encoding="utf-8"))
    else:
        orig_aux_plane_path = None
        orig_aux_plane = aux_plane

    world_plane = json.loads((PROJECT / "calibration" / "world_plane.json").read_text(encoding="utf-8"))
    pose_world = loc.solve_plane_pose(world_plane)
    pose_aux_base = loc.solve_plane_pose(orig_aux_plane)

    p9c = json.loads((PROJECT / "diagnostics/powered/powered_20261212_202223_913563.json").read_text(encoding="utf-8"))["holdout"]
    p9d = json.loads((PROJECT / "diagnostics/powered/reg_validation_20261212_204719_460510.json").read_text(encoding="utf-8"))["holdout"]
    base_offsets = kin.midpoint_offsets_deg(reg["cached"])

    jba = solve_joint_ba_with_aux_tilt(
        p9c,
        p9d,
        auto_rows,
        pose_world,
        pose_aux_base,
        base_offsets,
        np.asarray(reg["desk_from_base"], float),
        np.asarray(reg["carrier_from_tag"], float),
    )

    print("=== Joint BA (44 组通电姿态 + aux 支架倾角自标定) ===")
    print(f"  aux 支架倾角偏移: {jba['aux_tilt_deg']:.3f}° ({np.round(jba['aux_tilt_axis_deg'],3).tolist()})")
    print(f"  双目射线间距 gap: {jba['ray_gap_old_med_mm']:.2f} mm -> {jba['ray_gap_new_med_mm']:.2f} mm (max {jba['ray_gap_new_max_mm']:.2f} mm)")
    print(f"  AUTO 16 点误差  : train RMS={jba['train']['center_rms_mm']:.2f} mm (max {jba['train']['center_max_mm']:.2f} mm) | world={jba['world_rms_px']:.2f} px, aux={jba['aux_rms_px']:.2f} px")
    print(f"  AUTO 16 折 LOOCV: RMS={jba['loocv']['center_rms_mm']:.2f} mm, max={jba['loocv']['center_max_mm']:.2f} mm")

    if not (
        jba["aux_tilt_deg"] <= 2.5
        and jba["ray_gap_new_med_mm"] <= 0.9
        and jba["loocv"]["center_rms_mm"] <= 1.8
        and jba["world_rms_px"] <= 2.0
        and jba["aux_rms_px"] <= 2.0
    ):
        raise RuntimeError("Joint BA 未满足严格晋升门槛，已中止写入！")

    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    if orig_aux_plane_path is None:
        aux_backup = HISTORY_DIR / f"aux_plane_before_tilt_fix_{ts}.json"
        shutil.copy2(AUX_PLANE_PATH, aux_backup)
    else:
        aux_backup = orig_aux_plane_path

    reg_backup = HISTORY_DIR / f"arm_registration_before_jba_{ts}.json"
    shutil.copy2(REG_PATH, reg_backup)

    # Update aux_plane.json (joint_pose + consistent pixel_to_paper)
    paj = jba["aux_pose"]
    H_p2u = paj["K"] @ np.column_stack([paj["R"][:, 0], paj["R"][:, 1], paj["tvec"].ravel()])
    H_u2p = np.linalg.inv(H_p2u)
    H_u2p /= H_u2p[2, 2]

    new_aux_plane = dict(orig_aux_plane)
    new_aux_plane["joint_pose"] = dict(
        orig_aux_plane["joint_pose"],
        rvec=paj["rvec"].ravel().tolist(),
        tvec_mm=paj["tvec"].ravel().tolist(),
    )
    new_aux_plane["pixel_to_paper"] = H_u2p.tolist()
    new_aux_plane["aux_tilt_self_calibration"] = {
        "updated_at": datetime.now().astimezone().isoformat(),
        "source_report": str(report_path),
        "aux_tilt_deg": round(jba["aux_tilt_deg"], 4),
        "aux_tilt_axis_deg": [round(x, 4) for x in jba["aux_tilt_axis_deg"]],
        "ray_gap_old_med_mm": round(jba["ray_gap_old_med_mm"], 3),
        "ray_gap_new_med_mm": round(jba["ray_gap_new_med_mm"], 3),
        "backup_previous": str(aux_backup),
    }
    save(AUX_PLANE_PATH, new_aux_plane)

    # Recompute exact ar.geometry() hashes after updating aux_plane.json
    _, _, new_hashes = ar.geometry()
    new_reg = dict(
        reg,
        promoted_at=datetime.now().astimezone().isoformat(),
        mode="joint_ba_44_with_aux_tilt_fix",
        inputs=new_hashes,
        desk_from_base=jba["desk_from_base"],
        carrier_from_tag=jba["carrier_from_tag"],
        condition=jba["condition"],
        midpoint_offsets_deg=base_offsets.tolist(),
        residual_zero_offset_deg=[0.0] * 5,
        train=jba["train"],
        joint_ba_summary={
            "source_report": str(report_path),
            "pose_counts": {"09C": len(p9c), "09D": len(p9d), "auto": len(auto_rows)},
            "aux_tilt_deg": round(jba["aux_tilt_deg"], 4),
            "ray_gap_med_mm": round(jba["ray_gap_new_med_mm"], 3),
            "world_rms_px": round(jba["world_rms_px"], 3),
            "aux_rms_px": round(jba["aux_rms_px"], 3),
            "auto_loocv_rms_mm": round(jba["loocv"]["center_rms_mm"], 3),
            "auto_loocv_max_mm": round(jba["loocv"]["center_max_mm"], 3),
            "backup_previous_reg": str(reg_backup),
            "backup_previous_aux": str(aux_backup),
        },
    )
    save(REG_PATH, new_reg)
    print(f">>> 已备份并更新 aux_plane.json ({aux_backup.name}) 与 arm_registration.json ({reg_backup.name})！")
    return jba


def run_verify_only(*, speed_deg_s: float = 28.0, tag_prefix: str = "verify_jba") -> dict:
    """Run ONLY the 4 independent live closed-loop verification poses on COM8 using active calibrations."""
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    planes, poses, hashes = ar.geometry()
    if reg.get("inputs") != hashes:
        raise ValueError("当前桌面标定与 arm_registration.json 哈希不一致")

    plan_safe_auto_poses(reg, poses, VERIFY_SPECS)

    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    cached = reg["cached"]
    arm = kin.Arm()
    X_use = np.asarray(reg["desk_from_base"], dtype=float)
    Y_use = np.asarray(reg["carrier_from_tag"], dtype=float)
    offs_use = np.asarray(reg.get("midpoint_offsets_deg", kin.midpoint_offsets_deg(cached)), dtype=float)
    tcp_gf = np.zeros(3, dtype=float)
    tcp_tag = Y_use[:3, :3].T @ (tcp_gf - Y_use[:3, 3])
    limits_use = kin.calibrated_model_limits_deg(cached, arm, margin_deg=3.0)
    lo_lr5 = limits_use[0] - offs_use - 5.0
    hi_lr5 = limits_use[1] - offs_use + 5.0

    caps = [loc.open_camera(r)[0] for r in ar.ROLES]
    follower = SO101Follower(
        SO101FollowerConfig(
            port="COM8",
            id="my_awesome_follower_arm",
            use_degrees=True,
            max_relative_target=None,
            disable_torque_on_disconnect=True,
        )
    )
    powered = False
    verify_results: list[dict] = []
    AUTO_DIAG_DIR.mkdir(parents=True, exist_ok=True)

    try:
        follower.bus.connect()
        vp.verify_bus_calibration(follower.bus, cached, "COM8")
        park_obs = np.asarray(vp._raw_dict_to_vec(follower.bus.sync_read("Present_Position", num_retry=1)), dtype=float)
        jaw_hold = float(park_obs[5])
        print(f"已连接 COM8，初始停靠角: {np.round(park_obs, 2).tolist()}")

        follower.configure()
        powered = True
        follower.send_action(vp._vec_to_action_dict(park_obs.tolist()))
        time.sleep(0.3)

        def read_obs6():
            return np.asarray(vp._action_dict_to_vec(follower.get_observation()), dtype=float)

        def send_cmd6(v6):
            follower.send_action(vp._vec_to_action_dict(np.asarray(v6, dtype=float).tolist()))

        print("\n=== 使用最新标定 + 10Hz 防超调闭环实测 4 个独立复核点 ===")
        for vname, vxyz, vpitch, vroll in VERIFY_SPECS:
            t_xyz = np.asarray(vxyz, dtype=float)
            sol = arm.solve_ik_desk(t_xyz, X_use, tcp_in_gf_mm=tcp_gf, pitch_deg=vpitch, roll_deg=vroll, limits_model_deg=limits_use)
            q_des_lr = sol["q_model_deg"] - offs_use
            gd._move_smooth_live(follower, q_des_lr, jaw_hold, max_speed_deg_s=speed_deg_s)
            time.sleep(0.25)
            st = gd.settle_encoder_droop(q_des_lr, jaw_hold, read_obs6, send_cmd6, lo_lr5=lo_lr5, hi_lr5=hi_lr5)
            time.sleep(0.25)
            row = _capture_stationary_pose(follower, caps, planes, poses, n_frames=8, return_last_imgs=True)
            obs_enc = read_obs6()[:5]
            T_dg = X_use @ arm.forward(obs_enc + offs_use)
            p_fk = T_dg[:3, 3]
            snap_path = None
            gap_mm = None
            if row is not None:
                tag = loc.solve_servo_tag_stereo(np.asarray(row["rectified_px"][0]), poses[0], np.asarray(row["rectified_px"][1]), poses[1])
                p_vis = tag["center_xyz_mm"] + tag["R_desk_tag"] @ tcp_tag
                err_vis = float(np.linalg.norm(p_vis - t_xyz))
                err_fk_vis = float(np.linalg.norm(p_fk - p_vis))
                dxyz = (p_vis - t_xyz).tolist()
                gap_mm = float(tag["ray_gap_mm"])
                if row.get("_imgs") is not None:
                    panels = []
                    T_tag_fk = T_dg @ Y_use
                    tag_fk_corners = (T_tag_fk[:3, :3] @ ar.SQUARE.T).T + T_tag_fk[:3, 3]
                    for role, im, plane, pose in zip(ar.ROLES, row["_imgs"], planes, poses):
                        rect = loc.undistort_frame(im, plane["intrinsics"]).copy()

                        def _proj(pt3):
                            cp = pose["R"] @ np.asarray(pt3, float) + pose["tvec"].ravel()
                            uv = (pose["K"] @ cp)[:2] / cp[2]
                            return (int(round(uv[0])), int(round(uv[1])))

                        pts_fk = np.array([_proj(c) for c in tag_fk_corners], dtype=np.int32)
                        cv.polylines(rect, [pts_fk], True, (255, 255, 0), 2)
                        ut, ufk, uvis = _proj(t_xyz), _proj(p_fk), _proj(p_vis)
                        cv.drawMarker(rect, ut, (0, 0, 255), cv.MARKER_CROSS, 18, 2)
                        cv.circle(rect, ufk, 5, (255, 255, 0), -1)
                        cv.circle(rect, uvis, 5, (0, 255, 255), 2)
                        cv.putText(rect, f"{role} {vname} err={err_vis:.2f}mm gap={gap_mm:.2f}", (10, 26), cv.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)
                        panels.append(rect)
                    snap = AUTO_DIAG_DIR / f"{tag_prefix}_{vname}.png"
                    cv.imwrite(str(snap), np.hstack(panels))
                    snap_path = str(snap)
            else:
                err_vis, err_fk_vis, dxyz = None, None, None
            err_fk_tgt = float(np.linalg.norm(p_fk - t_xyz))
            verify_results.append(
                {
                    "name": vname,
                    "target_xyz_mm": vxyz,
                    "pitch_deg": vpitch,
                    "roll_deg": vroll,
                    "droop_converged": st["converged"],
                    "droop_iters": st["iters"],
                    "droop_max_err_deg": round(st["max_err_deg"], 2),
                    "ray_gap_mm": round(gap_mm, 2) if gap_mm is not None else None,
                    "fk_vs_target_mm": round(err_fk_tgt, 2),
                    "fk_vs_vision_mm": round(err_fk_vis, 2) if err_fk_vis is not None else None,
                    "vis_err_mm": round(err_vis, 2) if err_vis is not None else None,
                    "vis_dxyz_mm": [round(x, 2) for x in dxyz] if dxyz is not None else None,
                    "snapshot": snap_path,
                }
            )
            fv_s = f"{err_fk_vis:.2f}mm" if err_fk_vis is not None else "N/A"
            ev_s = f"{err_vis:.2f}mm" if err_vis is not None else "N/A"
            gp_s = f"{gap_mm:.2f}mm" if gap_mm is not None else "N/A"
            print(
                f"  [{vname:15s}] droop={st['max_err_deg']:.2f}°({st['iters']}步) gap={gp_s} | "
                f"FK-tgt={err_fk_tgt:.2f}mm | FK-vis={fv_s} | "
                f"实测到位误差={ev_s} dXYZ={np.round(dxyz,2).tolist() if dxyz else None}"
            )

        print("\n正在慢速回到初始停靠位…")
        gd._move_smooth_live(follower, park_obs[:5], jaw_hold, max_speed_deg_s=25.0)
        time.sleep(0.3)
    finally:
        if getattr(follower.bus, "is_connected", False):
            if powered:
                follower.disconnect()
            else:
                follower.bus.disconnect(disable_torque=False)
        for c in caps:
            c.release()

    out = {"timestamp": datetime.now().astimezone().isoformat(), "mode": reg.get("mode"), "live_verify": verify_results}
    out_file = AUTO_DIAG_DIR / f"{tag_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    save(out_file, out)
    print(f"VERIFY_SAVED: {out_file}")
    return out


def _interactive_menu() -> None:
    print("============================================================")
    print("  GeoGrasp / 09E 全自动多姿态自校准与闭环复核 (COM8)")
    print("============================================================")
    print("  1. 仅离线预检 18+4 个姿态安全性与双目视野（不动臂）")
    print("  2. 实机 4 点闭环精度快速复核（~30 秒，仅校验当前标定）")
    print("  3. 完整 18 点自动采集 + 联合平差自校准（含辅相机倾角检测）")
    print("  q. 退出")
    choice = input("\n请选择 [默认 2]: ").strip().lower() or "2"
    if choice == "q":
        return
    if choice == "1":
        run_auto_calibrate(dry_run=True)
    elif choice == "2":
        run_verify_only()
    elif choice == "3":
        rep = run_auto_calibrate(dry_run=False)
        gaps = [r["gap_mm"] for r in rep.get("captured", [])]
        if gaps and float(np.median(gaps)) > 1.0:
            latest = sorted(AUTO_DIAG_DIR.glob("auto_cal_*.json"))[-1]
            print(f"\n检测到双目射线间距偏大 (median={np.median(gaps):.2f} mm > 1.0 mm)，自动执行联合 BA 修正辅相机支架倾角…")
            apply_joint_ba_from_report(latest)
            run_verify_only()
    else:
        print(f"未知选项: {choice}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="仅离线预检全部 18+4 姿态安全性与视野（不连机械臂）")
    parser.add_argument("--apply-report", type=Path, default=None, help="从已保存的 auto_cal JSON 执行联合 BA（含 aux 支架倾角自标定）并更新标定文件")
    parser.add_argument("--verify-only", action="store_true", help="仅执行 4 个独立复核点的实机闭环验证")
    parser.add_argument("--interactive", action="store_true", help="启动中文交互菜单（供 09E.cmd 调用）")
    parser.add_argument("--speed", type=float, default=28.0, help="最大运动角速度 deg/s")
    args = parser.parse_args()
    if args.interactive:
        _interactive_menu()
        return
    if args.apply_report is not None:
        apply_joint_ba_from_report(args.apply_report)
    if args.verify_only:
        run_verify_only(speed_deg_s=args.speed)
    elif args.apply_report is None:
        run_auto_calibrate(dry_run=args.dry_run, speed_deg_s=args.speed)


if __name__ == "__main__":
    main()
