"""SO-101 offline FK/IK and LeRobot midpoint zero-offset conversion.

Base and desk coordinates are in mm; joint angles are in degrees.
No serial or camera dependencies.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from rua_config import MODEL, PROJECT, record_path

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
BODIES = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper")
SITE = "gripperframe"
STS3215_MAX_RES = 4095.0
STS3215_HOMING_CENTER = 2047.5


def _fixed(node):
    T = np.eye(4)
    T[:3, 3] = np.fromstring(node.attrib["pos"], sep=" ") * 1000
    quat = np.fromstring(node.attrib["quat"], sep=" ")
    w, x, y, z = quat / np.linalg.norm(quat)
    T[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return T


def midpoint_offsets_deg(cached_cal: dict) -> np.ndarray:
    """Exact offset converting LeRobot MotorNormMode.DEGREES to physical homing zero.

    LeRobot normalizes DEGREES as `(raw - mid) * 360 / 4095` where `mid = (range_min + range_max) / 2`,
    whereas physical homing zero in `so101_new_calib.xml` corresponds to raw tick `2047.5`.
    Therefore: `q_model_deg = q_lerobot_deg + (mid - 2047.5) * 360 / 4095`.
    """
    offs = []
    for name in JOINTS:
        c = cached_cal[name]
        mid = 0.5 * (float(c["range_min"]) + float(c["range_max"]))
        offs.append((mid - STS3215_HOMING_CENTER) * 360.0 / STS3215_MAX_RES)
    return np.asarray(offs, dtype=float)


def lerobot_to_model_deg(q_lerobot_deg, cached_cal: dict) -> np.ndarray:
    q = np.asarray(q_lerobot_deg, dtype=float)
    return q + midpoint_offsets_deg(cached_cal)


def model_to_lerobot_deg(q_model_deg, cached_cal: dict) -> np.ndarray:
    q = np.asarray(q_model_deg, dtype=float)
    return q - midpoint_offsets_deg(cached_cal)


def calibrated_model_limits_deg(
    cached_cal: dict,
    arm: "Arm",
    margin_deg: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect MJCF joint limits with calibrated hardware tick limits in model degrees."""
    lo_list, hi_list = [], []
    for i, name in enumerate(JOINTS):
        c = cached_cal[name]
        lo_hw = (float(c["range_min"]) - STS3215_HOMING_CENTER) * 360.0 / STS3215_MAX_RES
        hi_hw = (float(c["range_max"]) - STS3215_HOMING_CENTER) * 360.0 / STS3215_MAX_RES
        lo = max(float(arm.limits_deg[i, 0]), lo_hw) + margin_deg
        hi = min(float(arm.limits_deg[i, 1]), hi_hw) - margin_deg
        if lo >= hi:
            raise ValueError(f"Joint {name} has empty safe limit range: [{lo:.2f}, {hi:.2f}]")
        lo_list.append(lo)
        hi_list.append(hi)
    return np.asarray(lo_list, dtype=float), np.asarray(hi_list, dtype=float)


class Arm:
    """Read the specific local MJCF. All five hinges are about local +Z."""

    def __init__(self):
        xml = ET.parse(MODEL)
        node = xml.find("./worldbody/body[@name='base']")
        if xml.find("compiler").get("angle") != "radian" or not np.allclose(_fixed(node), np.eye(4)):
            raise ValueError("Unexpected base or angle convention")
        self.fixed = []
        limits = []
        for body, name in zip(BODIES[1:], JOINTS):
            node = node.find(f"./body[@name='{body}']")
            (j,) = node.findall("joint")
            if (
                j.get("type") != "hinge"
                or j.get("name") != name
                or j.get("axis") != "0 0 1"
                or "pos" in j.attrib
                or "ref" in j.attrib
            ):
                raise ValueError(f"Unexpected joint geometry: {name}")
            limits.append(np.fromstring(j.attrib["range"], sep=" "))
            self.fixed.append(_fixed(node))
        self.limits_deg = np.rad2deg(limits)
        # This site is fixed to the gripper body, upstream of the moving jaw.
        self.tool = _fixed(node.find(f"./site[@name='{SITE}']"))

    def chain(self, angles_deg):
        """Return 7 base-from-link transforms, including base and nominal site."""
        q = np.asarray(angles_deg, dtype=float)
        if q.shape != (5,) or not np.isfinite(q).all():
            raise ValueError("Expected five finite angles in degrees, without jaw percent")
        rad = np.deg2rad(q)
        cos_a = np.cos(rad)
        sin_a = np.sin(rad)
        out = np.empty((7, 4, 4), dtype=float)
        out[0] = (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        prev = out[0]
        for idx in range(5):
            # prev @ fixed @ Rz(angle) without allocating 4x4 eye/turn matrices
            tmp = prev @ self.fixed[idx]
            c = float(cos_a[idx])
            s = float(sin_a[idx])
            c0 = tmp[:, 0].copy()
            c1 = tmp[:, 1].copy()
            tmp[:, 0] = c0 * c + c1 * s
            tmp[:, 1] = -c0 * s + c1 * c
            out[idx + 1] = tmp
            prev = tmp
        out[6] = prev @ self.tool
        return out

    def forward(self, angles_deg):
        return self.chain(angles_deg)[-1]

    @staticmethod
    def _jacobian_from_chain(chain: np.ndarray) -> np.ndarray:
        axes = chain[1:-1, :3, 2]
        arms = chain[-1, :3, 3] - chain[1:-1, :3, 3]
        J = np.empty((6, 5), dtype=float)
        # Fast analytical cross product axes x arms (avoids np.cross moveaxis overhead)
        J[0] = axes[:, 1] * arms[:, 2] - axes[:, 2] * arms[:, 1]
        J[1] = axes[:, 2] * arms[:, 0] - axes[:, 0] * arms[:, 2]
        J[2] = axes[:, 0] * arms[:, 1] - axes[:, 1] * arms[:, 0]
        J[3:] = axes.T
        return J

    def jacobian(self, angles_deg):
        """Geometric site Jacobian in base axes. Linear mm/rad, angular rad/rad."""
        return self._jacobian_from_chain(self.chain(angles_deg))

    def tcp_pose_desk(
        self,
        angles_model_deg,
        desk_from_base: np.ndarray,
        tcp_in_gf_mm=(0.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (T_desk_gf, p_tcp_desk_mm) for given model joint angles."""
        X = np.asarray(desk_from_base, dtype=float)
        tcp = np.asarray(tcp_in_gf_mm, dtype=float)
        T_dg = X @ self.forward(angles_model_deg)
        p_tcp = T_dg[:3, 3] + T_dg[:3, :3] @ tcp
        return T_dg, p_tcp

    def _tcp_state_and_jacobian_desk(
        self,
        angles_model_deg,
        desk_from_base: np.ndarray,
        tcp_in_gf_mm=(0.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single-chain computation of (T_dg, p_tcp, J_lin_tcp_desk, J_ang_desk)."""
        X = np.asarray(desk_from_base, dtype=float)
        R_db = X[:3, :3]
        tcp = np.asarray(tcp_in_gf_mm, dtype=float)
        ch = self.chain(angles_model_deg)
        T_dg = X @ ch[-1]
        r_desk = T_dg[:3, :3] @ tcp
        p_tcp = T_dg[:3, 3] + r_desk
        J_base = self._jacobian_from_chain(ch)
        J_lin_gf = R_db @ J_base[:3]
        J_ang = R_db @ J_base[3:]
        # J_lin_tcp = J_lin_gf + (J_ang x r_desk) column-wise
        rx, ry, rz = float(r_desk[0]), float(r_desk[1]), float(r_desk[2])
        J_lin_tcp = J_lin_gf.copy()
        J_lin_tcp[0] += J_ang[1] * rz - J_ang[2] * ry
        J_lin_tcp[1] += J_ang[2] * rx - J_ang[0] * rz
        J_lin_tcp[2] += J_ang[0] * ry - J_ang[1] * rx
        return T_dg, p_tcp, J_lin_tcp, J_ang

    def tcp_jacobian_desk(
        self,
        angles_model_deg,
        desk_from_base: np.ndarray,
        tcp_in_gf_mm=(0.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (J_lin_tcp_desk [3x5 mm/rad], J_ang_desk [3x5 rad/rad])."""
        _, _, J_lin_tcp, J_ang = self._tcp_state_and_jacobian_desk(angles_model_deg, desk_from_base, tcp_in_gf_mm)
        return J_lin_tcp, J_ang

    def _ik_residual_and_jacobian(
        self,
        q_model_deg: np.ndarray,
        target_desk_mm: np.ndarray,
        desk_from_base: np.ndarray,
        tcp_in_gf_mm: np.ndarray,
        pitch_deg: float,
        roll_deg: float,
        ori_weight: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact 5-DOF square residual [ex, ey, ez, w*e_pitch, w*e_roll] and 5x5 Jacobian."""
        T_dg, p_tcp, J_lin, J_ang = self._tcp_state_and_jacobian_desk(q_model_deg, desk_from_base, tcp_in_gf_mm)
        R = T_dg[:3, :3]
        vx = R[:, 0]  # +X_gf forward along jaws
        vy = R[:, 1]  # +Y_gf lateral across jaws
        vz = R[:, 2]  # +Z_gf normal to black servo top face

        # Residual e = desired - current (so +J * dq moves current toward desired).
        # Exact roll error sin(r_des)*vz_z - cos(r_des)*vy_z = cos(pitch)*sin(r_des - r_act)
        # has full non-singular sensitivity at ALL roll angles including +-90 deg!
        ep = target_desk_mm - p_tcp
        p_rad = np.deg2rad(pitch_deg)
        r_rad = np.deg2rad(roll_deg)
        sin_r = float(np.sin(r_rad))
        cos_r = float(np.cos(r_rad))
        e_pitch = (-float(np.sin(p_rad))) - float(vx[2])
        e_roll = sin_r * float(vz[2]) - cos_r * float(vy[2])
        err = np.array([ep[0], ep[1], ep[2], ori_weight * e_pitch, ori_weight * e_roll], dtype=float)

        # For body-fixed axis v, d(v_z)/dq = (J_ang x v)_z = v_y * J_ang[0] - v_x * J_ang[1].
        j_pitch = float(vx[1]) * J_ang[0] - float(vx[0]) * J_ang[1]
        j_vy = float(vy[1]) * J_ang[0] - float(vy[0]) * J_ang[1]
        j_vz = float(vz[1]) * J_ang[0] - float(vz[0]) * J_ang[1]
        # Since e_roll = -(cos(r)*vy_z - sin(r)*vz_z), d(-e_roll)/dq = cos(r)*j_vy - sin(r)*j_vz
        j_roll = cos_r * j_vy - sin_r * j_vz
        J = np.empty((5, 5), dtype=float)
        J[:3] = J_lin
        J[3] = ori_weight * j_pitch
        J[4] = ori_weight * j_roll
        return err, J, T_dg, p_tcp

    def _solve_single_pitch(
        self,
        target_desk_mm: np.ndarray,
        desk_from_base: np.ndarray,
        tcp_in_gf_mm: np.ndarray,
        pitch_deg: float,
        roll_deg: float,
        lo: np.ndarray,
        hi: np.ndarray,
        seeds: list[np.ndarray],
        ori_weight: float = 90.0,
        max_iter: int = 80,
    ) -> dict:
        best = None
        for seed in seeds:
            q = np.clip(np.asarray(seed, dtype=float), lo, hi)
            lam = 1e-2
            err, J, T_dg, p_tcp = self._ik_residual_and_jacobian(
                q, target_desk_mm, desk_from_base, tcp_in_gf_mm, pitch_deg, roll_deg, ori_weight
            )
            cost = float(np.dot(err, err))
            for _ in range(max_iter):
                pos_err = float(np.linalg.norm(err[:3]))
                ori_err = float(np.hypot(err[3], err[4]) / ori_weight)
                r_rad = np.deg2rad(roll_deg)
                hemi = float(np.cos(r_rad) * T_dg[2, 2] + np.sin(r_rad) * T_dg[2, 1])
                if pos_err < 0.01 and ori_err < 1e-4 and hemi > 0.0:
                    break
                H = J.T @ J + lam * np.eye(5)
                try:
                    dq_rad = np.linalg.solve(H, J.T @ err)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                dq_deg = np.clip(np.rad2deg(dq_rad), -25.0, 25.0)
                q_new = np.clip(q + dq_deg, lo, hi)
                err_new, J_new, T_new, p_new = self._ik_residual_and_jacobian(
                    q_new, target_desk_mm, desk_from_base, tcp_in_gf_mm, pitch_deg, roll_deg, ori_weight
                )
                cost_new = float(np.dot(err_new, err_new))
                if cost_new < cost:
                    q, err, J, T_dg, p_tcp, cost = q_new, err_new, J_new, T_new, p_new, cost_new
                    lam = max(1e-6, lam * 0.4)
                    if np.linalg.norm(dq_deg) < 1e-4:
                        break
                else:
                    lam = min(1e4, lam * 5.0)

            pos_err = float(np.linalg.norm(target_desk_mm - p_tcp))
            pitch_act = float(-np.degrees(np.arcsin(np.clip(T_dg[2, 0], -1.0, 1.0))))
            cos_p = max(1e-3, float(np.cos(np.deg2rad(pitch_act))))
            roll_act = float(np.degrees(np.arctan2(T_dg[2, 1], T_dg[2, 2])))
            roll_diff = float(abs(((roll_act - roll_deg + 180.0) % 360.0) - 180.0))
            # Check right hemisphere along desired roll direction: cos(r)*vz_z + sin(r)*vy_z == cos(pitch) > 0
            r_rad = np.deg2rad(roll_deg)
            hemi = float(np.cos(r_rad) * T_dg[2, 2] + np.sin(r_rad) * T_dg[2, 1])
            upright = bool(hemi > 0.05 * cos_p)
            margin = float(np.min(np.minimum(q - lo, hi - q)))
            ori_pen = abs(pitch_act - pitch_deg) + roll_diff
            score = pos_err + 0.25 * ori_pen + (0.0 if upright else 1000.0)
            cand = {
                "ok": bool(pos_err <= 1.0 and ori_pen <= 5.0 and upright),
                "q_model_deg": q,
                "pos_err_mm": pos_err,
                "pitch_deg": pitch_act,
                "roll_deg": roll_act,
                "upright": upright,
                "margin_deg": margin,
                "T_desk_gf": T_dg,
                "p_tcp_desk_mm": p_tcp,
                "target_pitch_deg": float(pitch_deg),
                "_score": score,
            }
            if best is None or cand["_score"] < best["_score"]:
                best = cand
            if best["ok"] and best["pos_err_mm"] < 0.05 and best["margin_deg"] >= 5.0:
                break
        assert best is not None
        best.pop("_score", None)
        return best

    def solve_ik_desk(
        self,
        target_desk_mm,
        desk_from_base: np.ndarray,
        *,
        tcp_in_gf_mm=(0.0, 0.0, 0.0),
        pitch_deg: float | None = 60.0,
        pitch_candidates: tuple[float, ...] = (65.0, 58.0, 50.0, 42.0),
        roll_deg: float = 0.0,
        q_init_model_deg=None,
        limits_model_deg: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict:
        """Solve 5-DOF desk-frame IK for TCP position + downward pitch + horizontal roll."""
        target = np.asarray(target_desk_mm, dtype=float)
        X = np.asarray(desk_from_base, dtype=float)
        tcp = np.asarray(tcp_in_gf_mm, dtype=float)
        if limits_model_deg is None:
            lo = self.limits_deg[:, 0] + 2.0
            hi = self.limits_deg[:, 1] - 2.0
        else:
            lo, hi = np.asarray(limits_model_deg[0], dtype=float), np.asarray(limits_model_deg[1], dtype=float)

        # Analytic pan seed from target projected into base XY frame.
        p_base = (np.linalg.inv(X) @ np.append(target, 1.0))[:3]
        pan_seed = float(np.clip(-np.degrees(np.arctan2(p_base[1], p_base[0])), lo[0], hi[0]))

        pitches = (float(pitch_deg),) if pitch_deg is not None else tuple(float(p) for p in pitch_candidates)
        best_any = None
        for p_des in pitches:
            seeds: list[np.ndarray] = []
            if q_init_model_deg is not None:
                seeds.append(np.asarray(q_init_model_deg, dtype=float))
            # Standard elbow-up seeds covering near/steep, far/extended, and requested roll.
            # Note: positive wrist_roll rotates gripper clockwise around +X_gf, so seed at -roll_deg.
            r_seed = float(np.clip(-roll_deg, lo[4], hi[4]))
            seeds.extend(
                [
                    np.array([pan_seed, -15.0, 50.0, p_des - 25.0, r_seed]),
                    np.array([pan_seed, 10.0, 15.0, p_des - 15.0, r_seed]),
                    np.array([pan_seed, -40.0, 75.0, p_des - 25.0, r_seed]),
                ]
            )
            res = self._solve_single_pitch(target, X, tcp, p_des, roll_deg, lo, hi, seeds)
            if res["ok"]:
                return res
            if best_any is None or res["pos_err_mm"] < best_any["pos_err_mm"]:
                best_any = res
        assert best_any is not None
        return best_any


def _self_test() -> None:
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import arm_registration as ar
    import verify_elbow as ve

    arm = Arm()
    # 1. Backwards-compatibility sanity check
    q_zero = np.zeros(5)
    T0 = arm.forward(q_zero)
    assert T0.shape == (4, 4) and arm.chain(q_zero).shape == (7, 4, 4) and arm.jacobian(q_zero).shape == (6, 5)

    # 2. Load real 09C powered fit to verify midpoint offsets, analytic 5x5 Jacobian, and workspace IK.
    _, frozen = ve.read(ve.FROZEN)
    cached = frozen["cached"]
    offs = midpoint_offsets_deg(cached)
    for name, offset in zip(JOINTS, offs, strict=True):
        limits = cached[name]
        centered_ticks = (limits["range_min"] + limits["range_max"]) / 2 - offset * 4095 / 360
        assert np.isclose(centered_ticks, 2047.5), f"Unexpected midpoint for {name}"
    assert np.allclose(model_to_lerobot_deg(lerobot_to_model_deg([1, -2, 3, -4, 5], cached), cached), [1, -2, 3, -4, 5])

    p9c = record_path("powered")
    d9c = json.loads(p9c.read_text(encoding="utf-8"))
    _, poses, _ = ar.geometry()
    rows = [dict(r, q_deg=lerobot_to_model_deg(r["q_deg"], cached).tolist()) for r in d9c["holdout"]]
    reg = ar.fit(rows, poses)
    X = np.array(reg["desk_from_base"])
    tcp_test = np.array([4.5, -1.2, 2.8])

    # 3. Finite-difference verification of exact 5x5 analytic Jacobian (with non-zero TCP offset!)
    q_ref = np.array([12.0, -18.0, 48.0, 26.0, -5.0])
    target_dummy = np.array([50.0, 10.0, 40.0])
    err0, J_ana, _, _ = arm._ik_residual_and_jacobian(q_ref, target_dummy, X, tcp_test, 60.0, 0.0, 90.0)
    eps_rad = 1e-6
    eps_deg = np.rad2deg(eps_rad)
    J_num = np.zeros((5, 5))
    for k in range(5):
        qp = q_ref.copy()
        qm = q_ref.copy()
        qp[k] += eps_deg
        qm[k] -= eps_deg
        ep, _, _, _ = arm._ik_residual_and_jacobian(qp, target_dummy, X, tcp_test, 60.0, 0.0, 90.0)
        em, _, _, _ = arm._ik_residual_and_jacobian(qm, target_dummy, X, tcp_test, 60.0, 0.0, 90.0)
        # Note residual = desired - current, so d(current)/dq = -d(err)/dq
        J_num[:, k] = -(ep - em) / (2.0 * eps_rad)
    jac_err = float(np.max(np.abs(J_ana - J_num)))
    assert jac_err < 1e-5, f"Analytic 5x5 Jacobian mismatch: {jac_err}"

    # 4. Workspace IK test across all 8 real pick-and-place targets
    limits = calibrated_model_limits_deg(cached, arm, margin_deg=2.0)
    targets = [
        ("red_grasp", [72.0, 63.0, 16.0]),
        ("red_hover", [72.0, 63.0, 68.0]),
        ("green_grasp", [79.0, 10.0, 16.0]),
        ("green_hover", [79.0, 10.0, 68.0]),
        ("blue_grasp", [81.0, -53.0, 16.0]),
        ("blue_hover", [81.0, -53.0, 68.0]),
        ("ring_drop", [-24.0, -5.0, 58.0]),
        ("ring_hover", [-24.0, -5.0, 115.0]),
    ]
    max_pos_err = 0.0
    for name, xyz in targets:
        sol = arm.solve_ik_desk(
            xyz,
            X,
            tcp_in_gf_mm=tcp_test,
            pitch_deg=None,
            pitch_candidates=(65.0, 58.0, 50.0, 42.0),
            limits_model_deg=limits,
        )
        assert sol["ok"], f"IK failed on {name} {xyz}: {sol}"
        assert sol["pos_err_mm"] < 0.05, f"IK pos error too high on {name}: {sol['pos_err_mm']}"
        max_pos_err = max(max_pos_err, sol["pos_err_mm"])

    # 5. Sideways roll IK test (roll = 0, +45, -45, +90, -90 deg at pitch = 60 deg)
    for r_des in (0.0, 45.0, -45.0, 90.0, -90.0):
        sol_r = arm.solve_ik_desk(
            [79.0, 10.0, 16.0], X, tcp_in_gf_mm=tcp_test, pitch_deg=60.0, roll_deg=r_des, limits_model_deg=limits
        )
        assert sol_r["ok"] and sol_r["pos_err_mm"] < 0.05, f"Roll {r_des} IK failed: {sol_r}"
        assert abs(((sol_r["roll_deg"] - r_des + 180.0) % 360.0) - 180.0) < 0.5, f"Roll mismatch: {sol_r}"

    print(
        f"KINEMATICS SELFTEST OK: offsets={np.round(offs, 2).tolist()} | "
        f"jacobian_max_err={jac_err:.2e} | 8/8 workspace IK + 5 roll angles ok (max_pos_err={max_pos_err:.4f} mm)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run offline FK/IK and Jacobian checks")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
