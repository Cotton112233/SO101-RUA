"""Shared SO-101 tool geometry and single-pose IK."""
from __future__ import annotations

import numpy as np

import kinematics as kin
PARK_Q5 = np.array([-3.0, -87.0, 96.5, 8.5, 5.5], dtype=float)
PARK_JAW = 0.0

# CAD estimate for a 30 mm cube with ~1.5 mm rubber grip tape on fixed jaw:
# Fixed jaw inner face at Z_gf = 0.0 mm, tip at X_gf = +6.3 mm; moving jaw opens along +Z_gf.
TCP_GF_MM = np.array([-4.0, 0.0, 17.5], dtype=float)
GRASP_PITCH_DEG = 66.0
GRASP_ROLL_DEG = 0.0
GRASP_Z_MM = 22.5         # Fixed jaw lowest tip stays at Z ≈ +4.35 mm safely above desk!
PREGRASP_BACKOFF_MM = 58.0
MID_BACKOFF_MM = 28.0
def _solve_pose(arm: kin.Arm, X: np.ndarray, offs: np.ndarray, limits, xyz, q_init=None, pitch=GRASP_PITCH_DEG):
    sol = arm.solve_ik_desk(
        xyz,
        X,
        tcp_in_gf_mm=TCP_GF_MM,
        pitch_deg=pitch,
        roll_deg=GRASP_ROLL_DEG,
        q_init_model_deg=q_init,
        limits_model_deg=limits,
    )
    if not sol["ok"] or sol["pos_err_mm"] > 0.5:
        raise RuntimeError(f"IK 不可达 xyz={np.round(xyz,1).tolist()} err={sol['pos_err_mm']:.2f}")
    sol["q_lr5"] = sol["q_model_deg"] - offs
    return sol


