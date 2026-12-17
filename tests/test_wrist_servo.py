"""Offline unit tests for minimal wrist-camera XY visual servoing (P0-1)."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import aim_wrist as high
import tool_geometry as red
import robot_server as rs
import pose_planner as pp
from trajectory import MotionStopped
import wrist_geometry
import wrist_servo as ws


class TestWristXYServo(unittest.TestCase):
    def setUp(self):
        self.s = rs.build_robot_server(mode="sim", florence_url=None)
        self.addCleanup(self.s.close)
        self.reg = self.s.reg
        self.poses = self.s.poses
        self.guard = high.Workspace(self.reg)


    def test_jacobian_sign_and_roll_invariance(self):
        """A true desk XY block offset must map to a correction pointing TOWARD the block at any roll."""
        for roll_deg in (0.0, 45.0, -60.0, 90.0):
            with self.subTest(roll_deg=roll_deg):
                sol = self.guard.arm.solve_ik_desk(
                    np.array([25.0, -25.0, 45.0]),
                    self.guard.X,
                    tcp_in_gf_mm=red.TCP_GF_MM,
                    pitch_deg=70.0,
                    roll_deg=roll_deg,
                    limits_model_deg=self.guard.limits,
                )
                self.assertTrue(sol["ok"])
                T = self.guard.X @ self.guard.arm.forward(sol["q_model_deg"])
                # Synthetic true block offset in desk XY: (+6 mm, -5 mm) from current TCP
                true_dxy = np.array([6.0, -5.0, 0.0])
                # Project into wrist camera axes (+u = +Z_gf, +v = -Y_gf)
                du_mm = float(T[:3, 2] @ true_dxy)
                dv_mm = float((-T[:3, 1]) @ true_dxy)
                target = ws.target_offset_px(pp.MAX_OPEN_PCT)
                obs_offset_px = target + np.array([du_mm, dv_mm]) / ws.MM_PER_PX_AT_TIPS
                step = ws.compute_xy_step_mm(T, obs_offset_px, pp.MAX_OPEN_PCT, dz_mm=0.0, gain=1.0, max_step_mm=20.0)
                self.assertTrue(step["ok"], step)
                np.testing.assert_allclose(step["dxy_mm"], true_dxy[:2], atol=0.15)

    def test_target_deadband_and_step_clamping(self):
        target = ws.target_offset_px(pp.MAX_OPEN_PCT)
        # Centered 'between' within deadband (norm 11.3 px <= 14 px) needs no servo move
        aligned = {"state": "between", "count": 6, "offset_px": (target + np.array([8.0, -8.0])).tolist()}
        self.assertFalse(ws.needs_servo(aligned, pp.MAX_OPEN_PCT))
        # Large 'offset' triggers servo and clamps single step to <= 8.0 mm
        off_hit = {"state": "offset", "count": 6, "offset_px": (target + np.array([180.0, -140.0])).tolist()}
        self.assertTrue(ws.needs_servo(off_hit, pp.MAX_OPEN_PCT))
        sol = self.guard.arm.solve_ik_desk(
            np.array([25.0, -25.0, 45.0]),
            self.guard.X,
            tcp_in_gf_mm=red.TCP_GF_MM,
            pitch_deg=70.0,
            roll_deg=0.0,
            limits_model_deg=self.guard.limits,
        )
        T = self.guard.X @ self.guard.arm.forward(sol["q_model_deg"])
        step = ws.compute_xy_step_mm(T, off_hit["offset_px"], pp.MAX_OPEN_PCT, dz_mm=28.0)
        self.assertTrue(step["ok"])
        self.assertLessEqual(step["step_norm_mm"], ws.DEFAULT_MAX_STEP_MM + 1e-6)
        self.assertGreater(step["step_norm_mm"], 7.5)


    def test_parallax_target_and_green_shadow_wrist_segmentation(self):
        import cv2
        t0 = ws.target_offset_px(pp.MAX_OPEN_PCT, dz_mm=0.0)
        t28 = ws.target_offset_px(pp.MAX_OPEN_PCT, dz_mm=28.0)
        # Empirically measured parallax at dz=28 sits ~35 px left and ~58 px up from dz=0
        self.assertLess(t28[0], t0[0] - 30.0)
        self.assertLess(t28[1], t0[1] - 50.0)

        # Synthetic dark-shadowed green block + cool-grey desk shadow corner must detect ONLY the green block
        img = np.full((480, 640, 3), 185, dtype=np.uint8)
        img[:220, :260] = (32, 36, 30)  # Dark desk shadow with slight green bias (g-max(r,b)=4 < 10)
        img[220:360, 340:500] = (12, 32, 8)  # Half-shadowed real green cube (g-max(r,b)=20, v=32)
        res = wrist_geometry.observe(img, 35.0, color="green", allow_edge=True)
        self.assertEqual(res["state"], "between", res)
        self.assertGreater(res["uv"][0], 300.0)


if __name__ == "__main__":
    unittest.main()
