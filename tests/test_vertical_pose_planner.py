"""Offline kinematic and swept-volume tests for Phase 2 vertical pose planner and gripper model."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aim_wrist as high
import pose_planner as pp


class TestVerticalPosePlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg, cls.planes, cls.poses = high.setup()
        cls.arm = pp.kin.Arm()

    def test_codex_reference_vertical_column_margins(self):
        """Reproduce Codex's 30 mm / 1 mm continuous vertical IK screening margins."""
        p80_pick = pp.analyze_vertical_column((1.2, -1.5), 25.5, 80.0, self.reg, roll_deg=0.0, height_mm=30.0, arm=self.arm)
        p74_pick = pp.analyze_vertical_column((1.2, -1.5), 25.5, 74.0, self.reg, roll_deg=0.0, height_mm=30.0, arm=self.arm)
        p80_place = pp.analyze_vertical_column((15.2, 70.3), 65.0, 80.0, self.reg, roll_deg=0.0, height_mm=30.0, arm=self.arm)
        p74_place = pp.analyze_vertical_column((15.2, 70.3), 65.0, 74.0, self.reg, roll_deg=0.0, height_mm=30.0, arm=self.arm)

        self.assertTrue(p80_pick["ok"])
        self.assertAlmostEqual(p80_pick["min_margin_deg"], 19.15, delta=0.5)
        self.assertTrue(p74_pick["ok"])
        self.assertAlmostEqual(p74_pick["min_margin_deg"], 30.33, delta=0.5)
        self.assertTrue(p80_place["ok"])
        self.assertAlmostEqual(p80_place["min_margin_deg"], 0.0, delta=0.5)
        self.assertTrue(p74_place["ok"])
        self.assertAlmostEqual(p74_place["min_margin_deg"], 12.11, delta=0.5)
        self.assertAlmostEqual(p74_pick["tool_to_neg_z_deg"], 16.0, delta=0.2)
        self.assertAlmostEqual(p74_pick["clamp_axis_tilt_deg"], 16.0, delta=0.2)

    def test_joint_planner_selects_steeper_same_attitude_over_66_deg(self):
        """Joint planner should prefer steeper near-vertical same-pose (e.g. 74 deg) over hardcoded 66 deg."""
        plan = pp.plan_pick_place_trajectory(
            (1.2, -1.5),
            (15.2, 70.3),
            self.reg,
            self.poses,
            pick_support_top_z_mm=0.0,
            place_support_top_z_mm=30.0,
            obstacles=[{"id": "green_block", "xy_mm": [15.2, 70.3], "radius_mm": 21.0, "z_bottom_mm": 0.0, "z_top_mm": 30.0}],
            place_support_id="green_block",
            arm=self.arm,
        )
        self.assertTrue(plan["ok"], plan)
        self.assertTrue(plan["same_attitude"])
        self.assertGreaterEqual(plan["pick_pitch_deg"], 72.0)
        self.assertEqual(plan["pick_pitch_deg"], plan["place_pitch_deg"])
        self.assertGreaterEqual(plan["min_margin_deg"], 8.0)
        self.assertLessEqual(plan["max_joint_step_deg"], 2.5)
        self.assertEqual(plan["cube_bottom_tilt_deg"], 0.0)
        # Honest calibration & rehearsal flags: new steeper pitch MUST require rehearsal & real depth calibration!
        self.assertTrue(plan["requires_rehearsal"])
        self.assertFalse(plan["depth_and_release_calibrated"])
        self.assertEqual(plan["gripper_calibration_source"], "cad_nominal")

    def test_multi_layer_3_block_tower_planning_and_temp_spot(self):
        """Verify 3-step tower planning: red(L2 on green) -> temp(L1), blue(L1) -> green(L2), red(L1) -> blue(L3)."""
        green_xy = [15.0, 55.0]
        blue_xy = [55.0, -25.0]
        obs_initial = [
            {"id": "green_block", "xy_mm": green_xy, "radius_mm": 21.0, "z_bottom_mm": 0.0, "z_top_mm": 30.0},
            {"id": "red_block", "xy_mm": green_xy, "radius_mm": 21.0, "z_bottom_mm": 30.0, "z_top_mm": 60.0},
            {"id": "blue_block", "xy_mm": blue_xy, "radius_mm": 21.0, "z_bottom_mm": 0.0, "z_top_mm": 30.0},
            {"id": "tape_ring", "xy_mm": [-45.0, 125.0], "radius_mm": 50.0, "z_bottom_mm": 0.0, "z_top_mm": 52.0},
        ]
        spot = pp.find_clear_temp_spot(obs_initial, self.reg, self.poses, arm=self.arm)
        self.assertIsNotNone(spot)
        temp_xy = spot["xy_mm"]
        self.assertGreaterEqual(np.linalg.norm(np.array(temp_xy) - np.array(green_xy)), 55.0)
        self.assertGreaterEqual(np.linalg.norm(np.array(temp_xy) - np.array(blue_xy)), 55.0)

        # Step 1: Unstack red from top of green (support top z = 30) to temp spot on table (support top z = 0)
        p1 = pp.plan_pick_place_trajectory(
            green_xy, temp_xy, self.reg, self.poses,
            pick_support_top_z_mm=30.0, place_support_top_z_mm=0.0,
            obstacles=[o for o in obs_initial if o["id"] != "red_block"],
            pick_object_id="red_block", arm=self.arm,
        )
        self.assertTrue(p1["ok"], p1)
        self.assertAlmostEqual(p1["pick_tcp_mm"][2], 55.5, delta=0.5)
        self.assertAlmostEqual(p1["place_tcp_mm"][2], 29.0, delta=1.5)

        # Step 2: Stack blue (table top z = 0) onto green (top z = 30)
        obs_s2 = [
            {"id": "green_block", "xy_mm": green_xy, "radius_mm": 21.0, "z_bottom_mm": 0.0, "z_top_mm": 30.0},
            {"id": "red_block", "xy_mm": temp_xy, "radius_mm": 21.0, "z_bottom_mm": 0.0, "z_top_mm": 30.0},
        ]
        p2 = pp.plan_pick_place_trajectory(
            blue_xy, green_xy, self.reg, self.poses,
            pick_support_top_z_mm=0.0, place_support_top_z_mm=30.0,
            obstacles=obs_s2, pick_object_id="blue_block", place_support_id="green_block", arm=self.arm,
        )
        self.assertTrue(p2["ok"], p2)

        # Step 3: Stack red (temp table top z = 0) onto blue (layer 2 top z = 60 -> layer 3!)
        obs_s3 = [
            {"id": "green_block", "xy_mm": green_xy, "radius_mm": 21.0, "z_bottom_mm": 0.0, "z_top_mm": 30.0},
            {"id": "blue_block", "xy_mm": green_xy, "radius_mm": 21.0, "z_bottom_mm": 30.0, "z_top_mm": 60.0},
        ]
        p3 = pp.plan_pick_place_trajectory(
            temp_xy, green_xy, self.reg, self.poses,
            pick_support_top_z_mm=0.0, place_support_top_z_mm=60.0,
            obstacles=obs_s3, pick_object_id="red_block", place_support_id="blue_block", arm=self.arm,
        )
        self.assertTrue(p3["ok"], p3)
        self.assertGreater(p3["place_tcp_mm"][2], 85.0)
        self.assertGreaterEqual(p3["pick_metrics"]["margin_deg"], 8.0)
        self.assertGreaterEqual(p3["place_metrics"]["margin_deg"], 8.0)
        self.assertGreaterEqual(p3["min_physical_margin_deg"], 8.0)

    def test_single_moving_jaw_opening_center_shift_and_measured_override(self):
        gm = pp.GripperModel()
        c0 = gm.grasp_center_gf(0.0)
        c16 = gm.grasp_center_gf(16.0)
        c35 = gm.grasp_center_gf(35.5)
        f0 = gm.fixed_jaw_offset_gf(0.0)
        f35 = gm.fixed_jaw_offset_gf(35.5)
        # Fixed jaw stays fixed while grasp center moves along +Z_gf as moving jaw opens!
        self.assertTrue(np.allclose(f0, f35))
        self.assertLess(c0[2], c16[2])
        self.assertLess(c16[2], c35[2])
        self.assertEqual(gm.calibration_source, "cad_nominal")
        # Loading measured data switches calibration_source to measured and interpolates accurately
        gm.load_measured_curve([
            {"opening_pct": 16.0, "grasp_center_gf_mm": [-3.8, 0.2, 16.4], "fixed_jaw_offset_gf_mm": [-4.0, 0.0, 0.0]},
            {"opening_pct": 36.0, "grasp_center_gf_mm": [-5.2, 0.2, 29.8], "fixed_jaw_offset_gf_mm": [-4.0, 0.0, 0.0]},
        ])
        self.assertEqual(gm.calibration_source, "measured")
        self.assertAlmostEqual(float(gm.grasp_center_gf(26.0)[2]), 23.1, places=2)

    def test_object_in_gripper_transform_under_attitude_change(self):
        """When pick pitch != place pitch, held block center must still land on desired place XY/Z."""
        X = np.asarray(self.reg["desk_from_base"], float)
        limits = pp.kin.calibrated_model_limits_deg(self.reg["cached"], self.arm, 3.0)
        pick_blk = np.array([1.2, -1.5, 15.0])
        sol_pick = self.arm.solve_ik_desk([1.2, -1.5, 25.5], X, tcp_in_gf_mm=pp.tcp_geometry.TCP_GF_MM, pitch_deg=74.0, roll_deg=0.0, limits_model_deg=limits)
        T_gf_blk = pp.compute_block_in_gripper(sol_pick["T_desk_gf"], pick_blk)

        place_blk = np.array([15.2, 70.3, 48.5])
        _, sol_place, tilt = pp.tcp_target_for_held_block(
            self.arm, X, limits, place_blk, T_gf_blk, pitch_deg=66.0, roll_deg=0.0, tcp_gf_mm=pp.tcp_geometry.TCP_GF_MM
        )
        self.assertTrue(sol_place["ok"])
        T_desk_blk, tilt2 = pp.predict_block_pose_in_desk(sol_place["T_desk_gf"], T_gf_blk)
        self.assertLess(np.linalg.norm(T_desk_blk[:3, 3] - place_blk), 0.3)
        self.assertAlmostEqual(tilt, 8.0, delta=0.5)
        self.assertAlmostEqual(tilt, tilt2, places=3)

    def test_displacement_root_cause_classification(self):
        d1 = pp.classify_displacement(pre_grasp_block_xy=[0, 0], post_pinch_block_xy=[6.2, 0.5])
        self.assertIn("grasp_shift", d1["causes"])
        d2 = pp.classify_displacement(post_pinch_block_xy=[0, 0], post_lift_block_xy=[0.5, 5.5])
        self.assertIn("carry_slip", d2["causes"])
        d3 = pp.classify_displacement(pre_release_expected_xy=[15, 55], post_release_block_xy=[21, 55])
        self.assertIn("release_slip", d3["causes"])
        d4 = pp.classify_displacement(initial_support_xy=[-4.7, 33.8], pre_release_support_xy=[49.6, 29.9])
        self.assertIn("target_moved", d4["causes"])
        self.assertGreater(d4["target_moved_mm"], 50.0)

    def test_swept_volume_rejects_obstacle_intrusion(self):
        """Confirm swept-volume check rejects trajectories where held cube or open jaw clips an obstacle."""
        bad_obs = [{"id": "tape_ring", "xy_mm": [-25.0, 105.0], "radius_mm": 50.0, "z_bottom_mm": 0.0, "z_top_mm": 52.0}]
        res = pp.plan_pick_place_trajectory(
            [15.0, 55.0], [0.0, -10.0], self.reg, self.poses,
            pick_support_top_z_mm=30.0, place_support_top_z_mm=0.0,
            obstacles=bad_obs, arm=self.arm,
        )
        self.assertFalse(res["ok"])
        self.assertTrue(any("collision_tape_ring" in r for r in res.get("rejected_sample", [])))


if __name__ == "__main__":
    unittest.main()
