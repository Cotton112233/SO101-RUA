"""Offline fault injection against the resident live backend. No devices opened."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import aim_wrist as high
import handoff
import live_backend as lb
import robot_server as rs
import live_backend as tr


class MotionContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg, cls.planes, cls.poses = high.setup()

    def setUp(self):
        self.live = lb.LiveBackendAdapter(self.reg, self.planes, self.poses, idle_park_timeout_s=0)
        self.server = rs.RobotServer(self.live)
        self.enterContext(patch("live_backend.Monitor", side_effect=AssertionError("no serial")))
        self.enterContext(patch("live_backend.loc.open_camera", side_effect=AssertionError("no cameras")))
        self.enterContext(patch("time.sleep", return_value=None))
        self.addCleanup(self.server.close)
        self.motor = Mock()
        self.motor.sample.return_value = {"units": dict(zip(tr.NAMES, [*high.PARK, 2.0]))}
        self.live._acquire_live_monitor_for_primitive = Mock(return_value=(self.motor, high.PARK, 2., False))
        self.live._keep_live_standby = Mock()
        self.live.observe = Mock(return_value={"ok": True})
        self.mgr = self.server.scene_mgr
        self.red = dict(method="stereo_3d", xyz_mm=[25., -45., 15.], xy_mm=[25., -45.],
                        stereo_frames=6, ray_gap_mm=.5, z_span_mm=1., max_xy_deviation_mm=.5)
        self.mgr.update_from_measurements({"red_block": self.red})

    def test_wrist_image_is_independent_of_pose_tolerance(self):
        self.live.capture_wrist = Mock(return_value="test-image")
        target = [120.,60.,80.]
        for dz, camera, ok in [(8,False,True),(16,False,False),(16,True,True),(28,True,False)]:
            observed = lb.plan_safe_tcp_motion(self.reg, high.PARK, [120.,60.,80.+dz], pitch_deg=70.)
            self.motor.sample.return_value["units"].update(dict(zip(tr.BODY,observed["route"][-1])))
            res = self.server.execute_tool("move_tcp", {"xyz_mm":target,"pitch_deg":70.,"capture_wrist":camera})
            self.assertEqual(res["verified"],ok,res)
            self.assertEqual(res["result"]["wrist_captured"],camera)
            self.assertEqual("wrist_image_b64" in res,camera)
            self.assertAlmostEqual(res["result"]["target_error_mm"],dz,delta=1.)

    def test_low_pose_inside_angular_park_band_requires_lift(self):
        from motion_planning import PARK_TOL_DEG, is_park_pose, plan_safe_park_route

        # Measured after a sweep was misclassified as PARK and released.
        low = np.array([-.352, -70.374, 97.143, 30.813, 4.0])
        self.assertTrue(np.all(np.abs(low - high.PARK) <= PARK_TOL_DEG))
        self.assertFalse(is_park_pose(self.reg, low))
        self.assertTrue(is_park_pose(self.reg, high.PARK))
        before_release = np.array([-.35, -70.64, 88.09, 30.2, 4.09])
        self.assertTrue(is_park_pose(self.reg, before_release, allow_sag=True))
        self.assertFalse(is_park_pose(self.reg, before_release))
        self.assertNotEqual(plan_safe_park_route(self.reg, before_release)["strategy"], "already_at_park")
        plan = plan_safe_park_route(self.reg, low)
        self.assertGreater(len(plan["route"]), 1)
        self.assertTrue(is_park_pose(self.reg, plan["route"][-1]))

    def test_policy_prefix_stays_above_handoff_height(self):
        from pose_planner import GripperModel
        from smolvla_approach import _high_prefix

        guard = high.Workspace(self.reg)
        actions = np.tile(np.r_[high.PARK + [1., 0., 0., 0., 0.], 35.], (14, 1))
        route = _high_prefix(guard, GripperModel(), high.PARK, 2., actions, [], 98.)
        self.assertEqual(np.asarray(route).shape, (6, 5))
        self.assertEqual(_high_prefix(guard, GripperModel(), high.PARK, 2., actions, [], 160.), [])

    def test_wrist_contour_must_move_with_the_lift(self):
        from wrist_geometry import same_carried_contour

        before = {"state": "visible", "count": 6, "uv": [383, 401], "area": 9981}
        after = {"state": "visible", "count": 6, "uv": [381, 396], "area": 10869}
        self.assertTrue(same_carried_contour(before, after))
        self.assertFalse(same_carried_contour(before, {**after, "uv": [381, 310]}))
        self.assertFalse(same_carried_contour(before, {**after, "count": 2}))

    def test_stop_never_parks(self):
        self.live.home = Mock()
        self.server.fault_reason = "detach"
        self.server.execute_tool("stop")
        self.live.home.assert_not_called()
        self.assertTrue(self.server.stop_event.is_set())


    def test_gripper_reports_measured_opening(self):
        res = self.server.execute_tool("set_gripper", {"opening_pct":24.})
        self.assertEqual(res["result"]["actual_opening_pct"], 2.0)
        self.assertEqual(res["result"]["actual_minus_target_pct"], -22.0)
        self.assertIsNone(res["result"]["grasp_verified"])

    def test_tower_blocks_tcp_and_push(self):
        self.mgr.state.static_obstacles = [dict(id="tower", xy_mm=[50.,-45.],
            radius_mm=21, z_bottom_mm=0, z_top_mm=90)]
        for tool, args in (("move_tcp", {"xyz_mm":[50.,-45.,25.]}),
                           ("push_object", {"object":"red","direction":"right","distance_mm":40.})):
            with self.subTest(tool=tool):
                res = self.server.execute_tool(tool,args)
                self.assertFalse(res["verified"])
                self.motor.bus.sync_write.assert_not_called()

    def test_assumed_z_cannot_verify_placement_or_replace_memory(self):
        mono = dict(method="mono_layer_xy", xy_mm=[25.,-45.], assumed_z_mm=45.,
                    frames=6, single_camera_degraded=True, max_xy_deviation_mm=.2)
        scene = {"red_block":mono}
        p = SimpleNamespace(block_key="red_block", support_xy=np.array(mono["xy_mm"]), target_layer=2)
        self.assertIsNone(handoff.placement_evidence(p, scene))
        self.mgr.update_from_measurements(scene)
        obj = self.mgr.state.objects["red_block"]
        self.assertEqual(obj.source, "single_cam_degraded")
        self.assertFalse(obj.is_currently_measured())
        self.assertIsNone(obj.xyz_mm)
        self.assertEqual(obj.last_observed_xyz_mm, self.red["xyz_mm"])
        self.assertFalse(self.server.execute_tool("verify",{"expected_relations":["on(red,table)"]})["verified"])

    def test_stop_interrupts_gripper_and_cancels_rest_of_batch(self):
        def stop_on_first_command(reg, values, **kw):
            if kw.get("normalize"):
                self.server.execute_tool("stop")
        self.motor.bus.sync_write.side_effect = stop_on_first_command
        self.live.home = Mock()
        out = self.server.execute_tool("execute_plan", {"steps":[
            {"tool":"set_gripper", "args":{"opening_pct":30.}}, {"tool":"home", "args":{}}
        ]})
        self.assertEqual(out["error_code"], "STOP_REQUESTED")
        self.assertEqual(self.motor.bus.sync_write.call_count, 2)  # initial hold, one target
        self.motor.bus.disable_torque.assert_not_called()
        self.live.home.assert_not_called()


    def test_confirmed_tcp_and_gripper_can_chain(self):
        def follow(reg, values, **kw):
            if kw.get("normalize"):
                self.motor.sample.return_value["units"].update(values)
        self.motor.bus.sync_write.side_effect = follow
        result = self.server.execute_tool("execute_plan", {"steps":[
            {"tool":"move_tcp", "args":{"xyz_mm":[25.,-45.,85.], "pitch_deg":70.}},
            {"tool":"set_gripper", "args":{"opening_pct":24.}},
        ]})
        self.assertTrue(result["verified"], result)
        self.assertLess(result["result"]["executed_steps"][0]["feedback"]["target_error_mm"], 1.)

    def test_push_requires_motion_toward_target_and_fresh_measurement(self):
        origin, goal = np.array([25.,-45.]), np.array([65.,-45.])
        plan = dict(pitch_deg=60., min_jaw_z_mm=8.)
        for actual, expected in [(None, False), ([-15.,-45.], False), ([61.,-43.],True)]:
            self.assertEqual(lb.push_result("red_block",origin,goal,actual,plan)["verified"], expected)

    def test_home_can_be_interrupted_without_unloading(self):
        q = [7.48, -4.98, 13.12, 76.8, 5.58]
        self.live._active_monitor = self.motor
        self.live._standby_active = True
        self.motor.meta = {}
        self.motor.read.side_effect = lambda reg: {"joint": 0 if reg == "Operating_Mode" else 25}
        self.motor.sample.return_value = {"units":dict(zip(tr.NAMES, [*q, 2.])), "torque":{"on":1}}
        self.motor.bus.sync_write.side_effect = lambda *a, **kw: self.server.execute_tool("stop")
        res = self.server.execute_tool("home")
        self.assertEqual(res["error_code"], "STOP_REQUESTED", res)
        self.assertTrue(self.server.stop_event.is_set())
        self.motor.bus.sync_write.assert_called_once()
        self.motor.bus.disable_torque.assert_not_called()

    def test_push_of_ring_uses_new_stereo_coordinates(self):
        self.mgr.state.static_obstacles = [dict(id="tape_ring", xy_mm=[-10.,85.], radius_mm=40.)]
        def observe(mgr, *, since=None, **kwargs):
            if since is not None:
                ring = dict(self.red, xyz_mm=[18.,85.,24.], xy_mm=[18.,85.])
                mgr.update_from_measurements({"tape_ring":ring}, now_s=since + .2)
        self.live.observe.side_effect = observe
        out = self.server.execute_tool("push_object", {"object":"tape_ring","direction":"right","distance_mm":30.})
        self.assertTrue(out["verified"], out)
        self.assertEqual(out["result"]["actual_shift_mm"], 28.)

    def test_capture_wrist_open_failure_returns_wrist_unavailable_without_fault_lock(self):
        def follow(reg, values, **kw):
            if kw.get("normalize"):
                self.motor.sample.return_value["units"].update(values)
        self.motor.bus.sync_write.side_effect = follow
        with patch("live_backend.loc.open_camera", side_effect=RuntimeError("wrist unplugged")):
            res = self.server.execute_tool("move_tcp", {"xyz_mm":[25.,-45.,85.], "pitch_deg":70., "capture_wrist":True})
        self.assertFalse(res["verified"])
        self.assertEqual(res["error_code"], "WRIST_UNAVAILABLE")
        self.assertIsNone(self.server.fault_reason)
        self.assertFalse(self.server.stop_event.is_set())

    def test_set_gripper_expect_contact_succeeds_on_real_pinch_and_rejects_stuck_jaw(self):
        # 1) Closing from 35% -> 2% stopped on a 30mm block at 16.2% -> verified=True only when expect_contact=True!
        self.live._acquire_live_monitor_for_primitive = Mock(return_value=(self.motor, high.PARK, 35., False))
        self.motor.sample.return_value["units"]["gripper"] = 16.2
        ok_pinch = self.server.execute_tool("set_gripper", {"opening_pct":2., "expect_contact":True})
        self.assertTrue(ok_pinch["verified"], ok_pinch)
        self.assertTrue(ok_pinch["result"]["resistance_detected"])
        strict_miss = self.server.execute_tool("set_gripper", {"opening_pct":2., "expect_contact":False})
        self.assertFalse(strict_miss["verified"])
        self.assertEqual(strict_miss["error_code"], "GRIPPER_TARGET_MISSED")

        # 2) Stuck jaw staying at 35% while commanding 2% MUST fail even with expect_contact=True!
        self.motor.sample.return_value["units"]["gripper"] = 35.0
        stuck = self.server.execute_tool("set_gripper", {"opening_pct":2., "expect_contact":True})
        self.assertFalse(stuck["verified"])
        self.assertEqual(stuck["error_code"], "GRIPPER_NO_CONTACT")
