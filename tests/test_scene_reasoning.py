import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import robot_server as rs
from qwen_brain import InProcessRobotClient, QwenBrain
from scene_evidence import materially_changed, scene_delta


def measurement(x, y, z):
    return dict(method="stereo_3d", xyz_mm=[x,y,z], xy_mm=[x,y], stereo_frames=6,
                ray_gap_mm=.5, z_span_mm=1., max_xy_deviation_mm=.5)


class SceneReasoning(unittest.TestCase):
    def setUp(self):
        self.s = rs.build_robot_server(mode="sim", florence_url=None)
        self.addCleanup(self.s.close)
        self.call = self.s.execute_tool

    def test_tool_profiles(self):
        client = InProcessRobotClient(self.s)
        llm = Mock(observe_first=False)
        tools = QwenBrain(client, llm).tools
        names = {t["function"]["name"] for t in tools}
        self.assertEqual(names, {"observe", "move_tcp", "set_gripper"})
        self.assertFalse({"pick", "place_on", "dismiss_object", "preview_push", "push_object", "triangulate", "pixel_to_world", "stop", "get_image", "verify"} & names)
        self.assertEqual({t["function"]["name"] for t in QwenBrain(client, llm, full_tools=True).tools}, names)
        obs = self.call("observe", {})
        self.assertIn("arm_state", obs["result"])
        self.assertEqual(obs["result"]["arm_state"]["mode"], "sim")


    def test_camera_som_draws_desk_grid_without_altering_raw_frame(self):
        raw = np.full((480, 640, 3), 235, np.uint8)
        raw_before = raw.copy()
        pose, aux = self.s.poses
        self.s.scene_mgr.update_from_measurements(
            {"red_block": measurement(25.0, -45.0, 15.0)},
            now_s=1.0, world_bgr=raw, aux_bgr=raw.copy(), pose_world=pose, pose_aux=aux,
        )
        som = self.s.scene_mgr.render_som_image()
        # Raw frame held in SceneManager MUST remain pristine for FootprintEvidence / get_image
        np.testing.assert_array_equal(raw, raw_before)
        np.testing.assert_array_equal(self.s.scene_mgr.latest_frames().world_bgr, raw_before)
        # Annotated SoM MUST contain the projected calibrated grid lines near desk origin (0, 0)
        from desk_geometry import project
        u0, v0 = map(round, project(pose, [0.0, 0.0, 0.0]))
        self.assertGreater(int(np.abs(som[v0 - 10:v0 + 11, u0 - 10:u0 + 11].astype(int) - 235).max()), 20)

    def test_relaxed_sweep_tolerance_and_outer_push_margin(self):
        from motion_planning import PUSH_MARGIN_DEG, SWEEP_TOL_MM, cartesian_push_result, plan_safe_push_trajectory
        import aim_wrist as high
        # Outer desk push (X=115 -> 160, p_end_x=134) succeeds cleanly with 2.0 deg margin
        plan = plan_safe_push_trajectory(
            self.s.reg, high.PARK, [115.0, 45.0], [160.0, 45.0], obj_radius_mm=22.0, push_z_mm=24.0,
        )
        self.assertGreaterEqual(plan["min_margin_deg"], PUSH_MARGIN_DEG)
        # Loose SO-101 contact sag of 18.4 mm is accepted (<= SWEEP_TOL_MM=25), while 40 mm miss fails
        self.assertEqual(SWEEP_TOL_MM, 25.0)
        sag = cartesian_push_result(None, np.array([100., 40.]), np.array([140., 40.]), None, plan, np.array([114., 40., 24.]), 18.4)
        self.assertTrue(sag["result"]["motion_verified"])
        self.assertTrue(sag["ok"])
        miss = cartesian_push_result(None, np.array([100., 40.]), np.array([140., 40.]), None, plan, np.array([70., 40., 24.]), 40.0)
        self.assertFalse(miss["result"]["motion_verified"])
        self.assertEqual(miss["error_code"], "PUSH_TCP_MISSED")

    def test_terminal_hardware_error_stops_repeat_loop(self):
        """Hardware disconnect (HARDWARE_ERROR) disables tools on next step so Qwen replies cleanly instead of spinning 12x."""
        seen_tools: list[int] = []
        self.s.backend.move_tcp = Mock(return_value={
            "ok": False, "verified": False, "error_code": "HARDWARE_ERROR",
            "retryable": False, "message": "Could not connect on port 'COM8'",
        })

        class FaultLLM:
            def __init__(self):
                self.n = 0

            def complete(self, messages, tools, **kw):
                self.n += 1
                seen_tools.append(len(tools))
                if self.n == 1:
                    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {
                            "name": "move_tcp", "arguments": json.dumps({"xyz_mm": [90, 40, 90], "capture_wrist": True})
                        }}
                    ]}}]}
                return {"choices": [{"message": {"role": "assistant", "content": "COM8 未连接，已停止尝试并向您汇报。"}}]}

        out = QwenBrain(InProcessRobotClient(self.s), FaultLLM(), enable_vision=False, verbose=False).run_turn("去红块上方拍照")
        self.assertEqual(out["status"], "completed")
        self.assertEqual(out["steps"], 2)
        self.assertEqual(seen_tools, [3, 0])

    def test_sagged_park_preflight_and_wrist_parked_label(self):
        import aim_wrist as high
        from motion_planning import HIGH_STANDBY_LR5

        ws = high.Workspace(self.s.reg)
        q_sagged = np.array([0.79, -77.93, 96.88, 12.97, -0.22], dtype=float)
        for allow_high in (False, True):
            floor, route = ws.preflight(q_sagged, HIGH_STANDBY_LR5, allow_high_start=allow_high)
            self.assertGreater(len(route), 1)
            self.assertTrue(np.isfinite(route).all())
            self.assertGreater(floor, 52.0)

        # Deep unpowered resting PARK sag measured on live hardware (T_z ≈ 59.5mm, pts_z_min ≈ 50.8mm)
        q_deep_sag = np.array([0.79, -73.93, 96.88, 12.97, -0.22], dtype=float)
        floor_deep, route_deep = ws.preflight(q_deep_sag, HIGH_STANDBY_LR5, allow_high_start=False)
        self.assertGreater(len(route_deep), 1)
        self.assertTrue(np.isfinite(route_deep).all())
        self.assertGreater(floor_deep, 40.0)
        for q_step in route_deep[:5]:
            self.assertGreaterEqual(ws.check(q_step, measured=True), floor_deep - 1.5)

        self.s.backend.parked = True
        with patch.object(self.s.backend, "capture_wrist", return_value="fake-wrist-b64"):
            img_res = self.call("get_image", {"camera": "wrist"})
        self.assertTrue(img_res["verified"], img_res)
        self.assertTrue(img_res["result"]["arm_parked"])
        self.assertIsNone(img_res["result"]["held_object"])

    def test_lift_from_horizontal_pose_has_no_wrist_flip(self):
        from motion_planning import HIGH_STANDBY_LR5, plan_safe_tcp_motion

        first = plan_safe_tcp_motion(
            self.s.reg, HIGH_STANDBY_LR5, [4.8, 28.5, 50.6], pitch_deg=15.0, opening_pct=0.3
        )
        q5 = first["route"][-1]
        second = plan_safe_tcp_motion(
            self.s.reg, q5, [-5.0, 35.0, 50.0], pitch_deg=15.0, opening_pct=0.3
        )
        route = np.asarray(second["route"], dtype=float)
        self.assertGreater(len(route), 2)
        self.assertGreaterEqual(second["min_jaw_z_mm"], 1.0)
        max_step = float(np.max(np.abs(np.diff(route, axis=0))))
        self.assertLessEqual(max_step, 2.0)

    def test_shorter_push_is_a_suggestion(self):
        self.call("observe", {})
        initial = self.s.backend.sim_q_lr5.copy()
        for xy,dist,z in [([100,50],80,22),([130,40],60,25)]:
            args = dict(start_xy_mm=xy,distance_mm=dist,push_z_mm=z,direction="right")
            for tool in ("preview_push","push_object"):
                r = self.call(tool,args)
                self.assertFalse(r["verified"])
                shorter = r["result"]["suggested_distance_mm"]
                self.assertLess(shorter,dist)
                self.assertTrue(self.call("preview_push", dict(args,distance_mm=shorter))["verified"])
        np.testing.assert_array_equal(self.s.backend.sim_q_lr5,initial)

    def test_geometry_roundtrip(self):
        for xyz in ([25,-45,15], [-13,40,76.9], [0,0,0]):
            p = self.call("project_world", {"xyz_mm":xyz})["result"]
            for key in ("world", "aux"):
                r = self.call("pixel_to_world", {"camera":key, "uv":p[key], "z_mm":xyz[2]})
                np.testing.assert_allclose(r["result"]["xyz_mm"], xyz, atol=.02)
            tri = self.call("triangulate", {"world_uv":p["world"], "aux_uv":p["aux"]})
            np.testing.assert_allclose(tri["result"]["xyz_mm"], xyz, atol=.02)
        self.assertFalse(self.call("pixel_to_world", {"camera":"aux","uv":[641,90],"z_mm":0})["verified"])
        self.assertEqual(self.s.scene_mgr.scene_version, 0)


    def test_tower_evidence(self):
        before = {"red_block":[-13,40,76.95]}
        after = {"green_block":[-9.4,80.95,17.65],"blue_block":[-2.2,29.5,17.25]}
        delta = scene_delta(before, after)
        self.assertEqual(delta["highest_measured_z_mm"],[76.95,17.65])
        self.assertEqual(delta["lost"],["red_block"])
        a = {"objects":[{"id":1,"xyz_mm":[0,0,15]}]}
        b = {"objects":[{"id":1,"xyz_mm":[1,0,15]}]}
        self.assertFalse(materially_changed(a,b))
        b["objects"][0]["xyz_mm"][0] = 20
        self.assertTrue(materially_changed(a,b))
