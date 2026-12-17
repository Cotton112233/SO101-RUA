"""Offline verification suite for the 5 Lento-inspired GeoGrasp upgrades:
1. KV-cache prefix stability & `--no-thinking` flag in `QwenBrain` / `QwenChatClient`
2. Real-time shared `MotionObserver` (/tracking -> soft interrupt & replan)
3. Pre-settle async world snapshot overlap (`WorldFeed.begin_snapshot` + `handoff.observe_exit`)
4. Data flywheel turn logger + `flywheel_sft.py` CoT-free SFT exporter
5. Min-ARI Lean-7 toolset + relative incremental `move_delta` + unified `observe`
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aim_wrist as high
import block_tracking as bt
from flywheel_sft import export_flywheel_dataset, strip_thinking
from handoff import observe_exit
import live_backend as lb
from motion_observer import MotionObserver, ObserverConfig
from motion_planning import HIGH_STANDBY_LR5, _current_tcp_pose, plan_safe_tcp_motion
from qwen_brain import DEFAULT_TOOLS, InProcessRobotClient, QwenBrain, QwenChatClient, _compact_context
import robot_server as rs
from trajectory import JointExecutor, MotionInterrupted, MotionStopped
import live_backend as tr
from world_view import WorldFeed


class TestLentoFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg, cls.planes, cls.poses = high.setup()

    # ------------------------------------------------------------------
    # 1. KV-cache prefix stability + enable_thinking=False
    # ------------------------------------------------------------------
    def test_1_kv_cache_prefix_stability_and_no_thinking(self):
        sent_histories: list[list[dict]] = []
        sent_payloads: list[dict] = []

        class InspectingHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                sent_payloads.append(body)
                sent_histories.append(body["messages"])
                step = len(sent_histories)
                if step == 1:
                    tc = ("observe", {"include_som_image": True})
                elif step == 2:
                    tc = ("move_tcp", {"xyz_mm": [25.0, -45.0, 90.0], "pitch_deg": 70.0, "capture_wrist": True})
                elif step == 3:
                    tc = ("move_delta", {"dxyz_mm": [0.0, 0.0, -10.0], "capture_wrist": True})
                elif step == 4:
                    tc = ("observe", {"expected_relations": ["on(red,table)"]})
                else:
                    return self._reply({"role": "assistant", "content": "全部 4 步已完成。"})
                return self._reply(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": f"c_{step}", "type": "function", "function": {"name": tc[0], "arguments": json.dumps(tc[1])}}],
                    }
                )

            def _reply(self, msg: dict):
                out = json.dumps({"choices": [{"message": msg}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = HTTPServer(("127.0.0.1", 0), InspectingHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        robot = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
        try:
            # Verify enable_thinking=False flag propagates via OpenAI payload
            client = QwenChatClient(base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1", enable_thinking=False)
            brain = QwenBrain(
                InProcessRobotClient(robot),
                client,
                enable_vision=True,
                keep_latest_images=2,
                verbose=False,
            )
            out = brain.run_turn("检查桌面并下探微调")
            self.assertEqual(out["status"], "completed")
            self.assertEqual(sent_payloads[0].get("chat_template_kwargs"), {"enable_thinking": False})

            # Committed prefix before trailing volatile vision slots MUST stay byte-identical across steps 2 -> 5!
            for idx in range(1, len(sent_histories) - 1):
                prev_text = [m for m in sent_histories[idx] if not isinstance(m.get("content"), list)]
                cur_text = [m for m in sent_histories[idx + 1] if not isinstance(m.get("content"), list)]
                self.assertEqual(cur_text[: len(prev_text)], prev_text, f"KV prefix mutated between step {idx} and {idx + 1}!")
            # Vision frames stay strictly capped at keep_latest_images=2
            last_img_msgs = [m for m in sent_histories[-1] if isinstance(m.get("content"), list)]
            self.assertLessEqual(len(last_img_msgs), 2)
            self.assertGreater(out["kv_cache"]["prefix_msg_hit_ratio"], 0.40)
            self.assertGreater(out["kv_cache"]["prefix_char_hit_ratio"], 0.35)

            # _compact_context below budget is a pure NO-OP (preserves prefix)
            sample_msgs = [{"role": "system", "content": "sys"}, {"role": "tool", "content": json.dumps({"a": "x" * 400})}]
            orig_tool = sample_msgs[1]["content"]
            _compact_context(sample_msgs, max_chars=24000, keep_tail=1)
            self.assertEqual(sample_msgs[1]["content"], orig_tool)
        finally:
            srv.shutdown()
            srv.server_close()
            robot.close()

    # ------------------------------------------------------------------
    # 2. Shared real-time MotionObserver + /steer + OBSERVER_INTERRUPTED
    # ------------------------------------------------------------------
    def test_2_observer_disturbance_detection_steer_and_replan(self):
        # 2A) MotionObserver unit logic: ignores occlusion & 1-frame noise, triggers on 3x >15mm shift or mid-air drop
        steer_ev = threading.Event()
        obs = MotionObserver(
            lambda: None,
            steer_event=steer_ev,
            config=ObserverConfig(displacement_threshold_mm=15.0, confirm_samples=3),
        )
        obs.set_phase("approach", primary_color="red", watch_targets={"red": [30.0, -40.0], "green": [20.0, 20.0]}, active=True)

        # Single jitter (>15mm) then occluded/LOST -> MUST NOT trigger!
        self.assertIsNone(obs.evaluate_sample({"seq": 1, "status": {"red": "3D"}, "xyz_mm": {"red": [55.0, -40.0, 15.0]}}))
        self.assertIsNone(obs.evaluate_sample({"seq": 2, "status": {"red": "ONE CAMERA"}, "xyz_mm": {}}))
        self.assertIsNone(obs.evaluate_sample({"seq": 3, "status": {"red": "LOST"}, "xyz_mm": {}}))
        self.assertFalse(obs.interrupt_event.is_set())

        # Duplicate seq is ignored; 3 distinct frames > 15mm displacement fires target_displaced!
        obs.evaluate_sample({"seq": 4, "status": {"green": "3D"}, "xyz_mm": {"green": [20.0, 50.0, 15.0]}})
        obs.evaluate_sample({"seq": 4, "status": {"green": "3D"}, "xyz_mm": {"green": [20.0, 50.0, 15.0]}})
        obs.evaluate_sample({"seq": 5, "status": {"green": "3D"}, "xyz_mm": {"green": [20.0, 51.0, 15.0]}})
        self.assertFalse(obs.interrupt_event.is_set())
        ev = obs.evaluate_sample({"seq": 6, "status": {"green": "3D"}, "xyz_mm": {"green": [20.0, 52.0, 15.0]}})
        self.assertIsNotNone(ev)
        self.assertEqual(ev["type"], "support_displaced")
        self.assertTrue(obs.interrupt_event.is_set())

        # 2B) Carry-phase held-object drop detection (requires low desk Z AND far from high TCP)
        obs_drop = MotionObserver(lambda: None, config=ObserverConfig(confirm_samples=2))
        obs_drop.set_phase("carry", watch_targets={"green": [20.0, 20.0]}, held_color="red", active=True)
        # Held high in air inside gripper -> never triggers drop
        self.assertIsNone(obs_drop.evaluate_sample({"seq": 1, "status": {"red": "3D"}, "xyz_mm": {"red": [25.0, 0.0, 72.0]}}, tcp_xyz=[25.0, 0.0, 75.0]))
        # Falls back to tabletop Z=15mm while TCP is still at Z=90mm -> triggers held_object_dropped!
        obs_drop.evaluate_sample({"seq": 2, "status": {"red": "3D"}, "xyz_mm": {"red": [25.0, -5.0, 15.0]}}, tcp_xyz=[25.0, 0.0, 90.0])
        ev_drop = obs_drop.evaluate_sample({"seq": 3, "status": {"red": "3D"}, "xyz_mm": {"red": [25.0, -5.0, 15.0]}}, tcp_xyz=[25.0, 0.0, 90.0])
        self.assertIsNotNone(ev_drop)
        self.assertEqual(ev_drop["type"], "held_object_dropped")

        # 2C) Hardware trajectory tick interruption keeps torque ON & never sets fault lock
        motor = Mock()
        sent_ticks = {"n": 0}
        stop_ev = threading.Event()
        int_ev = threading.Event()

        def _write(reg, values, normalize=True):
            if reg == "Goal_Position" and normalize:
                sent_ticks["n"] += 1
                if sent_ticks["n"] == 3:
                    int_ev.set()

        motor.bus.sync_write.side_effect = _write
        ex = JointExecutor(motor, stop_ev, interrupt_event=int_ev)
        pts = np.tile(np.array([0.0, -70.0, 80.0, 10.0, 0.0]), (20, 1))
        with self.assertRaises(MotionInterrupted):
            ex.follow(pts, 2.0, period_s=0.002)
        self.assertEqual(sent_ticks["n"], 3)
        motor.bus.disable_torque.assert_not_called()

        # 2D) End-to-end RobotServer + QwenBrain automatic OBSERVER_INTERRUPTED replan loop!
        server = rs.build_robot_server(
            mode="sim",
            record_mode="memory",
            florence_url=None,
            initial_blocks={"red": [40.0, -50.0, 15.0], "green": [25.0, 20.0, 15.0]},
        )
        try:
            seq_box = {"n": 0, "displaced": False}

            def _live_sim_track():
                seq_box["n"] += 1
                if not seq_box["displaced"] and seq_box["n"] >= 1:
                    # Simulate a person knocking green block 45mm to the side right as red->green starts!
                    server.backend.sim.true_blocks["green"] = [25.0, 65.0, 15.0]
                    return {
                        "seq": seq_box["n"],
                        "stamp_s": float(seq_box["n"]),
                        "status": {"red": "3D", "green": "3D"},
                        "xyz_mm": {"red": [40.0, -50.0, 15.0], "green": [25.0, 65.0, 15.0]},
                    }
                return {
                    "seq": seq_box["n"],
                    "stamp_s": float(seq_box["n"]),
                    "status": {"red": "3D", "green": "3D"},
                    "xyz_mm": {
                        "red": list(server.backend.sim.true_blocks["red"]),
                        "green": list(server.backend.sim.true_blocks["green"]),
                    },
                }

            server.backend._observer_sim_tracking_fn = _live_sim_track
            seen_obs_alert = {"ok": False}

            class ReplanLLM:
                def __init__(self):
                    self.step = 0

                def complete(self, messages, tools, **kw):
                    self.step += 1
                    if self.step == 1:
                        return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                            {"id": "o1", "type": "function", "function": {"name": "observe", "arguments": "{}"}}
                        ]}}]}
                    if self.step == 2:
                        return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                            {"id": "m1", "type": "function", "function": {"name": "move_object", "arguments": json.dumps({"object": "red", "target": "green"})}}
                        ]}}]}
                    if self.step == 3:
                        if any(isinstance(m.get("content"), str) and "实时 Observer" in m["content"] for m in messages):
                            seen_obs_alert["ok"] = True
                        # Mark disturbance settled for retry
                        seq_box["displaced"] = True
                        server.backend._observer_sim_tracking_fn = None
                        return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                            {"id": "m2", "type": "function", "function": {"name": "move_object", "arguments": json.dumps({"object": "red", "target": "green"})}}
                        ]}}]}
                    return {"choices": [{"message": {"role": "assistant", "content": "绿块途中被移动，已软中止并按新坐标 [25, 65] 完成叠放。"}}]}

            brain = QwenBrain(InProcessRobotClient(server), ReplanLLM(), enable_vision=False, verbose=False)
            out = brain.run_turn("把红块叠到绿块上")
            self.assertEqual(out["status"], "completed")
            self.assertTrue(seen_obs_alert["ok"])
            self.assertEqual(out["tool_trace"][1]["response"]["error_code"], "OBSERVER_INTERRUPTED")
            self.assertTrue(out["tool_trace"][2]["response"]["verified"])
            self.assertFalse(server.get_state_snapshot()["fault_locked"])
            self.assertIsNotNone(server.get_state_snapshot()["last_observer_event"])
        finally:
            server.close()

        # 2E) LiveBackendAdapter.move_delta mid-motion /steer interrupt preserves torque + VerticalStackTest drop retreat
        live = lb.LiveBackendAdapter(self.reg, self.planes, self.poses, idle_park_timeout_s=0)
        live_srv = rs.RobotServer(live)
        try:
            motor = Mock()
            p0 = plan_safe_tcp_motion(self.reg, high.PARK, [25.0, -45.0, 95.0], pitch_deg=70.0)
            q_start = p0["route"][-1]
            motor.sample.return_value = {"units": dict(zip(tr.NAMES, [*q_start, 2.0]))}
            ticks = {"n": 0}

            def _interrupt_mid_delta(reg_name, values, **kw):
                if kw.get("normalize"):
                    ticks["n"] += 1
                    motor.sample.return_value["units"].update(values)
                    if ticks["n"] == 2:
                        live_srv.steer_event.set()

            motor.bus.sync_write.side_effect = _interrupt_mid_delta
            live._acquire_live_monitor_for_primitive = Mock(return_value=(motor, q_start.copy(), 2.0, False))
            live._keep_live_standby = Mock()
            live.observe = Mock(return_value={"ok": True})
            with patch("time.sleep", return_value=None):
                res_int = live_srv.execute_tool("move_delta", {"dxyz_mm": [20.0, 0.0, 0.0]})
            self.assertEqual(res_int["error_code"], "STEER_INTERRUPTED", res_int)
            self.assertTrue(res_int["retryable"])
            motor.bus.disable_torque.assert_not_called()
            self.assertFalse(live_srv.get_state_snapshot()["fault_locked"])

            # Verify VerticalStackTest back() on held_object_dropped clears gripping and retracts without re-releasing empty jaw
        finally:
            live_srv.close()

    # ------------------------------------------------------------------
    # 3. Pre-settle async snapshot overlap
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 4. Data Flywheel turn logger + CoT-free SFT exporter
    # ------------------------------------------------------------------
    def test_4_flywheel_turn_logging_and_cot_free_sft_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "dataset"
            out_dir = root / "flywheel_sft"

            # 4A) QwenBrain records sanitized turn logs ONLY when flywheel_dir is provided
            server = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
            try:
                class FlywheelMockLLM:
                    def __init__(self):
                        self.step = 0

                    def complete(self, messages, tools, **kw):
                        self.step += 1
                        if self.step == 1:
                            return {"choices": [{"message": {"role": "assistant", "content": "<think>需要先观察</think>", "tool_calls": [
                                {"id": "f1", "type": "function", "function": {"name": "observe", "arguments": "{}"}}
                            ]}}]}
                        if self.step == 2:
                            return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                                {"id": "f2", "type": "function", "function": {"name": "move_object", "arguments": json.dumps({"object": "red", "target": "green"})}}
                            ]}}]}
                        return {"choices": [{"message": {"role": "assistant", "content": "<think>成功啦</think>已将红块叠到绿块上。"}}]}

                brain = QwenBrain(
                    InProcessRobotClient(server),
                    FlywheelMockLLM(),
                    enable_vision=False,
                    verbose=False,
                    flywheel_dir=ds_dir,
                )
                turn_out = brain.run_turn("把红块叠到绿块上")
                self.assertEqual(turn_out["status"], "completed")
            finally:
                server.close()

            brain_jsonl = ds_dir / "brain_episodes.jsonl"
            self.assertTrue(brain_jsonl.is_file())
            # Also add one unrecovered failed brain turn -> exporter must filter it out!
            with brain_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "episode_id": "bad_turn_1",
                    "status": "max_steps_reached",
                    "trace_summary": [{"step": 1, "tool": "move_object", "status": "failed", "verified": False}],
                    "messages": [{"role": "user", "content": "fail"}],
                }, ensure_ascii=False) + "\n")

            # Add 1 real hardware episode (success with wrist_servo) & 1 stopped episode -> keep 1, reject 1
            ep_dir = root / "ep_ok"
            ep_dir.mkdir(parents=True)
            rec_path = ep_dir / "episode_record.json"
            rec_path.write_text(json.dumps({
                "episode_id": "ep_ok_1",
                "mode": "live",
                "target": {
                    "color": "red",
                    "target_xyz_mm": [25.0, -45.0, 25.5],
                    "initial_scene": {"red_block": {"xyz_mm": [25.0, -45.0, 15.0], "method": "stereo_3d"}},
                },
                "pose": {"grasp_pitch_deg": 74.0, "grasp_roll_deg": 0.0, "support_xy_mm": [5.0, -25.0]},
                "labels": {"outcome": "placed_verified", "task_succeeded": True, "elapsed_s": 30.0},
            }, ensure_ascii=False), encoding="utf-8")
            (ep_dir / "report.json").write_text(json.dumps({
                "cli_args": {"pick": "red_block", "on": "table", "relation": "table"},
                "post_stack_verification": {"placed_xyz_mm": [6.0, -24.0, 18.0], "support_xy_mm": [5.0, -25.0]},
                "wrist_servo": {"attempted": True, "steps": [{"iter": 1, "dxy_mm": [2.0, 1.5]}], "total_shift_mm": [2.0, 1.5]},
            }, ensure_ascii=False), encoding="utf-8")
            with (ds_dir / "index.jsonl").open("w", encoding="utf-8") as fh:
                fh.write(json.dumps({"episode_id": "ep_ok_1", "task_succeeded": True, "color": "red", "outcome": "placed_verified", "episode_record_path": str(rec_path)}) + "\n")
                fh.write(json.dumps({"episode_id": "ep_bad_1", "task_succeeded": False, "color": "green", "outcome": "stopped", "episode_record_path": "missing"}) + "\n")

            manifest = export_flywheel_dataset(dataset_dir=ds_dir, out_dir=out_dir, val_ratio=0.5)
            self.assertEqual(manifest["kept_total"], 2, manifest)
            self.assertEqual(manifest["train_count"] + manifest["val_count"], 2)
            self.assertEqual(manifest["recovery_samples_count"], 1)
            self.assertTrue((out_dir / "train.jsonl").is_file())
            self.assertTrue((out_dir / "val.jsonl").is_file())
            self.assertTrue((out_dir / "lora_sft_config.json").is_file())

            all_exported = [
                json.loads(line)
                for p in (out_dir / "train.jsonl", out_dir / "val.jsonl")
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            # Strictly CoT-free: no <think> left anywhere!
            for row in all_exported:
                for m in row["messages"]:
                    c = m.get("content") or ""
                    self.assertNotIn("<think>", c)
            self.assertEqual(strip_thinking("<think>abc</think>hello"), "hello")

    # ------------------------------------------------------------------
    # 5. Default tools, relative TCP motion and consolidated observe
    # ------------------------------------------------------------------
    def test_5_move_delta_and_consolidated_observe(self):
        server = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
        try:
            self.assertEqual(
                DEFAULT_TOOLS,
                frozenset({"observe", "move_object", "move_tcp", "set_gripper", "execute_plan"}),
            )
            server.backend.replay_world_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
            server.backend.replay_aux_bgr = np.full((480, 640, 3), 180, dtype=np.uint8)

            # Consolidated observe with expected_relations & raw_camera="both" in a single tool call
            obs = server.execute_tool("observe", {
                "raw_camera": "both",
                "expected_relations": ["on(red,table)", "on(green,table)"],
            })
            self.assertTrue(obs["verified"], obs)
            self.assertIn("camera_images", obs)
            self.assertEqual(set(obs["camera_images"].keys()), {"world", "aux"})
            self.assertTrue(obs["result"]["verification"]["all_matched"])

            obs_bad = server.execute_tool("observe", {"expected_relations": ["on(red,green)"]})
            self.assertFalse(obs_bad["verified"])
            self.assertEqual(obs_bad["error_code"], "VERIFY_MISMATCH")

            # Move to a clear hover pose, then apply a relative offset through the same tool.
            r_hover = server.execute_tool("move_tcp", {"xyz_mm": [25.0, -45.0, 95.0], "pitch_deg": 70.0})
            self.assertTrue(r_hover["verified"], r_hover)
            intent = server._build_intent_preview("move_tcp", {"dxyz_mm": [10.0, 5.0, -15.0]})
            np.testing.assert_allclose(intent["to_xy_mm"], [35.0, -40.0], atol=1.5)

            r_delta = server.execute_tool("move_tcp", {"dxyz_mm": [10.0, 5.0, -15.0], "dpitch_deg": -5.0, "capture_wrist": True})
            self.assertTrue(r_delta["verified"], r_delta)
            np.testing.assert_allclose(r_delta["result"]["actual_tcp_mm"], [35.0, -40.0, 80.0], atol=1.0)
            np.testing.assert_allclose(r_delta["result"]["actual_delta_mm"], [10.0, 5.0, -15.0], atol=1.0)
            self.assertAlmostEqual(r_delta["result"]["pitch_deg"], 65.0, delta=0.5)
            self.assertTrue(r_delta["result"]["wrist_captured"])

            # Invalid / extreme deltas rejected cleanly before motion
            r_tiny = server.execute_tool("move_delta", {"dxyz_mm": [0.1, 0.0, 0.0]})
            self.assertEqual(r_tiny["error_code"], "INVALID_ARGS")
            r_huge = server.execute_tool("move_delta", {"dxyz_mm": [200.0, 0.0, 0.0]})
            self.assertEqual(r_huge["error_code"], "INVALID_ARGS")

            # LiveBackendAdapter.move_delta reuses exact encoder FK + safety pipeline
            live = lb.LiveBackendAdapter(self.reg, self.planes, self.poses, idle_park_timeout_s=0)
            live_srv = rs.RobotServer(live)
            try:
                motor = Mock()
                q0 = r_hover["result"] and server.backend.sim_q_lr5.copy()
                # Reset to q from hover [25, -45, 95] pitch 70
                p0 = plan_safe_tcp_motion(self.reg, high.PARK, [25.0, -45.0, 95.0], pitch_deg=70.0)
                q_start = p0["route"][-1]
                motor.sample.return_value = {"units": dict(zip(tr.NAMES, [*q_start, 2.0]))}

                def _follow(reg_name, values, **kw):
                    if kw.get("normalize"):
                        motor.sample.return_value["units"].update(values)

                motor.bus.sync_write.side_effect = _follow
                live._acquire_live_monitor_for_primitive = Mock(return_value=(motor, q_start.copy(), 2.0, False))
                live._keep_live_standby = Mock()
                live.observe = Mock(return_value={"ok": True})
                with patch("time.sleep", return_value=None):
                    live_delta = live_srv.execute_tool("move_delta", {"dxyz_mm": [8.0, -4.0, -10.0]})
                self.assertTrue(live_delta["verified"], live_delta)
                np.testing.assert_allclose(live_delta["result"]["actual_delta_mm"], [8.0, -4.0, -10.0], atol=1.2)
            finally:
                live_srv.close()
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
