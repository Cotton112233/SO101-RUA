"""Offline contract tests for Stage 1 (Async Action Chunk + Blending + Preplanner)
and Stage 2 (Skydive Live Intent Overlay + Mid-Task Steering Co-Pilot).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
import unittest
import urllib.request
from unittest.mock import Mock

import cv2 as cv
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from action_chunk import (
    ActionChunk,
    AsyncChunkExecutor,
    IKGenerator,
    MAX_BLEND_BODY_STEP_DEG,
    MAX_BLEND_JAW_STEP_PCT,
    PipelinePreplanner,
)
import aim_wrist as high
from live_monitor import encode_monitor_jpeg, render_intent_overlay
from qwen_brain import InProcessRobotClient, QwenBrain
import robot_server as rs
from trajectory import JointExecutor, MotionStopped
import live_backend as tr


class TestAsyncChunkAndCoPilot(unittest.TestCase):
    def test_independent_views_and_empty_detection(self):
        server = rs.build_robot_server(mode="sim", florence_url=None)
        self.addCleanup(server.close)
        server.backend.replay_world_bgr = np.zeros((480, 640, 3), np.uint8)
        server.backend.replay_aux_bgr = np.full((480, 640, 3), 160, np.uint8)
        llm = Mock()
        requests = [
            ("get_image", {"camera": "both"}),
            ("observe", {"detect_phrases": ["missing"], "include_som_image": True}),
            ("execute_plan", {"steps": [{"tool": "move_tcp", "args": {
                "xyz_mm": [25., -45., 85.], "pitch_deg": 70., "capture_wrist": True}}]}),
        ]
        received = []

        def complete(messages, tools, **kwargs):
            if messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list):
                received.append(messages[-1]["content"])
            msg = {"role": "assistant", "content": "done"}
            if requests:
                name, args = requests.pop(0)
                msg.update(content=None, tool_calls=[{"id": name, "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)}}])
            return {"choices": [{"message": msg}]}

        llm.complete.side_effect = complete
        brain = QwenBrain(InProcessRobotClient(server), llm, enable_vision=True, verbose=False)
        result = brain.run_turn("查看桌面")
        self.assertEqual([sum(p["type"] == "image_url" for p in group) for group in received], [2, 1, 1])
        self.assertIn("腕部相机", received[-1][0]["text"])
        self.assertNotIn("camera_images", result["tool_trace"][0]["response"])
        self.assertEqual(result["tool_trace"][0]["response"]["scene_version"], 0)

    @classmethod
    def setUpClass(cls):
        cls.reg, cls.planes, cls.poses = high.setup()

    def test_async_chunk_executor_blends_replace_tail_without_joint_jump(self):
        sent: list[np.ndarray] = []
        motor = Mock()

        def _capture_write(reg, values, normalize=True):
            if reg == "Goal_Position" and normalize:
                sent.append(np.array([values[n] for n in tr.NAMES], dtype=float))

        motor.bus.sync_write.side_effect = _capture_write
        stop_ev = threading.Event()
        exec_ = AsyncChunkExecutor(JointExecutor(motor, stop_ev), default_period_s=0.006).start()
        try:
            q_a = np.linspace([0.0, -70.0, 80.0, 10.0, 0.0, 2.0], [10.0, -60.0, 70.0, 15.0, 5.0, 10.0], 25)
            q_b = np.linspace([16.0, -52.0, 62.0, 22.0, 12.0, 28.0], [20.0, -50.0, 60.0, 24.0, 15.0, 32.0], 12)
            exec_.enqueue(ActionChunk(q_a, period_s=0.006, label="chunk_a"))
            # Wait until a few ticks have been sent, then hot-swap tail mid-flight!
            deadline = time.monotonic() + 2.0
            while len(sent) < 4 and time.monotonic() < deadline:
                time.sleep(0.005)
            exec_.replace_tail(ActionChunk(q_b, period_s=0.006, label="chunk_b"), blend_steps=6)
            exec_.wait_idle(timeout_s=5.0)

            self.assertGreaterEqual(len(sent), 12)
            arr = np.vstack(sent)
            # Every consecutive body & jaw step MUST remain jerk-free within servo limits!
            diffs = np.abs(np.diff(arr, axis=0))
            self.assertLessEqual(float(np.max(diffs[:, :5])), MAX_BLEND_BODY_STEP_DEG + 1e-6)
            self.assertLessEqual(float(np.max(diffs[:, 5])), MAX_BLEND_JAW_STEP_PCT + 1e-6)
            # Final sent pose matches redirected chunk_b end!
            np.testing.assert_allclose(arr[-1], q_b[-1], atol=1e-4)
            st = exec_.status()
            self.assertEqual(st["remaining_steps"], 0)
            self.assertFalse(st["stopped"])
            self.assertGreaterEqual(st["chunks_completed"], 1)
        finally:
            exec_.close()

    def test_async_chunk_hard_stop_vs_soft_cancel_remaining(self):
        # 1) Hard stop raises MotionStopped, halts writes immediately, and NEVER disables torque!
        sent_hard: list[int] = []
        stop_ev = threading.Event()
        motor1 = Mock()

        def _stop_on_third(reg, values, normalize=True):
            sent_hard.append(1)
            if len(sent_hard) == 3:
                stop_ev.set()

        motor1.bus.sync_write.side_effect = _stop_on_third
        ex1 = AsyncChunkExecutor(JointExecutor(motor1, stop_ev), default_period_s=0.005).start()
        try:
            pts = np.tile(np.array([0.0, -75.0, 85.0, 10.0, 0.0, 2.0]), (40, 1))
            ex1.enqueue(ActionChunk(pts, period_s=0.005, label="long"))
            with self.assertRaises(MotionStopped):
                ex1.wait_idle(timeout_s=3.0)
            self.assertLessEqual(len(sent_hard), 4)
            motor1.bus.disable_torque.assert_not_called()
        finally:
            ex1.close()

        # 2) Soft cancel_remaining drops queued steps cleanly without stopping or dropping torque
        sent_soft: list[int] = []
        motor2 = Mock()
        motor2.bus.sync_write.side_effect = lambda *a, **kw: sent_soft.append(1)
        ex2 = AsyncChunkExecutor(JointExecutor(motor2, threading.Event()), default_period_s=0.015).start()
        try:
            pts = np.tile(np.array([0.0, -75.0, 85.0, 10.0, 0.0, 2.0]), (40, 1))
            ex2.enqueue(ActionChunk(pts, period_s=0.015, label="soft"))
            time.sleep(0.03)
            dropped = ex2.cancel_remaining()
            ex2.wait_idle(timeout_s=2.0)
            self.assertGreater(dropped, 10)
            self.assertFalse(ex2.status()["stopped"])
            motor2.bus.disable_torque.assert_not_called()
        finally:
            ex2.close()

    def test_ik_generator_protocol_and_obstacle_rejection(self):
        gen = IKGenerator(self.reg)
        obs = {"q_lr5": high.PARK, "jaw_pct": 2.0, "obstacles": []}
        chunk = gen.generate(obs, {"kind": "move_tcp", "xyz_mm": [25.0, -45.0, 85.0], "pitch_deg": 70.0})
        self.assertEqual(chunk.samples.shape[1], 6)
        self.assertGreater(len(chunk.samples), 5)
        self.assertEqual(chunk.label, "ik_move_tcp")

        # Tall obstacle right at target MUST be rejected!
        obs_blocked = {
            "q_lr5": high.PARK,
            "jaw_pct": 2.0,
            "obstacles": [{"id": "tower", "xy_mm": [25.0, -45.0], "radius_mm": 21.0, "z_bottom_mm": 0.0, "z_top_mm": 95.0}],
        }
        with self.assertRaises(ValueError):
            gen.generate(obs_blocked, {"kind": "move_tcp", "xyz_mm": [25.0, -45.0, 25.0], "pitch_deg": 66.0})

    def test_pipeline_preplanner_hits_when_static_and_invalidates_on_world_shift(self):
        pp_bg = PipelinePreplanner()
        try:
            # 1) Static scene -> background preplan hits with zero wait!
            pp_bg.submit("step_2", {"red_block": [25.0, -45.0]}, lambda: {"route_ready": True})
            time.sleep(0.05)
            hit, res, reason = pp_bg.take_if_valid("step_2", {"red_block": [25.8, -44.6]}, shift_tol_mm=3.5)
            self.assertTrue(hit, reason)
            self.assertEqual(res, {"route_ready": True})

            # 2) Object moved 7 mm during previous step -> MUST honestly invalidate preplan!
            pp_bg.submit("step_3", {"red_block": [25.0, -45.0]}, lambda: {"route_ready": True})
            time.sleep(0.05)
            hit2, res2, reason2 = pp_bg.take_if_valid("step_3", {"red_block": [32.0, -45.0]}, shift_tol_mm=3.5)
            self.assertFalse(hit2)
            self.assertIsNone(res2)
            self.assertIn("world_shifted", reason2)
        finally:
            pp_bg.close()

    def test_live_monitor_intent_overlay_and_http_copilot_endpoints(self):
        server = rs.build_robot_server(
            mode="sim", record_mode="memory", florence_url=None,
            initial_blocks={"red": [25.0, -45.0, 15.0], "green": [25.0, 15.0, 15.0]},
        )
        httpd = rs.create_http_server(server, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            server.execute_tool("observe", {})
            intent = server._build_intent_preview(
                "push_object", {"object": "red", "direction": "right", "distance_mm": 35.0}, step_index=1, total_steps=2
            )
            self.assertEqual(intent["from_xy_mm"], [25.0, -45.0])
            self.assertEqual(intent["to_xy_mm"], [60.0, -45.0])

            # Render overlay directly in RAM
            img = render_intent_overlay(server.scene_mgr, intent, pose_world=server.poses[0])
            self.assertEqual(img.ndim, 3)
            jpg = encode_monitor_jpeg(server.scene_mgr, intent, pose_world=server.poses[0])
            self.assertTrue(jpg.startswith(b"\xff\xd8"))

            # HTTP GET /monitor (HTML UI)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/monitor", timeout=5) as r:
                self.assertEqual(r.status, 200)
                html = r.read().decode("utf-8")
                self.assertIn("SO-101 Live Co-Pilot Monitor", html)

            # HTTP GET /scene/monitor.jpg (valid live JPEG)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/scene/monitor.jpg", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertTrue(r.read().startswith(b"\xff\xd8"))

            # HTTP POST /steer while IDLE -> honestly ignored so stale text never hijacks a future plan!
            req_idle = urllib.request.Request(
                f"http://127.0.0.1:{port}/steer",
                data=json.dumps({"instruction": "你好"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_idle, timeout=5) as r:
                body_idle = json.loads(r.read().decode("utf-8"))
                self.assertEqual(body_idle["status"], "ignored")
                self.assertFalse(body_idle["steer_requested"])
            self.assertFalse(server.get_state_snapshot()["steer_requested"])

            # HTTP POST /steer while ACTIVE -> latches steer_requested cleanly without stop/fault!
            server.active_intent = intent
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/steer",
                data=json.dumps({"instruction": "改放到绿块旁边"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                body = json.loads(r.read().decode("utf-8"))
                self.assertEqual(body["status"], "success")
                self.assertTrue(body["steer_requested"])
            snap = server.get_state_snapshot()
            self.assertTrue(snap["steer_requested"])
            self.assertEqual(snap["pending_steer"], "改放到绿块旁边")
            self.assertFalse(snap["stop_requested"])
            self.assertFalse(snap["fault_locked"])
            server.active_intent = None
            server.consume_pending_steer()
        finally:
            httpd.shutdown()
            httpd.server_close()
            server.close()


    def test_qwen_brain_allows_consecutive_observations(self):
        server = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
        try:
            obs_calls = {"n": 0}
            orig_obs = server.backend.observe

            def _count_obs(*a, **kw):
                obs_calls["n"] += 1
                return orig_obs(*a, **kw)

            server.backend.observe = _count_obs  # type: ignore[method-assign]

            class LoopyObserveLLM:
                def __init__(self):
                    self.step = 0

                def complete(self, messages, tools, **kw):
                    self.step += 1
                    if self.step <= 3:
                        return {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {"id": f"obs_{self.step}", "type": "function", "function": {"name": "observe", "arguments": "{}"}}
                                        ],
                                    }
                                }
                            ]
                        }
                    return {"choices": [{"message": {"role": "assistant", "content": "已停止重复观测并汇报桌面状态。"}}]}

            brain = QwenBrain(InProcessRobotClient(server), LoopyObserveLLM(), enable_vision=False, verbose=False)
            out = brain.run_turn("看看桌面")
            self.assertEqual(out["status"], "completed")
            self.assertEqual(obs_calls["n"], 3)
        finally:
            server.close()

    def test_l3_mono_peeking_support_and_mid_thought_live_message_injection(self):
        """L3 red over monocular peeking green keeps layer=2 & links support cleanly; mid-thought live messages are never dropped."""
        from scene_manager import SceneManager

        mgr = SceneManager()
        red_l3 = {
            "xyz_mm": [-5.75, 26.7, 77.25], "xy_mm": [-5.75, 26.7], "method": "stereo_3d",
            "stereo_frames": 6, "z_span_mm": 0.9, "ray_gap_mm": 0.8, "max_xy_deviation_mm": 0.5, "stamp_s": 10.0,
        }
        green_mono = {"xy_mm": [-6.0, 27.5], "method": "mono_estimate", "frames": 6}
        mgr.update_from_measurements({"red_block": red_l3, "green_block": green_mono}, now_s=10.0)
        self.assertEqual(mgr.state.objects["red_block"].layer, 3)
        self.assertEqual(mgr.state.objects["red_block"].support_id, "green_block")
        self.assertEqual(mgr.state.objects["green_block"].layer, 2)
        self.assertEqual(mgr.state.objects["green_block"].occluded_by_id, "red_block")
        summ = mgr.summary_for_llm()
        self.assertTrue(any("移开上方的 red_block" in n for n in summ["occluded_memory_notes"]), summ["occluded_memory_notes"])

        # Subsequent frame without mono green cleans up stale shell instead of leaving layer=None zombie!
        mgr.update_from_measurements({"red_block": red_l3}, now_s=11.0)
        self.assertNotIn("green_block", mgr.state.objects)

        # Mid-thought live message injection while brain is running (robot idle) is received on next ReAct step!
        server = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
        try:
            seen_live = {"ok": False}

            class LiveInboxLLM:
                def __init__(self, b_ref):
                    self.step = 0
                    self.b_ref = b_ref

                def complete(self, messages, tools, **kw):
                    self.step += 1
                    if self.step == 1:
                        # User types a live message while LLM is thinking on step 1!
                        self.b_ref[0].inject_live_message("先别管蓝块，直接把红块挪开")
                        return {
                            "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "observe", "arguments": "{}"}}
                            ]}}]
                        }
                    if any(isinstance(m.get("content"), str) and "先别管蓝块" in m["content"] for m in messages):
                        seen_live["ok"] = True
                    return {"choices": [{"message": {"role": "assistant", "content": "收到实时补充，已调整计划。"}}]}

            holder: list = []
            brain = QwenBrain(InProcessRobotClient(server), LiveInboxLLM(holder), enable_vision=False, verbose=False)
            holder.append(brain)
            out = brain.run_turn("把桌面积木都分开")
            self.assertEqual(out["status"], "completed")
            self.assertTrue(seen_live["ok"])
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
