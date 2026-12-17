"""Offline end-to-end tests for Stage 1:
- Occlusion-aware SceneState & task_planner (replaying 2026-12-14 real L2/L3 stacking observations)
- In-memory SceneManager & Set-of-Mark (SoM) image rendering
- Resident RobotServer (zero-disk `memory` mode, `debug` mode, `dataset` mode, HTTP/JSON, stdio MCP)
- Safety sandbox & out-of-band `stop()`
- Multimodal QwenBrain ReAct loop with image pruning and tool-call execution
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import cv2 as cv
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import aim_wrist as high
from legacy_goal_parser import parse_structured_goal
from qwen_brain import HttpRobotClient, InProcessRobotClient, QwenBrain, QwenChatClient
import robot_server as rs
from scene_manager import SceneManager
from scene_state import Florence2Client
from legacy_scene_state import SceneState
import legacy_task_planner as tp


def _m(xyz, stamp=1.0):
    return {
        "xy_mm": [xyz[0], xyz[1]],
        "xyz_mm": list(xyz),
        "method": "stereo_3d",
        "stereo_frames": 8,
        "max_xy_deviation_mm": 0.4,
        "z_span_mm": 1.1,
        "ray_gap_mm": 1.2,
        "stamp_s": stamp,
        "age_s": 0.0,
    }


class TestResidentServerAndBrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reg, cls.planes, cls.poses = high.setup()

    def test_occlusion_memory_real_step1_and_step2_replay(self):
        """Replays the exact Codex finding: red placed on green occludes green from overhead cameras."""
        st = SceneState()
        # T0: all 3 blocks on table (real 2026-12-14 layout)
        st.update_from_stereo_measurements(
            {
                "green_block": _m([39.6, -26.4, 15.0], 1.0),
                "red_block": _m([43.1, -67.1, 15.0], 1.0),
                "blue_block": _m([8.0, 48.0, 15.0], 1.0),
            },
            now_s=1.0,
        )
        self.assertEqual(st.color_relations(), {"green": "table", "red": "table", "blue": "table"})

        # Step 1 completes: red placed on green -> green is now occluded from overhead cameras!
        st.record_verified_placement("red_block", "green_block", 2.0, xy_mm=[41.5, -24.6])
        st.update_from_stereo_measurements(
            {
                "red_block": _m([41.5, -24.6, 44.5], 2.5),
                "blue_block": _m([8.0, 48.0, 15.0], 2.5),
                # green_block NOT detected by overhead cameras!
            },
            now_s=2.5,
        )
        green = st.objects["green_block"]
        red = st.objects["red_block"]
        # Ironclad honesty invariant: occluded object still has xyz_mm=None and visibility="occluded"
        self.assertEqual(green.visibility, "occluded")
        self.assertIsNone(green.xyz_mm)
        self.assertTrue(green.is_explained_occluded())
        self.assertEqual(green.occluded_by_id, "red_block")
        self.assertEqual(green.inferred_support_id, "table")
        self.assertFalse(green.top_clear)
        self.assertGreaterEqual(green.support_confidence, 0.9)

        self.assertEqual(red.layer, 2)
        self.assertEqual(red.support_id, "green_block")
        self.assertTrue(red.top_clear)
        self.assertEqual(st.color_relations(), {"green": "table", "red": "green", "blue": "table"})

        # task_planner MUST NOT loop `observe` — it must directly emit `pick_place(blue -> red)`!
        goal = parse_structured_goal({"relations": ["on(green,table)", "on(red,green)", "on(blue,red)"]})
        plan = tp.search_block_plan(st, goal)
        self.assertEqual(plan.status, "planned", plan)
        self.assertEqual([(s.skill, s.obj, s.target) for s in plan.steps], [("pick_place", "blue", "red")])

        # Step 2 completes: blue placed on red -> BOTH red and green occluded from overhead cameras!
        st.record_verified_placement("blue_block", "red_block", 3.5, xy_mm=[46.9, -19.1])
        st.update_from_stereo_measurements(
            {
                "blue_block": _m([46.9, -19.1, 74.5], 4.0),
            },
            now_s=4.0,
        )
        self.assertTrue(st.objects["red_block"].is_explained_occluded())
        self.assertTrue(st.objects["green_block"].is_explained_occluded())
        self.assertEqual(st.color_relations(), {"green": "table", "red": "green", "blue": "red"})
        plan_done = tp.search_block_plan(st, goal)
        self.assertEqual(plan_done.status, "already_satisfied")

        # Contradiction safety: if green reappears elsewhere on desk, memory MUST NOT lie!
        st.update_from_stereo_measurements(
            {
                "red_block": _m([41.5, -24.6, 44.5], 5.0),
                "green_block": _m([-40.0, 40.0, 15.0], 5.0),
                "blue_block": _m([8.0, 48.0, 15.0], 5.0),
            },
            now_s=5.0,
        )
        self.assertEqual(st.objects["red_block"].support_id, "unknown")
        self.assertEqual(st.color_relations()["red"], "unknown")
        self.assertEqual(tp.search_block_plan(st, goal).status, "need_observe")

        # Unexplained occlusion safety: tabletop blue disappears with nothing above it -> MUST need_observe
        st.update_from_stereo_measurements(
            {
                "green_block": _m([39.6, -26.4, 15.0], 6.0),
                "red_block": _m([43.1, -67.1, 15.0], 6.0),
            },
            now_s=6.0,
        )
        self.assertFalse(st.objects["blue_block"].is_explained_occluded())
        self.assertEqual(tp.search_block_plan(st, goal).status, "need_observe")

    def test_resident_server_zero_disk_writes_and_record_modes(self):
        """Default `memory` mode writes ZERO files across full 3-block tower with overhead occlusion."""
        with tempfile.TemporaryDirectory() as tmp:
            dbg_dir = Path(tmp) / "debug"
            ds_dir = Path(tmp) / "dataset"
            backend = rs.SimBackendAdapter(
                self.reg, self.planes, self.poses,
                initial_blocks={
                    "green": [39.6, -26.4, 15.0],
                    "red": [43.1, -67.1, 15.0],
                    "blue": [8.0, 48.0, 15.0],
                },
                simulate_overhead_occlusion=True,
            )
            server = rs.RobotServer(backend, record_mode="memory", debug_dir=dbg_dir, dataset_dir=ds_dir)
            try:
                r_obs = server.execute_tool("observe", {"include_som_image": True})
                self.assertEqual(r_obs["status"], "success")
                self.assertIn("som_image_b64", r_obs)
                self.assertEqual(len(r_obs["result"]["scene"]["objects"]), 3)

                r_plan = server.execute_tool("plan_task", {"mode": "auto_tower"})
                self.assertEqual(r_plan["status"], "success", r_plan)
                order = r_plan["result"]["order_bottom_to_top"]
                steps = r_plan["result"]["recommended_steps"]
                self.assertEqual(len(steps), 2)

                # Execute Step 1 (occludes bottom block!) and Step 2 using SoM / color names
                for st in steps:
                    r_mv = server.execute_tool(st["tool"], st["args"])
                    self.assertEqual(r_mv["status"], "success", r_mv)
                    self.assertTrue(r_mv["verified"])

                r_ver = server.execute_tool("verify", {"tower_order": order})
                self.assertEqual(r_ver["status"], "success", r_ver)
                self.assertTrue(r_ver["verified"])
                self.assertGreaterEqual(r_ver["result"]["min_support_confidence"], 0.8)

                r_home = server.execute_tool("home", {})
                self.assertEqual(r_home["status"], "success")

                # Verify ZERO files were written in `memory` mode!
                self.assertEqual(list(Path(tmp).rglob("*")), [])

                # Switch to `debug` mode: success still writes 0 files, error writes 1 compact folder!
                server.set_record_mode("debug")
                server.execute_tool("get_robot_state", {})
                self.assertEqual(list(Path(tmp).rglob("*")), [])
                r_bad = server.execute_tool("move_object", {"object": "nonexistent_item", "target": "table"})
                self.assertEqual(r_bad["status"], "failed")
                dbg_events = list(dbg_dir.rglob("event.json"))
                self.assertEqual(len(dbg_events), 1)
                self.assertTrue((dbg_events[0].parent / "som.jpg").is_file())

                # Switch to `dataset` mode: appends structured JSONL event
                server.set_record_mode("dataset")
                server.execute_tool("observe", {})
                jsonl = ds_dir / "server_events.jsonl"
                self.assertTrue(jsonl.is_file())
                rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["tool"], "observe")
            finally:
                server.close()

    def test_http_api_som_image_safety_and_stop(self):
        server = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
        httpd = rs.create_http_server(server, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            client = HttpRobotClient(f"http://127.0.0.1:{port}")
            tools = client.list_openai_tools()
            self.assertGreaterEqual(len(tools), 10)

            obs = client.execute_tool("observe", {})
            self.assertEqual(obs["status"], "success")

            # Fetch live SoM JPEG over HTTP and decode it with OpenCV!
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/scene/som.jpg", timeout=5) as resp:
                jpg = resp.read()
            self.assertTrue(jpg.startswith(b"\xff\xd8"))
            img = cv.imdecode(np.frombuffer(jpg, np.uint8), cv.IMREAD_COLOR)
            self.assertIsNotNone(img)
            self.assertEqual(img.shape[:2], (480, 640))

            # Inspect object using numeric SoM ID `1`
            ins = client.execute_tool("inspect", {"object": 1})
            self.assertEqual(ins["status"], "success", ins)
            self.assertIn("pick_reachability", ins["result"])

            # Safety sandbox blocks forbidden keys / raw joint control / unknown tool
            rej1 = client.execute_tool("move_object", {"object": "red", "target": "green", "q_deg": [0, 0, 0, 0, 0]})
            self.assertEqual(rej1["status"], "rejected")
            self.assertEqual(rej1["error_code"], "ILLEGAL_REQUEST")
            rej2 = client.execute_tool("exec_python", {"code": "print(1)"})
            self.assertEqual(rej2["status"], "rejected")

            # Out-of-band stop blocks subsequent motions until recover()
            st_res = client.execute_tool("stop", {})
            self.assertEqual(st_res["status"], "success")
            blocked = client.execute_tool("move_object", {"object": "red", "target": "green"})
            self.assertEqual(blocked["status"], "failed")
            self.assertEqual(blocked["error_code"], "STOP_REQUESTED")
            rec = client.execute_tool("recover", {"reason": "resume after stop test"})
            self.assertEqual(rec["status"], "success")
            self.assertFalse(client.get_state()["stop_requested"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            server.close()

    def test_mcp_stdio_protocol_roundtrip(self):
        server = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
        old_in, old_out = sys.stdin, sys.stdout
        try:
            reqs = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "observe", "arguments": {"include_som_image": True}}},
            ]
            sys.stdin = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
            buf = io.StringIO()
            sys.stdout = buf
            rs.serve_mcp_stdio(server)
            lines = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
            self.assertEqual(len(lines), 3)
            self.assertEqual(lines[0]["result"]["serverInfo"]["name"], "so101-geograsp-robot-server")
            self.assertGreaterEqual(len(lines[1]["result"]["tools"]), 10)
            content = lines[2]["result"]["content"]
            self.assertEqual(content[0]["type"], "text")
            self.assertEqual(content[1]["type"], "image")
            self.assertEqual(content[1]["mimeType"], "image/jpeg")
        finally:
            sys.stdin, sys.stdout = old_in, old_out
            server.close()


    def test_florence2_unknown_object_fusion_and_no_double_undistort(self):
        """Mock Florence-2 fuses an unknown object into SceneManager SoM without double-undistorting rectified frames."""
        # Project a known 3D desk point [-2.0, 22.0, 24.0] into world and aux camera pixels
        p3d = np.array([-2.0, 22.0, 24.0], dtype=float)
        bboxes = []
        for pose in self.poses[:2]:
            cp = pose["R"] @ p3d + pose["tvec"].ravel()
            uv = (pose["K"] @ cp)[:2] / cp[2]
            bboxes.append([float(uv[0] - 40), float(uv[1] - 25), float(uv[0] + 40), float(uv[1] + 25)])

        call_idx = {"n": 0}

        class MockFlorence(Florence2Client):
            def health(self):
                return {"status": "ok", "model": "mock"}

            def infer_image(self, image_bgr, task="<CAPTION_TO_PHRASE_GROUNDING>", text="", max_new_tokens=256):
                b = bboxes[call_idx["n"] % 2]
                call_idx["n"] += 1
                return {"result": {task: {"bboxes": [b], "labels": [text]}}}

        blank = np.full((480, 640, 3), 220, dtype=np.uint8)
        mgr = SceneManager()
        found = mgr.detect_unknown_with_florence(
            MockFlorence(), ["white medicine bottle"], self.planes, self.poses,
            world_bgr=blank, aux_bgr=blank, now_s=1.0, already_undistorted=True,
        )
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].obj_id, "obj_white_medicine_bottle")
        self.assertAlmostEqual(found[0].xyz_mm[0], -2.0, delta=0.5)
        self.assertAlmostEqual(found[0].xyz_mm[1], 22.0, delta=0.5)
        self.assertAlmostEqual(found[0].xyz_mm[2], 24.0, delta=0.5)
        mgr.update_from_measurements({}, now_s=1.0, world_bgr=blank, aux_bgr=blank, pose_world=self.poses[0], unknown_objects=found)
        self.assertEqual(mgr.resolve_object_ref("bottle"), "obj_white_medicine_bottle")
        som = mgr.render_som_image()
        self.assertEqual(som.shape, (480, 640, 3))

    def test_qwen_brain_multimodal_react_loop_and_image_pruning(self):
        """Verifies multimodal SoM image injection, native tool calls, image pruning, and safety block."""
        recorded_requests: list[dict] = []
        turn_counter = {"n": 0}

        class MockQwenHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                recorded_requests.append(body)
                turn_counter["n"] += 1
                step = turn_counter["n"]
                if step == 1:
                    msg = {
                        "role": "assistant", "content": None,
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "observe", "arguments": "{}"}}],
                    }
                elif step == 2:
                    msg = {
                        "role": "assistant", "content": None,
                        "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "move_object", "arguments": json.dumps({"object": 1, "target": 2})}}],
                    }
                elif step == 3:
                    msg = {
                        "role": "assistant", "content": None,
                        "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "move_object", "arguments": json.dumps({"object": 3, "target": 1})}}],
                    }
                elif step == 4:
                    msg = {
                        "role": "assistant", "content": None,
                        "tool_calls": [{"id": "c4", "type": "function", "function": {"name": "verify", "arguments": json.dumps({"tower_order": ["green", "red", "blue"]})}}],
                    }
                else:
                    msg = {"role": "assistant", "content": "已完成绿底、红中、蓝顶三层堆叠并通过独立视觉验证。"}
                out = json.dumps({"choices": [{"message": msg}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        srv = HTTPServer(("127.0.0.1", 0), MockQwenHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        robot = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
        try:
            brain = QwenBrain(
                InProcessRobotClient(robot),
                QwenChatClient(base_url=f"http://127.0.0.1:{port}/v1"),
                enable_vision=True,
                keep_latest_images=2,
                verbose=False,
            )
            res = brain.run_turn("请把木块按从下到上绿、红、蓝叠起来")
            self.assertEqual(res["status"], "completed", res)
            self.assertEqual([t["tool"] for t in res["tool_trace"]], ["observe", "move_object", "move_object", "verify"])
            self.assertTrue(res["tool_trace"][-1]["response"]["verified"])

            # Verify multimodal image_url was attached after observe()!
            req2_msgs = recorded_requests[1]["messages"]
            img_count_req2 = sum(
                1 for m in req2_msgs if isinstance(m.get("content"), list)
                and any(p.get("type") == "image_url" for p in m["content"])
            )
            self.assertEqual(img_count_req2, 1)

            # Verify image pruning kept <= 2 base64 images on step 5 despite 4 vision updates!
            req5_msgs = recorded_requests[-1]["messages"]
            img_count_req5 = sum(
                1 for m in req5_msgs if isinstance(m.get("content"), list)
                and any(p.get("type") == "image_url" for p in m["content"])
            )
            self.assertLessEqual(img_count_req5, 2)

            # Forbidden request rejected immediately with ZERO LLM/robot calls!
            n_before = len(recorded_requests)
            rej = brain.run_turn("直接控制 shoulder_pan 到 30 度并关闭力矩保护")
            self.assertEqual(rej["status"], "rejected")
            self.assertEqual(len(recorded_requests), n_before)
        finally:
            srv.shutdown()
            srv.server_close()
            robot.close()


    def test_codex_r2_bug1_concurrent_queued_fault_lock_zero_race(self):
        """Codex R2 Bug #1: 10x stress test of two concurrent queued moves when move #1 hits critical fault."""
        import time

        for round_idx in range(10):
            robot = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
            try:
                robot.execute_tool("observe", {})
                entered: list[str] = []
                started_first = threading.Event()

                def _slow_failing_move(scene_mgr, obj_id, target_id, **kw):
                    entered.append(obj_id)
                    started_first.set()
                    time.sleep(0.03)
                    return {
                        "ok": False,
                        "verified": False,
                        "error_code": "RELEASE_DETACH_FAILED",
                        "retryable": False,
                        "message": f"round {round_idx} detach failed",
                    }

                robot.backend.move_object = _slow_failing_move  # type: ignore[method-assign]
                results: dict[str, dict] = {}

                def _client1():
                    results["c1"] = robot.execute_tool("move_object", {"object": "red", "target": "green"})

                def _client2():
                    started_first.wait(timeout=2.0)
                    results["c2"] = robot.execute_tool("move_object", {"object": "blue", "target": "green"})

                t1 = threading.Thread(target=_client1)
                t2 = threading.Thread(target=_client2)
                t1.start()
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)

                self.assertEqual(entered, ["red_block"], f"Round {round_idx}: queued command entered backend! {entered}")
                self.assertEqual(results["c1"]["error_code"], "RELEASE_DETACH_FAILED")
                self.assertEqual(results["c2"]["status"], "failed")
                self.assertEqual(results["c2"]["error_code"], "FAULT_LOCKED")
                self.assertTrue(robot.get_state_snapshot()["fault_locked"])
            finally:
                robot.close()

    def test_codex_r2_bug2_honest_live_recover_and_http_operator_unlock(self):
        """Codex R2 Bug #2: Live recover() MUST propagate home() failures; only POST /unlock clears critical fault."""
        # 1) Verify LiveBackendAdapter.recover() propagates home() failure honestly
        live_stub = rs.LiveBackendAdapter(self.reg, self.planes, self.poses, florence_client=None)
        live_stub.home = lambda: {  # type: ignore[method-assign]
            "ok": False,
            "verified": False,
            "error_code": "TORQUE_RELEASE_FAILED",
            "retryable": False,
            "message": "模拟卸力检查失败",
        }
        rec_fail = live_stub.recover(SceneManager(), reason="test")
        self.assertFalse(rec_fail["ok"])
        self.assertFalse(rec_fail["verified"])
        self.assertEqual(rec_fail["error_code"], "TORQUE_RELEASE_FAILED")

        # 2) Verify operator_unlock is NOT in LLM/MCP tool schemas
        self.assertNotIn("operator_unlock", {t["function"]["name"] for t in rs.get_openai_tools_schema()})
        self.assertNotIn("operator_unlock", {t["name"] for t in rs.get_mcp_tools_schema()})

        # 3) Verify HTTP POST /unlock rejects when home() fails (NOT_AT_PARK), and unlocks once home() passes
        server = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
        httpd = rs.create_http_server(server, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            server.execute_tool("observe", {})
            server.backend.move_object = lambda *a, **kw: {  # type: ignore[method-assign]
                "ok": False, "verified": False, "error_code": "RELEASE_DETACH_FAILED", "retryable": False, "message": "detach failed"
            }
            server.execute_tool("move_object", {"object": "red", "target": "green"})
            self.assertTrue(server.get_state_snapshot()["fault_locked"])

            # Make backend.home() report NOT_AT_PARK -> POST /unlock MUST fail (HTTP 409) and keep fault_locked!
            orig_home = server.backend.home
            server.backend.home = lambda: {  # type: ignore[method-assign]
                "ok": False, "verified": False, "error_code": "NOT_AT_PARK", "retryable": False, "message": "不在停靠位"
            }
            req1 = urllib.request.Request(
                f"http://127.0.0.1:{port}/unlock",
                data=json.dumps({"note": "check"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req1, timeout=5)
            self.assertEqual(ctx.exception.code, 409)
            self.assertTrue(server.get_state_snapshot()["fault_locked"])

            # Restore safe home() -> POST /unlock succeeds (HTTP 200) and clears fault_locked!
            server.backend.home = orig_home  # type: ignore[method-assign]
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{port}/unlock",
                data=json.dumps({"note": "manually parked and checked"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "success")
                self.assertFalse(body["fault_locked"])
            self.assertFalse(server.get_state_snapshot()["fault_locked"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            server.close()

    def test_codex_r2_bug3_command_id_idempotency_and_conflict(self):
        """Codex R2 Bug #3: Duplicate cmd_id deduplicates both sequentially & concurrently, and rejects conflicts."""
        import time

        with tempfile.TemporaryDirectory() as tmp:
            backend = rs.SimBackendAdapter(self.reg, self.planes, self.poses)
            robot = rs.RobotServer(backend, record_mode="memory", debug_dir=Path(tmp) / "d", dataset_dir=Path(tmp) / "ds")
            try:
                robot.execute_tool("observe", {})
                call_count = {"n": 0}
                orig_move = robot.backend.move_object

                def _counting_move(*a, **kw):
                    call_count["n"] += 1
                    time.sleep(0.05)
                    return orig_move(*a, **kw)

                robot.backend.move_object = _counting_move  # type: ignore[method-assign]

                # 1) Concurrent duplicate with identical cmd_id="cmd-conc" -> executes ONCE!
                out_conc: dict[str, dict] = {}
                t1 = threading.Thread(
                    target=lambda: out_conc.setdefault("a", robot.execute_tool("move_object", {"object": "red", "target": "green"}, cmd_id="cmd-conc"))
                )
                t2 = threading.Thread(
                    target=lambda: out_conc.setdefault("b", robot.execute_tool("move_object", {"object": "red", "target": "green"}, cmd_id="cmd-conc"))
                )
                t1.start()
                t2.start()
                t1.join(timeout=15.0)
                t2.join(timeout=15.0)
                self.assertEqual(call_count["n"], 1)
                self.assertEqual(out_conc["a"]["status"], "success")
                self.assertEqual(out_conc["b"]["status"], "success")
                self.assertEqual(sum(1 for v in out_conc.values() if v.get("deduplicated")), 1)

                # 2) Sequential duplicate retry with same cmd_id -> still executes ONCE (deduplicated=True)!
                r_dup = robot.execute_tool("move_object", {"object": "red", "target": "green"}, cmd_id="cmd-conc")
                self.assertEqual(call_count["n"], 1)
                self.assertEqual(r_dup["status"], "success")
                self.assertTrue(r_dup["deduplicated"])

                # 3) Conflicting reuse of same cmd_id with different args -> REJECTED!
                r_conflict = robot.execute_tool("move_object", {"object": "blue", "target": "red"}, cmd_id="cmd-conc")
                self.assertEqual(r_conflict["status"], "rejected")
                self.assertEqual(r_conflict["error_code"], "IDEMPOTENCY_CONFLICT")
                self.assertEqual(call_count["n"], 1)

                # 4) Pure memory mode still wrote ZERO files!
                self.assertEqual(list(Path(tmp).rglob("*")), [])
            finally:
                robot.close()

    def test_wrist_florence2_fallback_evaluates_real_jaw_geometry(self):
        """Microsoft Florence-2 wrist fallback classifies between vs offset using calibrated jaw tips."""
        import wrist_geometry as wrist

        blank = np.zeros((480, 640, 3), dtype=np.uint8)

        class _MockFl:
            def __init__(self, bbox):
                self.bbox = bbox

            def infer_image(self, frame, task, phrase):
                return {"result": {task: {"bboxes": [self.bbox], "labels": [phrase]}}}

        # 1) Real blue_before_close bbox at open jaw 35.16% -> between!
        r_open = wrist.observe_with_florence(
            blank, 35.16, color="blue",
            florence_client=_MockFl([334.4, 243.6, 518.1, 445.7]),
            held=False,
        )
        self.assertEqual(r_open["state"], "between")
        self.assertEqual(r_open["count"], 6)
        self.assertEqual(r_open["source"], "florence2_fallback")

        # 2) Real green_lift shadowed bbox at held jaw 15.91% -> between!
        r_held = wrist.observe_with_florence(
            blank, 15.91, color="green",
            florence_client=_MockFl([308.2, 241.2, 473.3, 433.2]),
            held=True,
        )
        self.assertEqual(r_held["state"], "between")

        # 3) Off-center bbox far left of fixed jaw -> MUST NOT pass as between!
        r_off = wrist.observe_with_florence(
            blank, 35.16, color="blue",
            florence_client=_MockFl([60.0, 240.0, 190.0, 390.0]),
            held=False,
        )
        self.assertEqual(r_off["state"], "offset")


    def test_codex_bug2_no_stale_camera_frame_overlay_and_version_sync(self):
        """Codex Bug #2: SceneManager MUST NEVER overlay new scene_version v2 onto stale camera image v1."""
        mgr = SceneManager()
        # Sentinel bright-green camera frame for v1
        cam_v1 = np.full((480, 640, 3), (10, 220, 10), dtype=np.uint8)
        mgr.update_from_measurements(
            {"red_block": _m([43.1, -67.1, 15.0], 1.0), "green_block": _m([39.6, -26.4, 15.0], 1.0)},
            now_s=1.0,
            world_bgr=cam_v1,
            pose_world=self.poses[0],
        )
        s1 = mgr.summary_for_llm()
        self.assertEqual(s1["scene_version"], 1)
        self.assertEqual(s1["image_scene_version"], 1)
        self.assertTrue(s1["image_is_fresh_camera"])
        self.assertEqual(s1["image_source"], "camera")
        som1 = mgr.render_som_image()
        # Bottom-left corner of v1 SoM comes from the green camera image
        self.assertGreater(int(som1[400, 50, 1]), 180)
        self.assertLess(int(som1[400, 50, 0]), 50)

        # Now update 3D coords to v2 WITHOUT providing a fresh camera image!
        mgr.record_placement_memory("red_block", "green_block", now_s=2.0, xy_mm=[41.5, -24.6])
        mgr.update_from_measurements(
            {"red_block": _m([41.5, -24.6, 44.5], 2.0)},
            now_s=2.0,
            world_bgr=None,
            pose_world=self.poses[0],
        )
        s2 = mgr.summary_for_llm()
        self.assertEqual(s2["scene_version"], 2)
        self.assertEqual(s2["image_scene_version"], 1)
        self.assertFalse(s2["image_is_fresh_camera"])
        self.assertEqual(s2["image_source"], "schematic")
        som2 = mgr.render_som_image()
        # Must NOT reuse stale green cam_v1 background — schematic background is light gray (~242, 242, 242)!
        self.assertGreater(int(som2[400, 50, 0]), 200)
        self.assertGreater(int(som2[400, 50, 2]), 200)

        # Now provide a fresh blue-tinted camera frame for v3 -> back to synchronized camera mode!
        cam_v3 = np.full((480, 640, 3), (220, 20, 10), dtype=np.uint8)
        mgr.update_from_measurements(
            {"red_block": _m([41.5, -24.6, 44.5], 3.0)},
            now_s=3.0,
            world_bgr=cam_v3,
            pose_world=self.poses[0],
        )
        s3 = mgr.summary_for_llm()
        self.assertEqual(s3["scene_version"], 3)
        self.assertEqual(s3["image_scene_version"], 3)
        self.assertTrue(s3["image_is_fresh_camera"])
        self.assertEqual(s3["image_source"], "camera")
        som3 = mgr.render_som_image()
        self.assertGreater(int(som3[400, 50, 0]), 180)
        self.assertLess(int(som3[400, 50, 1]), 60)


    def test_som_max_width_resize_and_http_cmd_id(self):
        """Phase A: SoM JPEG supports max_width downscaling and HttpRobotClient attaches explicit cmd_id."""
        import cv2
        import numpy as np

        server = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
        httpd = rs.create_http_server(server, host="127.0.0.1", port=0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            client = HttpRobotClient(f"http://127.0.0.1:{port}", timeout_s=30.0)
            r1 = client.execute_tool("observe", {})
            self.assertEqual(r1["status"], "success")
            self.assertTrue(str(r1["id"]).startswith("brain_"))

            # Full-res vs downscaled 448px JPEG via HTTP
            raw_full = server.scene_mgr.encode_som_jpeg(quality=82, max_width=None)
            b64_small = client.get_som_jpeg_b64(max_width=448, quality=75)
            self.assertIsNotNone(b64_small)
            import base64
            arr_full = cv2.imdecode(np.frombuffer(raw_full, np.uint8), cv2.IMREAD_COLOR)
            arr_small = cv2.imdecode(np.frombuffer(base64.b64decode(b64_small), np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(arr_full.shape[1], 640)
            self.assertEqual(arr_small.shape[1], 448)
            self.assertEqual(arr_small.shape[0], 336)
        finally:
            httpd.shutdown()
            httpd.server_close()
            server.close()

    def test_live_home_plans_and_drives_safe_park_before_releasing_torque(self):
        """home() MUST inspect live pose, plan safe route (high sag & low desk), drive to PARK, and ONLY then disable torque."""
        from unittest.mock import patch
        import live_backend as lb
        import live_backend as tr

        guard = high.Workspace(self.reg)
        # 1) Gravity-sagged hover pose (z ~ 68 mm < 80 mm) -> high_direct route, never drops mid-air!
        q_sagged_hover = np.array([7.48, -4.98, 13.12, 76.8, 5.58], dtype=float)
        z_sag, _, _ = lb._workspace_min_z(guard, q_sagged_hover)
        self.assertLess(z_sag, 80.0)
        self.assertGreater(z_sag, 62.0)
        plan_hi = lb.plan_safe_park_route(self.reg, q_sagged_hover)
        self.assertEqual(plan_hi["strategy"], "high_direct")
        self.assertGreater(len(plan_hi["route"]), 10)
        np.testing.assert_allclose(plan_hi["route"][-1], high.PARK, atol=0.1)

        # 2) Low near-desk pose (z < 62 mm) -> MUST lift safely first (never dips below start z), then park!
        sol_low = guard.arm.solve_ik_desk(
            np.array([30.0, -15.0, 42.0], dtype=float),
            guard.X,
            tcp_in_gf_mm=(0.0, 0.0, 0.0),
            pitch_deg=72.0,
            roll_deg=0.0,
            limits_model_deg=(guard.limits[0] + 1.0, guard.limits[1] - 1.0),
        )
        self.assertTrue(sol_low["ok"])
        q_low = np.asarray(sol_low["q_model_deg"], dtype=float) - guard.off
        z_low, _, _ = lb._workspace_min_z(guard, q_low)
        self.assertLess(z_low, 55.0)
        plan_low = lb.plan_safe_park_route(self.reg, q_low)
        self.assertIn(plan_low["strategy"], ("vertical_lift_then_park", "monotonic_joint_lift_then_park"))
        self.assertGreater(len(plan_low["route"]), 20)
        np.testing.assert_allclose(plan_low["route"][-1], high.PARK, atol=0.1)
        for q_step in plan_low["route"]:
            zk, _, _ = lb._workspace_min_z(guard, q_step)
            self.assertGreaterEqual(zk, z_low - 2.5)

        # 3) Simulated live hardware home() from unpowered low pose:
        #    MUST sync current raw Goal_Position -> enable_torque -> drive all route steps -> disable_torque ONLY at PARK!
        events: list[str] = []

        class FakeBus:
            def __init__(self, state):
                self.state = state

            def sync_write(self, reg_name, values, normalize=True):
                self.state["writes"] += 1
                if reg_name == "Goal_Position":
                    if not normalize:
                        events.append("seed_raw_goal")
                    else:
                        if not events or events[-1] != "drive_step":
                            events.append("drive_step")
                        for n in tr.BODY:
                            self.state["units"][n] = float(values[n])
                        self.state["units"]["gripper"] = float(values["gripper"])

            def enable_torque(self, num_retry=1):
                events.append("enable_torque")
                for n in tr.NAMES:
                    self.state["torque"][n] = 1

            def disable_torque(self, num_retry=2):
                events.append("disable_torque")
                for n in tr.NAMES:
                    self.state["torque"][n] = 0

        class FakeMonitor:
            def __init__(self, init_q, init_torque=0, fail_comm=False):
                self.port = "COM8"
                self.cfg = reg_cached
                self.meta = {"mismatches": []}
                self.fail_comm = fail_comm
                self.state = {
                    "units": {**dict(zip(tr.BODY, init_q.tolist())), "gripper": 12.0},
                    "torque": {n: init_torque for n in tr.NAMES},
                    "writes": 0,
                }
                self.bus = FakeBus(self.state)
                self.closed = False

            def open(self):
                return None

            def close(self):
                self.closed = True

            def read(self, reg_name):
                if self.fail_comm:
                    raise RuntimeError("serial timeout")
                if reg_name == "Operating_Mode":
                    return {n: 0 for n in tr.NAMES}
                if reg_name == "Present_Temperature":
                    return {n: 32 for n in tr.NAMES}
                if reg_name == "Present_Position":
                    return {n: 2048 for n in tr.NAMES}
                return {n: 0 for n in tr.NAMES}

            def sample(self):
                if self.fail_comm:
                    raise RuntimeError("serial timeout")
                return {
                    "units": dict(self.state["units"]),
                    "torque": dict(self.state["torque"]),
                }

        reg_cached = self.reg["cached"]
        backend = lb.LiveBackendAdapter(self.reg, self.planes, self.poses)
        fm_low = FakeMonitor(q_low, init_torque=0)
        with patch.object(lb, "Monitor", return_value=fm_low), patch.object(lb.time, "sleep", lambda _s: None):
            res = backend.home()
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["verified"])
        self.assertTrue(backend.parked)
        self.assertFalse(backend.torque_enabled)
        self.assertEqual(events, ["seed_raw_goal", "enable_torque", "drive_step", "disable_torque"])
        self.assertGreater(fm_low.state["writes"], 20)

        # 4) Communication failure during _park_active_monitor_safe() MUST NOT falsely mark parked=True!
        backend2 = lb.LiveBackendAdapter(self.reg, self.planes, self.poses)
        backend2._active_monitor = FakeMonitor(q_sagged_hover, init_torque=1, fail_comm=True)
        backend2._standby_active = True
        backend2.torque_enabled = True
        backend2.parked = False
        fail_out = backend2._park_active_monitor_safe()
        self.assertIsNotNone(fail_out)
        self.assertFalse(fail_out["ok"])
        self.assertFalse(backend2.parked)


    def test_qwen_brain_context_compaction_and_400_recovery(self):
        """Multi-turn chat MUST compact old verbose tool outputs and recover automatically from HTTP 400 ctx overflow."""
        from qwen_brain import ContextLengthExceededError, _compact_context

        # 1) Direct compaction check: verbose old tool JSON gets summarized and oldest turns dropped under budget
        msgs = [{"role": "system", "content": "sys"}]
        for turn_i in range(6):
            msgs.append({"role": "user", "content": f"turn {turn_i}"})
            msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{turn_i}", "type": "function", "function": {"name": "observe", "arguments": "{}"}}]})
            msgs.append({"role": "tool", "tool_call_id": f"c{turn_i}", "name": "observe", "content": json.dumps({"tool": "observe", "status": "success", "verified": True, "message": "ok", "giant": "x" * 3500})})
            msgs.append({"role": "assistant", "content": f"done {turn_i}"})
        _compact_context(msgs, max_chars=5000, keep_tail=4)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertLessEqual(sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs), 6000)

        # 2) Auto-retry on ContextLengthExceededError (HTTP 400) inside QwenBrain.run_turn
        server = rs.build_robot_server(mode="sim", record_mode="memory", florence_url=None)
        calls = {"n": 0}

        class FakeOverflowLLM:
            def complete(self, messages, tools, **kw):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise ContextLengthExceededError("request (16501 tokens) exceeds available context size (16384)")
                return {"choices": [{"message": {"role": "assistant", "content": "上下文压缩后恢复成功"}}]}

        try:
            brain = QwenBrain(InProcessRobotClient(server), FakeOverflowLLM(), enable_vision=False, verbose=False)
            out = brain.run_turn("继续任务")
            self.assertEqual(out["status"], "completed")
            self.assertEqual(calls["n"], 2)
            self.assertIn("恢复成功", out["reply"])
        finally:
            server.close()


    def test_llm_freeform_behavior_primitives_tcp_wrist_gripper_push_and_composition(self):
        """Verify move_tcp (+ wrist close-up vision), set_gripper, push_object, workspace context, and free execute_plan composition."""
        server = rs.build_robot_server(
            mode="sim",
            record_mode="memory",
            florence_url=None,
            initial_blocks={"red": [25.0, -45.0, 15.0], "green": [25.0, 15.0, 15.0]},
            static_obstacles=[
                {"id": "tape_ring", "xy_mm": [-10.0, 45.0], "radius_mm": 40.0, "z_bottom_mm": 0.0, "z_top_mm": 50.0}
            ],
        )
        try:
            # 1) observe() provides explicit workspace bounds & axes hints so LLM can freely calculate 3D plans
            r_obs = server.execute_tool("observe", {})
            self.assertEqual(r_obs["status"], "success")
            ws = r_obs["result"]["scene"]["workspace"]
            self.assertIn("reachable_x_mm", ws)
            self.assertIn("axes_hint", ws)

            # 2) move_tcp rejects unsafe desk-crashing Z < 18mm, succeeds on safe hover + captures wrist close-up image!
            r_low = server.execute_tool("move_tcp", {"xyz_mm": [25.0, -45.0, 5.0]})
            self.assertEqual(r_low["status"], "failed")
            r_tcp = server.execute_tool("move_tcp", {"xyz_mm": [25.0, -45.0, 85.0], "pitch_deg": 70.0, "capture_wrist": True})
            self.assertEqual(r_tcp["status"], "success", r_tcp)
            self.assertTrue(r_tcp["result"]["wrist_captured"])
            self.assertIn("wrist_image_b64", r_tcp)
            self.assertIsNotNone(server.scene_mgr.encode_wrist_jpeg())

            # 3) set_gripper adjusts opening cleanly
            r_grip = server.execute_tool("set_gripper", {"opening_pct": 24.0})
            self.assertEqual(r_grip["status"], "success", r_grip)
            self.assertAlmostEqual(r_grip["result"]["actual_opening_pct"], 24.0, delta=0.2)

            # 4) push_object pushes an ungraspable large tape_ring smoothly via real calibrated IK!
            r_push = server.execute_tool("push_object", {"object": "tape_ring", "direction": "right", "distance_mm": 30.0})
            # The original path ends inside the green block. Keep this as a rejection case.
            self.assertFalse(r_push["verified"])
            self.assertIn("green_block", r_push["message"])
            self.assertEqual(server.backend.sim.static_obstacles[0]["xy_mm"], [-10.0, 45.0])
            server.backend.sim.static_obstacles[0]["xy_mm"] = [-10.0, 85.0]
            server.execute_tool("observe", {})
            r_push = server.execute_tool("push_object", {"object": "tape_ring", "direction": "right", "distance_mm": 30.0})
            self.assertEqual(r_push["status"], "success", r_push)
            self.assertAlmostEqual(r_push["result"]["actual_shift_mm"], 30.0, delta=1.0)
            self.assertAlmostEqual(server.backend.sim.static_obstacles[0]["xy_mm"][0], 20.0, delta=0.5)

            # 5) execute_plan freely composes mixed custom behaviors (move_tcp -> set_gripper -> push_object -> home)
            r_comp = server.execute_tool(
                "execute_plan",
                {
                    "steps": [
                        {"tool": "move_tcp", "args": {"xyz_mm": [30.0, 0.0, 95.0], "pitch_deg": 66.0}},
                        {"tool": "set_gripper", "args": {"opening_pct": 32.0}},
                        {"tool": "set_gripper", "args": {"opening_pct": 4.0}},
                        {"tool": "push_object", "args": {"object": "red", "direction": "right", "distance_mm": 25.0}},
                        {"tool": "home", "args": {}},
                    ]
                },
            )
            self.assertEqual(r_comp["status"], "success", r_comp)
            self.assertEqual(r_comp["result"]["completed_count"], 5)

            # 6) QwenBrain injects wrist_image_b64 directly into multimodal vision messages on move_tcp(capture_wrist=True)!
            seen_wrist_img = {"ok": False}

            class FakeWristBrainLLM:
                def __init__(self):
                    self.step = 0

                def complete(self, messages, tools, **kw):
                    self.step += 1
                    if self.step == 1:
                        return {
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": "call_w1",
                                                "type": "function",
                                                "function": {
                                                    "name": "move_tcp",
                                                    "arguments": json.dumps({"xyz_mm": [25.0, 15.0, 85.0], "capture_wrist": True}),
                                                },
                                            }
                                        ],
                                    }
                                }
                            ]
                        }
                    for m in messages:
                        c = m.get("content")
                        if isinstance(c, list) and any(
                            isinstance(p, dict) and p.get("type") == "text" and "腕部相机" in p.get("text", "")
                            for p in c
                        ):
                            seen_wrist_img["ok"] = True
                    return {"choices": [{"message": {"role": "assistant", "content": "已通过腕部相机近距离查看绿色木块。"}}]}

            brain = QwenBrain(InProcessRobotClient(server), FakeWristBrainLLM(), enable_vision=True, verbose=False)
            out = brain.run_turn("用腕部相机凑近看看绿色木块")
            self.assertEqual(out["status"], "completed")
            self.assertTrue(seen_wrist_img["ok"])
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
