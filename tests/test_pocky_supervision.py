"""Recorded stereo, Qwen decisions and rigid-body regression tests. Never opens hardware."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import handoff
import pose_planner as pp
import qwen_brain as qp
from qwen_brain import QwenBrain

class ObservationFeedback(unittest.TestCase):
    def test_model_can_reobserve_after_perception_failures(self):
        llm = Mock()
        robot = Mock()
        robot.list_openai_tools.return_value = qp.InProcessRobotClient(None).list_openai_tools()
        robot.execute_tool.return_value = dict(status="failed", verified=False, error_code="PERCEPTION_UNAVAILABLE",
                                               message="主相机未找到瓶盖")
        def reply(messages, tools, **kw):
            self.assertTrue(tools)
            if llm.complete.call_count == 4:
                return {"choices": [{"message": {"content": "主相机未找到瓶盖，无法确认。"}}]}
            fn = dict(name="observe", arguments=json.dumps({"detect_phrases": [str(llm.complete.call_count)]}))
            return {"choices": [{"message": {"tool_calls": [{"id": "call", "function": fn}]}}]}
        llm.complete.side_effect = reply
        outcome = QwenBrain(robot, llm, enable_vision=False, verbose=False).run_turn("请验收药瓶")
        self.assertEqual(robot.execute_tool.call_count, 3)
        self.assertEqual(outcome["status"], "completed")
        self.assertIn("无法确认", outcome["reply"])


class PayloadClearance(unittest.TestCase):
    @staticmethod
    def sweep(z=70, tilt=0, obs=(), dims=(23., 84.)):
        a = np.deg2rad(tilt)
        pose = np.eye(4)
        pose[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        pose[2, 3] = z
        arm = SimpleNamespace(forward=lambda q: pose)
        gripper = SimpleNamespace(swept_points_gf=lambda *a, **kw: np.array([[0., 0., 30.]]))
        return pp._check_swept_clearance([np.zeros(5)], arm, np.eye(4), gripper,
                                         opening_pct=26., held_cube_mm=None, T_gf_block=np.eye(4),
                                         held_cylinder_mm=dims, obstacles=obs, min_desk_z_mm=3.5)

    def test_cylinder_not_just_jaws_must_clear_box(self):
        box = [dict(id="box", xy_mm=[29., 0.], radius_mm=10., z_top_mm=22.)]
        self.assertTrue(self.sweep(obs=box)[0])
        self.assertIn("cylinder_collision_box", self.sweep(z=65, obs=box)[-1])
        self.assertIn("cylinder_desk", self.sweep(z=44)[-1])
        self.assertIn("not_upright", self.sweep(tilt=7)[-1])
        with self.assertRaises(ValueError):
            self.sweep(dims=(23., float("nan")))


if __name__ == "__main__":
    unittest.main()
