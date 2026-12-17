"""Offline relation checks using real scene inference and a synthetic detector."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from robot_server import RobotServer
from legacy_scene_state import SceneState


class TowerEvidence(unittest.TestCase):
    def setUp(self):
        self.server = RobotServer.__new__(RobotServer)
        self.state = SceneState()
        self.server.scene_mgr = SimpleNamespace(
            state=self.state, resolve_object_ref=lambda ref: ref,
            latest_fresh_frames=lambda: SimpleNamespace(world_bgr=1, aux_bgr=2))
        self.server.poses = ()
        self.server.dino_tower = Mock()
        self.server.dino_tower.verify.return_value = dict(
            status="verified", order_bottom_to_top=["green", "red", "blue"],
            top_xyz_mm=[0, 0, 75])

    def check_scene(self, heights, target):
        self.state.update_from_stereo_measurements({
            color + "_block": dict(xy_mm=[0, 0], xyz_mm=[0, 0, z], method="stereo_3d",
                                   stereo_frames=8, max_xy_deviation_mm=0.4, z_span_mm=1.1,
                                   ray_gap_mm=1.2, stamp_s=1., age_s=0.)
            for color, z in heights.items()}, now_s=1.)
        pred = self.server._parse_generic_predicate(target)
        return self.server._evaluate_observe_relations([pred])

    def test_visible_table_block_contradicts_dino(self):
        out = self.check_scene({"red": 15}, "on(red_block,green_block)")
        self.assertFalse(out["verified"])
        self.assertEqual(out["result"]["actual_relations"]["red"], "table")

    def test_occluded_support_can_be_confirmed(self):
        out = self.check_scene({"blue": 75}, "on(blue_block,red_block)")
        self.assertTrue(out["verified"])
        self.assertEqual(out["result"]["actual_relations"]["blue"], "red")

    def test_top_is_not_directly_on_bottom(self):
        out = self.check_scene({"blue": 75, "red": 45, "green": 15}, "on(blue_block,green_block)")
        self.assertFalse(out["verified"])

    def test_adjacent_layers_match(self):
        out = self.check_scene({"blue": 75, "red": 45, "green": 15}, "on(blue_block,red_block)")
        self.assertTrue(out["verified"])

    def test_low_second_layer_is_not_table(self):
        out = self.check_scene({"red": 41, "green": 15}, "on(red_block,table)")
        self.assertFalse(out["verified"])
