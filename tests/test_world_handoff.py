"""Replay SO-101 frames and the two consecutive pick poses without opening any devices."""
import json
from pathlib import Path
import sys
from threading import get_ident
import time
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import aim_wrist as high
import block_tracking as bt
from handoff import observe_exit, placement_evidence
from live_backend import HIGH_STANDBY_LR5, LiveBackendAdapter
from live_backend import BODY
from scene_manager import SceneManager
from rua_config import record_path
from world_view import WorldFeed, WorldView, fuse_window


class TestWorldHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.first = record_path("red_on_green")
            cls.second = record_path("blue_on_red")
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.reg, cls.planes, cls.poses = high.setup()
        cls.reports = [json.loads((p / "report.json").read_text(encoding="utf8"))
                       for p in (cls.first, cls.second)]

    def test_known_layer_reprojects_mono_without_inventing_depth(self):
        for folder, report in zip((self.first, self.second), self.reports):
            key = report["plan"]["pick_color"] + "_block"
            images = [cv.imread(str(folder / f"release_{r}.png")) for r in bt.CAMERA_ROLES]
            pair = bt.measure(images, self.planes, self.poses, 1, 10.)
            z = (report["plan"]["target_layer"] - 0.5) * 30
            # Reuse one frozen image to test projection, never to establish stereo success.
            view = fuse_window([pair, pair], self.poses, {key:z})
            item = view.scene[key]
            self.assertEqual(item["method"], "mono_layer_xy")
            self.assertIsNone(item["xyz_mm"])
            self.assertEqual(item["stereo_frames"], 0)
            after = report["post_stack_verification"]["placed_xyz_mm"]
            self.assertLess(np.linalg.norm(np.array(item["xy_mm"]) - after[:2]), 2)


    def test_world_reader_owns_cameras_and_excludes_frames_before_exit(self):
        owner = []
        class Camera:
            def __init__(self, path):
                owner.append(get_ident())
                self.frame = cv.imread(str(path))
            def grab(self):
                time.sleep(.002)
                owner.append(get_ident())
                return True
            def retrieve(self):
                return True, self.frame
            def release(self):
                owner.append(get_ident())

        def open_fake(role):
            return Camera(self.first / f"release_{role}.png"), None

        with patch("world_view.loc.open_camera", side_effect=open_fake):
            with WorldFeed(self.planes, self.poses) as feed:
                old = feed.snapshot()
                cutoff = time.monotonic()
                new = feed.snapshot(since=cutoff, heights={"red_block":45.0})
                self.assertGreaterEqual(new.seq, old.seq + 6)
                self.assertGreaterEqual(new.stamp, cutoff)
                self.assertGreaterEqual(feed.tracking()["seq"], new.seq)
                mgr = SceneManager()
                mgr.update_from_measurements(self.reports[0]["scene"], now_s=old.stamp)
                mgr.update_from_measurements(new.scene, now_s=new.stamp, world_bgr=new.frames[0])
                red = next(o for o in mgr.summary_for_llm()["objects"] if o["obj_id"] == "red_block")
                self.assertEqual(red["mono_hint"]["camera"], "aux")
                self.assertIsNone(red["xyz_mm"])
        self.assertFalse(feed.worker.is_alive())
        self.assertEqual(set(owner), {feed.worker.ident})
        self.assertNotIn(get_ident(), owner)
