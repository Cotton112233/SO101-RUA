"""Fresh stereo frames and query-based targets shared by live and replay modes."""
from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import time
from typing import Any

import cv2 as cv
import numpy as np

from desk_geometry import draw_desk_grid
from pose_planner import GripperModel, MAX_OPEN_PCT
from block_tracking import project_pixel_to_z
from scene_state import ObjectState, SceneState


@dataclass
class FramePacket:
    stamp_s: float
    scene_version: int
    world_bgr: np.ndarray | None = None
    aux_bgr: np.ndarray | None = None
    wrist_bgr: np.ndarray | None = None


class SceneManager:
    """Only observations from the current frame can supply a target position."""

    def __init__(
        self,
        *,
        frame_ring_size: int = 16,
        static_obstacles: list[dict] | None = None,
    ):
        self.state = SceneState(
            static_obstacles=list(static_obstacles or []),
        )
        self._obstacles = {}
        self.scene_version: int = 0
        self.frame_ring: deque[FramePacket] = deque(maxlen=max(2, int(frame_ring_size)))
        self._id_to_som: dict[str, int] = {}
        self._som_to_id: dict[int, str] = {}
        self._next_som_id: int = 1
        self._last_som_version: int = -1
        self._last_som_bgr: np.ndarray | None = None
        self._last_som_jpeg_cache: dict[tuple[int, int | None], bytes] = {}
        self._last_pose_world: dict | None = None
        self._last_wrist_bgr: np.ndarray | None = None
        self._last_wrist_caption: str = ""
        self._last_wrist_stamp_s: float = 0.0

    def update_wrist_frame(self, wrist_bgr: np.ndarray | None, *, caption: str = "", now_s: float | None = None) -> None:
        if wrist_bgr is None:
            return
        self._last_wrist_bgr = wrist_bgr.copy()
        self._last_wrist_caption = str(caption or "")
        self._last_wrist_stamp_s = time.monotonic() if now_s is None else float(now_s)

    def encode_wrist_jpeg(self, quality: int = 80, max_width: int | None = 448) -> bytes | None:
        if self._last_wrist_bgr is None:
            return None
        img = self._last_wrist_bgr.copy()
        if self._last_wrist_caption:
            h, w = img.shape[:2]
            cv.rectangle(img, (0, 0), (w, 26), (22, 22, 22), -1)
            cv.putText(img, self._last_wrist_caption[:76], (8, 18), cv.FONT_HERSHEY_SIMPLEX, 0.45, (10, 240, 220), 1, cv.LINE_AA)
        mw = None if max_width is None or int(max_width) <= 0 else int(max_width)
        if mw is not None and img.shape[1] > mw:
            scale = mw / float(img.shape[1])
            img = cv.resize(img, (mw, max(1, int(round(img.shape[0] * scale)))), interpolation=cv.INTER_AREA)
        ok, buf = cv.imencode(".jpg", img, [int(cv.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else None

    def encode_wrist_jpeg_b64(self, quality: int = 80, max_width: int | None = 448) -> str | None:
        data = self.encode_wrist_jpeg(quality=quality, max_width=max_width)
        return None if data is None else base64.b64encode(data).decode("ascii")

    def _ensure_som_id(self, obj_id: str) -> int:
        if obj_id not in self._id_to_som:
            sid = self._next_som_id
            self._next_som_id += 1
            self._id_to_som[obj_id] = sid
            self._som_to_id[sid] = obj_id
        return self._id_to_som[obj_id]

    def observe_pair(self, frames, stamp, detector, phrases, planes, poses, *, simulated=None):
        """All categories share the same detector. Synthetic fixtures never override images."""
        world, aux = frames
        targets = {}
        error = None
        if simulated is not None and world is None and aux is None:
            for name, xyz in simulated.items():
                oid = "obj_" + name.strip().lower().replace(" ", "_")
                targets[oid] = ObjectState(oid, "unknown", name, list(xyz), source="simulation",
                                           timestamp_s=stamp, visibility="stereo_3d")
        elif phrases:
            if detector is None:
                error = "未启用视觉检测服务"
            elif world is None or aux is None:
                error = "缺少双目画面，无法定位"
            else:
                for phrase in phrases:
                    try:
                        obj = detector.detect_unknown_object_stereo(
                            world, aux, phrase, planes, poses, now_s=stamp, already_undistorted=True)
                    except Exception as exc:
                        error = str(exc)
                        continue
                    if obj is not None:
                        targets[obj.obj_id] = obj

        self.state.timestamp_s = stamp
        self.state.objects = targets
        self._last_pose_world = poses[0] if world is not None else poses[1]
        self.scene_version += 1
        self.frame_ring.append(FramePacket(stamp, self.scene_version, world if world is not None else aux, aux))
        for obj in targets.values():
            obj.som_id = self._ensure_som_id(obj.obj_id)
            self._remember_extent(obj, poses)
        return dict(ok=True, verified=True, scene_version=self.scene_version,
                    detected=list(targets), detector_error=error)

    def _remember_extent(self, obj, poses):
        # Estimate an obstacle from its image extent, without assuming a class or support layer.
        x, y, z = obj.xyz_mm
        radii = []
        for box, pose in zip((obj.bbox_world, obj.bbox_aux), poses):
            if box is None:
                continue
            for u in (box[0], box[2]):
                for v in (box[1], box[3]):
                    point = project_pixel_to_z((u, v), pose, z)
                    if point is not None:
                        radii.append(float(np.linalg.norm(point[:2] - [x, y])))
        if radii:
            radius = max(radii)
            self._obstacles[obj.obj_id] = dict(id=obj.obj_id, xy_mm=[x, y], radius_mm=radius,
                                               z_bottom_mm=0., z_top_mm=z + radius)

    def latest_frames(self) -> FramePacket | None:
        return self.frame_ring[-1] if self.frame_ring else None

    @property
    def latest_image_scene_version(self) -> int:
        for pkt in reversed(self.frame_ring):
            if pkt.world_bgr is not None:
                return int(pkt.scene_version)
        return 0

    def has_fresh_camera_frame(self) -> bool:
        """True ONLY when the cached world camera image strictly matches the current `scene_version`."""
        if self.scene_version <= 0:
            return False
        latest = self.latest_frames()
        return bool(
            latest is not None
            and latest.world_bgr is not None
            and int(latest.scene_version) == int(self.scene_version)
        )

    def latest_fresh_frames(self) -> FramePacket | None:
        return self.latest_frames() if self.has_fresh_camera_frame() else None

    def invalidate_motion_obstacles(self):
        # Previously observed items may have moved, including the manipulated target.
        self._obstacles.clear()

    def motion_obstacles(self, exclude_ids=()):
        return [ob for ob in [*self.state.static_obstacles, *self._obstacles.values()]
                if ob["id"] not in exclude_ids]

    def _render_synthetic_desk_canvas(self, width: int = 640, height: int = 480) -> np.ndarray:
        """Render a crisp calibrated top-down tabletop schematic for offline sim multimodal runs."""
        canvas = np.full((height, width, 3), 242, dtype=np.uint8)
        # Desk region X in [-110, 110], Y in [-120, 140] -> pixel mapping
        def desk_to_px(x_mm: float, y_mm: float) -> tuple[int, int]:
            u = int(round(width * 0.5 + x_mm * 2.2))
            v = int(round(height * 0.55 - y_mm * 1.65))
            return int(np.clip(u, 15, width - 15)), int(np.clip(v, 15, height - 15))

        # Subtle grid & board frame
        tl = desk_to_px(-90.0, 100.0)
        br = desk_to_px(90.0, -100.0)
        cv.rectangle(canvas, tl, br, (185, 185, 185), 2)
        for gx in (-60, -30, 0, 30, 60):
            cv.line(canvas, desk_to_px(gx, -100), desk_to_px(gx, 100), (225, 225, 225), 1)
        for gy in (-60, -30, 0, 30, 60):
            cv.line(canvas, desk_to_px(-90, gy), desk_to_px(90, gy), (225, 225, 225), 1)
        cv.putText(canvas, "SO-101 Desk View (Sim)  +X ->   +Y ^", (14, 24), cv.FONT_HERSHEY_SIMPLEX, 0.55, (70, 70, 70), 1, cv.LINE_AA)

        # Static obstacles
        for ob in self.state.static_obstacles:
            oxy = ob.get("xy_mm")
            if oxy and len(oxy) >= 2:
                c = desk_to_px(float(oxy[0]), float(oxy[1]))
                r = max(12, int(round(float(ob.get("radius_mm", 40.0)) * 1.8)))
                cv.circle(canvas, c, r, (140, 140, 140), 2, cv.LINE_AA)
                cv.putText(canvas, str(ob.get("id", "obstacle")), (c[0] - 28, c[1] + 4), cv.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv.LINE_AA)

        for obj in self.state.objects.values():
            point = desk_to_px(*obj.xyz_mm[:2])
            cv.drawMarker(canvas, point, (20, 120, 230), cv.MARKER_CROSS, 14, 2)
            cv.putText(canvas, f"#{obj.som_id} {obj.label}", (point[0]+8, point[1]),
                       cv.FONT_HERSHEY_SIMPLEX, 0.42, (80, 80, 80), 1, cv.LINE_AA)
        return canvas

    def render_som_image(self, world_bgr: np.ndarray | None = None, pose_world: dict | None = None) -> np.ndarray:
        """Render Set-of-Mark annotated BGR image in RAM (cached per scene_version).

        Strict freshness invariant: NEVER overlay `scene_version = N` boxes onto a stale camera
        frame from an earlier `scene_version < N`. If no fresh camera frame exists for the current
        scene version, render an up-to-date 3D desk schematic and label the banner transparently.
        """
        if world_bgr is None and self._last_som_version == self.scene_version and self._last_som_bgr is not None:
            return self._last_som_bgr.copy()

        pose = pose_world if pose_world is not None else self._last_pose_world
        img_source = "camera"
        if world_bgr is not None:
            img = world_bgr.copy()
        else:
            fresh_pkt = self.latest_fresh_frames()
            if fresh_pkt is not None and fresh_pkt.world_bgr is not None:
                img = fresh_pkt.world_bgr.copy()
            else:
                img_source = "schematic"
                img = self._render_synthetic_desk_canvas()

        if img_source == "camera" and pose is not None:
            img = draw_desk_grid(img, pose)

        h, w = img.shape[:2]
        # Top banner with scene version, image source freshness, & held status
        src_note = f"cam v{self.scene_version}" if img_source == "camera" else (
            f"3D schematic (last cam v{self.latest_image_scene_version})" if self.latest_image_scene_version > 0 else "3D schematic"
        )
        banner = f"Scene v{self.scene_version} [{src_note}]"
        cv.putText(img, banner, (10, 19), cv.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv.LINE_AA)
        for obj in self.state.objects.values():
            if obj.bbox_world is None or img_source != "camera":
                continue
            x1, y1, x2, y2 = map(round, obj.bbox_world)
            cv.rectangle(img, (x1, y1), (x2, y2), (0, 230, 240), 2)
            cv.putText(img, f"#{obj.som_id} {obj.label}", (x1, max(16, y1-4)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.46, (0, 230, 240), 1, cv.LINE_AA)

        if world_bgr is None:
            self._last_som_version = self.scene_version
            self._last_som_bgr = img.copy()
            self._last_som_jpeg_cache.clear()
        return img

    def encode_som_jpeg(self, quality: int = 82, max_width: int | None = None) -> bytes:
        q = int(quality)
        mw = None if max_width is None or int(max_width) <= 0 else int(max_width)
        cache_key = (q, mw)
        if self._last_som_version == self.scene_version and cache_key in self._last_som_jpeg_cache:
            return self._last_som_jpeg_cache[cache_key]
        img = self.render_som_image()
        if mw is not None and img.shape[1] > mw:
            scale = mw / float(img.shape[1])
            new_h = max(1, int(round(img.shape[0] * scale)))
            img = cv.resize(img, (mw, new_h), interpolation=cv.INTER_AREA)
        ok, buf = cv.imencode(".jpg", img, [int(cv.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            raise RuntimeError("Set-of-Mark JPEG 编码失败")
        data = buf.tobytes()
        self._last_som_jpeg_cache[cache_key] = data
        return data

    def encode_som_jpeg_b64(self, quality: int = 82, max_width: int | None = None) -> str:
        return base64.b64encode(self.encode_som_jpeg(quality=quality, max_width=max_width)).decode("ascii")

    def summary_for_llm(self, *, max_obs_age_s: float = 30.0) -> dict:
        gripper = GripperModel()
        objects_list = [dict(id=o.som_id, obj_id=o.obj_id, name=o.label, xyz_mm=o.xyz_mm,
                             source=o.source, ray_gap_mm=(o.measurement or {}).get("ray_gap_mm"))
                        for o in self.state.objects.values()]
        warnings = []
        fresh_cam = self.has_fresh_camera_frame()
        last_img_ver = self.latest_image_scene_version
        if self.scene_version > 0 and not fresh_cam and last_img_ver > 0:
            warnings.append(
                f"当前场景 v{self.scene_version} 暂无同期相机帧（最近相机帧为 v{last_img_ver}），已自动切换为最新 3D 坐标示意图，未叠加过期照片"
            )
        return {
            "scene_version": self.scene_version,
            "image_scene_version": self.scene_version if fresh_cam else last_img_ver,
            "rendered_image_version": self.scene_version,
            "image_source": "camera" if fresh_cam else "schematic",
            "image_is_fresh_camera": fresh_cam,
            "timestamp_s": round(float(self.state.timestamp_s), 3),
            "objects": objects_list,
            "warnings": warnings,
            "obstacle_estimates": list(self._obstacles.values()),
            "static_obstacles": [
                {"id": o.get("id"), "xy_mm": o.get("xy_mm"), "radius_mm": o.get("radius_mm")}
                for o in self.state.static_obstacles
            ],
            "workspace": {
                "reachable_x_mm": [-95.0, 135.0],
                "reachable_y_mm": [-115.0, 125.0],
                "reachable_z_mm": [18.0, 155.0],
                "gripper_max_width_mm": round(gripper.opening_width_mm(MAX_OPEN_PCT), 2),
                "gripper": {"max_opening_pct": MAX_OPEN_PCT, "closed_gap_mm": gripper.closed_gap_mm,
                            "mm_per_pct": gripper.mm_per_pct, "source": gripper.calibration_source,
                            "single_moving_jaw": True},
                "axes_hint": "+X右/-X左, +Y前远/-Y后近, +Z向上(桌面Z=0)",
            },
        }
