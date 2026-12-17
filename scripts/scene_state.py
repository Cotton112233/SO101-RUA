"""Open-vocabulary stereo observations. Support and contact are model decisions."""
from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
import json
import time
import urllib.error
import urllib.request

import cv2 as cv
import numpy as np

import grasp_tolerances as gt

import locate as loc


DEFAULT_DINO_URL = "http://127.0.0.1:18092"
OPEN_STEREO_SOURCES = frozenset({"grounding_dino_stereo", "florence2_stereo", "astra_stereo"})


@dataclass
class ObjectState:
    obj_id: str
    color: str
    label: str
    xyz_mm: list[float] | None
    last_observed_xyz_mm: list[float] | None = None
    orientation_deg: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    support_id: str = "unknown"  # "table", another obj_id, "gripper", or "unknown"
    last_support_id: str | None = None
    inferred_support_id: str | None = None  # populated ONLY when explained-occluded under an observed upper block
    occluded_by_id: str | None = None       # upper block ID directly above this occluded block
    support_confidence: float = 0.0         # 1.0 stereo-direct, ~0.80-0.92 occlusion-explained, 0.0 unknown
    top_clear: bool | None = None
    layer: int | None = None  # 1=table, 2=on layer-1 block, 3=on layer-2 block
    timestamp_s: float = 0.0
    last_observed_stamp_s: float | None = None
    confidence: float = 0.0
    visibility: str = "unknown"  # "stereo_3d" | "monocular_only" | "occluded" | "held" | "unknown"
    source: str = "stereo_geometry"
    measurement: dict | None = None
    som_id: int | None = None
    bbox_world: list[float] | None = None
    bbox_aux: list[float] | None = None
    footprint_cleared: bool = False

    def is_currently_measured(self) -> bool:
        return self.visibility == "stereo_3d" and self.xyz_mm is not None and len(self.xyz_mm) == 3

    def is_explained_occluded(self) -> bool:
        """True ONLY when occluded/partially occluded directly beneath a freshly measured stacked block."""
        return (
            self.visibility in ("occluded", "partially_occluded")
            and self.xyz_mm is None
            and self.occluded_by_id is not None
            and self.inferred_support_id is not None
            and self.layer is not None
            and self.support_confidence >= 0.6
        )

    def effective_support_id(self) -> str:
        if self.support_id != "unknown":
            return self.support_id
        if self.is_explained_occluded() and self.inferred_support_id is not None:
            return self.inferred_support_id
        return "unknown"

    def is_fresh(self, now_s: float | None = None, max_age_s: float = 10.0) -> bool:
        if not self.is_currently_measured():
            return False
        if max_age_s is None:
            return True
        if self.last_observed_stamp_s is None:
            return False
        ref_now = self.timestamp_s if now_s is None else float(now_s)
        age = float(ref_now) - float(self.last_observed_stamp_s)
        return -0.05 <= age <= float(max_age_s)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ObjectState":
        return cls(**data)


@dataclass
class SceneState:
    objects: dict[str, ObjectState] = field(default_factory=dict)
    static_obstacles: list[dict] = field(default_factory=list)
    timestamp_s: float = 0.0
    held_object_id: str | None = None


class StereoGrounder:
    """Shared projection and stereo matching. Each model supplies boxes for ONE named object."""

    model_name: str
    source: str
    default_url: str

    def __init__(self, base_url: str | None = None, timeout_s: float = 12.0):
        self.base_url = (base_url or self.default_url).rstrip("/")
        self.timeout_s = float(timeout_s)

    def health(self) -> dict | None:
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with urllib.request.urlopen(req, timeout=min(2.5, self.timeout_s)) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return None

    def detect_boxes(self, image_bgr: np.ndarray, phrase: str) -> list[list[float]]:
        raise NotImplementedError

    def detect_box_pair(self, world, aux, phrase):
        return self.detect_boxes(world, phrase), self.detect_boxes(aux, phrase)

    @staticmethod
    def best_pair(bw, ba, poses):
        best_match: tuple[float, np.ndarray, list[float], list[float]] | None = None
        for b1 in bw:
            cw = (0.5 * (float(b1[0]) + float(b1[2])), 0.5 * (float(b1[1]) + float(b1[3])))
            for b2 in ba:
                ca = (0.5 * (float(b2[0]) + float(b2[2])), 0.5 * (float(b2[1]) + float(b2[3])))
                mid, gap = loc.triangulate_rays(cw[0], cw[1], poses[0], ca[0], ca[1], poses[1])
                if not np.isfinite(mid).all() or not np.isfinite(gap):
                    continue
                if not (0.0 <= float(mid[2]) <= 150.0):
                    continue
                if best_match is None or float(gap) < best_match[0]:
                    best_match = (float(gap), mid, list(b1), list(b2))
        return best_match

    def match_views(self, rect_w, rect_a, phrase, bw, ba, poses):
        return self.best_pair(bw, ba, poses), {}

    def detect_unknown_object_stereo(
        self,
        world_bgr: np.ndarray,
        aux_bgr: np.ndarray,
        phrase: str,
        planes: list[dict],
        poses: list[dict],
        *,
        obj_id: str | None = None,
        color: str = "unknown",
        now_s: float | None = None,
        already_undistorted: bool = False,
        max_ray_gap_mm: float = gt.OPEN_STEREO_GAP_MM,
    ) -> ObjectState | None:
        """Triangulate valid candidates from the same phrase in two rectified views."""
        now_s = time.monotonic() if now_s is None else float(now_s)
        rect_w = world_bgr if already_undistorted else loc.undistort_frame(world_bgr, planes[0]["intrinsics"])
        rect_a = aux_bgr if already_undistorted else loc.undistort_frame(aux_bgr, planes[1]["intrinsics"])
        bw, ba = self.detect_box_pair(rect_w, rect_a, phrase)
        if not bw or not ba:
            return None
        best_match, diagnostics = self.match_views(rect_w, rect_a, phrase, bw, ba, poses)
        if best_match is None:
            return None
        gap, mid, best_bw, best_ba = best_match
        if gap > float(max_ray_gap_mm):
            return None
        oid = obj_id or f"obj_{phrase.strip().lower().replace(' ', '_')}"
        xyz = [round(float(mid[0]), 2), round(float(mid[1]), 2), round(float(mid[2]), 2)]
        return ObjectState(
            obj_id=oid,
            color=color,
            label=phrase,
            xyz_mm=xyz,
            last_observed_xyz_mm=list(xyz),
            bbox_world=list(best_bw), bbox_aux=list(best_ba),
            timestamp_s=now_s,
            last_observed_stamp_s=now_s,
            confidence=round(float(np.clip(1.0 - gap / 10.0, 0.2, 0.95)), 3),
            visibility="stereo_3d",
            source=self.source,
            measurement={"ray_gap_mm": round(float(gap), 2), "world_bbox": best_bw,
                         "aux_bbox": best_ba, **diagnostics},
        )


class GroundingDinoClient(StereoGrounder):
    model_name = "Grounding-DINO-base"
    source = "grounding_dino_stereo"
    default_url = DEFAULT_DINO_URL
    min_score = 0.35
    # An overlapping lower-score box may give a better stereo center for the same instance.
    min_relative_score = 0.8
    recheck_gap_mm = gt.STEREO_GAP_MM

    @staticmethod
    def same_instance(a, b):
        a, b = np.asarray(a), np.asarray(b)
        overlap = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
        shared = np.prod(np.maximum(overlap, 0))
        union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - shared
        return shared >= 0.5 * union

    def _local_boxes(self, image, phrase, box):
        # Re-detect with local context on the exact same frame, in the original pixel scale.
        x0, y0, x1, y1 = box
        radius = round(1.5 * max(x1 - x0, y1 - y0))
        cx, cy = round((x0 + x1) / 2), round((y0 + y1) / 2)
        left, top = max(0, cx - radius), max(0, cy - radius)
        roi = image[top:cy + radius, left:cx + radius]
        if roi.shape == image.shape:
            return []
        offset = np.array([left, top, left, top])
        boxes = [(offset + b).tolist() for b in self.detect_boxes(roi, phrase)]
        return [b for b in boxes if self.same_instance(b, box)]

    def match_views(self, rect_w, rect_a, phrase, bw, ba, poses):
        first = self.best_pair(bw, ba, poses)
        if first is None or first[0] <= self.recheck_gap_mm:
            return first, {}
        local_w = self._local_boxes(rect_w, phrase, first[2])
        local_a = self._local_boxes(rect_a, phrase, first[3])
        second = self.best_pair(local_w, local_a, poses)
        improved = second is not None and second[0] < first[0]
        return (second if improved else first), {
            "initial_ray_gap_mm": round(first[0], 2), "crop_refined": improved,
        }

    def health(self) -> dict | None:
        info = super().health()
        if (isinstance(info, dict) and info.get("status") == "ok"
                and info.get("model") == self.model_name and "phrase" in info.get("capabilities", [])):
            return info
        return None

    def detect_boxes(self, image_bgr: np.ndarray, phrase: str) -> list[list[float]]:
        phrase = " ".join(phrase.split()).rstrip(".").strip().lower()
        if not phrase or len(phrase) > 120 or "." in phrase:
            raise ValueError("每次检测请提供一个物体短语")
        ok, buf = cv.imencode(".png", image_bgr)
        if not ok:
            raise RuntimeError("Grounding DINO 图像编码失败")
        body = {"phrase": phrase, "image_b64": base64.b64encode(buf).decode("ascii")}
        req = urllib.request.Request(self.base_url + "/detect", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as response:
            payload = json.load(response)
        # The original tower-only service ignores phrases and returns RGB block boxes for any input.
        if payload.get("phrase") != phrase or not isinstance(payload.get("boxes"), list):
            raise RuntimeError("Grounding DINO 未确认检测短语，请在窗口 A 启动支持 phrase 的新版服务")
        h, w = image_bgr.shape[:2]
        hits = []
        for item in payload["boxes"]:
            if not isinstance(item, dict) or str(item.get("label", "")).lower().strip() != phrase:
                continue
            try:
                score = float(item["score"])
                box = np.asarray(item["box"], dtype=float)
            except (KeyError, TypeError, ValueError):
                continue
            if not 0 < score <= 1 or box.shape != (4,) or not np.isfinite(box).all():
                continue
            box = np.clip(box, 0, (w, h, w, h))
            if box[2] - box[0] < 3 or box[3] - box[1] < 3:
                continue
            hits.append((score, box))
        if not hits:
            return []
        # One phrase maps to one scene ID. Never combine different instances across cameras.
        best_score, best = max(hits, key=lambda hit: hit[0])
        if best_score < self.min_score:
            return []
        candidates = []
        for score, box in sorted(hits, key=lambda hit: -hit[0]):
            if not self.same_instance(best, box):
                if score >= self.min_score:
                    return []
                continue
            if score >= best_score * self.min_relative_score:
                candidates.append(box.tolist())
        return candidates


class Florence2Client(StereoGrounder):
    """Legacy /infer API, enabled by passing --florence-url."""

    model_name = "Florence-2-base"
    source = "florence2_stereo"
    default_url = "http://127.0.0.1:18081"

    def detect_boxes(self, image_bgr: np.ndarray, phrase: str) -> list[list[float]]:
        task = "<CAPTION_TO_PHRASE_GROUNDING>"
        return self.infer_image(image_bgr, task, phrase).get("result", {}).get(task, {}).get("bboxes", [])

    def infer_image(
        self,
        image_bgr: np.ndarray,
        task: str = "<CAPTION_TO_PHRASE_GROUNDING>",
        text: str = "",
        max_new_tokens: int = 256,
    ) -> dict:
        ok, buf = cv.imencode(".png", image_bgr)
        if not ok:
            raise RuntimeError("Florence-2 图像编码失败")
        payload = json.dumps(
            {
                "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
                "task": task,
                "text": text,
                "max_new_tokens": int(max_new_tokens),
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/infer",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
