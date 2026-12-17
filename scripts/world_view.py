"""Continuous paired cameras and short-window scene fusion. No arm or task code."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import threading
import time

import numpy as np

import block_tracking as bt
import grasp_demo as gd
import locate as loc


@dataclass
class WorldView:
    scene: dict
    frames: list
    stamp: float
    seq: int


class AsyncSnapshotHandle:
    """Future-like handle for pre-settle background world-camera fusion (never touches raw camera handles)."""

    def __init__(self, feed: "WorldFeed", *, since: float | None = None, heights=None, count: int = 6):
        self.since = since
        self.started_at = time.monotonic()
        self.ready_at: float | None = None
        self._view: WorldView | None = None
        self._error: BaseException | None = None
        self._done = threading.Event()

        def _worker() -> None:
            try:
                self._view = feed.snapshot(since=since, heights=heights, count=count)
            except BaseException as exc:
                self._error = exc
            finally:
                self.ready_at = time.monotonic()
                self._done.set()

        self._thread = threading.Thread(target=_worker, name="SO101-PreSettleSnapshot", daemon=True)
        self._thread.start()

    def result(self, timeout_s: float = 3.5) -> tuple[WorldView, dict[str, float]]:
        wait_t0 = time.monotonic()
        if not self._done.wait(timeout=timeout_s):
            raise RuntimeError("预稳态异步双目快照超时")
        wait_dt = max(0.0, time.monotonic() - wait_t0)
        if self._error is not None:
            raise self._error
        assert self._view is not None
        total_dt = max(0.0, float(self.ready_at or time.monotonic()) - self.started_at)
        saved_dt = max(0.0, total_dt - wait_dt)
        return self._view, {
            "total_snapshot_s": round(total_dt, 3),
            "blocking_wait_s": round(wait_dt, 3),
            "overlap_saved_s": round(saved_dt, 3),
        }


def fuse_window(pairs, poses, heights=None):
    """Heights (mm) constrain single-camera XY only. Never infer stereo depth from memory."""
    samples = {}
    stamps = {}
    mono = {}
    for pair in pairs:
        for name, item in pair.fused.items():
            key = name + "_block" if name in bt.COLORS else name
            samples.setdefault(key, []).append(item)
            if item["method"] == "stereo_3d":
                stamps[key] = pair.stamp
            elif heights and key in heights and pair.status.get(name) == "ONE CAMERA":
                for role, markers, pose in zip(bt.CAMERA_ROLES, pair.markers, poses):
                    if name in markers:
                        pt = bt.project_pixel_to_z(markers[name]["pixel"], pose, heights[key])
                        if pt is not None:
                            mono.setdefault(key, []).append((role, pt[:2]))
    scene = gd.fuse_scene_samples(samples, len(pairs))
    for key, item in scene.items():
        if item["method"] == "stereo_3d":
            item["stamp_s"] = stamps[key]
        elif key in mono:
            rays = mono[key]
            xy = np.median([p for _, p in rays], axis=0)
            item.update(xy_mm=xy.round(2).tolist(), assumed_z_mm=heights[key],
                        camera=rays[-1][0], method="mono_layer_xy")
    last = pairs[-1]
    single_cam_degraded = any(v is None for v in last.views)
    if single_cam_degraded:
        for key, item in scene.items():
            if item.get("method") != "stereo_3d":
                item["single_camera_degraded"] = True
    return WorldView(scene, last.views, last.stamp, last.seq)


class WorldFeed(bt.Stream):
    """One camera owner. Snapshots and motion code consume the same frame history."""

    def __init__(self, planes, poses, *, warmup=14):
        super().__init__([], planes, poses, frames_only=True)
        self.warmup = max(1, int(warmup))
        self.active_roles: list[str] = []
        self.degraded_single_camera: bool = False

    def __enter__(self):
        super().__enter__()
        # DirectShow may need several seconds to open the two devices and settle auto-exposure.
        with self.cv:
            self.cv.wait_for(
                lambda: (self.history and self.history[-1].seq >= self.warmup) or self.error,
                timeout=30,
            )
        if not self.history or self.history[-1].seq < self.warmup:
            self.__exit__(None, None, None)
            raise RuntimeError("世界相机未就绪") from self.error
        return self

    def run(self):
        # DirectShow open, read and release stay on this thread.
        # Degrade gracefully if one of the two world cameras is disconnected or busy!
        try:
            with ExitStack() as stack:
                open_errors: list[str] = []
                for role in bt.CAMERA_ROLES:
                    try:
                        cap, _ = loc.open_camera(role)
                        stack.callback(cap.release)
                        self.caps.append(cap)
                        self.active_roles.append(role)
                    except Exception as exc:
                        self.caps.append(None)
                        open_errors.append(f"{role}:{exc}")
                if not any(c is not None for c in self.caps):
                    raise RuntimeError(f"双世界相机均无法打开 ({'; '.join(open_errors)})")
                self.degraded_single_camera = len(self.active_roles) < len(bt.CAMERA_ROLES)
                super().run()
        except Exception as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def snapshot(self, *, since=None, heights=None, count=1):
        """Use recent frames immediately, or wait for a window entirely after a motion."""
        after = 0
        deadline = time.monotonic() + 2.5
        while True:
            frames = self.recent(after)
            after = frames[-1].seq
            window = frames[-count:]
            if len(window) == count and (since is None or window[0].stamp >= since):
                pair = window[-1]
                return WorldView({}, pair.views, pair.stamp, pair.seq)
            if time.monotonic() > deadline:
                raise RuntimeError("双目观测窗口不足")

    def begin_snapshot(self, *, since=None, heights=None, count: int = 6) -> AsyncSnapshotHandle:
        """Start collecting/fusing a post-motion window asynchronously before motion fully settles."""
        return AsyncSnapshotHandle(self, since=since, heights=heights, count=count)

    def tracking(self):
        """Read-only, nonblocking live positions for clients even while an action is running."""
        with self.cv:
            if not self.history:
                return None
            pair = self.history[-1]
        return {"seq": pair.seq, "stamp_s": pair.stamp,
                "status": pair.status, "xyz_mm": {k: v.tolist() for k, v in pair.xyz.items()}}
