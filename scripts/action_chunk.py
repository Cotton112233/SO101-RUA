"""Asynchronous Action Chunk executor, smooth trajectory blending, and pluggable generator protocol.

Designed to sit directly on top of `trajectory.JointExecutor` (31 Hz / 32 ms control tick) so
IK planners today and VLA policies (LiteVLA / SmolVLA / pi0.5) tomorrow share one uniform
streaming execution & mid-flight replanning substrate.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Protocol

import numpy as np

from motion_planning import plan_safe_push_trajectory, plan_safe_tcp_motion
from trajectory import JointExecutor, MotionStopped, check_stop


MAX_BLEND_BODY_STEP_DEG = 1.25
MAX_BLEND_JAW_STEP_PCT = 2.5


def smoothstep(t: float) -> float:
    """C1 Hermite smoothstep weighting (same blending kernel validated in LiteVLA)."""
    x = float(np.clip(t, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


@dataclass
class ActionChunk:
    """Uniform 6-DOF trajectory chunk: columns [0..4] = calibrated body joints (deg), [5] = jaw (%)."""

    samples: np.ndarray
    period_s: float = 0.032
    label: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=float)
        if arr.ndim == 1 and arr.size == 6:
            arr = arr.reshape(1, 6)
        if arr.ndim != 2 or arr.shape[1] != 6 or len(arr) == 0:
            raise ValueError(f"ActionChunk 需要形状为 (N, 6) 的非空样本数组，收到 {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("ActionChunk 包含非法 NaN/Inf 关节样本")
        self.samples = arr.copy()
        self.period_s = float(max(0.005, self.period_s))

    @classmethod
    def from_route(
        cls,
        route_lr5: np.ndarray,
        jaw_pct: float | np.ndarray,
        *,
        period_s: float = 0.032,
        label: str = "",
        meta: dict[str, Any] | None = None,
    ) -> "ActionChunk":
        q = np.asarray(route_lr5, dtype=float)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[1] != 5:
            raise ValueError(f"route_lr5 需为 (N, 5)，收到 {q.shape}")
        j = np.full((len(q), 1), float(jaw_pct), dtype=float) if np.ndim(jaw_pct) == 0 else np.asarray(jaw_pct, dtype=float).reshape(len(q), 1)
        return cls(np.hstack([q, j]), period_s=period_s, label=label, meta=dict(meta or {}))


def _rate_limit_path(start_sample: np.ndarray, target_samples: np.ndarray) -> np.ndarray:
    """Subdivide any segment whose step exceeds servo rate limits so transitions stay jerk-free."""
    out: list[np.ndarray] = []
    prev = np.asarray(start_sample, dtype=float).ravel()
    for nxt in np.asarray(target_samples, dtype=float):
        body_diff = float(np.max(np.abs(nxt[:5] - prev[:5])))
        jaw_diff = float(abs(nxt[5] - prev[5]))
        n = max(
            1,
            int(np.ceil(body_diff / MAX_BLEND_BODY_STEP_DEG)),
            int(np.ceil(jaw_diff / MAX_BLEND_JAW_STEP_PCT)),
        )
        for k in range(1, n + 1):
            out.append(prev + (nxt - prev) * (k / float(n)))
        prev = nxt
    return np.asarray(out, dtype=float) if out else np.empty((0, 6), dtype=float)


def blend_chunk_from_sample(
    last_sample: np.ndarray | None,
    incoming: ActionChunk,
    *,
    blend_steps: int = 6,
) -> ActionChunk:
    """Smoothly bridge from `last_sample` into `incoming` using Hermite smoothstep + step-rate limiting."""
    if last_sample is None:
        return incoming
    anchor = np.asarray(last_sample, dtype=float).ravel()
    pts = incoming.samples
    k_blend = max(1, min(int(blend_steps), len(pts)))
    blended = pts.copy()
    for i in range(k_blend):
        w = smoothstep((i + 1) / float(k_blend))
        blended[i] = anchor + w * (pts[i] - anchor)
    safe = _rate_limit_path(anchor, blended)
    return ActionChunk(safe, period_s=incoming.period_s, label=incoming.label, meta=dict(incoming.meta))


class TrajectoryGenerator(Protocol):
    """Pluggable motion generator contract shared by IK planners and future VLA policies."""

    def generate(self, observation: dict[str, Any], goal: dict[str, Any]) -> ActionChunk:
        ...


class IKGenerator:
    """Adapter exposing `motion_planning` IK planners through the uniform `TrajectoryGenerator` protocol."""

    def __init__(self, reg: dict):
        self.reg = reg

    def generate(self, observation: dict[str, Any], goal: dict[str, Any]) -> ActionChunk:
        q_cur = np.asarray(observation["q_lr5"], dtype=float)
        jaw = float(observation.get("jaw_pct", 2.0))
        obstacles = observation.get("obstacles", ())
        kind = str(goal.get("kind", "move_tcp")).strip().lower()

        if kind == "move_tcp":
            plan = plan_safe_tcp_motion(
                self.reg,
                q_cur,
                goal["xyz_mm"],
                pitch_deg=goal.get("pitch_deg"),
                roll_deg=float(goal.get("roll_deg", 0.0)),
                opening_pct=jaw,
                obstacles=obstacles,
            )
            return ActionChunk.from_route(plan["route"], jaw, period_s=0.032, label="ik_move_tcp", meta=plan)

        if kind == "push_object":
            plan = plan_safe_push_trajectory(
                self.reg,
                q_cur,
                goal["origin_xy_mm"],
                goal["target_xy_mm"],
                obj_radius_mm=float(goal.get("obj_radius_mm", 24.0)),
                push_z_mm=float(goal.get("push_z_mm", 20.0)),
                obstacles=obstacles,
            )
            full_route = np.vstack([plan[s] for s in ("approach", "descent", "push", "ascent")])
            return ActionChunk.from_route(full_route, 2.0, period_s=0.036, label="ik_push_object", meta=plan)

        raise ValueError(f"IKGenerator 不支持的动作类型: {kind}")


class AsyncChunkExecutor:
    """31 Hz asynchronous trajectory streamer supporting queued chunks, mid-flight blending, and instant stop."""

    def __init__(self, executor: JointExecutor, *, default_period_s: float = 0.032):
        self.executor = executor
        self.default_period_s = float(default_period_s)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue: deque[tuple[np.ndarray, float, str]] = deque()
        self._last_sample: np.ndarray | None = None
        self._current_label: str = ""
        self._step_index: int = 0
        self._chunks_completed: int = 0
        self._stopped_exc: MotionStopped | None = None
        self._error: Exception | None = None
        self._running: bool = False
        self._close_flag: bool = False
        self._thread: threading.Thread | None = None

    def start(self) -> "AsyncChunkExecutor":
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._close_flag = False
            self._stopped_exc = None
            self._error = None
            self._thread = threading.Thread(target=self._loop, name="SO101-AsyncChunkExecutor", daemon=True)
            self._thread.start()
        return self

    def enqueue(self, chunk: ActionChunk, *, blend_steps: int = 6) -> int:
        with self._cv:
            anchor = self._queue[-1][0] if self._queue else self._last_sample
            bridged = blend_chunk_from_sample(anchor, chunk, blend_steps=blend_steps) if anchor is not None else chunk
            for row in bridged.samples:
                self._queue.append((row, bridged.period_s, bridged.label))
            self._cv.notify_all()
            return len(bridged.samples)

    def replace_tail(self, chunk: ActionChunk, *, blend_steps: int = 6) -> int:
        """Hot-swap remaining unexecuted trajectory mid-flight with smooth Hermite blending."""
        with self._cv:
            self._queue.clear()
            bridged = blend_chunk_from_sample(self._last_sample, chunk, blend_steps=blend_steps)
            for row in bridged.samples:
                self._queue.append((row, bridged.period_s, bridged.label))
            self._cv.notify_all()
            return len(bridged.samples)

    def cancel_remaining(self) -> int:
        """Soft mid-task cancellation: drop unexecuted steps while keeping current pose & torque intact."""
        with self._cv:
            dropped = len(self._queue)
            self._queue.clear()
            self._cv.notify_all()
            return dropped

    def wait_idle(self, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + float(timeout_s)
        with self._cv:
            while (self._queue or self._running) and self._stopped_exc is None and self._error is None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError("AsyncChunkExecutor 等待队列排空超时")
                self._cv.wait(timeout=min(0.05, rem))
            if self._stopped_exc is not None:
                raise self._stopped_exc
            if self._error is not None:
                raise self._error

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "label": self._current_label,
                "step_index": self._step_index,
                "remaining_steps": len(self._queue),
                "chunks_completed": self._chunks_completed,
                "last_sample": None if self._last_sample is None else np.round(self._last_sample, 2).tolist(),
                "stopped": self._stopped_exc is not None,
                "error": None if self._error is None else str(self._error),
            }

    def close(self) -> None:
        with self._cv:
            self._close_flag = True
            self._queue.clear()
            self._cv.notify_all()
            th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=2.0)

    def _loop(self) -> None:
        prev_label = ""
        while True:
            with self._cv:
                while not self._queue and not self._close_flag:
                    if self._running:
                        self._running = False
                        if prev_label:
                            self._chunks_completed += 1
                            prev_label = ""
                        self._cv.notify_all()
                    if self.executor.stop_event is not None and self.executor.stop_event.is_set():
                        self._stopped_exc = MotionStopped("已停止发送运动指令")
                        self._cv.notify_all()
                        return
                    self._cv.wait(timeout=0.02)
                if self._close_flag:
                    self._running = False
                    self._cv.notify_all()
                    return
                sample, period_s, label = self._queue.popleft()
                if prev_label and label != prev_label:
                    self._chunks_completed += 1
                prev_label = label
                self._current_label = label
                self._running = True

            t0 = time.monotonic()
            try:
                check_stop(self.executor.stop_event)
                self.executor.send(sample[:5], float(sample[5]))
            except MotionStopped as exc:
                with self._cv:
                    self._queue.clear()
                    self._running = False
                    self._stopped_exc = exc
                    self._cv.notify_all()
                return
            except Exception as exc:
                with self._cv:
                    self._queue.clear()
                    self._running = False
                    self._error = exc
                    self._cv.notify_all()
                return

            with self._cv:
                self._last_sample = sample.copy()
                self._step_index += 1
                if not self._queue:
                    self._running = False
                    if prev_label:
                        self._chunks_completed += 1
                        prev_label = ""
                    self._cv.notify_all()

            time.sleep(max(0.0, period_s - (time.monotonic() - t0)))


@dataclass
class _PreplanEntry:
    key: str
    expected_xy: dict[str, list[float]]
    future: Future


class PipelinePreplanner:
    """Background lookahead planner: computes next step while current step executes, discards if world moved."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="SO101-Preplan")
        self._lock = threading.Lock()
        self._pending: _PreplanEntry | None = None

    def submit(self, key: str, expected_xy: dict[str, list[float]], fn, *args, **kwargs) -> None:
        with self._lock:
            if self._pending is not None and not self._pending.future.done():
                self._pending.future.cancel()
            fut = self._pool.submit(fn, *args, **kwargs)
            self._pending = _PreplanEntry(
                key=str(key),
                expected_xy={k: [float(v[0]), float(v[1])] for k, v in expected_xy.items()},
                future=fut,
            )

    def take_if_valid(
        self,
        key: str,
        fresh_xy: dict[str, list[float] | None],
        *,
        shift_tol_mm: float = 3.5,
        timeout_s: float = 0.05,
    ) -> tuple[bool, Any, str]:
        """Return `(hit, result, reason)` ONLY if key matches, future succeeded, and real world did not drift."""
        with self._lock:
            entry = self._pending
            self._pending = None
        if entry is None or entry.key != str(key):
            return False, None, "key_mismatch"
        if not entry.future.done():
            try:
                entry.future.result(timeout=timeout_s)
            except Exception:
                return False, None, "not_ready"
        try:
            res = entry.future.result(timeout=0.0)
        except Exception as exc:
            return False, None, f"preplan_error:{exc}"
        for oid, exp_xy in entry.expected_xy.items():
            cur_xy = fresh_xy.get(oid)
            if cur_xy is None or len(cur_xy) < 2:
                return False, None, f"missing_fresh_obs:{oid}"
            shift = float(np.hypot(float(cur_xy[0]) - exp_xy[0], float(cur_xy[1]) - exp_xy[1]))
            if shift > float(shift_tol_mm):
                return False, None, f"world_shifted:{oid}:{shift:.1f}mm"
        return True, res, "hit"

    def clear(self) -> None:
        with self._lock:
            if self._pending is not None and not self._pending.future.done():
                self._pending.future.cancel()
            self._pending = None

    def close(self) -> None:
        self.clear()
        self._pool.shutdown(wait=False)
