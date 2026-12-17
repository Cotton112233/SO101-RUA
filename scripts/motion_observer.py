"""Interrupt motion for operator steering or measured displacement of a watched target."""
from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class ObserverConfig:
    displacement_threshold_mm: float = 15.0
    confirm_samples: int = 3
    poll_interval_s: float = 0.08


def _target_key(name: str | None) -> str | None:
    return str(name).strip() if name else None


class _ObserverInterruptProxy:
    """Signal checked on every motion step; checks async Observer fires and synchronous /steer."""

    def __init__(self, observer: "MotionObserver", raw_event: threading.Event):
        self._observer = observer
        self._raw = raw_event

    def is_set(self) -> bool:
        if self._raw.is_set():
            return True
        return self._observer._check_steer()

    def set(self) -> None:
        self._raw.set()

    def clear(self) -> None:
        self._raw.clear()

    def wait(self, timeout: float | None = None) -> bool:
        if self.is_set():
            return True
        return self._raw.wait(timeout)


class MotionObserver:
    """Background visual & steering watchdog sharing `/tracking` during physical motions."""

    def __init__(
        self,
        tracking_fn: Callable[[], dict[str, Any] | None],
        *,
        steer_event: threading.Event | None = None,
        tcp_fn: Callable[[], np.ndarray | list[float] | None] | None = None,
        on_interrupt: Callable[[dict[str, Any]], None] | None = None,
        config: ObserverConfig | None = None,
    ):
        self.tracking_fn = tracking_fn
        self.steer_event = steer_event
        self.tcp_fn = tcp_fn
        self.on_interrupt = on_interrupt
        self.config = config or ObserverConfig()

        self._interrupt_raw = threading.Event()
        self.interrupt_event = _ObserverInterruptProxy(self, self._interrupt_raw)
        self._lock = threading.Lock()
        self._stop_thread = threading.Event()
        self._thread: threading.Thread | None = None

        self.active: bool = False
        self.phase: str = "idle"
        self._watch_targets: dict[str, np.ndarray] = {}
        self._shift_streaks: dict[str, int] = {}
        self._last_seq: int | None = None
        self.triggered_event: dict[str, Any] | None = None

    def set_phase(
        self,
        phase: str,
        *,
        watch_targets: dict[str, Any] | None = None,
        active: bool = True,
    ) -> None:
        with self._lock:
            self.phase = str(phase)
            self.active = bool(active)
            if watch_targets is not None:
                parsed: dict[str, np.ndarray] = {}
                for k, xy in watch_targets.items():
                    ck = _target_key(k)
                    if ck is not None and xy is not None and len(xy) >= 2:
                        arr = np.asarray(xy[:2], dtype=float)
                        if np.isfinite(arr).all():
                            parsed[ck] = arr
                self._watch_targets = parsed
            self._shift_streaks.clear()

    def update_watch_target(self, target_name: str, xy_mm: Any) -> None:
        ck = _target_key(target_name)
        if ck is None or xy_mm is None or len(xy_mm) < 2:
            return
        arr = np.asarray(xy_mm[:2], dtype=float)
        if not np.isfinite(arr).all():
            return
        with self._lock:
            self._watch_targets[ck] = arr
            self._shift_streaks[ck] = 0

    def start(self) -> "MotionObserver":
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop_thread.clear()
            self._thread = threading.Thread(target=self._loop, name="SO101-MotionObserver", daemon=True)
            self._thread.start()
        return self

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop_thread.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout_s)
        self._thread = None

    def _fire(self, event: dict[str, Any]) -> dict[str, Any] | None:
        already_triggered = False
        with self._lock:
            if event["type"] != "user_steer" and (not self.active or self.phase != event["phase"]):
                return None
            if self.triggered_event is None:
                self.triggered_event = dict(event)
            else:
                already_triggered = True
            ev = dict(self.triggered_event)
            self._interrupt_raw.set()
        if not already_triggered and self.on_interrupt is not None:
            try:
                self.on_interrupt(ev)
            except Exception:
                pass
        return ev

    def _check_steer(self) -> bool:
        if self.steer_event is not None and self.steer_event.is_set():
            self._fire(
                {
                    "type": "user_steer",
                    "phase": self.phase,
                    "stamp_s": time.monotonic(),
                    "reason": "收到中途用户纠偏指令 (/steer)",
                }
            )
            return True
        return False

    def evaluate_sample(
        self,
        sample: dict[str, Any] | None,
        tcp_xyz: np.ndarray | list[float] | None = None,
    ) -> dict[str, Any] | None:
        """Evaluate one tracking snapshot synchronously (safe for both background loop and offline unit tests)."""
        if self._interrupt_raw.is_set():
            return self.triggered_event

        if self._check_steer():
            return self.triggered_event

        with self._lock:
            if not self.active or self.phase == "idle":
                return None
            if not isinstance(sample, dict):
                return None
            seq = sample.get("seq")
            if seq is not None and self._last_seq is not None and int(seq) == int(self._last_seq):
                return None
            if seq is not None:
                self._last_seq = int(seq)
            watch = {k: v.copy() for k, v in self._watch_targets.items()}
            phase = self.phase

        status = sample.get("status") or {}
        xyz_map = sample.get("xyz_mm") or {}
        cfg = self.config

        # 1) Check displacement of watched physical objects (only on confirmed 3D stereo measurements)
        for ck, planned_xy in watch.items():
            if status.get(ck, "3D") != "3D" or ck not in xyz_map:
                self._shift_streaks[ck] = 0
                continue
            obs = np.asarray(xyz_map[ck], dtype=float)
            if obs.shape != (3,) or not np.isfinite(obs).all():
                self._shift_streaks[ck] = 0
                continue
            dist = float(np.linalg.norm(obs[:2] - planned_xy))
            if dist > cfg.displacement_threshold_mm:
                streak = self._shift_streaks.get(ck, 0) + 1
                self._shift_streaks[ck] = streak
                if streak >= cfg.confirm_samples:
                    return self._fire(
                        {
                            "type": "target_displaced",
                            "phase": phase,
                            "object": ck,
                            "planned_xy_mm": planned_xy.round(2).tolist(),
                            "observed_xyz_mm": obs.round(2).tolist(),
                            "displacement_mm": round(dist, 2),
                            "confirm_frames": streak,
                            "stamp_s": float(sample.get("stamp_s") or time.monotonic()),
                            "reason": (
                                f"实时 Observer 检测到 {ck} 偏离计划位置 {dist:.1f} mm "
                                f"(阈值 {cfg.displacement_threshold_mm:.0f} mm)，软中止当前运动并重规划"
                            ),
                        }
                    )
            else:
                self._shift_streaks[ck] = 0

        return None

    def _loop(self) -> None:
        while not self._stop_thread.is_set() and not self._interrupt_raw.is_set():
            try:
                snap = self.tracking_fn() if self.tracking_fn is not None else None
                tcp = self.tcp_fn() if self.tcp_fn is not None else None
                self.evaluate_sample(snap, tcp_xyz=tcp)
            except Exception:
                pass
            self._stop_thread.wait(self.config.poll_interval_s)
