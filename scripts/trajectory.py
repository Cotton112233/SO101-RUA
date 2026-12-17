"""Stream (five calibrated joint angles in degrees, jaw opening in %) at a fixed period."""
from __future__ import annotations

import time
import numpy as np
from check_joints import NAMES


class MotionStopped(Exception):
    """The operator stopped the stream. Do not initiate a return trajectory."""


class MotionInterrupted(Exception):
    """Soft mid-motion interruption triggered by real-time Observer or /steer. Keeps torque intact."""

    def __init__(self, reason: str = "运动被实时监控/纠偏软中止", event: dict | None = None):
        super().__init__(reason)
        self.reason = str(reason)
        self.event = dict(event) if isinstance(event, dict) else None


def check_stop(event):
    if event is not None and event.is_set():
        raise MotionStopped("已停止发送运动指令")


def check_motion(stop_event=None, interrupt_event=None):
    check_stop(stop_event)
    if interrupt_event is not None and interrupt_event.is_set():
        raise MotionInterrupted()


def play(samples, period_s, send, stop_event=None, interrupt_event=None):
    """Samples can be generated online, including feedback and gravity corrections."""
    it = iter(samples)
    while True:
        check_motion(stop_event, interrupt_event)
        start = time.monotonic()
        sample = next(it, None)
        if sample is None:
            return
        check_motion(stop_event, interrupt_event)
        send(*sample)
        time.sleep(max(0., period_s - (time.monotonic() - start)))


def jaw_ramp(q, start, goal):
    n = max(1, int(np.ceil(abs(goal - start) / 2.2)))
    return ((q, opening) for opening in np.linspace(start, goal, n + 1)[1:])


class JointExecutor:
    """Single normalized motor writer shared by skills, free moves and parking."""

    def __init__(self, monitor, stop_event=None, interrupt_event=None):
        self.monitor = monitor
        self.stop_event = stop_event
        self.interrupt_event = interrupt_event

    def send(self, q, jaw):
        check_motion(self.stop_event, self.interrupt_event)
        targets = dict(zip(NAMES, [*map(float, q), float(jaw)], strict=True))
        self.monitor.bus.sync_write("Goal_Position", targets, normalize=True)

    def run(self, samples, period_s=.032):
        play(samples, period_s, self.send, self.stop_event, self.interrupt_event)

    def follow(self, route, jaw, period_s=.032):
        self.run(((q, jaw) for q in route), period_s)
