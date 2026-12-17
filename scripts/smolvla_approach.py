"""Use short SmolVLA action chunks to approach a measured tabletop target."""

from http.client import HTTPConnection, HTTPException
from io import BytesIO
import json
import time
from urllib.parse import urlsplit

import cv2 as cv
import numpy as np

from action_chunk import ActionChunk
import aim_wrist as high
from check_joints import NAMES
from tool_geometry import TCP_GF_MM
from motion_planning import _check_route
from pose_planner import GripperModel
from trajectory import check_stop


def _request(connection, route, body, content_type, **headers):
    connection.request("POST", route, body, {"Content-Type": content_type, **headers})
    response = connection.getresponse()
    data = response.read()
    if response.status != 200:
        raise ValueError(f"SmolVLA {route} HTTP {response.status}: {data[:160]!r}")
    return data


def _tcp(guard, q):
    return (guard.X @ guard.arm.forward(q + guard.off) @ np.r_[TCP_GF_MM, 1.0])[:3]


def _high_prefix(guard, gripper, q, jaw, actions, obstacles, min_z):
    """Limit joint velocity and pass only the prefix above the handoff height."""
    route = []
    lower, upper = guard.limits - guard.off
    for target in actions[:6, :5]:
        goal = np.clip(target, lower + .05, upper - .05)
        step = q + np.clip(goal - q, -1.3, 1.3)
        if _tcp(guard, step)[2] < min_z:
            break
        try:
            guard.check(step, measured=True)
            _check_route(guard, gripper, np.linspace(q, step, 3), jaw, obstacles,
                         min_desk_z_mm=55.)
        except ValueError:
            break
        route.append(step)
        q = step
    return route


def approach(url, color, target_xyz, reg, world, wrist, obstacles, q, jaw, start, stop):
    """Execute the body portion of the policy. Hand off to IK while still high."""
    guard, gripper = high.Workspace(reg), GripperModel()
    target = np.asarray(target_xyz, dtype=float)
    initial = _tcp(guard, q)
    info = {
        "policy": "smolvla", "task": color, "chunks": 0, "samples": 0,
        "initial_tcp_mm": initial.round(2).tolist(), "target_xyz_mm": target.tolist(),
    }
    handoff_z = max(98., float(target[2]) + 78.)
    endpoint = urlsplit(url)
    connection = HTTPConnection(endpoint.hostname, endpoint.port, timeout=3.)
    motion = None
    try:
        check_stop(stop)
        try:
            task = json.loads(_request(connection, "/task", json.dumps({"task": color}),
                                       "application/json"))
            descriptor = task["descriptor"]
            identity = descriptor["identity"]
            if (task["task"] != color or not descriptor["policy_type"].startswith("smolvla")
                    or descriptor["action_fps"] != 30):
                raise ValueError("SmolVLA 服务模型、目标或动作频率不匹配")
        except (HTTPException, OSError, KeyError, ValueError) as exc:
            info["reason"] = str(exc)
            return info
        info["identity"] = identity
        for index in range(6):
            check_stop(stop)
            try:
                pair = world.recent()[-1]
                wrist.grab()
                ok, wrist_bgr = wrist.read()
                if not ok or wrist_bgr is None or pair.raw[0] is None:
                    raise ValueError("SmolVLA 接近需要主世界与腕部画面")
                payload = BytesIO()
                np.savez(payload, state=np.r_[q, jaw].astype(np.float32),
                         world=cv.cvtColor(pair.raw[0], cv.COLOR_BGR2RGB),
                         wrist=cv.cvtColor(wrist_bgr, cv.COLOR_BGR2RGB))
                started = time.monotonic()
                data = _request(connection, "/infer", payload.getvalue(), "application/octet-stream",
                                **{"X-Model-Identity": identity, "X-Seed": str(123 + index)})
                with np.load(BytesIO(data), allow_pickle=False) as response:
                    if str(response["identity"]) != identity:
                        raise ValueError("SmolVLA 返回了不同的模型身份")
                    chunk = ActionChunk(response["actions"], period_s=1 / 15)
                    if len(chunk.samples) != descriptor["action_frames"]:
                        raise ValueError("SmolVLA 动作长度不匹配")
            except (HTTPException, OSError, KeyError, ValueError, RuntimeError, cv.error) as exc:
                info["reason"] = str(exc)
                break
            check_stop(stop)
            info["last_inference_ms"] = round(1000 * (time.monotonic() - started), 1)
            route = _high_prefix(guard, gripper, q, jaw, chunk.samples, obstacles, handoff_z)
            if not route:
                info["reason"] = "end_of_high_prefix"
                break
            if motion is None:
                motion = start()
            motion.follow(route, jaw, period_s=chunk.period_s)
            units = motion.monitor.sample()["units"]
            q = np.array([units[name] for name in NAMES[:5]])
            tcp = _tcp(guard, q)
            info["chunks"] += 1
            info["samples"] += len(route)
            info["last_tcp_mm"] = tcp.round(2).tolist()
            error_xy = float(np.linalg.norm(tcp[:2] - target[:2]))
            info["handoff_xy_error_mm"] = round(error_xy, 2)
            if error_xy <= 25. and tcp[2] <= handoff_z + 12.:
                info["reason"] = "handoff_height"
                break
            if len(route) < min(6, len(chunk.samples)) or error_xy > 55.:
                info["reason"] = "end_of_high_prefix"
                break
        else:
            info["reason"] = "approach_window_end"
    finally:
        connection.close()
    return info
