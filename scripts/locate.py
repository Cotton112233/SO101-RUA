"""SO-101 | 纸面定位。只读文件或单台相机，不访问电机、串口和网络。

依赖 Python 3.10+、NumPy、带 aruco 的 OpenCV 4.8+、Pillow、Tkinter。Windows 直播模式按
硬件 VID / PID 选择项目中的两台世界相机，不依赖易变的 USB 视频下标。
  python locate.py --camera world --view
  python locate.py --camera world --board v2 --ruler-mm 100 --audit-crosses
  python locate.py --camera world --board v1 --ruler-mm 96 --board-height-mm 193 --intrinsics ../calibration/world_intrinsics.json --save-plane ../calibration/world_plane.json --audit-crosses
  python locate.py --camera world --plane ../calibration/world_plane.json --view
  python locate.py --dual-planes ../calibration/world_plane.json ../calibration/aux_plane.json --block-height-mm 30 --ring-height-mm 50
  python locate.py --image photo.png --pixel 404 175
--ruler-mm 是纸上 100 mm 横标尺的实测长度。默认假设两轴等比，
如已实测虚线外框高度，用 --board-height-mm 单独指定纵向尺寸。
配合 SO101-A4.pdf (v1) 或 SO101-A4-v2.pdf (v2) 第 1 页，5 号十字为原点，右 +X，上 +Y。
输出仅定义在纸面。色块字段是颜色区域质心投影到 Z=0 的估计，尚未补偿积木高度
或基座变换。不能把这里的输出直接发送给机械臂。
"""
from __future__ import annotations

import argparse
import ctypes as ct
import datetime as dt
import json
import sys
import time
import tkinter as tk
import uuid
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

from rua_config import LOCAL

VID_PID = {role: LOCAL.get("cameras", {}).get(role, "").strip().lower()
           for role in ("world", "aux", "wrist")}

BOARDS = {
    "v1": {
        "tag_size_mm": 30.0,
        "dx": 68.0,
        "dy": 78.0,
        "board_w": 180.0,
        "board_h": 200.0,
        "color_bounds": (89.0, 74.0),
    },
    "v2": {
        "tag_size_mm": 28.0,
        "dx": 72.0,
        "dy": 84.0,
        "board_w": 180.0,
        "board_h": 204.0,
        "color_bounds": (89.0, 74.0),
    },
}

SERVO_TAG_MM = 20.0  # ID 46 black square; exclude the white margin.
PARAMS = cv.aruco.DetectorParameters()
PARAMS.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
PARAMS.cornerRefinementWinSize = 3
DETECT = cv.aruco.ArucoDetector(cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50), PARAMS)


def board_tags(board: str = "v1") -> dict[int, np.ndarray]:
    """返回指定版本定位板 ID 40–45 的四角纸面名义坐标（毫米，左上/右上/右下/左下）。"""
    if board not in BOARDS:
        raise ValueError(f"Unknown board version: {board}")
    spec = BOARDS[board]
    half = spec["tag_size_mm"] / 2.0
    dx, dy = spec["dx"], spec["dy"]
    local = np.array([[-half, half], [half, half], [half, -half], [-half, -half]], dtype=np.float64)
    return {
        i: local + [dx * ((i - 40) % 3 - 1), dy if i < 43 else -dy]
        for i in range(40, 46)
    }


def dshow_index(role):
    """只枚举 DirectShow 视频输入的设备路径，不打开无关相机。"""
    if not VID_PID[role] or list(VID_PID.values()).count(VID_PID[role]) != 1:
        raise RuntimeError(f"请在 rua.local.json 为 cameras.{role} 设置唯一的 USB 设备路径标识")
    if sys.platform != "win32":
        raise RuntimeError("Live device selection requires Windows. Use --image for a file.")
    ptr, u32 = ct.c_void_p, ct.c_uint32
    ole = ct.OleDLL("ole32")

    def guid(s):
        return ct.create_string_buffer(uuid.UUID(s).bytes_le)

    def method(p, pos, *argtypes):
        address = ct.cast(p, ct.POINTER(ct.POINTER(ptr))).contents[pos]
        return ct.WINFUNCTYPE(ct.c_long, ptr, *argtypes)(address)

    def release(p):
        if p.value:
            method(p, 2)(p)

    matches = []
    dev, it = ptr(), ptr()
    # OpenCV may have initialized COM with a different apartment model.
    rc = ct.windll.ole32.CoInitialize(None)
    if rc not in (0, 1, -2147417850):
        raise OSError("COM initialization failed")
    try:
        ole.CoCreateInstance(guid("62BE5D10-60EB-11d0-BD3B-00A0C911CE86"), None, 1,
                             guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), ct.byref(dev))
        res = method(dev, 3, ptr, ptr, u32)(dev, guid("860BB310-5D01-11d0-BD3B-00A0C911CE86"),
                                            ct.byref(it), 0)
        if res or not it.value:
            raise RuntimeError("No video inputs found.")
        for idx in range(64):
            mk, props = ptr(), ptr()
            if method(it, 3, u32, ptr, ptr)(it, 1, ct.byref(mk), None):
                break
            variant = ct.create_string_buffer(32)
            try:
                # IMoniker.BindToStorage -> IPropertyBag.Read(DevicePath)
                if method(mk, 9, ptr, ptr, ptr, ptr)(mk, None, None,
                        guid("55272A00-42CB-11CE-8135-00AA004BB851"), ct.byref(props)):
                    continue
                get = method(props, 3, ct.c_wchar_p, ptr, ptr)
                if get(props, "DevicePath", variant, None) == 0 and ct.c_ushort.from_buffer(variant).value == 8:
                    bstr = ptr.from_buffer(variant, 8).value
                    if bstr and VID_PID[role] in ct.wstring_at(bstr).lower():
                        matches.append(idx)
            finally:
                ct.windll.oleaut32.VariantClear(variant)
                release(props)
                release(mk)
    finally:
        release(it)
        release(dev)
        if rc in (0, 1):
            ole.CoUninitialize()
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {role} camera ({VID_PID[role]}), found {len(matches)}")
    return matches[0]


def open_camera(role: str):
    """按角色打开相机并固定为项目约定的分辨率与格式，完成 1.5s 预热后返回 (cap, index)。"""
    index = dshow_index(role)
    cap = cv.VideoCapture(index, cv.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Check OBS and the USB connection.")
    aux = role == "aux"
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv.CAP_PROP_FPS, 25 if aux else 30)
    cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*("MJPG" if aux else "YUY2")))
    start = time.monotonic()
    while time.monotonic() - start < 1.5:
        ok, frame = cap.read()
        if not ok or frame is None or frame.shape[:2] != (480, 640):
            cap.release()
            raise RuntimeError("Missing frame or unexpected resolution during warmup")
    return cap, index


def load_intrinsics(path: Path) -> dict:
    """从 JSON 加载相机内参矩阵与畸变系数。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    k = np.asarray(data["camera_matrix"], dtype=np.float64)
    d = np.asarray(data["dist_coeffs"], dtype=np.float64).reshape(1, -1)
    if k.shape != (3, 3):
        raise ValueError("Invalid camera_matrix shape in intrinsics JSON")
    out = {
        "camera_matrix": k.tolist(),
        "dist_coeffs": d.tolist(),
        "image_size": list(data["image_size"]) if data.get("image_size") else None,
        "reprojection_rms_px": data.get("reprojection_rms_px"),
    }
    return out


def undistort_frame(img: np.ndarray, intrinsics: dict | None) -> np.ndarray:
    """若提供了内参则执行去畸变，保持原主点/内参矩阵；否则原样返回。"""
    if intrinsics is None:
        return img
    h, w = img.shape[:2]
    expected = intrinsics.get("image_size")
    if expected is not None and (int(expected[0]), int(expected[1])) != (w, h):
        raise ValueError(f"Image size {(w, h)} does not match intrinsics image_size {tuple(expected)}")
    k = np.asarray(intrinsics["camera_matrix"], dtype=np.float64)
    d = np.asarray(intrinsics["dist_coeffs"], dtype=np.float64)
    return cv.undistort(img, k, d, None, k)


def project(H, points):
    a = np.asarray(points, np.float64).reshape(-1, 2)
    p = np.column_stack([a, np.ones(len(a))]) @ H.T
    if (np.abs(p[:, 2]) < 1e-8).any() or not np.isfinite(p).all():
        raise ValueError("Invalid planar projection")
    return p[:, :2] / p[:, 2:]


def solve_plane_pose(plane: dict, intrinsics_override: dict | None = None) -> dict | None:
    """用锁存的去畸变角点与相机内参，通过 solvePnP 求解相机相对纸面 Z=0 的三维外参。"""
    intrinsics = intrinsics_override if intrinsics_override is not None else plane.get("intrinsics")
    ref_corners = plane.get("reference_tag_corners", {})
    if not intrinsics or len(ref_corners) < 4:
        return None
    board = plane.get("board", "v1")
    tags = board_tags(board)
    scale = np.asarray(plane["print_scale_xy"], dtype=np.float64)
    K = np.asarray(intrinsics["camera_matrix"], dtype=np.float64)

    obj_pts, img_pts = [], []
    for k_str in sorted(ref_corners, key=lambda x: int(x)):
        k = int(k_str)
        if k not in tags:
            continue
        xy = tags[k] * scale
        obj_pts.append(np.column_stack([xy, np.zeros(4, dtype=np.float64)]))
        img_pts.append(np.asarray(ref_corners[k_str], dtype=np.float64))
    if len(obj_pts) < 4:
        return None

    obj_arr = np.vstack(obj_pts)
    img_arr = np.vstack(img_pts)
    zero_dist = np.zeros((1, 5), dtype=np.float64)
    joint = plane.get("joint_pose") if intrinsics_override is None else None
    if joint:
        rvec = np.asarray(joint["rvec"], dtype=np.float64).reshape(3, 1)
        tvec = np.asarray(joint["tvec_mm"], dtype=np.float64).reshape(3, 1)
        ok = True
    else:
        ok, rvec, tvec = cv.solvePnP(obj_arr, img_arr, K, zero_dist, flags=cv.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    R, _ = cv.Rodrigues(rvec)
    C = (-R.T @ tvec).ravel()
    proj, _ = cv.projectPoints(obj_arr, rvec, tvec, K, zero_dist)
    pnp_rms_px = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img_arr) ** 2, axis=1))))
    return {
        "K": K,
        "K_inv": np.linalg.inv(K),
        "R": R,
        "rvec": rvec,
        "tvec": tvec,
        "cam_pos_mm": C,
        "pnp_rms_px": pnp_rms_px,
    }


def ray_plane_z(u: float, v: float, pose: dict, z_mm: float) -> np.ndarray:
    """将去畸变像素射线与桌面平行平面 Z = z_mm 求交，返回 (X, Y) mm。"""
    ray_w = pose["R"].T @ (pose["K_inv"] @ np.array([float(u), float(v), 1.0], dtype=np.float64))
    if abs(ray_w[2]) < 1e-8:
        raise ValueError("Camera ray is parallel to desk plane")
    s = (float(z_mm) - pose["cam_pos_mm"][2]) / ray_w[2]
    return (pose["cam_pos_mm"] + s * ray_w)[:2]


def triangulate_rays(u1: float, v1: float, pose1: dict, u2: float, v2: float, pose2: dict) -> tuple[np.ndarray, float]:
    """双目空间射线最近点三角测量，返回三维中点 (X, Y, Z) mm 与两射线间距 gap (mm)。"""
    d1 = pose1["R"].T @ (pose1["K_inv"] @ np.array([float(u1), float(v1), 1.0], dtype=np.float64))
    d1 /= np.linalg.norm(d1)
    d2 = pose2["R"].T @ (pose2["K_inv"] @ np.array([float(u2), float(v2), 1.0], dtype=np.float64))
    d2 /= np.linalg.norm(d2)
    w0 = pose1["cam_pos_mm"] - pose2["cam_pos_mm"]
    b = float(np.dot(d1, d2))
    denom = 1.0 - b * b
    if abs(denom) < 1e-8:
        raise ValueError("Parallel camera rays cannot be triangulated")
    d_val = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    s1 = (b * e - d_val) / denom
    s2 = (e - b * d_val) / denom
    p1 = pose1["cam_pos_mm"] + s1 * d1
    p2 = pose2["cam_pos_mm"] + s2 * d2
    return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))


def servo_tag_matches(img: np.ndarray, tag_id: int = 46) -> list[np.ndarray]:
    """Return all matching corners in the input image's coordinates."""
    if tag_id <= 0:
        return []
    corners, ids, _ = DETECT.detectMarkers(cv.cvtColor(img, cv.COLOR_BGR2GRAY))
    if ids is None:
        return []
    return [c[0].astype(np.float64) for k, c in zip(ids.ravel(), corners) if int(k) == tag_id]


def detect_servo_tag_2d(img: np.ndarray, tag_id: int = 46) -> np.ndarray | None:
    matches = servo_tag_matches(img, tag_id)
    if len(matches) != 1:
        return None
    return matches[0]


def rectify_tag_corners(raw_uv: np.ndarray, intrinsics: dict) -> np.ndarray:
    """Keep rays that would fall outside the undistorted 640x480 preview."""
    K = np.asarray(intrinsics["camera_matrix"], dtype=np.float64)
    dist = np.asarray(intrinsics["dist_coeffs"], dtype=np.float64)
    return cv.undistortPointsIter(
        raw_uv.reshape(-1, 1, 2), K, dist, None, K,
        (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 30, 1e-9)
    ).reshape(-1, 2)


def solve_servo_tag_monocular(corners_uv: np.ndarray, pose: dict, tag_size_mm: float = SERVO_TAG_MM) -> dict | None:
    """用单目 IPPE_SQUARE 从舵机二维码四角反解桌面坐标系下的 3D 中心与姿态。"""
    s = float(tag_size_mm) / 2.0
    obj_local = np.array([[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]], dtype=np.float64)
    zero_dist = np.zeros((1, 5), dtype=np.float64)
    ok, rvecs, tvecs, reproj_errs = cv.solvePnPGeneric(
        obj_local, corners_uv.reshape(4, 1, 2), pose["K"], zero_dist, flags=cv.SOLVEPNP_IPPE_SQUARE
    )
    if not ok or not rvecs:
        return None
    candidates = []
    for rv, tv, err in zip(rvecs, tvecs, reproj_errs):
        R_ct, _ = cv.Rodrigues(rv)
        R_desk_tag = pose["R"].T @ R_ct
        t_desk_tag = pose["R"].T @ (tv.reshape(3, 1) - pose["tvec"].reshape(3, 1))
        candidates.append((R_desk_tag, t_desk_tag.ravel(), float(np.asarray(err).ravel()[0])))
    upward = [c for c in candidates if c[0][2, 2] > 0.0]
    pool = upward if upward else candidates
    R_desk_tag, center, err = min(pool, key=lambda c: c[2])
    return {
        "center_xyz_mm": center,
        "R_desk_tag": R_desk_tag,
        "reproj_px": err,
        "method": "monocular_ippe",
    }


def solve_servo_tag_stereo(
    corners_w: np.ndarray,
    pose_w: dict,
    corners_a: np.ndarray,
    pose_a: dict,
    tag_size_mm: float = SERVO_TAG_MM,
) -> dict | None:
    """用双世界相机对舵机二维码四角做三角测量，得到稳健 3D 位置与正交姿态。"""
    pts_list = []
    gaps = []
    for (uw, vw), (ua, va) in zip(corners_w, corners_a):
        pt, gap = triangulate_rays(float(uw), float(vw), pose_w, float(ua), float(va), pose_a)
        pts_list.append(pt)
        gaps.append(gap)
    pts = np.asarray(pts_list, dtype=np.float64)
    mean_gap = float(np.mean(gaps))
    side_mm = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).mean())
    if mean_gap > 6.0 or abs(side_mm - float(tag_size_mm)) > max(4.5, 0.30 * float(tag_size_mm)):
        return None

    x_raw = (pts[1] - pts[0]) + (pts[2] - pts[3])
    y_raw = (pts[0] - pts[3]) + (pts[1] - pts[2])
    if np.linalg.norm(x_raw) < 1e-6 or np.linalg.norm(y_raw) < 1e-6:
        return None
    x_axis = x_raw / np.linalg.norm(x_raw)
    y_raw = y_raw / np.linalg.norm(y_raw)
    z_raw = np.cross(x_axis, y_raw)
    if np.linalg.norm(z_raw) < 1e-6:
        return None
    z_axis = z_raw / np.linalg.norm(z_raw)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    R_desk_tag = np.column_stack([x_axis, y_axis, z_axis])
    return {
        "center_xyz_mm": pts.mean(axis=0),
        "R_desk_tag": R_desk_tag,
        "corners_3d_mm": pts,
        "ray_gap_mm": mean_gap,
        "measured_size_mm": side_mm,
        "method": "stereo_4corner",
    }


def compute_tcp_from_tag(tag_pose: dict, tcp_offset_mm: np.ndarray) -> np.ndarray:
    """由舵机二维码 3D 位姿与标定好的刚体偏置推算夹头中心 3D 坐标。"""
    return np.asarray(tag_pose["center_xyz_mm"], dtype=np.float64) + (
        np.asarray(tag_pose["R_desk_tag"], dtype=np.float64) @ np.asarray(tcp_offset_mm, dtype=np.float64)
    )


def print_scale(ruler_mm=100.0, board_height_mm=None, board="v1"):
    """横向按实测标尺，纵向按虚线外框总高。仅有横尺时假定等比缩放。"""
    if board not in BOARDS:
        raise ValueError(f"Unknown board version: {board}")
    sx = ruler_mm / 100.0
    sy = sx if board_height_mm is None else board_height_mm / BOARDS[board]["board_h"]
    scale = np.array([sx, sy], dtype=np.float64)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Printed lengths must be positive, finite millimetres.")
    return scale


def color_hints(
    bgr,
    H,
    scale=(1.0, 1.0),
    bounds=(89.0, 74.0),
    *,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    pose: dict | None = None,
    block_z_eff_mm: float | None = None,
):
    """单个方块才报告质心。支持锁定平面模式放宽桌面 ROI 与 PnP 高度视差补偿。"""
    h, s, v = cv.split(cv.cvtColor(bgr, cv.COLOR_BGR2HSV))
    masks = {
        "red": ((h <= 10) | (h >= 170)) & (s > 85) & (v > 75),
        "green": (h >= 35) & (h <= 90) & (s >= 55) & (v >= 40),
        "blue": (h >= 95) & (h <= 135) & (s >= 65) & (v >= 40),
    }
    hits = {}
    bx, by = bounds
    for name, mask in masks.items():
        bw = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours = cv.findContours(bw, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
        valid = []
        for c in contours:
            if cv.contourArea(c) < 60:
                continue
            m = cv.moments(c)
            if m["m00"] <= 1e-6:
                continue
            uv = np.array([m["m10"], m["m01"]]) / m["m00"]
            xy = project(H, [uv])[0]
            if x_range is not None and y_range is not None:
                if not (x_range[0] <= xy[0] <= x_range[1] and y_range[0] <= xy[1] <= y_range[1]):
                    continue
            else:
                if abs(xy[0]) > bx * scale[0] or abs(xy[1]) > by * scale[1]:
                    continue
            outline = project(H, c).astype(np.float32)
            area = cv.contourArea(outline)
            w, ht = cv.minAreaRect(outline)[1]
            if max(w, ht) <= 0:
                continue
            if 250 <= area <= 2200 and min(w, ht) > 0.45 * max(w, ht) and area > 0.50 * w * ht:
                xy0_round = xy.round(1).tolist()
                item = {"pixel": uv.round(1).tolist(), "plane_z0_mm": xy0_round}
                if pose is not None and block_z_eff_mm is not None:
                    xy_eff = ray_plane_z(float(uv[0]), float(uv[1]), pose, float(block_z_eff_mm))
                    item["plane_mm"] = xy_eff.round(1).tolist()
                    item["z_eff_mm"] = round(float(block_z_eff_mm), 1)
                else:
                    item["plane_mm"] = xy0_round
                valid.append(item)
        if len(valid) == 1:
            hits[name] = valid[0]
    return hits


def detect_tape_ring(
    bgr: np.ndarray,
    H: np.ndarray,
    *,
    pose: dict | None = None,
    ring_z_eff_mm: float = 40.0,
) -> dict | None:
    """检测棕色胶带圈内孔中心（通过带内孔的环形轮廓识别），并可选用 PnP 补偿胶带高度视差。"""
    h, s, v = cv.split(cv.cvtColor(bgr, cv.COLOR_BGR2HSV))
    mask = (h >= 5) & (h <= 28) & (s >= 50) & (v >= 25) & (v <= 220)
    bw = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
    bw = cv.morphologyEx(bw, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, hier = cv.findContours(bw, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    candidates = []
    for i, c in enumerate(contours):
        if hier[0][i][3] != -1:
            continue
        if cv.contourArea(c) < 2000:
            continue
        ch = hier[0][i][2]
        while ch != -1:
            hc = contours[ch]
            ch = hier[0][ch][0]
            if cv.contourArea(hc) < 600:
                continue
            mh = cv.moments(hc)
            if mh["m00"] <= 1e-6:
                continue
            uv = np.array([mh["m10"], mh["m01"]]) / mh["m00"]
            xy0 = project(H, [uv])[0]
            if not (-110.0 <= xy0[0] <= 80.0 and -90.0 <= xy0[1] <= 90.0):
                continue
            outline = project(H, hc).astype(np.float32)
            area_mm2 = cv.contourArea(outline)
            w, ht = cv.minAreaRect(outline)[1]
            if max(w, ht) <= 0:
                continue
            if 2000.0 <= area_mm2 <= 9500.0 and min(w, ht) / max(w, ht) >= 0.65:
                candidates.append((area_mm2, uv, xy0))
    if not candidates:
        return None
    _, uv, xy0 = max(candidates, key=lambda x: x[0])
    xy0_round = xy0.round(1).tolist()
    out = {"pixel": uv.round(1).tolist(), "plane_z0_mm": xy0_round}
    if pose is not None:
        xy_eff = ray_plane_z(float(uv[0]), float(uv[1]), pose, float(ring_z_eff_mm))
        out["plane_mm"] = xy_eff.round(1).tolist()
        out["z_eff_mm"] = round(float(ring_z_eff_mm), 1)
    else:
        out["plane_mm"] = xy0_round
    return out


def detect_board_tags(img: np.ndarray, tags: dict[int, np.ndarray]) -> list[tuple[int, np.ndarray]]:
    """检测图像中属于指定定位板 ID 集合的 ArUco 标记。"""
    corners, ids, _ = DETECT.detectMarkers(cv.cvtColor(img, cv.COLOR_BGR2GRAY))
    wanted = [
        (int(k), c[0].astype(np.float64))
        for k, c in zip([] if ids is None else ids.ravel(), corners)
        if int(k) in tags
    ]
    wanted.sort(key=lambda item: item[0])
    return wanted


def fit_homography_from_tags(
    wanted: list[tuple[int, np.ndarray]],
    tags: dict[int, np.ndarray],
    scale: np.ndarray,
    spec: dict,
    board: str,
    board_height_mm: float | None,
):
    """由检测到的标记角点拟合单应矩阵并返回结果字典（或校验失败原因）与 H。"""
    seen = [k for k, _ in wanted]
    result = {
        "valid": False,
        "board": board,
        "ids": seen,
        "print_scale_xy": scale.tolist(),
        "board_size_mm": (scale * [spec["board_w"], spec["board_h"]]).round(4).tolist(),
        "height_assumed_uniform": board_height_mm is None,
    }

    def invalid(reason):
        result["reason"] = reason
        return result, None

    if len(set(seen)) != len(seen):
        return invalid("Duplicate marker IDs. Show only one board.")
    if len(seen) < 4 or sum(k < 43 for k in seen) < 2 or sum(k > 42 for k in seen) < 2:
        return invalid("Show at least two tags on each row (40-42 and 43-45).")
    if not ({40, 43} & set(seen) and {42, 45} & set(seen)):
        return invalid("Need tags on both outer columns.")

    uv = np.vstack([c for _, c in wanted])
    xy = np.vstack([tags[k] for k, _ in wanted]) * scale
    H, _ = cv.findHomography(uv, xy, 0)
    if H is None or not np.isfinite(H).all() or np.linalg.cond(H) > 1e10:
        return invalid("Degenerate geometry.")
    err = np.linalg.norm(project(H, uv) - xy, axis=1)
    result["fit_rms_mm"] = round(float(np.sqrt(np.mean(err ** 2))), 2)
    result["max_corner_error_mm"] = round(float(err.max()), 2)
    # 仅为第一版筛查阈值。拟合残差不等于机械臂实际定位精度。
    if result["fit_rms_mm"] > 2.0 or err.max() > 5.0:
        return invalid("Poor board fit. Check flatness, blur, obstruction and lens distortion.")
    return result, H


def audit_crosses(img: np.ndarray, H: np.ndarray, scale: np.ndarray) -> dict:
    """在 9 个参考十字投影位置 ±4 px 内匹配印刷十字，量化纸面定位误差。"""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape
    H_inv = np.linalg.inv(H)
    kern = np.zeros((5, 5), np.float32)
    kern[2, :] = 1.0
    kern[:, 2] = 1.0
    rw = 6
    points = []
    dists = []
    for n in range(9):
        nom_xy = scale * np.array([(n % 3 - 1) * 45.0, (1 - n // 3) * 40.0], dtype=np.float64)
        uv_proj = project(H_inv, [nom_xy])[0]
        u0, v0 = int(round(uv_proj[0])), int(round(uv_proj[1]))
        if v0 - rw < 0 or v0 + rw + 1 > h_img or u0 - rw < 0 or u0 + rw + 1 > w_img:
            points.append({
                "index": n + 1,
                "nominal_mm": nom_xy.round(2).tolist(),
                "detected_mm": None,
                "error_mm": None,
                "dist_mm": None,
                "note": "outside image bounds",
            })
            continue
        patch = gray[v0 - rw:v0 + rw + 1, u0 - rw:u0 + rw + 1].astype(np.float32)
        bg = float(np.percentile(patch, 85))
        inv_p = np.clip(bg - patch, 0, None)
        resp = cv.filter2D(inv_p, -1, kern)
        sub = resp[2:-2, 2:-2]  # +-4 px search around projected crosshair
        my, mx = np.unravel_index(np.argmax(sub), sub.shape)
        sub3 = resp[my + 1:my + 4, mx + 1:mx + 4]
        w = np.clip(sub3 - sub3.min(), 0, None)
        du = dv = 0.0
        if w.sum() > 0:
            yy, xx = np.mgrid[-1:2, -1:2]
            du = float((w * xx).sum() / w.sum())
            dv = float((w * yy).sum() / w.sum())
        u_det = u0 - (rw - 2) + mx + du
        v_det = v0 - (rw - 2) + my + dv
        xy_det = project(H, [[u_det, v_det]])[0]
        dxy = xy_det - nom_xy
        dist = float(np.linalg.norm(dxy))
        dists.append(dist)
        points.append({
            "index": n + 1,
            "nominal_mm": nom_xy.round(2).tolist(),
            "detected_mm": xy_det.round(2).tolist(),
            "error_mm": dxy.round(2).tolist(),
            "dist_mm": round(dist, 2),
        })
    return {
        "rms_mm": round(float(np.sqrt(np.mean(np.square(dists)))), 2) if dists else None,
        "max_mm": round(float(max(dists)), 2) if dists else None,
        "points": points,
    }


def locate(
    img,
    pixel=None,
    *,
    ruler_mm=100.0,
    board_height_mm=None,
    board="v1",
    intrinsics=None,
    do_audit_crosses=False,
):
    spec = BOARDS[board]
    tags = board_tags(board)
    scale = print_scale(ruler_mm, board_height_mm, board=board)
    proc = undistort_frame(img, intrinsics)
    wanted = detect_board_tags(proc, tags)
    result, H = fit_homography_from_tags(wanted, tags, scale, spec, board, board_height_mm)
    result["undistorted"] = intrinsics is not None
    if H is None:
        return result, None, proc
    result.update(
        valid=True,
        mode="live_tags",
        frame="paper z=0 mm, +X right, +Y up",
        pixel_to_paper=H.tolist(),
        approximate_color_projections=color_hints(proc, H, scale, spec["color_bounds"]),
        note="Uncorrected plane projections only. Not robot-base coordinates.",
    )
    if pixel is not None:
        x, y = project(H, [pixel])[0]
        inside = abs(x) <= (spec["board_w"] / 2.0) * scale[0] and abs(y) <= (spec["board_h"] / 2.0) * scale[1]
        result["picked_mm"] = [round(float(x), 2), round(float(y), 2)] if inside else None
    if do_audit_crosses:
        result["cross_audit"] = audit_crosses(proc, H, scale)
    return result, H, proc


def locate_from_plane(
    img: np.ndarray,
    plane: dict,
    pixel=None,
    *,
    intrinsics_override: dict | None = None,
    do_audit_crosses: bool = False,
    block_height_mm: float = 30.0,
    ring_height_mm: float = 50.0,
    servo_tag_id: int = 46,
    servo_tag_mm: float = SERVO_TAG_MM,
    tcp_offset_mm: np.ndarray | None = None,
):
    """使用锁存的空板单应矩阵直接定位（支持高度视差补偿、胶带圈与舵机二维码），同时监测角码偏移。"""
    board = plane.get("board", "v1")
    spec = BOARDS[board]
    tags = board_tags(board)
    scale = np.asarray(plane["print_scale_xy"], dtype=np.float64)
    H = np.asarray(plane["pixel_to_paper"], dtype=np.float64)
    intrinsics = intrinsics_override if intrinsics_override is not None else plane.get("intrinsics")
    proc = undistort_frame(img, intrinsics)

    wanted = detect_board_tags(proc, tags)
    visible_ids = sorted({k for k, _ in wanted})
    ref_corners = plane.get("reference_tag_corners", {})
    counts: dict[int, int] = {}
    for k, _ in wanted:
        counts[k] = counts.get(k, 0) + 1

    displacements = []
    for k, corners_uv in wanted:
        if counts[k] != 1 or str(k) not in ref_corners:
            continue
        ref_uv = np.asarray(ref_corners[str(k)], dtype=np.float64)
        det_xy = project(H, corners_uv)
        ref_xy = project(H, ref_uv)
        displacements.extend(np.linalg.norm(det_xy - ref_xy, axis=1).tolist())

    drift_mm = round(float(np.mean(displacements)), 2) if displacements else None
    drift_warning = bool(drift_mm > 2.5) if drift_mm is not None else None

    pose = solve_plane_pose(plane, intrinsics_override=intrinsics_override)
    block_z_eff_mm = round(float(block_height_mm) * 0.833, 1)
    ring_z_eff_mm = round(float(ring_height_mm) * 0.80, 1)
    hints = color_hints(
        proc,
        H,
        scale,
        spec["color_bounds"],
        x_range=(-140.0, 160.0),
        # 高处色块投影到桌面平面时会向边缘偏移，真实位置仍用双目三角化。
        y_range=(-110.0, 140.0),
        pose=pose,
        block_z_eff_mm=block_z_eff_mm,
    )
    tape_ring = detect_tape_ring(proc, H, pose=pose, ring_z_eff_mm=ring_z_eff_mm)

    servo_tag_info = None
    if servo_tag_id > 0 and pose is not None:
        raw_uv = detect_servo_tag_2d(img, servo_tag_id)
        if raw_uv is not None:
            st_uv = rectify_tag_corners(raw_uv, intrinsics)
            st_pose = solve_servo_tag_monocular(st_uv, pose, tag_size_mm=servo_tag_mm)
            if st_pose is not None:
                servo_tag_info = {
                    "id": int(servo_tag_id),
                    "method": st_pose["method"],
                    "xyz_mm": st_pose["center_xyz_mm"].round(2).tolist(),
                    "R_desk_tag": st_pose["R_desk_tag"].round(5).tolist(),
                    "reproj_px": round(st_pose["reproj_px"], 3),
                    "corners_uv": st_uv.round(2).tolist(),
                    "raw_corners_uv": raw_uv.round(2).tolist(),
                }
                if tcp_offset_mm is not None:
                    tcp = compute_tcp_from_tag(st_pose, tcp_offset_mm)
                    servo_tag_info["tcp_xyz_mm"] = tcp.round(2).tolist()

    targets: dict = {}
    for color in ("red", "green", "blue"):
        if color in hints:
            targets[f"{color}_block"] = hints[color]["plane_mm"]
    if tape_ring is not None:
        targets["tape_ring"] = tape_ring["plane_mm"]
    targets["unit"] = "mm"

    result = {
        "valid": True,
        "mode": "locked_plane",
        "board": board,
        "ids": visible_ids,
        "visible_ids": visible_ids,
        "drift_mm": drift_mm,
        "drift_warning": drift_warning,
        "undistorted": intrinsics is not None,
        "camera_pose_mm": (
            {"cam_pos_mm": pose["cam_pos_mm"].round(1).tolist(), "pnp_rms_px": round(pose["pnp_rms_px"], 2)}
            if pose is not None
            else None
        ),
        "print_scale_xy": scale.tolist(),
        "board_size_mm": plane["board_size_mm"],
        "height_assumed_uniform": plane.get("board_height_mm") is None,
        "frame": "paper z=0 mm, +X right, +Y up",
        "pixel_to_paper": H.tolist(),
        "approximate_color_projections": hints,
        "tape_ring": tape_ring,
        "servo_tag": servo_tag_info,
        "targets": targets,
        "note": (
            "Height-compensated desktop coordinates (Z_eff via PnP). Not robot-base coordinates."
            if pose is not None
            else "Locked empty-board plane projection. Not robot-base coordinates."
        ),
    }
    if pixel is not None:
        x, y = project(H, [pixel])[0]
        inside = abs(x) <= (spec["board_w"] / 2.0) * scale[0] and abs(y) <= (spec["board_h"] / 2.0) * scale[1]
        result["picked_mm"] = [round(float(x), 2), round(float(y), 2)] if inside else None
    if do_audit_crosses:
        result["cross_audit"] = audit_crosses(proc, H, scale)
    return result, H, proc, scale


def build_locked_plane_from_samples(
    tag_samples: dict[int, list[np.ndarray]],
    frames_averaged: int,
    *,
    board: str,
    ruler_mm: float,
    board_height_mm: float | None,
    intrinsics: dict | None,
) -> tuple[dict, dict, np.ndarray]:
    spec = BOARDS[board]
    tags = board_tags(board)
    scale = print_scale(ruler_mm, board_height_mm, board=board)
    averaged = sorted(
        [(k, np.mean(np.stack(corners_list, axis=0), axis=0)) for k, corners_list in tag_samples.items()],
        key=lambda item: item[0],
    )
    result, H = fit_homography_from_tags(averaged, tags, scale, spec, board, board_height_mm)
    if H is None:
        raise RuntimeError(f"Failed to lock plane: {result.get('reason')}")
    plane_doc = {
        "version": 1,
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "board": board,
        "ruler_mm": float(ruler_mm),
        "board_height_mm": float(board_height_mm) if board_height_mm is not None else None,
        "print_scale_xy": scale.tolist(),
        "board_size_mm": result["board_size_mm"],
        "frames_averaged": int(frames_averaged),
        "ids": result["ids"],
        "fit_rms_mm": result["fit_rms_mm"],
        "max_corner_error_mm": result["max_corner_error_mm"],
        "pixel_to_paper": H.tolist(),
        "reference_tag_corners": {str(k): pts.round(3).tolist() for k, pts in averaged},
        "intrinsics": intrinsics,
    }
    result["valid"] = True
    result["mode"] = "saved_plane"
    result["frames_averaged"] = int(frames_averaged)
    result["undistorted"] = intrinsics is not None
    result["pixel_to_paper"] = H.tolist()
    return plane_doc, result, H


def draw_preview(
    proc: np.ndarray,
    r: dict,
    H: np.ndarray | None,
    scale: np.ndarray,
    pointer: list[float],
) -> np.ndarray:
    preview = proc.copy()
    mode = r.get("mode", "live_tags")
    if mode == "locked_plane":
        vis = r.get("visible_ids", [])
        drift = r.get("drift_mm")
        if r.get("drift_warning"):
            color = (60, 120, 255)
            msg = f"LOCKED | DRIFT WARN {drift:.2f} mm | vis {vis}"
        else:
            color = (60, 235, 145)
            drift_txt = f"{drift:.2f} mm" if drift is not None else "n/a"
            msg = f"LOCKED | vis {vis} | drift {drift_txt}"
    elif H is not None:
        color = (60, 235, 145)
        msg = f"{len(r['ids'])}/6 tags  RMS {r['fit_rms_mm']:.2f} mm"
    else:
        color = (70, 125, 255)
        msg = "NO FIX | IDs: " + str(r["ids"])

    if H is not None:
        inv = np.linalg.inv(H)
        for n in range(9):
            xy = scale * [(n % 3 - 1) * 45, (1 - n // 3) * 40]
            pt = tuple(project(inv, [xy])[0].round().astype(int))
            cv.drawMarker(preview, pt, (170, 75, 0), cv.MARKER_CROSS, 9, 1)
        if pointer:
            pt = tuple(map(int, pointer))
            cv.drawMarker(preview, pt, (0, 165, 255), cv.MARKER_CROSS, 15, 2)
            msg += "   " + str(r.get("picked_mm") or "outside") + " mm"
        for name, item in r.get("approximate_color_projections", {}).items():
            u, v = map(int, item["pixel"])
            cv.circle(preview, (u, v), 4, (255, 255, 255), 1)
            label = name[0].upper() + "~" + str(item["plane_mm"])
            cv.putText(preview, label, (max(0, u - 122), v + 4), cv.FONT_HERSHEY_SIMPLEX,
                       .38, (10, 10, 10), 2, cv.LINE_AA)
            cv.putText(preview, label, (max(0, u - 122), v + 4), cv.FONT_HERSHEY_SIMPLEX,
                       .38, (255, 255, 255), 1, cv.LINE_AA)
        tape = r.get("tape_ring")
        if tape is not None:
            u, v = map(int, tape["pixel"])
            cv.drawMarker(preview, (u, v), (0, 215, 255), cv.MARKER_CROSS, 12, 2)
            label = "T~" + str(tape["plane_mm"])
            cv.putText(preview, label, (max(0, u - 55), max(38, v - 10)), cv.FONT_HERSHEY_SIMPLEX,
                       .38, (10, 10, 10), 2, cv.LINE_AA)
            cv.putText(preview, label, (max(0, u - 55), max(38, v - 10)), cv.FONT_HERSHEY_SIMPLEX,
                       .38, (0, 215, 255), 1, cv.LINE_AA)

    cv.rectangle(preview, (0, 0), (preview.shape[1], 25), (30, 33, 30), -1)
    cv.putText(preview, msg, (8, 18), cv.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv.LINE_AA)
    return preview


def _fuse_object(
    item_w: dict | None,
    item_a: dict | None,
    pose_w: dict,
    pose_a: dict,
    max_z_mm: float,
) -> dict | None:
    if item_w is not None and item_a is not None:
        uw, vw = item_w["pixel"]
        ua, va = item_a["pixel"]
        mid, gap = triangulate_rays(uw, vw, pose_w, ua, va, pose_a)
        xy_w = item_w["plane_mm"]
        xy_a = item_a["plane_mm"]
        cross_diff = float(np.linalg.norm(np.asarray(xy_w) - np.asarray(xy_a)))
        if gap <= 6.0 and 0.0 <= float(mid[2]) <= max_z_mm:
            method = "stereo_3d"
            xy_mm = [round(float(mid[0]), 1), round(float(mid[1]), 1)]
            xyz_mm = [round(float(mid[0]), 1), round(float(mid[1]), 1), round(float(mid[2]), 1)]
        else:
            method = "world_monocular_z"
            xy_mm = list(xy_w)
            xyz_mm = [xy_w[0], xy_w[1], item_w.get("z_eff_mm")]
        return {
            "method": method,
            "xy_mm": xy_mm,
            "xyz_mm": xyz_mm,
            "ray_gap_mm": round(gap, 2),
            "world_xy_mm": xy_w,
            "aux_xy_mm": xy_a,
            "cross_camera_diff_mm": round(cross_diff, 2),
        }
    if item_w is not None:
        xy_w = item_w["plane_mm"]
        return {
            "method": "world_monocular_z",
            "xy_mm": list(xy_w),
            "xyz_mm": [xy_w[0], xy_w[1], item_w.get("z_eff_mm")],
            "ray_gap_mm": None,
            "world_xy_mm": xy_w,
            "aux_xy_mm": None,
            "cross_camera_diff_mm": None,
        }
    if item_a is not None:
        xy_a = item_a["plane_mm"]
        return {
            "method": "aux_monocular_z",
            "xy_mm": list(xy_a),
            "xyz_mm": [xy_a[0], xy_a[1], item_a.get("z_eff_mm")],
            "ray_gap_mm": None,
            "world_xy_mm": None,
            "aux_xy_mm": xy_a,
            "cross_camera_diff_mm": None,
        }
    return None


def _draw_dual_debug(
    proc: np.ndarray,
    cam_name: str,
    cam_res: dict,
    fused_objects: dict,
    fused_servo_tag: dict | None = None,
) -> np.ndarray:
    vis = proc.copy()
    colors_bgr = {
        "red_block": (70, 80, 255),
        "green_block": (80, 235, 90),
        "blue_block": (255, 165, 70),
        "tape_ring": (0, 215, 255),
    }
    hints = cam_res.get("approximate_color_projections", {})
    pts_map = {
        "red_block": hints.get("red"),
        "green_block": hints.get("green"),
        "blue_block": hints.get("blue"),
        "tape_ring": cam_res.get("tape_ring"),
    }
    for key, item in pts_map.items():
        if item is None:
            continue
        u, v = map(int, item["pixel"])
        col = colors_bgr[key]
        cv.circle(vis, (u, v), 5, col, 2)
        cv.drawMarker(vis, (u, v), (255, 255, 255), cv.MARKER_CROSS, 9, 1)
        fobj = fused_objects.get(key)
        tag = key.split("_")[0].upper()
        if fobj is not None:
            xyz = fobj["xyz_mm"]
            lbl = f"{tag} [{xyz[0]:.1f}, {xyz[1]:.1f}, Z={xyz[2]:.1f}]"
        else:
            lbl = f"{tag} {item['plane_mm']}"
        tx = max(6, min(vis.shape[1] - 210, u - 90))
        ty = max(38, v - 10)
        cv.putText(vis, lbl, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.42, (10, 10, 10), 2, cv.LINE_AA)
        cv.putText(vis, lbl, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv.LINE_AA)

    st_cam = cam_res.get("servo_tag")
    if st_cam is not None and st_cam.get("corners_uv"):
        pts_uv = np.asarray(st_cam["corners_uv"], dtype=np.int32)
        cv.polylines(vis, [pts_uv], True, (255, 110, 255), 2)
        cx, cy = pts_uv.mean(axis=0).astype(int)
        st_xyz = fused_servo_tag["xyz_mm"] if fused_servo_tag is not None else st_cam["xyz_mm"]
        lbl = f"SERVO{st_cam['id']} [{st_xyz[0]:.1f}, {st_xyz[1]:.1f}, Z={st_xyz[2]:.1f}]"
        tx = max(6, min(vis.shape[1] - 230, cx - 95))
        ty = max(38, cy - 12)
        cv.putText(vis, lbl, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.42, (10, 10, 10), 2, cv.LINE_AA)
        cv.putText(vis, lbl, (tx, ty), cv.FONT_HERSHEY_SIMPLEX, 0.42, (255, 110, 255), 1, cv.LINE_AA)

    vis_ids = cam_res.get("visible_ids", [])
    drift = cam_res.get("drift_mm")
    drift_txt = f"{drift:.2f}mm" if drift is not None else "n/a"
    hdr = f"{cam_name.upper()} DUAL STEREO | vis={vis_ids} | drift={drift_txt}"
    cv.rectangle(vis, (0, 0), (vis.shape[1], 25), (30, 33, 30), -1)
    cv.putText(vis, hdr, (8, 18), cv.FONT_HERSHEY_SIMPLEX, 0.5, (100, 240, 160), 1, cv.LINE_AA)
    return vis


def run_dual_planes(
    world_plane_path: Path,
    aux_plane_path: Path,
    *,
    block_height_mm: float = 30.0,
    ring_height_mm: float = 50.0,
    servo_tag_id: int = 46,
    servo_tag_mm: float = SERVO_TAG_MM,
    tcp_offset_mm: np.ndarray | None = None,
    save_debug_dir: Path | None = None,
) -> dict:
    """顺序抓取双世界相机，完成单目 PnP 高度补偿、双目空间射线三维三角测量融合及舵机码位姿估计。"""
    plane_w = json.loads(Path(world_plane_path).read_text(encoding="utf-8"))
    plane_a = json.loads(Path(aux_plane_path).read_text(encoding="utf-8"))
    pose_w = solve_plane_pose(plane_w)
    pose_a = solve_plane_pose(plane_a)
    if pose_w is None or pose_a is None:
        raise RuntimeError("Both world and aux plane files must contain intrinsics and >= 4 reference tags.")

    cap_w, idx_w = open_camera("world")
    try:
        ok, frame_w = cap_w.read()
        if not ok or frame_w is None or frame_w.shape[:2] != (480, 640):
            raise RuntimeError("Missing frame or unexpected resolution from world camera")
    finally:
        cap_w.release()

    cap_a, idx_a = open_camera("aux")
    try:
        ok, frame_a = cap_a.read()
        if not ok or frame_a is None or frame_a.shape[:2] != (480, 640):
            raise RuntimeError("Missing frame or unexpected resolution from aux camera")
    finally:
        cap_a.release()

    rw, _, proc_w, _ = locate_from_plane(
        frame_w,
        plane_w,
        block_height_mm=block_height_mm,
        ring_height_mm=ring_height_mm,
        servo_tag_id=servo_tag_id,
        servo_tag_mm=servo_tag_mm,
        tcp_offset_mm=tcp_offset_mm,
    )
    ra, _, proc_a, _ = locate_from_plane(
        frame_a,
        plane_a,
        block_height_mm=block_height_mm,
        ring_height_mm=ring_height_mm,
        servo_tag_id=servo_tag_id,
        servo_tag_mm=servo_tag_mm,
        tcp_offset_mm=tcp_offset_mm,
    )

    objects: dict = {}
    targets: dict = {}
    for color in ("red", "green", "blue"):
        key = f"{color}_block"
        fused = _fuse_object(
            rw["approximate_color_projections"].get(color),
            ra["approximate_color_projections"].get(color),
            pose_w,
            pose_a,
            max_z_mm=float(block_height_mm) + 8.0,
        )
        if fused is not None:
            objects[key] = fused
            targets[key] = fused["xy_mm"]

    fused_ring = _fuse_object(
        rw.get("tape_ring"),
        ra.get("tape_ring"),
        pose_w,
        pose_a,
        max_z_mm=float(ring_height_mm) + 10.0,
    )
    if fused_ring is not None:
        objects["tape_ring"] = fused_ring
        targets["tape_ring"] = fused_ring["xy_mm"]
    targets["unit"] = "mm"

    fused_servo_tag = None
    stw = rw.get("servo_tag")
    sta = ra.get("servo_tag")
    if servo_tag_id > 0:
        if stw is not None and sta is not None:
            st_pose = solve_servo_tag_stereo(
                np.asarray(stw["corners_uv"], dtype=np.float64),
                pose_w,
                np.asarray(sta["corners_uv"], dtype=np.float64),
                pose_a,
                tag_size_mm=servo_tag_mm,
            )
            if st_pose is not None:
                fused_servo_tag = {
                    "id": int(servo_tag_id),
                    "method": st_pose["method"],
                    "xyz_mm": st_pose["center_xyz_mm"].round(2).tolist(),
                    "R_desk_tag": st_pose["R_desk_tag"].round(5).tolist(),
                    "ray_gap_mm": round(st_pose["ray_gap_mm"], 2),
                    "measured_size_mm": round(st_pose["measured_size_mm"], 2),
                }
        if fused_servo_tag is None and stw is not None:
            fused_servo_tag = {
                "id": int(servo_tag_id),
                "method": f"world_{stw['method']}",
                "xyz_mm": stw["xyz_mm"],
                "R_desk_tag": stw["R_desk_tag"],
                "reproj_px": stw["reproj_px"],
            }
        elif fused_servo_tag is None and sta is not None:
            fused_servo_tag = {
                "id": int(servo_tag_id),
                "method": f"aux_{sta['method']}",
                "xyz_mm": sta["xyz_mm"],
                "R_desk_tag": sta["R_desk_tag"],
                "reproj_px": sta["reproj_px"],
            }
        if fused_servo_tag is not None and tcp_offset_mm is not None:
            tcp = compute_tcp_from_tag(
                {
                    "center_xyz_mm": np.asarray(fused_servo_tag["xyz_mm"], dtype=np.float64),
                    "R_desk_tag": np.asarray(fused_servo_tag["R_desk_tag"], dtype=np.float64),
                },
                tcp_offset_mm,
            )
            fused_servo_tag["tcp_xyz_mm"] = tcp.round(2).tolist()

    if save_debug_dir is not None:
        save_debug_dir = Path(save_debug_dir)
        save_debug_dir.mkdir(parents=True, exist_ok=True)
        cv.imencode(".png", _draw_dual_debug(proc_w, "world", rw, objects, fused_servo_tag))[1].tofile(
            str(save_debug_dir / "dual_world.png")
        )
        cv.imencode(".png", _draw_dual_debug(proc_a, "aux", ra, objects, fused_servo_tag))[1].tofile(
            str(save_debug_dir / "dual_aux.png")
        )

    return {
        "valid": True,
        "mode": "dual_stereo",
        "block_height_mm": float(block_height_mm),
        "ring_height_mm": float(ring_height_mm),
        "targets": targets,
        "objects": objects,
        "servo_tag": fused_servo_tag,
        "cameras": {
            "world": {
                "index": idx_w,
                "visible_ids": rw["visible_ids"],
                "drift_mm": rw["drift_mm"],
                "drift_warning": rw["drift_warning"],
                "camera_pose_mm": rw["camera_pose_mm"],
            },
            "aux": {
                "index": idx_a,
                "visible_ids": ra["visible_ids"],
                "drift_mm": ra["drift_mm"],
                "drift_warning": ra["drift_warning"],
                "camera_pose_mm": ra["camera_pose_mm"],
            },
        },
        "note": "Desktop paper coordinates (Z=0 mm plane, +X right, +Y up). Not robot-base coordinates.",
    }


def run_tk_view(
    *,
    cap,
    static_frame: np.ndarray | None,
    args,
    intrinsics: dict | None,
    plane_data: dict | None,
    pointer: list[float],
    tcp_offset_mm: np.ndarray | None = None,
) -> int:
    """Headless-safe Tkinter 实时/静态预览窗口（左键点选测纸面坐标，Q/Esc 退出）。"""
    root = tk.Tk()
    root.title("SO-101 | Paper XY (mm) | Click to probe | Esc/Q to close")
    root.resizable(False, False)
    label = tk.Label(root, bd=0)
    label.pack()

    state = {"closed": False}

    def close(_event=None):
        if not state["closed"]:
            state["closed"] = True
            root.quit()
            root.destroy()

    def on_click(event):
        pointer[:] = [float(event.x), float(event.y)]

    label.bind("<Button-1>", on_click)
    root.bind("<Escape>", close)
    root.bind("q", close)
    root.bind("Q", close)
    root.protocol("WM_DELETE_WINDOW", close)

    def update_tick():
        if state["closed"]:
            return
        try:
            if cap is not None:
                ok, frame = cap.read()
                if not ok or frame is None or frame.shape[:2] != (480, 640):
                    raise RuntimeError("Missing frame or unexpected resolution")
            else:
                frame = static_frame

            if plane_data is not None:
                r, H, proc, scale = locate_from_plane(
                    frame,
                    plane_data,
                    pointer or None,
                    intrinsics_override=intrinsics,
                    block_height_mm=args.block_height_mm,
                    ring_height_mm=args.ring_height_mm,
                    servo_tag_id=args.servo_tag_id,
                    servo_tag_mm=args.servo_tag_mm,
                    tcp_offset_mm=tcp_offset_mm,
                )
            else:
                scale = print_scale(args.ruler_mm, args.board_height_mm, board=args.board)
                r, H, proc = locate(
                    frame,
                    pointer or None,
                    ruler_mm=args.ruler_mm,
                    board_height_mm=args.board_height_mm,
                    board=args.board,
                    intrinsics=intrinsics,
                )
            vis = draw_preview(proc, r, H, scale, pointer)
            rgb = cv.cvtColor(vis, cv.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            label.configure(image=photo)
            label.image = photo  # keep strong reference to prevent GC clearing frame
        except Exception as ex:
            print(f"SO-101: {ex}", file=sys.stderr)
            close()
            return
        if not state["closed"]:
            root.after(30, update_tick)

    root.after(10, update_tick)
    root.mainloop()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path, help="本地图片")
    src.add_argument("--camera", choices=tuple(VID_PID), help="主相机 world，辅助相机 aux")
    src.add_argument(
        "--dual-planes",
        nargs=2,
        type=Path,
        metavar=("WORLD_PLANE", "AUX_PLANE"),
        help="顺序读取双世界相机锁存平面，进行高度补偿与双目三角融合",
    )
    parser.add_argument("--board", choices=tuple(BOARDS), default="v1", help="定位板版本：v1 (SO101-A4) 或 v2 (SO101-A4-v2)")
    parser.add_argument("--view", action="store_true", help="打开预览窗口，左键点选纸面坐标，Q 或 Esc 退出")
    parser.add_argument("--pixel", type=float, nargs=2, metavar=("U", "V"), help="读取指定像素的纸面坐标")
    parser.add_argument("--ruler-mm", type=float, default=100.0, help="纸上 100 mm 标尺的实测长度，默认 100")
    parser.add_argument("--board-height-mm", type=float, help="虚线框实测总高，省略时假定纵横等比")
    parser.add_argument("--intrinsics", type=Path, help="相机内参 JSON（启用去畸变）")
    parser.add_argument("--save-plane", type=Path, help="采集并锁存空板单应矩阵到 JSON")
    parser.add_argument("--frames", type=int, default=30, help="--save-plane 在相机模式下平均的有效帧数，默认 30")
    parser.add_argument("--min-save-tags", type=int, default=6, help="--save-plane 要求的最少可见码数，默认 6")
    parser.add_argument("--plane", type=Path, help="加载已保存的空板单应矩阵 JSON（遮挡码时也能定位）")
    parser.add_argument("--block-height-mm", type=float, default=30.0, help="色块物理高度（mm），默认 30")
    parser.add_argument("--ring-height-mm", type=float, default=50.0, help="胶带圈物理高度（mm），默认 50")
    parser.add_argument("--servo-tag-id", type=int, default=46, help="机械臂舵机 ArUco 标记 ID，设为 0 关闭，默认 46")
    parser.add_argument("--servo-tag-mm", type=float, default=SERVO_TAG_MM, help="舵机码黑框边长（mm），默认 %(default)g")
    parser.add_argument("--tcp-offset", type=Path, help="已标定的舵机码到夹头中心偏置 JSON")
    parser.add_argument("--save-debug-dir", type=Path, help="--dual-planes 模式下保存双相机叠加诊断图目录")
    parser.add_argument("--audit-crosses", action="store_true", help="实测并输出 9 个参考十字的毫米误差")
    args = parser.parse_args()

    tcp_offset_mm = None
    if args.tcp_offset:
        offset_doc = json.loads(args.tcp_offset.read_text(encoding="utf-8"))
        tcp_offset_mm = np.asarray(offset_doc["offset_in_tag_mm"], dtype=np.float64)

    if args.dual_planes:
        res = run_dual_planes(
            args.dual_planes[0],
            args.dual_planes[1],
            block_height_mm=args.block_height_mm,
            ring_height_mm=args.ring_height_mm,
            servo_tag_id=args.servo_tag_id,
            servo_tag_mm=args.servo_tag_mm,
            tcp_offset_mm=tcp_offset_mm,
            save_debug_dir=args.save_debug_dir,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
        return 0

    if args.save_plane and args.plane:
        raise ValueError("Use either --save-plane or --plane, not both.")
    if args.frames < 1:
        raise ValueError("--frames must be >= 1")
    if not (4 <= args.min_save_tags <= 6):
        raise ValueError("--min-save-tags must be between 4 and 6")

    intrinsics = load_intrinsics(args.intrinsics) if args.intrinsics else None
    plane_data = json.loads(args.plane.read_text(encoding="utf-8")) if args.plane else None
    pointer = list(args.pixel or [])
    cap = None
    index = None
    static_frame = None

    try:
        if args.image:
            static_frame = cv.imdecode(np.fromfile(args.image, np.uint8), cv.IMREAD_COLOR)
            if static_frame is None:
                raise ValueError("Cannot decode input image")
        else:
            cap, index = open_camera(args.camera)

        if args.save_plane:
            tags = board_tags(args.board)
            spec = BOARDS[args.board]
            scale = print_scale(args.ruler_mm, args.board_height_mm, board=args.board)
            tag_samples: dict[int, list[np.ndarray]] = {}
            last_proc = None

            if static_frame is not None:
                proc = undistort_frame(static_frame, intrinsics)
                wanted = detect_board_tags(proc, tags)
                if len(wanted) < args.min_save_tags or len({k for k, _ in wanted}) != len(wanted):
                    raise RuntimeError(
                        f"Need at least {args.min_save_tags} unique tags to save plane, got {[k for k, _ in wanted]}"
                    )
                for k, c in wanted:
                    tag_samples.setdefault(k, []).append(c)
                frames_used = 1
                last_proc = proc
            else:
                collected = 0
                t_start = time.monotonic()
                while collected < args.frames:
                    if time.monotonic() - t_start > 15.0:
                        raise RuntimeError(
                            f"Timed out after 15s waiting for {args.frames} frames with >= {args.min_save_tags} tags "
                            f"(collected {collected}/{args.frames})"
                        )
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.shape[:2] != (480, 640):
                        raise RuntimeError("Missing frame or unexpected resolution")
                    proc = undistort_frame(frame, intrinsics)
                    wanted = detect_board_tags(proc, tags)
                    seen = [k for k, _ in wanted]
                    if len(set(seen)) != len(seen) or len(seen) < args.min_save_tags:
                        continue
                    _, H_chk = fit_homography_from_tags(wanted, tags, scale, spec, args.board, args.board_height_mm)
                    if H_chk is None:
                        continue
                    for k, c in wanted:
                        tag_samples.setdefault(k, []).append(c)
                    collected += 1
                    last_proc = proc
                frames_used = collected

            plane_doc, r, H = build_locked_plane_from_samples(
                tag_samples,
                frames_used,
                board=args.board,
                ruler_mm=args.ruler_mm,
                board_height_mm=args.board_height_mm,
                intrinsics=intrinsics,
            )
            r["saved_plane"] = str(args.save_plane)
            if args.camera:
                plane_doc["camera"] = args.camera
                r.update(camera=args.camera, index=index)
            if last_proc is not None:
                r["approximate_color_projections"] = color_hints(last_proc, H, scale, spec["color_bounds"])
                if args.audit_crosses:
                    r["cross_audit"] = audit_crosses(last_proc, H, scale)
            args.save_plane.parent.mkdir(parents=True, exist_ok=True)
            args.save_plane.write_text(json.dumps(plane_doc, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(r, indent=2, ensure_ascii=False, allow_nan=False))
            return 0

        if args.view:
            return run_tk_view(
                cap=cap,
                static_frame=static_frame,
                args=args,
                intrinsics=intrinsics,
                plane_data=plane_data,
                pointer=pointer,
                tcp_offset_mm=tcp_offset_mm,
            )

        if cap is not None:
            ok, frame = cap.read()
            if not ok or frame is None or frame.shape[:2] != (480, 640):
                raise RuntimeError("Missing frame or unexpected resolution")
        else:
            frame = static_frame

        if plane_data is not None:
            r, H, _, _ = locate_from_plane(
                frame,
                plane_data,
                pointer or None,
                intrinsics_override=intrinsics,
                do_audit_crosses=args.audit_crosses,
                block_height_mm=args.block_height_mm,
                ring_height_mm=args.ring_height_mm,
                servo_tag_id=args.servo_tag_id,
                servo_tag_mm=args.servo_tag_mm,
                tcp_offset_mm=tcp_offset_mm,
            )
        else:
            r, H, _ = locate(
                frame,
                pointer or None,
                ruler_mm=args.ruler_mm,
                board_height_mm=args.board_height_mm,
                board=args.board,
                intrinsics=intrinsics,
                do_audit_crosses=args.audit_crosses,
            )
        if cap is not None:
            r.update(camera=args.camera, index=index)
        print(json.dumps(r, indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if r["valid"] else 2
    finally:
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, cv.error, np.linalg.LinAlgError) as ex:
        print(f"SO-101: {ex}", file=sys.stderr)
        sys.exit(1)
