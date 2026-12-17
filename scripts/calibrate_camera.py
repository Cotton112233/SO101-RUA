"""SO-101 | ChArUco 相机内参与畸变标定工具（Tkinter 实时界面 + 离线目录模式 + 自检）。

不访问机械臂串口和电机，仅读取单台相机画面或本地标定图目录。
  python calibrate_camera.py --camera world --board v2
  python calibrate_camera.py --camera aux --board v2 --out ../calibration/aux_intrinsics.json
  python calibrate_camera.py --images ../calibration/charuco_captures --board v1 --out ../calibration/world_intrinsics.json
  python calibrate_camera.py --self-test
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk, messagebox

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

LOCAL_DIR = Path(__file__).resolve().parent
if str(LOCAL_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_DIR))

from locate import VID_PID, open_camera  # noqa: E402

CHARUCO_BOARDS = {
    "v1": {"cols": 7, "rows": 9, "square_mm": 26.0, "marker_mm": 18.0, "default_scale": (0.96, 0.965)},
    "v2": {"cols": 7, "rows": 9, "square_mm": 24.0, "marker_mm": 17.0, "default_scale": (1.0, 1.0)},
    "small": {"cols": 9, "rows": 7, "square_mm": 10.0, "marker_mm": 7.0, "default_scale": (1.0, 1.0)},
}

CAL = LOCAL_DIR.parent / "calibration"


def save_results(files, retire=()):
    """Stage related results together. Keep superseded files outside the active paths."""
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    moved, written, stage = {}, [], {}
    try:
        for path, data in files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            stage[path] = path.with_suffix(f".{stamp}.tmp")
            stage[path].write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        for path in dict.fromkeys([*files, *retire]):
            if path.exists():
                backup = path.parent / "history" / stamp / path.name
                backup.parent.mkdir(parents=True, exist_ok=True)
                path.replace(backup)
                moved[path] = backup
        for path, tmp in stage.items():
            tmp.replace(path)
            written.append(path)
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        for path, backup in moved.items():
            backup.replace(path)
        raise
    finally:
        for tmp in stage.values():
            tmp.unlink(missing_ok=True)


def save_intrinsics(path, result):
    K = np.asarray(result["camera_matrix"])
    if not np.isfinite(K).all() or min(K[0,0], K[1,1]) <= 0:
        raise ValueError("内参无效，请补拍不同倾角的照片")
    retire = []
    if path.resolve() in [(CAL / f"{role}_intrinsics.json").resolve() for role in ("world", "aux")]:
        retire = [CAL / name for name in ("stereo.json", "world_plane.json", "aux_plane.json")]
    save_results({path: result}, retire)

ARUCO_DICT = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)


def make_charuco_board(board_ver: str) -> tuple[cv.aruco.CharucoBoard, cv.aruco.CharucoDetector, dict]:
    if board_ver not in CHARUCO_BOARDS:
        raise ValueError(f"Unknown ChArUco board version: {board_ver}")
    spec = CHARUCO_BOARDS[board_ver]
    board = cv.aruco.CharucoBoard(
        (spec["cols"], spec["rows"]),
        spec["square_mm"],
        spec["marker_mm"],
        ARUCO_DICT,
    )
    detector = cv.aruco.CharucoDetector(board)
    return board, detector, spec


def detect_charuco(gray: np.ndarray, detector: cv.aruco.CharucoDetector):
    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)
    if charuco_ids is None or charuco_corners is None or len(charuco_ids) == 0:
        return None, None, marker_corners, marker_ids
    return charuco_corners.reshape(-1, 2), charuco_ids.ravel().astype(int), marker_corners, marker_ids


def frame_sharpness(gray: np.ndarray) -> float:
    return float(cv.Laplacian(gray, cv.CV_64F).var())


def corner_map_and_bbox(corners: np.ndarray, ids: np.ndarray) -> tuple[dict[int, np.ndarray], tuple[float, float, float, float]]:
    cmap = {int(k): pt.astype(np.float64) for k, pt in zip(ids, corners)}
    pts = corners.astype(np.float64)
    w = float(pts[:, 0].max() - pts[:, 0].min())
    h = float(pts[:, 1].max() - pts[:, 1].min())
    cx = float(pts[:, 0].mean())
    cy = float(pts[:, 1].mean())
    return cmap, (w, h, cx, cy)


def pose_is_novel(
    cur_corners: np.ndarray,
    cur_ids: np.ndarray,
    samples: list[dict],
    min_shift_px: float = 24.0,
    min_scale_change: float = 0.08,
) -> bool:
    if not samples:
        return True
    cur_map, (cw, ch, ccx, ccy) = corner_map_and_bbox(cur_corners, cur_ids)
    for s in samples:
        prev_map = s["corner_map"]
        pw, ph, pcx, pcy = s["bbox"]
        common = [k for k in cur_map if k in prev_map]
        if len(common) >= 6:
            diffs = np.array([cur_map[k] - prev_map[k] for k in common], dtype=np.float64)
            rms_shift = float(np.sqrt(np.mean(np.sum(diffs ** 2, axis=1))))
        else:
            rms_shift = float(np.hypot(ccx - pcx, ccy - pcy))
        dw = abs(cw - pw) / max(pw, 1.0)
        dh = abs(ch - ph) / max(ph, 1.0)
        if rms_shift < min_shift_px and max(dw, dh) < min_scale_change:
            return False
    return True


def _fit_calibrate(obj_list, img_list, image_size: tuple[int, int], flags: int):
    rms, K, dist, rvecs, tvecs = cv.calibrateCamera(
        obj_list, img_list, image_size, None, None, flags=flags
    )
    per_frame = []
    for obj, img_p, rv, tv in zip(obj_list, img_list, rvecs, tvecs):
        proj, _ = cv.projectPoints(obj, rv, tv, K, dist)
        err = np.linalg.norm(proj.reshape(-1, 2) - img_p.reshape(-1, 2), axis=1)
        per_frame.append(float(np.sqrt(np.mean(err ** 2))))
    return float(rms), K, dist, per_frame


def solve_intrinsics(
    samples: list[dict],
    board_ver: str,
    scale_x: float,
    scale_y: float,
    image_size: tuple[int, int],
    camera_name: str = "world",
) -> dict:
    """从采集到的 ChArUco 样本解算相机内参与畸变，并做一次异常帧剔除复算。"""
    if len(samples) < 8:
        raise ValueError(f"Need at least 8 calibration frames, got {len(samples)}")
    board, _, spec = make_charuco_board(board_ver)
    corners_3d = board.getChessboardCorners().astype(np.float32)
    corners_3d = corners_3d * np.array([scale_x, scale_y, 1.0], dtype=np.float32)

    kept_idx = list(range(len(samples)))

    def build_lists(indices):
        objs, imgs = [], []
        for idx in indices:
            s = samples[idx]
            cids = np.asarray(s["ids"], dtype=int).ravel()
            cpts = np.asarray(s["corners"], dtype=np.float32).reshape(-1, 1, 2)
            objs.append(corners_3d[cids].reshape(-1, 1, 3))
            imgs.append(cpts)
        return objs, imgs

    def fit_best(indices):
        obj_list, img_list = build_lists(indices)
        rms4, K4, d4, pf4 = _fit_calibrate(obj_list, img_list, image_size, cv.CALIB_FIX_K3)
        rms5, K5, d5, pf5 = _fit_calibrate(obj_list, img_list, image_size, 0)
        k3 = float(d5.ravel()[4]) if d5.size >= 5 else 0.0
        if rms5 < 0.90 * rms4 and abs(k3) < 0.5:
            return "5param_brown_conrady", rms5, K5, d5, pf5
        return "4param_fix_k3", rms4, K4, d4, pf4

    model, rms, K, dist, per_frame = fit_best(kept_idx)

    # Drop worst outlier frames > 1.5 px once if at least 12 frames remain.
    if any(e > 1.5 for e in per_frame) and len(kept_idx) > 12:
        ranked = sorted(zip(kept_idx, per_frame), key=lambda item: item[1], reverse=True)
        to_drop = set()
        for idx, err in ranked:
            if err > 1.5 and (len(kept_idx) - len(to_drop)) > 12:
                to_drop.add(idx)
        if to_drop:
            kept_idx = [idx for idx in kept_idx if idx not in to_drop]
            model, rms, K, dist, per_frame = fit_best(kept_idx)

    return {
        "version": 1,
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "camera": camera_name,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "board": board_ver,
        "square_mm": spec["square_mm"],
        "marker_mm": spec["marker_mm"],
        "scale_xy": [float(scale_x), float(scale_y)],
        "frames_used": len(kept_idx),
        "model": model,
        "reprojection_rms_px": round(float(rms), 4),
        "per_frame_rms_px": [round(float(x), 4) for x in per_frame],
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.reshape(1, -1).tolist(),
    }


def calibrate_from_images(
    images_dir: Path,
    board_ver: str,
    scale_x: float,
    scale_y: float,
    min_corners: int,
    out_path: Path,
    camera_name: str,
) -> dict:
    _, detector, _ = make_charuco_board(board_ver)
    paths = sorted([p for p in Path(images_dir).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")])
    if not paths:
        raise FileNotFoundError(f"No images found in {images_dir}")
    samples = []
    image_size = None
    for p in paths:
        img = cv.imdecode(np.fromfile(p, np.uint8), cv.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if image_size is None:
            image_size = (w, h)
        elif image_size != (w, h):
            raise ValueError(f"Mixed image sizes in {images_dir}: {image_size} vs {(w, h)}")
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        corners, ids, _, _ = detect_charuco(gray, detector)
        if ids is not None and len(ids) >= min_corners:
            cmap, bbox = corner_map_and_bbox(corners, ids)
            samples.append({"corners": corners, "ids": ids, "corner_map": cmap, "bbox": bbox, "path": str(p)})
    if image_size is None:
        raise RuntimeError("No readable images found.")
    result = solve_intrinsics(samples, board_ver, scale_x, scale_y, image_size, camera_name=camera_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_intrinsics(out_path, result)
    return result


def compute_fov_grid_counts(samples: list[dict], width: int = 640, height: int = 480) -> np.ndarray:
    grid = np.zeros((3, 3), dtype=int)
    for s in samples:
        pts = s["corners"]
        gx = np.clip((pts[:, 0] * 3.0 / width).astype(int), 0, 2)
        gy = np.clip((pts[:, 1] * 3.0 / height).astype(int), 0, 2)
        for r in range(3):
            for c in range(3):
                if np.sum((gx == c) & (gy == r)) >= 2:
                    grid[r, c] += 1
    return grid


def run_gui(args, scale_x: float, scale_y: float) -> int:
    _, detector, _ = make_charuco_board(args.board)
    cap, _ = open_camera(args.camera)
    save_dir: Path = args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    root = tk.Tk()
    root.title(f"SO-101 | ChArUco 镜头标定 ({args.camera}, {args.board})")
    root.resizable(False, False)
    page = {"v1": "旧版大板", "v2": "第 2 页大板", "small": "第 4 页腕部小板"}[args.board]
    ttk.Label(root, text=f"{args.camera}  ·  {page}    只让一张板入镜，变换位置、距离和倾角，停稳后自动采集。",
              padding=6).pack()

    video_label = tk.Label(root, bd=0)
    video_label.pack()

    ctrl = ttk.Frame(root, padding=6)
    ctrl.pack(fill="x")

    auto_var = tk.BooleanVar(value=True)
    undist_var = tk.BooleanVar(value=False)
    status_var = tk.StringVar(value="初始化相机画面...")

    ttk.Checkbutton(ctrl, text="自动采帧", variable=auto_var).pack(side="left", padx=4)
    btn_capture = ttk.Button(ctrl, text="手动采一帧 (Space)")
    btn_capture.pack(side="left", padx=4)
    btn_undo = ttk.Button(ctrl, text="删除上一帧 (Backspace)")
    btn_undo.pack(side="left", padx=4)
    btn_solve = ttk.Button(ctrl, text="计算并保存标定 (Enter)")
    btn_solve.pack(side="left", padx=4)
    chk_undist = ttk.Checkbutton(ctrl, text="去畸变对比预览", variable=undist_var, state="disabled")
    chk_undist.pack(side="left", padx=4)

    status_bar = ttk.Label(root, textvariable=status_var, padding=(8, 2, 8, 6))
    status_bar.pack(fill="x")

    state = {
        "closed": False,
        "samples": [],
        "saved_paths": [],
        "anchor_t": None,
        "anchor_map": None,
        "last_frame": None,
        "last_corners": None,
        "last_ids": None,
        "last_sharp": 0.0,
        "intrinsics": None,
        "flash_until": 0.0,
    }

    def close(_event=None):
        if state["samples"] and state["intrinsics"] is None and not messagebox.askyesno(
            "退出标定", "本批照片尚未解算，原图已保留。确定退出？", parent=root):
            return
        if not state["closed"]:
            state["closed"] = True
            root.quit()
            root.destroy()

    def capture_current(manual: bool = False):
        corners = state["last_corners"]
        ids = state["last_ids"]
        frame = state["last_frame"]
        if frame is None or corners is None or ids is None or len(ids) < (8 if manual else args.min_corners):
            status_var.set("当前角点不足，无法采帧")
            return
        idx = len(state["samples"]) + 1
        img_path = save_dir / f"charuco_{args.camera}_{idx:03d}.png"
        cv.imencode(".png", frame)[1].tofile(str(img_path))
        cmap, bbox = corner_map_and_bbox(corners, ids)
        state["samples"].append({"corners": corners.copy(), "ids": ids.copy(), "corner_map": cmap, "bbox": bbox, "path": str(img_path)})
        state["saved_paths"].append(img_path)
        state["intrinsics"] = None
        undist_var.set(False)
        chk_undist.configure(state="disabled")
        state["anchor_t"] = None
        state["anchor_map"] = None
        state["flash_until"] = time.monotonic() + 0.18
        status_var.set(f"已采第 {len(state['samples'])}/{args.target_frames} 帧（{len(ids)} 角点，清晰度 {state['last_sharp']:.0f}）")

    def undo_last(_event=None):
        if not state["samples"]:
            return
        state["samples"].pop()
        state["intrinsics"] = None
        undist_var.set(False)
        chk_undist.configure(state="disabled")
        p = state["saved_paths"].pop()
        if p.exists():
            p.unlink()
        status_var.set(f"已删除上一帧，当前剩余 {len(state['samples'])} 帧")

    def solve_and_save(_event=None):
        if len(state["samples"]) < 8:
            status_var.set(f"至少需要 8 帧才能解算内参（当前 {len(state['samples'])} 帧）")
            return
        try:
            auto_var.set(False)
            status_var.set("正在计算，请稍候…")
            root.update_idletasks()
            res = solve_intrinsics(
                state["samples"],
                args.board,
                scale_x,
                scale_y,
                (640, 480),
                camera_name=args.camera,
            )
            res["captures"] = str(save_dir)
            res["coverage"] = compute_fov_grid_counts(state["samples"]).tolist()
            res["usb_id"] = VID_PID[args.camera]
            K = np.array(res["camera_matrix"])
            warnings = []
            if res["frames_used"] < 20:
                warnings.append("有效姿态少于 20 个")
            if res["reprojection_rms_px"] > 0.8 or abs(K[0,0] / K[1,1] - 1) > 0.1:
                warnings.append("重投影误差或焦距比例偏大")
            if np.count_nonzero(np.array(res["coverage"]) >= 2) < 6:
                warnings.append("画面覆盖不足，请补拍边缘和倾斜视角")
            if warnings and not messagebox.askyesno("复核内参", "；".join(warnings) + "\n仍要保存吗？", parent=root):
                auto_var.set(True)
                status_var.set("未覆盖参数，可继续补拍。")
                return
            save_intrinsics(args.out, res)
            state["intrinsics"] = res
            chk_undist.configure(state="normal")
            undist_var.set(True)
            K = res["camera_matrix"]
            status_var.set(
                f"已保存 {args.out.name} | RMS={res['reprojection_rms_px']:.3f}px | "
                f"fx={K[0][0]:.1f} fy={K[1][1]:.1f} ({res['frames_used']} 帧)  ·  Esc 返回"
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
        except Exception as ex:
            status_var.set(f"标定失败: {ex}")

    btn_capture.configure(command=lambda: capture_current(manual=True))
    btn_undo.configure(command=undo_last)
    btn_solve.configure(command=solve_and_save)

    root.bind("<space>", lambda _e: capture_current(manual=True))
    root.bind("<BackSpace>", undo_last)
    root.bind("<Return>", solve_and_save)
    root.bind("<Escape>", close)
    root.bind("q", close)
    root.bind("Q", close)
    root.protocol("WM_DELETE_WINDOW", close)

    def tick():
        if state["closed"]:
            return
        try:
            ok, frame = cap.read()
            if not ok or frame is None or frame.shape[:2] != (480, 640):
                raise RuntimeError("Missing frame or unexpected resolution")
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            sharp = frame_sharpness(gray)
            corners, ids, m_corners, m_ids = detect_charuco(gray, detector)

            state["last_frame"] = frame
            state["last_corners"] = corners
            state["last_ids"] = ids
            state["last_sharp"] = sharp

            # Update steady-hold tracker & auto-capture
            now = time.monotonic()
            if auto_var.get() and len(state["samples"]) >= args.target_frames:
                auto_var.set(False)
                status_var.set("达到目标帧数，按 Enter 解算保存。可用空格补拍不同倾角。")
            if auto_var.get() and ids is not None and len(ids) >= args.min_corners and sharp >= 35.0:
                cur_map = {int(k): pt for k, pt in zip(ids, corners)}
                if state["anchor_map"] is None:
                    state["anchor_t"] = now
                    state["anchor_map"] = cur_map
                else:
                    common = [k for k in cur_map if k in state["anchor_map"]]
                    if len(common) < 8:
                        state["anchor_t"] = now
                        state["anchor_map"] = cur_map
                    else:
                        shift = float(np.mean([np.linalg.norm(cur_map[k] - state["anchor_map"][k]) for k in common]))
                        if shift >= 2.0:
                            state["anchor_t"] = now
                            state["anchor_map"] = cur_map
                        elif (now - state["anchor_t"]) >= 0.35 and pose_is_novel(corners, ids, state["samples"]):
                            capture_current(manual=False)
            else:
                state["anchor_t"] = None
                state["anchor_map"] = None

            # Render preview (live undistorted view if enabled and solved)
            if undist_var.get() and state["intrinsics"] is not None:
                K = np.asarray(state["intrinsics"]["camera_matrix"], dtype=np.float64)
                d = np.asarray(state["intrinsics"]["dist_coeffs"], dtype=np.float64)
                vis = cv.undistort(frame, K, d, None, K)
                cv.rectangle(vis, (0, 0), (640, 26), (25, 55, 35), -1)
                cv.putText(
                    vis,
                    f"UNDISTORTED PREVIEW | RMS {state['intrinsics']['reprojection_rms_px']:.3f}px | Q/Esc exit",
                    (10, 18),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (120, 255, 160),
                    1,
                    cv.LINE_AA,
                )
            else:
                vis = frame.copy()
                if m_corners:
                    cv.aruco.drawDetectedMarkers(vis, m_corners, m_ids)
                if corners is not None and ids is not None:
                    cv.aruco.drawDetectedCornersCharuco(
                        vis, corners.reshape(-1, 1, 2).astype(np.float32), ids.reshape(-1, 1).astype(np.int32), (0, 255, 0)
                    )
                # 3x3 FOV coverage overlay
                grid = compute_fov_grid_counts(state["samples"])
                overlay = vis.copy()
                for r in range(3):
                    for c in range(3):
                        x1, y1 = c * (640 // 3), 26 + r * ((480 - 26) // 3)
                        x2, y2 = (c + 1) * (640 // 3), 26 + (r + 1) * ((480 - 26) // 3)
                        if grid[r, c] >= 2:
                            cv.rectangle(overlay, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (60, 210, 90), -1)
                        cv.rectangle(vis, (x1, y1), (x2, y2), (120, 120, 120), 1)
                        cv.putText(vis, f"{grid[r, c]}/2", (x1 + 6, y2 - 8), cv.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv.LINE_AA)
                vis = cv.addWeighted(overlay, 0.20, vis, 0.80, 0)
                if now < state["flash_until"]:
                    cv.rectangle(vis, (2, 2), (637, 477), (0, 255, 140), 4)
                n_c = 0 if ids is None else len(ids)
                hdr_col = (120, 255, 150) if n_c >= args.min_corners else (110, 180, 255)
                cv.rectangle(vis, (0, 0), (640, 26), (25, 28, 25), -1)
                cv.putText(
                    vis,
                    f"Captured: {len(state['samples'])}/{args.target_frames} | Corners: {n_c} | Sharp: {sharp:.0f} | Auto: {'ON' if auto_var.get() else 'OFF'}",
                    (10, 18),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    hdr_col,
                    1,
                    cv.LINE_AA,
                )

            rgb = cv.cvtColor(vis, cv.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            video_label.configure(image=photo)
            video_label.image = photo
        except Exception as ex:
            print(f"SO-101 calibration error: {ex}", file=sys.stderr)
            messagebox.showerror("相机读取失败", str(ex), parent=root)
            state["closed"] = True
            root.destroy()
            return
        if not state["closed"]:
            root.after(30, tick)

    try:
        root.after(10, tick)
        root.mainloop()
    finally:
        cap.release()
    return 0


def run_self_test() -> int:
    """运行实机单帧 ChArUco 检测测试 + 18 姿态合成畸变相机标定求解测试。"""
    # 1. Live single-frame detection test on world camera
    _, detector, _ = make_charuco_board("v1")
    cap, idx = open_camera("world")
    try:
        ok, frame = cap.read()
        if not ok or frame is None or frame.shape[:2] != (480, 640):
            raise RuntimeError("Failed to read 640x480 frame from world camera")
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        corners, ids, _, m_ids = detect_charuco(gray, detector)
        n_markers = 0 if m_ids is None else len(m_ids)
        n_corners = 0 if ids is None else len(ids)
        print(f"[self-test 1/2] Live world cam (index={idx}): markers={n_markers}, charuco_corners={n_corners}")
        if n_markers == 0 or n_corners == 0:
            raise RuntimeError("Live world camera did not detect ChArUco markers/corners")
    finally:
        cap.release()

    # 2. Synthetic 18-pose distorted camera test
    board, _, _ = make_charuco_board("v2")
    obj_all = board.getChessboardCorners().astype(np.float64)
    obj_centered = obj_all - np.array([84.0, 108.0, 0.0], dtype=np.float64)

    K_true = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_true = np.array([-0.28, 0.08, 0.0, 0.0, 0.0], dtype=np.float64)
    rng = np.random.default_rng(42)
    synth_samples = []
    for i in range(18):
        rvec = np.array([
            0.38 * np.sin(i * 0.7),
            0.38 * np.cos(i * 0.9),
            0.28 * np.sin(i * 1.1),
        ], dtype=np.float64)
        tvec = np.array([
            65.0 * np.cos(i * 0.65),
            55.0 * np.sin(i * 0.85),
            330.0 + 45.0 * np.sin(i * 0.5),
        ], dtype=np.float64)
        proj, _ = cv.projectPoints(obj_centered, rvec, tvec, K_true, dist_true)
        pts = proj.reshape(-1, 2) + rng.normal(0.0, 0.05, size=(len(obj_centered), 2))
        mask = (pts[:, 0] >= 5) & (pts[:, 0] <= 635) & (pts[:, 1] >= 5) & (pts[:, 1] <= 475)
        kept_ids = np.where(mask)[0]
        assert len(kept_ids) >= 20, f"Synthetic pose {i} only kept {len(kept_ids)} corners"
        synth_samples.append({"corners": pts[kept_ids], "ids": kept_ids})

    res = solve_intrinsics(synth_samples, "v2", 1.0, 1.0, (640, 480), camera_name="synthetic")
    K_est = np.asarray(res["camera_matrix"], dtype=np.float64)
    k1_est = float(res["dist_coeffs"][0][0])
    fx_err = abs(K_est[0, 0] - 520.0) / 520.0
    fy_err = abs(K_est[1, 1] - 520.0) / 520.0
    k1_err = abs(k1_est - (-0.28))
    rms = res["reprojection_rms_px"]
    print(
        f"[self-test 2/2] Synthetic 18-pose fit: fx={K_est[0,0]:.2f} (err {fx_err*100:.2f}%), "
        f"fy={K_est[1,1]:.2f} (err {fy_err*100:.2f}%), k1={k1_est:.4f} (err {k1_err:.4f}), rms={rms:.4f}px"
    )
    assert fx_err < 0.015 and fy_err < 0.015, f"Focal length error too large: {fx_err:.4f}, {fy_err:.4f}"
    assert k1_err < 0.02, f"k1 error too large: {k1_err:.4f}"
    assert rms < 0.25, f"Reprojection RMS too high: {rms:.4f}"
    print("SELF-TEST PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", choices=tuple(VID_PID), default="world", help="相机角色：world / aux / wrist")
    parser.add_argument("--images", type=Path, help="离线标定图片目录（提供时直接计算并保存，不启动界面）")
    parser.add_argument("--board", choices=tuple(CHARUCO_BOARDS), help="v2 大板 / small 腕部板 / v1 旧板")
    parser.add_argument("--scale-x", type=float, help="横向打印缩放系数（v1 默认 0.96，v2 默认 1.0）")
    parser.add_argument("--scale-y", type=float, help="纵向打印缩放系数（v1 默认 0.965，v2 默认 1.0）")
    parser.add_argument("--out", type=Path, help="输出内参 JSON 路径，默认按相机区分")
    parser.add_argument("--save-dir", type=Path, help="保存采样原图目录")
    parser.add_argument("--target-frames", type=int, default=30, help="自动采集目标帧数")
    parser.add_argument("--min-corners", type=int, default=16, help="自动采帧最少需要的 ChArUco 角点数")
    parser.add_argument("--self-test", action="store_true", help="运行实机单帧检测与合成 18 姿态标定自检")
    args = parser.parse_args()
    args.board = args.board or ("small" if args.camera == "wrist" else "v2")
    args.out = args.out or CAL / f"{args.camera}_intrinsics.json"
    args.save_dir = args.save_dir or CAL / "captures" / (dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_{args.camera}_{args.board}")

    if args.self_test:
        return run_self_test()

    def_sx, def_sy = CHARUCO_BOARDS[args.board]["default_scale"]
    scale_x = def_sx if args.scale_x is None else args.scale_x
    scale_y = def_sy if args.scale_y is None else args.scale_y
    if scale_x <= 0 or scale_y <= 0:
        raise ValueError("Scale factors must be positive.")

    if args.images:
        res = calibrate_from_images(args.images, args.board, scale_x, scale_y, args.min_corners, args.out, args.camera)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return run_gui(args, scale_x, scale_y)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, cv.error) as ex:
        print(f"SO-101: {ex}", file=sys.stderr)
        sys.exit(1)
