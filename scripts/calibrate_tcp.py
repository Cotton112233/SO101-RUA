"""Step 10: Powered real gripper tip (TCP) calibration using dual-camera block center + follower encoders.

Recommended workflow (handles SO-101's single-moving-jaw sliding naturally! Repeat at 4-5 spots):
1. Place 1 cube flat on the desk. Guide the follower arm (hands off follower) to firmly pinch the cube
   while keeping it resting flat on the desk; hold steady and press `Space` to record the pinch pose.
2. Open the jaws wide and lift straight UP & aside without nudging the cube, leaving the cube at its
   exact pinched resting spot; press `B` to measure its dual-camera 3D center and auto-pair the sample.
(Also supports the reverse `B -> Space` order if the cube is taped down to the desk.)
3. Repeat at 4-5 desktop spots, then press `Enter` to solve and save `calibration/arm_tcp.json`.
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import sys
import time
import tkinter as tk
from tkinter import ttk
import traceback

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

import arm_registration as ar
from check_gripper_tag import inspect_frame
from check_joints import NAMES, PROJECT
import kinematics as kin
import locate as loc
from register_arm import save
import verify_powered as vp

REG_PATH = PROJECT / "calibration" / "arm_registration.json"
TCP_OUT_PATH = PROJECT / "calibration" / "arm_tcp.json"
TCP_DIAG_DIR = PROJECT / "diagnostics" / "tcp"
DEFAULT_BLOCK_HEIGHT_MM = 30.0
MIN_SAMPLES = 3
TCP_GATE_RMS_MM = 4.0
TCP_GATE_MAX_MM = 6.0


def load_registration(reg_path: Path = REG_PATH) -> dict:
    if not reg_path.is_file():
        raise FileNotFoundError(
            f"未找到正式机械臂外参文件 {reg_path}，请先运行 09D-通电标定验证.cmd 完成独立验证并落盘。"
        )
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    _, _, hashes = ar.geometry()
    if reg.get("inputs") != hashes:
        raise ValueError("当前桌面标定或 SO-101 模型与 calibration/arm_registration.json 哈希不一致")
    return reg


def detect_block_dual(
    img_w: np.ndarray,
    img_a: np.ndarray,
    planes: list[dict],
    poses: list[dict],
    *,
    color_choice: str = "auto",
    block_height_mm: float = DEFAULT_BLOCK_HEIGHT_MM,
) -> tuple[dict | None, str | None, np.ndarray, np.ndarray]:
    """Detect and fuse a visible color cube in dual world cameras."""
    res_w, _, proc_w, _ = loc.locate_from_plane(
        img_w, planes[0], block_height_mm=block_height_mm, ring_height_mm=50.0, servo_tag_id=0
    )
    res_a, _, proc_a, _ = loc.locate_from_plane(
        img_a, planes[1], block_height_mm=block_height_mm, ring_height_mm=50.0, servo_tag_id=0
    )
    hints_w = res_w.get("approximate_color_projections", {})
    hints_a = res_a.get("approximate_color_projections", {})

    colors = ("red", "green", "blue") if color_choice == "auto" else (color_choice,)
    best_obj = None
    best_color = None
    for c in colors:
        fused = loc._fuse_object(hints_w.get(c), hints_a.get(c), poses[0], poses[1], max_z_mm=block_height_mm + 18.0)
        if fused is None or fused["method"] != "stereo_3d":
            continue
        gap = fused.get("ray_gap_mm")
        if gap is None or gap > 4.5:
            continue
        if best_obj is None or gap < best_obj["ray_gap_mm"]:
            best_obj = dict(fused)
            best_obj["geom_center_xyz_mm"] = [
                float(fused["xy_mm"][0]),
                float(fused["xy_mm"][1]),
                float(block_height_mm) / 2.0,
            ]
            best_color = c
    return best_obj, best_color, proc_w, proc_a


def solve_tcp_samples(samples: list[dict], reg: dict) -> dict:
    """Solve fixed 3D gripper TCP offset in both gripperframe and tag frames from pinch samples."""
    if len(samples) < MIN_SAMPLES:
        raise ValueError(f"至少需要 {MIN_SAMPLES} 组不同位置的夹取采样，当前仅 {len(samples)} 组")

    arm = kin.Arm()
    X = np.asarray(reg["desk_from_base"], dtype=float)
    Y = np.asarray(reg["carrier_from_tag"], dtype=float)
    offsets = np.asarray(reg["midpoint_offsets_deg"], dtype=float)

    gf_offsets = []
    vis_tag_offsets = []
    T_list = []
    p_blocks = []
    jaws = []

    for s in samples:
        q_model = np.asarray(s["q_deg"], dtype=float) + offsets
        T_dg = X @ arm.forward(q_model)
        p_blk = np.asarray(s["block_xyz_desk_mm"], dtype=float)
        p_tcp_gf = T_dg[:3, :3].T @ (p_blk - T_dg[:3, 3])
        gf_offsets.append(p_tcp_gf)
        T_list.append(T_dg)
        p_blocks.append(p_blk)
        jaws.append(float(s["jaw_pct"]))
        tag_vis = s.get("tag_stereo")
        if tag_vis and "R_desk_tag" in tag_vis and "center_xyz_mm" in tag_vis:
            R_dt = np.asarray(tag_vis["R_desk_tag"], dtype=float)
            p_dt = np.asarray(tag_vis["center_xyz_mm"], dtype=float)
            vis_tag_offsets.append(R_dt.T @ (p_blk - p_dt))

    gf_arr = np.vstack(gf_offsets)
    tcp_in_gf = np.median(gf_arr, axis=0)
    # Transform same physical TCP point into ID 46 tag frame via inv(carrier_from_tag).
    tcp_in_tag = Y[:3, :3].T @ (tcp_in_gf - Y[:3, 3])

    diffs = []
    errs = []
    for T_dg, p_blk in zip(T_list, p_blocks):
        pred = T_dg[:3, 3] + T_dg[:3, :3] @ tcp_in_gf
        d = pred - p_blk
        diffs.append(d.tolist())
        errs.append(float(np.linalg.norm(d)))

    rms_mm = float(np.sqrt(np.mean(np.square(errs))))
    max_mm = float(max(errs))
    grip_block_pct = float(np.median(jaws))
    open_pct = float(min(95.0, max(55.0, grip_block_pct + 45.0)))
    passed = bool(rms_mm <= TCP_GATE_RMS_MM and max_mm <= TCP_GATE_MAX_MM)

    vis_check = None
    if len(vis_tag_offsets) >= 2:
        vis_med = np.median(np.vstack(vis_tag_offsets), axis=0)
        vis_check = {
            "n_visible": len(vis_tag_offsets),
            "median_tcp_in_tag_vis_mm": vis_med.tolist(),
            "fk_vs_vis_diff_mm": float(np.linalg.norm(vis_med - tcp_in_tag)),
        }

    return {
        "version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "n_samples": len(samples),
        "block_height_mm": float(samples[0].get("block_height_mm", DEFAULT_BLOCK_HEIGHT_MM)),
        "tcp_in_gripperframe_mm": tcp_in_gf.tolist(),
        "tcp_in_tag_mm": tcp_in_tag.tolist(),
        "grip_block_pct": grip_block_pct,
        "recommended_open_pct": open_pct,
        "residual_rms_mm": rms_mm,
        "residual_max_mm": max_mm,
        "per_sample_errors_mm": errs,
        "per_sample_dxyz_mm": diffs,
        "per_sample_gf_offsets_mm": gf_arr.tolist(),
        "vision_consistency": vis_check,
        "gate": {"rms_mm_max": TCP_GATE_RMS_MM, "max_mm_max": TCP_GATE_MAX_MM},
        "passed": passed,
        "inputs": reg["inputs"],
        "registration_promoted_at": reg.get("promoted_at"),
    }


class TcpRecorder:
    """Passive dual-camera Tk UI for Step 10 TCP calibration."""

    def __init__(self, root, shared, ready, finished, paused, meta):
        self.root = root
        self.shared, self.ready, self.finished, self.paused = shared, ready, finished, paused
        self.meta = meta
        self.reg = meta["registration"]
        self.block_height_mm = float(meta.get("block_height_mm", DEFAULT_BLOCK_HEIGHT_MM))
        self.caps = []
        self.planes = []
        self.poses = []
        self.path = TCP_DIAG_DIR / ("tcp_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
        self.samples: list[dict] = []
        self.data = {"mode": "powered_tcp_calibration", "meta": meta, "samples": self.samples}

        self.locking_block = False
        self.block_buf: list[tuple[str, dict]] = []
        self.locked_block: dict | None = None

        self.capturing_pinch = False
        self.pinch_buf: collections.deque = collections.deque(maxlen=60)
        self.pending_pinch: dict | None = None
        self.done_msg = ""

        root.title("10   夹爪实际抓取中心 (TCP) 标定   ·   手只操作主臂")
        panel = ttk.Frame(root, padding=10)
        panel.pack()

        top = ttk.Frame(panel)
        top.pack(fill="x")
        self.title = ttk.Label(top, text="双目启动中…", font=("Microsoft YaHei UI", 13, "bold"))
        self.title.pack(side="left")

        self.color_var = tk.StringVar(value="auto")
        color_bar = ttk.Frame(top)
        color_bar.pack(side="right")
        ttk.Label(color_bar, text="目标积木:").pack(side="left", padx=(10, 4))
        for label, val in (("自动", "auto"), ("红", "red"), ("绿", "green"), ("蓝", "blue")):
            ttk.Radiobutton(color_bar, text=label, value=val, variable=self.color_var).pack(side="left", padx=3)

        self.video = ttk.Label(panel)
        self.video.pack(pady=4)
        self.state = ttk.Label(panel, text="等待双目", padding=(0, 4))
        self.state.pack(anchor="w")
        self.note = ttk.Label(panel, text="请先在终端完成主从对齐并按 Enter。", font=("Microsoft YaHei UI", 11, "bold"), wraplength=900)
        self.note.pack(anchor="w")
        self.guide = ttk.Label(
            panel,
            text="推荐流程(防积木滑动): ① 正常夹稳平贴桌面的积木按空格 → ② 张大夹爪垂直抬走移开 → ③ 按 B 测积木最终位置自动配对（换 4–5 处后按 Enter 保存）| 也兼容先 B 后空格 | 退格撤销 | Esc 暂停",
            wraplength=900,
        )
        self.guide.pack(anchor="w", pady=4)

        root.bind("<b>", self.start_lock_block)
        root.bind("<B>", self.start_lock_block)
        root.bind("<space>", self.start_pinch_capture)
        root.bind("<BackSpace>", self.undo)
        root.bind("<Return>", self.finish_and_solve)
        root.bind("<Escape>", self.hold)
        root.protocol("WM_DELETE_WINDOW", self.hold)
        root.after(100, self.start)
        root.report_callback_exception = self.error

    def hold(self, event=None):
        self.locking_block = False
        self.capturing_pinch = False
        self.pinch_buf.clear()
        self.paused.set()
        self.note.configure(text="已暂停跟随（未卸力）。将主臂对齐后按 R 恢复，或放稳从臂后在终端 Ctrl+C 退出。")
        self.root.bind("<r>", self.resume)
        self.root.bind("<R>", self.resume)

    def resume(self, event=None):
        self.paused.clear()

    def error(self, typ, exc, tb):
        self.paused.set()
        TCP_DIAG_DIR.mkdir(parents=True, exist_ok=True)
        self.path.with_suffix(".log").write_text("".join(traceback.format_exception(typ, exc, tb)), encoding="utf-8")
        traceback.print_exception(typ, exc, tb)
        self.root.destroy()

    def start(self):
        self.planes, self.poses, hashes = ar.geometry()
        if hashes != self.reg["inputs"]:
            raise ValueError("当前桌面标定与 arm_registration.json 不一致")
        for role in ar.ROLES:
            self.caps.append(loc.open_camera(role)[0])
        self.tick()

    def start_lock_block(self, event=None):
        if self.paused.is_set() or self.shared[0] <= 0:
            return
        self.capturing_pinch = False
        self.pinch_buf.clear()
        self.block_buf.clear()
        self.locking_block = True
        if self.pending_pinch is not None:
            self.note.configure(text="正在采集 8 帧积木最终位置并与刚才的夹取姿态配对，请确保机械臂已移开…")
        else:
            self.note.configure(text="正在采集 8 帧双目积木坐标，请确保机械臂未遮挡积木…")

    def start_pinch_capture(self, event=None):
        if self.paused.is_set() or self.shared[0] <= 0:
            return
        self.locking_block = False
        self.pinch_buf.clear()
        self.capturing_pinch = True
        if self.locked_block is not None:
            self.note.configure(text="请稳稳夹住已锁定的静止积木（手勿碰从臂），保持静止约 0.8 秒…")
        else:
            self.note.configure(text="【先夹后测】请夹稳平贴桌面的积木（勿抬离桌面、手勿碰从臂），保持静止约 0.8 秒…")

    def undo(self, event=None):
        if self.pending_pinch is not None:
            self.pending_pinch = None
            self.locking_block = False
            self.block_buf.clear()
            self.note.configure(text="已取消当前待配对的夹取姿态，可重新夹取按空格。")
            return
        if self.locked_block is not None:
            self.locked_block = None
            self.capturing_pinch = False
            self.pinch_buf.clear()
            self.note.configure(text="已取消当前锁定的积木位置，可重新按空格或 B。")
            return
        if self.samples:
            self.samples.pop()
            self.capturing_pinch = False
            self.pinch_buf.clear()
            save(self.path, self.data)
            self.note.configure(text=f"已撤销上一组，当前保留 {len(self.samples)} 组。")

    def _commit_pair(self, block_info: dict, pinch_info: dict) -> None:
        sample = {
            "timestamp": datetime.now().astimezone().isoformat(),
            "color": block_info["color"],
            "block_height_mm": self.block_height_mm,
            "block_xyz_desk_mm": block_info["geom_center_xyz_mm"],
            "raw_stereo_xyz_mm": block_info["raw_stereo_xyz_mm"],
            "block_ray_gap_mm": block_info["ray_gap_mm"],
            "q_deg": pinch_info["q_deg"],
            "jaw_pct": pinch_info["jaw_pct"],
            "tag_stereo": pinch_info["tag_stereo"],
            "samples": pinch_info["samples"],
            "order": pinch_info["order"],
        }
        self.samples.append(sample)
        self.locked_block = None
        self.pending_pinch = None
        save(self.path, self.data)
        self.root.bell()
        self.note.configure(
            text=f"已记录第 {len(self.samples)} 组（{block_info['color']} 块 @ "
            f"({block_info['geom_center_xyz_mm'][0]:.1f}, {block_info['geom_center_xyz_mm'][1]:.1f}) mm，"
            f"夹爪开度 {pinch_info['jaw_pct']:.1f}%）！"
            + (
                "可挪积木换新位置继续，或按 Enter 求解保存。"
                if len(self.samples) >= MIN_SAMPLES
                else f"请把积木挪到下一个桌面位置继续（还需 {MIN_SAMPLES - len(self.samples)} 组）。"
            )
        )

    def finish_and_solve(self, event=None):
        if len(self.samples) < MIN_SAMPLES:
            self.note.configure(text=f"目前仅 {len(self.samples)} 组，至少需在不同桌面位置采满 {MIN_SAMPLES} 组才能求解。")
            return
        res = solve_tcp_samples(self.samples, self.reg)
        self.data["tcp_solution"] = res
        if res["passed"]:
            save(TCP_OUT_PATH, res)
            self.data["saved_to"] = str(TCP_OUT_PATH)
            off = np.round(res["tcp_in_gripperframe_mm"], 1).tolist()
            self.done_msg = (
                f"TCP 标定通过！RMS={res['residual_rms_mm']:.2f} mm, MAX={res['residual_max_mm']:.2f} mm, "
                f"偏移(gripperframe)={off} mm, 夹积木开度={res['grip_block_pct']:.1f}% -> 已保存 calibration/arm_tcp.json"
            )
        else:
            self.data["saved_to"] = None
            self.done_msg = (
                f"TCP 残差偏大（RMS={res['residual_rms_mm']:.2f} mm, MAX={res['residual_max_mm']:.2f} mm），"
                "请检查夹取时积木是否被推歪，可按退格重采或补采。"
            )
        save(self.path, self.data)
        self.root.bell()
        self.note.configure(text=self.done_msg)

    def tick(self):
        if self.finished.is_set():
            self.root.destroy()
            return
        if not all(c.grab() for c in self.caps):
            raise RuntimeError("相机取帧失败")
        images = [c.retrieve()[1] for c in self.caps]
        if any(x is None or x.shape[:2] != (480, 640) for x in images):
            raise RuntimeError("相机画面无效")

        with self.shared.get_lock():
            values = list(self.shared[:])
        stamp = values[0]
        age = time.monotonic() - stamp

        # Detect block only when idle or locking; detect ID 46 continuously for preview & pinch check.
        block_obj, block_color = None, None
        views, tag_pts, tag_labels = zip(*(inspect_frame(im, p) for im, p in zip(images, self.planes)))
        views = list(views)

        if self.locking_block or self.locked_block is None:
            block_obj, block_color, _, _ = detect_block_dual(
                images[0], images[1], self.planes, self.poses,
                color_choice=self.color_var.get(), block_height_mm=self.block_height_mm,
            )

        # Draw locked block projection on both views so user sees exact target!
        if self.locked_block is not None:
            p3 = np.asarray(self.locked_block["geom_center_xyz_mm"], dtype=np.float64).reshape(1, 3)
            for view, plane, pose in zip(views, self.planes, self.poses):
                intr = plane["intrinsics"]
                K = np.asarray(intr["camera_matrix"], dtype=np.float64)
                dist = np.asarray(intr["dist_coeffs"], dtype=np.float64)
                uv, _ = cv.projectPoints(p3, pose["rvec"], pose["tvec"], K, dist)
                cx, cy = int(round(uv[0, 0, 0])), int(round(uv[0, 0, 1]))
                cv.drawMarker(view, (cx, cy), (0, 255, 255), cv.MARKER_CROSS, 18, 2)

        rgb = cv.cvtColor(cv.resize(np.hstack(views), (896, 336)), cv.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video.configure(image=photo)
        self.video.image = photo
        self.ready.set()

        if self.pending_pinch is not None:
            lock_txt = f"待配对夹姿(开度 {self.pending_pinch['jaw_pct']:.1f}%) → 请张爪抬走按 B"
        elif self.locked_block is not None:
            lock_txt = (
                f"已锁 {self.locked_block['color']} 块 @ ({self.locked_block['geom_center_xyz_mm'][0]:.1f}, "
                f"{self.locked_block['geom_center_xyz_mm'][1]:.1f}, {self.locked_block['geom_center_xyz_mm'][2]:.1f}) mm"
            )
        elif block_obj is not None:
            lock_txt = f"检测到 {block_color} 块 (gap={block_obj['ray_gap_mm']:.2f} mm)"
        else:
            lock_txt = "未检测到双目积木"
        self.state.configure(text=f"已采 {len(self.samples)} 组  |  {lock_txt}  |  ID46: {tag_labels[0]} / {tag_labels[1]}")

        if not stamp:
            self.title.configure(text="10   等待终端确认启动")
        elif self.paused.is_set() or age > 0.2:
            self.locking_block = False
            self.capturing_pinch = False
            self.pinch_buf.clear()
            self.title.configure(text="暂停或数据中断   ·   请看终端，对齐后按 R")
            self.root.bind("<r>", self.resume)
            self.root.bind("<R>", self.resume)
        else:
            self.title.configure(text=f"10 TCP 标定   ·   已采 {len(self.samples)} 组 (建议 3–4 组，满 3 组可按 Enter 求解)")
            if self.locking_block:
                if block_obj is not None and block_color is not None:
                    self.block_buf.append((block_color, block_obj))
                    self.note.configure(text=f"锁积木中 {len(self.block_buf)} / 8 ({block_color}, gap={block_obj['ray_gap_mm']:.2f} mm)…")
                    if len(self.block_buf) >= 8:
                        xy_med = np.median([b[1]["xy_mm"] for b in self.block_buf], axis=0)
                        raw_med = np.median([b[1]["xyz_mm"] for b in self.block_buf], axis=0)
                        gap_med = float(np.median([b[1]["ray_gap_mm"] for b in self.block_buf]))
                        chosen_color = self.block_buf[-1][0]
                        block_info = {
                            "color": chosen_color,
                            "geom_center_xyz_mm": [float(xy_med[0]), float(xy_med[1]), self.block_height_mm / 2.0],
                            "raw_stereo_xyz_mm": [float(v) for v in raw_med],
                            "ray_gap_mm": gap_med,
                        }
                        self.locking_block = False
                        self.block_buf.clear()
                        if self.pending_pinch is not None:
                            self._commit_pair(block_info, self.pending_pinch)
                        else:
                            self.locked_block = block_info
                            self.root.bell()
                            self.note.configure(
                                text=f"已锁定 {chosen_color} 积木中心 ({xy_med[0]:.1f}, {xy_med[1]:.1f}, {self.block_height_mm/2:.1f}) mm。"
                                "现在请用主臂稳稳夹住该积木（不要推跑），停稳后按空格！"
                            )
                else:
                    self.note.configure(text="双目暂未稳定检出积木，请移开遮挡并确认积木在桌面工作区内…")

            elif self.capturing_pinch:
                if not self.pinch_buf or stamp > self.pinch_buf[-1][0]:
                    if self.pinch_buf and stamp - self.pinch_buf[-1][0] > 0.3:
                        self.pinch_buf.clear()
                    tag_vis = None
                    if all(p is not None for p in tag_pts):
                        tag_res = loc.solve_servo_tag_stereo(tag_pts[0], self.poses[0], tag_pts[1], self.poses[1])
                        if tag_res is not None and tag_res["ray_gap_mm"] <= 3.5:
                            tag_vis = {
                                "center_xyz_mm": tag_res["center_xyz_mm"].tolist(),
                                "R_desk_tag": tag_res["R_desk_tag"].tolist(),
                                "ray_gap_mm": float(tag_res["ray_gap_mm"]),
                            }
                    self.pinch_buf.append((stamp, values[1:7], values[7:13], values[13:19], tag_vis))
                    while stamp - self.pinch_buf[0][0] > 1.1:
                        self.pinch_buf.popleft()

                    if len(self.pinch_buf) >= 6 and (self.pinch_buf[-1][0] - self.pinch_buf[0][0]) >= 0.8:
                        obs_arr = np.array([x[3] for x in self.pinch_buf])
                        cmd_arr = np.array([x[2] for x in self.pinch_buf])
                        if (
                            np.ptp(obs_arr[:, :5], axis=0).max() <= 0.8
                            and np.ptp(cmd_arr[:, :5], axis=0).max() <= 0.8
                            and np.ptp(obs_arr[:, 5]) <= 1.5
                        ):
                            q_med = np.median(obs_arr[:, :5], axis=0)
                            jaw_med = float(np.median(obs_arr[:, 5]))
                            vis_list = [x[4] for x in self.pinch_buf if x[4] is not None]
                            tag_summary = vis_list[-1] if vis_list else None
                            pinch_info = {
                                "q_deg": q_med.tolist(),
                                "jaw_pct": jaw_med,
                                "tag_stereo": tag_summary,
                                "samples": len(self.pinch_buf),
                                "order": "block_then_pinch" if self.locked_block is not None else "pinch_then_block",
                            }
                            self.capturing_pinch = False
                            self.pinch_buf.clear()
                            if self.locked_block is not None:
                                self._commit_pair(self.locked_block, pinch_info)
                            else:
                                self.pending_pinch = pinch_info
                                self.root.bell()
                                self.note.configure(
                                    text=f"已记下夹取姿态（夹爪开度 {jaw_med:.1f}%）！请先张大夹爪、垂直向上抬走并移出视野（勿碰动积木），再按 B 测积木最终位置完成配对！"
                                )
                        else:
                            self.note.configure(text="关节或夹爪仍在微动，请保持主臂静止 0.8 秒…")

        self.root.after(25, self.tick)


def preview_tcp(shared, ready, finished, paused, meta):
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    root = tk.Tk()
    rec = TcpRecorder(root, shared, ready, finished, paused, meta)
    try:
        root.mainloop()
    finally:
        paused.set()
        for c in rec.caps:
            c.release()


def run_live(reg_path: Path = REG_PATH, block_height_mm: float = DEFAULT_BLOCK_HEIGHT_MM) -> None:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    cfg = vp.load_preflight()
    reg = load_registration(reg_path)

    leader = SO101Leader(
        SO101LeaderConfig(port=cfg["ports"]["leader"], id=cfg["ids"]["leader"], use_degrees=True)
    )
    follower = SO101Follower(
        SO101FollowerConfig(
            port=cfg["ports"]["follower"],
            id=cfg["ids"]["follower"],
            use_degrees=True,
            max_relative_target=cfg["max_relative_target"],
            disable_torque_on_disconnect=True,
        )
    )

    follower_powered = False
    proc: mp.Process | None = None
    finished = mp.Event()
    paused = mp.Event()
    ready = mp.Event()
    shared = mp.Array("d", 19)

    try:
        print("正在连接主臂 COM9 与从臂 COM8（暂不上力）…")
        leader.connect(calibrate=False)
        vp.verify_bus_calibration(leader.bus, cfg["leader_cached"], "主臂 COM9")
        follower.bus.connect()
        vp.verify_bus_calibration(follower.bus, cfg["follower_cached"], "从臂 COM8")

        meta = {
            "registration": reg,
            "block_height_mm": float(block_height_mm),
            "timestamp": datetime.now().astimezone().isoformat(),
        }
        proc = mp.Process(target=preview_tcp, args=(shared, ready, finished, paused, meta))
        proc.start()

        deadline = time.monotonic() + 25.0
        while not ready.wait(0.05):
            if not proc.is_alive():
                raise RuntimeError("TCP 标定预览窗口启动失败，请检查相机占用与 diagnostics/tcp/*.log")
            if time.monotonic() > deadline:
                raise RuntimeError("等待 TCP 标定预览窗口超时")

        while True:
            if not proc.is_alive():
                raise RuntimeError("预览窗口已关闭（从臂未上力）。")
            lead_vec = vp._action_dict_to_vec(leader.get_action())
            obs_vec = vp._raw_dict_to_vec(follower.bus.sync_read("Present_Position", num_retry=1))
            print("\n" + vp.format_joint_table(lead_vec, obs_vec))
            issues = vp.alignment_issues(lead_vec, obs_vec, vp.ALIGN_BODY_DEG, vp.ALIGN_GRIPPER_PCT)
            if issues:
                print("尚未对齐: " + "; ".join(issues))
            input("确认主从姿态接近且周围无障碍后按 Enter 开始通电跟随（Ctrl+C 取消）: ")
            if not proc.is_alive():
                raise RuntimeError("预览窗口已关闭（从臂未上力）。")
            if paused.is_set():
                print("预览窗处于暂停状态，请先按 R。")
                continue
            lead_vec = vp._action_dict_to_vec(leader.get_action())
            obs_vec = vp._raw_dict_to_vec(follower.bus.sync_read("Present_Position", num_retry=1))
            issues = vp.alignment_issues(lead_vec, obs_vec, vp.ALIGN_BODY_DEG, vp.ALIGN_GRIPPER_PCT)
            if issues:
                print("仍未对齐，未启用力矩: " + "; ".join(issues))
                continue
            break

        follower.configure()
        follower_powered = True
        period = 1.0 / cfg["fps"]
        start_vec = vp._action_dict_to_vec(follower.get_observation())
        prev_sent = list(start_vec)
        ramp_steps = max(1, int(round(vp.RAMP_SECONDS * cfg["fps"])))
        aborted = False
        for k in range(1, ramp_steps + 1):
            t0 = time.monotonic()
            obs_vec = vp._action_dict_to_vec(follower.get_observation())
            lead_vec = vp._action_dict_to_vec(leader.get_action())
            if not proc.is_alive() or paused.is_set():
                aborted = True
                break
            target = vp.blend_step(start_vec, lead_vec, k / ramp_steps)
            with shared.get_lock():
                shared[0] = time.monotonic()
                shared[1:7] = lead_vec
                shared[7:13] = prev_sent
                shared[13:19] = obs_vec
            sent = follower.send_action(vp._vec_to_action_dict(target))
            prev_sent = vp._action_dict_to_vec(sent)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

        state = vp.TeleopSafetyState(prev_sent)
        if aborted:
            paused.set()
            state.was_paused = True

        print("第 10 步 TCP 标定跟随已开启！请切到预览窗按 B 锁积木 → 夹取按空格（3-4 次）→ Enter 求解保存，放稳从臂后 Ctrl+C 退出。")
        last_warn_t = 0.0
        exit_warned = False
        while True:
            t0 = time.monotonic()
            if not proc.is_alive() and not exit_warned:
                paused.set()
                exit_warned = True
                print("\n[提示] 预览窗口已关闭，从臂保持当前位置。请确认安全后按 Ctrl+C 卸力退出。")
            obs_vec = vp._action_dict_to_vec(follower.get_observation())
            lead_vec = vp._action_dict_to_vec(leader.get_action())
            target, should_pause, msg = state.step(lead_vec, paused.is_set())
            if should_pause and not paused.is_set():
                paused.set()
            if msg:
                now = time.monotonic()
                if "继续保持暂停" in msg:
                    paused.set()
                    if now - last_warn_t >= 1.0:
                        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] {msg}")
                        last_warn_t = now
                else:
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] {msg}")
            with shared.get_lock():
                shared[0] = time.monotonic()
                shared[1:7] = lead_vec
                shared[7:13] = state.prev_sent
                shared[13:19] = obs_vec
            sent = follower.send_action(vp._vec_to_action_dict(target))
            state.prev_sent = vp._action_dict_to_vec(sent)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在关闭预览并卸力断开…")
    finally:
        finished.set()
        if getattr(follower.bus, "is_connected", False):
            try:
                if follower_powered:
                    follower.disconnect()
                else:
                    follower.bus.disconnect(disable_torque=False)
            except Exception as exc:
                print(f"从臂断开警告: {exc}", file=sys.stderr)
        if leader.is_connected:
            try:
                leader.disconnect()
            except Exception as exc:
                print(f"主臂断开警告: {exc}", file=sys.stderr)
        if proc is not None and proc.is_alive():
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)


def self_test() -> None:
    if REG_PATH.is_file():
        cand = json.loads(REG_PATH.read_text(encoding="utf-8"))
        _, _, hashes = ar.geometry()
        if cand.get("inputs") != hashes:
            raise AssertionError("arm_registration.json 哈希与当前桌面标定不一致")
    else:
        import finalize_registration as fr
        cand = fr.build_candidate_registration(write_file=False)
    arm = kin.Arm()
    X = np.asarray(cand["desk_from_base"], dtype=float)
    Y = np.asarray(cand["carrier_from_tag"], dtype=float)
    offs = np.asarray(cand["midpoint_offsets_deg"], dtype=float)

    true_tcp_gf = np.array([4.5, -1.2, 2.8], dtype=float)
    true_tcp_tag = Y[:3, :3].T @ (true_tcp_gf - Y[:3, 3])
    q_models = [
        np.array([25.0, -15.0, 52.0, 25.0, 0.0]),
        np.array([15.0, -25.0, 62.0, 28.0, 5.0]),
        np.array([-2.0, -30.0, 68.0, 30.0, -4.0]),
        np.array([10.0, -10.0, 42.0, 35.0, 8.0]),
    ]
    samples = []
    for i, qm in enumerate(q_models):
        T_dg = X @ arm.forward(qm)
        T_dt = T_dg @ Y
        p_blk = T_dg[:3, 3] + T_dg[:3, :3] @ true_tcp_gf
        samples.append(
            {
                "color": "red",
                "block_height_mm": 30.0,
                "block_xyz_desk_mm": p_blk.tolist(),
                "q_deg": (qm - offs).tolist(),
                "jaw_pct": 31.5 + 0.3 * i,
                "tag_stereo": {
                    "center_xyz_mm": T_dt[:3, 3].tolist(),
                    "R_desk_tag": T_dt[:3, :3].tolist(),
                    "ray_gap_mm": 0.4,
                },
            }
        )

    res = solve_tcp_samples(samples, cand)
    assert res["passed"] is True
    assert np.allclose(res["tcp_in_gripperframe_mm"], true_tcp_gf, atol=1e-6)
    assert np.allclose(res["tcp_in_tag_mm"], true_tcp_tag, atol=1e-6)
    assert res["residual_rms_mm"] < 1e-6
    assert res["vision_consistency"]["fk_vs_vis_diff_mm"] < 1e-6
    assert len(pickle.dumps(preview_tcp)) > 0

    print(
        f"STEP10 TCP SELFTEST OK: gf_recovery_err={np.linalg.norm(np.array(res['tcp_in_gripperframe_mm'])-true_tcp_gf):.2e} mm | "
        f"tag_vis_diff={res['vision_consistency']['fk_vs_vis_diff_mm']:.2e} mm | "
        f"grip_pct={res['grip_block_pct']:.1f}% open_pct={res['recommended_open_pct']:.1f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reg", type=Path, default=REG_PATH, help="正式外参 JSON 路径")
    parser.add_argument("--block-height-mm", type=float, default=DEFAULT_BLOCK_HEIGHT_MM, help="积木高度 mm (默认 30)")
    parser.add_argument("--self-test", action="store_true", help="离线自检（不打开串口和相机）")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run_live(args.reg, args.block_height_mm)


if __name__ == "__main__":
    mp.freeze_support()
    main()
