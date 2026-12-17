"""Step 09D: Powered registration candidate (exact midpoint zero-offset) + 20-pose workspace validation.

Workflow:
1. Evaluates the frozen 09C (8-pose) candidate strictly on all 20 new powered poses covering
   downward grasp pitches, low +Y/-Y block zones, tape-ring hover, and wrist roll.
2. Refits a combined 28-pose (09C + 09D) powered model with full leave-one-out cross-validation
   (LOOCV). When the 28-pose LOOCV passes strict screening (RMS <= 3.5 mm, max <= 6.5 mm,
   corner RMS <= 3.5 px), automatically promotes it to `calibration/arm_registration.json`.
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime
import hashlib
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
from check_joints import LABELS, NAMES, PROJECT
import kinematics as kin
import locate as loc
import powered_samples
from register_arm import save
import verify_powered as vp

POWERED_DIR = PROJECT / "diagnostics" / "powered"
CANDIDATE_PATH = POWERED_DIR / "candidate_registration.json"
OFFICIAL_REG_PATH = PROJECT / "calibration" / "arm_registration.json"
VAL_COUNT = 20
EARLY_FINISH_MIN = 10

GATE_RMS_MM = 3.5
GATE_MAX_MM = 6.5
GATE_CORNER_PX = 3.5

POSE_HINTS = (
    "红积木侧(+Y) 近处低位",
    "绿积木侧(中) 近处低位",
    "蓝积木侧(-Y) 近处低位",
    "红积木侧(+Y) 稍远低位",
    "俯抓姿态：红积木上方(夹爪向下约45°)",
    "俯抓姿态：绿积木上方(夹爪向下约45°)",
    "俯抓姿态：蓝积木上方(夹爪向下约45°)",
    "更陡俯抓：工作区中间(夹爪向下约55~60°，双目均见码)",
    "胶带圈正上方附近(较低位置)",
    "胶带圈正上方附近(高位悬停)",
    "红积木侧(+Y) 高位悬停",
    "蓝积木侧(-Y) 高位悬停",
    "中间位置：手腕向左转约 15°~25°",
    "中间位置：手腕向右转约 15°~25°",
    "红积木侧(+Y)：手腕左/右转(双目见码)",
    "蓝积木侧(-Y)：手腕右/左转(双目见码)",
    "远处红侧(+Y) 俯抓或微俯",
    "远处蓝侧(-Y) 俯抓或微俯",
    "近处中间低位(换一个俯仰角)",
    "工作区任意未采过的新位置或新角度",
)


def latest_09c_source() -> Path:
    files = sorted(POWERED_DIR.glob("powered_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"未找到 09C 通电采样记录: {POWERED_DIR}")
    return files[-1]


def _shift_rows(rows: list[dict], offsets_deg: np.ndarray) -> list[dict]:
    off = np.asarray(offsets_deg, dtype=float)
    return [dict(r, q_deg=(np.asarray(r["q_deg"], dtype=float) + off).tolist()) for r in rows]


def build_candidate_registration(source_path: Path | None = None, *, write_file: bool = True) -> dict:
    """Fit powered (desk_from_base, carrier_from_tag) using exact LeRobot midpoint zero-offset."""
    src_path = source_path or latest_09c_source()
    raw = src_path.read_bytes()
    batch = json.loads(raw.decode("utf-8"))
    rows = batch.get("holdout", [])
    if len(rows) < 6:
        raise ValueError(f"源通电数据点数不足 ({len(rows)}): {src_path}")

    _, poses, hashes = ar.geometry()
    src_inputs = batch["meta"].get("inputs") or batch["meta"]["frozen"]["inputs"]
    if hashes != src_inputs:
        raise ValueError("当前桌面标定或模型文件与 09C 记录哈希不一致")

    cached = batch["meta"]["follower"]["cached"]
    offsets = kin.midpoint_offsets_deg(cached)
    shifted = _shift_rows(rows, offsets)
    fit_res = ar.fit(shifted, poses)

    # Leave-one-out cross-validation across powered training poses
    loo_errors: list[float] = []
    for k in range(len(shifted)):
        tr = shifted[:k] + shifted[k + 1 :]
        te = [shifted[k]]
        mk = ar.fit(tr, poses)
        sk = ar.score(te, poses, np.array(mk["desk_from_base"]), np.array(mk["carrier_from_tag"]), mk["carrier"])
        loo_errors.append(float(sk["center_errors_mm"][0]))
    loo_rms = float(np.sqrt(np.mean(np.square(loo_errors))))

    candidate = {
        "version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "source_09c": src_path.name,
        "source_09c_sha256": hashlib.sha256(raw).hexdigest(),
        "mode": "powered_midpoint_corrected",
        "carrier": fit_res["carrier"],
        "tag_id": 46,
        "size_mm": float(loc.SERVO_TAG_MM),
        "midpoint_offsets_deg": offsets.tolist(),
        "desk_from_base": fit_res["desk_from_base"],
        "carrier_from_tag": fit_res["carrier_from_tag"],
        "condition": fit_res["condition"],
        "inputs": hashes,
        "cached": cached,
        "train": fit_res["train"],
        "train_loocv": {
            "n": len(loo_errors),
            "center_errors_mm": loo_errors,
            "center_rms_mm": loo_rms,
            "center_max_mm": float(max(loo_errors)),
        },
    }
    if write_file:
        save(CANDIDATE_PATH, candidate)
    return candidate


def evaluate_registration(candidate: dict, holdout_rows: list[dict], poses: list[dict]) -> dict:
    """Strictly evaluate a frozen candidate registration on independent holdout rows (no refit)."""
    offsets = np.asarray(candidate["midpoint_offsets_deg"], dtype=float)
    shifted = _shift_rows(holdout_rows, offsets)
    X = np.asarray(candidate["desk_from_base"], dtype=float)
    Y = np.asarray(candidate["carrier_from_tag"], dtype=float)
    carrier = candidate["carrier"]

    s = ar.score(shifted, poses, X, Y, carrier)
    fk, _, xyz = ar.data(shifted, carrier)
    pred = ar.predict(fk, X, Y)
    diff = (pred - xyz).mean(axis=1)  # pred - obs, N x 3
    xy_rms = float(np.sqrt(np.mean(np.sum(diff[:, :2] ** 2, axis=1))))
    z_rms = float(np.sqrt(np.mean(diff[:, 2] ** 2)))
    passed = bool(
        s["center_rms_mm"] <= GATE_RMS_MM
        and s["center_max_mm"] <= GATE_MAX_MM
        and s["corner_rms_px"] <= GATE_CORNER_PX
    )
    return {
        "holdout": s,
        "xy_rms_mm": xy_rms,
        "z_rms_mm": z_rms,
        "mean_dxyz_mm": diff.mean(axis=0).tolist(),
        "per_point_dxyz_mm": diff.tolist(),
        "gate": {
            "rms_mm_max": GATE_RMS_MM,
            "max_mm_max": GATE_MAX_MM,
            "corner_px_max": GATE_CORNER_PX,
        },
        "promotion_passed": passed,
    }


def project_ar_tag_corners(
    q_lerobot_deg: list[float] | np.ndarray,
    candidate: dict,
    planes: list[dict],
    poses: list[dict],
    arm: kin.Arm | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Project candidate FK-predicted ID 46 corners into raw camera images for live AR check."""
    a = arm or kin.Arm()
    q_model = np.asarray(q_lerobot_deg, dtype=float) + np.asarray(candidate["midpoint_offsets_deg"], dtype=float)
    idx = {"gripperframe": -1, "wrist": 4}[candidate["carrier"]]
    fk = a.chain(q_model)[idx][None, :, :]
    X = np.asarray(candidate["desk_from_base"], dtype=float)
    Y = np.asarray(candidate["carrier_from_tag"], dtype=float)
    pts_3d = ar.predict(fk, X, Y)[0]  # (4, 3)

    proj_views: list[np.ndarray] = []
    for plane, pose in zip(planes, poses):
        intr = plane["intrinsics"]
        K = np.asarray(intr["camera_matrix"], dtype=np.float64)
        dist = np.asarray(intr["dist_coeffs"], dtype=np.float64)
        uv, _ = cv.projectPoints(pts_3d.astype(np.float64), pose["rvec"], pose["tvec"], K, dist)
        proj_views.append(uv.reshape(-1, 2))
    return pts_3d, proj_views


def promote_registration(
    candidate: dict,
    validation_eval: dict,
    validation_file: str,
    *,
    out_path: Path = OFFICIAL_REG_PATH,
    extra_meta: dict | None = None,
) -> dict:
    """Write validated official `calibration/arm_registration.json`."""
    official = {
        "version": 1,
        "promoted_at": datetime.now().astimezone().isoformat(),
        "mode": candidate["mode"],
        "carrier": candidate["carrier"],
        "tag_id": candidate["tag_id"],
        "size_mm": candidate["size_mm"],
        "midpoint_offsets_deg": candidate["midpoint_offsets_deg"],
        "desk_from_base": candidate["desk_from_base"],
        "carrier_from_tag": candidate["carrier_from_tag"],
        "condition": candidate["condition"],
        "inputs": candidate["inputs"],
        "cached": candidate["cached"],
        "source_09c": candidate["source_09c"],
        "source_09c_sha256": candidate["source_09c_sha256"],
        "validation_file": validation_file,
        "train": candidate["train"],
        "train_loocv": candidate["train_loocv"],
        "independent_holdout": validation_eval,
        "tcp_calibrated": False,
    }
    if extra_meta:
        official.update(extra_meta)
    save(out_path, official)
    return official


def fit_combined_registration(candidate: dict, new_rows: list[dict], poses: list[dict]) -> dict:
    """Refit powered registration on 09C source + new 09D rows with full LOOCV."""
    src_path = POWERED_DIR / candidate["source_09c"]
    src_data = json.loads(src_path.read_text(encoding="utf-8"))
    all_rows = list(src_data["holdout"]) + list(new_rows)
    offsets = np.asarray(candidate["midpoint_offsets_deg"], dtype=float)
    shifted = _shift_rows(all_rows, offsets)

    fit_all = ar.fit(shifted, poses)
    loo_errs: list[float] = []
    for k in range(len(shifted)):
        mk = ar.fit(shifted[:k] + shifted[k + 1 :], poses)
        sk = ar.score([shifted[k]], poses, np.array(mk["desk_from_base"]), np.array(mk["carrier_from_tag"]), mk["carrier"])
        loo_errs.append(float(sk["center_errors_mm"][0]))
    loo_rms = float(np.sqrt(np.mean(np.square(loo_errs))))
    loo_max = float(max(loo_errs))
    passed = bool(
        loo_rms <= GATE_RMS_MM
        and loo_max <= GATE_MAX_MM
        and fit_all["train"]["corner_rms_px"] <= GATE_CORNER_PX
    )
    return {
        "candidate": dict(
            candidate,
            mode="powered_midpoint_combined",
            desk_from_base=fit_all["desk_from_base"],
            carrier_from_tag=fit_all["carrier_from_tag"],
            condition=fit_all["condition"],
            train=fit_all["train"],
            train_loocv={
                "n": len(loo_errs),
                "center_errors_mm": loo_errs,
                "center_rms_mm": loo_rms,
                "center_max_mm": loo_max,
            },
        ),
        "total_poses": len(all_rows),
        "loo_rms_mm": loo_rms,
        "loo_max_mm": loo_max,
        "corner_rms_px": float(fit_all["train"]["corner_rms_px"]),
        "promotion_passed": passed,
    }


def promote_combined_from_validation(val_path: Path, out_path: Path = OFFICIAL_REG_PATH) -> dict:
    """Refit on 09C train + 09D holdout combined, verify LOOCV, and promote."""
    val_data = json.loads(val_path.read_text(encoding="utf-8"))
    cand = val_data["meta"]["candidate"]
    _, poses, hashes = ar.geometry()
    if hashes != cand["inputs"]:
        raise ValueError("当前桌面标定与验证记录输入哈希不一致")

    comb = fit_combined_registration(cand, val_data["holdout"], poses)
    if not comb["promotion_passed"]:
        raise ValueError(
            f"联合重拟合 LOOCV ({comb['loo_rms_mm']:.2f} mm, max {comb['loo_max_mm']:.2f} mm, "
            f"px {comb['corner_rms_px']:.2f}) 未通过门槛，未覆盖正式标定"
        )
    return promote_registration(
        comb["candidate"],
        val_data["validation"],
        val_path.name,
        out_path=out_path,
        extra_meta={"combined_pose_count": comb["total_poses"]},
    )


class ValidationRecorder:
    """Passive stereo recorder with live AR overlay for 09D independent powered validation."""

    def __init__(self, root, shared, ready, finished, paused, meta):
        self.root = root
        self.shared, self.ready, self.finished, self.paused = shared, ready, finished, paused
        self.meta = meta
        self.candidate = meta["candidate"]
        self.arm = kin.Arm()
        self.caps = []
        self.path = POWERED_DIR / ("reg_validation_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
        self.rows: list[dict] = []
        self.data = {
            "mode": "powered_registration_validation",
            "meta": meta,
            "holdout": self.rows,
        }
        self.history = collections.deque(maxlen=60)
        self.active = False
        self.result_summary = ""

        root.title("09D   通电外参独立验证 (含实时 AR 重投影)   ·   手只操作主臂")
        panel = ttk.Frame(root, padding=10)
        panel.pack()
        self.title = ttk.Label(panel, text="双目启动中…", font=("Microsoft YaHei UI", 13, "bold"))
        self.title.pack(anchor="w")
        self.video = ttk.Label(panel)
        self.video.pack()
        self.state = ttk.Label(panel, text="等待双目（绿框=视觉检出，青框=3D模型实时预测）", padding=(0, 6))
        self.state.pack(anchor="w")
        self.note = ttk.Label(panel, text="请先查看终端核对主从姿态。", font=("Microsoft YaHei UI", 11, "bold"), wraplength=880)
        self.note.pack(anchor="w")
        self.guide = ttk.Label(
            panel,
            text=f"空格开关自动采集 | 退格撤销上一组 | Esc 暂停并稳住从臂 | 满 {VAL_COUNT} 组自动合并精拟合+LOOCV 并锁定标定（采满 {EARLY_FINISH_MIN} 组也可按 Enter 提前结算）",
            wraplength=880,
        )
        self.guide.pack(anchor="w", pady=5)
        self.done = False
        root.bind("<space>", self.toggle)
        root.bind("<BackSpace>", self.undo)
        root.bind("<Return>", self.early_finish)
        root.bind("<Escape>", self.hold)
        root.protocol("WM_DELETE_WINDOW", self.hold)
        root.after(100, self.start)
        root.report_callback_exception = self.error

    def hold(self, event=None):
        self.active = False
        self.history.clear()
        self.paused.set()
        self.note.configure(text="已请求暂停跟随（未卸力）。将主臂对齐后按 R 恢复，或放稳后在终端 Ctrl+C 退出。")
        self.root.bind("<r>", self.resume)
        self.root.bind("<R>", self.resume)

    def resume(self, event=None):
        self.paused.clear()

    def undo(self, event=None):
        if 0 < len(self.rows) < VAL_COUNT and not self.done:
            self.rows.pop()
            self.history.clear()
            self.active = False
            save(self.path, self.data)
            self.note.configure(text=f"已撤销上一组，当前 {len(self.rows)} / {VAL_COUNT} 组，按空格继续采集。")

    def early_finish(self, event=None):
        if not self.done and len(self.rows) >= EARLY_FINISH_MIN:
            self._finalize_batch()

    def error(self, typ, exc, tb):
        self.paused.set()
        POWERED_DIR.mkdir(parents=True, exist_ok=True)
        self.path.with_suffix(".log").write_text("".join(traceback.format_exception(typ, exc, tb)), encoding="utf-8")
        traceback.print_exception(typ, exc, tb)
        self.root.destroy()

    def toggle(self, event=None):
        if not self.done and len(self.rows) < VAL_COUNT and not self.paused.is_set() and self.shared[0] > 0:
            self.active = not self.active
            self.history.clear()
            self.note.configure(text="自动采集中，请慢移主臂并在抓取区停稳 1 秒。" if self.active else "已暂停采点，主从仍跟随。")

    def start(self):
        self.planes, self.poses, hashes = ar.geometry()
        if hashes != self.candidate["inputs"]:
            raise ValueError("桌面标定或模型与候选外参不一致")
        for role in ar.ROLES:
            self.caps.append(loc.open_camera(role)[0])
        self.tick()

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

        views, pts, labels = zip(*(inspect_frame(im, p) for im, p in zip(images, self.planes)))
        views = list(views)

        # Live AR reprojection of predicted ID 46 from current follower encoders
        live_err_txt = ""
        if stamp > 0 and age <= 0.25:
            q_obs = values[13:18]
            pred_3d, proj_uvs = project_ar_tag_corners(q_obs, self.candidate, self.planes, self.poses, self.arm)
            for view, uv in zip(views, proj_uvs):
                cv.polylines(view, [uv.round().astype(np.int32)], True, (255, 220, 0), 2, cv.LINE_AA)
            if all(p is not None for p in pts):
                tag = loc.solve_servo_tag_stereo(pts[0], self.poses[0], pts[1], self.poses[1])
                if tag is not None:
                    live_err = float(np.linalg.norm(pred_3d.mean(0) - tag["center_xyz_mm"]))
                    live_err_txt = f"    实时 AR 误差 {live_err:.2f} mm"

        rgb = cv.cvtColor(cv.resize(np.hstack(views), (896, 336)), cv.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video.configure(image=photo)
        self.video.image = photo
        self.ready.set()
        self.state.configure(text=f"世界 1 {labels[0]}   |   世界 2 {labels[1]}   (绿=实测 青=模型预测){live_err_txt}")

        n = len(self.rows)
        if not stamp:
            self.title.configure(text="09D   等待启动   ·   请在终端核对主从姿态")
            self.note.configure(text="当前尚未跟随。按终端提示确认后，回本窗口按空格采点。")
        elif self.paused.is_set() or age > 0.2:
            self.active = False
            self.history.clear()
            self.title.configure(text="暂停或数据中断   ·   检查终端，不要触碰从臂")
            self.note.configure(text="请将主臂对齐后在此按 R 恢复，再按空格继续采点。")
            self.root.bind("<r>", self.resume)
            self.root.bind("<R>", self.resume)
        elif not self.done and n < VAL_COUNT:
            hint = POSE_HINTS[min(n, len(POSE_HINTS) - 1)]
            self.title.configure(
                text=f"09D 独立验证与全区标定   ·   {n} / {VAL_COUNT}   {'自动采集' if self.active else '空格开始'}   建议: {hint}"
            )
            if not self.active:
                self.note.configure(text="只操作主臂，手离开从臂。按空格开启自动采集。")
            elif any(p is None for p in pts):
                self.history.clear()
                self.note.configure(text="让两台相机同时看到 ID 46，避免遮挡或俯角过大。")
            elif not self.history or stamp > self.history[-1][0]:
                if self.history and stamp - self.history[-1][0] > 0.3:
                    self.history.clear()
                packet = dict(leader=values[1:7], sent=values[7:13], observed=values[13:19], frame_age_s=age)
                self.history.append((stamp, packet["observed"][:5], np.stack(pts), packet))
                while stamp - self.history[0][0] > 1.15:
                    self.history.popleft()
                row, msg = powered_samples.stationary(self.history, self.poses, self.rows)
                self.note.configure(text=msg)
                if row:
                    self.accept(row)
        else:
            self.title.configure(text=f"{n} / {VAL_COUNT} 已完成   ·   请用主臂放稳从臂后，在终端按 Ctrl+C 卸力")
            self.note.configure(text=self.result_summary)

        self.root.after(25, self.tick)

    def accept(self, row: dict):
        self.rows.append(row)
        self.history.clear()
        save(self.path, self.data)
        self.root.bell()
        if len(self.rows) >= VAL_COUNT:
            self._finalize_batch()

    def _finalize_batch(self):
        self.active = False
        self.done = True
        self.note.configure(text=f"正在计算 09C 独立验证与 {len(self.rows) + 8} 点合并 LOOCV 精拟合，请稍候…")
        self.root.update_idletasks()
        ev = evaluate_registration(self.candidate, self.rows, self.poses)
        comb = fit_combined_registration(self.candidate, self.rows, self.poses)
        self.data["validation"] = ev
        self.data["combined_refit"] = {
            "total_poses": comb["total_poses"],
            "train_rms_mm": comb["candidate"]["train"]["center_rms_mm"],
            "loo_rms_mm": comb["loo_rms_mm"],
            "loo_max_mm": comb["loo_max_mm"],
            "corner_rms_px": comb["corner_rms_px"],
            "promotion_passed": comb["promotion_passed"],
        }
        h = ev["holdout"]
        if comb["promotion_passed"]:
            promote_registration(
                comb["candidate"],
                ev,
                self.path.name,
                extra_meta={"combined_pose_count": comb["total_poses"]},
            )
            self.data["promoted_to"] = str(OFFICIAL_REG_PATH)
            self.result_summary = (
                f"通过并锁定正式标定！旧 8 点独立验 {len(self.rows)} 新点 RMS {h['center_rms_mm']:.2f} mm；"
                f"合并 {comb['total_poses']} 点精拟合 LOOCV {comb['loo_rms_mm']:.2f} mm (最大 {comb['loo_max_mm']:.2f} mm, "
                f"角点 {comb['corner_rms_px']:.2f} px) -> calibration/arm_registration.json"
            )
        elif ev["promotion_passed"]:
            promote_registration(self.candidate, ev, self.path.name)
            self.data["promoted_to"] = str(OFFICIAL_REG_PATH)
            self.result_summary = (
                f"原 8 点候选通过独立验证 (RMS {h['center_rms_mm']:.2f} mm, 角点 {h['corner_rms_px']:.2f} px) -> "
                "已锁定 calibration/arm_registration.json"
            )
        else:
            self.data["promoted_to"] = None
            self.result_summary = (
                f"未通过门槛：旧 8 点独立验 RMS {h['center_rms_mm']:.2f} mm，合并 {comb['total_poses']} 点 LOOCV "
                f"{comb['loo_rms_mm']:.2f} mm (最大 {comb['loo_max_mm']:.2f} mm, 角点 {comb['corner_rms_px']:.2f} px)。"
                "记录已保存，未覆盖正式标定。"
            )
        save(self.path, self.data)
        self.root.bell()


def preview_validation(shared, ready, finished, paused, meta):
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    root = tk.Tk()
    recorder = ValidationRecorder(root, shared, ready, finished, paused, meta)
    try:
        root.mainloop()
    finally:
        paused.set()
        for c in recorder.caps:
            c.release()


def run_live() -> None:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    session_start = time.time()
    cfg = vp.load_preflight()
    candidate = build_candidate_registration(write_file=True)
    print(
        f"已从 {candidate['source_09c']} 生成通电候选外参："
        f"拟合 RMS {candidate['train']['center_rms_mm']:.2f} mm | "
        f"LOOCV {candidate['train_loocv']['center_rms_mm']:.2f} mm | "
        f"角点 {candidate['train']['corner_rms_px']:.2f} px"
    )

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
        print("正在连接主臂 COM9 与从臂 COM8（从臂暂不上力）…")
        leader.connect(calibrate=False)
        leader_rb = vp.verify_bus_calibration(leader.bus, cfg["leader_cached"], "主臂 COM9")
        follower.bus.connect()
        follower_rb = vp.verify_bus_calibration(follower.bus, cfg["follower_cached"], "从臂 COM8")

        meta = {
            "candidate": candidate,
            "follower": {"port": cfg["ports"]["follower"], "id": cfg["ids"]["follower"], "readback": follower_rb},
            "leader": {"port": cfg["ports"]["leader"], "id": cfg["ids"]["leader"], "readback": leader_rb},
            "timestamp": datetime.now().astimezone().isoformat(),
        }

        print("正在启动 09D 双目验证窗口（含实时青框 AR 重投影）…")
        proc = mp.Process(target=preview_validation, args=(shared, ready, finished, paused, meta))
        proc.start()

        deadline = time.monotonic() + 25.0
        while not ready.wait(0.05):
            if not proc.is_alive():
                raise RuntimeError("09D 预览窗口启动失败，请检查相机占用与 diagnostics/powered/*.log")
            if time.monotonic() > deadline:
                raise RuntimeError("等待 09D 预览窗口超时")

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
                print("预览窗处于暂停状态，请在预览窗按 R 后再按 Enter。")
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

        print(f"09D 跟随已开启！请切到预览窗按空格采 {VAL_COUNT} 组新姿态（覆盖低位/俯抓/红积木侧/胶带圈/腕转，注意观察青框与绿框重合度）。")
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
        print("\n收到 Ctrl+C，正在关闭预览并卸载从臂力矩…")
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

        recent = sorted(
            (p for p in POWERED_DIR.glob("reg_validation_*.json") if p.stat().st_mtime >= session_start - 1.0),
            key=lambda p: p.stat().st_mtime,
        )
        for p in recent:
            d = json.loads(p.read_text(encoding="utf-8"))
            print(f"\n已保存 09D 记录: {p} ({len(d.get('holdout', []))} / {VAL_COUNT} 组)")
            if "validation" in d:
                h = d["validation"]["holdout"]
                print(
                    f"  独立验证(旧8点->新{h['n']}点): 3D RMS={h['center_rms_mm']:.2f} mm, "
                    f"XY={d['validation']['xy_rms_mm']:.2f} mm, Z={d['validation']['z_rms_mm']:.2f} mm, "
                    f"MAX={h['center_max_mm']:.2f} mm, px={h['corner_rms_px']:.2f}"
                )
            if "combined_refit" in d:
                cb = d["combined_refit"]
                print(
                    f"  合并精拟合({cb['total_poses']}点): train={cb['train_rms_mm']:.2f} mm, "
                    f"LOOCV={cb['loo_rms_mm']:.2f} mm, MAX={cb['loo_max_mm']:.2f} mm, px={cb['corner_rms_px']:.2f}"
                )
            print(f"  正式标定落盘: {d.get('promoted_to') or '未通过门槛，未覆盖'}")


def self_test() -> None:
    cand = build_candidate_registration(write_file=True)
    assert abs(cand["train"]["center_rms_mm"] - 1.02) < 0.05, cand["train"]
    assert abs(cand["train_loocv"]["center_rms_mm"] - 1.90) < 0.05, cand["train_loocv"]
    assert cand["train"]["corner_rms_px"] < 1.5

    planes, poses, _ = ar.geometry()
    src_data = json.loads(latest_09c_source().read_text(encoding="utf-8"))
    sample_6 = src_data["holdout"][:6]

    ev_pass = evaluate_registration(cand, sample_6, poses)
    assert ev_pass["promotion_passed"] is True
    assert ev_pass["holdout"]["center_rms_mm"] < 1.5

    # Verify promotion gate rejects perturbed poses (+8 mm shift)
    bad_rows = []
    for r in sample_6:
        pts = np.asarray(r["corners_mm"], dtype=float) + np.array([0.0, 0.0, 8.0])
        bad_rows.append(dict(r, corners_mm=pts.tolist()))
    ev_fail = evaluate_registration(cand, bad_rows, poses)
    assert ev_fail["promotion_passed"] is False

    # Verify live AR projection produces valid pixel coords in (640, 480)
    pts_3d, proj_uvs = project_ar_tag_corners(sample_6[0]["q_deg"], cand, planes, poses)
    assert pts_3d.shape == (4, 3) and len(proj_uvs) == 2
    for uv in proj_uvs:
        assert uv.shape == (4, 2) and np.isfinite(uv).all()

    # Verify combined refit + LOOCV helper (using existing 09C rows twice for fast sanity test)
    comb = fit_combined_registration(cand, sample_6[:4], poses)
    assert comb["total_poses"] == 12 and comb["promotion_passed"] is True and comb["loo_rms_mm"] < 2.0
    assert len(POSE_HINTS) == VAL_COUNT == 20

    # Verify picklability for Windows multiprocessing spawn
    assert len(pickle.dumps(preview_validation)) > 0

    print(
        f"09D SELFTEST OK: target={VAL_COUNT} poses | candidate={CANDIDATE_PATH.name} | "
        f"fit_rms={cand['train']['center_rms_mm']:.2f} mm, px={cand['train']['corner_rms_px']:.2f}, "
        f"loocv={cand['train_loocv']['center_rms_mm']:.2f} mm | combined_loocv_test={comb['loo_rms_mm']:.2f} mm | ar_proj=OK"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-only", action="store_true", help="仅从最新 09C 采样生成候选外参 JSON（不连接硬件）")
    parser.add_argument("--promote-combined", type=Path, help="基于指定 09D 验证文件执行 09C+09D 联合重拟合并落盘正式标定")
    parser.add_argument("--self-test", action="store_true", help="离线自检（不打开串口和相机，不写入正式标定）")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.fit_only:
        c = build_candidate_registration(write_file=True)
        print(
            f"Saved {CANDIDATE_PATH}: fit={c['train']['center_rms_mm']:.2f} mm, "
            f"loocv={c['train_loocv']['center_rms_mm']:.2f} mm, px={c['train']['corner_rms_px']:.2f}"
        )
    elif args.promote_combined:
        out = promote_combined_from_validation(args.promote_combined)
        print(f"Promoted combined registration to {OFFICIAL_REG_PATH}: loocv={out['train_loocv']['center_rms_mm']:.2f} mm")
    else:
        run_live()


if __name__ == "__main__":
    mp.freeze_support()
    main()
