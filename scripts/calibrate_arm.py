"""SO-101 | 机械臂手眼标定与夹爪舵机二维码（ID 46）标定工具。

仅在交互采点时读取从臂编码器与可选锁力维持当前位置，绝不自动驱臂运动。
  python calibrate_arm.py --mode offset
  python calibrate_arm.py --mode map
  python calibrate_arm.py --mode preview
  python calibrate_arm.py --fit-from ../calibration/arm_map_samples.json
  python calibrate_arm.py --self-test
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

LOCAL_DIR = Path(__file__).resolve().parent
GEORASP_DIR = LOCAL_DIR.parent
REPO_ROOT = GEORASP_DIR.parent
if str(LOCAL_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_DIR))

from locate import (  # noqa: E402
    compute_tcp_from_tag,
    SERVO_TAG_MM,
    locate_from_plane,
    open_camera,
    run_dual_planes,
    solve_plane_pose,
    solve_servo_tag_monocular,
    solve_servo_tag_stereo,
)

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
ALL_JOINTS = ARM_JOINTS + ["gripper"]


def read_follower_port(devices_yaml: Path = REPO_ROOT / "configs" / "00-devices.yaml") -> str:
    """从项目共享设备配置中读取 follower_port，默认 fallback 为 COM8。"""
    text = Path(devices_yaml).read_text(encoding="utf-8")
    m = re.search(r"^\s*follower_port\s*:\s*([^\s#]+)", text, flags=re.M)
    if not m:
        raise ValueError(f"follower_port not found in {devices_yaml}")
    return m.group(1).strip()


class SafeFollowerReader:
    """只读从臂关节角 + 安全锁力/卸力封装；连接后立即卸力，退出前必卸力。"""

    def __init__(self, port: str, robot_id: str = "my_awesome_follower_arm"):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self.port = port
        self.robot_id = robot_id
        self.holding = False
        cfg = SO101FollowerConfig(
            port=port,
            id=robot_id,
            use_degrees=True,
            disable_torque_on_disconnect=True,
        )
        self.robot = SO101Follower(cfg)

    def connect(self) -> None:
        self.robot.connect(calibrate=False)
        self.robot.bus.disable_torque()
        self.holding = False

    def read_joints(self) -> dict[str, float]:
        pos = self.robot.bus.sync_read("Present_Position", num_retry=self.robot.config.num_read_retries)
        return {name: round(float(pos[name]), 3) for name in ALL_JOINTS}

    def set_hold(self, enable: bool) -> None:
        if enable:
            cur = self.robot.bus.sync_read("Present_Position", num_retry=self.robot.config.num_read_retries)
            self.robot.bus.sync_write("Goal_Position", cur)
            self.robot.bus.enable_torque()
            self.holding = True
        else:
            self.robot.bus.disable_torque()
            self.holding = False

    def close(self) -> None:
        try:
            if self.robot.is_connected:
                self.robot.bus.disable_torque()
                self.holding = False
                self.robot.disconnect()
        except Exception:
            pass


def solve_tcp_offset(samples: list[dict]) -> dict:
    """由多组“夹住积木时的舵机码位姿 + 积木中心 3D 坐标”求夹头刚体偏置。"""
    if not samples:
        raise ValueError("Need at least 1 offset sample")
    offsets = []
    wrist_flex_vals = []
    wrist_roll_vals = []
    for s in samples:
        block_xyz = np.asarray(s["block_xyz_mm"], dtype=np.float64)
        tag_xyz = np.asarray(s["tag_xyz_mm"], dtype=np.float64)
        R_tag = np.asarray(s["R_desk_tag"], dtype=np.float64)
        off = R_tag.T @ (block_xyz - tag_xyz)
        offsets.append(off)
        joints = s.get("joints_deg") or {}
        if "wrist_flex" in joints:
            wrist_flex_vals.append(float(joints["wrist_flex"]))
        if "wrist_roll" in joints:
            wrist_roll_vals.append(float(joints["wrist_roll"]))

    arr = np.asarray(offsets, dtype=np.float64)
    mean_off = arr.mean(axis=0)
    std_off = arr.std(axis=0)
    doc = {
        "version": 1,
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "sample_count": len(samples),
        "offset_in_tag_mm": mean_off.round(3).tolist(),
        "std_mm": std_off.round(3).tolist(),
        "per_sample_offsets_mm": arr.round(3).tolist(),
    }
    if wrist_flex_vals or wrist_roll_vals:
        doc["reference_grasp_wrist_deg"] = {
            "wrist_flex": round(float(np.mean(wrist_flex_vals)), 2) if wrist_flex_vals else None,
            "wrist_roll": round(float(np.mean(wrist_roll_vals)), 2) if wrist_roll_vals else None,
        }
    return doc


def _quad_features(xn: np.ndarray) -> np.ndarray:
    x, y, z = xn[:, 0], xn[:, 1], xn[:, 2]
    return np.column_stack([
        np.ones(len(xn), dtype=np.float64),
        x, y, z,
        x * x, y * y, z * z,
        x * y, x * z, y * z,
    ])


def _fit_quad(xn: np.ndarray, q: np.ndarray, ridge: float) -> np.ndarray:
    phi = _quad_features(xn)
    n_feat = phi.shape[1]
    reg = ridge * np.eye(n_feat, dtype=np.float64)
    return np.linalg.solve(phi.T @ phi + reg, phi.T @ q)


def _eval_quad(xn: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return _quad_features(xn) @ weights


def _rbf_kernel(x1: np.ndarray, x2: np.ndarray, eps: float) -> np.ndarray:
    diff = x1[:, None, :] - x2[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    return np.sqrt(r2 + eps * eps)


def _fit_rbf(xn: np.ndarray, q: np.ndarray, eps: float = 1.0, ridge: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    n = len(xn)
    K = _rbf_kernel(xn, xn, eps) + ridge * np.eye(n, dtype=np.float64)
    P = np.column_stack([np.ones(n, dtype=np.float64), xn])
    Z = np.zeros((4, 4), dtype=np.float64)
    A_mat = np.block([[K, P], [P.T, Z]])
    rhs = np.vstack([q, np.zeros((4, q.shape[1]), dtype=np.float64)])
    try:
        sol = np.linalg.solve(A_mat, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A_mat, rhs, rcond=None)[0]
    return sol[:n], sol[n:]


def _eval_rbf(xn: np.ndarray, centers: np.ndarray, w: np.ndarray, poly_a: np.ndarray, eps: float) -> np.ndarray:
    K = _rbf_kernel(xn, centers, eps)
    P = np.column_stack([np.ones(len(xn), dtype=np.float64), xn])
    return K @ w + P @ poly_a


def fit_handeye_model(samples: list[dict], ridge: float = 1e-4, rbf_eps: float = 1.0) -> dict:
    """用纯 NumPy 拟合 Quadratic 与 Multiquadric-RBF 两种 3D->5轴逆映射，并以 LOOCV 自动择优。"""
    if len(samples) < 10:
        raise ValueError(f"Need at least 10 mapping samples, got {len(samples)}")
    X = np.asarray([s["tcp_xyz_mm"] for s in samples], dtype=np.float64)
    Q = np.asarray([[s["joints_deg"][j] for j in ARM_JOINTS] for s in samples], dtype=np.float64)

    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1.0)
    Xn = (X - mean) / std

    n = len(samples)
    loo_quad = np.zeros_like(Q)
    loo_rbf = np.zeros_like(Q)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        X_tr, Q_tr = Xn[mask], Q[mask]
        X_te = Xn[i:i + 1]

        wq = _fit_quad(X_tr, Q_tr, ridge=ridge)
        loo_quad[i] = _eval_quad(X_te, wq)[0]

        wr, ar = _fit_rbf(X_tr, Q_tr, eps=rbf_eps, ridge=ridge)
        loo_rbf[i] = _eval_rbf(X_te, X_tr, wr, ar, eps=rbf_eps)[0]

    def metrics(pred: np.ndarray) -> dict:
        err = np.abs(pred - Q)
        return {
            "per_joint_mae_deg": np.round(err.mean(axis=0), 3).tolist(),
            "overall_mae_deg": round(float(err.mean()), 3),
            "overall_rms_deg": round(float(np.sqrt(np.mean(err * err))), 3),
        }

    m_quad = metrics(loo_quad)
    m_rbf = metrics(loo_rbf)
    recommended = "rbf" if m_rbf["overall_rms_deg"] <= m_quad["overall_rms_deg"] else "quadratic"

    w_quad_full = _fit_quad(Xn, Q, ridge=ridge)
    w_rbf_full, a_rbf_full = _fit_rbf(Xn, Q, eps=rbf_eps, ridge=ridge)

    return {
        "version": 1,
        "created_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "joint_names": ARM_JOINTS,
        "sample_count": n,
        "recommended_model": recommended,
        "norm_mean_mm": mean.round(4).tolist(),
        "norm_std_mm": std.round(4).tolist(),
        "loocv": {
            "quadratic": m_quad,
            "rbf": m_rbf,
        },
        "quadratic": {
            "ridge": ridge,
            "weights": w_quad_full.tolist(),
        },
        "rbf": {
            "eps": rbf_eps,
            "ridge": ridge,
            "centers_norm": Xn.tolist(),
            "weights": w_rbf_full.tolist(),
            "poly_weights": a_rbf_full.tolist(),
        },
        "samples": samples,
    }


def predict_joints(model_doc: dict, target_xyz_mm: np.ndarray, method: str | None = None) -> np.ndarray:
    """用标定好的手眼映射预测目标夹头 3D 坐标对应的 5 轴关节角（度）。"""
    method = method or model_doc["recommended_model"]
    mean = np.asarray(model_doc["norm_mean_mm"], dtype=np.float64)
    std = np.asarray(model_doc["norm_std_mm"], dtype=np.float64)
    x = np.asarray(target_xyz_mm, dtype=np.float64).reshape(1, 3)
    xn = (x - mean) / std
    if method == "quadratic":
        w = np.asarray(model_doc["quadratic"]["weights"], dtype=np.float64)
        return _eval_quad(xn, w)[0]
    if method == "rbf":
        rb = model_doc["rbf"]
        return _eval_rbf(
            xn,
            np.asarray(rb["centers_norm"], dtype=np.float64),
            np.asarray(rb["weights"], dtype=np.float64),
            np.asarray(rb["poly_weights"], dtype=np.float64),
            float(rb["eps"]),
        )[0]
    raise ValueError(f"Unknown model method: {method}")


def numerical_jacobian_dq_dxyz(
    model_doc: dict,
    xyz_mm: np.ndarray,
    step_mm: float = 2.0,
    method: str | None = None,
) -> np.ndarray:
    """中心差分计算 5x3 数值雅可比矩阵 dq/dxyz（度/毫米），用于悬停闭环微调。"""
    base = np.asarray(xyz_mm, dtype=np.float64).reshape(3)
    jac = np.zeros((len(ARM_JOINTS), 3), dtype=np.float64)
    for axis in range(3):
        delta = np.zeros(3, dtype=np.float64)
        delta[axis] = step_mm
        q_plus = predict_joints(model_doc, base + delta, method=method)
        q_minus = predict_joints(model_doc, base - delta, method=method)
        jac[:, axis] = (q_plus - q_minus) / (2.0 * step_mm)
    return jac


def run_gui(args) -> int:
    plane_w = json.loads(args.world_plane.read_text(encoding="utf-8"))
    plane_a = json.loads(args.aux_plane.read_text(encoding="utf-8"))
    pose_w = solve_plane_pose(plane_w)
    if pose_w is None:
        raise RuntimeError(f"Missing intrinsics or reference tags in {args.world_plane}")

    tcp_offset_mm = None
    if args.mode in ("map", "preview") and args.tcp_offset.exists():
        tcp_offset_mm = np.asarray(
            json.loads(args.tcp_offset.read_text(encoding="utf-8"))["offset_in_tag_mm"], dtype=np.float64
        )
    elif args.mode == "map":
        raise FileNotFoundError(
            f"Map mode requires {args.tcp_offset} first. Run --mode offset before --mode map."
        )

    out_path = args.out or (
        GEORASP_DIR / "calibration" / ("arm_tcp_offset.json" if args.mode == "offset" else "arm_handeye.json")
    )
    log_path = args.samples_log or (
        GEORASP_DIR / "calibration" / ("arm_offset_samples.json" if args.mode == "offset" else "arm_map_samples.json")
    )

    arm = None
    if args.mode in ("offset", "map"):
        port = args.port or read_follower_port()
        arm = SafeFollowerReader(port=port, robot_id=args.robot_id)
        arm.connect()

    cap_w, _ = open_camera("world")

    root = tk.Tk()
    root.title(f"SO-101 | 机械臂手眼标定 ({args.mode}, servo ID {args.servo_tag_id})")
    root.resizable(False, False)

    video_label = tk.Label(root, bd=0)
    video_label.pack()

    ctrl = ttk.Frame(root, padding=6)
    ctrl.pack(fill="x")

    btn_hold = ttk.Button(ctrl, text="锁力/卸力 (H)")
    btn_block = ttk.Button(ctrl, text="1. 先记积木坐标 (B)")
    btn_sample = ttk.Button(ctrl, text="采一个标定点 (Space)")
    btn_undo = ttk.Button(ctrl, text="撤回上一点 (BackSpace)")
    btn_solve = ttk.Button(ctrl, text="计算并保存标定 (Enter)")

    if arm is not None:
        btn_hold.pack(side="left", padx=4)
    if args.mode == "offset":
        btn_block.pack(side="left", padx=4)
    if args.mode in ("offset", "map"):
        btn_sample.pack(side="left", padx=4)
        btn_undo.pack(side="left", padx=4)
        btn_solve.pack(side="left", padx=4)

    status_var = tk.StringVar(value="就绪：请先移开手臂或用 Space 采点")
    joints_var = tk.StringVar(value="关节角: --")
    ttk.Label(root, textvariable=joints_var, padding=(8, 2)).pack(fill="x")
    ttk.Label(root, textvariable=status_var, padding=(8, 2, 8, 6)).pack(fill="x")

    existing_samples: list[dict] = []
    if args.mode in ("offset", "map") and log_path.exists():
        try:
            existing_samples = json.loads(log_path.read_text(encoding="utf-8"))
        except Exception:
            existing_samples = []

    state = {
        "closed": False,
        "paused_cam": False,
        "samples": existing_samples,
        "pending_block": None,
        "last_joints": None,
        "flash_until": 0.0,
    }

    def save_log():
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(state["samples"], indent=2, ensure_ascii=False), encoding="utf-8")

    def close(_event=None):
        if not state["closed"]:
            state["closed"] = True
            root.quit()
            root.destroy()

    def toggle_hold(_event=None):
        if arm is None:
            return
        arm.set_hold(not arm.holding)
        status_var.set("当前状态: HOLDING (锁力稳态，可放开双手)" if arm.holding else "当前状态: FREE (已卸力，可手动移动从臂)")

    def _dual_capture_once() -> dict:
        nonlocal cap_w
        state["paused_cam"] = True
        cap_w.release()
        try:
            return run_dual_planes(
                args.world_plane,
                args.aux_plane,
                block_height_mm=args.block_height_mm,
                ring_height_mm=args.ring_height_mm,
                servo_tag_id=args.servo_tag_id,
                servo_tag_mm=args.servo_tag_mm,
                tcp_offset_mm=tcp_offset_mm,
            )
        finally:
            cap_w, _ = open_camera("world")
            state["paused_cam"] = False

    def record_block_before_grasp(_event=None):
        if args.mode != "offset":
            return
        try:
            dual = _dual_capture_once()
            objs = dual.get("objects", {})
            if args.target_color == "auto":
                cands = [(k, objs[k]) for k in ("green_block", "red_block", "blue_block") if k in objs]
                if not cands:
                    status_var.set("未检测到任何积木，请把积木放好并移开机械臂再按 B")
                    return
                chosen_name, chosen = cands[0]
            else:
                chosen_name = f"{args.target_color}_block"
                if chosen_name not in objs:
                    status_var.set(f"未检测到 {chosen_name}，请移开遮挡再按 B")
                    return
                chosen = objs[chosen_name]
            state["pending_block"] = {"name": chosen_name, "xyz_mm": chosen["xyz_mm"]}
            status_var.set(f"已锁定 {chosen_name} 3D 坐标 {chosen['xyz_mm']}，现在请让从臂夹住该积木后按 Space")
        except Exception as ex:
            status_var.set(f"双目读取积木失败: {ex}")

    def capture_sample(_event=None):
        if arm is None:
            return
        if args.mode == "offset" and state["pending_block"] is None:
            status_var.set("offset 模式请先移开手臂按 B 记录积木坐标，再夹住积木按 Space")
            return
        try:
            joints = arm.read_joints()
            dual = _dual_capture_once()
            st = dual.get("servo_tag")
            if st is None:
                status_var.set(f"双目均未检测到舵机码 ID {args.servo_tag_id}，请微调角度后再试")
                return
            if args.mode == "offset":
                sample = {
                    "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                    "block_name": state["pending_block"]["name"],
                    "block_xyz_mm": state["pending_block"]["xyz_mm"],
                    "tag_xyz_mm": st["xyz_mm"],
                    "R_desk_tag": st["R_desk_tag"],
                    "tag_method": st["method"],
                    "joints_deg": joints,
                }
                state["samples"].append(sample)
                state["pending_block"] = None
                save_log()
                status_var.set(f"已采第 {len(state['samples'])} 组偏置样本（{st['method']}），移开积木可按 B 采下一组或 Enter 保存")
            else:
                tcp_xyz = st.get("tcp_xyz_mm")
                if tcp_xyz is None:
                    tcp = compute_tcp_from_tag(
                        {
                            "center_xyz_mm": np.asarray(st["xyz_mm"], dtype=np.float64),
                            "R_desk_tag": np.asarray(st["R_desk_tag"], dtype=np.float64),
                        },
                        tcp_offset_mm,
                    )
                    tcp_xyz = tcp.round(2).tolist()
                sample = {
                    "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                    "tag_xyz_mm": st["xyz_mm"],
                    "tcp_xyz_mm": tcp_xyz,
                    "tag_method": st["method"],
                    "joints_deg": joints,
                }
                state["samples"].append(sample)
                save_log()
                status_var.set(f"已采第 {len(state['samples'])} 组映射点 TCP={tcp_xyz}（建议 >= 12 组），按 Enter 解算")
            state["flash_until"] = cv.getTickCount() / cv.getTickFrequency() + 0.20
        except Exception as ex:
            status_var.set(f"采点失败: {ex}")

    def undo_sample(_event=None):
        if state["samples"]:
            state["samples"].pop()
            save_log()
            status_var.set(f"已撤回，当前剩余 {len(state['samples'])} 组样本")

    def solve_and_save(_event=None):
        try:
            if args.mode == "offset":
                doc = solve_tcp_offset(state["samples"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
                status_var.set(f"已保存 {out_path.name} | offset={doc['offset_in_tag_mm']} std={doc['std_mm']}")
                print(json.dumps(doc, indent=2, ensure_ascii=False))
            elif args.mode == "map":
                doc = fit_handeye_model(state["samples"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
                rec = doc["recommended_model"]
                rms = doc["loocv"][rec]["overall_rms_deg"]
                status_var.set(f"已保存 {out_path.name} | 最优模型={rec} LOOCV_RMS={rms:.2f} deg")
                print(json.dumps({k: v for k, v in doc.items() if k != "samples"}, indent=2, ensure_ascii=False))
        except Exception as ex:
            status_var.set(f"求解失败: {ex}")

    btn_hold.configure(command=toggle_hold)
    btn_block.configure(command=record_block_before_grasp)
    btn_sample.configure(command=capture_sample)
    btn_undo.configure(command=undo_sample)
    btn_solve.configure(command=solve_and_save)

    root.bind("h", toggle_hold)
    root.bind("H", toggle_hold)
    root.bind("b", record_block_before_grasp)
    root.bind("B", record_block_before_grasp)
    root.bind("<space>", capture_sample)
    root.bind("<BackSpace>", undo_sample)
    root.bind("<Return>", solve_and_save)
    root.bind("<Escape>", close)
    root.bind("q", close)
    root.bind("Q", close)
    root.protocol("WM_DELETE_WINDOW", close)

    def tick():
        if state["closed"]:
            return
        try:
            if not state["paused_cam"]:
                ok, frame = cap_w.read()
                if ok and frame is not None and frame.shape[:2] == (480, 640):
                    r, _, proc, _ = locate_from_plane(
                        frame,
                        plane_w,
                        block_height_mm=args.block_height_mm,
                        ring_height_mm=args.ring_height_mm,
                        servo_tag_id=args.servo_tag_id,
                        servo_tag_mm=args.servo_tag_mm,
                        tcp_offset_mm=tcp_offset_mm,
                    )
                    vis = proc.copy()
                    for name, item in r.get("approximate_color_projections", {}).items():
                        u, v = map(int, item["pixel"])
                        cv.circle(vis, (u, v), 4, (255, 255, 255), 1)
                        cv.putText(vis, f"{name[0].upper()} {item['plane_mm']}", (max(4, u - 70), max(38, v - 8)),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv.LINE_AA)
                    st = r.get("servo_tag")
                    if st is not None and st.get("corners_uv"):
                        pts = np.asarray(st["corners_uv"], dtype=np.int32)
                        cv.polylines(vis, [pts], True, (255, 110, 255), 2)
                        cx, cy = pts.mean(axis=0).astype(int)
                        cv.putText(vis, f"ID{st['id']} {st['xyz_mm']}", (max(4, cx - 80), max(38, cy - 10)),
                                   cv.FONT_HERSHEY_SIMPLEX, 0.40, (255, 110, 255), 1, cv.LINE_AA)
                    hold_txt = ("HOLD" if arm.holding else "FREE") if arm is not None else "VIEW"
                    cv.rectangle(vis, (0, 0), (640, 25), (30, 33, 30), -1)
                    cv.putText(
                        vis,
                        f"MODE={args.mode.upper()} | {hold_txt} | Samples={len(state['samples'])} | ID{args.servo_tag_id}={'OK' if st else 'NO'}",
                        (8, 18),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (110, 240, 155) if st else (90, 180, 255),
                        1,
                        cv.LINE_AA,
                    )
                    now_s = cv.getTickCount() / cv.getTickFrequency()
                    if now_s < state["flash_until"]:
                        cv.rectangle(vis, (2, 2), (637, 477), (0, 255, 140), 4)
                    photo = ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(vis, cv.COLOR_BGR2RGB)))
                    video_label.configure(image=photo)
                    video_label.image = photo

            if arm is not None:
                j = arm.read_joints()
                state["last_joints"] = j
                joints_var.set(
                    "关节角(度): "
                    + "  ".join(f"{k.split('_')[-1]}={j[k]:+6.1f}" for k in ALL_JOINTS)
                )
        except Exception as ex:
            status_var.set(f"轮询异常: {ex}")
        if not state["closed"]:
            root.after(40, tick)

    try:
        root.after(20, tick)
        root.mainloop()
    finally:
        cap_w.release()
        if arm is not None:
            arm.close()
    return 0


def run_self_test() -> int:
    """离线自检：舵机码双目/单目位姿重建、偏置求解、18 样本手眼拟合及设备配置读取。"""
    world_plane = json.loads((GEORASP_DIR / "calibration" / "world_plane.json").read_text(encoding="utf-8"))
    aux_plane = json.loads((GEORASP_DIR / "calibration" / "aux_plane.json").read_text(encoding="utf-8"))
    pose_w = solve_plane_pose(world_plane)
    pose_a = solve_plane_pose(aux_plane)
    assert pose_w is not None and pose_a is not None

    # 1. Synthetic 18 mm tilted servo tag ID 46 projected into both calibrated cameras
    tag_mm = 18.0
    s = tag_mm / 2.0
    obj_local = np.array([[-s, s, 0.0], [s, s, 0.0], [s, -s, 0.0], [-s, -s, 0.0]], dtype=np.float64)
    R_true, _ = cv.Rodrigues(np.array([0.18, -0.14, 0.25], dtype=np.float64))
    t_true = np.array([55.0, 12.0, 92.0], dtype=np.float64)
    corners_3d_true = (R_true @ obj_local.T).T + t_true

    pw, _ = cv.projectPoints(corners_3d_true, pose_w["rvec"], pose_w["tvec"], pose_w["K"], np.zeros((1, 5)))
    pa, _ = cv.projectPoints(corners_3d_true, pose_a["rvec"], pose_a["tvec"], pose_a["K"], np.zeros((1, 5)))
    st_stereo = solve_servo_tag_stereo(pw.reshape(4, 2), pose_w, pa.reshape(4, 2), pose_a, tag_size_mm=tag_mm)
    st_mono = solve_servo_tag_monocular(pw.reshape(4, 2), pose_w, tag_size_mm=tag_mm)
    assert st_stereo is not None and st_mono is not None
    err_pos_stereo = float(np.linalg.norm(st_stereo["center_xyz_mm"] - t_true))
    err_pos_mono = float(np.linalg.norm(st_mono["center_xyz_mm"] - t_true))
    err_rot_stereo = float(np.degrees(np.linalg.norm(cv.Rodrigues(st_stereo["R_desk_tag"] @ R_true.T)[0])))
    err_rot_mono = float(np.degrees(np.linalg.norm(cv.Rodrigues(st_mono["R_desk_tag"] @ R_true.T)[0])))
    print(
        f"[self-test 1/4] Servo tag 3D: stereo_pos={err_pos_stereo:.4f}mm rot={err_rot_stereo:.4f}deg | "
        f"mono_pos={err_pos_mono:.4f}mm rot={err_rot_mono:.4f}deg"
    )
    assert err_pos_stereo < 0.1 and err_rot_stereo < 0.2
    assert err_pos_mono < 0.1 and err_rot_mono < 0.2

    # 2. Synthetic 3-sample solve_tcp_offset
    true_offset = np.array([0.0, 58.0, -14.0], dtype=np.float64)
    off_samples = []
    for ang in ([0.1, -0.05, 0.2], [-0.12, 0.08, -0.35], [0.05, 0.10, 0.50]):
        Rm, _ = cv.Rodrigues(np.array(ang, dtype=np.float64))
        tm = np.array([40.0 + ang[0] * 100.0, -10.0 + ang[2] * 60.0, 48.0], dtype=np.float64)
        block_xyz = tm + Rm @ true_offset
        off_samples.append({
            "block_xyz_mm": block_xyz.tolist(),
            "tag_xyz_mm": tm.tolist(),
            "R_desk_tag": Rm.tolist(),
            "joints_deg": {"wrist_flex": 68.0, "wrist_roll": 2.0},
        })
    off_doc = solve_tcp_offset(off_samples)
    off_err = float(np.linalg.norm(np.asarray(off_doc["offset_in_tag_mm"]) - true_offset))
    print(f"[self-test 2/4] TCP offset recovery: est={off_doc['offset_in_tag_mm']} err={off_err:.4f}mm")
    assert off_err < 0.2

    # 3. Synthetic 18-pose smooth 5-DOF mapping -> fit_handeye_model + LOOCV + Jacobian
    rng = np.random.default_rng(7)
    xs = np.linspace(-50.0, 110.0, 3)
    ys = np.linspace(-70.0, 70.0, 3)
    zs = np.array([15.0, 60.0])
    map_samples = []
    def synth_ik(xyz):
        x, y, z = xyz
        return np.array([
            0.35 * y - 0.02 * x + 0.0004 * x * y,
            -0.25 * x + 0.30 * z + 0.0003 * x * x,
            0.22 * x - 0.35 * z + 15.0,
            68.0 - 0.08 * x + 0.05 * z,
            0.35 * y - 0.0002 * y * z,
        ], dtype=np.float64)

    for xv in xs:
        for yv in ys:
            for zv in zs:
                pt = np.array([xv, yv, zv], dtype=np.float64) + rng.normal(0.0, 2.0, size=3)
                q = synth_ik(pt) + rng.normal(0.0, 0.08, size=5)
                map_samples.append({
                    "tcp_xyz_mm": pt.tolist(),
                    "joints_deg": {name: float(val) for name, val in zip(ARM_JOINTS, q)},
                })
    he_doc = fit_handeye_model(map_samples)
    rec = he_doc["recommended_model"]
    mae = he_doc["loocv"][rec]["overall_mae_deg"]
    pred = predict_joints(he_doc, np.array([60.0, 10.0, 25.0]))
    jac = numerical_jacobian_dq_dxyz(he_doc, np.array([60.0, 10.0, 25.0]))
    pred_err = float(np.max(np.abs(pred - synth_ik(np.array([60.0, 10.0, 25.0])))))
    print(f"[self-test 3/4] Hand-eye LOOCV: best={rec} mae={mae:.3f}deg | test_max_err={pred_err:.3f}deg | jac_shape={jac.shape}")
    assert mae < 0.6 and jac.shape == (5, 3) and np.isfinite(jac).all()

    # 4. Verify follower_port config and SO101FollowerConfig import without opening COM8
    from lerobot.robots.so_follower import SO101FollowerConfig

    port = read_follower_port()
    cfg = SO101FollowerConfig(port=port, id="my_awesome_follower_arm", use_degrees=True)
    print(f"[self-test 4/4] Config ready: port={cfg.port}, id={cfg.id} (serial not opened)")
    assert port == "COM8"
    print("SELF-TEST PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("offset", "map", "preview"), default="map", help="标定模式：offset（偏置）/ map（映射）/ preview")
    parser.add_argument("--world-plane", type=Path, default=GEORASP_DIR / "calibration" / "world_plane.json")
    parser.add_argument("--aux-plane", type=Path, default=GEORASP_DIR / "calibration" / "aux_plane.json")
    parser.add_argument("--tcp-offset", type=Path, default=GEORASP_DIR / "calibration" / "arm_tcp_offset.json")
    parser.add_argument("--out", type=Path, help="标定结果 JSON 输出路径")
    parser.add_argument("--samples-log", type=Path, help="采样过程样本 JSON 日志路径")
    parser.add_argument("--fit-from", type=Path, help="从已保存的样本 JSON 离线重算标定模型")
    parser.add_argument("--port", help="从臂串口（默认读取 configs/00-devices.yaml）")
    parser.add_argument("--robot-id", default="my_awesome_follower_arm", help="从臂校准 ID")
    parser.add_argument("--servo-tag-id", type=int, default=46, help="舵机二维码 ID，默认 46")
    parser.add_argument("--servo-tag-mm", type=float, default=SERVO_TAG_MM, help="舵机码黑框边长（mm），默认 %(default)g")
    parser.add_argument("--block-height-mm", type=float, default=30.0, help="色块物理高度（mm），默认 30")
    parser.add_argument("--ring-height-mm", type=float, default=50.0, help="胶带圈物理高度（mm），默认 50")
    parser.add_argument("--target-color", choices=("auto", "red", "green", "blue"), default="auto", help="offset 模式选定积木颜色")
    parser.add_argument("--self-test", action="store_true", help="运行离线手眼标定数学与配置自检")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.fit_from:
        samples = json.loads(args.fit_from.read_text(encoding="utf-8"))
        if samples and "block_xyz_mm" in samples[0]:
            doc = solve_tcp_offset(samples)
            out_path = args.out or (GEORASP_DIR / "calibration" / "arm_tcp_offset.json")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps(doc, indent=2, ensure_ascii=False))
        else:
            doc = fit_handeye_model(samples)
            out_path = args.out or (GEORASP_DIR / "calibration" / "arm_handeye.json")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
            print(json.dumps({k: v for k, v in doc.items() if k != "samples"}, indent=2, ensure_ascii=False))
        return 0

    return run_gui(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, FileNotFoundError, cv.error) as ex:
        print(f"SO-101: {ex}", file=sys.stderr)
        sys.exit(1)
