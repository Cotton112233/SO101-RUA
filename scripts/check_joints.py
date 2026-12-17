"""Step 07: follower telemetry only. Never configure servos or change their torque."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import yaml
from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
MODEL = ROOT / "outputs/diffusion-alignment/20261125-final-105k/so101_new_calib.xml"
NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
LABELS = ("底座旋转", "肩部俯仰", "肘部屈伸", "腕部俯仰", "腕部旋转", "夹爪开度")


def load_config():
    devices = yaml.safe_load((ROOT / "configs/00-devices.yaml").read_text(encoding="utf-8"))
    robot = yaml.safe_load((ROOT / "configs/02-calibrate-follower.yaml").read_text(encoding="utf-8"))["robot"]
    if robot["type"] != "so101_follower":
        raise ValueError("设备配置不是 SO-101 从臂")
    path = Path.home()/".cache/huggingface/lerobot/calibration/robots/so_follower"/(robot["id"]+".json")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if set(cfg) != set(NAMES) or any(cfg[n]["id"] != i for i, n in enumerate(NAMES, 1)):
        raise ValueError("从臂标定文件与预期的六个轴或编号不符")
    if any(not 0 <= c["range_min"] < c["range_max"] <= 4095 for c in cfg.values()):
        raise ValueError("编码器标定范围异常")
    return devices["follower_port"], path, cfg


def model_ranges():
    xml = ET.parse(MODEL)
    joints = xml.findall(".//worldbody//joint")
    if tuple(j.get("name") for j in joints) != NAMES or xml.find("compiler").get("angle") != "radian":
        raise ValueError("模型关节顺序或角度单位不符")
    return {j.get("name"): [math.degrees(float(x)) for x in j.get("range").split()] for j in joints}


class Monitor:
    def __init__(self):
        self.port, self.path, self.cfg = load_config()
        self.model = model_ranges()
        motors = {n: Motor(i, "sts3215", MotorNormMode.RANGE_0_100 if n == "gripper" else MotorNormMode.DEGREES)
                  for i, n in enumerate(NAMES, 1)}
        self.bus = SerialMotorsBus(port=self.port, motors=motors,
                                   calibration={n: MotorCalibration(**self.cfg[n]) for n in NAMES})
        self.meta = {}
        self.frames = []
        self.t0 = None

    def open(self):
        self.bus.connect()  # Bus handshake reads model and firmware, bypassing robot.configure().
        actual = {n: asdict(v) for n, v in self.bus.read_calibration().items()}
        mismatches = {n: {k: [self.cfg[n][k], actual[n][k]]
                          for k in ("id", "range_min", "range_max", "homing_offset")
                          if self.cfg[n][k] != actual[n][k]} for n in NAMES}
        self.meta = dict(port=self.port, calibration_file=str(self.path), model=str(MODEL),
                         timestamp=datetime.now().astimezone().isoformat(), readback=actual,
                         cached=self.cfg, model_deg=self.model, mismatches={n: v for n, v in mismatches.items() if v},
                         firmware={k: self.read(k) for k in ("Firmware_Major_Version", "Firmware_Minor_Version")},
                         model_numbers=self.read("Model_Number"),
                         physical_zero_and_direction_verified=False)
        self.t0 = time.monotonic()

    def read(self, name):
        return self.bus.sync_read(name, normalize=False, num_retry=1)

    def close(self):
        self.bus.disconnect(disable_torque=False)

    def sample(self):
        raw = self.read("Present_Position")
        stamp = time.monotonic() - self.t0
        # Use LeRobot's exact mapping of these same ticks. Axis 6 is percent.
        by_id = self.bus._normalize({self.cfg[n]["id"]: raw[n] for n in NAMES})
        scaled = {n: by_id[self.cfg[n]["id"]] for n in NAMES}
        frame = dict(t_s=round(stamp, 6), raw=raw, units=scaled, torque=self.read("Torque_Enable"))
        self.frames.append(frame)
        return frame

    def status(self, frame, n):
        c = self.cfg[n]
        if n in self.meta["mismatches"]:
            return "参数不符"
        if not c["range_min"] <= frame["raw"][n] <= c["range_max"]:
            return "超标定范围"
        lo, hi = self.model[n]
        if n != "gripper" and not lo <= frame["units"][n] <= hi:
            return "超模型范围"
        return "一致"

    def report(self):
        rows = {}
        for n in NAMES:
            c = self.cfg[n]
            ticks = [f["raw"][n] for f in self.frames]
            q = [f["units"][n] for f in self.frames]
            rows[n] = dict(id=c["id"], unit="%" if n=="gripper" else "deg",
                           mid_ticks=(c["range_max"] + c["range_min"])/2,
                           raw_min=min(ticks), raw_max=max(ticks), median=statistics.median(q),
                           span=max(q)-min(q), torque_values=sorted(set(f["torque"][n] for f in self.frames)),
                           checks=sorted(set(self.status(f, n) for f in self.frames)))
        return dict(**self.meta, samples=len(self.frames), duration_s=self.frames[-1]["t_s"]-self.frames[0]["t_s"],
                    joints=rows, frames=self.frames)

    def save(self):
        dst = PROJECT/"diagnostics"/("joints_"+datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")+".json")
        dst.parent.mkdir(exist_ok=True)
        dst.write_text(json.dumps(self.report(), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        return dst


def snapshot(count):
    reader = Monitor()
    try:
        reader.open()
        for _ in range(count):
            reader.sample()
            time.sleep(0.03)
    finally:
        reader.close()
    print(reader.save())
    print(json.dumps(reader.report()["joints"], ensure_ascii=False, indent=2))
    if reader.meta["mismatches"]:
        print("缓存与舵机读回值不符，暂勿用这些角度做标定", reader.meta["mismatches"])


def gui():
    import tkinter as tk
    from tkinter import messagebox, ttk
    root = tk.Tk()
    root.title("GeoGrasp  /  07   从臂关节检查")
    root.resizable(False, False)
    body = ttk.Frame(root, padding=16)
    body.pack()
    title = tk.StringVar(value="正在读取从臂参数…")
    ttk.Label(body, textvariable=title, font=("Microsoft YaHei UI", 12, "bold")).pack(anchor="w")
    ttk.Label(body, text="只读编码器和力矩状态  ·  不控制电机  ·  不改变零位  ·  退出时保持原有力矩状态",
              padding=(0, 6)).pack(anchor="w")
    cols = ["关节", "原始值", "标定范围", "当前值", "相对参考", "模型范围 °", "力矩", "检查"]
    table = ttk.Treeview(body, columns=cols, show="headings", height=6, selectmode="none")
    for key, width in zip(cols, [130,70,114,95,95,118,66,112]):
        table.column(key, width=width, anchor="center")
        table.heading(key, text=key)
    table.tag_configure("bad", foreground="#a04512", background="#fff3e6")
    table.tag_configure("ok", foreground="#15476a")
    for n in NAMES:
        table.insert("", "end", iid=n)
    table.pack(pady=6)
    hint = tk.StringVar(value="初始参考为首次读数，按 R 仅重设屏幕差值参考。")
    note = tk.StringVar()
    for var in (hint, note):
        ttk.Label(body, textvariable=var, wraplength=790, padding=(0,4)).pack(anchor="w")
    buttons = ttk.Frame(body)
    buttons.pack(pady=6)
    reader = None
    ref = None
    timer = None
    saved_count = 0

    def save(event=None):
        nonlocal saved_count
        if reader is None or not reader.frames:
            return
        try:
            where = reader.save()
            saved_count = len(reader.frames)
            note.set(f"已保存 {saved_count} 帧  ·  {where}")
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc), parent=root)

    def reference(event=None):
        nonlocal ref
        if reader and reader.frames:
            ref = reader.frames[-1]["units"].copy()
            note.set("已将当前读数设为差值参考，舵机零位不变。")

    def close(event=None):
        nonlocal timer
        if timer is not None:
            root.after_cancel(timer)
            timer = None
        if reader:
            reader.close()
            if len(reader.frames) > saved_count:
                save()
        root.destroy()

    def update():
        nonlocal ref, timer
        timer = None
        try:
            frame = reader.sample()
            if ref is None:
                ref = frame["units"].copy()
            title.set(f"白色从臂   /   {reader.port}    ·    已读 {len(reader.frames)} 帧")
            for i, n in enumerate(NAMES):
                c, val = reader.cfg[n], frame["units"][n]
                unit = "%" if n == "gripper" else "°"
                lo, hi = reader.model[n]
                limits = "开度 %" if n == "gripper" else f"{lo:.1f} ~ {hi:.1f}"
                result = reader.status(frame, n)
                values = (f"{i+1}  {LABELS[i]}", frame["raw"][n],
                          f"{c['range_min']} ~ {c['range_max']}", f"{val:+.2f}{unit}",
                          f"{val-ref[n]:+.2f}{unit}", limits, "开" if frame["torque"][n] else "关", result)
                table.item(n, values=values, tags=("ok" if result=="一致" else "bad",))
            if reader.meta["mismatches"]:
                hint.set("读回校准值不符，数值仅供排查。请退出检查，不要用它标定。")
            elif any(frame["torque"].values()):
                hint.set("检测到力矩已开启，请勿手动扳动关节。本程序不会切换力矩。")
            else:
                hint.set("当前六轴力矩均关闭。差值相对参考姿态，夹爪单位为百分点。参数一致不代表物理零位已验证。")
            timer = root.after(70, update)
        except Exception as exc:
            reader.close()
            title.set("读取中断，串口已释放。退出后可重试。")
            hint.set(str(exc))

    def start():
        nonlocal reader
        try:
            reader = Monitor()
            reader.open()
        except Exception as exc:
            if reader:
                reader.close()
            title.set("未连上从臂，串口已释放")
            hint.set("检查从臂供电、USB 和端口占用，关闭其他串口程序，再点重试。")
            note.set(str(exc)[:280])
            retry.configure(state="normal")
            return
        retry.configure(state="disabled")
        note.set("R 设差值参考    S 保存    Esc 退出并保存    ·    不需要移动到机械限位")
        update()

    retry = ttk.Button(buttons, text="重试连接", command=start, state="disabled")
    retry.pack(side="left", padx=4)
    for text, key, fn in (("设差值参考  R","r",reference), ("保存记录  S","s",save), ("退出并保存  Esc","<Escape>",close)):
        ttk.Button(buttons, text=text, command=fn).pack(side="left", padx=4)
        root.bind(key,fn)
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(100,start)
    try:
        root.mainloop()
    finally:
        if reader:
            reader.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=int, help="只读指定帧数后保存退出")
    args = parser.parse_args()
    if args.snapshot is not None:
        if not 1 <= args.snapshot <= 10000:
            parser.error("帧数须在 1 到 10000 之间")
        snapshot(args.snapshot)
    else:
        gui()
