"""Step 09 read-only, stationary stereo captures. No servo configuration or control."""
import collections
import json
import os
import traceback
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

import arm_registration as ar
from check_gripper_tag import inspect_frame
from check_joints import Monitor, NAMES
import locate as loc

OUT = ar.PROJECT/"diagnostics"/"registration"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def candidate(history, poses, previous):
    if len(history) < 6 or history[-1][0]-history[0][0] < .75:
        return None, "双目已识别，请继续托稳约 1 秒"
    qs = np.array([f[1] for f in history])
    uv = np.array([f[2] for f in history])
    if np.ptp(qs, axis=0).max() > .8 or np.max(np.linalg.norm(uv-np.median(uv, axis=0), axis=3)) > 2.0:
        return None, "正在移动或画面有抖动，请停稳"
    q = np.median(qs, axis=0)
    corners = np.median(uv, axis=0)
    tag = loc.solve_servo_tag_stereo(corners[0], poses[0], corners[1], poses[1])
    if tag is None or tag["ray_gap_mm"] > 3.5 or abs(tag["measured_size_mm"]-20) > 3:
        return None, "双目几何不稳定，请调整角度、避开边缘或反光"
    pts = tag["corners_3d_mm"]
    if not np.isfinite(pts).all() or any(((pts @ p["R"].T + p["tvec"].ravel())[:,2] <= 0).any() for p in poses):
        return None, "三角定位异常，换一个位置"
    for old in previous:
        d = np.linalg.norm(tag["center_xyz_mm"]-old["center_mm"])
        if d < 23 and np.max(np.abs(q-old["q_deg"])) < 12:
            return None, "与已采姿态接近，请换位置约 4 cm 或改变腕部角度"
    return dict(q_deg=q.tolist(), rectified_px=corners.tolist(), corners_mm=pts.tolist(),
                center_mm=tag["center_xyz_mm"].tolist(), measured_tag_mm=tag["measured_size_mm"],
                gap_mm=tag["ray_gap_mm"], samples=len(qs), joint_span_deg=np.ptp(qs, axis=0).tolist(),
                window_s=history[-1][0]-history[0][0], timestamp=datetime.now().astimezone().isoformat(),
                readings=[dict(t_s=t, q_deg=a, uv=v.tolist(), raw=raw) for t,a,v,raw in history]), "已停稳"


class Session:
    def __init__(self, root):
        self.root = root
        self.caps = []
        self.reader = None
        self.history = collections.deque(maxlen=80)
        self.active = False
        self.phase = "准备"
        self.path = OUT/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json")
        self.train, self.test = [], []
        self.data = dict(train=self.train, holdout=self.test, tag_id=46, size_mm=20)
        root.title("GeoGrasp  /  09   从臂与桌面联合标定   ·   仅读取 COM8")
        body = ttk.Frame(root, padding=10)
        body.pack()
        self.title = ttk.Label(body, text="正在检查从臂和双目相机，请稍候…", font=("Microsoft YaHei UI", 13, "bold"))
        self.title.pack(anchor="w")
        self.video = ttk.Label(body)
        self.video.pack(pady=5)
        self.cameras = ttk.Label(body, text="左侧 世界 1    /    右侧 世界 2")
        self.cameras.pack(anchor="w")
        self.note = ttk.Label(body, text="等待设备就绪", font=("Microsoft YaHei UI", 11, "bold"), wraplength=880)
        self.note.pack(anchor="w", pady=5)
        self.guide = ttk.Label(body, text="请托住从臂，避免遮挡 ID 46。程序不会支撑机械臂或改变力矩。", wraplength=880)
        self.guide.pack(anchor="w")
        self.stats = ttk.Label(body, text="先采 12 组，再用 4 组新姿态验证。每组自动保存。")
        self.stats.pack(anchor="w", pady=4)
        bar = ttk.Frame(body)
        bar.pack(anchor="w")
        self.toggle_btn = ttk.Button(bar, text="开始 / 暂停  Space", command=self.toggle, takefocus=False)
        self.toggle_btn.pack(side="left")
        ttk.Button(bar, text="撤销本阶段上一组  Backspace", command=self.undo, takefocus=False).pack(side="left", padx=10)
        ttk.Button(bar, text="退出  Esc", command=self.close, takefocus=False).pack(side="left")
        root.bind("<space>", self.toggle)
        root.bind("<BackSpace>", self.undo)
        root.bind("<Escape>", self.close)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self.error
        root.after(100, self.start)

    def release(self):
        for cap in self.caps:
            cap.release()
        self.caps.clear()
        if self.reader:
            self.reader.close()
            self.reader = None

    def close(self, event=None):
        self.release()
        self.root.destroy()

    def error(self, typ, exc, tb):
        self.release()
        OUT.mkdir(parents=True, exist_ok=True)
        self.path.with_suffix(".log").write_text("".join(traceback.format_exception(typ, exc, tb)), encoding="utf-8")
        messagebox.showerror("09 已停止，已采点保留", str(exc), parent=self.root)
        self.root.destroy()

    def start(self):
        self.planes, self.poses, hashes = ar.geometry()
        self.reader = Monitor()
        if self.reader.port != "COM8":
            raise ValueError("当前从臂配置不是 COM8，已停止")
        self.reader.open()
        if self.reader.meta["mismatches"]:
            raise ValueError("从臂校准读回值不符")
        if any(self.reader.sample()["torque"].values()):
            raise ValueError("检测到力矩开启，请勿扳动从臂。程序未改变力矩。")
        for role in ar.ROLES:
            self.caps.append(loc.open_camera(role)[0])
        self.data.update(inputs=hashes, follower=self.reader.meta)
        self.width = min(960, self.root.winfo_screenwidth()-80, max(560, (self.root.winfo_screenheight()-340)*8//3))
        self.begin()
        self.refresh()
        self.tick()

    def begin(self):
        self.phase = "拟合"
        self.note.configure(text="准备好后按一次空格开始自动采点。初始姿态不用拍。")

    def refresh(self):
        n, m = len(self.train), len(self.test)
        self.title.configure(text=f"09   {self.phase}   ·   拟合 {n} / {ar.TRAIN}     验证 {m} / {ar.TEST}     " +
                             ("自动采集中" if self.active else "已暂停" if self.phase!="完成" else "已保存"))
        if n:
            span = np.ptp([r["q_deg"] for r in self.train], axis=0)
            self.stats.configure(text=f"拟合组跨度    底座 {span[0]:.0f}°    肩 {span[1]:.0f}°    肘 {span[2]:.0f}°    腕俯仰 {span[3]:.0f}°    腕旋转 {span[4]:.0f}°    ·    每组自动保存")
        else:
            self.stats.configure(text="先采 12 组，再用 4 组新姿态验证。每组自动保存。")
        tip = ("先覆盖工作区左、中、右和远近，保持夹爪开度，托稳 1 秒，计数增加后换姿态。" if n<5 else
               "换高低和方向。手腕小幅左右转动并上下点头，保持两侧都能看到贴纸。")
        if self.phase=="验证":
            tip="拟合已冻结。按空格继续，用 4 个新姿态验证，尽量靠近实际抓取区域。"
        self.guide.configure(text=tip)

    def toggle(self, event=None):
        if self.phase not in ("拟合", "验证"):
            return
        self.active = not self.active
        self.history.clear()
        self.refresh()
        if not self.active:
            self.note.configure(text="已暂停。按空格继续。")

    def undo(self, event=None):
        if self.phase not in ("拟合", "验证"):
            return
        rows = self.train if self.phase=="拟合" else self.test
        if rows:
            rows.pop()
            self.history.clear()
            self.active = False
            self.refresh()
            self.note.configure(text="已撤销上一组。按空格继续。")
            save(self.path, self.data)

    def accept(self, row):
        self.history.clear()
        if self.phase=="拟合":
            self.train.append(row)
        else:
            self.test.append(row)
        save(self.path, self.data)
        self.note.configure(text="已保存，请换一个位置或改变手腕方向。", foreground="#087957")
        self.root.bell()
        if self.phase=="拟合" and len(self.train)>=ar.TRAIN:
            try:
                result = ar.solve(self.train, self.poses)
            except ValueError as exc:
                self.refresh()
                self.guide.configure(text=str(exc))
                return
            self.data["fit"] = result
            self.active = False
            self.phase = "验证"
            self.note.configure(text=f"已拟合，贴纸中心 RMS {result['train']['center_rms_mm']:.1f} mm。请按空格开始独立验证。")
            save(self.path, self.data)
        elif len(self.test)>=ar.TEST:
            self.active = False
            self.phase = "完成"
            verdict = ar.evaluate(self.data["fit"], self.test, self.poses)
            self.data["validation"] = verdict
            save(self.path, self.data)
            self.release()
            self.refresh()
            s = verdict["holdout"]
            passed = verdict["tag_screen_passed"]
            self.note.configure(text=f"独立验证   贴纸中心 RMS {s['center_rms_mm']:.2f} mm   最大 {s['center_max_mm']:.2f} mm   " +
                                ("通过初筛" if passed else "待排查，暂不使用"), foreground="#087957" if passed else "#9c3b12")
            self.guide.configure(text="已释放串口与相机。请托稳并安放从臂。结果仅用于检查，尚未标定实际抓取中心。")
            self.stats.configure(text=f"已保存在 diagnostics/registration/{self.path.name}")
            self.cameras.configure(text="最后一帧  ·  实时预览已停止")
            return
        self.refresh()

    def tick(self):
        if not all(c.grab() for c in self.caps):
            raise RuntimeError("相机取帧失败，请检查占用和连接")
        images = [c.retrieve()[1] for c in self.caps]
        if any(im is None or im.shape[:2]!=(480, 640) for im in images):
            raise RuntimeError("画面无效或分辨率改变")
        f = self.reader.sample()
        self.reader.frames.clear()
        if any(f["torque"].values()):
            raise RuntimeError("检测到力矩开启。请勿扳动从臂，程序未改变力矩。")
        views, pts, labels = zip(*(inspect_frame(im, p) for im, p in zip(images, self.planes)))
        if "initial_view" not in self.data:
            self.data["initial_view"] = dict(cameras=labels, torque=f["torque"], port=self.reader.port)
            save(self.path, self.data)
        self.cameras.configure(text=f"世界 1    {labels[0]}          世界 2    {labels[1]}          COM8   六轴力矩均关")
        rgb = cv.cvtColor(cv.resize(np.hstack(views),(self.width,self.width*3//8)),cv.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video.configure(image=photo)
        self.video.image = photo
        if self.active:
            if any(p is None for p in pts):
                self.history.clear()
                self.note.configure(text="请让两台相机都看清同一个 ID 46，避开手指遮挡。",foreground="#895115")
            else:
                t = f["t_s"]
                if self.history and t-self.history[-1][0] > .32:
                    self.history.clear()
                self.history.append((t,[f["units"][n] for n in NAMES[:5]],np.stack(pts),f["raw"]))
                while self.history and t-self.history[0][0] > 1.1:
                    self.history.popleft()
                row, detail = candidate(self.history,self.poses,self.train+self.test)
                if row is None:
                    self.note.configure(text=detail,foreground="#26516e")
                else:
                    self.accept(row)
        if self.phase!="完成":
            self.root.after(25,self.tick)


if __name__ == "__main__":
    window = tk.Tk()
    session = Session(window)
    try:
        window.mainloop()
    finally:
        session.release()
