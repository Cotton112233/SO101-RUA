"""09C passive camera recorder. This module never opens a serial port."""
import collections
from datetime import datetime
import time
import tkinter as tk
from tkinter import ttk
import traceback

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk

import arm_registration as ar
import locate as loc
from check_gripper_tag import inspect_frame
from register_arm import candidate, save
from verify_elbow import compare

OUT = ar.PROJECT/"diagnostics"/"powered"
COUNT = 8


def stationary(history, poses, rows):
    # The follower observation precedes the next target in the LeRobot loop.
    # Pair it with the previous sent target. Accept only sustained static windows.
    if len(history)<6 or history[-1][0]-history[0][0]<.8:
        return None, "两侧已见码，请停稳主臂约 1 秒"
    commands = np.array([h[3]["sent"] for h in history])
    lead = np.array([h[3]["leader"] for h in history])
    feedback = np.array([h[3]["observed"] for h in history])
    if (np.ptp(commands,axis=0).max()>.65 or np.ptp(lead[:,:5],axis=0).max()>.8 or
            np.ptp(feedback[:,5])>1.5):
        return None, "指令或夹爪仍在变化，请保持主臂静止"
    row, note = candidate(history, poses, rows)
    if row is None:
        return None, note
    for item in row["readings"]:
        item["telemetry"] = item.pop("raw")
    row.update(leader_deg=np.median(lead[:,:5],axis=0).tolist(),
               target_deg=np.median(commands[:,:5],axis=0).tolist(),
               following_error_deg=np.median(feedback[:,:5]-commands[:,:5],axis=0).tolist(),
               jaw_pct=float(np.median(feedback[:,5])))
    return row, note


class Recorder:
    def __init__(self, root, shared, ready, finished, paused, meta):
        self.root, self.shared, self.ready, self.finished, self.paused = root,shared,ready,finished,paused
        self.caps = []
        self.path = OUT/("powered_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json")
        self.rows = []
        self.data = dict(mode="powered_teleoperation", meta=meta, holdout=self.rows, tcp_verified=False)
        self.history = collections.deque(maxlen=60)
        self.active = False
        root.title("09C   主从臂复测   ·   手只操作主臂")
        panel = ttk.Frame(root, padding=10)
        panel.pack()
        self.title=ttk.Label(panel,text="双目启动中…",font=("Microsoft YaHei UI",13,"bold"))
        self.title.pack(anchor="w")
        self.video=ttk.Label(panel)
        self.video.pack()
        self.state=ttk.Label(panel,text="等待双目",padding=(0,6))
        self.state.pack(anchor="w")
        self.note=ttk.Label(panel,text="请先查看终端。",font=("Microsoft YaHei UI",11,"bold"),wraplength=870)
        self.note.pack(anchor="w")
        self.guide=ttk.Label(panel,text="空格只切换采点。Esc 暂停跟随并保持目标。放稳从臂后在终端按 Ctrl+C 退出卸力。")
        self.guide.pack(anchor="w",pady=5)
        root.bind("<space>", self.toggle)
        root.bind("<Escape>", self.hold)
        root.protocol("WM_DELETE_WINDOW",self.hold)
        root.after(100,self.start)
        root.report_callback_exception=self.error

    def hold(self,event=None):
        self.active=False
        self.history.clear()
        self.paused.set()
        self.note.configure(text="已请求暂停跟随，未卸力。请看终端。按 R 请求恢复，先把主臂对齐。")
        self.root.bind("<r>",self.resume)
        self.root.bind("<R>",self.resume)

    def resume(self,event=None):
        self.paused.clear()

    def error(self,typ,exc,tb):
        self.paused.set()
        OUT.mkdir(parents=True,exist_ok=True)
        self.path.with_suffix(".log").write_text("".join(traceback.format_exception(typ,exc,tb)),encoding="utf-8")
        traceback.print_exception(typ,exc,tb)
        self.root.destroy()

    def toggle(self,event=None):
        if len(self.rows)<COUNT and not self.paused.is_set() and self.shared[0]>0:
            self.active=not self.active
            self.history.clear()
            self.note.configure(text="自动采集中，请慢移主臂并停稳。" if self.active else "已暂停采点，主从仍跟随。")

    def start(self):
        self.planes,self.poses,hashes=ar.geometry()
        if hashes!=self.data["meta"]["frozen"]["inputs"]:
            raise ValueError("桌面标定或模型已变动")
        for role in ar.ROLES:
            self.caps.append(loc.open_camera(role)[0])
        self.tick()

    def tick(self):
        if self.finished.is_set():
            self.root.destroy()
            return
        if not all(c.grab() for c in self.caps):
            raise RuntimeError("相机取帧失败")
        images=[c.retrieve()[1] for c in self.caps]
        if any(x is None or x.shape[:2]!=(480,640) for x in images):
            raise RuntimeError("相机画面无效")
        with self.shared.get_lock():
            values=list(self.shared[:])
        stamp=values[0]
        age=time.monotonic()-stamp
        views,pts,labels=zip(*(inspect_frame(im,p) for im,p in zip(images,self.planes)))
        rgb=cv.cvtColor(cv.resize(np.hstack(views),(896,336)),cv.COLOR_BGR2RGB)
        photo=ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video.configure(image=photo)
        self.video.image=photo
        self.ready.set()
        self.state.configure(text=f"世界 1   {labels[0]}        世界 2   {labels[1]}       ID 46 / 20 mm")
        n=len(self.rows)
        if not stamp:
            self.title.configure(text="09C   等待启动    ·    请在终端核对主从姿态")
            self.note.configure(text="当前尚未跟随。按终端提示手动开始，之后回本窗口按空格采点。")
        elif self.paused.is_set() or age>.2:
            self.active=False
            self.history.clear()
            self.title.configure(text="暂停或数据中断   ·   检查终端，不要触碰从臂")
            self.note.configure(text="若终端提示暂停，请将主臂对齐后在此按 R。恢复后重新按空格采点。")
            self.root.bind("<r>",self.resume)
            self.root.bind("<R>",self.resume)
        elif n<COUNT:
            hints=("近左","近右","远左","远右","中间低位","中间稍高","换位置，手腕略左转","换位置，手腕略右转")
            self.title.configure(text=f"跟随中   ·   {n} / {COUNT}   {'自动采集' if self.active else '空格开始采集'}   下一组建议    {hints[n]}")
            if not self.active:
                self.note.configure(text="只操作主臂，不要托住从臂。空格开启自动采集。")
            elif any(p is None for p in pts):
                self.history.clear()
                self.note.configure(text="让两台相机同时看到 ID 46，勿遮挡贴纸。")
            elif not self.history or stamp>self.history[-1][0]:
                if self.history and stamp-self.history[-1][0]>.3:
                    self.history.clear()
                packet=dict(leader=values[1:7],sent=values[7:13],observed=values[13:19],frame_age_s=age)
                self.history.append((stamp,packet["observed"][:5],np.stack(pts),packet))
                while stamp-self.history[0][0]>1.15:
                    self.history.popleft()
                row,msg=stationary(self.history,self.poses,self.rows)
                self.note.configure(text=msg)
                if row:
                    self.accept(row)
        elif n==COUNT:
            self.title.configure(text="8 / 8 已保存   ·   仍在跟随，请用主臂将从臂放稳，再到终端按 Ctrl+C 卸力")
            self.note.configure(text=self.result)
        self.root.after(25,self.tick)

    def accept(self,row):
        self.rows.append(row)
        self.history.clear()
        save(self.path,self.data)
        self.root.bell()
        if len(self.rows)==COUNT:
            self.active=False
            metric=compare(self.data["meta"]["frozen"],self.rows,self.poses)
            self.data["comparison"]=metric
            save(self.path,self.data)
            before,after=(metric[k]["holdout"]["center_rms_mm"] for k in ("original","elbow_fit"))
            self.result=f"通电新样本   原模型 {before:.2f} mm    补偿后 {after:.2f} mm。仅验证贴纸，未写入补偿。"


def preview(shared,ready,finished,paused,meta):
    import signal
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    root=tk.Tk()
    recorder=Recorder(root,shared,ready,finished,paused,meta)
    try:
        root.mainloop()
    finally:
        paused.set()
        for c in recorder.caps:
            c.release()
