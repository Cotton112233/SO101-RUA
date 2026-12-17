"""Inspect the gripper tag in both fixed cameras. No serial connection or calibration writes."""
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import cv2 as cv
import numpy as np
from PIL import Image, ImageTk
import locate as loc


def inspect_frame(frame, plane):
    view = frame.copy()
    matches = loc.servo_tag_matches(frame)
    for points in matches:
        color = (0, 220, 80) if len(matches) == 1 else (0, 110, 255)
        cv.polylines(view, [points.round().astype(np.int32)], True, color, 2)
    if len(matches) > 1:
        return view, None, "发现多个 46 号，请移走备用贴纸"
    if not matches:
        return view, None, "未看到 46 号"
    corrected = loc.rectify_tag_corners(matches[0], plane["intrinsics"])
    near_edge = ((matches[0] < 12) | (matches[0] >= np.array(frame.shape[1::-1]) - 12)).any()
    return view, corrected, "已看到 46 号" + ("（靠近边缘）" if near_edge else "")


def main():
    root = tk.Tk()
    root.title("GeoGrasp   /   06 夹爪贴纸检查   ·   仅使用相机")
    root.resizable(False, False)
    size = tk.IntVar(value=int(loc.SERVO_TAG_MM))
    bar = ttk.Frame(root, padding=8)
    bar.pack()
    ttk.Label(bar, text="ID 46 黑框边长（不含白边）").pack(side="left")
    for mm in (18, 16, 20):
        ttk.Radiobutton(bar, text=f"{mm} mm", value=mm, variable=size).pack(side="left", padx=6)
    ttk.Label(bar, text="左侧主相机    /    右侧辅助相机    ·    Esc 退出").pack(side="left", padx=16)
    video = ttk.Label(root)
    video.pack()
    note = tk.StringVar(value="正在打开两台世界相机，请稍候…")
    status = ttk.Label(root, textvariable=note, padding=10)
    status.pack()
    ttk.Label(root, text="仅检查两台相机能否同时定位贴纸。未连接机械臂，不会保存手眼或夹头参数。", padding=6).pack()
    root.bind("<Escape>", lambda _: root.destroy())
    caps = []
    roles = ("world", "aux")
    directory = Path(__file__).resolve().parents[1] / "calibration"
    try:
        root.update_idletasks()
        planes = [json.loads((directory/f"{role}_plane.json").read_text(encoding="utf-8")) for role in roles]
        poses = [loc.solve_plane_pose(p) for p in planes]
        if any(p is None for p in poses):
            raise ValueError("请先完成视觉标定第 05 步")
        for role in roles:
            caps.append(loc.open_camera(role)[0])
        streak = 0
        previous_size = size.get()

        def tick():
            nonlocal streak, previous_size
            try:
                if not all(cap.grab() for cap in caps):
                    raise RuntimeError("双目取帧失败")
                images = [cap.retrieve()[1] for cap in caps]
                if any(im is None or im.shape[:2] != (480, 640) for im in images):
                    raise RuntimeError("相机画面无效")
                views, pts, labels = zip(*(inspect_frame(im, p) for im, p in zip(images, planes)))
                text = f"主相机 {labels[0]}     辅助相机 {labels[1]}"
                result = None
                if all(pt is not None for pt in pts):
                    result = loc.solve_servo_tag_stereo(pts[0], poses[0], pts[1], poses[1], size.get())
                    if result is None:
                        text += "    双目未通过几何检查，请检查反光、遮挡与尺寸"
                if previous_size != size.get():
                    streak = 0
                    previous_size = size.get()
                if result is not None:
                    streak += 1
                    text += f"    双目连续检出 {streak} 帧    估计边长 {result['measured_size_mm']:.1f} mm"
                else:
                    streak = 0
                note.set(text)
                status.configure(foreground="#087957" if streak >= 10 else "#874700")
                rgb = cv.cvtColor(cv.resize(np.hstack(views), (960, 360)), cv.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                video.configure(image=photo)
                video.image = photo
                root.after(30, tick)
            except Exception as exc:
                messagebox.showerror("验码失败", str(exc), parent=root)
                root.destroy()

        root.after(10, tick)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("无法启动验码", str(exc), parent=root)
        root.destroy()
    finally:
        for cap in caps:
            cap.release()


if __name__ == "__main__":
    main()
