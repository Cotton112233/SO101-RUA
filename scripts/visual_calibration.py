"""SO-101 V2 visual calibration. Only the operator can acquire or save a calibration."""
from pathlib import Path
from datetime import datetime
import sys
import json
import subprocess
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import cv2 as cv
from PIL import Image, ImageTk

import locate as loc
import calibrate_camera as cam

ROOT = Path(__file__).resolve().parent
CAL = cam.CAL
ROLES = ("world", "aux")
PLANES = tuple(CAL / f"{r}_plane.json" for r in ROLES)
STEREO = CAL / "stereo.json"
TAGS = loc.board_tags("v2")
BOARD, _, _ = cam.make_charuco_board("v2")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def intrinsics():
    data = []
    for role in ROLES:
        path = CAL / f"{role}_intrinsics.json"
        if not path.exists() or read(path).get("camera") != role:
            raise ValueError(f"请先完成 {role} 相机内参标定")
        item = loc.load_intrinsics(path)
        if item["image_size"] != [640, 480]:
            raise ValueError("双目标定要求两台相机都采用 640 × 480")
        data.append(item)
    return data


def pair_points(detections):
    if any(ids is None for _, ids in detections):
        return None
    (a, i), (b, j) = detections
    ids, ia, ib = np.intersect1d(i, j, return_indices=True)
    if len(ids) < 10 or BOARD.checkCharucoCornersCollinear(ids.astype(np.int32)):
        return None
    return ids, a[ia], b[ib]


def solve_stereo(pairs, params):
    if len(pairs) < 8:
        raise ValueError("至少采集 8 组不同姿态，建议 15–25 组")
    matrices = []
    for item in params:
        matrices.extend([np.array(item["camera_matrix"], float), np.array(item["dist_coeffs"], float)])
    points = BOARD.getChessboardCorners()
    obj = [points[ids] for ids, _, _ in pairs]
    images = [[np.ascontiguousarray(p[i], np.float32) for p in pairs] for i in (1, 2)]
    rms, _, _, _, _, R, t, _, _ = cv.stereoCalibrate(
        obj, *images, *matrices, (640, 480), flags=cv.CALIB_FIX_INTRINSIC,
        criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 100, 1e-7))
    if not np.isfinite(rms) or not np.isfinite(t).all() or np.linalg.norm(t) < 1:
        raise ValueError("双目求解异常，请增加不同倾角的静止姿态")
    return dict(board="v2", created_at=datetime.now().astimezone().isoformat(), pairs=len(pairs),
                intrinsics=params, R_aux_from_world=R.tolist(), t_aux_from_world_mm=t.ravel().tolist(),
                baseline_mm=float(np.linalg.norm(t)), rms_px=float(rms))


def solve_desk(frames, params, stereo):
    """Fit desk -> world camera while preserving the measured stereo transform."""
    if stereo["intrinsics"] != params:
        raise ValueError("相机内参已更新，请重新做第 4 步")
    R = np.array(stereo["R_aux_from_world"])
    t = np.array(stereo["t_aux_from_world_mm"])
    planes, observations = [], []
    for k, role in enumerate(ROLES):
        samples = {tag: [dict(pair[k])[tag] for pair in frames] for tag in TAGS}
        plane, _, H = loc.build_locked_plane_from_samples(
            samples, len(frames), board="v2", ruler_mm=100, board_height_mm=204, intrinsics=params[k])
        plane.update(camera=role, print_rulers_mm={"horizontal": 100, "vertical": 100})
        planes.append(plane)
        uv = np.stack([np.vstack([p for _, p in pair[k]]) for pair in frames])
        mean = uv.mean(axis=0)
        jitter = np.linalg.norm(uv - mean, axis=2).mean(axis=1)
        if jitter.max() > 1.5:
            raise ValueError("检测到移动，请固定纸板与相机后重新采集")
        observations.append(mean)
    xy = np.vstack(list(TAGS.values()))
    xyz = np.column_stack([xy, np.zeros(len(xy))])
    init = loc.solve_plane_pose(planes[0])
    x = np.r_[init["rvec"].ravel(), init["tvec"].ravel()]

    def poses(x):
        return [(x[:3], x[3:]), (cv.Rodrigues(R @ cv.Rodrigues(x[:3])[0])[0].ravel(), R @ x[3:] + t)]

    def residual(x):
        return np.concatenate([(cv.projectPoints(xyz, r, v, np.array(intr["camera_matrix"]), None)[0]
                                .reshape(-1, 2) - obs).ravel()
                               for (r, v), intr, obs in zip(poses(x), params, observations)])

    for _ in range(15):
        e = residual(x)
        J = np.column_stack([(residual(x + h) - residual(x - h)) / (2 * np.linalg.norm(h))
                             for h in np.diag([1e-6]*3 + [1e-3]*3)])
        step = np.linalg.lstsq(J, -e, rcond=None)[0]
        if np.linalg.norm(residual(x + step)) >= np.linalg.norm(e):
            break
        x += step
        if np.linalg.norm(step) < 1e-7:
            break
    for plane, (rv, tv) in zip(planes, poses(x)):
        plane["joint_pose"] = dict(rvec=rv.tolist(), tvec_mm=tv.tolist(), stereo_date=stereo["created_at"])
        pose = loc.solve_plane_pose(plane)
        if pose["cam_pos_mm"][2] <= 0 or tv[2] <= 0:
            raise ValueError("坐标方向异常，请检查标定板与双目标定")
        plane["joint_rms_px"] = pose["pnp_rms_px"]
    return planes


def wizard():
    root = tk.Tk()
    root.title("GeoGrasp   /   SO-101 视觉标定")
    root.configure(bg="#f3f6f9")
    root.resizable(False, False)
    header = tk.Frame(root, bg="#17364a", padx=22, pady=15)
    header.pack(fill="x")
    tk.Label(header, text="SO-101    视觉标定", font=("Microsoft YaHei UI", 16, "bold"),
             bg="#17364a", fg="white").pack(anchor="w")
    tk.Label(header, text="V2   /   640 × 480    ·    横竖标尺 100 mm    ·    不连接机械臂",
             font=("Microsoft YaHei UI", 10), bg="#17364a", fg="#c5e5ed").pack(anchor="w")
    rows = [
        ("01   主世界相机", "第 2 页  ·  大棋盘格", "world"),
        ("02   辅助世界相机", "第 2 页  ·  大棋盘格", "aux"),
        ("03   腕部相机", "第 4 页  ·  小棋盘格", "wrist"),
        ("04   双目联合标定", "第 2 页  ·  双机同时看板", "stereo"),
        ("05   桌面坐标系", "第 1 页  ·  固定六码板", "desk"),
    ]
    body = tk.Frame(root, bg="#f3f6f9", padx=18, pady=12)
    body.pack()
    labels = []
    use_large = tk.BooleanVar(value=False)
    def refresh():
        for (_, _, key), label in zip(rows, labels):
            paths = PLANES if key == "desk" else [STEREO if key == "stereo" else CAL/f"{key}_intrinsics.json"]
            ok = all(p.is_file() for p in paths)
            label.configure(text="已保存" if ok else "待标定", fg="#087957" if ok else "#656e77")

    def launch(key):
        if key in ("stereo", "desk"):
            try:
                intrinsics()
                if key == "desk" and not STEREO.exists():
                    raise ValueError("请先完成第 4 步双目标定")
            except Exception as exc:
                messagebox.showinfo("先完成前置步骤", str(exc), parent=root)
                return
            cmd = [str(Path(__file__).resolve()), key]
        else:
            board = "small" if key == "wrist" and not use_large.get() else "v2"
            cmd = [str(ROOT/"calibrate_camera.py"), "--camera", key, "--board", board]
        root.withdraw()
        try:
            proc = subprocess.Popen([sys.executable, "-B", "-X", "utf8", *cmd])
        except OSError as exc:
            root.deiconify()
            messagebox.showerror("启动失败", str(exc))
            return
        def poll():
            if proc.poll() is None:
                root.after(200, poll)
                return
            root.deiconify()
            refresh()
            if proc.returncode:
                messagebox.showerror("未完成", "请关闭占用相机的 OBS 或预览窗口，再检查 USB 连接。详细错误见启动窗口。")
        root.after(150, poll)
    for i, (title, detail, key) in enumerate(rows):
        tk.Button(body, text=title, width=18, anchor="w", padx=10, pady=6, relief="flat",
                  font=("Microsoft YaHei UI", 11, "bold"), bg="white", fg="#164f6d",
                  command=lambda k=key: launch(k)).grid(row=i, column=0, sticky="ew", pady=4)
        tk.Label(body, text=detail, font=("Microsoft YaHei UI", 10), bg="#f3f6f9",
                 fg="#203d54").grid(row=i, column=1, sticky="w", padx=18)
        label = tk.Label(body, bg="#f3f6f9", font=("Microsoft YaHei UI", 10))
        label.grid(row=i, column=2)
        labels.append(label)
    tk.Checkbutton(body, text="腕部改用第 2 页大板（小板不清晰时）", variable=use_large,
                   bg="#f3f6f9").grid(row=5,column=0,columnspan=3,sticky="w",pady=5)
    tk.Label(body, text="单机自动采集 30 张  ·  空格补拍  ·  退格撤回  ·  回车保存  ·  Esc 返回",
             bg="#f3f6f9",fg="#445a68").grid(row=6,column=0,columnspan=3,sticky="w",pady=4)
    refresh()
    root.mainloop()

class Dual:
    def __init__(self, root, caps, desk):
        self.root, self.caps, self.desk = root, caps, desk
        self.params = intrinsics()
        self.stereo = read(STEREO) if desk else None
        self.detector = cam.make_charuco_board("v2")[1]
        self.folder = CAL/"captures"/(datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ("_desk" if desk else "_stereo"))
        self.folder.mkdir(parents=True)
        self.samples = []
        self.pending = self.previous = None
        self.stable = 0
        self.recording = self.done = False
        root.title("SO-101   /   " + ("05 桌面坐标系" if desk else "04 双目联合标定"))
        text = ("第 1 页平放固定，两侧均须看到 40–45。空格开始连续采 60 帧，完成后按回车保存。"
                if desk else "第 2 页大板，双机共同看见至少 10 个角点。停稳后按空格，每次换角度和位置，建议 15–25 组。")
        ttk.Label(root, text=text, padding=8).pack()
        self.video = ttk.Label(root)
        self.video.pack()
        self.live, self.note = tk.StringVar(), tk.StringVar(value="请保持相机固定。左为主世界，右为辅助世界。")
        for var in (self.live, self.note):
            ttk.Label(root, textvariable=var, padding=5, wraplength=880).pack()
        bar = ttk.Frame(root, padding=6)
        bar.pack()
        for title, key, fn in [("采集  Space", "<space>", self.capture), ("撤回  Backspace", "<BackSpace>", self.undo),
                               ("解算保存  Enter", "<Return>", self.save), ("返回  Esc", "<Escape>", self.close)]:
            ttk.Button(bar, text=title, command=fn, takefocus=False).pack(side="left", padx=6)
            root.bind(key, fn)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.timer = root.after(20, self.tick)

    def close(self, event=None):
        if self.samples and not self.done and not messagebox.askyesno("返回", "本批尚未保存参数，确定返回？"):
            return
        self.root.after_cancel(self.timer)
        self.root.destroy()

    def undo(self, event=None):
        if self.done:
            return
        if self.desk:
            self.samples.clear()
            self.recording = False
        elif self.samples:
            self.samples.pop()
        self.note.set("已撤回，可重新采集")

    def capture(self, event=None):
        if self.done or self.recording:
            return
        if self.pending is None or self.stable < 3:
            self.note.set("请让两台相机都看到标定板，并停稳后再按空格。")
            return
        if self.desk:
            self.samples.clear()
            self.recording = True
            self.note.set("采集中，请勿移动标定板或相机。")
        else:
            ids, left, right = self.pending
            for old, a, b in self.samples:
                common, i, j = np.intersect1d(ids, old, return_indices=True)
                if len(common) >= 8 and max(np.mean(np.linalg.norm(u[i]-v[j],axis=1))
                                            for u,v in [(left,a),(right,b)]) < 8:
                    self.note.set("姿态过于相似，请改变距离或倾角。")
                    return
            self.samples.append((ids.copy(), left.copy(), right.copy()))
            self.note.set(f"已采集 {len(self.samples)} 组。改变倾角、距离、位置后再按空格。")
        for role, im in zip(ROLES, self.raw):
            cv.imencode(".png", im)[1].tofile(str(self.folder/f"{role}_{len(self.samples):03d}.png"))

    def save(self, event=None):
        if self.done:
            return
        try:
            if intrinsics() != self.params:
                raise ValueError("内参发生变化，请返回并重新打开")
            if self.desk:
                if self.recording or len(self.samples) != 60:
                    raise ValueError("请先按空格，完成 60 帧采集")
                if read(STEREO) != self.stereo:
                    raise ValueError("双目参数已更新，请重新打开")
                results = solve_desk(self.samples, self.params, self.stereo)
                info = "主 / 辅联合重投影 RMS   " + " / ".join(f"{p['joint_rms_px']:.3f}" for p in results) + " px"
                if max(p["joint_rms_px"] for p in results) > 2:
                    raise ValueError(info + "，偏差过大，请检查双目参数和纸张平整度")
                files, retire = dict(zip(PLANES, results)), ()
            else:
                result = solve_stereo(self.samples, self.params)
                info = f"双目 RMS {result['rms_px']:.3f} px   基线 {result['baseline_mm']:.1f} mm"
                if result["rms_px"] > 1.5 and not messagebox.askyesno("复核", info + "，误差偏大，仍要保存吗？"):
                    return
                files, retire = {STEREO:result}, PLANES
            for value in files.values():
                value["captures"] = str(self.folder)
            cam.save_results(files, retire)
            self.done = True
            self.note.set("已保存   " + info + "   ·   按 Esc 返回")
        except Exception as exc:
            messagebox.showerror("未保存", str(exc), parent=self.root)

    def tick(self):
        try:
            self.update()
        except Exception as exc:
            messagebox.showerror("相机读取异常", str(exc), parent=self.root)
            self.root.destroy()
            return
        self.timer = self.root.after(30, self.tick)

    def update(self):
        if not all(cap.grab() for cap in self.caps):
            raise RuntimeError("无法同时采集双目画面，请检查连接")
        self.raw = [cap.retrieve()[1] for cap in self.caps]
        views, detections, counts = [], [], []
        for im, intr in zip(self.raw, self.params):
            if im is None or im.shape[:2] != (480,640):
                raise RuntimeError("相机帧无效")
            v = loc.undistort_frame(im, intr) if self.desk else im.copy()
            if self.desk:
                found = loc.detect_board_tags(v, TAGS)
                detections.append(found)
                counts.append(len(found))
                for k, pts in found:
                    cv.polylines(v,[pts.astype(np.int32)],True,(10,230,90),2)
                    cv.putText(v,str(k),tuple(pts[0].astype(int)),0,.6,(0,180,0),2)
            else:
                pts, ids, _, _ = cam.detect_charuco(cv.cvtColor(im,cv.COLOR_BGR2GRAY),self.detector)
                detections.append((pts,ids))
                counts.append(0 if ids is None else len(ids))
                if ids is not None:
                    cv.aruco.drawDetectedCornersCharuco(v,pts.reshape(-1,1,2),ids.astype(np.int32).reshape(-1,1))
            views.append(cv.resize(v,(480,360)))
        if self.desk:
            self.pending = detections if all([k for k,_ in v] == list(TAGS) for v in detections) else None
            track = None if self.pending is None else (np.arange(24), *[np.vstack([p for _,p in v]) for v in detections])
        else:
            self.pending = track = pair_points(detections)
        still = False
        if track is not None and self.previous is not None:
            common, i, j = np.intersect1d(track[0], self.previous[0], return_indices=True)
            still = len(common)>=8 and max(np.mean(np.linalg.norm(a[i]-b[j],axis=1))
                                          for a,b in zip(track[1:],self.previous[1:])) < 1.5
        self.stable = self.stable+1 if still else 0
        if not still:
            self.previous = track
        if self.recording:
            if not still:
                self.samples.clear()
                self.recording = False
                self.note.set("码缺失或标定板移动，本批已重置。稳定后按空格重采。")
            else:
                self.samples.append(self.pending)
                if len(self.samples) == 60:
                    self.recording = False
                    self.note.set("60 帧已采齐，请按回车计算并保存。")
        common = "" if self.desk else f"共同角点 {0 if track is None else len(track[0])}   "
        state = "已保存" if self.done else ("已稳定" if self.stable>=3 else "等待稳定")
        self.live.set(f"主 / 辅   {counts[0]} / {counts[1]}     {common}  {state}     已采 {len(self.samples)}")
        photo = ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(np.hstack(views),cv.COLOR_BGR2RGB)))
        self.video.configure(image=photo)
        self.video.image = photo


def main():
    if len(sys.argv) == 1:
        wizard()
        return
    caps = []
    try:
        for role in ROLES:
            caps.append(loc.open_camera(role)[0])
        root = tk.Tk()
        ui = Dual(root, caps, sys.argv[1]=="desk")
        root.mainloop()
    finally:
        for cap in caps:
            cap.release()


if __name__ == "__main__":
    main()
