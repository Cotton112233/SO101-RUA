"""09B: paired prospective validation. The live session loads two frozen models."""
import argparse
import hashlib
import json
import tkinter as tk
from pathlib import Path

import numpy as np

import arm_registration as ar
from register_arm import Session, save

DIAG = ar.PROJECT / "diagnostics"
OUT = DIAG / "elbow_validation"
FROZEN = OUT / "frozen_models.json"
COUNT = 8


def read(path):
    return path.read_bytes(), json.loads(path.read_text(encoding="utf-8"))


def adjusted(rows, offset):
    return [dict(r, q_deg=np.array(r["q_deg"])+[0., 0., offset, 0., 0.]) for r in rows]


def freeze(review):
    # Reconstruct both transforms from the original training set only. The reused
    # 4-point holdout is a reproducibility check, never part of the new test.
    _, report = read(review)
    source = DIAG / "registration" / Path(report["source"]).name
    raw, batch = read(source)
    _, poses, hashes = ar.geometry()
    if hashlib.sha256(raw).hexdigest() != report["sha256"] or hashes != batch["inputs"]:
        raise ValueError("原始记录或标定参数已变更")
    if batch["fit"]["carrier"] != "gripperframe" or batch["tag_id"] != 46 or batch["size_mm"] != 20:
        raise ValueError("仅支持本次夹爪 ID 46 的 20 mm 贴纸")
    delta = float(report["elbow_fit"]["offset_deg"])
    candidate = ar.fit(adjusted(batch["train"], delta), poses)
    models = dict(original=batch["fit"], elbow_fit=candidate)
    for key, model in models.items():
        off = 0.0 if key == "original" else delta
        model["elbow_offset_deg"] = off
        check = ar.evaluate(model, adjusted(batch["holdout"], off), poses)["holdout"]
        if not np.allclose(check["center_errors_mm"], report[key]["holdout"]["center_errors_mm"], atol=.001):
            raise ValueError("旧批次复算与分析报告不一致")
    frozen = dict(source=source.name, source_sha256=report["sha256"], inputs=hashes,
                  cached=batch["follower"]["cached"], models=models, tag_id=46, size_mm=20,
                  fit_count=len(batch["train"]), diagnostic_only=True)
    if FROZEN.exists() and read(FROZEN)[1] != frozen:
        raise ValueError("已有不同的冻结模型，保留原文件")
    save(FROZEN, frozen)
    print(FROZEN, delta)


def compare(frozen, rows, poses):
    metrics = {}
    for key, model in frozen["models"].items():
        points = adjusted(rows, model["elbow_offset_deg"])
        result = ar.evaluate(model, points, poses)
        fk, _, xyz = ar.data(points, model["carrier"])
        pred = ar.predict(fk, np.array(model["desk_from_base"]), np.array(model["carrier_from_tag"]))
        result["residual_xyz_mm"] = (pred-xyz).mean(1).tolist()
        metrics[key] = result
    old, new = (metrics[k]["holdout"] for k in ("original", "elbow_fit"))
    improved = np.array(new["center_errors_mm"]) < old["center_errors_mm"]
    metrics["improved_count"] = int(improved.sum())
    metrics["rms_reduction_mm"] = old["center_rms_mm"] - new["center_rms_mm"]
    metrics["tcp_verified"] = False
    return metrics


class Validation(Session):
    def __init__(self, root):
        super().__init__(root)
        self.path = OUT / ("test_" + self.path.name)
        root.title("GeoGrasp  /  09B   肘关节补偿复测   ·   仅读取 COM8")
        self.stats.configure(text="同一组新姿态检验两个固定模型，不写舵机参数。")

    def begin(self):
        raw, frozen = read(FROZEN)
        if frozen["inputs"] != self.data["inputs"] or frozen["cached"] != self.reader.meta["cached"]:
            raise ValueError("相机、机械臂模型或舵机标定已改变，不能直接比较")
        self.data.update(frozen_sha256=hashlib.sha256(raw).hexdigest(), frozen=frozen,
                         purpose="new_paired_validation_only", tcp_verified=False)
        self.phase = "验证"
        self.note.configure(text="按一次空格开始。托稳从臂，双目均看到 ID 46 后停约 1 秒，计数增加再换位置。")

    def refresh(self):
        n = len(self.test)
        status = "已保存" if self.phase=="完成" else "自动采集中" if self.active else "已暂停"
        self.title.configure(text=f"09B   独立复测   ·   {n} / {COUNT}     {status}     只读 COM8")
        tips = ("近处偏左", "近处偏右", "远处偏左", "远处偏右",
                "中间偏低，接近抓取高度", "中间抬高约 5 cm",
                "换个位置，手腕略向左转", "换个位置，手腕略向右转")
        if n < COUNT:
            self.guide.configure(text=f"第 {n+1} 组建议    {tips[n]}。保持夹爪开度，不碰桌面，手不要挡码。")
        offset = self.data["frozen"]["models"]["elbow_fit"]["elbow_offset_deg"]
        self.stats.configure(text=f"计算时对照原模型与肘部 {offset:+.2f}° 模型。不会移动或托住从臂，退出不改变力矩。")

    def accept(self, row):
        self.history.clear()
        self.test.append(row)
        save(self.path, self.data)
        self.root.bell()
        if len(self.test) < COUNT:
            self.note.configure(text="已保存，请换姿态。空格暂停，退格撤销上一组。",foreground="#087957")
            self.refresh()
            return
        self.active = False
        self.phase = "完成"
        self.release()
        result = compare(self.data["frozen"], self.test, self.poses)
        self.data["comparison"] = result
        save(self.path, self.data)
        self.refresh()
        old, new = (result[k]["holdout"] for k in ("original", "elbow_fit"))
        self.note.configure(text=f"贴纸中心 RMS   原模型 {old['center_rms_mm']:.2f} mm    补偿后 {new['center_rms_mm']:.2f} mm    改善 {result['improved_count']} / {COUNT} 组")
        screen = "通过初筛" if result["elbow_fit"]["tag_screen_passed"] else "未通过初筛"
        self.guide.configure(text=f"补偿后最大误差 {new['center_max_mm']:.2f} mm    角点 RMS {new['corner_rms_px']:.2f} px    {screen}。实际夹尖位置待标定。")
        self.stats.configure(text=f"新记录已保存到 diagnostics/elbow_validation/{self.path.name}")
        self.cameras.configure(text="最后一帧  ·  已释放串口和相机。请安放好从臂再松手。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    else:
        window = tk.Tk()
        session = Validation(window)
        try:
            window.mainloop()
        finally:
            session.release()
