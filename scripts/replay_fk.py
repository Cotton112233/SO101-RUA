"""Build a self-contained step 08 replay from a step 07 log. No live I/O."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from kinematics import Arm, JOINTS, PROJECT

NAMES = JOINTS + ("gripper",)
DIAG = PROJECT / "diagnostics"


def replay(path):
    log = json.loads(path.read_text(encoding="utf-8"))
    arm = Arm()
    frames = log["frames"]
    t = np.array([f["t_s"] for f in frames], float)
    if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError("记录为空或时间戳异常")
    q = np.array([[f["units"][n] for n in NAMES] for f in frames], float)
    raw = np.array([[f["raw"][n] for n in NAMES] for f in frames], int)
    bounds = np.array([[log["cached"][n][k] for k in ("range_min", "range_max")] for n in NAMES])
    outside = (raw < bounds[:, 0]) | (raw > bounds[:, 1])
    model = (q[:, :5] < arm.limits_deg[:, 0]) | (q[:, :5] > arm.limits_deg[:, 1])
    chain = np.array([arm.chain(row[:5]) for row in q])
    points = chain[:, :, :3, 3]
    # Endpoints of local XYZ axes make wrist roll visible even with a stationary tool.
    axes = points[:, -1:, :] + 45*chain[:, -1, :3, :3].transpose(0, 2, 1)
    return dict(source=path.name, port=log["port"], mismatch=bool(log["mismatches"]),
                torqueOff=all(f["torque"][n] == 0 for f in frames for n in NAMES),
                time=(t-t[0]).round(5).tolist(), q=q.round(3).tolist(),
                points=np.concatenate((points, axes), axis=1).round(3).tolist(),
                ticks=raw.tolist(), outside=outside.tolist(), model=model.tolist(),
                span=np.ptp(q, axis=0).round(2).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    path = args.record or max(DIAG.glob("joints_*.json"), key=lambda p: p.stat().st_mtime_ns, default=None)
    if path is None:
        raise SystemExit("请先运行 07 并按 Esc 保存。")
    data = replay(path)
    html = Path(__file__).with_name("replay_fk.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    DIAG.mkdir(exist_ok=True)
    result = DIAG / ("08-" + path.stem + ".html")
    result.write_text(html.replace("__RECORD__", payload), encoding="utf-8")
    print(result)
    if args.open:
        os.startfile(result)


if __name__ == "__main__":
    main()
