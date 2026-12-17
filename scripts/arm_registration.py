"""Step 09. Offline joint fit of desk <- base and gripperframe <- ID 46."""
import json
import hashlib

import cv2 as cv
import numpy as np

import locate as loc
from kinematics import Arm, MODEL, PROJECT

CAL = PROJECT / "calibration"
ROLES = ("world", "aux")
TRAIN, TEST = 12, 4
HALF = loc.SERVO_TAG_MM / 2
SQUARE = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float)*HALF


def geometry():
    paths = [CAL/f"{role}_plane.json" for role in ROLES] + [CAL/"stereo.json", MODEL]
    planes = [json.loads(p.read_text(encoding="utf-8")) for p in paths[:2]]
    stereo = json.loads(paths[2].read_text(encoding="utf-8"))
    if any(p["camera"] != role or p["joint_pose"]["stereo_date"] != stereo["created_at"]
           or p["intrinsics"]["image_size"] != [640, 480] for p, role in zip(planes, ROLES)):
        raise ValueError("05 桌面参数与当前双目标定不一致")
    poses = [loc.solve_plane_pose(p) for p in planes]
    if any(p is None for p in poses):
        raise ValueError("缺少 05 桌面参数")
    return planes, poses, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def rotation(M):
    u, _, v = np.linalg.svd(M)
    return u @ np.diag([1., 1., np.linalg.det(u @ v)]) @ v


def transform(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def project(xyz, cameras):
    views = []
    for p in cameras:
        cam = xyz @ p["R"].T + p["tvec"].ravel()
        pix = cam @ p["K"].T
        views.append(pix[..., :2] / np.maximum(1., pix[..., 2:]))
    return np.stack(views, axis=1)


def data(rows, carrier):
    arm = Arm()
    index = {"gripperframe": -1, "wrist": 4}[carrier]
    fk = np.stack([arm.chain(r["q_deg"])[index] for r in rows])
    uv = np.array([r["rectified_px"] for r in rows])
    xyz = np.array([r["corners_mm"] for r in rows])
    return fk, uv, xyz


def predict(fk, X, Y):
    T = X @ fk @ Y
    return SQUARE @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]


def initialize(fk, xyz):
    # For tag centers c_i, solve R_i o + t_i = A c_i + b in the base frame.
    R, t, c = fk[:, :3, :3], fk[:, :3, 3], xyz.mean(axis=1)
    M = (R - R.mean(axis=0)).reshape(-1, 3)
    if np.linalg.svd(M, compute_uv=False)[-1] < 0.16:
        raise ValueError("姿态方向过于相似，请分别改变腕部旋转和俯仰后补采")
    if np.linalg.svd(c-c.mean(0), compute_uv=False)[1] < 40:
        raise ValueError("采点集中在一条线上，请向左右、远近分散补采")
    # Start with site positions, then alternate proper rotation and offset fits.
    offset = np.zeros(3)
    for _ in range(35):
        points = t + R @ offset
        A = rotation((c-c.mean(0)).T @ (points-points.mean(0)))
        rhs = (c-c.mean(0)) @ A - (t-t.mean(0))
        offset = np.linalg.lstsq(M, rhs.ravel(), rcond=None)[0]
    X = transform(A, c.mean(0) - A @ (t + R @ offset).mean(0))
    tag_R = np.stack([rotation((corners-c0).T @ SQUARE) for corners, c0 in zip(xyz, c)])
    Y = transform(rotation((R.transpose(0, 2, 1) @ A.T @ tag_R).sum(0)), offset)
    return X, Y


def step(T, d):
    return transform(cv.Rodrigues(d[:3]/100)[0] @ T[:3, :3], T[:3, 3]+d[3:])


def fit(rows, cameras, carrier="gripperframe"):
    fk, uv, xyz = data(rows, carrier)
    X, Y = initialize(fk, xyz)

    def residual(a, b):
        return (project(predict(fk, a, b), cameras) - uv).ravel()

    def loss(r):
        return np.sum(np.sqrt(1+(r/2)**2)-1)

    damping = 1e-3
    for _ in range(50):
        r = residual(X, Y)
        J = np.column_stack([(residual(step(X, d[:6]), step(Y, d[6:]))-r)/1e-4
                             for d in np.eye(12)*1e-4])
        W = (1+(r/2)**2)**(-0.5)
        H = J.T @ (W[:, None]*J)
        delta = np.linalg.solve(H + damping*np.eye(12), -J.T @ (W*r))
        if np.linalg.norm(delta) < 1e-6:
            break
        a, b = step(X, delta[:6]), step(Y, delta[6:])
        if loss(residual(a, b)) < loss(r):
            X, Y, damping = a, b, max(1e-9, damping/3)
        else:
            damping *= 10
    if np.linalg.cond(J) > 1500:
        raise ValueError("位置或方向变化不足，请换位置并改变腕部角度补采")
    return dict(carrier=carrier, desk_from_base=X.tolist(), carrier_from_tag=Y.tolist(),
                condition=float(np.linalg.cond(J)), train=score(rows, cameras, X, Y, carrier))


def score(rows, cameras, X, Y, carrier):
    fk, uv, xyz = data(rows, carrier)
    points = predict(fk, X, Y)
    pix = project(points, cameras) - uv
    errors = np.linalg.norm((points-xyz).mean(1), axis=1)
    return dict(n=len(rows), center_errors_mm=errors.tolist(), center_median_mm=float(np.median(errors)),
                center_rms_mm=float(np.sqrt(np.mean(errors**2))), center_max_mm=float(errors.max()),
                corner_rms_px=float(np.sqrt(np.mean(np.sum(pix**2, axis=-1)))))


def solve(training, cameras):
    if len(training) < TRAIN:
        raise ValueError(f"拟合至少需 {TRAIN} 组")
    q = np.array([r["q_deg"] for r in training])
    if np.ptp(q[:, 4]) < 20:
        raise ValueError("请轻转手腕，左右各补一组，让旋转跨度达到 20°")
    result = fit(training, cameras)
    # If the sticker was installed upstream of roll, it will not rotate with the jaw.
    try:
        alt = fit(training, cameras, "wrist")
    except ValueError:
        alt = None
    if alt and alt["train"]["corner_rms_px"] < 0.7*result["train"]["corner_rms_px"]:
        result = alt
    return result


def evaluate(result, holdout, cameras):
    if len(holdout) < TEST:
        raise ValueError("验证点不足")
    s = score(holdout, cameras, np.array(result["desk_from_base"]),
              np.array(result["carrier_from_tag"]), result["carrier"])
    # Screening criteria only. Tag agreement does not measure TCP accuracy.
    ok = all(x["center_rms_mm"] <= 5 and x["center_max_mm"] <= 9 and x["corner_rms_px"] <= 4
             for x in (result["train"], s))
    return dict(holdout=s, tag_screen_passed=bool(ok), tcp_verified=False)
