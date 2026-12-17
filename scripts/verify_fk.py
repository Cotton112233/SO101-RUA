"""Optional independent numeric check with MuJoCo. No devices opened."""
import hashlib
import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from kinematics import Arm, BODIES, JOINTS, MODEL, PROJECT, SITE


def engine():
    root = ET.parse(MODEL).getroot()
    # Mesh assets are absent here. Explicit body inertias and kinematic tree stay intact.
    root.remove(root.find("asset"))
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            body.remove(geom)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if tuple(model.joint(i).name for i in range(model.njnt)) != JOINTS+("gripper",):
        raise ValueError("Unexpected MuJoCo joint order")
    return model


def main():
    arm = Arm()
    model = engine()
    data = mj.MjData(model)
    directory = PROJECT / "diagnostics"
    paths = sorted(directory.glob("joints_*.json"))
    report = dict(model=MODEL.name, sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                  mujoco=mj.__version__, records={}, synthetic=256, seed=101,
                  physical_accuracy_verified=False)
    rng = np.random.default_rng(report["seed"])
    poses = list(rng.uniform(*arm.limits_deg.T, size=(report["synthetic"], 5)))
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        report["records"][path.name] = len(record["frames"])
        poses.extend([f["units"][j] for j in JOINTS] for f in record["frames"])
    peak = np.zeros(4)
    jac = np.zeros((6, model.nv))
    sid = model.site(SITE).id
    body_ids = [model.body(b).id for b in BODIES]
    for q in poses:
        chain = arm.chain(q)
        data.qpos[:5] = np.deg2rad(q)
        data.qpos[5] = rng.uniform(*model.jnt_range[5])
        mj.mj_forward(model, data)
        xyz = np.vstack((data.xpos[body_ids], data.site_xpos[sid])) * 1000
        rot = np.vstack((data.xmat[body_ids], data.site_xmat[sid])).reshape(-1, 3, 3)
        mj.mj_jacSite(model, data, jac[:3], jac[3:], sid)
        jac[:3] *= 1000
        err = np.abs(jac - np.column_stack((arm.jacobian(q), np.zeros(6))))
        peak = np.maximum(peak, [np.linalg.norm(chain[:, :3, 3]-xyz, axis=1).max(),
                                 np.abs(chain[:, :3, :3]-rot).max(), err[:3].max(), err[3:].max()])
    report.update(total=len(poses), max_position_mm=peak[0], max_rotation_element=peak[1],
                  max_linear_jac_mm_per_rad=peak[2], max_angular_jac=peak[3],
                  passed=bool(np.all(peak < [1e-8, 1e-10, 1e-8, 1e-10])))
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result)
    directory.mkdir(exist_ok=True)
    (directory/"fk_verification.json").write_text(result, encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
