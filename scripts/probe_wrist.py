"""Read-only preflight. No robot configuration or torque changes."""
from pathlib import Path
import json
from contextlib import ExitStack
from datetime import datetime

import cv2 as cv
import numpy as np

import arm_registration as ar
import locate as loc
from check_joints import Monitor, PROJECT, NAMES
import grasp_demo as gd

OUT = PROJECT/"diagnostics"/"wrist_alignment"
def main():
    out = OUT/("probe_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True)
    print(out,flush=True)
    planes,poses,hashes=ar.geometry()
    reg=json.loads(gd.REG_PATH.read_text(encoding="utf8"))
    if reg["inputs"]!=hashes:
        raise ValueError("外参与当前输入不一致")
    m=Monitor()
    try:
        m.open()
        if m.meta["mismatches"] or m.cfg!=reg["cached"]:
            raise ValueError("编码器标定不一致")
        f=m.sample()
        print(f,flush=True)
        for key in ["Operating_Mode","Present_Temperature","Present_Voltage","P_Coefficient","I_Coefficient","D_Coefficient"]:
            try: print(key,m.read(key),flush=True)
            except KeyError:print(key,'unsupported')
        (out/"status.json").write_text(json.dumps(f,indent=2),encoding="utf8")
    finally:
        m.close()
    with ExitStack() as stack:
        caps=[]
        for role in ("world","aux","wrist"):
            cap,idx=loc.open_camera(role)
            print(role,idx,flush=True)
            stack.callback(cap.release)
            caps.append(cap)
            ok,im=cap.read()
            if not ok:raise ValueError("missing frame")
            if not cv.imwrite(str(out/f"view_{role}.png"),im):
                raise IOError(role)
        scene,_=gd.scan_scene_dual_cam(caps[:2],planes,poses,n_frames=12)
        print(scene)
        (out/"scene.json").write_text(json.dumps(scene,indent=2),encoding="utf8")
        for name,cap in zip(("world","aux","wrist"),caps):
            ok,im=cap.read()
            if not ok:raise ValueError("missing frame")
            if not cv.imwrite(str(out/f"view_{name}.png"),im):
                raise IOError(name)

if __name__=="__main__":
    main()
