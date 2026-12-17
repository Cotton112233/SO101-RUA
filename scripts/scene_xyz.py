"""Stereo tabletop scan and offline 3D approach paths. No motor or wrist access."""
import argparse
import os
from contextlib import ExitStack
from datetime import datetime
import json

import cv2 as cv
import numpy as np

import grasp_demo as gd
import tool_geometry as tcp_geometry
import arm_registration as ar
import kinematics as kin
import locate as loc
from register_arm import save


def approach(item,name,scene,reg,poses):
    center=gd.cube_reference(item)
    goal=center.copy()
    goal[2]+=tcp_geometry.GRASP_Z_MM-15.
    arm=kin.Arm()
    limits=kin.calibrated_model_limits_deg(reg["cached"],arm,3)
    X=np.array(reg["desk_from_base"])
    offset=np.array(reg["midpoint_offsets_deg"])
    cands=gd.generate_grasp_candidates(center[:2],reg,dict(tcp_in_gripperframe_mm=tcp_geometry.TCP_GF_MM),
            arm,limits,target_z=goal[2],pitches=(66.,60.,55.,50.,45.,40.),rolls=(0.,),
            backoff_mm=tcp_geometry.PREGRASP_BACKOFF_MM,obstacles=gd._scene_obstacles(scene,name),poses=poses)
    for c in sorted(cands,key=lambda r:(r["pitch_deg"]!=66.,-r["score"])):
        if not c["collision_free"]:continue
        seed=np.array(c["q_grasp_model_deg"])
        direction=(X@arm.forward(seed))[:3,0]
        path=[]
        for dist in np.linspace(110.,0.,56):
            xyz=goal-dist*direction
            try:
                gd.validate_desk_target(xyz)
                sol=tcp_geometry._solve_pose(arm,X,offset,limits,xyz,seed,c["pitch_deg"])
            except (RuntimeError,ValueError):
                break
            if path and max(abs(sol["q_model_deg"]-seed))>4:break
            seed=sol["q_model_deg"]
            z_tip=(sol["T_desk_gf"]@np.array([6.3,0,-4.,1.]))[2]
            if z_tip<3:break
            path.append(dict(backoff_mm=float(dist),xyz_mm=xyz.round(3).tolist(),
                             q_model_deg=seed.round(4).tolist(),ik_error_mm=round(float(sol["pos_err_mm"]),4),
                             estimated_fixed_tip_z_mm=round(float(z_tip),3)))
        if len(path)==56:
            return dict(status="simulation_only",cube_center_mm=center.tolist(),pitch_deg=c["pitch_deg"],
                        high_mm=path[0]["xyz_mm"],pregrasp_mm=path[26]["xyz_mm"],target_mm=path[-1]["xyz_mm"],
                        path=path)
    return dict(status="no_checked_approach",cube_center_mm=center.tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open",action="store_true")
    args=parser.parse_args()
    folder=ar.PROJECT/"diagnostics"/"scene_xyz"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    planes,poses,hashes=ar.geometry()
    reg=json.loads(gd.REG_PATH.read_text(encoding="utf8"))
    if reg["inputs"]!=hashes:raise ValueError("标定版本不一致")
    with ExitStack() as stack:
        caps=[]
        for role in ar.ROLES:
            cap,_=loc.open_camera(role)
            stack.callback(cap.release)
            caps.append(cap)
        scene,views=gd.scan_scene_dual_cam(caps,planes,poses,n_frames=15)
    report=dict(frame="desk XYZ mm",inputs=hashes,scene=scene,plans={},tcp_assumption_mm=tcp_geometry.TCP_GF_MM.tolist(),
                physical_execution=False,tcp_measured=False)
    save(folder/"scene.json",report)
    for name,item in scene.items():
        print(name,item["xyz_mm"],item["method"],item["stereo_frames"],"Z span",item["z_span_mm"],flush=True)
        if not name.endswith("_block"):continue
        try:
            plan=approach(item,name,scene,reg,poses)
        except ValueError as exc:
            plan=dict(status="rejected",reason=str(exc))
        report["plans"][name]=plan
        print({k:v for k,v in plan.items() if k!="path"},flush=True)
        if not plan.get("path"):continue
        pts=np.array([row["xyz_mm"] for row in plan["path"]])
        for im,cam in zip(views,poses):
            uv=cv.projectPoints(pts,cam["rvec"],cam["tvec"],cam["K"],None)[0].reshape(-1,2).round().astype(np.int32)
            cv.polylines(im,[uv],False,(255,210,0),2,cv.LINE_AA)
            for i in (0,26,-1):cv.circle(im,tuple(uv[i]),4,(20,190,255),-1)
    for j,im in enumerate(views):
        im=cv.copyMakeBorder(im,26+23*len(scene),0,0,0,cv.BORDER_CONSTANT,value=(31,38,43))
        views[j]=im
        cv.putText(im,f"Camera {j+1}  |  Desk XYZ mm  |  IK preview only",(10,18),cv.FONT_HERSHEY_SIMPLEX,.5,(240,240,240),1,cv.LINE_AA)
        for i,(name,item) in enumerate(scene.items()):
            label=f"{name}    {item['xyz_mm']}    {item['stereo_frames']}/15"
            cv.putText(im,label,(10,42+i*23),cv.FONT_HERSHEY_SIMPLEX,.52,(136,235,207),1,cv.LINE_AA)
    cv.imwrite(str(folder/"preview.png"),np.hstack(views))
    save(folder/"scene.json",report)
    print(folder)
    if args.open:
        os.startfile(folder/"preview.png")

if __name__=="__main__":
    main()
