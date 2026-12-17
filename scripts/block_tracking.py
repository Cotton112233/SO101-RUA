"""Paired world-camera stream for passive tracking and guarded stacking."""
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Condition, Event, Thread
import csv
import time

import cv2 as cv
import numpy as np

import grasp_tolerances as gt

import locate as loc

COLORS={"red":(98,105,255),"green":(117,230,121),"blue":(255,165,70)}
CAMERA_ROLES=("world","aux")


@dataclass
class Pair:
    seq:int
    stamp:float
    raw:list
    views:list
    markers:list
    xyz:dict
    status:dict
    ray_gap:dict=field(default_factory=dict)
    fused:dict=field(default_factory=dict)
    wall_time:float|None=None


def project_pixel_to_z(pixel_uv,pose,z_mm):
    """Intersect a rectified camera ray with the horizontal desk plane z = z_mm."""
    if pixel_uv is None or pose is None:
        return None
    u,v=float(pixel_uv[0]),float(pixel_uv[1])
    if not (np.isfinite(u) and np.isfinite(v) and np.isfinite(z_mm)):
        return None
    ray_cam=np.asarray(pose["K_inv"],float)@np.array([u,v,1.0],float)
    ray_desk=np.asarray(pose["R"],float).T@ray_cam
    if abs(float(ray_desk[2]))<1e-6:
        return None
    cam_pos=np.asarray(pose["cam_pos_mm"],float)
    t=(float(z_mm)-cam_pos[2])/float(ray_desk[2])
    if t<=0.0:
        return None
    pt=cam_pos+t*ray_desk
    if not np.isfinite(pt).all():
        return None
    return pt


def measure(ims,planes,poses,seq,stamp,wall_time=None):
    views=[]
    markers=[]
    rings=[]
    for im,plane in zip(ims,planes):
        if im is None:
            views.append(None)
            markers.append({})
            rings.append(None)
            continue
        result,_,proc,_=loc.locate_from_plane(im,plane,servo_tag_id=0)
        views.append(proc)
        markers.append(result["approximate_color_projections"])
        rings.append(result.get("tape_ring"))
    xyz={}
    status={}
    ray_gap={}
    fused={}
    ring=loc._fuse_object(*rings,*poses,70.)
    if ring is not None:
        fused["tape_ring"]=ring
    for name in COLORS:
        found=[m.get(name) for m in markers]
        obj=loc._fuse_object(*found,*poses,180.)
        if obj is not None:
            fused[name]=obj
            if obj.get("ray_gap_mm") is not None:
                ray_gap[name]=float(obj["ray_gap_mm"])
        if obj is None:
            status[name]="LOST"
        elif any(o is None for o in found):
            status[name]="ONE CAMERA"
        elif (obj["method"]!="stereo_3d" or obj.get("ray_gap_mm") is None
              or not 0<=obj["ray_gap_mm"]<=gt.STEREO_GAP_MM
              or not np.isfinite(obj["xyz_mm"]).all()):
            status[name]="UNCERTAIN"
        else:
            xyz[name]=np.array(obj["xyz_mm"],float)
            status[name]="3D"
    return Pair(seq,float(stamp),ims,views,markers,xyz,status,ray_gap=ray_gap,
                fused=fused,wall_time=time.time() if wall_time is None else float(wall_time))


def capture(caps,planes,poses,seq, *, frames_only=False):
    grabbed=[bool(c.grab()) if c is not None else False for c in caps]
    if not any(grabbed):
        raise RuntimeError("所有世界相机均取帧失败")
    stamp=time.monotonic()
    wall=time.time()
    ims=[]
    for c,ok in zip(caps,grabbed):
        if not ok or c is None:
            ims.append(None)
            continue
        r_ok,im=c.retrieve()
        ims.append(im if (r_ok and im is not None and im.shape==(480,640,3)) else None)
    if not any(im is not None for im in ims):
        raise RuntimeError("所有世界相机画面均异常")
    if frames_only:
        views = [loc.undistort_frame(im, p["intrinsics"]) if im is not None else None
                 for im, p in zip(ims, planes)]
        return Pair(seq, stamp, ims, views, [{}, {}], {}, {}, wall_time=wall)
    return measure(ims,planes,poses,seq,stamp,wall_time=wall)


def limits(plan):
    out={}
    if hasattr(plan,"pickup_xy") and hasattr(plan,"pickup_radius"):
        out["red"]=(plan.pickup_xy,plan.pickup_radius)
    if hasattr(plan,"support_xy") and hasattr(plan,"support_radius"):
        out["green"]=(plan.support_xy,plan.support_radius)
    return out


def render(pair,plan,fps):
    panel=np.full((82,1280,3),(33,27,22),np.uint8)
    cv.putText(panel,f"STEREO   |   DESK XYZ (mm)    |    {fps:.1f} Hz    |    XY offset from reference",
               (14,23),cv.FONT_HERSHEY_SIMPLEX,.56,(230,224,216),1,cv.LINE_AA)
    views=[im.copy() for im in pair.views]
    lim=limits(plan)
    col_w=1280//max(1,len(COLORS))
    for i,(name,color) in enumerate(COLORS.items()):
        for view,markers in zip(views,pair.markers):
            if name in markers:
                x,y=np.rint(markers[name]["pixel"]).astype(int)
                cv.circle(view,(x,y),24,color,2,cv.LINE_AA)
                cv.drawMarker(view,(x,y),color,cv.MARKER_CROSS,13,2)
        label=pair.status.get(name,"LOST")
        if name in pair.xyz:
            x,y,z=pair.xyz[name]
            if name in lim:
                origin,radius=lim[name]
                dist=np.linalg.norm(pair.xyz[name][:2]-origin)
                zone="OUT" if dist>radius else ("Z?" if not 8<=z<=27 else "IN")
                label=f"{x:5.1f} {y:5.1f} {z:4.1f} | {dist:.0f}/{radius:g} {zone}"
            else:
                label=f"{x:5.1f} {y:5.1f} {z:4.1f}"
        cv.putText(panel,f"{name.upper()} {label}",(12+col_w*i,61),
                   cv.FONT_HERSHEY_SIMPLEX,.50,color,2,cv.LINE_AA)
    if not views:
        return panel
    return cv.resize(np.vstack([panel,np.hstack(views)]),(1024,450),interpolation=cv.INTER_AREA)


class Stream:
    """The only reader of both world cameras while active. No serial or UI access."""
    def __init__(self,caps,planes,poses,folder=None, *, frames_only=False):
        self.frames_only=frames_only
        self.caps=caps
        self.planes=planes
        self.poses=poses
        self.folder=folder
        self.cv=Condition()
        self.history=deque(maxlen=12)
        self.error=None
        self.stop=Event()
        self.worker=Thread(target=self.run,daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.worker.join()

    def run(self):
        try:
            start=time.monotonic()
            sink = nullcontext() if self.folder is None else (self.folder/"tracking.csv").open("w",newline="",encoding="utf8")
            with sink as f:
                if f:
                    out=csv.writer(f)
                    out.writerow(["frame","elapsed_s"]+[name+"_"+field for name in COLORS
                        for field in ("status","x_mm","y_mm","z_mm","ray_gap_mm")])
                seq=0
                while not self.stop.is_set():
                    seq+=1
                    pair=capture(self.caps,self.planes,self.poses,seq,frames_only=self.frames_only)
                    if f:
                        row=[seq,round(pair.stamp-start,4)]
                        for name in COLORS:
                            gap=pair.ray_gap.get(name,"")
                            row.extend([pair.status.get(name,"LOST"),*pair.xyz.get(name,("","","")),
                                        "" if gap=="" else round(float(gap),3)])
                        out.writerow(row)
                        if seq%10==0:f.flush()
                    with self.cv:
                        self.history.append(pair)
                        self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                self.error=exc
                self.cv.notify_all()

    def recent(self,after=0):
        with self.cv:
            ok=self.cv.wait_for(lambda:self.error or (self.history and self.history[-1].seq>after),timeout=1.5)
            if self.error:raise RuntimeError("双目跟踪失败") from self.error
            if not ok or time.monotonic()-self.history[-1].stamp>.6:
                raise RuntimeError("双目数据过期")
            return list(self.history)


def rate(frames):
    return (len(frames)-1)/max(.001,frames[-1].stamp-frames[0].stamp)


def measure_window(frames,name,*,window=6,now=None):
    """Compute real unmixed stereo statistics over the last `window` frames.

    Never fabricates frame counts, XY spread, Z span, ray gap, or timestamps.
    """
    if not frames:
        return None
    recent=list(frames[-window:])
    valid_indices=[]
    pts=[]
    gaps=[]
    stamps=[]
    wall_times=[]
    for idx,f in enumerate(recent):
        if name in f.xyz and f.status.get(name,"3D")=="3D":
            p=np.asarray(f.xyz[name],float)
            if p.shape==(3,) and np.isfinite(p).all():
                valid_indices.append(idx)
                pts.append(p)
                stamps.append(float(f.stamp))
                if getattr(f,"wall_time",None) is not None:
                    wall_times.append(float(f.wall_time))
                g=getattr(f,"ray_gap",{}).get(name)
                if g is None and hasattr(f,"fused") and isinstance(f.fused.get(name),dict):
                    g=f.fused[name].get("ray_gap_mm")
                if g is not None and np.isfinite(g):
                    gaps.append(float(g))
    if not pts:
        return None
    arr=np.vstack(pts)
    med=np.median(arr,axis=0)
    xy_spread=float(np.max(np.linalg.norm(arr[:,:2]-med[:2],axis=1)))
    z_span=float(np.ptp(arr[:,2]))
    last_idx=valid_indices[-1]
    missing_tail=len(recent)-1-last_idx
    latest_stamp=float(recent[-1].stamp)
    ref_now=latest_stamp if now is None else float(now)
    last_valid_stamp=float(stamps[-1])
    return {
        "xy_mm":[round(float(med[0]),2),round(float(med[1]),2)],
        "xyz_mm":[round(float(med[0]),2),round(float(med[1]),2),round(float(med[2]),2)],
        "method":"stereo_3d",
        "stereo_frames":int(len(pts)),
        "frames":int(len(pts)),
        "window_frames":int(len(recent)),
        "missing_tail_frames":int(missing_tail),
        "max_xy_deviation_mm":round(xy_spread,3),
        "z_span_mm":round(z_span,3),
        "ray_gap_mm":round(float(np.median(gaps)),3) if len(gaps)==len(pts) and gaps else None,
        "max_ray_gap_mm":round(float(np.max(gaps)),3) if len(gaps)==len(pts) and gaps else None,
        "stamp_s":last_valid_stamp,
        "first_stamp_s":float(stamps[0]),
        "latest_frame_stamp_s":latest_stamp,
        "age_s":round(max(0.0,ref_now-last_valid_stamp),4),
        "wall_time":wall_times[-1] if wall_times else None,
        "stereo_xyz_samples_mm":[[round(float(c),3) for c in row] for row in arr],
    }


def latest_measurement(frames,name,*,window=6,min_frames=4,max_xy_spread_mm=gt.XY_SPREAD_MM,
                       max_z_span_mm=gt.Z_SPAN_MM,max_ray_gap_mm=gt.STEREO_GAP_MM,max_missing_tail=1,
                       max_age_s=0.6,now=None):
    """Return a validated fresh stereo measurement dict, or None if unstable/stale/lost."""
    m=measure_window(frames,name,window=window,now=now)
    if m is None:
        return None
    if m["stereo_frames"]<min_frames:
        return None
    if m["missing_tail_frames"]>max_missing_tail:
        return None
    if m["max_xy_deviation_mm"]>max_xy_spread_mm:
        return None
    if m["z_span_mm"]>max_z_span_mm:
        return None
    if m["ray_gap_mm"] is None or not (0.0<=m["ray_gap_mm"]<=max_ray_gap_mm):
        return None
    if max_age_s is not None and m["age_s"]>max_age_s:
        return None
    return m


def latest_xyz(frames,name,min_frames=3,max_spread_mm=5.,max_z_span_mm=gt.Z_SPAN_MM,max_missing_tail=1):
    """Return stable median 3D desk coordinates from recent frames, or None if occluded/moving/noisy."""
    m=measure_window(frames,name,window=6)
    if m is None or m["stereo_frames"]<min_frames:
        return None
    if m["missing_tail_frames"]>max_missing_tail:
        return None
    if m["max_xy_deviation_mm"]>max_spread_mm or m["z_span_mm"]>max_z_span_mm:
        return None
    if m["ray_gap_mm"] is not None and not (0.0<=m["ray_gap_mm"]<=gt.STEREO_GAP_MM):
        return None
    return np.array(m["xyz_mm"],float)


def _support_projections(recent,name,poses,known_z_mm,goal):
    cam_pts={role:[] for role in CAMERA_ROLES}
    tail=recent[-min(3,len(recent)):]
    for f in tail:
        for cam_i,role in enumerate(CAMERA_ROLES):
            if cam_i>=len(f.markers) or cam_i>=len(poses):
                continue
            item=f.markers[cam_i].get(name) if isinstance(f.markers[cam_i],dict) else None
            if item is None or "pixel" not in item:
                continue
            pt=project_pixel_to_z(item["pixel"],poses[cam_i],known_z_mm)
            if pt is not None:
                cam_pts[role].append(pt[:2])

    cam_projections={}
    max_err=-1.0
    worst_xy=None
    for role,pts_list in cam_pts.items():
        if not pts_list:
            continue
        med_xy=np.median(np.vstack(pts_list),axis=0)
        err=float(np.linalg.norm(med_xy-goal))
        cam_projections[role]={
            "xy_mm":[round(float(med_xy[0]),2),round(float(med_xy[1]),2)],
            "error_mm":round(err,2),
            "frames":len(pts_list),
            "z_mm":float(known_z_mm),
        }
        if err>max_err:
            max_err=err
            worst_xy=[round(float(med_xy[0]),2),round(float(med_xy[1]),2)]

    return cam_projections,max_err,worst_xy


def check_support_consistency(frames,name,planned_xy,known_z_mm,poses,*,
                              window=6,last_confirmed_stamp=None,
                              stereo_ok_mm=6.0,stereo_move_mm=8.0,
                              contradiction_mm=22.0,max_stale_s=3.5,
                              max_mono_stale_s=8.0,
                              require_fresh_stereo=False):
    """Verify support block position separately from gripper pose.

    - Uses fresh stereo 3D when available.
    - When stereo is degraded (ONE CAMERA or UNCERTAIN), projects each visible camera's
      observation onto the known support plane `z = known_z_mm` to detect gross displacement
      without treating brief normal occlusion (or a single dropped frame) as failure.
    """
    goal=np.asarray(planned_xy,float)[:2]
    if not frames:
        return {
            "status":"lost",
            "ok_to_proceed":False,
            "contradiction":False,
            "reason":"无观测帧",
            "cam_projections":{},
        }
    recent=list(frames[-window:])
    now_stamp=float(recent[-1].stamp)
    m=measure_window(recent,name,window=window)
    stereo_fresh=(
        m is not None
        and m["stereo_frames"]>=min(2,len(recent))
        and m["missing_tail_frames"]<=1
        and m["z_span_mm"]<=gt.Z_SPAN_MM
        and m["max_xy_deviation_mm"]<=gt.XY_SPREAD_MM
        and (m["ray_gap_mm"] is None or 0.0<=m["ray_gap_mm"]<=gt.STEREO_GAP_MM)
    )
    if stereo_fresh:
        err=float(np.linalg.norm(np.asarray(m["xy_mm"],float)-goal))
        if err<=stereo_ok_mm:
            return {
                "status":"confirmed_stereo",
                "ok_to_proceed":True,
                "contradiction":False,
                "stereo_error_mm":round(err,2),
                "estimated_xy_mm":list(m["xy_mm"]),
                "confirmed_stamp_s":float(m["stamp_s"]),
                "measurement":m,
                "cam_projections":{},
            }
        if err>=stereo_move_mm:
            # A single large jump is a contradiction, not a confirmed new support pose.
            # Retain both camera projections for diagnosis even if triangulation now passes.
            single_jump = m["stereo_frames"] == 1 and err > contradiction_mm
            projections = _support_projections(recent,name,poses,known_z_mm,goal)[0] if single_jump else {}
            return {
                "status":"contradiction" if single_jump else "moved_stereo",
                "ok_to_proceed":False,
                "contradiction":True,
                "stereo_error_mm":round(err,2),
                "estimated_xy_mm":list(m["xy_mm"]),
                "confirmed_stamp_s":float(m["stamp_s"]),
                "measurement":m,
                "cam_projections":projections,
                "reason":f"双目测得支撑物 {name} 偏离计划 {err:.1f} mm",
            }
        return {
            "status":"drifted_stereo",
            "ok_to_proceed":False,
            "contradiction":False,
            "stereo_error_mm":round(err,2),
            "estimated_xy_mm":list(m["xy_mm"]),
            "confirmed_stamp_s":float(m["stamp_s"]),
            "measurement":m,
            "cam_projections":{},
            "reason":f"双目支撑物 {name} 小幅偏移 {err:.1f} mm，需重规划",
        }

    # Stereo unavailable or degraded: inspect single/dual camera rays projected onto known_z_mm.
    cam_projections,max_err,worst_xy=_support_projections(recent,name,poses,known_z_mm,goal)
    stale_s=None if last_confirmed_stamp is None else round(max(0.0,now_stamp-float(last_confirmed_stamp)),3)
    if cam_projections and max_err>contradiction_mm:
        return {
            "status":"contradiction",
            "ok_to_proceed":False,
            "contradiction":True,
            "max_mono_error_mm":round(max_err,2),
            "estimated_xy_mm":worst_xy,
            "cam_projections":cam_projections,
            "stale_s":stale_s,
            "reason":f"单目按高度 Z={float(known_z_mm):.1f} mm 投影发现支撑物 {name} 错位 {max_err:.1f} mm (> {contradiction_mm:.0f} mm)",
        }

    if cam_projections:
        mono_limit=max_stale_s if require_fresh_stereo else max_mono_stale_s
        if (require_fresh_stereo and stale_s is None) or (stale_s is not None and stale_s>mono_limit):
            return {
                "status":"stale_monocular",
                "ok_to_proceed":False,
                "contradiction":False,
                "max_mono_error_mm":round(max_err,2),
                "estimated_xy_mm":worst_xy,
                "cam_projections":cam_projections,
                "stale_s":stale_s,
                "reason":f"支撑物 {name} 仅剩单目观测且距上次双目确认已过 {stale_s} s (> {mono_limit:.1f} s)，需退到可观察位复测",
            }
        return {
            "status":"occluded_consistent",
            "ok_to_proceed":True,
            "contradiction":False,
            "max_mono_error_mm":round(max_err,2),
            "estimated_xy_mm":worst_xy,
            "cam_projections":cam_projections,
            "stale_s":stale_s,
        }

    # Neither camera sees support right now.
    if not require_fresh_stereo and stale_s is not None and stale_s<=max_stale_s:
        return {
            "status":"brief_occlusion",
            "ok_to_proceed":True,
            "contradiction":False,
            "cam_projections":{},
            "stale_s":stale_s,
        }
    return {
        "status":"stale_occluded",
        "ok_to_proceed":False,
        "contradiction":False,
        "cam_projections":{},
        "stale_s":stale_s,
        "reason":f"支撑物 {name} 持续不可见 (stale_s={stale_s})，需局部退回可观察位复测",
    }


def drift_info(frames,targets,threshold_mm=8.,max_z_span_mm=gt.Z_SPAN_MM):
    """Return (name, measurement_dict) when a tracked object cleanly settles away from its planned XY."""
    if len(frames)<4:return None
    for name,goal in targets.items():
        m=measure_window(frames[-4:],name,window=4)
        if m is None or m["stereo_frames"]!=4 or m["z_span_mm"]>max_z_span_mm:
            continue
        if m["ray_gap_mm"] is not None and not (0.0<=m["ray_gap_mm"]<=gt.STEREO_GAP_MM):
            continue
        arr=np.asarray(m["stereo_xyz_samples_mm"],float)
        delta=arr[:,:2]-np.asarray(goal,float)[:2]
        if (np.min(np.linalg.norm(delta,axis=1))>threshold_mm
                and np.linalg.norm(np.mean(delta,axis=0))>threshold_mm
                and m["max_xy_deviation_mm"]<=4.5):
            return name,np.array(m["xyz_mm"],float)
    return None


def drift(frames,targets):
    info=drift_info(frames,targets,threshold_mm=8.)
    if info is None:return None
    name,med=info
    return f"{name} 连续偏离计划位置，最新 XY={med[:2].round(1).tolist()} mm"


def watch(stream,plan,window,seconds=None):
    start=time.monotonic()
    last_print=-1.
    seq=0
    while not window.abort and (seconds is None or time.monotonic()-start<seconds):
        frames=stream.recent(seq)
        pair=frames[-1]
        seq=pair.seq
        if pair.stamp-last_print>=.5:
            values=[f"{name} {pair.xyz[name].tolist() if name in pair.xyz else pair.status.get(name,'LOST')}" for name in COLORS]
            print("   ".join(values),flush=True)
            last_print=pair.stamp
        window.show(render(pair,plan,rate(frames)),"仅观察   ·   IN 仅代表位置在范围内，尚未验证轨迹   ·   Esc 退出")
