"""Calibrated SO-101 workspace and joint path utilities."""
import json
import numpy as np
import arm_registration as ar
import kinematics as kin
import tool_geometry as tcp_geometry
from check_joints import NAMES
from grasp_demo import REG_PATH

BODY=NAMES[:5]
PARK=tcp_geometry.PARK_Q5.copy()
BACKOFF_MM=110.


def path(a,b,speed_deg_s=34.):
    n=max(2,int(np.ceil(1.58*(np.max(abs(b-a))+5*np.pi)/(.025*speed_deg_s))))
    result=[]
    for s in .5-.5*np.cos(np.linspace(0,np.pi,n+1)):
        q=a+(b-a)*s
        q[2]-=5*np.sin(np.pi*s)
        result.append(q)
    return np.array(result)


class Workspace:
    def __init__(self,reg,*,high_floor_mm=80.0):
        self.high_floor_mm=high_floor_mm
        self.arm=kin.Arm()
        self.X=np.array(reg["desk_from_base"])
        self.off=np.asarray(reg["midpoint_offsets_deg"])
        self.limits=kin.calibrated_model_limits_deg(reg["cached"],self.arm,0)

    def check(self,q,measured=False):
        x=q+self.off
        lo,hi=self.limits
        pad=.8 if measured else .01
        if not np.isfinite(x).all() or np.any(x<lo-pad) or np.any(x>hi+pad):
            raise ValueError("关节超出范围")
        chain=self.X@self.arm.chain(x)
        T=chain[-1]
        pts=np.array([[0,0,0],[7,0,-6],[7,0,10],[-32,0,-10]])@T[:3,:3].T+T[:3,3]
        z=float(pts[:,2].min())
        if z<(40 if measured else self.high_floor_mm) or chain[4:6,2,3].min()<85 or not (-115<T[0,3]<165 and -135<T[1,3]<150):
            raise ValueError(f"超出已检查的高位取景范围 {T[:3,3]}")
        return z

    def preflight(self,start,goal,allow_high_start=False):
        if not allow_high_start:
            # Allow natural unpowered resting sag around folded PARK while keeping full route safety check below.
            if np.any(abs(start-PARK)>[15.,18.,12.,28.,15.]):
                raise ValueError(f"停靠姿态偏差过大 {start}")
        # Verify actual resting/hovering start within measured sag tolerance (z >= 40 mm, <= 0.8 deg),
        # then clamp commanded departure start onto strict [lo, hi].
        start_floor=self.check(start,measured=True)
        lo_lr=self.limits[0]-self.off
        hi_lr=self.limits[1]-self.off
        start_cmd=np.clip(start,lo_lr+0.02,hi_lr-0.02)
        route=path(start_cmd,goal)
        route_floors=[]
        cleared_high=start_floor>=self.high_floor_mm
        for i,q in enumerate(route):
            if not cleared_high:
                zq=self.check(q,measured=True)
                if zq<start_floor-1.5:
                    raise ValueError(f"悬停起步下沉 {zq:.1f} < {start_floor:.1f}")
                route_floors.append(zq)
                if zq>=self.high_floor_mm:
                    self.check(q)
                    cleared_high=True
                elif i>len(route)//2:
                    self.check(q)
            else:
                route_floors.append(self.check(q))
        floor=min(start_floor,min(route_floors),min(self.check(q) for q in path(goal,PARK)))
        print(f"规划最小夹指参考高度 {floor:.1f} mm",flush=True)
        return floor,route


def setup():
    reg=json.loads(REG_PATH.read_text(encoding="utf8"))
    planes,poses,hashes=ar.geometry()
    if hashes!=reg["inputs"]:
        raise ValueError("标定已变更")
    return reg,planes,poses


