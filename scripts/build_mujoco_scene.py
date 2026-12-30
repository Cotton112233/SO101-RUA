"""Build a 1:1 calibrated MuJoCo digital twin of the SO-101 desk setup.

Reads all real calibrated geometry from `GeoGrasp/calibration/`:
  - `arm_registration.json` (28-pose desk_from_base + carrier_from_tag + cached limits)
  - `arm_tcp.json` (optional; falls back to CAD gripperframe origin [0, 0, 0])
  - `world_plane.json` & `aux_plane.json` (exact 3D camera extrinsics + vertical FOV)
  - `so101_new_calib.xml` (official SO-101 kinematic & dynamic tree + 13 STL meshes)

Generates `GeoGrasp/sim/scene_so101_desk.xml` with:
  - White-PLA + black-STS3215 SO-101 arm mounted at exact calibrated base pose on Z=0
  - Calibrated ID 46 sticker on the black gripper servo + translucent red TCP sphere
  - Exact `world_cam` and `aux_cam` calibrated viewpoints
  - Physical 30 mm red/green/blue free-body cubes + 50 mm hollow brown tape ring (24-segment wall)
  - Pre-solved interactive IK keyframes (`red/green/blue/far_corner` pregrasp & grasp + `ring_hover/drop`)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

import arm_registration as ar
from check_joints import PROJECT
import grasp_demo as gd
import kinematics as kin
import locate as loc

SIM_DIR = PROJECT / "sim"
ASSETS_DIR = SIM_DIR / "assets"
OUT_XML = SIM_DIR / "scene_so101_desk.xml"
REG_PATH = PROJECT / "calibration" / "arm_registration.json"
TCP_PATH = PROJECT / "calibration" / "arm_tcp.json"

STL_BASE_URL = (
    "https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/"
    "aec17bbc256d1a7342d53aaa4950595d4c30b40d/Simulation/SO101/assets/"
)

# Real live-measured default desk positions (mm) from calibrated dual-camera scan
DEFAULT_SCENE = {
    "red_block": [72.2, 63.3],
    "green_block": [79.4, 9.7],
    "blue_block": [81.0, -53.2],
    "tape_ring": [-24.4, -4.7],
}

BLOCK_SIZE_MM = 30.0
RING_HEIGHT_MM = 50.0
RING_INNER_R_MM = 38.0
RING_OUTER_R_MM = 47.0
RING_SEGMENTS = 24


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to MuJoCo quaternion [w, x, y, z]."""
    M = np.asarray(R, dtype=float)
    tr = float(np.trace(M))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (M[2, 1] - M[1, 2]) / s
        y = (M[0, 2] - M[2, 0]) / s
        z = (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2.0
        w = (M[2, 1] - M[1, 2]) / s
        x = 0.25 * s
        y = (M[0, 1] + M[1, 0]) / s
        z = (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2.0
        w = (M[0, 2] - M[2, 0]) / s
        x = (M[0, 1] + M[1, 0]) / s
        y = 0.25 * s
        z = (M[1, 2] + M[2, 1]) / s
    else:
        s = math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2.0
        w = (M[1, 0] - M[0, 1]) / s
        x = (M[0, 2] + M[2, 0]) / s
        y = (M[1, 2] + M[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def _fmt(arr) -> str:
    return " ".join(f"{float(v):.6f}" for v in arr)


def ensure_stl_assets(source_root: ET.Element, *, download: bool = False) -> bool:
    """Verify (and optionally fetch) all STL meshes referenced in so101_new_calib.xml."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    meshes = [m.attrib["file"] for m in source_root.findall("./asset/mesh")]
    all_ok = True
    for name in meshes:
        dst = ASSETS_DIR / name
        if dst.is_file() and dst.stat().st_size > 100:
            continue
        if download:
            try:
                urllib.request.urlretrieve(STL_BASE_URL + name, dst)
            except Exception:
                all_ok = False
        else:
            all_ok = False
    return all_ok


def camera_from_plane(plane: dict, pose: dict) -> dict:
    """Convert calibrated OpenCV camera pose (p_cam = R p_desk + t) to MuJoCo camera params."""
    R_cv = np.asarray(pose["R"], dtype=float)
    t_cv = np.asarray(pose["tvec"], dtype=float).ravel()
    pos_m = (-R_cv.T @ t_cv) / 1000.0
    # OpenCV (+X right, +Y down, +Z forward) -> MuJoCo (+X right, +Y up, -Z forward)
    R_mj = R_cv.T @ np.diag([1.0, -1.0, -1.0])
    quat = mat_to_quat(R_mj)
    K = np.asarray(pose["K"], dtype=float)
    h_px = float(plane["intrinsics"]["image_size"][1])
    fovy_deg = float(math.degrees(2.0 * math.atan2(h_px * 0.5, float(K[1, 1]))))
    return {"pos": pos_m, "quat": quat, "fovy": fovy_deg}


def _add_hollow_tape_ring(worldbody: ET.Element, rx_mm: float, ry_mm: float) -> None:
    """Build a 50 mm tall hollow brown tape ring out of 24 collision-capable wall segments."""
    body = ET.SubElement(
        worldbody,
        "body",
        name="tape_ring",
        pos=f"{rx_mm / 1000.0:.6f} {ry_mm / 1000.0:.6f} 0.000000",
    )
    r_mid = 0.5 * (RING_INNER_R_MM + RING_OUTER_R_MM) / 1000.0
    thick = (RING_OUTER_R_MM - RING_INNER_R_MM) / 1000.0
    half_h = (RING_HEIGHT_MM / 2.0) / 1000.0
    seg_len = 2.0 * r_mid * math.tan(math.pi / RING_SEGMENTS) * 1.03
    for i in range(RING_SEGMENTS):
        ang = 2.0 * math.pi * i / RING_SEGMENTS
        cx = r_mid * math.cos(ang)
        cy = r_mid * math.sin(ang)
        # Box local +X radial outward, +Y tangential, +Z up
        q = np.array([math.cos(ang / 2.0), 0.0, 0.0, math.sin(ang / 2.0)])
        ET.SubElement(
            body,
            "geom",
            name=f"tape_seg_{i:02d}",
            type="box",
            pos=f"{cx:.6f} {cy:.6f} {half_h:.6f}",
            quat=_fmt(q),
            size=f"{thick / 2.0:.6f} {seg_len / 2.0:.6f} {half_h:.6f}",
            rgba="0.54 0.36 0.21 1",
            friction="0.8 0.01 0.002",
        )
    # Visual center marker on floor inside the hollow ring
    ET.SubElement(
        body,
        "site",
        name="tape_ring_center",
        pos=f"0 0 {half_h:.6f}",
        size="0.005",
        rgba="0.9 0.7 0.2 0.6",
    )


def _add_cubes(worldbody: ET.Element, scene: dict) -> list[float]:
    """Add 30 mm free-body red/green/blue cubes and return their initial 21-element qpos."""
    palette = {
        "red_block": "0.86 0.17 0.17 1",
        "green_block": "0.14 0.68 0.26 1",
        "blue_block": "0.16 0.38 0.85 1",
    }
    half = (BLOCK_SIZE_MM / 2.0) / 1000.0
    cube_qpos: list[float] = []
    for key in ("red_block", "green_block", "blue_block"):
        bx, by = scene[key]
        px, py, pz = bx / 1000.0, by / 1000.0, half
        body = ET.SubElement(
            worldbody,
            "body",
            name=key,
            pos=f"{px:.6f} {py:.6f} {pz:.6f}",
        )
        ET.SubElement(body, "freejoint", name=f"{key}_free")
        ET.SubElement(
            body,
            "geom",
            name=f"{key}_geom",
            type="box",
            size=f"{half:.6f} {half:.6f} {half:.6f}",
            mass="0.025",
            rgba=palette[key],
            friction="1.1 0.02 0.005",
            condim="4",
        )
        cube_qpos.extend([px, py, pz, 1.0, 0.0, 0.0, 0.0])
    return cube_qpos


def _add_desk_and_markers(worldbody: ET.Element) -> None:
    """Add Z=0 desk surface, 180x204 mm V2 workspace border, and desk origin RGB axes."""
    # Main white tabletop
    ET.SubElement(
        worldbody,
        "geom",
        name="desk_surface",
        type="plane",
        pos="0 0 0",
        size="0.8 0.8 0.05",
        material="desk_mat",
        friction="0.9 0.01 0.002",
    )
    # 180 x 204 mm calibrated desktop board outline (Z = 0.0002 m, visual only)
    hw, hh = 0.090, 0.102
    t = 0.0012
    for idx, (x, y, sx, sy) in enumerate(
        [
            (0.0, hh, hw, t),
            (0.0, -hh, hw, t),
            (-hw, 0.0, t, hh),
            (hw, 0.0, t, hh),
        ]
    ):
        ET.SubElement(
            worldbody,
            "geom",
            name=f"board_outline_{idx}",
            type="box",
            pos=f"{x:.4f} {y:.4f} 0.0002",
            size=f"{sx:.4f} {sy:.4f} 0.0002",
            rgba="0.55 0.60 0.65 0.7",
            contype="0",
            conaffinity="0",
        )
    # Origin RGB axes (+X red, +Y green, +Z blue) at desk (0, 0, 0)
    ET.SubElement(worldbody, "geom", name="axis_x", type="capsule", fromto="0 0 0.001 0.045 0 0.001", size="0.0015", rgba="0.9 0.2 0.2 1", contype="0", conaffinity="0")
    ET.SubElement(worldbody, "geom", name="axis_y", type="capsule", fromto="0 0 0.001 0 0.045 0.001", size="0.0015", rgba="0.2 0.8 0.2 1", contype="0", conaffinity="0")
    ET.SubElement(worldbody, "geom", name="axis_z", type="capsule", fromto="0 0 0.001 0 0 0.045", size="0.0015", rgba="0.2 0.4 0.9 1", contype="0", conaffinity="0")


def _strip_meshes_to_primitives(base_body: ET.Element) -> None:
    """Offline fallback if STL files are absent: replace mesh geoms with clean link capsules/boxes."""
    for body in base_body.iter("body"):
        for g in list(body.findall("geom")):
            if g.attrib.get("type") == "mesh":
                body.remove(g)
        bname = body.attrib["name"]
        if bname == "base":
            ET.SubElement(body, "geom", type="cylinder", pos="0.02 0 0.03", size="0.045 0.03", rgba="0.93 0.93 0.91 1")
        elif bname == "shoulder":
            ET.SubElement(body, "geom", type="box", pos="-0.03 0 -0.025", size="0.02 0.015 0.025", rgba="0.12 0.12 0.12 1")
        elif bname == "upper_arm":
            ET.SubElement(body, "geom", type="capsule", fromto="0 0 0 -0.112 -0.028 0", size="0.014", rgba="0.93 0.93 0.91 1")
        elif bname == "lower_arm":
            ET.SubElement(body, "geom", type="capsule", fromto="0 0 0 -0.135 0.005 0", size="0.013", rgba="0.93 0.93 0.91 1")
        elif bname == "wrist":
            ET.SubElement(body, "geom", type="box", pos="0 -0.035 0.02", size="0.015 0.025 0.015", rgba="0.12 0.12 0.12 1")
        elif bname == "gripper":
            ET.SubElement(body, "geom", type="box", pos="0.008 0 -0.023", size="0.012 0.013 0.022", rgba="0.10 0.10 0.10 1")
            ET.SubElement(body, "geom", type="box", pos="-0.014 0 -0.075", size="0.005 0.008 0.030", rgba="0.93 0.93 0.91 1")
        elif bname == "moving_jaw_so101_v1":
            ET.SubElement(body, "geom", type="box", pos="-0.004 -0.038 0.018", size="0.005 0.030 0.008", rgba="0.93 0.93 0.91 1")


def build_scene(
    *,
    scene_xy: dict[str, list[float]] | None = None,
    reg_path: Path = REG_PATH,
    tcp_path: Path = TCP_PATH,
    out_xml: Path = OUT_XML,
    download_meshes: bool = False,
    no_meshes: bool = False,
) -> dict:
    """Build complete calibrated MuJoCo scene XML and return summary metadata."""
    reg, tcp_cfg, planes, poses = gd.load_calibrations(reg_path, tcp_path, allow_nominal_tcp=True)
    scene = dict(DEFAULT_SCENE)
    if scene_xy:
        scene.update(scene_xy)

    src_root = ET.parse(kin.MODEL).getroot()
    have_meshes = (not no_meshes) and ensure_stl_assets(src_root, download=download_meshes)

    mj = ET.Element("mujoco", model="so101_geograsp_digital_twin")
    ET.SubElement(mj, "compiler", angle="radian", meshdir="assets", autolimits="true")
    ET.SubElement(mj, "option", timestep="0.002", integrator="implicitfast", gravity="0 0 -9.81", cone="elliptic")

    visual = ET.SubElement(mj, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.72 0.72 0.72", ambient="0.32 0.32 0.32", specular="0.15 0.15 0.15")
    ET.SubElement(visual, "rgba", haze="0.15 0.22 0.28 1")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")

    # Copy defaults from so101_new_calib.xml
    for d in src_root.findall("./default"):
        mj.append(copy.deepcopy(d))

    # Assets: ground texture + official STLs (white PLA + black STS3215!)
    asset = ET.SubElement(mj, "asset")
    ET.SubElement(asset, "texture", name="grid_tex", type="2d", builtin="checker", rgb1="0.96 0.96 0.96", rgb2="0.91 0.92 0.93", width="512", height="512", mark="edge", markrgb="0.80 0.82 0.84")
    ET.SubElement(asset, "material", name="desk_mat", texture="grid_tex", texrepeat="16 16", reflectance="0.06")
    if have_meshes:
        src_asset = src_root.find("./asset")
        assert src_asset is not None
        for child in src_asset:
            c = copy.deepcopy(child)
            if c.tag == "material":
                # Recolor yellow PLA materials to match the real white SO-101 follower arm; keep black servos black.
                if "sts3215" not in c.attrib["name"]:
                    c.attrib["rgba"] = "0.94 0.94 0.92 1"
                else:
                    c.attrib["rgba"] = "0.10 0.10 0.10 1"
            asset.append(c)

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(worldbody, "light", pos="0.15 0.05 0.95", dir="-0.15 -0.05 -1", directional="true")
    _add_desk_and_markers(worldbody)

    # Calibrated real world_cam and aux_cam + nice 3D overview camera
    for cam_name, plane, pose in zip(("world_cam", "aux_cam"), planes, poses):
        cp = camera_from_plane(plane, pose)
        ET.SubElement(
            worldbody,
            "camera",
            name=cam_name,
            pos=_fmt(cp["pos"]),
            quat=_fmt(cp["quat"]),
            fovy=f"{cp['fovy']:.3f}",
        )
    ET.SubElement(worldbody, "camera", name="overview", pos="-0.28 -0.34 0.34", xyaxes="0.78 -0.62 0.0 0.34 0.43 0.84", fovy="48")

    # Mount SO-101 robot base at exact 28-pose calibrated desk_from_base!
    src_base = copy.deepcopy(src_root.find("./worldbody/body[@name='base']"))
    assert src_base is not None
    X = np.asarray(reg["desk_from_base"], dtype=float)
    src_base.attrib["pos"] = _fmt(X[:3, 3] / 1000.0)
    src_base.attrib["quat"] = _fmt(mat_to_quat(X[:3, :3]))
    if not have_meshes:
        _strip_meshes_to_primitives(src_base)

    # Attach exact calibrated ID 46 sticker + translucent TCP dot onto `<body name="gripper">`
    gripper_body = src_base.find(".//body[@name='gripper']")
    assert gripper_body is not None
    arm = kin.Arm()
    T_g_gf = arm.tool  # mm!
    Y_gf_tag = np.asarray(reg["carrier_from_tag"], dtype=float)
    T_g_tag = T_g_gf @ Y_gf_tag
    tag_body = ET.SubElement(
        gripper_body,
        "body",
        name="aruco_id46_tag",
        pos=_fmt(T_g_tag[:3, 3] / 1000.0),
        quat=_fmt(mat_to_quat(T_g_tag[:3, :3])),
    )
    ET.SubElement(tag_body, "geom", name="tag_white_border", type="box", pos="0 0 0", size="0.0125 0.0125 0.0003", rgba="0.98 0.98 0.98 1", contype="0", conaffinity="0")
    ET.SubElement(tag_body, "geom", name="tag_black_body", type="box", pos="0 0 0.00025", size="0.010 0.010 0.0002", rgba="0.05 0.05 0.05 1", contype="0", conaffinity="0")

    tcp_in_gf = np.asarray(tcp_cfg["tcp_in_gripperframe_mm"], dtype=float)
    p_g_tcp = (T_g_gf @ np.append(tcp_in_gf, 1.0))[:3] / 1000.0
    ET.SubElement(gripper_body, "site", name="calibrated_tcp", pos=_fmt(p_g_tcp), size="0.004", rgba="0.95 0.18 0.18 0.85")

    # Enhance jaw contact friction for physical grasping
    for jaw_geom in gripper_body.findall(".//geom[@class='collision']"):
        jaw_geom.attrib["friction"] = "1.2 0.02 0.005"
        jaw_geom.attrib["condim"] = "4"

    worldbody.append(src_base)

    # Add 30 mm free-body cubes + 50 mm hollow brown tape ring
    cube_qpos = _add_cubes(worldbody, scene)
    _add_hollow_tape_ring(worldbody, scene["tape_ring"][0], scene["tape_ring"][1])

    # Copy actuators
    src_act = src_root.find("./actuator")
    assert src_act is not None
    mj.append(copy.deepcopy(src_act))

    # Pre-solve interactive IK keyframes for every cube + tape ring + far-corner oblique approach
    limits = kin.calibrated_model_limits_deg(reg["cached"], arm, margin_deg=2.5)
    keyframe_el = ET.SubElement(mj, "keyframe")
    jaw_open_rad = 0.85
    jaw_grip_rad = 0.28

    def add_key(name: str, q5_model_deg, jaw_rad: float) -> None:
        q6 = np.append(np.deg2rad(np.asarray(q5_model_deg, dtype=float)), float(jaw_rad))
        qpos_full = q6.tolist() + cube_qpos
        ET.SubElement(keyframe_el, "key", name=name, qpos=_fmt(qpos_full), ctrl=_fmt(q6))

    add_key("home", [0.0, -35.0, 75.0, -15.0, 0.0], jaw_open_rad)
    scene_mock = {k: {"xy_mm": v} for k, v in scene.items()}
    planned_keys: dict[str, dict] = {}
    for label, xy in (
        ("red", scene["red_block"]),
        ("green", scene["green_block"]),
        ("blue", scene["blue_block"]),
        ("far_corner", [-75.0, 75.0]),
    ):
        obs_list = gd._scene_obstacles(scene_mock, f"{label}_block")
        wps = gd.plan_pick_and_place(
            xy, scene["tape_ring"], reg, tcp_cfg, arm, limits,
            hover_only=False, obstacles=obs_list, poses=poses,
        )
        add_key(f"{label}_pregrasp", wps[1]["q_model_deg"], jaw_open_rad)
        add_key(f"{label}_grasp", wps[2]["q_model_deg"], jaw_grip_rad)
        planned_keys[label] = {
            "pitch_deg": round(wps[2]["pitch_deg"], 1),
            "roll_deg": round(wps[2]["roll_deg"], 1),
            "pregrasp_xyz": np.round(wps[1]["xyz_mm"], 1).tolist(),
            "grasp_xyz": np.round(wps[2]["xyz_mm"], 1).tolist(),
        }

    # Export Top-3 scored (pitch, roll) grasp pose candidates for green block to inspect in MuJoCo!
    green_cands = gd.generate_grasp_candidates(
        scene["green_block"], reg, tcp_cfg, arm, limits,
        obstacles=gd._scene_obstacles(scene_mock, "green_block"), poses=poses,
    )
    top3_summary = []
    for idx, c in enumerate(green_cands[:3], start=1):
        kname = f"green_cand{idx}_p{int(c['pitch_deg'])}_r{int(c['roll_deg'])}"
        add_key(kname, c["q_grasp_model_deg"], jaw_grip_rad)
        top3_summary.append(
            {
                "key": kname,
                "score": c["score"],
                "clearance_mm": c["min_clearance_mm"],
                "margin_deg": c["margin_deg"],
                "vis_cams": c["tag_visible_cams"],
            }
        )

    wps_ring = gd.plan_pick_and_place(scene["green_block"], scene["tape_ring"], reg, tcp_cfg, arm, limits, hover_only=False, poses=poses)
    add_key("ring_hover", wps_ring[5]["q_model_deg"], jaw_grip_rad)
    add_key("ring_drop", wps_ring[6]["q_model_deg"], jaw_open_rad)

    ET.indent(mj, space="  ")
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(mj, encoding="unicode") + "\n", encoding="utf-8")

    return {
        "out_xml": str(out_xml),
        "have_meshes": have_meshes,
        "base_pos_mm": np.round(X[:3, 3], 2).tolist(),
        "scene_xy_mm": scene,
        "keyframes": planned_keys,
        "green_top3_candidates": top3_summary,
    }


def _to_wsl_path(win_path: Path) -> str:
    resolved = win_path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


def launch_interactive(out_xml: Path) -> None:
    print("\n=== GeoGrasp 12 · MuJoCo 1:1 数字孪生预览 (WSL mujoco-3.13.0) ===")
    print("  [1] 直接打开已生成的 3D 场景 (scene_so101_desk.xml)")
    print("  [2] 先用双世界相机扫描当前桌面木块与胶带圈位置，再打开 MuJoCo")
    try:
        choice = input("\n请选择 [1/2，默认 1]: ").strip() or "1"
    except (EOFError, KeyboardInterrupt):
        print("\n已取消。")
        return

    if choice == "2":
        planes, poses, _ = ar.geometry()
        caps = [loc.open_camera(role)[0] for role in ar.ROLES]
        try:
            detected, _ = gd.scan_scene_dual_cam(caps, planes, poses, n_frames=8)
        finally:
            for c in caps:
                c.release()
        scene_xy = {k: v["xy_mm"] for k, v in detected.items() if k in DEFAULT_SCENE}
        print("已扫描当前桌面目标:", scene_xy)
        info = build_scene(scene_xy=scene_xy, out_xml=out_xml)
    else:
        info = build_scene(out_xml=out_xml)

    print("Top-3 绿木块夹爪候选已写入 Keyframes:")
    for c in info["green_top3_candidates"]:
        print(f"  - {c['key']:24s} score={c['score']:5.1f} clr={c['clearance_mm']:5.1f}mm margin={c['margin_deg']:4.1f}° vis={c['vis_cams']}/2")

    wsl_xml = _to_wsl_path(out_xml)
    print("\n正在通过 WSLg 启动 MuJoCo 交互窗口…")
    print("提示：按 [ / ] 切换 world_cam / aux_cam / overview，左侧 Simulation -> Keyframes 可切换抓放与 Top-3 候选姿态。")
    cmd = (
        "DISPLAY=:0 WAYLAND_DISPLAY=wayland-0 XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir "
        '"${MUJOCO_SIMULATE:-$HOME/.local/mujoco/mujoco-3.13.0/bin/simulate}" "$1"'
    )
    subprocess.run(["wsl", "bash", "-c", cmd, "simulate", wsl_xml], check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-live", action="store_true", help="打开双世界相机实时扫描当前桌面积木与胶带圈位置写入仿真场景")
    parser.add_argument("--download-meshes", action="store_true", help="缺失时从官方仓库下载 13 个 SO-101 STL 网格")
    parser.add_argument("--no-meshes", action="store_true", help="使用轻量化几何体代替 STL 网格")
    parser.add_argument("--launch", action="store_true", help="交互选择后直接拉起 WSL MuJoCo 窗口（供 12-MuJoCo场景预览.cmd 调用）")
    parser.add_argument("--out", type=Path, default=OUT_XML)
    args = parser.parse_args()

    if args.launch:
        launch_interactive(args.out)
        return

    scene_xy = None
    if args.scan_live:
        planes, poses, _ = ar.geometry()
        caps = [loc.open_camera(role)[0] for role in ar.ROLES]
        try:
            detected, _ = gd.scan_scene_dual_cam(caps, planes, poses, n_frames=8)
        finally:
            for c in caps:
                c.release()
        scene_xy = {k: v["xy_mm"] for k, v in detected.items() if k in DEFAULT_SCENE}
        print("Live-scanned desk targets:", scene_xy)

    info = build_scene(
        scene_xy=scene_xy,
        out_xml=args.out,
        download_meshes=args.download_meshes,
        no_meshes=args.no_meshes,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
