"""Select the first usable observation along the empty-gripper exit path."""
import numpy as np

import aim_wrist as high
import grasp_demo as gd
from scene_state import OPEN_STEREO_SOURCES


def stereo(scene, key):
    item = scene.get(key)
    if item and item.get("single_camera_degraded"):
        return None
    if isinstance(item, dict) and item.get("source") in OPEN_STEREO_SOURCES:
        xyz = item.get("xyz_mm")
        if xyz is not None and len(xyz) == 3 and np.isfinite(xyz).all():
            return np.asarray(xyz, dtype=float)
        return None
    try:
        return gd.require_stereo(item)
    except ValueError:
        return None


def placement_evidence(plan, scene):
    """Only stable, measured stereo can confirm a placement. Mono XY is a search hint."""
    xyz = stereo(scene, plan.block_key)
    if xyz is None:
        return None
    err = float(np.linalg.norm(xyz[:2] - plan.support_xy))
    layer = plan.target_layer
    band = getattr(plan, "expected_z_band_mm", [(layer - 1) * 30.0 + 4.0, layer * 30.0 + 12.0])
    xy_tol = float(getattr(plan, "xy_place_tol_mm", 15.0))
    return {
        "placed_xyz_mm": xyz.round(2).tolist(),
        "support_xy_mm": plan.support_xy.round(2).tolist(),
        "xy_center_err_mm": round(err, 2),
        "expected_z_band_mm": list(band),
        "xy_ok": err <= xy_tol,
        "z_ok": bool(band[0] <= xyz[2] <= band[1]),
    }


def free_blocks(plan):
    """Keep possible next picks visible, excluding supports hidden inside the towers."""
    for key in plan.scene_base:
        if not key.endswith("_block") or key in (plan.block_key, plan.support_key):
            continue
        item = plan.scene_base[key]
        xy_hint = item.get("xy_mm")
        if xy_hint is not None and all(np.linalg.norm(np.asarray(xy_hint)[:2] - xy) > 30
                                   for xy in (plan.goal[:2], plan.support_xy)):
            yield key


def observe_exit(plan, standby, scan, drive, *, pre_settle=None, next_picks=(), enrich_stereo=None):
    """Stop at the tower, then try short sections of the existing high retreat if occluded."""
    top = plan.exit_ascent_lr5[-1]
    follow_keys = tuple(dict.fromkeys((*next_picks, *free_blocks(plan))))
    route = high.path(top, standby)

    # Checkpoints by joint displacement, not a fresh acceleration curve for every probe.
    delta = np.max(np.abs(route - top), axis=1)
    stops = [0] + [int(np.flatnonzero(delta >= d)[0]) for d in (10, 24, 40) if delta[-1] > d]
    stops.append(len(route) - 1)
    prev = 0
    for i in stops:
        pending = None
        if i > prev:
            segment = route[prev + 1:i + 1]
            for q in segment:
                plan.guard.check(q)
            if pre_settle is not None and i == stops[-1] and len(segment) > 8:
                tail_n = min(8, len(segment) // 3)
                drive(segment[:-tail_n])
                pending = pre_settle(6)
                drive(segment[-tail_n:])
            else:
                drive(segment)
        prev = i
        scene, frames = pending() if pending is not None else scan(6)
        if i == stops[-1] and enrich_stereo is not None:
            scene = enrich_stereo(scene, (plan.block_key, *follow_keys))
        evidence = placement_evidence(plan, scene)
        if evidence is not None:
            # A bad placement is not an occlusion. No searching for a more favorable view.
            if not evidence["xy_ok"] or not evidence["z_ok"]:
                break
            if all(stereo(scene, k) is not None for k in follow_keys):
                break
    mode = "direct" if i == 0 else ("standby" if i == len(route) - 1 else "local")
    return scene, frames, {
        "mode": mode, "retreat_deg": round(float(delta[i]), 2),
        "next_picks_stereo": [key for key in follow_keys if stereo(scene, key) is not None],
    }
