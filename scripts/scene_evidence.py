"""Visual evidence for the white work surface and feedback for the planner."""
import numpy as np

from desk_geometry import project


def desk_visible(image, pose, xyz):
    # The three calibrated cubes are saturated. Require a bright, neutral, flat
    # patch across their old centre, not just a failed colour detection.
    if image is None or pose is None or image.shape[:2] != (480, 640):
        return False
    uv = project(pose, xyz)
    if uv is None:
        return False
    u, v = map(round, uv)
    if not (12 <= u < 628 and 12 <= v < 468):
        return False
    patch = image[v-12:v+13, u-12:u+13].astype(float)
    return (np.percentile(patch.min(axis=2), 5) > 125
            and np.percentile(np.ptp(patch, axis=2), 95) < 38
            and patch.mean(axis=2).std() < 12)


class FootprintEvidence:
    def __init__(self):
        self.samples = {}

    def update(self, state, raw, stamp, views, poses):
        for oid, obj in state.objects.items():
            xyz = obj.last_observed_xyz_mm
            if (oid not in ("red_block", "green_block", "blue_block")
                    or obj.visibility != "occluded" or obj.is_explained_occluded()
                    or obj.occluded_by_id or xyz is None or state.held_object_id == oid
                    or raw.get(oid, {}).get("xy_mm") is not None):
                self.samples.pop(oid, None)
                continue
            if views[0] is views[1] or poses[0] is poses[1] or any(x is None for x in (*views, *poses)):
                self.samples.pop(oid, None)
                continue
            if all(desk_visible(img, pose, xyz) for img, pose in zip(views, poses)):
                first, last = self.samples.get(oid, (stamp, stamp))
                if stamp < last:
                    first = last = stamp
                self.samples[oid] = (first, max(last, stamp))
            else:
                self.samples.pop(oid, None)

    def cleared(self, oid):
        first, last = self.samples.get(oid, (0, 0))
        return last - first >= 0.15


def measured_positions(state):
    return {key: list(obj.xyz_mm) for key, obj in state.objects.items() if obj.is_currently_measured()}


def scene_delta(before, after):
    return {
        "before_xyz_mm": before, "after_xyz_mm": after,
        "lost": sorted(before.keys() - after.keys()),
        "newly_visible": sorted(after.keys() - before.keys()),
        "highest_measured_z_mm": [max((p[2] for p in points.values()), default=None)
                                  for points in (before, after)],
    }


def materially_changed(old, new):
    """Do not treat jitter, frame counters, or a failed lookup as new evidence."""
    def objects(scene):
        return {str(o.get("obj_id") or o["id"]): o for o in scene.get("objects", [])}
    a, b = objects(old), objects(new)
    if a.keys() != b.keys():
        return True
    for k, obj in a.items():
        if any(obj.get(f) != b[k].get(f) for f in ("visibility", "support", "footprint")):
            return True
        p, q = obj.get("xyz_mm"), b[k].get("xyz_mm")
        if (p is None) != (q is None) or (p is not None and np.linalg.norm(np.subtract(p, q)) > 5):
            return True
    return False
