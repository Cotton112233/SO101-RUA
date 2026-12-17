"""Historical stacking fixtures for offline tests only."""
from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np
import grasp_tolerances as gt
from scene_state import ObjectState, OPEN_STEREO_SOURCES

KNOWN_BLOCK_COLORS = ("red", "green", "blue")

@dataclass
class SceneState:
    objects: dict[str, ObjectState] = field(default_factory=dict)
    held_object_id: str | None = None
    timestamp_s: float = 0.0
    table_z_mm: float = 0.0
    cube_height_mm: float = 30.0
    static_obstacles: list[dict] = field(default_factory=list)
    verified_placements: dict[str, dict] = field(default_factory=dict)  # obj_id -> {"support_id", "stamp_s", "xy_mm"}

    def to_dict(self) -> dict:
        return {
            "timestamp_s": self.timestamp_s,
            "held_object_id": self.held_object_id,
            "table_z_mm": self.table_z_mm,
            "cube_height_mm": self.cube_height_mm,
            "static_obstacles": list(self.static_obstacles),
            "verified_placements": dict(self.verified_placements),
            "objects": {k: v.to_dict() for k, v in self.objects.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SceneState":
        objs = {k: ObjectState.from_dict(v) for k, v in data.get("objects", {}).items()}
        return cls(
            objects=objs,
            held_object_id=data.get("held_object_id"),
            timestamp_s=float(data.get("timestamp_s", 0.0)),
            table_z_mm=float(data.get("table_z_mm", 0.0)),
            cube_height_mm=float(data.get("cube_height_mm", 30.0)),
            static_obstacles=list(data.get("static_obstacles", [])),
            verified_placements=dict(data.get("verified_placements", {})),
        )

    def record_verified_placement(
        self,
        obj_id: str,
        support_id: str,
        now_s: float,
        *,
        xy_mm: list[float] | None = None,
    ) -> None:
        """Record a post-release verified placement so overhead occlusion of the support stays interpretable."""
        oid = self.get_id_for_color(obj_id) or obj_id
        sid = "table" if str(support_id).strip().lower() == "table" else (self.get_id_for_color(support_id) or support_id)
        if sid == "table":
            self.verified_placements.pop(oid, None)
        else:
            self.verified_placements[oid] = {
                "support_id": sid,
                "stamp_s": float(now_s),
                "xy_mm": None if xy_mm is None else [round(float(xy_mm[0]), 2), round(float(xy_mm[1]), 2)],
            }

    def find_by_color(self, color: str) -> ObjectState | None:
        c = color.strip().lower()
        for obj in self.objects.values():
            if obj.color.lower() == c or obj.obj_id.lower() == c:
                return obj
        return None

    def get_id_for_color(self, color: str) -> str | None:
        obj = self.find_by_color(color)
        return None if obj is None else obj.obj_id

    def color_relations(
        self,
        *,
        now_s: float | None = None,
        max_age_s: float | None = None,
        include_occluded_support: bool = True,
    ) -> dict[str, str]:
        """Return `{color: support_color_or_table}` for freshly measured, held, or occlusion-explained blocks.

        Unexplained occluded, unmeasured, or stale objects ALWAYS report `"unknown"` — never stale support!
        Explained occluded supports (directly beneath a freshly measured upper block) report their
        inferred support when `include_occluded_support=True`.
        """
        out: dict[str, str] = {}
        ref_now = self.timestamp_s if now_s is None else float(now_s)

        def _is_valid_support_node(node: ObjectState) -> bool:
            if node.is_currently_measured() and (max_age_s is None or node.is_fresh(ref_now, max_age_s)):
                return True
            if include_occluded_support and node.is_explained_occluded():
                return True
            return False

        for obj in self.objects.values():
            key = obj.color if obj.color != "unknown" else obj.obj_id
            if obj.obj_id == self.held_object_id:
                out[key] = "gripper"
                continue
            if obj.is_currently_measured():
                if max_age_s is not None and not obj.is_fresh(ref_now, max_age_s):
                    out[key] = "unknown"
                    continue
                if obj.support_id == "table":
                    out[key] = "table"
                elif obj.support_id in self.objects and _is_valid_support_node(self.objects[obj.support_id]):
                    sup = self.objects[obj.support_id]
                    out[key] = sup.color if sup.color != "unknown" else sup.obj_id
                else:
                    out[key] = "unknown"
            elif include_occluded_support and obj.is_explained_occluded():
                inf_sup = obj.inferred_support_id
                if inf_sup == "table":
                    out[key] = "table"
                elif inf_sup in self.objects and _is_valid_support_node(self.objects[inf_sup]):
                    sup = self.objects[inf_sup]
                    out[key] = sup.color if sup.color != "unknown" else sup.obj_id
                else:
                    out[key] = "unknown"
            else:
                out[key] = "unknown"
        return out

    def support_top_z_mm(self, support_id: str) -> float:
        """Compute confirmed support surface top height Z (mm) for multi-layer stacking."""
        if support_id == "table":
            return float(self.table_z_mm)
        obj = self.objects.get(support_id) or self.find_by_color(support_id)
        if obj is None:
            raise ValueError(f"未知支撑物: {support_id}")
        if not obj.is_currently_measured() or obj.layer is None:
            raise ValueError(f"支撑物 {obj.obj_id} 当前未确认 3D 位置或层高 (visibility={obj.visibility})")
        # Validate measured Z is consistent with inferred integer stack layer.
        expected_mid = self.table_z_mm + (obj.layer - 0.5) * self.cube_height_mm
        meas_z = float(obj.xyz_mm[2])
        if abs(meas_z - expected_mid) > 15.0:
            raise ValueError(
                f"支撑物 {obj.obj_id} 实测 Z={meas_z:.1f} mm 与第 {obj.layer} 层标称中心 {expected_mid:.1f} mm 不符"
            )
        return float(self.table_z_mm + obj.layer * self.cube_height_mm)

    def mark_occluded(self, obj_id: str, now_s: float) -> None:
        obj = self.objects.get(obj_id)
        if obj is None:
            return
        if obj.xyz_mm is not None:
            obj.last_observed_xyz_mm = list(obj.xyz_mm)
        if obj.support_id not in ("unknown", "gripper"):
            obj.last_support_id = obj.support_id
        elif obj.inferred_support_id not in (None, "unknown", "gripper"):
            obj.last_support_id = obj.inferred_support_id
        obj.xyz_mm = None
        obj.support_id = "unknown"
        obj.inferred_support_id = None
        obj.occluded_by_id = None
        obj.support_confidence = 0.0
        obj.layer = None
        obj.top_clear = None
        obj.visibility = "occluded"
        obj.confidence = 0.0
        obj.bbox_world = None
        obj.bbox_aux = None
        obj.timestamp_s = float(now_s)

    def obstacles_for_planner(self, exclude_ids: set[str] | None = None) -> list[dict]:
        excl = set(exclude_ids or ())
        excl_lower = {str(x).lower() for x in excl}
        obs = [
            ob for ob in self.static_obstacles
            if str(ob.get("id", "")).lower() not in excl_lower
        ]
        for oid, obj in self.objects.items():
            if oid in excl or oid.lower() in excl_lower or oid == self.held_object_id:
                continue
            # Do not treat stale, unmeasured historical open-vocab entries as solid ghost blockers
            if obj.xyz_mm is None and (obj.source in OPEN_STEREO_SOURCES or obj.footprint_cleared):
                continue
            # Use current measured xyz; if occluded calibrated block, conservatively protect last_observed_xyz_mm!
            xyz = obj.xyz_mm if obj.xyz_mm is not None else obj.last_observed_xyz_mm
            if xyz is None:
                continue
            layer = obj.layer if obj.layer is not None else max(1, int(round((xyz[2] - self.table_z_mm) / self.cube_height_mm + 0.5)))
            z_bot = self.table_z_mm + (layer - 1) * self.cube_height_mm
            z_top = z_bot + self.cube_height_mm
            obs.append(
                {
                    "id": oid,
                    "xy_mm": [float(xyz[0]), float(xyz[1])],
                    "radius_mm": 21.0,
                    "z_bottom_mm": float(z_bot),
                    "z_top_mm": float(z_top),
                    "occluded_history_only": obj.xyz_mm is None,
                }
            )
        return obs

    def infer_support_relations(self, xy_stack_tol_mm: float = 20.0) -> None:
        """Infer `layer`, `support_id`, `top_clear`, and occlusion-explained lower supports.

        Rules:
        - Currently measured blocks are resolved bottom-up strictly from live 3D coordinates.
        - If a freshly measured L2+ block has no currently measured block beneath it, we check
          whether an occluded block's `last_observed_xyz_mm` sits directly underneath it within
          `xy_stack_tol_mm` and `1 layer` below (preferring `verified_placements` when present).
          If matched, the occluded block keeps `visibility="occluded"` and `xyz_mm=None`, while
          marking `occluded_by_id`, `inferred_support_id`, `layer`, `top_clear=False`, and an
          explicit `support_confidence` (`0.80..0.92`).
        - Contradiction safety: if a block from `verified_placements` is freshly measured elsewhere
          (away from the upper block's XY), the stale placement record is immediately cleared.
        - Unexplained occluded blocks (nothing observed above them) remain completely `unknown`.
        """
        h = float(self.cube_height_mm)
        measured = [
            o for o in self.objects.values()
            if o.obj_id != self.held_object_id and o.is_currently_measured()
        ]
        # Sort bottom-up by Z
        measured.sort(key=lambda o: float(o.xyz_mm[2]))

        for obj in self.objects.values():
            obj.occluded_by_id = None
            obj.inferred_support_id = None
            if obj.obj_id == self.held_object_id:
                obj.support_id = "gripper"
                obj.support_confidence = 1.0
                obj.layer = None
                obj.top_clear = False
                obj.visibility = "held"
            elif not obj.is_currently_measured():
                # Reset occluded inference before re-deriving cleanly from fresh upper measurements
                obj.support_id = "unknown"
                obj.support_confidence = 0.0
                obj.layer = None
                obj.top_clear = None

        # Clear stale verified_placements if either block is now freshly measured in a contradicting location
        stale_vp = []
        for oid, rec in self.verified_placements.items():
            sid = rec.get("support_id")
            upper = self.objects.get(oid)
            lower = self.objects.get(sid) if sid else None
            if upper is not None and upper.is_currently_measured():
                if (float(upper.xyz_mm[2]) - self.table_z_mm) <= 0.95 * h:
                    stale_vp.append(oid)
                    continue
                if lower is not None and lower.is_currently_measured():
                    dxy = float(np.linalg.norm(np.asarray(upper.xyz_mm[:2]) - np.asarray(lower.xyz_mm[:2])))
                    dz = float(upper.xyz_mm[2]) - float(lower.xyz_mm[2])
                    if dxy > xy_stack_tol_mm or not (0.55 * h <= dz <= 1.55 * h):
                        stale_vp.append(oid)
        for oid in stale_vp:
            self.verified_placements.pop(oid, None)

        placed_layers: list[ObjectState] = []
        for obj in measured:
            z = float(obj.xyz_mm[2]) - self.table_z_mm
            if z <= 0.95 * h:
                obj.layer = 1
                obj.support_id = "table"
                obj.support_confidence = 1.0
            else:
                best_sup = None
                best_dist = 1e9
                for cand in placed_layers:
                    if cand.layer is None or cand.xyz_mm is None:
                        continue
                    dz = float(obj.xyz_mm[2]) - float(cand.xyz_mm[2])
                    if not (0.55 * h <= dz <= 1.55 * h):
                        continue
                    dxy = float(np.linalg.norm(np.asarray(obj.xyz_mm[:2]) - np.asarray(cand.xyz_mm[:2])))
                    if dxy <= xy_stack_tol_mm and dxy < best_dist:
                        best_dist = dxy
                        best_sup = cand
                if best_sup is not None and best_sup.layer is not None:
                    obj.layer = best_sup.layer + 1
                    obj.support_id = best_sup.obj_id
                    obj.support_confidence = 1.0
                else:
                    obj.layer = max(2, int(round(z / h + 0.5)))
                    obj.support_id = "unknown"
                    obj.support_confidence = 0.0
            placed_layers.append(obj)

        # Resolve occlusion-explained lower supports recursively top-down (supports L2 and L3 stacks!)
        def _resolve_occluded_beneath(upper: ObjectState, upper_xyz: list[float], upper_layer: int, visited: set[str]) -> None:
            if upper_layer <= 1:
                return
            vp_rec = self.verified_placements.get(upper.obj_id)
            vp_sid = vp_rec.get("support_id") if isinstance(vp_rec, dict) else None
            best_cand = None
            best_score = 1e9
            for cand in self.objects.values():
                if cand.obj_id in visited or cand.obj_id == upper.obj_id or cand.obj_id == self.held_object_id:
                    continue
                if cand.visibility != "occluded" or cand.last_observed_xyz_mm is None:
                    continue
                if cand.occluded_by_id is not None:
                    continue
                cxyz = cand.last_observed_xyz_mm
                dz = float(upper_xyz[2]) - float(cxyz[2])
                if not (0.50 * h <= dz <= 1.60 * h):
                    continue
                dxy = float(np.linalg.norm(np.asarray(upper_xyz[:2]) - np.asarray(cxyz[:2])))
                if dxy > xy_stack_tol_mm:
                    continue
                # Prefer explicitly verified placement match when present
                bonus = -100.0 if (vp_sid is not None and cand.obj_id == vp_sid) else 0.0
                score = dxy + bonus
                if score < best_score:
                    best_score = score
                    best_cand = cand
            if best_cand is None:
                return

            lower_layer = upper_layer - 1
            conf = 0.92 if (vp_sid == best_cand.obj_id) else 0.80
            best_cand.occluded_by_id = upper.obj_id
            best_cand.layer = lower_layer
            best_cand.top_clear = False
            best_cand.support_confidence = conf

            if lower_layer == 1:
                # Bottom layer must be on table if previously known on table or low Z
                prev_sup = best_cand.last_support_id
                low_z = float(best_cand.last_observed_xyz_mm[2]) - self.table_z_mm
                if prev_sup == "table" or low_z <= 0.95 * h:
                    best_cand.inferred_support_id = "table"
            else:
                # Check if lower_layer (e.g. L2) rests on a measured L1 block OR another occluded L1 block!
                found_measured_base = None
                best_d = 1e9
                for m_cand in measured:
                    if m_cand.obj_id in visited or m_cand.layer != lower_layer - 1 or m_cand.xyz_mm is None:
                        continue
                    dxy = float(np.linalg.norm(np.asarray(best_cand.last_observed_xyz_mm[:2]) - np.asarray(m_cand.xyz_mm[:2])))
                    if dxy <= xy_stack_tol_mm and dxy < best_d:
                        best_d = dxy
                        found_measured_base = m_cand
                if found_measured_base is not None:
                    best_cand.inferred_support_id = found_measured_base.obj_id
                else:
                    _resolve_occluded_beneath(best_cand, best_cand.last_observed_xyz_mm, lower_layer, visited | {best_cand.obj_id})

            if best_cand.inferred_support_id is not None:
                if upper.is_currently_measured():
                    upper.support_id = best_cand.obj_id
                    upper.support_confidence = conf
                else:
                    upper.inferred_support_id = best_cand.obj_id
                    upper.support_confidence = min(upper.support_confidence or conf, conf)

        # Process measured L2+ blocks with unknown support from top down
        for obj in sorted(measured, key=lambda o: float(o.xyz_mm[2]), reverse=True):
            if obj.layer is not None and obj.layer >= 2 and obj.support_id == "unknown":
                _resolve_occluded_beneath(obj, obj.xyz_mm, obj.layer, {obj.obj_id})

        # Compute top_clear for all currently measured blocks
        supported_by = {
            o.effective_support_id()
            for o in self.objects.values()
            if o.effective_support_id() in self.objects
        }
        for obj in measured:
            obj.top_clear = obj.obj_id not in supported_by

    def update_from_stereo_measurements(
        self,
        measurements: dict[str, dict],
        now_s: float,
        *,
        held_object_id: str | None = None,
        static_obstacles: list[dict] | None = None,
    ) -> None:
        """Update scene state strictly from fresh real stereo measurements (no stale mixing)."""
        self.timestamp_s = float(now_s)
        self.held_object_id = held_object_id
        if static_obstacles is not None:
            self.static_obstacles = list(static_obstacles)

        seen_ids: set[str] = set()
        mono_candidates: dict[str, dict] = {}
        for key, m in measurements.items():
            if not isinstance(m, dict) or key == "tape_ring":
                continue
            color = key.replace("_block", "").lower()
            oid = f"{color}_block" if not key.endswith("_block") else key
            if oid == held_object_id:
                continue
            xyz = m.get("xyz_mm")
            z_span_ok = False
            if m.get("z_span_mm") is not None:
                zs = float(m["z_span_mm"])
                if 0.0 <= zs <= gt.Z_SPAN_MM:
                    z_span_ok = True
                elif 0.0 <= zs <= 10.0 and isinstance(m.get("stereo_xyz_samples_mm"), list) and len(m["stereo_xyz_samples_mm"]) >= 5:
                    z_vals = sorted(float(p[2]) for p in m["stereo_xyz_samples_mm"] if len(p) >= 3 and np.isfinite(p[2]))
                    z_span_ok = len(z_vals) >= 5 and (z_vals[-2] - z_vals[1]) <= gt.Z_SPAN_MM
            valid_stereo = (
                m.get("method") == "stereo_3d"
                and xyz is not None
                and len(xyz) == 3
                and np.isfinite(xyz).all()
                and int(m.get("stereo_frames", 0)) >= 4
                and z_span_ok
                and m.get("ray_gap_mm") is not None
                and 0.0 <= float(m["ray_gap_mm"]) <= gt.STEREO_GAP_MM
                and m.get("max_xy_deviation_mm") is not None
                and 0.0 <= float(m["max_xy_deviation_mm"]) <= gt.XY_SPREAD_MM
            )
            if not valid_stereo:
                if (
                    m.get("single_camera_degraded") is True
                    and m.get("method") in ("mono_estimate", "mono_layer_xy")
                    and m.get("xy_mm") is not None
                    and len(m["xy_mm"]) >= 2
                    and np.isfinite(m["xy_mm"][:2]).all()
                    and int(m.get("frames", 0)) >= 3
                    and float(m.get("max_xy_deviation_mm", 99.0)) <= 6.0
                ):
                    seen_ids.add(oid)
                    # A single ray leaves depth unknown. Preserve only the last real stereo fix.
                    if oid in self.objects:
                        self.mark_occluded(oid, now_s)
                    else:
                        self.objects[oid] = ObjectState(oid, color, f"{color} cube", None, timestamp_s=float(now_s))
                    obj = self.objects[oid]
                    obj.visibility = obj.source = "single_cam_degraded"
                    obj.measurement = {k: m.get(k) for k in ("xy_mm", "assumed_z_mm", "frames", "camera")}
                    continue
                if (
                    m.get("method") in ("mono_estimate", "mono_layer_xy")
                    and m.get("xy_mm") is not None
                    and len(m["xy_mm"]) >= 2
                    and np.isfinite(m["xy_mm"][:2]).all()
                    and int(m.get("frames", 0)) >= 3
                ):
                    mono_candidates[oid] = m
                if oid in self.objects:
                    self.mark_occluded(oid, now_s)
                continue
            seen_ids.add(oid)
            stamp = float(m.get("stamp_s", now_s))
            gap = float(m["ray_gap_mm"])
            conf = round(float(np.clip(1.0 - gap / 5.0, 0.2, 0.99)), 3)
            prev = self.objects.get(oid)
            self.objects[oid] = ObjectState(
                obj_id=oid,
                color=color,
                label=prev.label if prev else f"{color} cube",
                xyz_mm=[round(float(c), 2) for c in xyz],
                last_observed_xyz_mm=[round(float(c), 2) for c in xyz],
                orientation_deg=list(m.get("orientation_deg", [0.0, 0.0, float(m["yaw_deg"]) if m.get("yaw_deg") is not None else 0.0])),
                support_id="unknown",
                last_support_id=(prev.effective_support_id() if prev and prev.effective_support_id() not in ("unknown", "gripper") else (prev.last_support_id if prev else None)),
                top_clear=None,
                layer=None,
                timestamp_s=float(now_s),
                last_observed_stamp_s=stamp,
                confidence=conf,
                visibility="stereo_3d",
                source=str(m.get("source", "stereo_geometry")),
                measurement={
                    k: m[k]
                    for k in ("stereo_frames", "max_xy_deviation_mm", "z_span_mm", "ray_gap_mm", "stamp_s", "age_s", "yaw_deg")
                    if k in m
                },
                som_id=prev.som_id if prev else None,
                bbox_world=m.get("bbox_world"),
                bbox_aux=m.get("bbox_aux"),
            )

        # Any previously tracked block not freshly confirmed in stereo becomes occluded/unknown!
        stale_peeking: list[str] = []
        for oid, obj in self.objects.items():
            if oid == held_object_id:
                continue
            if oid not in seen_ids and obj.source in ("stereo_geometry", "single_cam_degraded", *OPEN_STEREO_SOURCES):
                self.mark_occluded(oid, now_s)
            elif oid not in seen_ids and obj.source == "mono_peeking_support":
                # Re-derived freshly from current mono_candidates below; clear stale no-history shell!
                if obj.last_observed_xyz_mm is None:
                    stale_peeking.append(oid)
                else:
                    self.mark_occluded(oid, now_s)
        for oid in stale_peeking:
            self.objects.pop(oid, None)

        self.infer_support_relations()

        # Cold-start peeking support inference:
        # When an upper block is freshly measured at L2+ (`support_id == "unknown"`) with no prior
        # placement memory, a monocularly-visible block peeking out directly underneath (<= 28 mm XY)
        # provides direct visual evidence of the lower support without fabricating stereo depth.
        used_mono: set[str] = set()
        upper_unresolved = sorted(
            [
                o for o in self.objects.values()
                if o.is_currently_measured() and o.layer is not None and o.layer >= 2 and o.support_id == "unknown"
            ],
            key=lambda o: float(o.xyz_mm[2]),
            reverse=True,
        )
        for upper in upper_unresolved:
            uxy = np.asarray(upper.xyz_mm[:2], dtype=float)
            best_mono: tuple[float, str, dict] | None = None
            for m_oid, m_data in mono_candidates.items():
                if m_oid in seen_ids or m_oid in used_mono or m_oid == upper.obj_id or m_oid == held_object_id:
                    continue
                mxy = np.asarray(m_data["xy_mm"][:2], dtype=float)
                dxy = float(np.linalg.norm(uxy - mxy))
                if dxy <= 28.0 and (best_mono is None or dxy < best_mono[0]):
                    best_mono = (dxy, m_oid, m_data)
            if best_mono is None:
                continue
            dxy, m_oid, m_data = best_mono
            used_mono.add(m_oid)
            lower_layer = int(upper.layer) - 1
            inferred_sup = "table" if lower_layer == 1 else None
            prev = self.objects.get(m_oid)
            color = m_oid.replace("_block", "").lower()
            conf = 0.78
            self.objects[m_oid] = ObjectState(
                obj_id=m_oid,
                color=color,
                label=prev.label if prev else f"{color} cube",
                xyz_mm=None,
                last_observed_xyz_mm=prev.last_observed_xyz_mm if prev else None,
                support_id="unknown",
                inferred_support_id=inferred_sup,
                last_support_id=inferred_sup or (prev.last_support_id if prev else None),
                occluded_by_id=upper.obj_id,
                support_confidence=conf,
                top_clear=False,
                layer=lower_layer,
                timestamp_s=float(now_s),
                last_observed_stamp_s=prev.last_observed_stamp_s if prev else None,
                confidence=conf,
                visibility="partially_occluded",
                source="mono_peeking_support",
                measurement={
                    "mono_xy_mm": [round(float(v), 2) for v in m_data["xy_mm"][:2]],
                    "frames": int(m_data.get("frames", 0)),
                    "peeking_under": upper.obj_id,
                    "dxy_mm": round(dxy, 1),
                },
                som_id=prev.som_id if prev else None,
            )
            # Link upper -> peeking lower support for BOTH L2 (lower=L1 on table) and L3 (lower=L2)!
            upper.support_id = m_oid
            upper.support_confidence = conf


