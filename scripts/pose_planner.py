"""SO-101 gripper geometry, static workspace constraints and swept collision checks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

import tool_geometry as tcp_geometry
import grasp_tolerances as gt
import kinematics as kin


MAX_OPEN_PCT = 35.5  # SO-101 jaw calibration

# Known static workspace exclusions in desk coordinates (lamp base on far left-bottom).
LAMP_BASE_XY = np.array([-135.0, -35.0], dtype=float)
LAMP_BASE_RADIUS_MM = 78.0


@dataclass
class GripperModel:
    """SO-101 single-moving-jaw geometric model in `gripperframe` coordinates (mm).

    In `gripperframe`:
      +X_gf: forward toward jaw fingertips
      +Y_gf: lateral jaw thickness direction
      +Z_gf: jaw opening direction (fixed jaw inner pad at Z_gf = 0, moving jaw swings toward +Z_gf)
    """

    fixed_jaw_pad_gf_mm: np.ndarray = field(default_factory=lambda: np.array([-4.0, 0.0, 0.0], dtype=float))
    fixed_jaw_tip_gf_mm: np.ndarray = field(default_factory=lambda: np.array([6.3, 0.0, -4.0], dtype=float))
    nominal_cube_tcp_gf_mm: np.ndarray = field(default_factory=lambda: tcp_geometry.TCP_GF_MM.copy())
    jaw_hinge_arm_mm: float = 75.0
    closed_gap_mm: float = 2.0
    mm_per_pct: float = 1.62  # ~30 mm gap around 16-17%, ~58 mm around 35.5%
    calibration_source: str = "cad_nominal"  # "cad_nominal" or "measured"
    measured_curve: list[dict] = field(default_factory=list)

    def load_measured_curve(self, samples: list[dict]) -> None:
        """Load physically measured (opening_pct, grasp_center_gf_mm, fixed_jaw_offset_gf_mm)."""
        if len(samples) < 2:
            raise ValueError("至少需要 2 组不同开度的实测样本")
        cleaned = []
        for s in samples:
            pct = float(s["opening_pct"])
            center = np.asarray(s["grasp_center_gf_mm"], dtype=float)
            fixed = np.asarray(s.get("fixed_jaw_offset_gf_mm", self.fixed_jaw_pad_gf_mm), dtype=float)
            if center.shape != (3,) or fixed.shape != (3,) or not (np.isfinite(center).all() and np.isfinite(fixed).all()):
                raise ValueError(f"无效夹爪开度标定样本: {s}")
            cleaned.append({"opening_pct": pct, "grasp_center_gf_mm": center, "fixed_jaw_offset_gf_mm": fixed})
        cleaned.sort(key=lambda r: r["opening_pct"])
        self.measured_curve = cleaned
        self.calibration_source = "measured"

    def opening_width_mm(self, opening_pct: float) -> float:
        pct = float(np.clip(opening_pct, 0.0, 100.0))
        return max(0.0, self.closed_gap_mm + self.mm_per_pct * pct)

    def fixed_jaw_offset_gf(self, opening_pct: float = 0.0) -> np.ndarray:
        """Return fixed jaw inner pad position in gripperframe (invariant in ideal rigid jaw)."""
        if self.measured_curve:
            pcts = [r["opening_pct"] for r in self.measured_curve]
            vals = np.vstack([r["fixed_jaw_offset_gf_mm"] for r in self.measured_curve])
            return np.array([np.interp(opening_pct, pcts, vals[:, i]) for i in range(3)], dtype=float)
        return self.fixed_jaw_pad_gf_mm.copy()

    def moving_jaw_pad_gf(self, opening_pct: float) -> np.ndarray:
        """Estimate moving jaw inner pad position in gripperframe as a function of opening %."""
        width = self.opening_width_mm(opening_pct)
        # Moving jaw rotates around hinge ~75 mm upstream along -X_gf, causing small X pullback.
        sin_a = float(np.clip(width / self.jaw_hinge_arm_mm, 0.0, 0.95))
        dx = -self.jaw_hinge_arm_mm * (1.0 - float(np.sqrt(max(0.0, 1.0 - sin_a * sin_a))))
        base = self.fixed_jaw_offset_gf(opening_pct)
        return np.array([base[0] + dx, base[1], base[2] + width], dtype=float)

    def grasp_center_gf(self, opening_pct: float) -> np.ndarray:
        """Midpoint between fixed jaw pad and moving jaw pad for a given opening %."""
        if self.measured_curve:
            pcts = [r["opening_pct"] for r in self.measured_curve]
            vals = np.vstack([r["grasp_center_gf_mm"] for r in self.measured_curve])
            return np.array([np.interp(opening_pct, pcts, vals[:, i]) for i in range(3)], dtype=float)
        return 0.5 * (self.fixed_jaw_offset_gf(opening_pct) + self.moving_jaw_pad_gf(opening_pct))

    def opening_table(self, openings_pct: Iterable[float] = (0.0, 16.0, 25.0, 35.5)) -> list[dict]:
        rows = []
        for pct in openings_pct:
            rows.append(
                {
                    "opening_pct": float(pct),
                    "gap_width_mm": round(self.opening_width_mm(pct), 2),
                    "fixed_jaw_pad_gf_mm": np.round(self.fixed_jaw_offset_gf(pct), 2).tolist(),
                    "moving_jaw_pad_gf_mm": np.round(self.moving_jaw_pad_gf(pct), 2).tolist(),
                    "grasp_center_gf_mm": np.round(self.grasp_center_gf(pct), 2).tolist(),
                    "calibration_source": self.calibration_source,
                }
            )
        return rows

    def swept_points_gf(
        self,
        opening_pct: float,
        *,
        held_cube_mm: float | None = None,
        T_gf_block: np.ndarray | None = None,
    ) -> np.ndarray:
        """3D probe vertices in gripperframe for jaw body, moving jaw, and optional held cube."""
        mov = self.moving_jaw_pad_gf(opening_pct)
        pts = [
            # Fixed jaw tip & cheek
            [6.3, -9.0, -4.0],
            [6.3, 9.0, -4.0],
            [6.3, -9.0, 0.5],
            [6.3, 9.0, 0.5],
            # Moving jaw tip & outer cheek at actual opening_pct
            [mov[0] + 10.0, -9.0, mov[2]],
            [mov[0] + 10.0, 9.0, mov[2]],
            [mov[0] + 10.0, -9.0, mov[2] + 4.5],
            [mov[0] + 10.0, 9.0, mov[2] + 4.5],
            # Gripper servo carrier / wrist mount
            [-32.0, -15.0, -10.0],
            [-32.0, 15.0, -10.0],
            [-32.0, -15.0, 24.0],
            [-32.0, 15.0, 24.0],
        ]
        if held_cube_mm is not None and held_cube_mm > 0:
            h = 0.5 * float(held_cube_mm)
            corners = np.array(
                [[sx * h, sy * h, sz * h] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
                dtype=float,
            )
            if T_gf_block is not None:
                T = np.asarray(T_gf_block, dtype=float)
                corners_gf = (T[:3, :3] @ corners.T).T + T[:3, 3]
            else:
                corners_gf = corners + self.nominal_cube_tcp_gf_mm
            pts.extend(corners_gf.tolist())
        return np.asarray(pts, dtype=float)


def compute_block_in_gripper(
    T_pick_gf: np.ndarray,
    block_center_desk_mm: np.ndarray,
    block_yaw_deg: float = 0.0,
) -> np.ndarray:
    """Compute rigid block pose in gripperframe when grasping a flat block resting on a horizontal face."""
    yaw = np.deg2rad(float(block_yaw_deg))
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    T_desk_blk = np.eye(4, dtype=float)
    T_desk_blk[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T_desk_blk[:3, 3] = np.asarray(block_center_desk_mm, dtype=float)
    return np.linalg.inv(np.asarray(T_pick_gf, dtype=float)) @ T_desk_blk


def _check_swept_clearance(
    q_model_path: np.ndarray,
    arm: kin.Arm,
    X: np.ndarray,
    gripper: GripperModel,
    *,
    opening_pct: float,
    held_cube_mm: float | None,
    T_gf_block: np.ndarray | None,
    obstacles: list[dict],
    min_desk_z_mm: float,
    ignore_obstacle_ids: set[str] | None = None,
    skip_payload_contact_first_n: int = 0,
    ignore_support_first_n: tuple[int, set[str]] | None = None,
    held_cylinder_mm: tuple[float, float] | None = None,
) -> tuple[bool, float, float, str]:
    """Screen jaws and payload. Cylinders use (radius, height) and a rigid grasp transform."""
    if held_cylinder_mm is not None:
        radius, height = held_cylinder_mm
        if (held_cube_mm is not None or T_gf_block is None or not np.isfinite([radius, height]).all()
                or min(radius, height) <= 0 or not np.isfinite(T_gf_block).all()):
            raise ValueError("圆柱载荷参数无效")
    ignore = set(ignore_obstacle_ids or ())
    jaw_gf = gripper.swept_points_gf(opening_pct, held_cube_mm=None, T_gf_block=None)
    full_gf = gripper.swept_points_gf(opening_pct, held_cube_mm=held_cube_mm, T_gf_block=T_gf_block)
    min_z = 999.0
    min_obs_clr = 999.0
    for idx, q in enumerate(q_model_path):
        T = X @ arm.forward(q)
        jaw_pts = (T[:3, :3] @ jaw_gf.T).T + T[:3, 3]
        jaw_z_lo = float(np.min(jaw_pts[:, 2]))
        if jaw_z_lo < min_desk_z_mm:
            return False, jaw_z_lo, min_obs_clr, f"jaw_desk_clearance_{jaw_z_lo:.1f}mm<{min_desk_z_mm:.1f}mm"

        pts = jaw_pts if idx < skip_payload_contact_first_n else ((T[:3, :3] @ full_gf.T).T + T[:3, 3])
        z_lo = float(np.min(pts[:, 2]))
        min_z = min(min_z, z_lo)
        if z_lo < min_desk_z_mm:
            return False, min_z, min_obs_clr, f"desk_clearance_{z_lo:.1f}mm<{min_desk_z_mm:.1f}mm"

        step_ignore = set(ignore)
        if ignore_support_first_n is not None and idx < ignore_support_first_n[0]:
            step_ignore.update(ignore_support_first_n[1])
        cylinder = held_cylinder_mm is not None
        if cylinder:
            # Conservative upright envelope also covers the tilt between path samples.
            pose = T @ T_gf_block
            lateral = float(np.linalg.norm(pose[:2, 2]))
            if not np.isfinite(pose).all() or pose[2, 2] < np.cos(np.deg2rad(3.0)):
                return False, min_z, min_obs_clr, "payload_not_upright"
            bound_r = radius + .5 * height * lateral
            bound_h = .5 * height + radius * lateral
            bottom = float(pose[2, 3] - bound_h)
            min_z = min(min_z, bottom)
            if bottom < (-.5 if idx < skip_payload_contact_first_n else min_desk_z_mm):
                return False, min_z, min_obs_clr, f"cylinder_desk_clearance_{bottom:.1f}mm"
        for ob in obstacles:
            oid = str(ob.get("id", ob.get("name", "")))
            if oid in step_ignore:
                continue
            oxy = np.asarray(ob["xy_mm"], dtype=float)[:2]
            r_ob = float(ob.get("radius_mm", 21.0))
            z_bot = float(ob.get("z_bottom_mm", 0.0))
            z_top = float(ob.get("z_top_mm", 32.0))
            if cylinder and bottom <= z_top + 3. and pose[2, 3] + bound_h >= z_bot - 3.:
                clr = float(np.linalg.norm(pose[:2, 3] - oxy) - bound_r - r_ob - 4.)
                min_obs_clr = min(min_obs_clr, clr)
                if clr < 0:
                    return False, min_z, min_obs_clr, f"cylinder_collision_{oid}_{clr:.1f}mm"
            in_band = (pts[:, 2] >= z_bot - 3.0) & (pts[:, 2] <= z_top + 3.0)
            if not np.any(in_band):
                continue
            dists = np.linalg.norm(pts[in_band, :2] - oxy, axis=1) - (r_ob + 4.0)
            clr = float(np.min(dists))
            min_obs_clr = min(min_obs_clr, clr)
            if clr < 0.0:
                return False, min_z, min_obs_clr, f"collision_{oid}_{clr:.1f}mm"
    return True, min_z, min_obs_clr, "ok"


def fixed_obstacles():
    return [dict(id="__lamp_base__", xy_mm=LAMP_BASE_XY.tolist(), radius_mm=LAMP_BASE_RADIUS_MM,
                 z_bottom_mm=0.0, z_top_mm=40.0)]


def min_jaw_z_from_transform(
    T_desk_gf: np.ndarray,
    gripper: GripperModel | None = None,
    *,
    opening_pct: float = 35.5,
) -> float:
    """Return conservative minimum desk Z height (mm) across fixed and moving jaw fingertips/cheeks.

    At roll=0 deg this matches the fixed-jaw lower tip; at roll=+-90 deg it accurately tracks
    the tilted lateral jaw cheeks so non-zero wrist roll cannot scrape the desk.
    """
    g = gripper or GripperModel()
    pts_gf = g.swept_points_gf(opening_pct, held_cube_mm=None, T_gf_block=None)
    # First 8 vertices are fixed jaw and moving jaw tips/cheeks.
    jaw_pts_gf = pts_gf[:8]
    T = np.asarray(T_desk_gf, dtype=float)
    pts_desk = (T[:3, :3] @ jaw_pts_gf.T).T + T[:3, 3]
    return float(np.min(pts_desk[:, 2]))


def check_vertical_grid_obstacles(
    q_model_full: np.ndarray,
    arm: kin.Arm,
    X: np.ndarray,
    gripper: GripperModel,
    obstacles: list[dict],
    *,
    target_key: str,
    target_xy,
    grasp_z_mm: float = 25.5,
    pick_support_top_z_mm: float = 0.0,
    lift_mm: float = 44.0,
    open_jaw_pct: float = 35.5,
    hold_jaw_pct: float = 16.0,
    min_desk_z_mm: float = gt.JAW_CLEARANCE_MM,
    cube_height_mm: float = 30.0,
    held_cylinder_mm: tuple[float, float] | None = None,
) -> tuple[bool, float, float, str]:
    """Verify swept clearance for BOTH open-jaw vertical descent AND held-cube vertical lift."""
    q_arr = np.asarray(q_model_full, dtype=float)
    xy = np.asarray(target_xy, dtype=float)[:2]
    # Support block directly beneath a stacked L2/L3 target touches the bottom of the target at t=0.
    under_support_ids = {
        str(ob.get("id", ""))
        for ob in obstacles
        if ob.get("id") != "__lamp_base__"
        and float(pick_support_top_z_mm) > 0.0
        and float(np.linalg.norm(np.asarray(ob["xy_mm"], dtype=float)[:2] - xy)) < 25.0
        and float(ob.get("z_top_mm", 0.0)) <= float(pick_support_top_z_mm) + 6.0
    }
    ok_open, min_z_open, min_obs_open, reason_open = _check_swept_clearance(
        q_arr,
        arm,
        X,
        gripper,
        opening_pct=open_jaw_pct,
        held_cube_mm=None,
        T_gf_block=None,
        obstacles=obstacles,
        min_desk_z_mm=min_desk_z_mm,
        ignore_obstacle_ids={target_key} | under_support_ids,
    )
    if not ok_open:
        return False, min_z_open, min_obs_open, f"open_descent:{reason_open}"

    lift_idx = min(len(q_arr) - 1, max(1, int(round(float(lift_mm)))))
    T_grasp = X @ arm.forward(q_arr[0])
    payload_height = cube_height_mm if held_cylinder_mm is None else held_cylinder_mm[1]
    block_center = np.array(
        [float(xy[0]), float(xy[1]), float(pick_support_top_z_mm) + 0.5 * float(payload_height)],
        dtype=float,
    )
    T_gf_block = compute_block_in_gripper(T_grasp, block_center)
    ok_lift, min_z_lift, min_obs_lift, reason_lift = _check_swept_clearance(
        q_arr[: lift_idx + 1],
        arm,
        X,
        gripper,
        opening_pct=hold_jaw_pct,
        held_cube_mm=cube_height_mm if held_cylinder_mm is None else None,
        held_cylinder_mm=held_cylinder_mm,
        T_gf_block=T_gf_block,
        obstacles=obstacles,
        min_desk_z_mm=min_desk_z_mm,
        ignore_obstacle_ids={target_key} | under_support_ids,
        skip_payload_contact_first_n=4,
    )
    min_z = min(min_z_open, min_z_lift)
    min_obs = min(min_obs_open, min_obs_lift)
    if not ok_lift:
        return False, min_z, min_obs, f"held_lift:{reason_lift}"
    return True, min_z, min_obs, "ok"
