"""Automatic structured experiment recorder and posture-comparison aggregator for GeoGrasp.

Records every live or simulated grasp/place episode in a unified schema ready for:
  1. Honest stage-separated evaluation (close / lift / release_detach / task_succeeded / elapsed).
  2. Posture comparison across (pitch, wrist_roll) configurations.
  3. Downstream ML training datasets:
     - grasp success predictor
     - end-effector residual error compensator
     - wrist-camera local residual / micro-VLA policy (LiteVLA)

Artifacts written per episode inside `trial_dir`:
  - `trajectory.jsonl`: step-by-step commanded vs. observed joints, gripper opening, TCP, tip height.
  - `episode_record.json`: full structured metadata, posture metrics, stage snapshots, image paths,
    error/shift measurements, and honest outcome labels.

And an append-only index row in `dataset_dir/index.jsonl` (default:
`GeoGrasp/diagnostics/experiment_dataset/index.jsonl`).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np

from check_joints import PROJECT

SCHEMA_VERSION = "geograsp_episode_v1"
DEFAULT_DATASET_DIR = PROJECT / "diagnostics" / "experiment_dataset"


def _to_float_list(arr, decimals: int = 3) -> list[float] | None:
    if arr is None:
        return None
    a = np.asarray(arr, dtype=float).ravel()
    if a.size == 0 or not np.isfinite(a).all():
        return None
    return [round(float(x), decimals) for x in a]


def _vec_norm(arr) -> float | None:
    if arr is None:
        return None
    a = np.asarray(arr, dtype=float).ravel()
    if a.size == 0 or not np.isfinite(a).all():
        return None
    return round(float(np.linalg.norm(a)), 3)


def _mean_or_none(vals: list[float]) -> float | None:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return None
    return round(float(np.mean(clean)), 3)


class ExperimentRecorder:
    """Lightweight non-blocking episode logger attached to live or simulated trials."""

    def __init__(
        self,
        trial_dir: Path | str,
        *,
        dataset_dir: Path | str | None = DEFAULT_DATASET_DIR,
        task_type: str = "vertical_pick",
        mode: str = "live",
        write_index: bool = True,
        min_step_interval_s: float = 0.04,
    ):
        self.trial_dir = Path(trial_dir)
        self.dataset_dir = None if dataset_dir is None else Path(dataset_dir)
        self.task_type = str(task_type)
        self.mode = str(mode)
        self.write_index = bool(write_index and self.dataset_dir is not None)
        self.min_step_interval_s = float(max(0.0, min_step_interval_s))

        self.episode_id = self.trial_dir.name or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.created_at = datetime.now().isoformat(timespec="seconds")
        self.plan_info: dict[str, Any] = {}
        self.initial_scene: dict[str, Any] = {}
        self.cli_args: dict[str, Any] = {}
        self.stages: dict[str, dict[str, Any]] = {}
        self.steps: list[dict[str, Any]] = []
        self._last_step_t: float | None = None
        self._finalized = False

    def set_plan_info(
        self,
        plan_summary: dict[str, Any],
        scene: dict[str, Any] | None = None,
        cli_args: dict[str, Any] | None = None,
    ) -> None:
        self.plan_info = dict(plan_summary or {})
        if scene is not None:
            self.initial_scene = {
                k: {
                    fk: v[fk]
                    for fk in ("xy_mm", "xyz_mm", "method", "stereo_frames", "ray_gap_mm", "z_span_mm")
                    if fk in v
                }
                for k, v in scene.items()
                if isinstance(v, dict)
            }
        if cli_args is not None:
            self.cli_args = dict(cli_args)

    def record_step(
        self,
        *,
        t_s: float,
        stage: str,
        d_mm: float,
        q_cmd_deg,
        q_obs_deg,
        jaw_cmd_pct: float,
        jaw_obs_pct: float,
        ref_cmd_mm=None,
        ref_obs_mm=None,
        tip_z_mm: float | None = None,
        gripping: bool = False,
        force: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> None:
        t_val = float(t_s)
        if not force and self._last_step_t is not None and (t_val - self._last_step_t) < self.min_step_interval_s:
            return
        self._last_step_t = t_val

        qc5 = np.asarray(q_cmd_deg, dtype=float).ravel()[:5]
        qo5 = np.asarray(q_obs_deg, dtype=float).ravel()[:5]
        q_cmd6 = np.r_[qc5, float(jaw_cmd_pct)]
        q_obs6 = np.r_[qo5, float(jaw_obs_pct)]
        q_err6 = q_obs6 - q_cmd6

        row: dict[str, Any] = {
            "t_s": round(t_val, 4),
            "stage": str(stage),
            "d_mm": round(float(d_mm), 3),
            "q_cmd_deg": _to_float_list(q_cmd6, 3),
            "q_obs_deg": _to_float_list(q_obs6, 3),
            "q_err_deg": _to_float_list(q_err6, 3),
            "jaw_cmd_pct": round(float(jaw_cmd_pct), 2),
            "jaw_obs_pct": round(float(jaw_obs_pct), 2),
            "ref_cmd_mm": _to_float_list(ref_cmd_mm, 2),
            "ref_obs_mm": _to_float_list(ref_obs_mm, 2),
            "tip_z_mm": None if tip_z_mm is None else round(float(tip_z_mm), 2),
            "gripping": bool(gripping),
        }
        if extra:
            row["extra"] = extra
        self.steps.append(row)

    def record_stage_snapshot(
        self,
        label: str,
        row: dict[str, Any],
        image_files: dict[str, str] | None = None,
    ) -> None:
        self.stages[str(label)] = {
            "d_mm": row.get("d"),
            "q_obs_deg": _to_float_list(row.get("q"), 3),
            "ref_mm": _to_float_list(row.get("ref_mm"), 2),
            "tip_z_mm": None if row.get("tip_z") is None else round(float(row["tip_z"]), 2),
            "tag_frames": row.get("tag_frames"),
            "tag_delta_mm": _to_float_list(row.get("tag_delta_mm"), 2),
            "max_span_deg": row.get("max_span_deg"),
            "jaw_span_pct": row.get("jaw_span_pct"),
            "wrist": row.get("wrist"),
            "images": dict(image_files or {}),
        }

    def _compute_trajectory_stats(self) -> dict[str, Any]:
        if not self.steps:
            return {
                "num_steps": 0,
                "mean_dt_s": None,
                "max_body_joint_err_deg": None,
                "max_tcp_err_mm": None,
                "min_tip_z_mm": None,
            }
        ts = [s["t_s"] for s in self.steps]
        dts = [ts[i] - ts[i - 1] for i in range(1, len(ts)) if ts[i] >= ts[i - 1]]
        body_errs = [
            float(np.max(np.abs(s["q_err_deg"][:5])))
            for s in self.steps
            if s.get("q_err_deg") is not None and len(s["q_err_deg"]) >= 5
        ]
        tcp_errs = []
        for s in self.steps:
            rc = s.get("ref_cmd_mm")
            ro = s.get("ref_obs_mm")
            if rc is not None and ro is not None:
                tcp_errs.append(float(np.linalg.norm(np.asarray(ro, float) - np.asarray(rc, float))))
        tip_zs = [float(s["tip_z_mm"]) for s in self.steps if s.get("tip_z_mm") is not None]
        return {
            "num_steps": len(self.steps),
            "mean_dt_s": _mean_or_none(dts),
            "max_body_joint_err_deg": round(max(body_errs), 3) if body_errs else None,
            "max_tcp_err_mm": round(max(tcp_errs), 3) if tcp_errs else None,
            "min_tip_z_mm": round(min(tip_zs), 2) if tip_zs else None,
        }

    def finalize(self, log: dict[str, Any]) -> dict[str, Any]:
        """Persist `trajectory.jsonl`, `episode_record.json`, and append to dataset `index.jsonl`."""
        self.trial_dir.mkdir(parents=True, exist_ok=True)
        plan = dict(self.plan_info or log.get("plan") or {})
        metrics = dict(log.get("metrics") or {})
        codex_m = dict(log.get("codex_metrics") or {})
        pose_m = dict(plan.get("pose_metrics") or {})

        # Backfill stages from log if snapshot hook wasn't explicitly called
        for label, srow in (log.get("stages") or {}).items():
            if label not in self.stages and isinstance(srow, dict):
                imgs = {}
                for cam in ("world", "aux", "wrist", "check"):
                    p = self.trial_dir / f"{label}_{cam}.png"
                    if p.exists():
                        imgs[cam] = p.name
                self.record_stage_snapshot(label, srow, imgs)

        traj_path = self.trial_dir / "trajectory.jsonl"
        with traj_path.open("w", encoding="utf-8") as fp:
            for step in self.steps:
                fp.write(json.dumps(step, ensure_ascii=False) + "\n")

        # Determine honest stage labels
        outcome = str(log.get("outcome", "unknown"))
        close_ok = bool(metrics.get("close_success", False))
        lift_ok = bool(metrics.get("lift_retained", False))
        detach_chk = log.get("detach_check")
        if "release_detached" in metrics:
            release_detached = bool(metrics["release_detached"])
        elif isinstance(detach_chk, dict) and "confirmed" in detach_chk:
            release_detached = bool(detach_chk["confirmed"])
        else:
            release_detached = False
        task_succeeded = bool(log.get("task_succeeded", False))
        if outcome in ("release_detach_failed", "contact_lost", "stopped", "not_started") or outcome.startswith("incomplete"):
            task_succeeded = False

        traj_stats = self._compute_trajectory_stats()
        color = plan.get("color") or self.cli_args.get("color") or "red"
        record: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "episode_id": self.episode_id,
            "timestamp": self.created_at,
            "task_type": self.task_type,
            "mode": self.mode,
            "trial_dir": str(self.trial_dir),
            "target": {
                "color": color,
                "target_xyz_mm": plan.get("target_xyz_mm"),
                "initial_scene": self.initial_scene,
                "obstacles": plan.get("obstacles", []),
            },
            "pose": {
                "grasp_pitch_deg": plan.get("grasp_pitch_deg"),
                "grasp_roll_deg": plan.get("grasp_roll_deg", plan.get("roll_deg")),
                "high_pitch_deg": plan.get("high_pitch_deg"),
                "high_roll_deg": plan.get("high_roll_deg", 0.0),
                "grasp_z_mm": plan.get("grasp_z_mm"),
                "lift_mm": plan.get("lift_mm"),
                "release_dz_mm": plan.get("release_dz_mm"),
                "tool_to_neg_z_deg": pose_m.get("tool_to_neg_z_deg"),
                "clamp_axis_tilt_deg": pose_m.get("clamp_axis_tilt_deg"),
                "min_margin_deg": plan.get("min_margin_deg"),
                "min_physical_margin_deg": plan.get("min_physical_margin_deg"),
                "min_jaw_z_mm": plan.get("min_jaw_z_mm", plan.get("nominal_tip_min_mm")),
                "min_obstacle_clearance_mm": plan.get("min_obstacle_clearance_mm"),
                "tag_visibility": plan.get("tag_visibility"),
                "depth_and_release_calibrated": plan.get("depth_and_release_calibrated"),
                "requires_rehearsal": plan.get("requires_rehearsal"),
                "search_mode": plan.get("search_mode"),
            },
            "stages": self.stages,
            "errors_and_shifts": {
                "pre_close_ref_err_mm": codex_m.get("pre_close_ref_err_mm"),
                "pre_close_wrist_offset_px": codex_m.get("pre_close_wrist_offset_px"),
                "pinch_ref_shift_mm": codex_m.get("pinch_ref_shift_mm"),
                "pinch_ref_shift_norm_mm": _vec_norm(codex_m.get("pinch_ref_shift_mm")),
                "pinch_jaw_pct": codex_m.get("pinch_jaw_pct"),
                "lift_delta_z_mm": codex_m.get("lift_delta_z_mm"),
                "lift_jaw_pct": codex_m.get("lift_jaw_pct"),
                "lift_jaw_change_pct": codex_m.get("lift_jaw_change_pct"),
                "lift_wrist_offset_px": codex_m.get("lift_wrist_offset_px"),
                "release_ref_shift_mm": codex_m.get("release_ref_shift_mm"),
                "release_ref_shift_norm_mm": _vec_norm(codex_m.get("release_ref_shift_mm")),
                "post_release_block_shift_mm": codex_m.get("post_release_block_shift_mm"),
                "displacement": codex_m.get("displacement"),
            },
            "labels": {
                "outcome": outcome,
                "completed": bool(log.get("completed", False)),
                "task_succeeded": task_succeeded,
                "close_success": close_ok,
                "lift_retained": lift_ok,
                "release_detached": release_detached,
                "place_correct": bool(metrics.get("place_correct", False)),
                "final_relation_correct": bool(metrics.get("final_relation_correct", False)),
                "elapsed_s": metrics.get("elapsed_s"),
                "failure_reason": log.get("reason") if not task_succeeded else None,
            },
            "checks": {
                "close_check": log.get("close_check"),
                "detach_check": log.get("detach_check"),
                "pre_check": log.get("pre_check"),
                "obstacle_recheck": log.get("obstacle_recheck"),
            },
            "trajectory_stats": traj_stats,
            "files": {
                "trajectory_jsonl": traj_path.name,
                "report_json": "report.json",
                "episode_record_json": "episode_record.json",
            },
        }

        rec_path = self.trial_dir / "episode_record.json"
        rec_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

        if self.write_index and not self._finalized:
            self.dataset_dir.mkdir(parents=True, exist_ok=True)
            index_row = {
                "schema_version": SCHEMA_VERSION,
                "episode_id": self.episode_id,
                "timestamp": self.created_at,
                "task_type": self.task_type,
                "mode": self.mode,
                "color": color,
                "grasp_pitch_deg": record["pose"]["grasp_pitch_deg"],
                "grasp_roll_deg": record["pose"]["grasp_roll_deg"],
                "grasp_z_mm": record["pose"]["grasp_z_mm"],
                "clamp_axis_tilt_deg": record["pose"]["clamp_axis_tilt_deg"],
                "tool_to_neg_z_deg": record["pose"]["tool_to_neg_z_deg"],
                "min_margin_deg": record["pose"]["min_margin_deg"],
                "outcome": outcome,
                "task_succeeded": task_succeeded,
                "close_success": close_ok,
                "lift_retained": lift_ok,
                "release_detached": release_detached,
                "elapsed_s": metrics.get("elapsed_s"),
                "failure_reason": record["labels"]["failure_reason"],
                "pre_close_ref_err_mm": record["errors_and_shifts"]["pre_close_ref_err_mm"],
                "pinch_ref_shift_norm_mm": record["errors_and_shifts"]["pinch_ref_shift_norm_mm"],
                "lift_delta_z_mm": record["errors_and_shifts"]["lift_delta_z_mm"],
                "release_ref_shift_norm_mm": record["errors_and_shifts"]["release_ref_shift_norm_mm"],
                "post_release_block_shift_mm": record["errors_and_shifts"]["post_release_block_shift_mm"],
                "max_body_joint_err_deg": traj_stats["max_body_joint_err_deg"],
                "max_tcp_err_mm": traj_stats["max_tcp_err_mm"],
                "episode_record_path": str(rec_path),
            }
            index_path = self.dataset_dir / "index.jsonl"
            with index_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(index_row, ensure_ascii=False) + "\n")
            self._finalized = True

        return record


def load_index_rows(
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    *,
    include_modes: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    index_path = Path(dataset_dir) / "index.jsonl"
    if not index_path.exists():
        return []
    rows = []
    with index_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if include_modes is not None and obj.get("mode") not in include_modes:
                continue
            rows.append(obj)
    return rows


def summarize_dataset(
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    *,
    include_modes: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Aggregate recorded experiments by (task_type, color, pitch, roll) with honest stage rates."""
    rows = load_index_rows(dataset_dir, include_modes=include_modes)
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (
            r.get("task_type", "unknown"),
            r.get("color", "unknown"),
            r.get("grasp_pitch_deg"),
            r.get("grasp_roll_deg"),
        )
        groups[key].append(r)

    group_summaries = []
    for (task_type, color, pitch, roll), items in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]), kv[0][2] or 0.0, kv[0][3] or 0.0)):
        n = len(items)
        close_n = sum(1 for r in items if r.get("close_success"))
        lift_n = sum(1 for r in items if r.get("lift_retained"))
        detach_n = sum(1 for r in items if r.get("release_detached"))
        succ_n = sum(1 for r in items if r.get("task_succeeded"))
        outcomes = dict(Counter(str(r.get("outcome", "unknown")) for r in items))
        group_summaries.append(
            {
                "task_type": task_type,
                "color": color,
                "grasp_pitch_deg": pitch,
                "grasp_roll_deg": roll,
                "trials": n,
                "close_success": f"{close_n}/{n}",
                "lift_retained": f"{lift_n}/{n}",
                "release_detached": f"{detach_n}/{n}",
                "task_succeeded": f"{succ_n}/{n}",
                "close_success_rate": round(close_n / n, 3),
                "lift_retained_rate": round(lift_n / n, 3),
                "release_detached_rate": round(detach_n / n, 3),
                "task_succeeded_rate": round(succ_n / n, 3),
                "mean_clamp_axis_tilt_deg": _mean_or_none([r.get("clamp_axis_tilt_deg") for r in items]),
                "mean_pre_close_ref_err_mm": _mean_or_none([r.get("pre_close_ref_err_mm") for r in items]),
                "mean_pinch_shift_mm": _mean_or_none([r.get("pinch_ref_shift_norm_mm") for r in items]),
                "mean_lift_delta_z_mm": _mean_or_none([r.get("lift_delta_z_mm") for r in items]),
                "mean_release_shift_mm": _mean_or_none([r.get("release_ref_shift_norm_mm") for r in items]),
                "mean_post_release_block_shift_mm": _mean_or_none([r.get("post_release_block_shift_mm") for r in items]),
                "mean_elapsed_s": _mean_or_none([r.get("elapsed_s") for r in items]),
                "outcomes": outcomes,
            }
        )

    return {
        "dataset_dir": str(dataset_dir),
        "total_episodes": len(rows),
        "include_modes": list(include_modes) if include_modes is not None else "all",
        "overall": {
            "close_success": f"{sum(1 for r in rows if r.get('close_success'))}/{len(rows)}",
            "lift_retained": f"{sum(1 for r in rows if r.get('lift_retained'))}/{len(rows)}",
            "release_detached": f"{sum(1 for r in rows if r.get('release_detached'))}/{len(rows)}",
            "task_succeeded": f"{sum(1 for r in rows if r.get('task_succeeded'))}/{len(rows)}",
        },
        "groups": group_summaries,
    }


def format_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# GeoGrasp 实验数据汇总 ({summary['total_episodes']} 次)",
        f"- 数据目录: `{summary['dataset_dir']}`",
        f"- 总计: 闭爪 `{summary['overall']['close_success']}` | 试提保持 `{summary['overall']['lift_retained']}` | 松爪脱离 `{summary['overall']['release_detached']}` | 完整成功 `{summary['overall']['task_succeeded']}`",
        "",
        "| 任务 | 颜色 | 俯仰角 | 腕部旋转 | 夹紧倾角 | 闭爪 | 试提 | 松爪脱离 | 成功 | 闭爪前误差(mm) | 松爪后块位移(mm) | 平均用时(s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in summary.get("groups", []):
        fmt = lambda v: "-" if v is None else f"{v:.2f}"
        lines.append(
            f"| {g['task_type']} | {g['color']} | {g['grasp_pitch_deg']}° | {g['grasp_roll_deg']}° | "
            f"{fmt(g['mean_clamp_axis_tilt_deg'])}° | {g['close_success']} | {g['lift_retained']} | "
            f"{g['release_detached']} | {g['task_succeeded']} | {fmt(g['mean_pre_close_ref_err_mm'])} | "
            f"{fmt(g['mean_post_release_block_shift_mm'])} | {fmt(g['mean_elapsed_s'])} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR, help="数据集索引目录")
    parser.add_argument("--mode", choices=("all", "live", "inspect_only", "simulated"), default="all")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    args = parser.parse_args()
    modes = None if args.mode == "all" else (args.mode,)
    summary = summarize_dataset(args.dataset_dir, include_modes=modes)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_summary_markdown(summary))


if __name__ == "__main__":
    main()
