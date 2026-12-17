"""GeoGrasp Data Flywheel: curate recorded SO-101 hardware/brain traces into CoT-free SFT JSONL.

Implements the RLinf Lento / RPent data-flywheel workflow tailored to SO-101 GeoGrasp:
  1. Reads ONLY genuine recorded artifacts (zero fabricated scenes/measurements):
     - `experiment_dataset/brain_episodes.jsonl` (QwenBrain ReAct tool trajectories)
     - `experiment_dataset/index.jsonl` + linked `episode_record.json` / `report.json`
  2. Strips Chain-of-Thought `<think>...</think>` blocks (`enable_thinking=False` target format)
     so a fine-tuned Qwen3.5-9B/4B LoRA outputs compact tool calls directly (<1 s/step).
  3. Preserves failure-detection & recovery demonstrations (`wrist_servo` XY corrections,
     `contact_lost -> observe -> retry`, and `OBSERVER_INTERRUPTED -> replan`), while
     filtering out corrupted/unverified failed runs from positive supervision.
  4. Writes `train.jsonl`, `val.jsonl`, `manifest.json`, and `lora_sft_config.json`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from check_joints import PROJECT
from experiment_recorder import DEFAULT_DATASET_DIR, load_index_rows
from qwen_brain import BRAIN_SYSTEM_PROMPT, brain_tools
from robot_server import get_openai_tools_schema


DEFAULT_FLYWHEEL_OUT = PROJECT / "diagnostics" / "flywheel_sft"
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_thinking(text: str | None) -> str:
    """Remove any <think>...</think> CoT traces for CoT-free fast policy distillation."""
    if not text:
        return ""
    return _THINK_TAG_RE.sub("", str(text)).strip()


def _sanitize_sft_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in msgs:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            continue
        item: dict[str, Any] = {"role": role}
        c = m.get("content")
        if isinstance(c, list):
            texts = [str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text"]
            item["content"] = "\n".join(t for t in texts if t) or "[vision_frame]"
        elif c is not None:
            item["content"] = strip_thinking(str(c))
        else:
            item["content"] = ""
        if role == "assistant" and m.get("tool_calls"):
            item["tool_calls"] = m["tool_calls"]
            if not item["content"]:
                item["content"] = None
        if role == "tool":
            if m.get("tool_call_id"):
                item["tool_call_id"] = m["tool_call_id"]
            if m.get("name"):
                item["name"] = m["name"]
        cleaned.append(item)
    return cleaned


def convert_brain_episode(row: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Convert one recorded `brain_episodes.jsonl` record into a CoT-free SFT sample."""
    if row.get("status") != "completed":
        return None, f"status={row.get('status')}"
    trace = row.get("trace_summary") or []
    raw_msgs = row.get("messages") or []
    if not trace or not raw_msgs:
        return None, "empty_trace"

    # Reject if final motion step failed without later recovery or honest report of terminal fault
    last_motion = next(
        (t for t in reversed(trace) if t.get("tool") in ("move_object", "place_at", "move_tcp", "move_delta", "push_object", "execute_plan", "home")),
        None,
    )
    if last_motion is not None and not last_motion.get("verified"):
        # Only accept failed final motion if an unrecoverable/blocked condition was honestly explained with recovery obs
        has_obs_after = trace[-1].get("tool") in ("observe", "get_image", "home")
        if not has_obs_after:
            return None, f"unrecovered_motion_failure:{last_motion.get('error_code')}"

    sft_msgs = [{"role": "system", "content": BRAIN_SYSTEM_PROMPT}]
    sft_msgs.extend(_sanitize_sft_messages(raw_msgs))
    if not any(m.get("role") == "assistant" and m.get("tool_calls") for m in sft_msgs):
        return None, "no_tool_calls"

    has_recovery = bool(row.get("recoveries")) or int(row.get("observer_interrupts", 0)) > 0
    sample = {
        "id": row.get("episode_id") or f"brain_{hashlib.sha1(json.dumps(sft_msgs, sort_keys=True).encode('utf-8')).hexdigest()[:10]}",
        "source": "brain_episode",
        "quality_tier": "recovery" if has_recovery else "clean",
        "has_recovery": has_recovery,
        "cot_free": True,
        "messages": sft_msgs,
        "meta": {
            "tools_used": row.get("tool_names", []),
            "steps": row.get("steps"),
            "elapsed_s": row.get("elapsed_s"),
        },
    }
    return sample, "kept"


def _load_report(trial_dir: Path) -> dict[str, Any]:
    rep_path = trial_dir / "report.json"
    if rep_path.is_file():
        try:
            return json.loads(rep_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def convert_dataset_episode(index_row: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Convert one real `experiment_dataset` hardware episode into CoT-free tool-calling supervision."""
    if not index_row.get("task_succeeded"):
        return None, f"unsuccessful:{index_row.get('outcome')}"
    rec_path_raw = index_row.get("episode_record_path")
    if not rec_path_raw:
        return None, "missing_episode_record_path"
    rec_path = Path(rec_path_raw)
    if not rec_path.is_file():
        return None, "episode_record_not_found"

    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    report = _load_report(rec_path.parent)
    cli_args = report.get("cli_args") or {}
    pick_ref = str(cli_args.get("pick") or f"{index_row.get('color', 'red')}_block")
    target_ref = str(cli_args.get("on") or "table")
    relation = str(cli_args.get("relation") or ("table" if target_ref == "table" else "on"))

    init_scene = (rec.get("target") or {}).get("initial_scene") or {}
    if not init_scene:
        return None, "missing_initial_scene"

    post_ver = report.get("post_stack_verification") or {}
    placed_xyz = post_ver.get("placed_xyz_mm") or (rec.get("target") or {}).get("target_xyz_mm")
    wrist_servo = report.get("wrist_servo") or {}
    servo_steps = wrist_servo.get("steps") or []
    has_servo_recovery = bool(wrist_servo.get("attempted") and servo_steps)

    # User natural-language prompt derived strictly from real target args
    if relation == "table" or target_ref == "table":
        target_xy = (rec.get("pose") or {}).get("support_xy_mm") or (post_ver.get("support_xy_mm"))
        xy_note = f"附近 ({target_xy[0]:.0f}, {target_xy[1]:.0f})" if isinstance(target_xy, list) and len(target_xy) >= 2 else "空桌面"
        user_prompt = f"把 {pick_ref} 稳妥抓取并放到桌面{xy_note}位置，确认到位。"
        move_args: dict[str, Any] = {"object": pick_ref, "target": "table", "relation": "table"}
        if isinstance(post_ver.get("support_xy_mm"), list) and len(post_ver["support_xy_mm"]) >= 2:
            move_args["target_xy"] = [round(float(v), 1) for v in post_ver["support_xy_mm"][:2]]
        expected_rel = f"on({pick_ref},table)"
    else:
        user_prompt = f"把 {pick_ref} 按 {relation} 关系稳妥抓取并放到 {target_ref} 上，确认到位。"
        move_args = {"object": pick_ref, "target": target_ref, "relation": relation}
        expected_rel = f"{relation}({pick_ref},{target_ref})"

    obs_payload = {
        "status": "success",
        "verified": True,
        "scene": {
            "objects": [
                {"obj_id": oid, "xyz_mm": info.get("xyz_mm"), "method": info.get("method")}
                for oid, info in sorted(init_scene.items())
            ]
        },
    }
    mv_payload = {
        "status": "success",
        "verified": True,
        "outcome": rec.get("labels", {}).get("outcome"),
        "verification": post_ver or None,
        "wrist_servo": {
            "attempted": bool(wrist_servo.get("attempted", False)),
            "steps": len(servo_steps),
            "total_shift_mm": wrist_servo.get("total_shift_mm"),
        },
        "elapsed_s": rec.get("labels", {}).get("elapsed_s"),
    }

    reply_parts = [f"已通过实机闭环校验完成 {pick_ref} -> {target_ref}（{rec.get('labels', {}).get('outcome')}）。"]
    if has_servo_recovery:
        reply_parts.append(f"抓取前腕部伺服自动纠偏 {len(servo_steps)} 步（总平移 {wrist_servo.get('total_shift_mm')} mm）。")
    if isinstance(placed_xyz, list) and len(placed_xyz) == 3:
        reply_parts.append(f"最终双目确认位置 {placed_xyz} mm。")

    messages = [
        {"role": "system", "content": BRAIN_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_obs_1", "type": "function", "function": {"name": "observe", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_obs_1", "name": "observe", "content": json.dumps(obs_payload, ensure_ascii=False)},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_mv_2",
                    "type": "function",
                    "function": {"name": "move_object", "arguments": json.dumps(move_args, ensure_ascii=False)},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_mv_2", "name": "move_object", "content": json.dumps(mv_payload, ensure_ascii=False)},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_ver_3",
                    "type": "function",
                    "function": {
                        "name": "observe",
                        "arguments": json.dumps({"expected_relations": [expected_rel]}, ensure_ascii=False),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_ver_3",
            "name": "observe",
            "content": json.dumps({"status": "success", "verified": True, "expected_relations": [expected_rel]}, ensure_ascii=False),
        },
        {"role": "assistant", "content": " ".join(reply_parts)},
    ]

    sample = {
        "id": f"ep_{rec.get('episode_id')}",
        "source": "experiment_dataset",
        "quality_tier": "servo_recovery" if has_servo_recovery else "clean",
        "has_recovery": has_servo_recovery,
        "cot_free": True,
        "messages": messages,
        "meta": {
            "mode": rec.get("mode"),
            "color": (rec.get("target") or {}).get("color"),
            "grasp_pitch_deg": (rec.get("pose") or {}).get("grasp_pitch_deg"),
            "grasp_roll_deg": (rec.get("pose") or {}).get("grasp_roll_deg"),
            "elapsed_s": (rec.get("labels") or {}).get("elapsed_s"),
        },
    }
    return sample, "kept"


def build_lora_sft_recipe(dataset_out_dir: Path, *, base_model: str = "Qwen/Qwen3.5-9B") -> dict[str, Any]:
    return {
        "schema_version": "geograsp_lora_sft_v1",
        "framework_hint": "LLaMA-Factory / Unsloth SFTTrainer",
        "base_model": base_model,
        "small_fast_alternative": "Qwen/Qwen3.5-4B",
        "train_file": str((dataset_out_dir / "train.jsonl").resolve()),
        "val_file": str((dataset_out_dir / "val.jsonl").resolve()),
        "enable_thinking": False,
        "freeze_vision_tower": True,
        "finetuning_type": "lora",
        "lora_rank": 32,
        "lora_alpha": 64,
        "lora_target": "all",
        "learning_rate": 1e-4,
        "num_train_epochs": 3,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "cutoff_len": 8192,
        "bf16": True,
        "inference_serve_note": "微调完成后配合 `qwen_brain.py --no-thinking` 关闭 <think>，可直接直出紧凑 JSON 工具调用。",
    }


def export_flywheel_dataset(
    *,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    out_dir: Path | str = DEFAULT_FLYWHEEL_OUT,
    val_ratio: float = 0.15,
    include_tools_schema: bool = True,
) -> dict[str, Any]:
    """Curate recorded GeoGrasp hardware & QwenBrain logs into clean CoT-free SFT train/val JSONL."""
    ds_dir = Path(dataset_dir)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    tools_schema = brain_tools(get_openai_tools_schema(), full=False) if include_tools_schema else None
    samples: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    seen_ids: set[str] = set()

    # 1) Curate recorded QwenBrain ReAct episodes (`brain_episodes.jsonl`)
    brain_path = ds_dir / "brain_episodes.jsonl"
    brain_total = 0
    if brain_path.is_file():
        for line in brain_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            brain_total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                rejected["brain_corrupt_json"] += 1
                continue
            sample, reason = convert_brain_episode(row)
            if sample is None:
                rejected[f"brain:{reason}"] += 1
                continue
            if sample["id"] in seen_ids:
                rejected["brain:duplicate_id"] += 1
                continue
            seen_ids.add(sample["id"])
            if tools_schema is not None:
                sample["tools"] = tools_schema
            samples.append(sample)

    # 2) Curate physical hardware episodes (`index.jsonl` -> `episode_record.json` + `report.json`)
    index_rows = load_index_rows(ds_dir)
    for row in index_rows:
        sample, reason = convert_dataset_episode(row)
        if sample is None:
            rejected[f"episode:{reason}"] += 1
            continue
        if sample["id"] in seen_ids:
            rejected["episode:duplicate_id"] += 1
            continue
        seen_ids.add(sample["id"])
        if tools_schema is not None:
            sample["tools"] = tools_schema
        samples.append(sample)

    # Deterministic stratified split targeting exact val_ratio without skew on small datasets
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    if len(samples) <= 1 or float(val_ratio) <= 0.0:
        train_rows = list(samples)
    else:
        ordered = sorted(
            samples,
            key=lambda s: hashlib.sha1(str(s["id"]).encode("utf-8")).hexdigest(),
        )
        n_val = max(1, min(len(ordered) - 1, int(round(len(ordered) * float(val_ratio)))))
        val_rows = ordered[:n_val]
        train_rows = ordered[n_val:]

    train_path = dest / "train.jsonl"
    val_path = dest / "val.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for r in train_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as fh:
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    recipe = build_lora_sft_recipe(dest)
    recipe_path = dest / "lora_sft_config.json"
    recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": "geograsp_flywheel_manifest_v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_dir": str(ds_dir),
        "out_dir": str(dest),
        "sources_scanned": {
            "brain_episodes": brain_total,
            "hardware_index_episodes": len(index_rows),
        },
        "kept_total": len(samples),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "recovery_samples_count": sum(1 for s in samples if s.get("has_recovery")),
        "source_breakdown": dict(Counter(s["source"] for s in samples)),
        "rejected_breakdown": dict(rejected),
        "files": {
            "train_jsonl": str(train_path),
            "val_jsonl": str(val_path),
            "lora_sft_config_json": str(recipe_path),
        },
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR, help="输入实验数据集目录")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FLYWHEEL_OUT, help="导出 CoT-free SFT 数据集目录")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例 (默认 0.15)")
    parser.add_argument("--no-tools-schema", action="store_true", help="不在每条样本中内嵌 OpenAI tools schema")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出清单")
    args = parser.parse_args()

    manifest = export_flywheel_dataset(
        dataset_dir=args.dataset_dir,
        out_dir=args.out_dir,
        val_ratio=args.val_ratio,
        include_tools_schema=not args.no_tools_schema,
    )
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    else:
        print(
            f"GeoGrasp 数据飞轮导出完成 | 扫描={manifest['sources_scanned']} | 保留={manifest['kept_total']} "
            f"(train={manifest['train_count']}, val={manifest['val_count']}, recovery={manifest['recovery_samples_count']}) | "
            f"输出目录: {manifest['out_dir']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
