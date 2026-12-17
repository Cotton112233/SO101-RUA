"""Exact state-space search planner for multi-layer block stacking.

Operates on confirmed symbolic relations from `SceneState`, emits only legal
parameterized skills (`observe`, `temp_place`, `pick_place`, `verify`, `recover`),
and never bypasses physical preconditions (top-clear, known visibility, acyclic goal).
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field

import grasp_tolerances as gt
from legacy_goal_parser import GoalSpec
from legacy_scene_state import SceneState


@dataclass
class PlannedStep:
    skill: str  # "observe" | "temp_place" | "pick_place" | "verify" | "recover"
    obj: str | None = None
    target: str | None = None
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SearchPlan:
    status: str  # "planned" | "already_satisfied" | "need_observe" | "need_clarification" | "unsolvable"
    steps: list[PlannedStep] = field(default_factory=list)
    reason: str = ""
    needs_escalation: bool = False
    expanded_states: int = 0

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "steps": [s.to_dict() for s in self.steps],
            "reason": self.reason,
            "needs_escalation": self.needs_escalation,
            "expanded_states": self.expanded_states,
        }


def goal_satisfied(relations: dict[str, str], goal_map: dict[str, str], held_color: str | None = None) -> bool:
    if held_color is not None:
        return False
    return all(relations.get(obj) == sup for obj, sup in goal_map.items())


def _top_clear_set(rel_map: dict[str, str]) -> set[str]:
    supported = {sup for sup in rel_map.values() if sup != "table" and sup != "gripper"}
    return {obj for obj in rel_map if obj not in supported}


def _canonical_key(rel_map: dict[str, str], held: str | None) -> tuple:
    return (held, tuple(sorted(rel_map.items())))


def search_block_plan(
    scene: SceneState,
    goal: GoalSpec,
    *,
    max_states: int = gt.BLOCK_SEARCH_STATES,
    now_s: float | None = None,
    max_obs_age_s: float = 10.0,
) -> SearchPlan:
    """Find shortest legal sequence of verified skills from `scene` to `goal` using BFS."""
    if goal.clarification_needed:
        return SearchPlan(
            status="need_clarification",
            reason=goal.clarification_question or "指令存在歧义，需要用户确认",
            needs_escalation=True,
        )

    goal_map = goal.target_map()
    if not goal_map:
        if goal.requested_skill is not None:
            sk = goal.requested_skill
            return SearchPlan(
                status="planned",
                steps=[PlannedStep(skill=sk.skill, obj=sk.params.get("obj"), target=sk.params.get("target"), reason="执行受支持的单一技能请求")],
            )
        return SearchPlan(status="unsolvable", reason="缺少目标关系", needs_escalation=True)

    # Identify all blocks mentioned in the goal (both subjects and non-table supports)
    required_colors = set(goal_map.keys()) | {s for s in goal_map.values() if s != "table"}

    held_color = None
    if scene.held_object_id is not None and scene.held_object_id in scene.objects:
        held_color = scene.objects[scene.held_object_id].color

    ref_now = scene.timestamp_s if now_s is None else float(now_s)

    # Check visibility, presence, AND freshness of every required object!
    # Note: An object that is `is_explained_occluded()` (directly underneath a freshly measured
    # stacked block) is NOT missing — its symbolic relation is retained with explicit confidence,
    # and because `top_clear=False`, BFS can only act on visible top blocks above it.
    unknown_colors = []
    missing_colors = []
    stale_colors = []
    for c in sorted(required_colors):
        obj = scene.find_by_color(c)
        if obj is None:
            missing_colors.append(c)
        elif obj.obj_id != scene.held_object_id:
            if obj.is_currently_measured():
                if obj.effective_support_id() == "unknown":
                    unknown_colors.append(c)
                elif not obj.is_fresh(ref_now, max_obs_age_s):
                    stale_colors.append(c)
            elif obj.is_explained_occluded():
                # Verify the upper chain terminates at a freshly measured block!
                top_ok = False
                cur = obj
                seen = {cur.obj_id}
                while cur.occluded_by_id and cur.occluded_by_id not in seen:
                    seen.add(cur.occluded_by_id)
                    nxt = scene.objects.get(cur.occluded_by_id)
                    if nxt is None:
                        break
                    if nxt.is_currently_measured():
                        top_ok = nxt.is_fresh(ref_now, max_obs_age_s)
                        break
                    cur = nxt
                if not top_ok:
                    stale_colors.append(c)
            else:
                unknown_colors.append(c)

    if unknown_colors or missing_colors or stale_colors:
        need = sorted(set(unknown_colors) | set(missing_colors) | set(stale_colors))
        reason_bits = []
        if unknown_colors or missing_colors:
            reason_bits.append(f"遮挡/未检测到 {sorted(set(unknown_colors) | set(missing_colors))}")
        if stale_colors:
            reason_bits.append(f"观测过期 (>{max_obs_age_s:g}s): {stale_colors}")
        return SearchPlan(
            status="need_observe",
            steps=[PlannedStep(skill="observe", reason=f"物体 {need} 需要重新扫描（{'; '.join(reason_bits)}）")],
            reason=f"需要重新确认 {need} 的最新 3D 位置（{'; '.join(reason_bits)}）",
        )

    # Build symbolic relation map from freshly measured + occlusion-explained stacked blocks
    rel_map: dict[str, str] = {}
    raw_rels = scene.color_relations(now_s=ref_now, max_age_s=max_obs_age_s, include_occluded_support=True)
    for c, sup in raw_rels.items():
        if sup not in ("unknown", "gripper"):
            rel_map[c] = sup

    if goal_satisfied(rel_map, goal_map, held_color):
        return SearchPlan(status="already_satisfied", steps=[], reason="目标关系已经满足，无需搬运")

    # BFS over symbolic state space
    start_key = _canonical_key(rel_map, held_color)
    queue: deque[tuple[dict[str, str], str | None, list[PlannedStep]]] = deque([(rel_map, held_color, [])])
    visited: set[tuple] = {start_key}
    expanded = 0

    while queue and expanded < max_states:
        cur_rel, cur_held, path = queue.popleft()
        expanded += 1
        clear_blocks = _top_clear_set(cur_rel)

        transitions: list[tuple[dict[str, str], str | None, PlannedStep]] = []
        if cur_held is not None:
            # Place held object onto its goal support first if clear, else any clear block, or onto table!
            nxt_table = dict(cur_rel)
            nxt_table[cur_held] = "table"
            transitions.append(
                (nxt_table, None, PlannedStep(skill="temp_place", obj=cur_held, target="table", reason=f"将手持的 {cur_held} 暂放至空桌面"))
            )
            for tgt in sorted(clear_blocks):
                nxt = dict(cur_rel)
                nxt[cur_held] = tgt
                transitions.append(
                    (nxt, None, PlannedStep(skill="pick_place", obj=cur_held, target=tgt, reason=f"将手持的 {cur_held} 放到 {tgt} 上"))
                )
        else:
            # Move any top-clear block:
            # Prefer moving directly to a goal target or clearing a stacked block onto table!
            for blk in sorted(clear_blocks):
                cur_sup = cur_rel[blk]
                # Action A: move stacked block onto clear table spot
                if cur_sup != "table":
                    nxt = dict(cur_rel)
                    nxt[blk] = "table"
                    transitions.append(
                        (nxt, None, PlannedStep(skill="temp_place", obj=blk, target="table", reason=f"将 {blk} 从 {cur_sup} 上移至桌面空位"))
                    )
                # Action B: stack blk onto another top-clear block
                for tgt in sorted(clear_blocks):
                    if tgt == blk or tgt == cur_sup:
                        continue
                    nxt = dict(cur_rel)
                    nxt[blk] = tgt
                    transitions.append(
                        (nxt, None, PlannedStep(skill="pick_place", obj=blk, target=tgt, reason=f"将 {blk} 叠放到 {tgt} 上"))
                    )

        for nxt_rel, nxt_held, step in transitions:
            key = _canonical_key(nxt_rel, nxt_held)
            if key in visited:
                continue
            nxt_path = path + [step]
            if goal_satisfied(nxt_rel, goal_map, nxt_held):
                return SearchPlan(
                    status="planned",
                    steps=nxt_path,
                    reason=f"搜索找到 {len(nxt_path)} 步合法叠放方案",
                    expanded_states=expanded,
                )
            visited.add(key)
            queue.append((nxt_rel, nxt_held, nxt_path))

    return SearchPlan(
        status="unsolvable",
        reason=f"在 {expanded} 个状态内未找到可行堆叠方案",
        needs_escalation=True,
        expanded_states=expanded,
    )
