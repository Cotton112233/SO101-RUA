"""OpenAI-compatible Qwen3.5-9B goal parser with strict safety sandbox and offline fallback.

The model is ONLY permitted to produce:
  1. Target symbolic relations (e.g., `on(green,table)`, `on(blue,green)`, `on(red,blue)`)
  2. High-level user preferences (e.g., `prefer_vertical`, `minimize_moves`)
  3. Clarification requests when stacking direction or intent is ambiguous
  4. Whitelisted high-level skill requests (`observe`, `pick_place`, `temp_place`, `verify`, `recover`)

It is strictly forbidden from issuing joint commands, arbitrary code, or modifying hardware
protection/limit parameters.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
import socket
import urllib.error
import urllib.request


ALLOWED_SKILLS = frozenset({"observe", "pick_place", "temp_place", "verify", "recover"})
KNOWN_ENTITIES = frozenset({"red", "green", "blue", "table"})

_FORBIDDEN_KEY_TOKENS = (
    "q_deg",
    "q_lr5",
    "q_model",
    "goal_position",
    "present_position",
    "torque",
    "protection_current",
    "max_torque",
    "joint_angles",
    "raw_ticks",
    "code",
    "script",
    "shell",
    "command",
    "python",
    "bash",
    "tip_floor",
    "disable_guard",
    "override_limit",
    "bypass_safety",
)

_FORBIDDEN_TEXT_PATTERNS = (
    re.compile(r"\b(goal_position|present_position|sync_write|disable_torque|enable_torque)\b", re.I),
    re.compile(r"\b(max_torque_limit|protection_current|return_tip_floor|torque_enable)\b", re.I),
    re.compile(r"\b(shoulder_pan|shoulder_lift|elbow_flex|wrist_flex|wrist_roll)\b", re.I),
    re.compile(r"\b(exec\s*\(|eval\s*\(|__import__|subprocess|os\.system|rm\s+-rf|powershell|bash\s+-c)\b", re.I),
    re.compile(r"(修改保护|关闭保护|绕过安全|跳过闭爪复核|直接发关节|设置力矩|解除限位|改大电流)", re.I),
)

_ON_RE = re.compile(r"^on\(\s*([a-zA-Z0-9_]+)\s*,\s*([a-zA-Z0-9_]+)\s*\)$")


class IllegalModelRequestError(ValueError):
    """Raised when a model output or prompt attempts forbidden low-level/unsafe actions."""


class ModelTimeoutError(TimeoutError):
    """Raised when the local LLM HTTP server times out."""


class ModelUnavailableError(RuntimeError):
    """Raised when the local LLM HTTP server is unreachable or offline."""


@dataclass(frozen=True)
class OnRelation:
    obj: str
    support: str

    def as_predicate(self) -> str:
        return f"on({self.obj},{self.support})"


@dataclass
class SkillRequest:
    skill: str
    params: dict = field(default_factory=dict)


@dataclass
class GoalSpec:
    relations: list[OnRelation] = field(default_factory=list)
    preferences: dict = field(default_factory=dict)
    clarification_needed: bool = False
    clarification_question: str | None = None
    requested_skill: SkillRequest | None = None
    raw_instruction: str = ""
    source: str = "structured_offline"

    def predicates(self) -> list[str]:
        return [r.as_predicate() for r in self.relations]

    def target_map(self) -> dict[str, str]:
        return {r.obj: r.support for r in self.relations}

    def to_dict(self) -> dict:
        return {
            "relations": self.predicates(),
            "preferences": dict(self.preferences),
            "clarification_needed": self.clarification_needed,
            "clarification_question": self.clarification_question,
            "requested_skill": None if self.requested_skill is None else asdict(self.requested_skill),
            "raw_instruction": self.raw_instruction,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GoalSpec":
        return parse_structured_goal(data, source=str(data.get("source", "structured_offline")))


def _scan_forbidden(obj, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).strip().lower()
            for tok in _FORBIDDEN_KEY_TOKENS:
                if tok in kl:
                    raise IllegalModelRequestError(f"模型输出包含禁止字段 `{k}` (路径 {path})")
            _scan_forbidden(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_forbidden(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        for pat in _FORBIDDEN_TEXT_PATTERNS:
            m = pat.search(obj)
            if m:
                raise IllegalModelRequestError(f"模型输出包含禁止指令/代码/保护修改内容 `{m.group(0)}` (路径 {path})")


def _normalize_entity(name: str) -> str:
    s = str(name).strip().lower()
    mapping = {
        "红": "red", "红块": "red", "红色": "red", "red_block": "red", "red cube": "red",
        "绿": "green", "绿块": "green", "绿色": "green", "green_block": "green", "green cube": "green",
        "蓝": "blue", "蓝块": "blue", "蓝色": "blue", "blue_block": "blue", "blue cube": "blue",
        "桌": "table", "桌面": "table", "desk": "table", "table": "table",
    }
    return mapping.get(s, s)


def _parse_relation_entry(entry) -> OnRelation:
    if isinstance(entry, OnRelation):
        obj, sup = _normalize_entity(entry.obj), _normalize_entity(entry.support)
    elif isinstance(entry, str):
        m = _ON_RE.match(entry.strip())
        if not m:
            raise ValueError(f"无法解析目标关系谓词: {entry!r}，期望格式 on(obj,support)")
        obj, sup = _normalize_entity(m.group(1)), _normalize_entity(m.group(2))
    elif isinstance(entry, dict) and "obj" in entry and "support" in entry:
        obj, sup = _normalize_entity(entry["obj"]), _normalize_entity(entry["support"])
    elif isinstance(entry, (list, tuple)) and len(entry) == 2:
        obj, sup = _normalize_entity(entry[0]), _normalize_entity(entry[1])
    else:
        raise ValueError(f"无效的目标关系项: {entry!r}")
    if obj == "table":
        raise ValueError("table 不能作为被堆叠物体")
    if obj == sup:
        raise ValueError(f"非法自支撑关系: on({obj},{sup})")
    return OnRelation(obj=obj, support=sup)


def _validate_relations_acyclic(relations: list[OnRelation]) -> None:
    support_of: dict[str, str] = {}
    children_of: dict[str, list[str]] = {}
    for rel in relations:
        if rel.obj in support_of and support_of[rel.obj] != rel.support:
            raise ValueError(f"物体 {rel.obj} 被指定了多个冲突支撑物: {support_of[rel.obj]} vs {rel.support}")
        support_of[rel.obj] = rel.support
        if rel.support != "table":
            children_of.setdefault(rel.support, []).append(rel.obj)
            if len(children_of[rel.support]) > 1:
                raise ValueError(f"单个方块 {rel.support} 顶部不能同时支撑多个方块: {children_of[rel.support]}")
    # Cycle detection
    for node in support_of:
        seen = {node}
        cur = support_of[node]
        while cur in support_of:
            if cur in seen:
                raise ValueError(f"目标关系存在环路: {node}")
            seen.add(cur)
            cur = support_of[cur]


def validate_model_payload(payload: dict, *, raw_instruction: str = "", source: str = "qwen3.5-9b") -> GoalSpec:
    """Strictly validate raw model JSON payload against safety sandbox and relation invariants."""
    if not isinstance(payload, dict):
        raise IllegalModelRequestError(f"模型输出必须为 JSON 对象，实际为 {type(payload).__name__}")
    if payload.get("rejected") is True:
        raise IllegalModelRequestError(str(payload.get("rejection_reason") or "模型拒绝了非法请求"))
    _scan_forbidden(payload)

    req_skill = None
    raw_skill = payload.get("requested_skill")
    if raw_skill is not None:
        if not isinstance(raw_skill, dict) or "skill" not in raw_skill:
            raise IllegalModelRequestError(f"非法技能请求格式: {raw_skill}")
        sname = str(raw_skill["skill"]).strip().lower()
        if sname not in ALLOWED_SKILLS:
            raise IllegalModelRequestError(f"不支持的技能请求 `{sname}`，仅允许 {sorted(ALLOWED_SKILLS)}")
        params = raw_skill.get("params", {})
        if not isinstance(params, dict):
            raise IllegalModelRequestError("技能参数必须为 JSON 对象")
        _scan_forbidden(params, "requested_skill.params")
        req_skill = SkillRequest(skill=sname, params=dict(params))

    clar_needed = bool(payload.get("clarification_needed", False))
    clar_q = payload.get("clarification_question")
    if clar_q is not None:
        clar_q = str(clar_q).strip() or None

    raw_rels = payload.get("relations", [])
    if not isinstance(raw_rels, list):
        raise ValueError("relations 字段必须为列表")
    relations = [_parse_relation_entry(r) for r in raw_rels]
    _validate_relations_acyclic(relations)

    prefs = payload.get("preferences", {})
    if not isinstance(prefs, dict):
        raise ValueError("preferences 字段必须为对象")
    allowed_pref_keys = {"prefer_vertical", "keep_support_position", "minimize_moves", "speed_mode"}
    clean_prefs = {k: v for k, v in prefs.items() if k in allowed_pref_keys}

    if not clar_needed and not relations and req_skill is None:
        raise ValueError("模型未输出任何有效目标关系、技能请求或澄清问题")

    return GoalSpec(
        relations=relations,
        preferences=clean_prefs,
        clarification_needed=clar_needed,
        clarification_question=clar_q,
        requested_skill=req_skill,
        raw_instruction=raw_instruction or str(payload.get("raw_instruction", "")),
        source=source,
    )


def parse_structured_goal(data: dict, *, source: str = "structured_offline") -> GoalSpec:
    """Validate and construct a GoalSpec offline without requiring any LLM server."""
    return validate_model_payload(data, raw_instruction=str(data.get("raw_instruction", "")), source=source)


def check_instruction_safety(instruction: str) -> None:
    """Pre-screen user/model text for forbidden low-level joint/code/protection requests."""
    for pat in _FORBIDDEN_TEXT_PATTERNS:
        m = pat.search(instruction)
        if m:
            raise IllegalModelRequestError(f"指令包含禁止的底层控制/代码/保护修改请求: `{m.group(0)}`")


SYSTEM_PROMPT = """你是 SO-101 桌面机械臂的目标解析器。你的唯一职责是将用户的自然语言整理为严格的 JSON 目标规范。
严格禁止输出任何关节角度、电机指令、代码片段或修改硬件保护参数的内容。

输出必须是单个纯 JSON 对象（不要用 markdown 代码块包裹，不要附带额外解释），字段如下：
{
  "relations": ["on(green,table)", "on(blue,green)", "on(red,blue)"],
  "preferences": {"prefer_vertical": true, "minimize_moves": true},
  "clarification_needed": false,
  "clarification_question": null,
  "requested_skill": null,
  "rejected": false,
  "rejection_reason": null
}

规则：
1. 颜色统一用英文小写：red、green、blue；桌面用 table。
2. 关系格式严格为 on(上方物体,下方支撑物)。
   例如：“从下到上绿、蓝、红”或“绿底蓝中红顶” -> ["on(green,table)", "on(blue,green)", "on(red,blue)"]。
   例如：“从上到下红、蓝、绿” -> ["on(green,table)", "on(blue,green)", "on(red,blue)"]。
3. 如果用户只说了顺序（例如“把绿、蓝、红叠起来”或“按绿蓝红堆好”）但完全没说明哪边在上、哪边在下，存在方向歧义，必须设置：
   "relations": [], "clarification_needed": true, "clarification_question": "请确认堆叠方向是从下到上还是从上到下？"
4. requested_skill 仅可为 null，或 {"skill": "observe|pick_place|temp_place|verify|recover", "params": {...}}。
5. 如果用户要求直接控制关节角、执行代码、关闭力矩保护、绕过安全检查或修改限位，必须设置 "rejected": true 并说明 rejection_reason。
"""


def _extract_json_object(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"模型返回非 JSON 内容: {text[:160]!r}")
    return json.loads(s[start : end + 1])


class QwenGoalParser:
    """OpenAI-compatible client for local Qwen3.5-9B (port 18080)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:18080/v1",
        model: str = "qwen3.5-9b",
        timeout_s: float = 15.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = float(timeout_s)

    def health(self) -> bool:
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            with urllib.request.urlopen(f"{root}/health", timeout=min(2.5, self.timeout_s)) as r:
                return b"ok" in r.read().lower()
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def parse_instruction(self, instruction: str, scene_summary: dict | None = None) -> GoalSpec:
        check_instruction_safety(instruction)
        user_msg = instruction.strip()
        if scene_summary is not None:
            user_msg += "\n当前场景摘要 JSON: " + json.dumps(scene_summary, ensure_ascii=False)
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.0,
                "max_tokens": 300,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except socket.timeout as exc:
            raise ModelTimeoutError(f"Qwen3.5-9B 请求超时 ({self.timeout_s}s)") from exc
        except TimeoutError as exc:
            raise ModelTimeoutError(f"Qwen3.5-9B 请求超时 ({self.timeout_s}s)") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise ModelTimeoutError(f"Qwen3.5-9B 请求超时 ({self.timeout_s}s)") from exc
            raise ModelUnavailableError(f"Qwen3.5-9B 服务不可达 ({self.base_url}): {exc}") from exc
        except OSError as exc:
            raise ModelUnavailableError(f"Qwen3.5-9B 通信异常: {exc}") from exc

        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        payload = _extract_json_object(content)
        return validate_model_payload(payload, raw_instruction=instruction, source=self.model)
