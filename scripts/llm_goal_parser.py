"""Shared model errors and low-level instruction checks. No task parsing."""
import re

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

class IllegalModelRequestError(ValueError):
    """Raised when a model output or prompt attempts forbidden low-level/unsafe actions."""


class ModelTimeoutError(TimeoutError):
    """Raised when the local LLM HTTP server times out."""


class ModelUnavailableError(RuntimeError):
    """Raised when the local LLM HTTP server is unreachable or offline."""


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


def check_instruction_safety(instruction: str) -> None:
    """Pre-screen user/model text for forbidden low-level joint/code/protection requests."""
    for pat in _FORBIDDEN_TEXT_PATTERNS:
        m = pat.search(instruction)
        if m:
            raise IllegalModelRequestError(f"指令包含禁止的底层控制/代码/保护修改请求: `{m.group(0)}`")


