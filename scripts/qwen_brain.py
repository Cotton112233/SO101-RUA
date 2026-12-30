"""Astra and Qwen share a single observe, act and review loop for SO-101."""
from __future__ import annotations

import argparse
import base64
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import queue
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any
import uuid

from llm_goal_parser import IllegalModelRequestError, ModelTimeoutError, ModelUnavailableError, check_instruction_safety
import grasp_tolerances as gt
from robot_server import (MODEL_TOOLS, MOTION_TOOLS, RobotServer, add_vision_arguments, build_robot_server,
                          get_openai_tools_schema, vision_options)


class ContextLengthExceededError(ModelUnavailableError):
    """Raised when llama-server returns HTTP 400 because prompt exceeds ctx window."""


BRAIN_SYSTEM_PROMPT = """你控制 SO-101。按用户目标自主选择动作，简明中文汇报。
先用 ground 查看现场，query 可指定一个物体或可见部位，raw_camera 可选原图。没有查询时只返回画面与状态，空列表不表示桌面为空。坐标和偏移用桌面系毫米，+Z 向上，角度用度。
move_pose 重新定位 query 并移动到定位点加 offset_mm 的位姿。move_delta 从当前末端位置相对平移或旋转。set_gripper 设置开度。
每轮只调用一个原语。自主选择接触点、姿态、开度和松开时机，留意画面中未定位的障碍。根据新画面、末端反馈和实测开度自主决定下一步，命令成功不代表已夹住。assumed_park 是估计值。
普通错误可忽略、调整或重试。结束必须单独调用 finish，status 选 success 或 blocked，reason 用中文说明证据或原因，仿真注明仿真。
遵守急停、硬件保护和用户纠偏。"""

DEFAULT_TOOLS = MODEL_TOOLS


def brain_tools(tools, full=False):
    """Only advertise primitives, including when connected to a legacy server."""
    return [t for t in tools if t["function"]["name"] in DEFAULT_TOOLS]


class InProcessRobotClient:
    """Zero-overhead in-memory adapter directly calling a `RobotServer` instance."""

    def __init__(self, server: RobotServer):
        self.server = server

    def list_openai_tools(self) -> list[dict[str, Any]]:
        return get_openai_tools_schema()

    def execute_tool(self, tool: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.server.execute_tool(tool, args or {})

    def get_som_jpeg_b64(self, *, max_width: int | None = 448, quality: int = 75) -> str | None:
        if self.server.scene_mgr.scene_version == 0:
            return None
        return self.server.scene_mgr.encode_som_jpeg_b64(quality=quality, max_width=max_width)

    def get_state(self) -> dict[str, Any]:
        return self.server.get_state_snapshot()

    def get_tracking(self):
        backend = self.server.backend
        return backend.tracking() if backend.mode == "live" else None

    def request_steer(self, instruction: str) -> dict[str, Any]:
        return self.server.request_steer(instruction)

    def request_stop(self) -> dict[str, Any]:
        return self.server.execute_tool("stop", {})


class HttpRobotClient:
    """HTTP client talking to a resident `robot_server.py` daemon."""

    def __init__(self, base_url: str = "http://127.0.0.1:18100", timeout_s: float = 240.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def _get_json(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=min(15.0, self.timeout_s)) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def list_openai_tools(self) -> list[dict[str, Any]]:
        return self._get_json("/tools")["openai_tools"]

    def get_tracking(self):
        return self._get_json("/tracking")

    def execute_tool(self, tool: str, args: dict[str, Any] | None = None, *, cmd_id: str | None = None) -> dict[str, Any]:
        cid = cmd_id or f"brain_{uuid.uuid4().hex[:12]}"
        body = json.dumps({"id": cid, "tool": tool, "args": args or {}}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/tool",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                return json.loads(exc.read().decode("utf-8"))
            except Exception:
                raise

    def get_som_jpeg_b64(self, *, max_width: int | None = 448, quality: int = 75) -> str | None:
        qs = f"?max_width={int(max_width)}&quality={int(quality)}" if max_width else f"?quality={int(quality)}"
        req = urllib.request.Request(f"{self.base_url}/scene/som.jpg{qs}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                return base64.b64encode(resp.read()).decode("ascii")
        except Exception:
            return None

    def get_state(self) -> dict[str, Any]:
        return self._get_json("/state")

    def request_steer(self, instruction: str) -> dict[str, Any]:
        body = json.dumps({"instruction": str(instruction)}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/steer", data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def request_stop(self) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}/stop", data=b"{}", headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# OpenAI-Compatible Multimodal Qwen Client
# ---------------------------------------------------------------------------

class QwenChatClient:
    """OpenAI-compatible multimodal + function-calling HTTP client for Qwen3.5-9B."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:18080/v1",
        model: str = "qwen3.5-9b",
        timeout_s: float = 90.0,
        enable_thinking: bool | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_s = float(timeout_s)
        self.enable_thinking = enable_thinking

    def health(self) -> bool:
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            with urllib.request.urlopen(f"{root}/health", timeout=min(3.0, self.timeout_s)) as r:
                return b"ok" in r.read().lower()
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        temperature: float = 0.6,
        top_p: float = 0.95,
        max_tokens: int = 3072,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
        }
        eff_thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        if eff_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(eff_thinking)}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:500]
            except Exception:
                pass
            low = err_body.lower()
            if exc.code == 400 and ("context" in low or "exceeds" in low or "n_ctx" in low):
                raise ContextLengthExceededError(f"Qwen3.5-9B 上下文超限 (HTTP 400): {err_body}") from exc
            raise ModelUnavailableError(f"Qwen3.5-9B HTTP {exc.code} ({self.base_url}): {err_body or exc}") from exc
        except (socket.timeout, TimeoutError) as exc:
            raise ModelTimeoutError(f"Qwen3.5-9B 推理超时 ({self.timeout_s}s)") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise ModelTimeoutError(f"Qwen3.5-9B 推理超时 ({self.timeout_s}s)") from exc
            raise ModelUnavailableError(f"Qwen3.5-9B 不可达 ({self.base_url}): {exc}") from exc
        except OSError as exc:
            raise ModelUnavailableError(f"Qwen3.5-9B 通信异常: {exc}") from exc


# ---------------------------------------------------------------------------
# ReAct Multimodal Agent Loop
# ---------------------------------------------------------------------------

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_ANY_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S)


def _extract_fallback_tool_calls(content: str) -> list[dict[str, Any]]:
    """Read legacy Qwen calls written as tagged or bare JSON."""
    tagged = _TOOL_CALL_TAG_RE.findall(content or "")
    bare = (content or "").strip()
    if bare.startswith("```"):
        bare = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", bare)
    calls = []
    for index, raw in enumerate(tagged or [bare], 1):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or (not tagged and not {"args", "arguments"}.intersection(obj)):
            continue
        name = obj.get("name") or obj.get("tool")
        if not isinstance(name, str) or not name:
            continue
        args = obj.get("arguments", obj.get("args", {}))
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        calls.append(dict(id=f"fallback_{index}", type="function", function=dict(name=name, arguments=args)))
    return calls


def vision_message(views):
    """Keep the views from one decision together when pruning older messages."""
    content = []
    for label, image in views.items():
        content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}})
    return {"role": "user", "content": content}


def _msg_char_len(msg: dict[str, Any]) -> int:
    c = msg.get("content")
    total = 0
    if isinstance(c, str):
        total += len(c)
    elif isinstance(c, list):
        for p in c:
            if isinstance(p, dict):
                if p.get("type") == "text":
                    total += len(str(p.get("text", "")))
                elif p.get("type") == "image_url":
                    # Count vision image as ~1800 chars equivalent budget (not base64 byte length)
                    total += 1800
    if msg.get("tool_calls"):
        total += len(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


def _compact_context(messages: list[dict[str, Any]], *, max_chars: int = 18000, keep_tail: int = 6) -> None:
    """Reduce long histories by summarizing old tool payloads and dropping oldest turns.

    Preserves KV-cache prefix stability: mutates nothing until total budget actually exceeds `max_chars`.
    """
    if len(messages) <= 2 or sum(_msg_char_len(m) for m in messages) <= max_chars:
        return
    # Step 1: Summarize verbose historical `role: tool` JSON outputs older than the last `keep_tail` messages
    cutoff = max(1, len(messages) - keep_tail)
    for i in range(1, cutoff):
        m = messages[i]
        if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 280:
            try:
                obj = json.loads(m["content"])
                compact = {
                    k: obj.get(k)
                    for k in ("tool", "status", "verified", "error_code", "message", "scene_version")
                    if k in obj
                }
                m["content"] = json.dumps(compact, ensure_ascii=False)
            except Exception:
                m["content"] = m["content"][:260] + "...[truncated]"

    # Step 2: If still above char budget, drop oldest complete user turns (preserving tool_calls/tool pairing)
    while sum(_msg_char_len(m) for m in messages) > max_chars:
        user_starts = [
            idx for idx in range(1, len(messages))
            if messages[idx].get("role") == "user" and isinstance(messages[idx].get("content"), str)
        ]
        if len(user_starts) <= 1:
            break
        drop_from = user_starts[0]
        drop_to = user_starts[1]
        del messages[drop_from:drop_to]


TERMINAL_FAULT_CODES = frozenset({"HARDWARE_ERROR", "FAULT_LOCKED", "OPERATOR_UNLOCK_REQUIRED", "RELEASE_DETACH_FAILED", "TORQUE_RELEASE_FAILED"})


class QwenBrain:
    """Stateful multimodal ReAct orchestrator driving a `RobotServer` via standardized tools."""

    def __init__(
        self,
        robot_client: InProcessRobotClient | HttpRobotClient,
        llm_client: QwenChatClient,
        *,
        enable_vision: bool = True,
        max_steps_per_turn: int = gt.TURN_STEPS,
        keep_latest_images: int | None = None,
        som_max_width: int = 640,
        full_tools: bool = False,
        verbose: bool = True,
        flywheel_dir: Path | str | None = None,
    ):
        self.robot = robot_client
        self.llm = llm_client
        self.enable_vision = bool(enable_vision)
        self.max_steps_per_turn = max(1, int(max_steps_per_turn))
        self.history_chars = getattr(type(llm_client), "history_chars", 24_000)
        self.history_tail = getattr(type(llm_client), "history_tail", 8)
        if keep_latest_images is None:
            keep_latest_images = getattr(type(llm_client), "history_images", 2)
        self.keep_latest_images = max(1, int(keep_latest_images))
        self.som_max_width = int(som_max_width) if som_max_width and som_max_width > 0 else None
        self.verbose = bool(verbose)
        self.flywheel_dir = None if flywheel_dir is None else Path(flywheel_dir)
        self.tools = brain_tools(self.robot.list_openai_tools(), full_tools)
        self.ground_first = getattr(self.llm, "ground_first", False)
        # Immutable append-only text prefix + volatile tail of latest images preserves KV cache across turns!
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": BRAIN_SYSTEM_PROMPT}]
        self._vision_slots: deque[dict[str, Any]] = deque(maxlen=self.keep_latest_images)
        self._last_sent_serialized: list[str] = []
        self._kv_stats: dict[str, int] = {
            "calls": 0,
            "prefix_msgs_matched": 0,
            "prefix_msgs_total": 0,
            "prefix_chars_matched": 0,
            "prefix_chars_total": 0,
        }
        self._last_sent_scene_version: int = 0
        self._live_inbox: queue.Queue[str] = queue.Queue()

    def inject_live_message(self, text: str) -> None:
        """Thread-safe mid-thought steering: picked up at the start of the very next ReAct step."""
        clean = str(text or "").strip()
        if clean:
            self._live_inbox.put(clean)

    def _drain_live_inbox(self) -> list[str]:
        items: list[str] = []
        while True:
            try:
                items.append(self._live_inbox.get_nowait())
            except queue.Empty:
                break
        return items

    def reset_conversation(self) -> None:
        self.messages = [{"role": "system", "content": BRAIN_SYSTEM_PROMPT}]
        self._vision_slots.clear()
        self._last_sent_serialized = []
        self._last_sent_scene_version = 0

    def _compose_messages(self) -> list[dict[str, Any]]:
        """Assemble append-only committed prefix followed by bounded volatile vision tail."""
        payload = list(self.messages)
        if self.ground_first and len(self._vision_slots) > 1:
            payload.append({"role": "user", "content": "图片组按拍摄顺序排列，旧图仅用于比较。现场位置以最新一次观察和测量为准。"})
        return payload + list(self._vision_slots)

    def _record_kv_prefix_metrics(self, composed: list[dict[str, Any]]) -> None:
        cur_ser = [json.dumps(m, sort_keys=True, ensure_ascii=False) for m in composed]
        prev_ser = self._last_sent_serialized
        matched_msgs = 0
        matched_chars = 0
        for a, b, msg in zip(prev_ser, cur_ser, composed):
            if a != b:
                break
            matched_msgs += 1
            matched_chars += _msg_char_len(msg)
        total_msgs = len(cur_ser)
        total_chars = sum(_msg_char_len(msg) for msg in composed)
        self._last_sent_serialized = cur_ser
        self._kv_stats["calls"] += 1
        self._kv_stats["prefix_msgs_matched"] += matched_msgs
        self._kv_stats["prefix_msgs_total"] += total_msgs
        self._kv_stats["prefix_chars_matched"] += matched_chars
        self._kv_stats["prefix_chars_total"] += total_chars

    def kv_cache_stats(self) -> dict[str, Any]:
        tot_m = max(1, self._kv_stats["prefix_msgs_total"])
        tot_c = max(1, self._kv_stats["prefix_chars_total"])
        return {
            **self._kv_stats,
            "prefix_msg_hit_ratio": round(self._kv_stats["prefix_msgs_matched"] / tot_m, 3),
            "prefix_char_hit_ratio": round(self._kv_stats["prefix_chars_matched"] / tot_c, 3),
        }

    def _persist_flywheel_turn(self, instruction: str, outcome: dict[str, Any], turn_start_msg_idx: int) -> None:
        if self.flywheel_dir is None:
            return
        try:
            self.flywheel_dir.mkdir(parents=True, exist_ok=True)
            turn_msgs = []
            for m in self.messages[turn_start_msg_idx:]:
                clean = {"role": m.get("role")}
                if m.get("tool_calls"):
                    clean["tool_calls"] = m["tool_calls"]
                if m.get("tool_call_id"):
                    clean["tool_call_id"] = m["tool_call_id"]
                if m.get("name"):
                    clean["name"] = m["name"]
                c = m.get("content")
                if isinstance(c, list):
                    clean["content"] = [p for p in c if isinstance(p, dict) and p.get("type") != "image_url"]
                else:
                    clean["content"] = c
                turn_msgs.append(clean)
            trace = outcome.get("tool_trace") or []
            recoveries = [
                t["tool"]
                for i, t in enumerate(trace)
                if i > 0 and trace[i - 1].get("response", {}).get("status") != "success" and t.get("response", {}).get("verified")
            ]
            row = {
                "schema_version": "geograsp_flywheel_turn_v1",
                "model": getattr(self.llm, "model", None),
                "episode_id": f"turn_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "instruction": instruction,
                "status": outcome.get("status"),
                "steps": outcome.get("steps"),
                "elapsed_s": outcome.get("elapsed_s"),
                "reply": outcome.get("reply"),
                "tool_names": [t.get("tool") for t in trace],
                "recoveries": recoveries,
                "observer_interrupts": sum(
                    1 for t in trace if t.get("response", {}).get("error_code") in ("OBSERVER_INTERRUPTED", "STEER_INTERRUPTED")
                ),
                "trace_summary": [
                    {
                        "step": t.get("step"),
                        "tool": t.get("tool"),
                        "args": t.get("args"),
                        "status": (t.get("response") or {}).get("status"),
                        "verified": (t.get("response") or {}).get("verified"),
                        "error_code": (t.get("response") or {}).get("error_code"),
                        "llm_s": t.get("llm_s"),
                    }
                    for t in trace
                ],
                "messages": turn_msgs,
            }
            with (self.flywheel_dir / "brain_episodes.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _tracking_context(self) -> dict | None:
        getter = getattr(self.robot, "get_tracking", None)
        if getter is None:
            return None
        try:
            sample = getter()
        except (urllib.error.URLError, OSError, ValueError):
            return None
        return sample if isinstance(sample, dict) and sample.get("xyz_mm") else None

    def _decide(self, step, final_only):
        """Ask the model once, with the latest camera views and any operator updates."""
        notes = self._drain_live_inbox()
        if notes:
            self.messages.append({"role": "user", "content": "用户实时补充/纠偏：" + "；".join(notes)})
        _compact_context(self.messages, max_chars=self.history_chars, keep_tail=self.history_tail)
        payload = self._compose_messages()
        tracking = self._tracking_context()
        if tracking:
            payload.append({"role": "user", "content": "当前双目跟踪，单帧坐标供规划，需要重新定位时用 ground。"
                            + json.dumps(tracking, ensure_ascii=False)})
        tools = [] if final_only else self.tools
        opts = {"ground": True} if self.ground_first and step == 1 and tools else {}
        self._record_kv_prefix_metrics(payload)
        try:
            answer = self.llm.complete(payload, tools, **opts)
        except ContextLengthExceededError:
            while len(self._vision_slots) > 1:
                self._vision_slots.popleft()
            _compact_context(self.messages, max_chars=6000, keep_tail=3)
            payload = self._compose_messages()
            self._record_kv_prefix_metrics(payload)
            answer = self.llm.complete(payload, tools, **opts)

        choice = answer["choices"][0]
        msg = choice["message"]
        if choice.get("finish_reason") == "length" and not (msg.get("content") or msg.get("tool_calls")):
            msg = self.llm.complete(payload, tools, enable_thinking=False, **opts)["choices"][0]["message"]
        content = msg.get("content") or ""
        if final_only:
            return _ANY_TOOL_CALL_TAG_RE.sub("", content).strip(), []
        return content, msg.get("tool_calls") or _extract_fallback_tool_calls(content)

    def _collect_views(self, name, result, views):
        """Remove image bytes from text and logs, grouping views by decision."""
        image = result.pop("som_image_b64", None)
        wrist = result.pop("wrist_image_b64", None)
        cameras = result.pop("camera_images", {})
        if not self.enable_vision:
            return
        meta = result.get("result") or {}
        for camera, frame in cameras.items():
            label = "640×480 校正" if camera in ("world", "aux") else ""
            if camera == "wrist" and meta.get("arm_parked"):
                label = "PARK 远望，夹持情况请根据画面判断"
            views[f"{camera} 相机图 ({meta.get('source', 'live')}，{label})"] = frame
        if wrist:
            label = "试提时的腕图（历史帧）" if result.get("wrist_stage") == "lift" else "腕部相机"
            if "wrist_step" in result:
                label += f"，计划第 {result['wrist_step']} 步"
            views[label] = wrist

        version = int(result.get("scene_version") or 0)
        if version <= 0 or result.get("observation_error") or result.get("error_code") == "PERCEPTION_UNAVAILABLE":
            return
        changed = version != self._last_sent_scene_version and name in MOTION_TOOLS
        if not image and (name == "ground" or changed or (name in MOTION_TOOLS and not result.get("verified"))):
            try:
                image = self.robot.get_som_jpeg_b64(max_width=self.som_max_width)
            except TypeError:
                image = self.robot.get_som_jpeg_b64()
        if image:
            views[f"Set-of-Mark 场景 v{version}，注意区分实拍与示意图，并检查未标注物体"] = image
            self._last_sent_scene_version = version

    def _execute_calls(self, calls, step, llm_s, trace, started):
        """Execute in order. Return True if the next reply must be text only."""
        views = {}
        followup = abort = None
        final_only = False
        for i, call in enumerate(calls):
            call_id = call.get("id") or f"call_{step}_{i}"
            call["id"] = call_id
            fn = call["function"]
            name = fn["name"].strip()
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = None
            entry = {"step": step, "llm_s": llm_s, "tool": name, "args": args}
            if len(calls) > 1:
                result = dict(status="rejected", verified=False, error_code="INVALID_ARGS", message="每轮仅调用一个原语，本轮未执行。")
            elif abort:
                entry["skipped"] = True
                result = dict(id=f"skip_{call_id}", tool=name, status="skipped", verified=False,
                              error_code="SKIPPED_AFTER_PREVIOUS_FAILURE", retryable=True,
                              message=abort, scene_version=self._last_sent_scene_version)
            elif name not in DEFAULT_TOOLS:
                result = dict(status="rejected", verified=False, error_code="ILLEGAL_REQUEST",
                              message="可用工具为 ground、move_pose、move_delta、set_gripper、finish。")
            elif not isinstance(args, dict):
                result = dict(status="failed", verified=False, error_code="INVALID_ARGUMENTS",
                              message="工具参数需要 JSON 对象，请重新生成。")
            else:
                self._log(f"[Brain step {step} | LLM {llm_s}s] -> {name}({json.dumps(args, ensure_ascii=False)})")
                begin = time.monotonic()
                result = dict(self.robot.execute_tool(name, args))
                end = time.monotonic()
                if name in MOTION_TOOLS:
                    last = next((t["timing"]["finished_s"] for t in reversed(trace) if "timing" in t), None)
                    entry["timing"] = dict(started_s=round(begin - started, 3), finished_s=round(end - started, 3),
                                           wait_after_previous_motion_s=None if last is None else round(begin - started - last, 3))
                self._collect_views(name, result, views)

            trace.append(dict(entry, response=result))
            code = result.get("error_code")
            self._log(f"  <- {result.get('status')} (verified={result.get('verified')}, v={result.get('scene_version')}): "
                      f"{result.get('message')}")
            payload = dict(result)
            if not abort:
                if code in TERMINAL_FAULT_CODES or code in ("STOP_REQUESTED", "CANCELLED"):
                    final_only = True
                    payload["recovery_hint"] = "已停止操作，请汇报原因和当前状态。"
                elif code == "STEER_INTERRUPTED":
                    note = (result.get("result") or {}).get("steering_instruction") or result.get("message")
                    followup = f"【执行中途用户插话纠偏】{note}。根据新指示重新规划。"
                elif code == "OBSERVER_INTERRUPTED":
                    followup = f"【实时 Observer 中途软中断】{result.get('message')}。根据最新现场重新规划。"

                if final_only or followup or result.get("status") != "success" or (name in MOTION_TOOLS and not result.get("verified")):
                    abort = f"{name} 未通过，取消余下预发命令。请根据实测结果决定是否继续。"
            self.messages.append({"role": "tool", "tool_call_id": call_id, "name": name,
                                  "content": json.dumps(payload, ensure_ascii=False)})

        if views:
            self._vision_slots.append(vision_message(views))
        if followup:
            self.messages.append({"role": "user", "content": followup})
        return final_only

    def run_turn(self, user_instruction: str) -> dict[str, Any]:
        """One instruction → model decision → tool feedback → repeat until a reply."""
        text = user_instruction.strip()
        started = time.monotonic()
        try:
            check_instruction_safety(text)
        except IllegalModelRequestError as exc:
            return dict(status="rejected", reply=f"拒绝执行：{exc}。请使用运动原语。",
                        steps=0, tool_trace=[], elapsed_s=round(time.monotonic() - started, 3))

        first = len(self.messages)
        self.messages.append({"role": "user", "content": text})
        trace = []
        final_only = False
        for step in range(1, self.max_steps_per_turn + 1):
            before = time.monotonic()
            reply, calls = self._decide(step, final_only)
            llm_s = round(time.monotonic() - before, 3)
            if not calls:
                self.messages.append({"role": "assistant", "content": reply})
                status = "stopped" if final_only else "unfinished"
                break
            self.messages.append({"role": "assistant", "content": reply or None, "tool_calls": calls})
            final_only = self._execute_calls(calls, step, llm_s, trace, started)
            last = trace[-1]
            if last["tool"] == "finish" and last["response"]["status"] == "success":
                outcome = last["response"]["result"]
                status = "completed" if outcome["status"] == "success" else "blocked"
                reply = outcome["reason"]
                break
        else:
            status = "max_steps_reached"
            reply = f"已达到单轮推理上限（{step} 步），请查看当前场景状态后继续。"

        result = dict(status=status, reply=reply.strip(), steps=step, tool_trace=trace,
                      kv_cache=self.kv_cache_stats(), elapsed_s=round(time.monotonic() - started, 3))
        self._persist_flywheel_turn(text, result, first)
        return result


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-url", default="http://127.0.0.1:18080/v1", help="Qwen3.5-9B OpenAI 兼容地址")
    parser.add_argument("--model", default="qwen3.5-9b")
    parser.add_argument("--robot-url", default=None, help="已运行的 RobotServer HTTP 地址（留空则内嵌启动 sim 服务）")
    add_vision_arguments(parser)
    parser.add_argument("--mode", choices=("sim", "live"), default="sim", help="内嵌启动模式（仅未指定 --robot-url 时生效）")
    parser.add_argument("--record-mode", choices=("memory", "debug", "dataset"), default="memory")
    parser.add_argument("--replay-world", default=None, help="内嵌 sim 模式下挂载的实拍 world 图")
    parser.add_argument("--replay-aux", default=None, help="内嵌 sim 模式下挂载的实拍 aux 图")
    parser.add_argument("--full-tools", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-vision", action="store_true", help="禁用图像输入（纯文本工具调用对照）")
    parser.add_argument("--keep-images", type=int, help="保留最近 N 组实时视角图片（Astra 默认 4，Qwen 默认 2）")
    parser.add_argument("--no-thinking", action="store_true", help="关闭 Qwen 思维链 (<think>)，用于 CoT-free 微调权重快速直出动作")
    parser.add_argument("--flywheel-dir", default=None, help="数据飞轮对话轨迹记录目录（留空则仅 --record-mode dataset 时写入 diagnostics/experiment_dataset）")
    parser.add_argument("--max-steps", type=int, default=gt.TURN_STEPS)
    parser.add_argument("--goal", default=None, help="执行单条自然语言任务后退出")
    parser.add_argument("--chat", action="store_true", help="进入多轮对话交互模式")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")
    args = parser.parse_args()

    if args.astra:
        from astra import AstraChatClient, REASONING_EFFORT, endpoint
        try:
            endpoint()
        except (ModelUnavailableError, ValueError) as exc:
            parser.error(str(exc))

    embedded_server: RobotServer | None = None
    if args.robot_url:
        robot_client: InProcessRobotClient | HttpRobotClient = HttpRobotClient(args.robot_url)
    else:
        embedded_server = build_robot_server(
            mode=args.mode,
            record_mode=args.record_mode,
            **vision_options(args),
            replay_world_path=args.replay_world,
            replay_aux_path=args.replay_aux,
        )
        robot_client = InProcessRobotClient(embedded_server)

    if args.astra:
        llm_client = AstraChatClient()
    else:
        llm_client = QwenChatClient(
            base_url=args.qwen_url,
            model=args.model,
            enable_thinking=(False if args.no_thinking else None),
        )
    flywheel_path = args.flywheel_dir or (
        Path(__file__).resolve().parents[1] / "diagnostics" / "experiment_dataset"
        if args.record_mode == "dataset"
        else None
    )
    if args.astra and not flywheel_path:
        mode = "remote" if args.robot_url else args.mode
        flywheel_path = (Path(__file__).resolve().parents[1] / "diagnostics" / "astra_runs"
                         / f"{mode}_{datetime.now():%Y%m%d_%H%M%S}")
    brain = QwenBrain(
        robot_client,
        llm_client,
        enable_vision=not args.no_vision,
        keep_latest_images=args.keep_images,
        full_tools=args.full_tools,
        max_steps_per_turn=args.max_steps,
        verbose=not args.json,
        flywheel_dir=flywheel_path,
    )
    if args.astra and not args.json:
        print(f"Astra | {llm_client.model} | {args.robot_url or args.mode} | 推理 {REASONING_EFFORT} | "
              f"历史压缩起点 {brain.history_chars} 字符 | 近期 {brain.history_tail} 条 | "
              f"图像 {brain.keep_latest_images if brain.enable_vision else 0} 组 | 日志 {flywheel_path}", flush=True)

    try:
        if args.goal:
            out = brain.run_turn(args.goal)
            if args.json:
                print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
            else:
                print(f"\n=== {llm_client.model} ({out['status']}, {out['steps']} steps, {out['elapsed_s']}s) ===\n{out['reply']}", flush=True)
            return

        if args.chat or not args.goal:
            print(
                "SO-101 实时协同副驾驶模式已启动（执行中随时输入新指令可中途插话纠偏；输入 stop/停 立即急停；reset 清空上下文；exit 退出）。",
                flush=True,
            )
            task_q: queue.Queue[str | None] = queue.Queue()
            busy_flag = threading.Event()
            stop_words = {"stop", "停", "急停", "停止", "别动"}

            def _brain_worker() -> None:
                while True:
                    instr = task_q.get()
                    if instr is None:
                        task_q.task_done()
                        break
                    busy_flag.set()
                    try:
                        out = brain.run_turn(instr)
                        print(f"\nSO-101> {out['reply']}", flush=True)
                    except Exception as exc:
                        print(f"\n[Brain Error] {exc}", flush=True)
                    finally:
                        busy_flag.clear()
                        task_q.task_done()
                        print("\n你> ", end="", flush=True)

            worker_th = threading.Thread(target=_brain_worker, name="QwenBrain-Worker", daemon=True)
            worker_th.start()
            print("\n你> ", end="", flush=True)
            try:
                while True:
                    try:
                        line = input().strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if not line:
                        if not busy_flag.is_set():
                            print("你> ", end="", flush=True)
                        continue
                    if line.lower() in ("exit", "quit", "q"):
                        break
                    if line.lower() in stop_words:
                        res = robot_client.request_stop()
                        print(f"\n[急停已触发] {res.get('message', 'stopped')}", flush=True)
                        if not busy_flag.is_set():
                            print("\n你> ", end="", flush=True)
                        continue
                    if busy_flag.is_set():
                        # Try mid-plan hardware steer first; if robot is idle (brain is thinking), inject into live ReAct loop!
                        try:
                            res = robot_client.request_steer(line)
                        except Exception:
                            res = {"status": "ignored"}
                        if res.get("status") == "success":
                            print(f"\n[中途纠偏] {res.get('message', line)}", flush=True)
                        else:
                            brain.inject_live_message(line)
                            print(f"\n[思考中实时插话] 已注入下一步决策：{line}", flush=True)
                        continue
                    if line.lower() == "reset":
                        brain.reset_conversation()
                        print("对话上下文已重置。\n你> ", end="", flush=True)
                        continue
                    # Set busy_flag BEFORE enqueueing so main thread never prints a duplicate prompt!
                    busy_flag.set()
                    task_q.put(line)
            finally:
                task_q.put(None)
                worker_th.join(timeout=2.0)
    finally:
        if embedded_server is not None:
            embedded_server.close()


if __name__ == "__main__":
    main()
