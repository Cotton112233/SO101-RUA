"""Planner and stereo detector for a configured Responses API endpoint."""
import json
import os
import socket
from urllib.parse import urlsplit

import requests

from camera_tools import jpeg
from llm_goal_parser import ModelUnavailableError
from scene_state import StereoGrounder
from rua_config import LOCAL


MODEL = LOCAL.get("astra_model", "").strip()
BASE_URL = LOCAL.get("astra_base_url", "").strip().rstrip("/")
REASONING_EFFORT = "medium"


def endpoint():
    url = urlsplit(BASE_URL)
    if not MODEL or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ModelUnavailableError("请在 rua.local.json 设置 astra_base_url 和 astra_model")
    if url.scheme != "https" and not (url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1")):
        raise ModelUnavailableError("模型服务必须使用 HTTPS 或本机回环地址")
    return url.hostname, url.port or (443 if url.scheme == "https" else 80)


def _respond(instructions, inputs, *, request_timeout=90, **options):
    payload = dict(model=MODEL, instructions=instructions, input=inputs,
                   reasoning={"effort": REASONING_EFFORT}, store=False, stream=True, **options)
    endpoint()
    token = os.getenv("RUA_API_KEY") or LOCAL.get("astra_proxy_token")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    # Do not forward camera frames through system proxy settings or redirects.
    with requests.Session() as client:
        client.trust_env = False
        with client.post(f"{BASE_URL}/responses", json=payload,
                         headers=headers, allow_redirects=False,
                         timeout=(3, request_timeout), stream=True) as response:
            if not 200 <= response.status_code < 300:
                raise ModelUnavailableError(f"Responses API HTTP {response.status_code}: {response.text[:240]}")
            for line in response.iter_lines():
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[6:])
                if event["type"] == "response.completed":
                    return event["response"]["output"]
                if event["type"] in ("response.failed", "response.incomplete", "error"):
                    error = event.get("response", {}).get("error") or event
                    raise ModelUnavailableError(f"Responses API: {error.get('message') or event['type']}")
    raise ModelUnavailableError("Responses API 未返回完整结果")


def _text(output):
    return "".join(p["text"] for item in output if item["type"] == "message"
                   for p in item["content"] if p["type"] == "output_text")


class AstraChatClient:
    """Translate the existing brain's history and tools to the Responses API."""
    model = MODEL
    ground_first = True
    history_chars = 48_000
    history_tail = 16
    history_images = 4

    def complete(self, messages, tools, **kwargs):
        inputs = []
        instructions = ""
        for message in messages:
            role, content = message["role"], message.get("content")
            if role == "system":
                instructions = content
            elif role == "tool":
                inputs.append(dict(type="function_call_output", call_id=message["tool_call_id"], output=content))
            elif message.get("tool_calls"):
                for call in message["tool_calls"]:
                    inputs.append(dict(type="function_call", call_id=call["id"], **call["function"]))
            else:
                if isinstance(content, list):
                    content = [dict(type="input_image", image_url=p["image_url"]["url"])
                               if p["type"] == "image_url" else dict(type="input_text", text=p["text"])
                               for p in content]
                inputs.append(dict(role=role, content=content))
        functions = [dict(type="function", **t["function"], strict=False) for t in tools]
        choice = {"type": "function", "name": "ground"} if kwargs.get("ground") else ("required" if functions else "auto")
        output = _respond(instructions, inputs, tools=functions, tool_choice=choice, parallel_tool_calls=False)
        calls = [dict(id=c["call_id"], type="function",
                      function=dict(name=c["name"], arguments=c["arguments"]))
                 for c in output if c["type"] == "function_call"]
        return {"choices": [{"message": {"role": "assistant", "content": _text(output), "tool_calls": calls}}]}


class AstraDetector(StereoGrounder):
    remote = True
    model_name = MODEL
    source = "astra_stereo"
    default_url = BASE_URL

    def health(self):
        try:
            with socket.create_connection(endpoint(), timeout=1):
                return {"status": "ok", "model": MODEL}
        except OSError:
            return None

    def _boxes(self, phrase, **views):
        parts = [dict(type="input_text", text=f"Locate this object: {phrase}")]
        for name, frame in views.items():
            h, w = frame.shape[:2]
            parts.append(dict(type="input_text", text=f"{name}: {w} x {h} pixels"))
            parts.append(dict(type="input_image", image_url="data:image/jpeg;base64," + jpeg(frame)))
        box = {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
        schema = dict(type="object", properties=dict.fromkeys(views, box),
                      required=list(views), additionalProperties=False)
        output = _respond(
            "Locate the same physical object in each view. For a part or opening, box only the requested feature. Give its tight bounding box in original "
            "image pixels [left,top,right,bottom], origin top left. Exclude shadows and other objects. "
            "Use null for any uncertain or missing view.",
            [dict(role="user", content=parts)],
            text={"format": dict(type="json_schema", name="boxes", schema=schema, strict=True)},
        )
        boxes = json.loads(_text(output))
        return tuple([boxes[name]] if boxes[name] else [] for name in views)

    def detect_box_pair(self, world, aux, phrase):
        return self._boxes(phrase, world=world, aux=aux)

    def detect_boxes(self, image_bgr, phrase):
        return self._boxes(phrase, wrist=image_bgr)[0]
