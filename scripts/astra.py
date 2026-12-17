"""GeoGrasp's planner and stereo detector on CC Switch's 0.12F route."""
import json
import socket

import requests

from camera_tools import jpeg
from llm_goal_parser import ModelUnavailableError
from scene_state import StereoGrounder


MODEL = "ccs-openai-8/gpt-6.3-astra"
CCS = ("127.0.0.1", 15721)
REASONING_EFFORT = "medium"


def _respond(instructions, inputs, *, request_timeout=90, **options):
    payload = dict(model=MODEL, instructions=instructions, input=inputs,
                   reasoning={"effort": REASONING_EFFORT}, store=False, stream=True, **options)
    # CC Switch resolves the provider key locally. Never forward camera images via a system proxy.
    with requests.Session() as client:
        client.trust_env = False
        with client.post(f"http://{CCS[0]}:{CCS[1]}/v1/responses", json=payload,
                         headers={"Authorization": "Bearer PROXY_MANAGED"},
                         timeout=(3, request_timeout), stream=True) as response:
            if not response.ok:
                raise ModelUnavailableError(f"CCS 0.12F HTTP {response.status_code}: {response.text[:240]}")
            for line in response.iter_lines():
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[6:])
                if event["type"] == "response.completed":
                    return event["response"]["output"]
                if event["type"] in ("response.failed", "response.incomplete", "error"):
                    error = event.get("response", {}).get("error") or event
                    raise ModelUnavailableError(f"CCS 0.12F: {error.get('message') or event['type']}")
    raise ModelUnavailableError("CCS 0.12F 未返回完整结果")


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
    default_url = f"http://{CCS[0]}:{CCS[1]}/v1"

    def health(self):
        try:
            with socket.create_connection(CCS, timeout=1):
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
