"""Serve a local Grounding DINO Base checkpoint for phrase and RGB tower detection."""
from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path

TOWER_PROMPT = "red wooden block. green wooden block. blue wooden block."


def detection_prompt(request):
    """A missing phrase is the legacy tower request. An invalid phrase is never a tower request."""
    if "phrase" not in request:
        return None, TOWER_PROMPT
    phrase = request["phrase"]
    if not isinstance(phrase, str):
        raise ValueError("Expected a single object phrase")
    phrase = " ".join(phrase.split()).rstrip(".").strip().lower()
    if not phrase or len(phrase) > 120 or "." in phrase:
        raise ValueError("Expected one nonempty noun phrase, at most 120 characters")
    return phrase, phrase + "."


def main():
    from PIL import Image
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path.home() / "models" / "Grounding-DINO-base")
    parser.add_argument("--port", type=int, default=18082)
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float16
    ).cuda().eval()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data):
            body = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ok", "model": args.model.name, "precision": "fp16",
                                 "capabilities": ["phrase", "tower"]})
            else:
                self.reply(404, {"error": "not_found"})

        def do_POST(self):
            if self.path != "/detect":
                self.reply(404, {"error": "not_found"})
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 4_000_000:
                    self.reply(400, {"error": "invalid_image_payload"})
                    return
                request = json.loads(self.rfile.read(size))
                if not isinstance(request, dict):
                    raise ValueError("Expected JSON object")
                phrase, prompt = detection_prompt(request)
                im = Image.open(BytesIO(base64.b64decode(request["image_b64"]))).convert("RGB")
                inputs = processor(
                    images=im, text=prompt,
                    return_tensors="pt",
                ).to("cuda")
                inputs["pixel_values"] = inputs["pixel_values"].half()
                with torch.inference_mode():
                    result = processor.post_process_grounded_object_detection(
                        model(**inputs), inputs.input_ids, threshold=0.20, text_threshold=0.20,
                        target_sizes=[(im.height, im.width)],
                    )[0]
                self.reply(200, {"phrase": phrase, "boxes": [
                    {"label": label, "score": round(float(score), 4), "box": box.tolist()}
                    for label, score, box in zip(result["text_labels"], result["scores"], result["boxes"])
                ]})
            except (ValueError, TypeError, KeyError, OSError) as exc:
                self.reply(400, {"error": str(exc)})
            except RuntimeError as exc:
                self.reply(500, {"error": str(exc)})

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Grounding DINO Base FP16 listening on 127.0.0.1:{args.port} (phrase + tower)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
