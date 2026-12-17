"""Skydive-style live visual intent overlay and zero-dependency Co-Pilot monitor UI.

Renders planned targets, motion/push arrows, active step HUD, and stop/steer status
directly onto the fresh camera SoM image in RAM (zero disk writes).
"""
from __future__ import annotations

from typing import Any

import cv2 as cv
import numpy as np


def _project_desk_to_px(
    xyz_mm: list[float] | tuple[float, float, float],
    pose_world: dict | None,
    img_wh: tuple[int, int],
    *,
    is_schematic: bool = False,
) -> tuple[int, int] | None:
    w, h = int(img_wh[0]), int(img_wh[1])
    x, y, z = float(xyz_mm[0]), float(xyz_mm[1]), float(xyz_mm[2])
    if is_schematic or pose_world is None:
        # Match SceneManager._render_synthetic_desk_canvas coordinate mapping: X[-160,180], Y[-140,180]
        u = int(round((x + 160.0) / 340.0 * (w - 40) + 20))
        v = int(round(h - ((y + 140.0) / 320.0 * (h - 60) + 24)))
        if 0 <= u < w and 0 <= v < h:
            return u, v
        return None
    R = np.asarray(pose_world["R"], dtype=float)
    cam_pos = np.asarray(pose_world["cam_pos_mm"], dtype=float)
    K = np.linalg.inv(np.asarray(pose_world["K_inv"], dtype=float))
    cp = R @ (np.array([x, y, z], dtype=float) - cam_pos)
    if cp[2] <= 10.0:
        return None
    uv = (K @ cp)[:2] / cp[2]
    u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
    if -40 <= u < w + 40 and -40 <= v < h + 40:
        return int(np.clip(u, 4, w - 5)), int(np.clip(v, 30, h - 5))
    return None


def _ascii_hud(text: str, fallback: str = "") -> str:
    """OpenCV Hershey fonts only render ASCII; strip non-ASCII so HUD never prints `??????`."""
    cleaned = "".join(ch if 32 <= ord(ch) <= 126 else "" for ch in str(text or "")).strip()
    return cleaned if cleaned else fallback


def render_intent_overlay(
    scene_mgr,
    intent: dict[str, Any] | None = None,
    *,
    pose_world: dict | None = None,
    stop_requested: bool = False,
    steer_pending: str | None = None,
) -> np.ndarray:
    """Render live camera/SoM frame with planned target ring, motion arrow, and HUD banner."""
    img = scene_mgr.render_som_image()
    h, w = img.shape[:2]
    pose = pose_world if pose_world is not None else getattr(scene_mgr, "_last_pose_world", None)
    is_schematic = not scene_mgr.has_fresh_camera_frame()

    if isinstance(intent, dict) and intent:
        from_xy = intent.get("from_xy_mm")
        to_xy = intent.get("to_xy_mm")
        z_draw = float(intent.get("target_z_mm", 22.0))
        p_from = _project_desk_to_px([from_xy[0], from_xy[1], z_draw], pose, (w, h), is_schematic=is_schematic) if (from_xy and len(from_xy) >= 2) else None
        p_to = _project_desk_to_px([to_xy[0], to_xy[1], z_draw], pose, (w, h), is_schematic=is_schematic) if (to_xy and len(to_xy) >= 2) else None

        action = str(intent.get("action") or "")
        arrow_col = (0, 220, 255) if action == "push_object" else (60, 255, 140)
        if p_from is not None and p_to is not None:
            cv.arrowedLine(img, p_from, p_to, arrow_col, 3, cv.LINE_AA, tipLength=0.18)
            cv.circle(img, p_from, 7, (255, 220, 40), 2, cv.LINE_AA)
        if p_to is not None:
            cv.circle(img, p_to, 18, arrow_col, 2, cv.LINE_AA)
            cv.circle(img, p_to, 5, arrow_col, -1, cv.LINE_AA)
            tag = _ascii_hud(intent.get("target_label") or action, "TARGET")
            cv.putText(
                img, tag[:28], (max(6, p_to[0] - 32), max(46, p_to[1] - 22)),
                cv.FONT_HERSHEY_SIMPLEX, 0.48, arrow_col, 2, cv.LINE_AA,
            )

    # Bottom Co-Pilot HUD bar
    cv.rectangle(img, (0, h - 30), (w, h), (18, 20, 24), -1)
    if stop_requested:
        hud_text = "STOPPED | Waiting for operator / recover"
        hud_col = (70, 80, 255)
    elif steer_pending:
        ascii_s = _ascii_hud(steer_pending, "new instruction (see panel)")
        hud_text = f"STEER QUEUED: {ascii_s[:52]}"
        hud_col = (40, 200, 255)
    elif isinstance(intent, dict) and intent:
        step_i = intent.get("step_index")
        total = intent.get("total_steps")
        prefix = f"[{step_i}/{total}] " if (step_i and total) else ""
        hud_text = f"{prefix}{_ascii_hud(intent.get('summary') or intent.get('action'), 'ACTIVE')}"
        hud_col = (90, 250, 160)
    else:
        hud_text = "IDLE | Ready for free-form instruction or live steering"
        hud_col = (210, 215, 220)
    cv.putText(img, hud_text[:78], (10, h - 10), cv.FONT_HERSHEY_SIMPLEX, 0.48, hud_col, 1, cv.LINE_AA)
    return img


def encode_monitor_jpeg(
    scene_mgr,
    intent: dict[str, Any] | None = None,
    *,
    pose_world: dict | None = None,
    stop_requested: bool = False,
    steer_pending: str | None = None,
    quality: int = 80,
    max_width: int | None = None,
) -> bytes:
    img = render_intent_overlay(
        scene_mgr, intent, pose_world=pose_world,
        stop_requested=stop_requested, steer_pending=steer_pending,
    )
    mw = None if max_width is None or int(max_width) <= 0 else int(max_width)
    if mw is not None and img.shape[1] > mw:
        scale = mw / float(img.shape[1])
        img = cv.resize(img, (mw, max(1, int(round(img.shape[0] * scale)))), interpolation=cv.INTER_AREA)
    ok, buf = cv.imencode(".jpg", img, [int(cv.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("实时意图画布 JPEG 编码失败")
    return buf.tobytes()


MONITOR_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>SO-101 Live Co-Pilot Monitor</title>
<style>
  body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:#11141a; color:#e6edf3; }
  .wrap { max-width:960px; margin:16px auto; padding:0 16px; }
  .head { display:flex; align-items:center; justify-content:space-between; margin-bottom:12px; }
  .badge { padding:4px 10px; border-radius:999px; font-size:12px; background:#1f2937; }
  .grid { display:grid; grid-template-columns: 2fr 1fr; gap:14px; }
  .card { background:#181d26; border:1px solid #2b3342; border-radius:10px; padding:12px; }
  img { width:100%; border-radius:8px; display:block; background:#0d1016; }
  .controls { display:flex; gap:8px; margin-top:12px; }
  input { flex:1; padding:9px 12px; border-radius:8px; border:1px solid #374151; background:#0f131a; color:#fff; }
  button { padding:9px 14px; border-radius:8px; border:none; cursor:pointer; font-weight:600; }
  .btn-steer { background:#2563eb; color:#fff; }
  .btn-stop { background:#dc2626; color:#fff; }
  .btn-home { background:#374151; color:#fff; }
  pre { font-size:12px; white-space:pre-wrap; word-break:break-word; color:#a7b4c6; max-height:360px; overflow:auto; }
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <h2 style="margin:0;">SO-101 Live Co-Pilot Monitor</h2>
    <span id="status" class="badge">Connecting...</span>
  </div>
  <div class="grid">
    <div class="card">
      <img id="cam" src="/scene/monitor.jpg" alt="Live Intent View">
      <div class="controls">
        <input id="steerTxt" placeholder="执行中随时插话纠偏，例如：改放到蓝块旁边..." />
        <button class="btn-steer" onclick="sendSteer()">插话纠偏</button>
        <button class="btn-stop" onclick="sendStop()">急停 STOP</button>
        <button class="btn-home" onclick="sendHome()">归位</button>
      </div>
      <div id="msg" style="margin-top:8px;font-size:13px;color:#93c5fd;"></div>
    </div>
    <div class="card">
      <div style="font-weight:600;margin-bottom:6px;">实时状态 & 当前意图</div>
      <pre id="state">loading...</pre>
    </div>
  </div>
</div>
<script>
async function refresh() {
  document.getElementById('cam').src = '/scene/monitor.jpg?t=' + Date.now();
  try {
    const r = await fetch('/state');
    const j = await r.json();
    document.getElementById('status').textContent =
      (j.stop_requested ? 'STOPPED' : (j.busy ? 'RUNNING' : 'IDLE')) + ' | v' + j.scene_version + ' | ' + j.mode;
    document.getElementById('state').textContent = JSON.stringify({
      busy: j.busy, stop_requested: j.stop_requested, fault_locked: j.fault_locked,
      active_intent: j.active_intent, pending_steer: j.pending_steer,
      held_object: j.held_object, relations: j.relations
    }, null, 2);
  } catch (e) {}
}
async function sendSteer() {
  const el = document.getElementById('steerTxt');
  const text = el.value.trim();
  if (!text) return;
  const r = await fetch('/steer', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({instruction:text})});
  const j = await r.json();
  document.getElementById('msg').textContent = j.message || '已发送纠偏';
  el.value = '';
}
async function sendStop() {
  const r = await fetch('/stop', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'});
  const j = await r.json();
  document.getElementById('msg').textContent = j.message || '已触发急停';
}
async function sendHome() {
  const r = await fetch('/tool', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({tool:'home', args:{}})});
  const j = await r.json();
  document.getElementById('msg').textContent = j.message || '归位完成';
}
setInterval(refresh, 550);
refresh();
</script>
</body>
</html>
"""
