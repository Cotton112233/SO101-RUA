"""Read-only camera requests, independent of object memory and motion planning."""
import base64

import cv2 as cv


IMAGE_KEYS = {"som_image_b64", "wrist_image_b64", "camera_images"}
IMAGE_TOOL = {
    "name": "get_image",
    "description": "原地获取未标注图，世界图为 640×480 校正像素，左上角 (0,0)，不移动、不更新定位。world/aux 为两台世界相机，both 同时获取，wrist 为腕部。",
    "parameters": {
        "type": "object",
        "properties": {"camera": {"type": "string", "enum": ["world", "aux", "both", "wrist"]}},
        "required": ["camera"],
    },
}


def jpeg(frame):
    h, w = frame.shape[:2]
    if w > 640:
        frame = cv.resize(frame, (640, round(h * 640 / w)), interpolation=cv.INTER_AREA)
    ok, data = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 82])
    return base64.b64encode(data).decode("ascii") if ok else None


def get_image(backend, scene, camera):
    if camera not in ("world", "aux", "both", "wrist"):
        raise ValueError("camera 请选择 world, aux, both 或 wrist")
    requested = ["world", "aux"] if camera == "both" else [camera]
    images = {}
    try:
        if camera == "wrist":
            image = backend.capture_wrist(scene)
            if image:
                images[camera] = image
        else:
            for name, frame in zip(("world", "aux"), backend.camera_frames()):
                if name in requested and frame is not None:
                    images[name] = jpeg(frame)
    except (RuntimeError, OSError, cv.error) as exc:
        return {"ok": False, "error_code": "IMAGE_UNAVAILABLE", "message": str(exc)}
    missing = [name for name in requested if not images.get(name)]
    result = {"source": backend.image_source, "available": list(images), "missing": missing}
    if camera == "wrist":
        result["arm_parked"] = bool(getattr(backend, "parked", True))
        result["held_object"] = scene.state.held_object_id
    return {
        "ok": bool(images), "verified": not missing,
        "error_code": None if images else "IMAGE_UNAVAILABLE",
        "message": f"已获取 {list(images)}，缺失 {missing}",
        "result": result,
        "extra": {"camera_images": images},
    }
