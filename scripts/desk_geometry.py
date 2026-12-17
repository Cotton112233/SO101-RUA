"""Stateless conversions and calibrated desk overlays for the rectified desk views."""
import cv2 as cv
import numpy as np

from block_tracking import project_pixel_to_z
from locate import triangulate_rays


def vector(n):
    return {"type": "array", "items": {"type": "number"}, "minItems": n, "maxItems": n}


def tool(name, description, **props):
    return {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": list(props), "additionalProperties": False}}


GEOMETRY = {
    "pixel_to_world": tool("pixel_to_world", "get_image 校正图像素 [u,v] 与已知高度平面求交。桌面接触点 z_mm=0，非实测深度。",
                           camera={"type": "string", "enum": ["world", "aux"]}, uv=vector(2), z_mm={"type": "number"}),
    "triangulate": tool("triangulate", "两张 get_image 校正图中同一物理点的像素，计算桌面三维坐标与射线间距。",
                        world_uv=vector(2), aux_uv=vector(2)),
    "project_world": tool("project_world", "将桌面毫米坐标反投影至 world 和 aux 校正图，检查位置。", xyz_mm=vector(3)),
}


def project(pose, xyz):
    p = pose["R"] @ np.asarray(xyz) + np.ravel(pose["tvec"])
    if p[2] <= 0:
        return None
    uv = (pose["K"] @ p)[:2] / p[2]
    return uv.round(3).tolist() if (uv >= 0).all() and (uv < [640, 480]).all() else None


def convert(name, args, poses):
    def point(key, n=2):
        a = np.asarray(args.get(key), float)
        if a.shape != (n,) or not np.isfinite(a).all():
            raise ValueError(f"{key} 需要 {n} 个数")
        if n == 2 and ((a < 0).any() or (a >= [640, 480]).any()):
            raise ValueError("像素超出 640×480 校正图")
        return a

    if name == "project_world":
        xyz = point("xyz_mm", 3)
        return {k: project(p, xyz) for k, p in zip(("world", "aux"), poses)}
    if name == "pixel_to_world":
        idx = ("world", "aux").index(args.get("camera"))
        z = args.get("z_mm")
        if not isinstance(z, (int, float)) or not np.isfinite(z):
            raise ValueError("需要假设高度 z_mm")
        xyz = project_pixel_to_z(point("uv"), poses[idx], z)
        if xyz is None:
            raise ValueError("射线与给定平面无前向交点")
        return {"xyz_mm": xyz.round(2).tolist(), "assumed_z_mm": z}
    xyz, gap = triangulate_rays(*point("world_uv"), poses[0], *point("aux_uv"), poses[1])
    if gap > 9 or not -5 <= xyz[2] <= 160 or any(project(p, xyz) is None for p in poses):
        raise ValueError(f"双目不一致或高度超出桌面范围，射线间距 {gap:.1f} mm，请重新选同一物理点")
    return {"xyz_mm": xyz.round(2).tolist(), "ray_gap_mm": round(gap, 2)}


def draw_desk_grid(
    image: np.ndarray,
    pose: dict | None,
    *,
    x_ticks: tuple[int, ...] = (-100, -50, 0, 50, 100, 150),
    y_ticks: tuple[int, ...] = (-100, -50, 0, 50, 100),
    alpha: float = 0.42,
) -> np.ndarray:
    """Overlay a calibrated millimeter grid on z=0 of a copy of `image` without altering raw frames."""
    out = image.copy()
    if pose is None or out.ndim != 3:
        return out
    h, w = out.shape[:2]
    sx, sy = w / 640.0, h / 480.0

    def pt(x_mm: float, y_mm: float) -> tuple[int, int] | None:
        uv = project(pose, [x_mm, y_mm, 0.0])
        if uv is None:
            return None
        return int(round(uv[0] * sx)), int(round(uv[1] * sy))

    overlay = out.copy()
    line_col = (180, 120, 60)
    axis_col = (210, 90, 30)
    for gx in x_ticks:
        p1, p2 = pt(gx, y_ticks[0]), pt(gx, y_ticks[-1])
        if p1 and p2:
            cv.line(overlay, p1, p2, axis_col if gx == 0 else line_col, 2 if gx == 0 else 1, cv.LINE_AA)
    for gy in y_ticks:
        p1, p2 = pt(x_ticks[0], gy), pt(x_ticks[-1], gy)
        if p1 and p2:
            cv.line(overlay, p1, p2, axis_col if gy == 0 else line_col, 2 if gy == 0 else 1, cv.LINE_AA)
    cv.addWeighted(overlay, float(np.clip(alpha, 0.0, 1.0)), out, 1.0 - float(np.clip(alpha, 0.0, 1.0)), 0.0, out)

    def label(text: str, u: int, v: int) -> None:
        u = int(np.clip(u, 4, max(4, w - 46)))
        v = int(np.clip(v, 38, max(38, h - 6)))
        cv.putText(out, text, (u, v), cv.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 3, cv.LINE_AA)
        cv.putText(out, text, (u, v), cv.FONT_HERSHEY_SIMPLEX, 0.38, (145, 70, 20), 1, cv.LINE_AA)

    for gx in x_ticks:
        p = pt(gx, y_ticks[0])
        if p:
            tag = f"X{gx}" if gx in (x_ticks[0], 0, x_ticks[-1]) else str(gx)
            label(tag, p[0] - 12, p[1] + 16)
    for gy in y_ticks:
        p = pt(x_ticks[0], gy)
        if p:
            tag = f"Y{gy}" if gy in (y_ticks[0], 0, y_ticks[-1]) else str(gy)
            label(tag, p[0] - 42, p[1] + 4)
    p_org, p_x, p_y = pt(0, 0), pt(35, 0), pt(0, 35)
    if p_org and p_x and p_y:
        cv.arrowedLine(out, p_org, p_x, (0, 0, 210), 2, cv.LINE_AA, tipLength=0.28)
        cv.arrowedLine(out, p_org, p_y, (0, 155, 0), 2, cv.LINE_AA, tipLength=0.28)
    return out
