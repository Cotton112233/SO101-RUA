"""Generate and verify optimized 100%-scale A4 calibration boards (SO101-A4-v2.pdf).

Run in the so101 environment:
    python generate_boards_v2.py
    python generate_boards_v2.py --verify
"""
from __future__ import annotations

import argparse
import re
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PT_PER_MM = 72.0 / 25.4
A4_W_MM = 210.0
A4_H_MM = 297.0
A4_W_PT = A4_W_MM * PT_PER_MM
A4_H_PT = A4_H_MM * PT_PER_MM

# Page 1 (V2 6-tag desktop localization board)
V2_TAG_SIZE_MM = 28.0
V2_TAG_DX_MM = 72.0
V2_TAG_DY_MM = 84.0
V2_BOARD_W_MM = 180.0
V2_BOARD_H_MM = 204.0
V2_ORIGIN_X_MM = 105.0
V2_ORIGIN_Y_MM = 162.0

# Page 2 (V2 7x9 ChArUco lens calibration board)
V2_CHARUCO_COLS = 7
V2_CHARUCO_ROWS = 9
V2_CHARUCO_SQ_MM = 24.0
V2_CHARUCO_MK_MM = 17.0
V2_CHARUCO_X0_MM = 16.0
V2_CHARUCO_Y0_MM = 42.0

ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def pt(mm: float) -> float:
    return mm * PT_PER_MM


def find_font(bold: bool = False) -> str:
    candidates = (
        [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return path
    raise FileNotFoundError("No Chinese TrueType/TTC font found in C:\\Windows\\Fonts.")


def _trace_white_cell_loops(bits: np.ndarray) -> list[list[tuple[int, int]]]:
    """Trace closed boundary loops around white (>128) cells in PDF Y-up grid coords.

    Cell (r, c) spans [c, c+1] x [n-1-r, n-r] so edges keep white on their left
    (CCW around white regions, CW around any interior black holes) for exact `f*` fill.
    """
    rows, cols = bits.shape
    white = bits > 128
    outgoing: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def add_edge(p0: tuple[int, int], p1: tuple[int, int]) -> None:
        outgoing.setdefault(p0, []).append(p1)

    for r in range(rows):
        y_bot = rows - 1 - r
        y_top = rows - r
        for c in range(cols):
            if not white[r, c]:
                continue
            if r + 1 >= rows or not white[r + 1, c]:
                add_edge((c, y_bot), (c + 1, y_bot))
            if c + 1 >= cols or not white[r, c + 1]:
                add_edge((c + 1, y_bot), (c + 1, y_top))
            if r - 1 < 0 or not white[r - 1, c]:
                add_edge((c + 1, y_top), (c, y_top))
            if c - 1 < 0 or not white[r, c - 1]:
                add_edge((c, y_top), (c, y_bot))

    loops: list[list[tuple[int, int]]] = []
    while outgoing:
        start = min(outgoing)
        nxt = outgoing[start].pop(0)
        if not outgoing[start]:
            del outgoing[start]
        raw = [start]
        curr = nxt
        dx, dy = nxt[0] - start[0], nxt[1] - start[1]
        while curr != start:
            raw.append(curr)
            cands = outgoing[curr]
            if len(cands) == 1:
                pick_idx = 0
            else:
                # At a diagonal saddle vertex, turn left (-dy, dx) first to keep white on left.
                prefs = [(-dy, dx), (dx, dy), (dy, -dx)]
                pick_idx = min(
                    range(len(cands)),
                    key=lambda idx: prefs.index((cands[idx][0] - curr[0], cands[idx][1] - curr[1])),
                )
            nxt = cands.pop(pick_idx)
            if not cands:
                del outgoing[curr]
            dx, dy = nxt[0] - curr[0], nxt[1] - curr[1]
            curr = nxt

        n = len(raw)
        simplified = [
            raw[i]
            for i in range(n)
            if not (
                (raw[(i - 1) % n][0] == raw[i][0] == raw[(i + 1) % n][0])
                or (raw[(i - 1) % n][1] == raw[i][1] == raw[(i + 1) % n][1])
            )
        ]
        if len(simplified) >= 3:
            loops.append(simplified)
    return loops


class PdfCanvas:
    """Minimal pure-vector PDF page builder with lossless PIL-rendered text strips."""

    def __init__(self, width_mm: float = A4_W_MM, height_mm: float = A4_H_MM):
        self.width_mm = width_mm
        self.height_mm = height_mm
        self.cmds: list[str] = []
        self.images: list[tuple[str, int, int, bytes]] = []

    def set_fill_gray(self, g: float) -> None:
        self.cmds.append(f"{g:.4f} g")

    def set_stroke_gray(self, g: float) -> None:
        self.cmds.append(f"{g:.4f} G")

    def set_line_width_mm(self, w_mm: float) -> None:
        self.cmds.append(f"{pt(w_mm):.4f} w")

    def set_dash_mm(self, on_mm: float | None, off_mm: float = 0.0) -> None:
        if on_mm is None:
            self.cmds.append("[] 0 d")
        else:
            self.cmds.append(f"[{pt(on_mm):.3f} {pt(off_mm):.3f}] 0 d")

    def rect_fill_mm(self, x_mm: float, y_mm: float, w_mm: float, h_mm: float) -> None:
        self.cmds.append(f"{pt(x_mm):.4f} {pt(y_mm):.4f} {pt(w_mm):.4f} {pt(h_mm):.4f} re f")

    def rect_stroke_mm(self, x_mm: float, y_mm: float, w_mm: float, h_mm: float) -> None:
        self.cmds.append(f"{pt(x_mm):.4f} {pt(y_mm):.4f} {pt(w_mm):.4f} {pt(h_mm):.4f} re S")

    def line_mm(self, x1_mm: float, y1_mm: float, x2_mm: float, y2_mm: float) -> None:
        self.cmds.append(f"{pt(x1_mm):.4f} {pt(y1_mm):.4f} m {pt(x2_mm):.4f} {pt(y2_mm):.4f} l S")

    def circle_stroke_mm(self, cx_mm: float, cy_mm: float, r_mm: float) -> None:
        k = 0.5522847498 * r_mm
        cx, cy, r, kk = pt(cx_mm), pt(cy_mm), pt(r_mm), pt(k)
        self.cmds.append(
            f"{cx + r:.4f} {cy:.4f} m "
            f"{cx + r:.4f} {cy + kk:.4f} {cx + kk:.4f} {cy + r:.4f} {cx:.4f} {cy + r:.4f} c "
            f"{cx - kk:.4f} {cy + r:.4f} {cx - r:.4f} {cy + kk:.4f} {cx - r:.4f} {cy:.4f} c "
            f"{cx - r:.4f} {cy - kk:.4f} {cx - kk:.4f} {cy - r:.4f} {cx:.4f} {cy - r:.4f} c "
            f"{cx + kk:.4f} {cy - r:.4f} {cx + r:.4f} {cy - kk:.4f} {cx + r:.4f} {cy:.4f} c S"
        )

    def arrow_mm(self, x1_mm: float, y1_mm: float, x2_mm: float, y2_mm: float, head_mm: float = 2.0) -> None:
        self.line_mm(x1_mm, y1_mm, x2_mm, y2_mm)
        dx = x2_mm - x1_mm
        dy = y2_mm - y1_mm
        length = float(np.hypot(dx, dy))
        if length <= 1e-6:
            return
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        lx = x2_mm - head_mm * ux + 0.55 * head_mm * px
        ly = y2_mm - head_mm * uy + 0.55 * head_mm * py
        rx = x2_mm - head_mm * ux - 0.55 * head_mm * px
        ry = y2_mm - head_mm * uy - 0.55 * head_mm * py
        self.line_mm(x2_mm, y2_mm, lx, ly)
        self.line_mm(x2_mm, y2_mm, rx, ry)

    def draw_aruco_mm(self, marker_id: int, cx_mm: float, cy_mm: float, size_mm: float) -> None:
        bits = cv2.aruco.generateImageMarker(ARUCO_DICT, marker_id, 6)
        x0 = cx_mm - size_mm / 2.0
        y0 = cy_mm - size_mm / 2.0
        cell = size_mm / 6.0
        # Emit ONE compound black path (outer CW square + merged white hole loops) filled with `f*`.
        # Because white cells share no individual edges and no black underlies them, viewers render zero hairlines.
        self.set_fill_gray(0.0)
        self.cmds.append(f"{pt(x0):.4f} {pt(y0):.4f} m")
        self.cmds.append(f"{pt(x0):.4f} {pt(y0 + size_mm):.4f} l")
        self.cmds.append(f"{pt(x0 + size_mm):.4f} {pt(y0 + size_mm):.4f} l")
        self.cmds.append(f"{pt(x0 + size_mm):.4f} {pt(y0):.4f} l")
        self.cmds.append("h")
        for loop in _trace_white_cell_loops(bits):
            gx0, gy0 = loop[0]
            self.cmds.append(f"{pt(x0 + gx0 * cell):.4f} {pt(y0 + gy0 * cell):.4f} m")
            for gx, gy in loop[1:]:
                self.cmds.append(f"{pt(x0 + gx * cell):.4f} {pt(y0 + gy * cell):.4f} l")
            self.cmds.append("h")
        self.cmds.append("f*")

    def text_strip_mm(
        self,
        text: str,
        x_mm: float,
        y_mm: float,
        font_pt: float,
        *,
        bold: bool = False,
        gray: int = 20,
        align: str = "left",
        dpi: int = 300,
    ) -> None:
        font_path = find_font(bold=bold)
        px_per_pt = dpi / 72.0
        font_px = max(12, int(round(font_pt * px_per_pt)))
        font = ImageFont.truetype(font_path, font_px)
        dummy = Image.new("L", (8, 8), 255)
        draw = ImageDraw.Draw(dummy)
        bbox = draw.textbbox((0, 0), text, font=font)
        pad_x = max(4, int(round(0.12 * font_px)))
        pad_y = max(3, int(round(0.15 * font_px)))
        w_px = max(4, (bbox[2] - bbox[0]) + 2 * pad_x)
        h_px = max(4, (bbox[3] - bbox[1]) + 2 * pad_y)
        img = Image.new("L", (w_px, h_px), 255)
        draw = ImageDraw.Draw(img)
        draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, fill=gray, font=font)

        w_mm = w_px / px_per_pt / PT_PER_MM
        h_mm = h_px / px_per_pt / PT_PER_MM
        if align == "center":
            draw_x = x_mm - w_mm / 2.0
        elif align == "right":
            draw_x = x_mm - w_mm
        else:
            draw_x = x_mm
        draw_y = y_mm - h_mm / 2.0

        name = f"Im{len(self.images) + 1}"
        compressed = zlib.compress(img.tobytes(), level=9)
        self.images.append((name, w_px, h_px, compressed))
        self.cmds.append(
            f"q {pt(w_mm):.4f} 0 0 {pt(h_mm):.4f} {pt(draw_x):.4f} {pt(draw_y):.4f} cm /{name} Do Q"
        )


def draw_ruler_h(c: PdfCanvas, x0_mm: float, y_mm: float, length_mm: float = 100.0) -> None:
    c.set_dash_mm(None)
    c.set_stroke_gray(0.1)
    c.set_line_width_mm(0.32)
    c.line_mm(x0_mm, y_mm, x0_mm + length_mm, y_mm)
    for mm in range(0, int(length_mm) + 1, 5):
        tick_h = 3.5 if mm % 10 == 0 else 2.0
        c.line_mm(x0_mm + mm, y_mm, x0_mm + mm, y_mm + tick_h)


def draw_ruler_v(c: PdfCanvas, x_mm: float, y0_mm: float, length_mm: float = 100.0, tick_dir: int = 1) -> None:
    c.set_dash_mm(None)
    c.set_stroke_gray(0.1)
    c.set_line_width_mm(0.32)
    c.line_mm(x_mm, y0_mm, x_mm, y0_mm + length_mm)
    for mm in range(0, int(length_mm) + 1, 5):
        tick_w = (3.5 if mm % 10 == 0 else 2.0) * tick_dir
        c.line_mm(x_mm, y0_mm + mm, x_mm + tick_w, y0_mm + mm)


def build_page1() -> PdfCanvas:
    c = PdfCanvas()
    ox, oy = V2_ORIGIN_X_MM, V2_ORIGIN_Y_MM

    # Header (>= 15 mm from top edge: top <= 282 mm)
    c.text_strip_mm("SO-101 / 01 · V2 优化版", 15.0, 278.5, 8.5, bold=True, gray=45)
    c.text_strip_mm("A4 / 100% 实际大小 / 关闭适应纸张", 195.0, 278.5, 8.5, bold=True, gray=45, align="right")
    c.text_strip_mm("桌面定位板（V2）", 15.0, 271.5, 13.5, bold=True, gray=10)
    c.text_strip_mm("沿虚线裁下 180 × 204 mm 整板，勿剪开 6 个码", 195.0, 271.5, 8.5, gray=55, align="right")

    # Outer dashed cut box: 180 x 204 mm -> [15..195] x [60..264]
    c.set_stroke_gray(0.45)
    c.set_line_width_mm(0.30)
    c.set_dash_mm(2.2, 1.8)
    c.rect_stroke_mm(ox - V2_BOARD_W_MM / 2.0, oy - V2_BOARD_H_MM / 2.0, V2_BOARD_W_MM, V2_BOARD_H_MM)
    c.set_dash_mm(None)

    # 6 ArUco markers (28 x 28 mm, centers at +-72, +-84 mm -> 4 mm quiet zone to dashed box)
    for tag_id in range(40, 46):
        col = (tag_id - 40) % 3 - 1
        row_sign = 1.0 if tag_id < 43 else -1.0
        tx = ox + col * V2_TAG_DX_MM
        ty = oy + row_sign * V2_TAG_DY_MM
        c.draw_aruco_mm(tag_id, tx, ty, V2_TAG_SIZE_MM)
        label_y = ty - V2_TAG_SIZE_MM / 2.0 - 3.6 if tag_id < 43 else ty + V2_TAG_SIZE_MM / 2.0 + 3.6
        c.text_strip_mm(f"ID {tag_id}", tx, label_y, 7.5, gray=45, align="center")

    # Subtle alignment ticks on interior (keep >= 8 mm away from crosses)
    c.set_stroke_gray(0.75)
    c.set_line_width_mm(0.22)
    for gx in (-45.0, 0.0, 45.0):
        c.line_mm(ox + gx, oy + 53.0, ox + gx, oy + 59.0)
        c.line_mm(ox + gx, oy - 59.0, ox + gx, oy - 53.0)
    for gy in (-40.0, 0.0, 40.0):
        c.line_mm(ox - 61.0, oy + gy, ox - 55.0, oy + gy)
        c.line_mm(ox + 55.0, oy + gy, ox + 61.0, oy + gy)

    # 9 reference crosshairs (#1..#9) at x in {-45, 0, +45}, y in {+40, 0, -40}
    c.set_stroke_gray(0.15)
    c.set_line_width_mm(0.35)
    for n in range(9):
        cx = ox + (n % 3 - 1) * 45.0
        cy = oy + (1 - n // 3) * 40.0
        c.line_mm(cx - 4.0, cy, cx + 4.0, cy)
        c.line_mm(cx, cy - 4.0, cx, cy + 4.0)
        if n == 4:
            c.circle_stroke_mm(cx, cy, 4.8)
            c.text_strip_mm("5 (0,0)", cx + 6.0, cy + 5.0, 7.5, bold=True, gray=25)
        else:
            c.text_strip_mm(str(n + 1), cx + 5.8, cy + 4.8, 7.5, gray=50)

    # Axis arrows & board metadata inside open gaps between tags
    c.set_stroke_gray(0.2)
    c.set_line_width_mm(0.35)
    c.arrow_mm(ox - 36.0, oy + 77.0, ox - 36.0, oy + 90.0, head_mm=2.2)
    c.text_strip_mm("上边 +Y", ox - 36.0, oy + 93.8, 7.5, bold=True, gray=35, align="center")
    c.arrow_mm(ox + 28.0, oy - 84.0, ox + 43.0, oy - 84.0, head_mm=2.2)
    c.text_strip_mm("+X", ox + 47.0, oy - 84.0, 7.5, bold=True, gray=35)
    c.text_strip_mm("SO-101 V2", ox - 36.0, oy - 82.0, 8.0, bold=True, gray=30, align="center")
    c.text_strip_mm("180 × 204 mm", ox - 36.0, oy - 87.5, 7.0, gray=55, align="center")

    # Vertical 100 mm verification ruler along inside-left strip (x = -82 mm, y in [-50, +50])
    vx = ox - 82.0
    draw_ruler_v(c, vx, oy - 50.0, 100.0, tick_dir=1)
    c.text_strip_mm("100", vx + 5.2, oy + 50.0, 6.8, bold=True, gray=35)
    c.text_strip_mm("竖尺", vx + 5.2, oy + 45.2, 6.2, gray=55)
    c.text_strip_mm("0", vx + 5.2, oy - 50.0, 6.8, bold=True, gray=35)

    # Horizontal 100 mm verification ruler below dashed box (y = 43.5 mm)
    c.text_strip_mm("打印后用尺实测横、竖两条标尺，均应为 100.0 mm（若非 100 mm 请传入 --ruler-mm / --board-height-mm）",
                    105.0, 52.8, 7.5, gray=40, align="center")
    draw_ruler_h(c, 55.0, 43.5, 100.0)
    c.text_strip_mm("0", 51.5, 44.5, 8.0, bold=True, gray=30, align="right")
    c.text_strip_mm("100 mm", 158.5, 44.5, 8.0, bold=True, gray=30)

    # Footer notes (>= 15 mm from bottom edge)
    c.text_strip_mm("使用说明：固定平铺在桌面，先拍空板保存平面标定；十字间距 45 mm (X) × 40 mm (Y)，5 号为原点。",
                    15.0, 29.5, 7.8, gray=35)
    c.text_strip_mm("DICT_4X4_50 · ID 40–45 · 码边长 28 mm · 码中心距 144 × 168 mm · 外框 180 × 204 mm",
                    15.0, 21.0, 7.2, gray=60)
    c.text_strip_mm("01 / 04", 195.0, 21.0, 7.5, bold=True, gray=45, align="right")
    return c


def build_page2() -> PdfCanvas:
    c = PdfCanvas()
    cols, rows = V2_CHARUCO_COLS, V2_CHARUCO_ROWS
    sq = V2_CHARUCO_SQ_MM
    mk = V2_CHARUCO_MK_MM
    x0, y0 = V2_CHARUCO_X0_MM, V2_CHARUCO_Y0_MM
    bw, bh = cols * sq, rows * sq  # 168 x 216 mm

    # Header (>= 15 mm from top edge, leaving generous room above board for clipboard clip)
    c.text_strip_mm("SO-101 / 02 · V2 优化版（7 × 9 ChArUco）", 15.0, 278.5, 8.5, bold=True, gray=45)
    c.text_strip_mm("100% 原大打印 · 贴平在硬板上", 195.0, 278.5, 8.5, bold=True, gray=45, align="right")
    c.text_strip_mm("镜头标定板（V2）", 15.0, 271.5, 13.5, bold=True, gray=10)
    c.text_strip_mm("夹子请夹在上方白边区，勿压黑格", 195.0, 271.5, 8.5, gray=55, align="right")

    # Chessboard squares and markers matching cv2.aruco.CharucoBoard((7, 9), 24, 17, dict)
    # Row 0 is top row in OpenCV; (col + row) % 2 == 0 is black square, else white square with marker.
    marker_id = 0
    for row in range(rows):
        for col in range(cols):
            sx = x0 + col * sq
            sy = y0 + (rows - 1 - row) * sq
            if (col + row) % 2 == 0:
                c.set_fill_gray(0.0)
                c.rect_fill_mm(sx, sy, sq, sq)
            else:
                c.draw_aruco_mm(marker_id, sx + sq / 2.0, sy + sq / 2.0, mk)
                marker_id += 1

    # Thin outer border around 168 x 216 mm grid for visual crispness
    c.set_stroke_gray(0.75)
    c.set_line_width_mm(0.20)
    c.rect_stroke_mm(x0, y0, bw, bh)

    # Vertical 100 mm verification ruler in right margin (x = 189.5 mm, y in [100..200])
    vx = x0 + bw + 5.5  # 189.5 mm
    draw_ruler_v(c, vx, 100.0, 100.0, tick_dir=1)
    c.text_strip_mm("100", vx + 0.5, 204.2, 6.8, bold=True, gray=35)
    c.text_strip_mm("mm", vx + 0.5, 200.5, 6.0, gray=55)
    c.text_strip_mm("0", vx + 1.5, 95.8, 6.8, bold=True, gray=35)

    # Horizontal 100 mm verification ruler below board (y = 30.0 mm)
    draw_ruler_h(c, x0 + (bw - 100.0) / 2.0, 30.0, 100.0)
    c.text_strip_mm("0", x0 + (bw - 100.0) / 2.0 - 3.0, 31.0, 7.5, bold=True, gray=30, align="right")
    c.text_strip_mm("100 mm", x0 + (bw + 100.0) / 2.0 + 3.0, 31.0, 7.5, bold=True, gray=30)

    # Footer
    c.text_strip_mm("DICT_4X4_50 · ID 00–30 · 棋格 24 mm · 码 17 mm · 棋盘 168 × 216 mm · 保持相机分辨率与对焦不变多角度采帧",
                    15.0, 20.5, 7.2, gray=55)
    c.text_strip_mm("02 / 04", 195.0, 20.5, 7.5, bold=True, gray=45, align="right")
    return c


def build_page3() -> PdfCanvas:
    c = PdfCanvas()

    # Header (>= 15 mm from top edge)
    c.text_strip_mm("SO-101 / 03 · 机械臂舵机专用标定贴纸", 15.0, 278.5, 8.5, bold=True, gray=45)
    c.text_strip_mm("A4 / 100% 实际大小 / 关闭适应纸张", 195.0, 278.5, 8.5, bold=True, gray=45, align="right")
    c.text_strip_mm("机械臂舵机贴纸（V2）", 15.0, 271.5, 13.5, bold=True, gray=10)
    c.text_strip_mm("黑色 STS3215 舵机顶面宽 24.7 mm · 优先用 18 mm 码（含白边 = 24 mm）", 195.0, 271.5, 8.0, gray=50, align="right")

    rows_spec = [
        (224.0, 18.0, 3.0, "推荐档 · 18 mm 码（+3.0 mm 白边 = 24 × 24 mm 裁切框，完美匹配黑色舵机顶面）",
         [(46, "ID 46 (主用)"), (46, "ID 46 (备用)"), (47, "ID 47"), (48, "ID 48")]),
        (166.0, 16.0, 3.0, "紧凑档 · 16 mm 码（+3.0 mm 白边 = 22 × 22 mm 裁切框，留更多边缘余量）",
         [(46, "ID 46 (16mm)"), (46, "ID 46 (备用)"), (47, "ID 47 (16mm)"), (48, "ID 48 (16mm)")]),
        (108.0, 20.0, 2.5, "大号档 · 20 mm 码（+2.5 mm 白边 = 25 × 25 mm 裁切框，识别距离更远）",
         [(46, "ID 46 (20mm)"), (46, "ID 46 (备用)"), (47, "ID 47 (20mm)"), (48, "ID 48 (20mm)")]),
    ]
    xs = [48.0, 86.0, 124.0, 162.0]

    for y_center, tag_mm, quiet_mm, row_title, items in rows_spec:
        box_mm = tag_mm + 2.0 * quiet_mm
        half_box = box_mm / 2.0
        c.text_strip_mm(row_title, 22.0, y_center + half_box + 10.5, 8.2, bold=True, gray=25)
        for x_center, (tag_id, label) in zip(xs, items):
            # Clean white quiet-zone box bordered by dashed cut rectangle
            c.set_stroke_gray(0.55)
            c.set_line_width_mm(0.25)
            c.set_dash_mm(1.8, 1.4)
            c.rect_stroke_mm(x_center - half_box, y_center - half_box, box_mm, box_mm)
            c.set_dash_mm(None)

            # Orientation chevron strictly outside top of dashed cut box (keeps quiet zone 100% pure white)
            tip_y = y_center + half_box + 3.0
            base_y = y_center + half_box + 1.2
            c.set_stroke_gray(0.35)
            c.set_line_width_mm(0.28)
            c.line_mm(x_center - 1.5, base_y, x_center, tip_y)
            c.line_mm(x_center, tip_y, x_center + 1.5, base_y)

            c.draw_aruco_mm(tag_id, x_center, y_center, tag_mm)
            c.text_strip_mm(label, x_center, y_center - half_box - 4.2, 7.2, gray=40, align="center")

    # Horizontal 100 mm verification ruler
    c.text_strip_mm("打印后实测下方标尺应为 100.0 mm（沿虚线裁切并完整保留白色静音边，否则黑色舵机壳会吞掉黑框）",
                    105.0, 61.5, 7.5, gray=40, align="center")
    draw_ruler_h(c, 55.0, 52.0, 100.0)
    c.text_strip_mm("0", 51.5, 53.0, 8.0, bold=True, gray=30, align="right")
    c.text_strip_mm("100 mm", 158.5, 53.0, 8.0, bold=True, gray=30)

    # Footer notes (>= 15 mm from bottom edge)
    c.text_strip_mm("贴装建议：沿虚线完整保留白边裁下，贴在最前端控制夹爪开合的黑色舵机平顶面上（勿贴在活动指上）。",
                    15.0, 36.0, 7.6, gray=35)
    c.text_strip_mm("推荐主标用 18 mm ID 46（小尖角朝夹爪前方），47 / 48 作备用或多面贴装，避免与桌面 40–45 冲突。",
                    15.0, 29.0, 7.6, gray=35)
    c.text_strip_mm("DICT_4X4_50 · ID 46–48 · 尺寸 16 / 18 / 20 mm · 适配黑色 STS3215 舵机",
                    15.0, 20.5, 7.2, gray=60)
    c.text_strip_mm("03 / 04", 195.0, 20.5, 7.5, bold=True, gray=45, align="right")
    return c


def build_page4() -> PdfCanvas:
    """Wrist ChArUco board, 90 x 70 mm active area and 10 mm clean margins."""
    c = PdfCanvas()
    c.text_strip_mm("SO-101 / 04 · ChArUco", 15, 278.5, 8.5, bold=True, gray=45)
    c.text_strip_mm("A4 / 100% 实际大小 / 关闭适应纸张", 195, 278.5, 8.5, bold=True, gray=45, align="right")
    c.text_strip_mm("腕部相机近距离标定板", 15, 271.5, 13.5, bold=True)
    c.text_strip_mm("沿虚线裁下 110 × 90 mm 整板，四周各留 10 mm 白边", 195, 271.5, 8.5, gray=55, align="right")
    c.set_stroke_gray(0.55)
    c.set_line_width_mm(0.22)
    c.set_dash_mm(1.8, 1.4)
    c.rect_stroke_mm(50, 156, 110, 90)
    c.set_dash_mm(None)
    # OpenCV orders IDs from the top left in row-major order.
    for r in range(7):
        for col in range(9):
            x, y = 60 + 10 * col, 226 - 10 * r
            if (r + col) % 2:
                c.draw_aruco_mm((9 * r + col) // 2, x + 5, y + 5, 7)
            else:
                c.set_fill_gray(0)
                c.rect_fill_mm(x, y, 10, 10)

    draw_ruler_h(c, 55, 138)
    c.text_strip_mm("0", 51.5, 139, 8, bold=True, align="right")
    c.text_strip_mm("100 mm", 158.5, 139, 8, bold=True)
    draw_ruler_v(c, 173, 151)
    c.text_strip_mm("0", 179, 151, 8, bold=True)
    c.text_strip_mm("100 mm", 179, 251, 8, bold=True)

    c.set_line_width_mm(0.2)
    c.set_stroke_gray(0.68)
    for y in (119, 91, 36):
        c.line_mm(15, y, 195, y)
    for x, label, value in [(15, "棋盘区域", "90 × 70 mm"), (64, "棋格排列", "9 列 × 7 行"),
                            (111, "棋格边长", "10 mm"), (155, "标记黑框边长", "7 mm")]:
        c.text_strip_mm(label, x, 111, 8.5, gray=65)
        c.text_strip_mm(value, x, 101, 12, bold=True)
    for y, title, detail in [
        (79, "01   核对比例", "用直尺量横、竖两条标尺。两端刻线中心的距离都应为 100 mm。"),
        (64, "02   裁切贴平", "沿虚线裁下整板，贴平在硬质底板上。保留白边，避免反光和翘曲。"),
        (49, "03   采集图像", "相机保持安装状态。移动小板，改变距离和倾角，覆盖画面中心及四周。"),
    ]:
        c.text_strip_mm(title, 15, y, 9, bold=True)
        c.text_strip_mm(detail, 56, y, 9, gray=40)
    c.text_strip_mm("DICT_4X4_50 · ID 00–30 · 48 个内角点 · 与第 2 页共用标记编号，请分开入镜", 15, 20.5, 7.5, gray=55)
    c.text_strip_mm("04 / 04", 195, 20.5, 7.5, bold=True, gray=45, align="right")
    return c


def write_pdf(pages: list[PdfCanvas], out_path: Path) -> None:
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder 1
    pages_id = add_obj(b"")    # placeholder 2
    page_ids: list[int] = []

    for canvas in pages:
        xobj_entries = []
        for name, w_px, h_px, comp in canvas.images:
            header = (
                f"<< /Type /XObject /Subtype /Image /Width {w_px} /Height {h_px} "
                f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
                f"/Length {len(comp)} >>\nstream\n"
            ).encode("ascii")
            img_id = add_obj(header + comp + b"\nendstream")
            xobj_entries.append(f"/{name} {img_id} 0 R")

        stream_bytes = ("\n".join(canvas.cmds) + "\n").encode("ascii")
        comp_stream = zlib.compress(stream_bytes, level=9)
        content_id = add_obj(
            f"<< /Length {len(comp_stream)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + comp_stream
            + b"\nendstream"
        )
        res_dict = "<< /XObject << " + " ".join(xobj_entries) + " >> >>"
        page_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 {A4_W_PT:.4f} {A4_H_PT:.4f}] "
                f"/Resources {res_dict} /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    objects[catalog_id - 1] = (
        f"<< /Type /Catalog /Pages {pages_id} 0 R "
        f"/ViewerPreferences << /PrintScaling /None >> >>"
    ).encode("ascii")

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(obj)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    out_path.write_bytes(bytes(buf))


def _extract_page_streams(pdf_bytes: bytes) -> list[str]:
    streams = []
    for m in re.finditer(rb"<<([^>]*)>>\s*stream\r?\n(.*?)\r?\nendstream", pdf_bytes, flags=re.S):
        dict_bytes, body = m.group(1), m.group(2)
        if b"/Subtype /Image" in dict_bytes:
            continue
        if b"/FlateDecode" in dict_bytes:
            body = zlib.decompress(body)
        streams.append(body.decode("latin1"))
    return streams


def rasterize_vector_page(stream_text: str, px_per_mm: float = 4.0) -> np.ndarray:
    """Rasterize PDF vector `re f`, `m l S`, and compound `m/l/h/f*` commands for verification."""
    w_px = int(round(A4_W_MM * px_per_mm))
    h_px = int(round(A4_H_MM * px_per_mm))
    img = np.full((h_px, w_px), 255, dtype=np.uint8)
    fill_val = 0
    stroke_val = 0
    lw_px = 1
    current_subpaths: list[list[tuple[float, float]]] = []

    def to_px_f(x_pt: float, y_pt: float) -> tuple[float, float]:
        x_mm = x_pt / PT_PER_MM
        y_mm = y_pt / PT_PER_MM
        return x_mm * px_per_mm, (A4_H_MM - y_mm) * px_per_mm

    def to_px(x_pt: float, y_pt: float) -> tuple[int, int]:
        fx, fy = to_px_f(x_pt, y_pt)
        return int(round(fx)), int(round(fy))

    def fill_even_odd(subpaths: list[list[tuple[float, float]]]) -> None:
        all_pts = [p for sp in subpaths for p in sp]
        if not all_pts:
            return
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        bx0 = max(0, int(np.floor(min(xs))))
        bx1 = min(w_px, int(np.ceil(max(xs))) + 1)
        by0 = max(0, int(np.floor(min(ys))))
        by1 = min(h_px, int(np.ceil(max(ys))) + 1)
        if bx1 <= bx0 or by1 <= by0:
            return
        bw = bx1 - bx0
        bh = by1 - by0
        diff = np.zeros((bh, bw + 1), dtype=np.uint8)
        y_centers = np.arange(by0, by1, dtype=np.float64) + 0.5
        for sp in subpaths:
            if len(sp) < 3:
                continue
            n = len(sp)
            for i in range(n):
                x0, y0 = sp[i]
                x1, y1 = sp[(i + 1) % n]
                if y0 == y1:
                    continue
                cross = (y0 <= y_centers) != (y1 <= y_centers)
                rows = np.flatnonzero(cross)
                if len(rows) == 0:
                    continue
                xc = x0 + (y_centers[rows] - y0) * (x1 - x0) / (y1 - y0)
                ix = np.clip(np.floor(xc - 0.5).astype(np.int64) + 1 - bx0, 0, bw)
                np.bitwise_xor.at(diff, (rows, ix), 1)
        mask = (np.cumsum(diff[:, :-1], axis=1) & 1).astype(bool)
        img[by0:by1, bx0:bx1][mask] = fill_val

    for line in stream_text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) == 2 and parts[1] == "g":
            fill_val = int(round(float(parts[0]) * 255))
        elif len(parts) == 2 and parts[1] == "G":
            stroke_val = int(round(float(parts[0]) * 255))
        elif len(parts) == 2 and parts[1] == "w":
            lw_px = max(1, int(round((float(parts[0]) / PT_PER_MM) * px_per_mm)))
        elif len(parts) == 3 and parts[2] == "m":
            current_subpaths.append([to_px_f(float(parts[0]), float(parts[1]))])
        elif len(parts) == 3 and parts[2] == "l":
            if current_subpaths:
                current_subpaths[-1].append(to_px_f(float(parts[0]), float(parts[1])))
        elif parts == ["h"]:
            pass
        elif parts == ["f*"] or parts == ["f"]:
            fill_even_odd(current_subpaths)
            current_subpaths.clear()
        elif len(parts) == 6 and parts[4] == "re" and parts[5] == "f":
            x_pt, y_pt, w_pt, h_pt = map(float, parts[:4])
            x1, y2 = to_px(x_pt, y_pt)
            x2, y1 = to_px(x_pt + w_pt, y_pt + h_pt)
            cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), fill_val, -1)
        elif len(parts) == 6 and parts[2] == "m" and parts[5] == "l":
            pass
        elif len(parts) == 7 and parts[2] == "m" and parts[5] == "l" and parts[6] == "S":
            p1 = to_px(float(parts[0]), float(parts[1]))
            p2 = to_px(float(parts[3]), float(parts[4]))
            cv2.line(img, p1, p2, stroke_val, lw_px)
    return img


def verify_pdf(pdf_path: Path, save_preview_dir: Path | None = None) -> None:
    raw = pdf_path.read_bytes()
    assert b"/PrintScaling /None" in raw, "Missing /PrintScaling /None in PDF catalog"
    mb = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)\s*\]", raw)
    assert mb is not None, "Missing A4 MediaBox"
    w_mm = float(mb.group(1)) / PT_PER_MM
    h_mm = float(mb.group(2)) / PT_PER_MM
    assert abs(w_mm - A4_W_MM) < 0.01 and abs(h_mm - A4_H_MM) < 0.01, f"Bad MediaBox: {w_mm}x{h_mm}"

    streams = _extract_page_streams(raw)
    assert len(streams) == 4, f"Expected 4 content streams, found {len(streams)}"
    assert raw.count(mb.group(0)) == 4, "Expected four equal A4 pages"

    # Verify Page 1 vector ArUco layout
    px_per_mm = 10.0
    p1 = rasterize_vector_page(streams[0], px_per_mm=px_per_mm)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(ARUCO_DICT, params)
    corners, ids, _ = det.detectMarkers(p1)
    got_ids = sorted(int(k) for k in ids.ravel()) if ids is not None else []
    assert got_ids == [40, 41, 42, 43, 44, 45], f"Page 1 expected 40-45, got {got_ids}"

    half = V2_TAG_SIZE_MM / 2.0
    tag_nom = {
        i: np.array([[-half, half], [half, half], [half, -half], [-half, -half]])
        + [V2_TAG_DX_MM * ((i - 40) % 3 - 1), V2_TAG_DY_MM if i < 43 else -V2_TAG_DY_MM]
        for i in range(40, 46)
    }
    uv = np.vstack([c[0] for _, c in sorted(zip(ids.ravel(), corners))])
    xy = np.vstack([tag_nom[k] for k in range(40, 46)])
    H, _ = cv2.findHomography(uv, xy, 0)
    proj = np.column_stack([uv, np.ones(len(uv))]) @ H.T
    proj = proj[:, :2] / proj[:, 2:]
    rms_p1 = float(np.sqrt(np.mean(np.sum((proj - xy) ** 2, axis=1))))
    assert rms_p1 < 0.05, f"Page 1 vector homography RMS too high: {rms_p1:.4f} mm"

    # Verify Page 2 vector ChArUco layout
    p2 = rasterize_vector_page(streams[1], px_per_mm=px_per_mm)
    board = cv2.aruco.CharucoBoard((V2_CHARUCO_COLS, V2_CHARUCO_ROWS), V2_CHARUCO_SQ_MM, V2_CHARUCO_MK_MM, ARUCO_DICT)
    cdet = cv2.aruco.CharucoDetector(board)
    cc, cids, _, mids = cdet.detectBoard(p2)
    got_mids = sorted(int(k) for k in mids.ravel()) if mids is not None else []
    got_cids = sorted(int(k) for k in cids.ravel()) if cids is not None else []
    assert got_mids == list(range(31)), f"Page 2 expected 31 markers, got {len(got_mids)}"
    assert got_cids == list(range(48)), f"Page 2 expected 48 corners, got {len(got_cids)}"

    obj = board.getChessboardCorners()[cids.ravel(), :2]
    img_pts = cc.reshape(-1, 2)
    H2, _ = cv2.findHomography(img_pts, obj, 0)
    proj2 = np.column_stack([img_pts, np.ones(len(img_pts))]) @ H2.T
    proj2 = proj2[:, :2] / proj2[:, 2:]
    rms_p2 = float(np.sqrt(np.mean(np.sum((proj2 - obj) ** 2, axis=1))))
    assert rms_p2 < 0.05, f"Page 2 ChArUco homography RMS too high: {rms_p2:.4f} mm"

    # Verify Page 3 vector STS3215 black-servo stickers (12 stickers across 3 sizes)
    p3 = rasterize_vector_page(streams[2], px_per_mm=px_per_mm)
    c3, ids3, _ = det.detectMarkers(p3)
    got3 = [] if ids3 is None else [int(k) for k in ids3.ravel()]
    assert len(got3) == 12, f"Page 3 expected 12 stickers, got {len(got3)}"
    id_counts = {k: got3.count(k) for k in (46, 47, 48)}
    assert id_counts == {46: 6, 47: 3, 48: 3}, f"Page 3 unexpected ID counts: {id_counts}"
    sizes_mm = []
    for mc in c3:
        pts = mc[0]
        side_mm = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).mean() / px_per_mm)
        sizes_mm.append(side_mm)
    size_counts = {
        target: sum(abs(s - target) <= 0.15 for s in sizes_mm)
        for target in (16.0, 18.0, 20.0)
    }
    assert size_counts == {16.0: 4, 18.0: 4, 20.0: 4}, f"Page 3 unexpected sticker sizes: {sizes_mm}"

    p4 = rasterize_vector_page(streams[3], px_per_mm=px_per_mm)
    wrist = cv2.aruco.CharucoBoard((9, 7), 10, 7, ARUCO_DICT)
    wc, wi, wm, wmi = cv2.aruco.CharucoDetector(wrist).detectBoard(p4)
    assert wmi is not None and sorted(wmi.ravel()) == list(range(31)), "Page 4 marker IDs"
    assert wi is not None and sorted(wi.ravel()) == list(range(48)), "Page 4 corner IDs"
    # Compare in physical page coordinates without fitting away scale or aspect errors.
    expected = wrist.getChessboardCorners()[wi.ravel(), :2] + [60, 61]
    error_mm = np.linalg.norm(wc.reshape(-1, 2) / px_per_mm - expected, axis=1)
    assert error_mm.max() < 0.15, f"Page 4 corner error {error_mm.max()} mm"
    for marker in wm:
        sides = np.linalg.norm(np.roll(marker[0], -1, axis=0) - marker[0], axis=1)
        assert np.all(abs(sides / px_per_mm - 7) < 0.2), "Page 4 marker size"

    if save_preview_dir is not None:
        save_preview_dir.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".png", p1)[1].tofile(str(save_preview_dir / "v2_page1_vector_raster.png"))
        cv2.imencode(".png", p2)[1].tofile(str(save_preview_dir / "v2_page2_vector_raster.png"))
        cv2.imencode(".png", p3)[1].tofile(str(save_preview_dir / "v2_page3_vector_raster.png"))
        cv2.imencode(".png", p4)[1].tofile(str(save_preview_dir / "v2_page4_vector_raster.png"))

    print(
        f"VERIFIED {pdf_path.name}: A4={w_mm:.2f}x{h_mm:.2f} mm, PrintScaling=None | "
        f"Page1=6/6 tags RMS={rms_p1:.4f} mm | Page2=31/31 markers, 48/48 corners RMS={rms_p2:.4f} mm | "
        f"Page3=12/12 stickers ({id_counts}, sizes 16/18/20mm x4) | "
        f"Page4=31/31 markers, 48/48 corners, 9x7 squares, 10/7 mm"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "SO101-A4-v2.pdf",
        help="Output PDF path",
    )
    parser.add_argument("--verify", action="store_true", help="Only verify existing PDF")
    parser.add_argument("--save-raster", type=Path, help="Optional directory to save verification raster PNGs")
    args = parser.parse_args()

    if not args.verify:
        write_pdf([build_page1(), build_page2(), build_page3(), build_page4()], args.out)
        print(f"Generated {args.out}")
    verify_pdf(args.out, save_preview_dir=args.save_raster)


if __name__ == "__main__":
    main()
