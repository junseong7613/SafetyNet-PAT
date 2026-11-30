"""
Publication-Grade 300 DPI Scientific Figure Renderer (src/journal_plots.py).
Pure Pillow + NumPy 2x-supersampled vector-crisp chart engine using system TrueType fonts
(zero network/matplotlib dependency, guaranteed 300 DPI PNG metadata & colorblind-safe palette).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Okabe-Ito / Nature-style colorblind-safe palette (RGB)
PALETTE = {
    "blue": (0, 114, 178),
    "vermilion": (213, 94, 0),
    "teal": (0, 158, 115),
    "purple": (204, 121, 167),
    "amber": (230, 159, 0),
    "sky": (86, 180, 233),
    "navy": (26, 54, 93),
    "slate": (95, 107, 122),
    "dark": (30, 35, 42),
    "grid": (224, 228, 234),
    "bg_panel": (250, 251, 253),
    "red": (196, 48, 43),
}

_FONT_REG = Path(r"C:\Windows\Fonts\arial.ttf")
_FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")
_FONT_ITAL = Path(r"C:\Windows\Fonts\ariali.ttf")


def get_font(size: int, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
    path = _FONT_BOLD if bold else (_FONT_ITAL if italic else _FONT_REG)
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _nice_ticks(vmin: float, vmax: float, n_ticks: int = 5) -> List[float]:
    if vmax <= vmin:
        return [vmin]
    span = vmax - vmin
    raw_step = span / max(1, n_ticks - 1)
    mag = 10.0 ** math.floor(math.log10(max(raw_step, 1e-9)))
    norm = raw_step / mag
    if norm <= 1.2:
        step = 1.0 * mag
    elif norm <= 2.2:
        step = 2.0 * mag
    elif norm <= 2.8:
        step = 2.5 * mag
    elif norm <= 5.5:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = math.ceil((vmin - 1e-9) / step) * step
    ticks = []
    cur = start
    while cur <= vmax + 1e-9:
        ticks.append(round(cur, 8))
        cur += step
    if not ticks:
        ticks = [vmin, vmax]
    return ticks


def _fmt_num(val: float, fmt: str = "") -> str:
    if fmt:
        return fmt.format(val)
    if abs(val) < 1e-9:
        return "0"
    if abs(val - round(val)) < 1e-6 and abs(val) < 1e5:
        return f"{int(round(val))}"
    if abs(val) >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


class Canvas300:
    """2x-supersampled RGBA canvas that saves crisp 300 DPI PNGs."""

    def __init__(self, width_px: int, height_px: int, bg: Tuple[int, int, int] = (255, 255, 255)) -> None:
        self.w = int(width_px)
        self.h = int(height_px)
        self.ss = 2  # 2x supersampling for ultra-crisp lines & text
        self.img = Image.new("RGBA", (self.w * self.ss, self.h * self.ss), (*bg, 255))
        self.draw = ImageDraw.Draw(self.img, "RGBA")

    def f(self, pt: int, bold: bool = False, italic: bool = False) -> ImageFont.FreeTypeFont:
        return get_font(int(round(pt * self.ss)), bold=bold, italic=italic)

    def _s(self, v: float) -> float:
        return v * self.ss

    def text(
        self,
        xy: Tuple[float, float],
        s: str,
        size: int = 26,
        color: Tuple[int, int, int] = PALETTE["dark"],
        bold: bool = False,
        italic: bool = False,
        anchor: str = "la",
    ) -> None:
        font = self.f(size, bold, italic)
        if "\n" not in s:
            self.draw.text((self._s(xy[0]), self._s(xy[1])), s, fill=(*color, 255), font=font, anchor=anchor)
            return
        lines = s.split("\n")
        line_h = size * 1.25
        n = len(lines)
        for i, ln in enumerate(lines):
            if anchor.endswith("b"):
                dy = -(n - 1 - i) * line_h
            elif anchor.endswith("m"):
                dy = (i - (n - 1) / 2.0) * line_h
            else:
                dy = i * line_h
            self.draw.text((self._s(xy[0]), self._s(xy[1] + dy)), ln, fill=(*color, 255), font=font, anchor=anchor)

    def text_rotated(
        self,
        xy: Tuple[float, float],
        s: str,
        size: int = 26,
        color: Tuple[int, int, int] = PALETTE["dark"],
        bold: bool = False,
        angle: float = 90.0,
    ) -> None:
        font = self.f(size, bold=bold)
        bbox = self.draw.textbbox((0, 0), s, font=font)
        tw, th = bbox[2] - bbox[0] + 16, bbox[3] - bbox[1] + 16
        txt_im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        td = ImageDraw.Draw(txt_im, "RGBA")
        td.text((8 - bbox[0], 8 - bbox[1]), s, fill=(*color, 255), font=font)
        rot = txt_im.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        px = int(round(self._s(xy[0]) - rot.width / 2))
        py = int(round(self._s(xy[1]) - rot.height / 2))
        self.img.alpha_composite(rot, (px, py))

    def rect(
        self,
        box: Tuple[float, float, float, float],
        fill: Optional[Tuple[int, ...]] = None,
        outline: Optional[Tuple[int, ...]] = None,
        width: float = 1.5,
    ) -> None:
        sbox = (self._s(box[0]), self._s(box[1]), self._s(box[2]), self._s(box[3]))
        fl = None if fill is None else (fill if len(fill) == 4 else (*fill, 255))
        ol = None if outline is None else (outline if len(outline) == 4 else (*outline, 255))
        w_px = max(1, int(round(width * self.ss)))
        if fl is not None and fl[3] < 255:
            overlay = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay, "RGBA")
            od.rectangle(sbox, fill=fl, outline=ol, width=w_px)
            self.img.alpha_composite(overlay)
            self.draw = ImageDraw.Draw(self.img, "RGBA")
        else:
            self.draw.rectangle(sbox, fill=fl, outline=ol, width=w_px)

    def line(
        self,
        pts: Sequence[Tuple[float, float]],
        color: Tuple[int, ...],
        width: float = 3.0,
        dashed: bool = False,
        dash_len: float = 12.0,
    ) -> None:
        col = color if len(color) == 4 else (*color, 255)
        w = max(1, int(round(width * self.ss)))
        if not dashed:
            spts = [(self._s(x), self._s(y)) for x, y in pts]
            if len(spts) >= 2:
                self.draw.line(spts, fill=col, width=w, joint="curve")
            return
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            dist = math.hypot(x1 - x0, y1 - y0)
            if dist < 1e-6:
                continue
            n_seg = max(1, int(dist / dash_len))
            for k in range(0, n_seg, 2):
                t0 = k / float(n_seg)
                t1 = min(1.0, (k + 1) / float(n_seg))
                sx0, sy0 = self._s(x0 + (x1 - x0) * t0), self._s(y0 + (y1 - y0) * t0)
                sx1, sy1 = self._s(x0 + (x1 - x0) * t1), self._s(y0 + (y1 - y0) * t1)
                self.draw.line([(sx0, sy0), (sx1, sy1)], fill=col, width=w)

    def polygon(self, pts: Sequence[Tuple[float, float]], fill: Tuple[int, int, int, int]) -> None:
        if len(pts) < 3:
            return
        spts = [(self._s(x), self._s(y)) for x, y in pts]
        if len(fill) == 4 and fill[3] < 255:
            overlay = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay, "RGBA")
            od.polygon(spts, fill=fill)
            self.img.alpha_composite(overlay)
            self.draw = ImageDraw.Draw(self.img, "RGBA")
        else:
            self.draw.polygon(spts, fill=fill)

    def marker(
        self,
        xy: Tuple[float, float],
        color: Tuple[int, int, int],
        radius: float = 7.0,
        shape: str = "o",
        edge: Tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        cx, cy = self._s(xy[0]), self._s(xy[1])
        r = self._s(radius)
        w = max(1, int(round(1.8 * self.ss)))
        if shape == "o":
            self.draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*color, 255), outline=(*edge, 255), width=w)
        elif shape == "s":
            self.draw.rectangle((cx - r, cy - r, cx + r, cy + r), fill=(*color, 255), outline=(*edge, 255), width=w)
        elif shape == "^":
            pts = [(cx, cy - r * 1.2), (cx - r * 1.1, cy + r * 0.9), (cx + r * 1.1, cy + r * 0.9)]
            self.draw.polygon(pts, fill=(*color, 255), outline=(*edge, 255))
        elif shape == "D":
            pts = [(cx, cy - r * 1.15), (cx + r * 1.15, cy), (cx, cy + r * 1.15), (cx - r * 1.15, cy)]
            self.draw.polygon(pts, fill=(*color, 255), outline=(*edge, 255))

    def save(self, out_path: Path | str, dpi: int = 300) -> Path:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        final = self.img.convert("RGB").resize((self.w, self.h), resample=Image.Resampling.LANCZOS)
        final.save(str(out_p), format="PNG", dpi=(dpi, dpi))
        return out_p


class Axes:
    """Clean scientific subplot coordinate transformer inside a Canvas300."""

    def __init__(
        self,
        canvas: Canvas300,
        box: Tuple[float, float, float, float],  # (x0, y0, x1, y1) plot area
        xlim: Tuple[float, float],
        ylim: Tuple[float, float],
        title: str = "",
        xlabel: str = "",
        ylabel: str = "",
        xticks: Optional[Sequence[float]] = None,
        xticklabels: Optional[Sequence[str]] = None,
        yticks: Optional[Sequence[float]] = None,
        yfmt: str = "",
        xfmt: str = "",
        panel_tag: str = "",
    ) -> None:
        self.c = canvas
        self.x0, self.y0, self.x1, self.y1 = box
        self.xmin, self.xmax = float(xlim[0]), float(xlim[1])
        self.ymin, self.ymax = float(ylim[0]), float(ylim[1])

        # Subtle background & grid
        self.c.rect((self.x0, self.y0, self.x1, self.y1), fill=PALETTE["bg_panel"])

        yt = list(yticks) if yticks is not None else _nice_ticks(self.ymin, self.ymax, n_ticks=5)
        for v in yt:
            if v < self.ymin - 1e-6 or v > self.ymax + 1e-6:
                continue
            py = self.py(v)
            self.c.line([(self.x0, py), (self.x1, py)], PALETTE["grid"], width=1.4)
            self.c.line([(self.x0 - 7, py), (self.x0, py)], PALETTE["dark"], width=1.8)
            self.c.text((self.x0 - 14, py), _fmt_num(v, yfmt), size=22, color=PALETTE["dark"], anchor="rm")

        xt = list(xticks) if xticks is not None else _nice_ticks(self.xmin, self.xmax, n_ticks=5)
        for i, v in enumerate(xt):
            if v < self.xmin - 1e-6 or v > self.xmax + 1e-6:
                continue
            px = self.px(v)
            self.c.line([(px, self.y0), (px, self.y1)], PALETTE["grid"], width=1.2)
            self.c.line([(px, self.y1), (px, self.y1 + 7)], PALETTE["dark"], width=1.8)
            lbl = xticklabels[i] if (xticklabels is not None and i < len(xticklabels)) else _fmt_num(v, xfmt)
            self.c.text((px, self.y1 + 14), lbl, size=22, color=PALETTE["dark"], anchor="ma")

        # Left and bottom spines (publication style)
        self.c.line([(self.x0, self.y0), (self.x0, self.y1), (self.x1, self.y1)], PALETTE["dark"], width=2.4)

        if title:
            self.c.text(((self.x0 + self.x1) / 2, self.y0 - 20), title, size=27, bold=True, color=PALETTE["dark"], anchor="mb")
        if panel_tag:
            self.c.text((self.x0 - 65, self.y0 - 24), panel_tag, size=34, bold=True, color=PALETTE["navy"], anchor="lb")
        if xlabel:
            self.c.text(((self.x0 + self.x1) / 2, self.y1 + 58), xlabel, size=24, bold=True, color=PALETTE["dark"], anchor="ma")
        if ylabel:
            self.c.text_rotated((self.x0 - 84, (self.y0 + self.y1) / 2), ylabel, size=24, bold=True, color=PALETTE["dark"], angle=90.0)

    def px(self, x: float) -> float:
        t = (x - self.xmin) / max(1e-9, self.xmax - self.xmin)
        return self.x0 + t * (self.x1 - self.x0)

    def py(self, y: float) -> float:
        t = (y - self.ymin) / max(1e-9, self.ymax - self.ymin)
        return self.y1 - t * (self.y1 - self.y0)

    def hline(self, y: float, color: Tuple[int, int, int], width: float = 2.0, dashed: bool = True, label: str = "") -> None:
        if self.ymin <= y <= self.ymax:
            py = self.py(y)
            self.c.line([(self.x0, py), (self.x1, py)], color, width=width, dashed=dashed)
            if label:
                self.c.text((self.x1 - 8, py - 8), label, size=20, bold=True, color=color, anchor="rb")

    def vline(self, x: float, color: Tuple[int, int, int], width: float = 2.0, dashed: bool = True) -> None:
        if self.xmin <= x <= self.xmax:
            px = self.px(x)
            self.c.line([(px, self.y0), (px, self.y1)], color, width=width, dashed=dashed)

    def plot_series(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        color: Tuple[int, int, int],
        ci_lo: Optional[Sequence[float]] = None,
        ci_hi: Optional[Sequence[float]] = None,
        shape: str = "o",
        width: float = 3.8,
        dashed: bool = False,
        marker_radius: float = 7.5,
    ) -> None:
        valid = [(x, y, i) for i, (x, y) in enumerate(zip(xs, ys)) if y is not None and not math.isnan(float(y))]
        if not valid:
            return
        if ci_lo is not None and ci_hi is not None and len(valid) >= 2:
            top = [(self.px(x), self.py(np.clip(ci_hi[i], self.ymin, self.ymax))) for x, _, i in valid if not math.isnan(float(ci_hi[i]))]
            bot = [(self.px(x), self.py(np.clip(ci_lo[i], self.ymin, self.ymax))) for x, _, i in reversed(valid) if not math.isnan(float(ci_lo[i]))]
            if len(top) >= 2 and len(bot) >= 2:
                self.c.polygon(top + bot, (*color, 45))
        pts = [(self.px(x), self.py(np.clip(y, self.ymin, self.ymax))) for x, y, _ in valid]
        if len(pts) >= 2:
            self.c.line(pts, color, width=width, dashed=dashed)
        for x, y, i in valid:
            px, py = self.px(x), self.py(np.clip(y, self.ymin, self.ymax))
            if ci_lo is not None and ci_hi is not None and not math.isnan(float(ci_lo[i])) and not math.isnan(float(ci_hi[i])):
                py_lo = self.py(np.clip(ci_lo[i], self.ymin, self.ymax))
                py_hi = self.py(np.clip(ci_hi[i], self.ymin, self.ymax))
                self.c.line([(px, py_lo), (px, py_hi)], color, width=2.2)
                self.c.line([(px - 6, py_lo), (px + 6, py_lo)], color, width=2.2)
                self.c.line([(px - 6, py_hi), (px + 6, py_hi)], color, width=2.2)
            self.c.marker((px, py), color=color, radius=marker_radius, shape=shape)

    def draw_legend(
        self,
        items: Sequence[Tuple[str, Tuple[int, int, int], str, bool]],  # (label, color, shape, dashed)
        loc: str = "upper left",
        font_size: int = 21,
    ) -> None:
        line_h = font_size + 14
        max_chars = max(len(it[0]) for it in items)
        box_w = max(230, int(max_chars * font_size * 0.54) + 75)
        box_h = len(items) * line_h + 18
        pad = 16
        if loc == "upper left":
            lx, ly = self.x0 + pad, self.y0 + pad
        elif loc == "upper right":
            lx, ly = self.x1 - box_w - pad, self.y0 + pad
        elif loc == "lower left":
            lx, ly = self.x0 + pad, self.y1 - box_h - pad
        else:
            lx, ly = self.x1 - box_w - pad, self.y1 - box_h - pad

        self.c.rect((lx, ly, lx + box_w, ly + box_h), fill=(255, 255, 255, 235), outline=(190, 198, 210), width=1.4)
        for i, (lbl, col, shp, dsh) in enumerate(items):
            cy = ly + 10 + i * line_h + line_h * 0.5
            self.c.line([(lx + 14, cy), (lx + 54, cy)], col, width=3.5, dashed=dsh)
            self.c.marker((lx + 34, cy), color=col, radius=6.5, shape=shp)
            self.c.text((lx + 66, cy), lbl, size=font_size, color=PALETTE["dark"], anchor="lm")
