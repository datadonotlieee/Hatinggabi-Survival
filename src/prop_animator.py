"""v6 Universal Keyframe Animator, Declarative 2D Vector Props & Chroma-Cutout Matting Engine.

100% CPU-safe (Pillow + NumPy only, zero extra wheels).
Allows the LLM Director/Animator to invent & choreograph ANY story object, vehicle,
screen overlay, or custom 2D cutout sprite along eased keyframe curves.
"""

from __future__ import annotations

import io
import math
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.schema import (
    DynamicPropLayer,
    KeyframePoint,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    prompt_cutout_filename,
)


def parse_hex_rgba(
    color_str: str,
    alpha: int = 255,
    fallback: tuple[int, int, int, int] = (58, 68, 84, 255),
) -> tuple[int, int, int, int]:
    """Safely parse `#RGB` or `#RRGGBB` hex colors into RGBA tuple."""
    s = str(color_str or "").strip().lstrip("#")
    a = max(0, min(255, int(alpha)))
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return (fallback[0], fallback[1], fallback[2], a)
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), a)
    except ValueError:
        return (fallback[0], fallback[1], fallback[2], a)


def apply_easing(u: float, easing: str) -> float:
    """Clamp u in [0, 1] and apply easing curve."""
    x = max(0.0, min(1.0, float(u)))
    if easing == "linear":
        return x
    if easing == "ease_in":
        return x * x
    if easing == "ease_out":
        return 1.0 - (1.0 - x) ** 2
    if easing == "overshoot":
        return 1.0 + 2.2 * ((x - 1.0) ** 3) + 1.2 * ((x - 1.0) ** 2)
    if easing == "pendulum":
        return 0.5 - 0.5 * math.cos(x * math.pi * 2.0)
    return x * x * (3.0 - 2.0 * x)


def interpolate_keyframes(
    keyframes: list[KeyframePoint],
    progress: float,
    easing: str = "smooth",
    duration_sec: float = 3.0,
) -> tuple[float, float, float, float, float, float, str]:
    """Evaluate keyframe curve -> (x, y, scale, rot_deg, opacity, speed_norm, pose)."""
    if not keyframes:
        return (0.5, 0.72, 1.0, 0.0, 1.0, 0.0, "auto")
    pts = sorted(keyframes, key=lambda k: k.t)
    p = max(0.0, min(1.0, float(progress)))
    if len(pts) == 1 or p <= pts[0].t:
        k = pts[0]
        return (k.x, k.y, k.scale, k.rot_deg, k.opacity, 0.0, k.pose or "auto")
    if p >= pts[-1].t:
        k = pts[-1]
        k_prev = pts[-2]
        dt = max(0.15, (k.t - k_prev.t) * max(0.4, duration_sec))
        spd = math.hypot(k.x - k_prev.x, k.y - k_prev.y) / dt
        return (k.x, k.y, k.scale, k.rot_deg, k.opacity, spd, k.pose or "auto")

    k0, k1 = pts[0], pts[-1]
    for i in range(len(pts) - 1):
        if pts[i].t <= p <= pts[i + 1].t:
            k0, k1 = pts[i], pts[i + 1]
            break
    span_t = max(1e-4, k1.t - k0.t)
    u = apply_easing((p - k0.t) / span_t, easing)
    x = k0.x + (k1.x - k0.x) * u
    y = k0.y + (k1.y - k0.y) * u
    scale = max(0.12, k0.scale + (k1.scale - k0.scale) * u)
    rot_deg = k0.rot_deg + (k1.rot_deg - k0.rot_deg) * u
    opacity = max(0.0, min(1.0, k0.opacity + (k1.opacity - k0.opacity) * u))
    dt_sec = max(0.15, span_t * max(0.4, duration_sec))
    speed_norm = math.hypot(k1.x - k0.x, k1.y - k0.y) / dt_sec
    return (x, y, scale, rot_deg, opacity, speed_norm, k0.pose or "auto")


def matte_chroma_cutout_rgba(raw_bytes: bytes, out_size: int = 512) -> Image.Image | None:
    """Convert a `#00FF00` chroma-key 2D sprite into a crisp black-outlined RGBA cutout."""
    if not raw_bytes or len(raw_bytes) < 512:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as src:
            img = src.convert("RGB").resize((out_size, out_size), Image.Resampling.LANCZOS)
    except Exception:
        return None

    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    corners = np.concatenate(
        [
            arr[:12, :12].reshape(-1, 3),
            arr[:12, -12:].reshape(-1, 3),
            arr[-12:, :12].reshape(-1, 3),
            arr[-12:, -12:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(corners, axis=0)
    dist = np.sqrt(np.sum((arr - bg_med[None, None, :]) ** 2, axis=2))
    greenness = g - np.maximum(r, b)
    is_bg = (dist < 75.0) | (greenness > 28.0)

    # Border-connected BFS flood fill (preserves bright interior eyes, teeth, dials!)
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if is_bg[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if is_bg[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if is_bg[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if is_bg[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        if cy > 0 and not visited[cy - 1, cx] and is_bg[cy - 1, cx]:
            visited[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < h and not visited[cy + 1, cx] and is_bg[cy + 1, cx]:
            visited[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and not visited[cy, cx - 1] and is_bg[cy, cx - 1]:
            visited[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < w and not visited[cy, cx + 1] and is_bg[cy, cx + 1]:
            visited[cy, cx + 1] = True
            q.append((cy, cx + 1))

    fg_mask = (~visited).astype(np.uint8) * 255
    # Reject empty/solid-failure cutouts
    fg_ratio = float(np.mean(fg_mask > 0))
    if fg_ratio < 0.03 or fg_ratio > 0.96:
        return None

    fg_pil = Image.fromarray(fg_mask, mode="L").filter(ImageFilter.MinFilter(3))
    ink_outer = fg_pil.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(0.8))

    # Despill chroma green fringe
    clean_rgb = arr.copy()
    clean_rgb[:, :, 1] = np.minimum(clean_rgb[:, :, 1], np.maximum(clean_rgb[:, :, 0], clean_rgb[:, :, 2]) + 6.0)
    fg_rgba = np.dstack([np.clip(clean_rgb, 0, 255).astype(np.uint8), np.asarray(fg_pil, dtype=np.uint8)])

    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ink = Image.new("RGBA", (w, h), (8, 10, 16, 255))
    ink.putalpha(ink_outer)
    out.alpha_composite(ink)
    out.alpha_composite(Image.fromarray(fg_rgba, mode="RGBA"))
    return out


_CUTOUT_CACHE: dict[str, Image.Image] = {}


def render_dynamic_prop_layer(
    prop: DynamicPropLayer,
    gen_dir: Path,
    scene_t: float,
    progress: float,
    duration_sec: float,
    font_loader: Callable[[int], ImageFont.ImageFont],
) -> tuple[Image.Image, int, int, tuple[float, float, float] | None] | None:
    """Render one universal LLM-authored prop/vehicle/FX layer along its keyframe curve."""
    x_n, y_n, sc, rot_deg, opacity, _spd, _pose = interpolate_keyframes(
        prop.keyframes, progress, prop.easing, duration_sec
    )
    if opacity <= 0.02:
        return None

    w, h = int(prop.width_px), int(prop.height_px)
    base = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    drew_any = False

    # 1. Optional AI-generated 2D chroma cutout sprite (if cached under assets/generated/)
    if prop.sprite_prompt and prop.sprite_prompt.strip():
        fname = prompt_cutout_filename(prop.sprite_prompt)
        cached = _CUTOUT_CACHE.get(fname)
        if cached is None:
            cpath = gen_dir / fname
            if cpath.is_file() and cpath.stat().st_size > 1000:
                try:
                    with Image.open(cpath) as raw_c:
                        cached = raw_c.convert("RGBA")
                    if len(_CUTOUT_CACHE) < 24:
                        _CUTOUT_CACHE[fname] = cached
                except Exception:
                    cached = None
        if cached is not None:
            base.alpha_composite(cached.resize((w, h), Image.Resampling.BILINEAR), (0, 0))
            drew_any = True

    # 2. Declarative vector shapes (0 API cost, always animates cleanly!)
    if prop.shapes:
        d = ImageDraw.Draw(base, "RGBA")
        for sh in prop.shapes:
            fill_c = parse_hex_rgba(sh.fill, sh.alpha)
            out_c = parse_hex_rgba(sh.outline, sh.alpha, (8, 10, 16, sh.alpha))
            ow = max(0, int(sh.outline_w))
            swing_off = math.sin(scene_t * 2.6) * (sh.swing_deg * 0.45) if abs(sh.swing_deg) > 0.1 else 0.0

            def _bx(vals: list[float]) -> tuple[float, float, float, float]:
                if len(vals) >= 4:
                    x1, y1, x2, y2 = vals[0], vals[1], vals[2], vals[3]
                else:
                    x1, y1, x2, y2 = 15.0, 15.0, 85.0, 85.0
                if x2 < x1:
                    x1, x2 = x2, x1
                if y2 < y1:
                    y1, y2 = y2, y1
                return (
                    x1 * 0.01 * w + swing_off,
                    y1 * 0.01 * h,
                    x2 * 0.01 * w + swing_off,
                    y2 * 0.01 * h,
                )

            kind = sh.kind
            if kind == "rect":
                d.rectangle(_bx(sh.box), fill=fill_c, outline=out_c if ow else None, width=ow)
                drew_any = True
            elif kind == "round_rect":
                bx = _bx(sh.box)
                rad = max(4, int(min(bx[2] - bx[0], bx[3] - bx[1]) * 0.22))
                d.rounded_rectangle(bx, radius=rad, fill=fill_c, outline=out_c if ow else None, width=ow)
                drew_any = True
            elif kind == "ellipse":
                d.ellipse(_bx(sh.box), fill=fill_c, outline=out_c if ow else None, width=ow)
                drew_any = True
            elif kind == "polygon" and len(sh.points) >= 3:
                pts = [(p[0] * 0.01 * w + swing_off, p[1] * 0.01 * h) for p in sh.points if len(p) >= 2]
                if len(pts) >= 3:
                    d.polygon(pts, fill=fill_c, outline=out_c if ow else None, width=ow)
                    drew_any = True
            elif kind == "line":
                if len(sh.points) >= 2:
                    pts = [(p[0] * 0.01 * w + swing_off, p[1] * 0.01 * h) for p in sh.points if len(p) >= 2]
                    d.line(pts, fill=fill_c, width=max(2, ow))
                    drew_any = True
                elif len(sh.box) >= 4:
                    x1, y1, x2, y2 = _bx(sh.box)
                    d.line((x1, y1, x2, y2), fill=fill_c, width=max(2, ow))
                    drew_any = True
            elif kind == "wheel":
                x1, y1, x2, y2 = _bx(sh.box)
                cx_w, cy_w = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                rx, ry = max(8.0, (x2 - x1) * 0.5), max(8.0, (y2 - y1) * 0.5)
                r = min(rx, ry)
                # Outer rubber tire + inner rim + 4 rotating spokes!
                d.ellipse((cx_w - r, cy_w - r, cx_w + r, cy_w + r), fill=(26, 30, 38, sh.alpha), outline=out_c, width=max(4, ow))
                ir = r * 0.72
                d.ellipse((cx_w - ir, cy_w - ir, cx_w + ir, cy_w + ir), fill=(72, 78, 90, min(255, int(sh.alpha * 0.85))), outline=out_c, width=max(2, ow // 2))
                rpm = sh.spin_rpm if abs(sh.spin_rpm) > 0.1 else 48.0
                base_rad = math.radians(scene_t * rpm * 6.0)
                for sp_i in range(4):
                    a = base_rad + sp_i * (math.pi * 0.25)
                    dx_s, dy_s = math.cos(a) * ir, math.sin(a) * ir
                    d.line((cx_w - dx_s, cy_w - dy_s, cx_w + dx_s, cy_w + dy_s), fill=(214, 222, 232, sh.alpha), width=max(2, int(r * 0.08)))
                hr = r * 0.18
                d.ellipse((cx_w - hr, cy_w - hr, cx_w + hr, cy_w + hr), fill=fill_c, outline=out_c, width=2)
                drew_any = True
            elif kind == "glow":
                x1, y1, x2, y2 = _bx(sh.box)
                cx_g, cy_g = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                rx, ry = max(8.0, (x2 - x1) * 0.5), max(8.0, (y2 - y1) * 0.5)
                for frac, amul in ((1.0, 0.22), (0.68, 0.36), (0.38, 0.58)):
                    gc = (fill_c[0], fill_c[1], fill_c[2], int(sh.alpha * amul))
                    d.ellipse((cx_g - rx * frac, cy_g - ry * frac, cx_g + rx * frac, cy_g + ry * frac), fill=gc)
                drew_any = True
            elif kind == "label" and sh.text:
                x1, y1, x2, y2 = _bx(sh.box)
                bh = max(16.0, y2 - y1)
                bw = max(24.0, x2 - x1)
                fsize = max(14, min(72, int(bh * 0.52)))
                fnt = font_loader(fsize)
                while fsize > 14 and d.textlength(sh.text, font=fnt) > bw * 0.90:
                    fsize -= 4
                    fnt = font_loader(fsize)
                d.text(
                    ((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                    sh.text,
                    font=fnt,
                    fill=fill_c,
                    anchor="mm",
                    stroke_width=max(2, ow // 2),
                    stroke_fill=out_c,
                )
                drew_any = True

    if not drew_any:
        return None

    sw = max(16, int(round(w * sc)))
    sh_px = max(16, int(round(h * sc)))
    sprite = base.resize((sw, sh_px), Image.Resampling.BILINEAR)
    if abs(rot_deg) >= 0.8:
        sprite = sprite.rotate(-rot_deg, Image.Resampling.BILINEAR, expand=True)
    if opacity < 0.98:
        alpha_lut = [int(v * opacity) for v in range(256)]
        r_c, g_c, b_c, a_c = sprite.split()
        sprite = Image.merge("RGBA", (r_c, g_c, b_c, a_c.point(alpha_lut)))

    cx_scr = x_n * VIDEO_WIDTH
    cy_scr = y_n * VIDEO_HEIGHT
    px = int(round(cx_scr - sprite.width * 0.5))
    py = int(round(cy_scr - sprite.height * 0.5))
    beam = (cx_scr, cy_scr, float(prop.light_cone_deg)) if prop.light_cone_deg is not None else None
    return (sprite, px, py, beam)
