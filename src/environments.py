"""3-Plane Parallax Philippine Barangay Vector Environments & Action Overlays.

Maintains the dark-vector horror aesthetic (thick outlines, deep midnight-navy /
slate palette, volumetric moonlight/warm glows) with authentic provincial props:
- `barangay_street_lantern.png` : dark provincial street & rooftops
- `sari_sari_midnight.png`      : shuttered sari-sari stall w/ corrugated awning
- `barred_steel_window.png`     : Choice A welded steel window grille (rehas)
- `nipa_hut_tin_roof.png`       : bamboo/sawali walls + corrugated tin roof rafters
- `tin_ceiling_closeup.png`     : dramatic low-angle tin ceiling ridges & claw gouges
- `banana_grove_moonlit.png`    : moonlit banana grove + severed motionless lower half
- `bunker_radio_room.png`       : upgraded to authentic dark provincial wooden safehouse
                                  (ZERO brick bunker, radio console, or red-string board)

Also exports `draw_tin_tear_open_overlay(...)` for animated claw scrapes, sparks,
curled galvanized tin seam ripping open, moonlight flood & crimson backlight cone.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.schema import VIDEO_HEIGHT, VIDEO_WIDTH

OUTLINE = (10, 12, 18, 255)


def _vgrad(w: int, h: int, top: tuple[int, int, int], bot: tuple[int, int, int]) -> Image.Image:
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    c1 = np.array(top, dtype=np.float32)[None, :]
    c2 = np.array(bot, dtype=np.float32)[None, :]
    arr = np.clip(c1 * (1.0 - t) + c2 * t, 0, 255).astype(np.uint8)
    return Image.fromarray(np.repeat(arr[:, None, :], w, axis=1))


def _add_moon(img: Image.Image, mx: int, my: int, r: int, tint: tuple[int, int, int] = (224, 236, 255)) -> Image.Image:
    halo = Image.new("RGBA", img.size, (0, 0, 0, 0))
    hd = ImageDraw.Draw(halo)
    hd.ellipse((mx - r * 3.1, my - r * 3.1, mx + r * 3.1, my + r * 3.1), fill=(tint[0], tint[1], tint[2], 32))
    hd.ellipse((mx - r * 1.9, my - r * 1.9, mx + r * 1.9, my + r * 1.9), fill=(tint[0], tint[1], tint[2], 62))
    out = Image.alpha_composite(img, halo.filter(ImageFilter.GaussianBlur(radius=30)))
    d = ImageDraw.Draw(out, "RGBA")
    d.ellipse((mx - r, my - r, mx + r, my + r), fill=(min(255, tint[0] + 18), min(255, tint[1] + 14), 255, 255))
    return out


def _add_stars(draw: ImageDraw.ImageDraw, w: int, max_y: int, count: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for _ in range(count):
        sx = int(rng.integers(16, w - 16))
        sy = int(rng.integers(16, max_y))
        sr = int(rng.integers(1, 3))
        draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(216, 230, 255, int(rng.integers(90, 220))))


def _add_rain_fg(fg: Image.Image, count: int, seed: int, alpha: int = 44) -> None:
    rng = np.random.default_rng(seed)
    w, h = fg.size
    rd = ImageDraw.Draw(fg, "RGBA")
    for _ in range(count):
        rx = int(rng.integers(0, w))
        ry = int(rng.integers(0, h))
        rlen = int(rng.integers(32, 82))
        rd.line((rx, ry, rx - 10, ry + rlen), fill=(192, 218, 250, alpha), width=2)


def _draw_banana_leaf(
    draw: ImageDraw.ImageDraw,
    base: tuple[float, float],
    tip: tuple[float, float],
    half_w: float,
    fill: tuple[int, int, int, int],
    outline_w: int = 5,
) -> None:
    bx, by = base
    tx, ty = tip
    dx, dy = tx - bx, ty - by
    L = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / L, dx / L
    p1 = (bx + dx * 0.25 + nx * half_w * 0.72, by + dy * 0.25 + ny * half_w * 0.72)
    p2 = (bx + dx * 0.58 + nx * half_w, by + dy * 0.58 + ny * half_w)
    p3 = (bx + dx * 0.84 + nx * half_w * 0.48, by + dy * 0.84 + ny * half_w * 0.48)
    p4 = (bx + dx * 0.84 - nx * half_w * 0.48, by + dy * 0.84 - ny * half_w * 0.48)
    p5 = (bx + dx * 0.58 - nx * half_w, by + dy * 0.58 - ny * half_w)
    p6 = (bx + dx * 0.25 - nx * half_w * 0.72, by + dy * 0.25 - ny * half_w * 0.72)
    draw.polygon([base, p1, p2, p3, tip, p4, p5, p6], fill=fill, outline=OUTLINE, width=outline_w)
    draw.line((bx, by, tx, ty), fill=(26, 48, 40, 210), width=4)


def _build_barangay_street(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    far = _vgrad(w, h, (5, 8, 18), (18, 26, 46)).convert("RGBA")
    fd = ImageDraw.Draw(far, "RGBA")
    _add_stars(fd, w, int(h * 0.42), 90, 11)
    far = _add_moon(far, int(w * 0.74), int(h * 0.17), int(w * 0.056))
    fd = ImageDraw.Draw(far, "RGBA")
    # Distant provincial rooftops & palm silhouettes
    rng = np.random.default_rng(22)
    for x in range(-40, w + 80, 110):
        th = int(rng.integers(120, 220))
        fd.ellipse((x - 80, int(h * 0.56) - th, x + 80, int(h * 0.62)), fill=(8, 13, 24, 255))
    fd.polygon([(60, int(h * 0.58)), (220, int(h * 0.49)), (380, int(h * 0.58))], fill=(12, 16, 28, 255))
    fd.polygon([(700, int(h * 0.59)), (880, int(h * 0.50)), (1060, int(h * 0.59))], fill=(12, 16, 28, 255))

    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    # Utility poles & sagging lines
    for px in (int(w * 0.13), int(w * 0.87)):
        md.rectangle((px - 14, int(h * 0.12), px + 14, int(h * 0.70)), fill=(16, 20, 30, 255), outline=OUTLINE, width=4)
        md.rectangle((px - 68, int(h * 0.16), px + 68, int(h * 0.172)), fill=(16, 20, 30, 255), outline=OUTLINE, width=3)
    for wy in (0, 28, 56):
        pts = [(-20 + (i / 35.0) * (w + 40), h * 0.165 + wy + 68 * math.sin((i / 35.0) * math.pi)) for i in range(36)]
        md.line(pts, fill=(8, 12, 20, 230), width=4)
    # Bamboo fence & dark houses along street
    road_y = int(h * 0.67)
    for bx in range(0, w, 34):
        md.rectangle((bx, road_y - 165, bx + 24, road_y), fill=(26, 28, 36, 255), outline=OUTLINE, width=2)
    md.rectangle((0, road_y - 120, w, road_y - 104), fill=(32, 34, 44, 255))
    # Wet asphalt barangay road
    md.rectangle((0, road_y, w, h), fill=(11, 14, 24, 255))
    md.polygon([(int(w * 0.34), road_y), (int(w * 0.66), road_y), (w, h), (0, h)], fill=(17, 22, 34, 255))
    for i in range(12):
        py = road_y + 28 + i * 52
        md.ellipse((w * 0.5 - 120 - i * 18, py, w * 0.5 + 120 + i * 18, py + 16), fill=(120, 154, 208, max(8, 28 - i * 2)))

    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fgd = ImageDraw.Draw(fg, "RGBA")
    # Dark overhanging corner eaves silhouette
    fgd.polygon([(0, 0), (int(w * 0.28), 0), (0, int(h * 0.15))], fill=(6, 8, 14, 235))
    fgd.polygon([(w, 0), (int(w * 0.78), 0), (w, int(h * 0.12))], fill=(6, 8, 14, 225))
    _add_rain_fg(fg, 155, 31, alpha=42)
    return far.convert("RGB"), mid, fg


def _build_sari_sari(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    far = _vgrad(w, h, (6, 9, 20), (20, 28, 52)).convert("RGBA")
    fd = ImageDraw.Draw(far, "RGBA")
    _add_stars(fd, w, int(h * 0.40), 95, 42)
    far = _add_moon(far, int(w * 0.76), int(h * 0.16), int(w * 0.058))
    fd = ImageDraw.Draw(far, "RGBA")
    rng = np.random.default_rng(43)
    for x in range(-40, w + 80, 95):
        th = int(rng.integers(140, 250))
        fd.ellipse((x - 80, int(h * 0.56) - th, x + 80, int(h * 0.63)), fill=(9, 14, 26, 255))

    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    # Utility poles & power lines
    for px in (int(w * 0.13), int(w * 0.86)):
        md.rectangle((px - 12, int(h * 0.11), px + 12, int(h * 0.68)), fill=(12, 16, 26, 255), outline=OUTLINE, width=4)
    for wy in (0, 28, 56):
        pts = [(-20 + (i / 39.0) * (w + 40), h * 0.145 + wy + 64 * math.sin((i / 39.0) * math.pi)) for i in range(40)]
        md.line(pts, fill=(10, 14, 24, 220), width=4)

    # Shuttered sari-sari storefront (dark & closed — street went blind!)
    sx1, sx2 = int(w * 0.21), int(w * 0.79)
    sy1, sy2 = int(h * 0.44), int(h * 0.67)
    md.polygon([(sx1 - 24, sy1 - 28), (sx2 + 24, sy1 - 48), (sx2 + 54, sy1 + 14), (sx1 - 54, sy1 + 32)], fill=(38, 48, 68, 255), outline=OUTLINE, width=6)
    for rx in range(sx1 - 12, sx2 + 22, 34):
        md.line((rx, sy1 - 30, rx - 14, sy1 + 26), fill=(16, 22, 32, 200), width=5)
    md.rectangle((sx1, sy1 + 18, sx2, sy2), fill=(22, 28, 42, 255), outline=OUTLINE, width=6)
    # Closed counter window with steel grille bars
    wx1, wx2, wy1, wy2 = int(w * 0.30), int(w * 0.70), int(h * 0.49), int(h * 0.59)
    md.rectangle((wx1, wy1, wx2, wy2), fill=(14, 18, 28, 255), outline=OUTLINE, width=6)
    for gx in range(wx1 + 38, wx2, 42):
        md.line((gx, wy1, gx, wy2), fill=(52, 62, 78, 255), width=6)
    for gy in (wy1 + int((wy2 - wy1) * 0.35), wy1 + int((wy2 - wy1) * 0.7)):
        md.line((wx1, gy, wx2, gy), fill=(52, 62, 78, 255), width=5)
    md.rectangle((wx1 - 26, wy2, wx2 + 26, wy2 + 28), fill=(54, 40, 30, 255), outline=OUTLINE, width=5)
    md.rectangle((wx1 + 12, sy1 + 26, wx2 - 12, wy1 - 14), fill=(124, 30, 36, 255), outline=OUTLINE, width=4)
    # Wet street foreground
    md.rectangle((0, sy2, w, h), fill=(10, 14, 22, 255))
    for i in range(14):
        py = sy2 + 26 + i * 44
        spread = 160 + i * 16
        md.ellipse((w * 0.5 - spread, py, w * 0.5 + spread, py + 16), fill=(104, 134, 184, max(8, 26 - i)))

    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _add_rain_fg(fg, 165, 44, alpha=44)
    return far.convert("RGB"), mid, fg


def _build_barred_steel_window(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Choice A authentic barangay interior: heavy welded steel rehas door/window."""
    far = _vgrad(w, h, (8, 14, 28), (18, 28, 48)).convert("RGBA")
    fd = ImageDraw.Draw(far, "RGBA")
    far = _add_moon(far, int(w * 0.50), int(h * 0.28), int(w * 0.085), (176, 226, 255))
    fd = ImageDraw.Draw(far, "RGBA")
    # Distant swaying banana leaves seen outside bars
    _draw_banana_leaf(fd, (int(w * 0.14), int(h * 0.62)), (int(w * 0.42), int(h * 0.34)), 52, (12, 32, 34, 255))
    _draw_banana_leaf(fd, (int(w * 0.88), int(h * 0.64)), (int(w * 0.58), int(h * 0.36)), 56, (10, 28, 30, 255))

    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    # Concrete/hardwood provincial room wall with cutout window opening
    wx1, wx2 = int(w * 0.18), int(w * 0.82)
    wy1, wy2 = int(h * 0.18), int(h * 0.62)
    wall_col = (24, 30, 42, 255)
    md.rectangle((0, 0, w, wy1), fill=wall_col)
    md.rectangle((0, wy2, w, h), fill=(18, 22, 30, 255))
    md.rectangle((0, wy1, wx1, wy2), fill=wall_col)
    md.rectangle((wx2, wy1, w, wy2), fill=wall_col)

    # Diagonal cool moonlight beam pouring through bars onto floor
    beam = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(beam)
    bd.polygon([(wx1 + 20, wy2), (wx2 - 20, wy2), (int(w * 0.92), h), (int(w * 0.08), h)], fill=(124, 232, 255, 34))
    mid = Image.alpha_composite(mid, beam.filter(ImageFilter.GaussianBlur(radius=22)))
    md = ImageDraw.Draw(mid, "RGBA")

    # Welded steel rehas grille bars
    md.rectangle((wx1, wy1, wx2, wy2), outline=OUTLINE, width=16)
    md.rectangle((wx1 + 8, wy1 + 8, wx2 - 8, wy2 - 8), outline=(74, 92, 114, 255), width=6)
    for gx in range(wx1 + 78, wx2 - 20, 78):
        md.rectangle((gx - 10, wy1, gx + 10, wy2), fill=(42, 54, 70, 255), outline=OUTLINE, width=5)
        md.line((gx - 4, wy1, gx - 4, wy2), fill=(124, 152, 178, 120), width=3)
    for gy in (wy1 + int((wy2 - wy1) * 0.33), wy1 + int((wy2 - wy1) * 0.67)):
        md.rectangle((wx1, gy - 9, wx2, gy + 9), fill=(38, 48, 62, 255), outline=OUTLINE, width=5)
    # Heavy padlock & iron bolt latch
    md.rounded_rectangle((wx2 - 122, wy1 + int((wy2 - wy1) * 0.67) - 34, wx2 - 72, wy1 + int((wy2 - wy1) * 0.67) + 36), radius=10, fill=(104, 114, 126, 255), outline=OUTLINE, width=5)
    # Concrete floor slab line
    md.rectangle((0, int(h * 0.72), w, h), fill=(12, 16, 24, 255))
    md.line((0, int(h * 0.72), w, int(h * 0.72)), fill=OUTLINE, width=6)

    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fgd = ImageDraw.Draw(fg, "RGBA")
    fgd.rectangle((0, 0, int(w * 0.05), h), fill=(6, 8, 14, 220))
    fgd.rectangle((int(w * 0.95), 0, w, h), fill=(6, 8, 14, 220))
    _add_rain_fg(fg, 70, 52, alpha=30)
    return far.convert("RGB"), mid, fg


def _build_nipa_hut_tin_roof(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Authentic dark provincial bamboo/sawali room under corrugated tin rafters."""
    far = _vgrad(w, h, (8, 14, 28), (16, 12, 22)).convert("RGBA")
    far = _add_moon(far, int(w * 0.50), int(h * 0.19), int(w * 0.072), (192, 216, 255))

    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")

    roof_h = int(h * 0.37)
    # Sloped corrugated tin ceiling (yero)
    md.polygon([(0, 0), (w, 0), (w, roof_h - 24), (0, roof_h + 22)], fill=(28, 32, 42, 255))
    for rx in range(-20, w + 50, 58):
        md.line((rx, 0, rx - 42, roof_h + 24), fill=(12, 15, 22, 235), width=12)
        md.line((rx + 20, 0, rx - 22, roof_h + 24), fill=(62, 70, 86, 130), width=5)

    # Central seam line across tin sheets with faint ominous glow bleed
    seam_glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sgd = ImageDraw.Draw(seam_glow)
    sgd.line((int(w * 0.44), int(h * 0.19), int(w * 0.58), int(h * 0.21)), fill=(230, 57, 70, 125), width=26)
    mid = Image.alpha_composite(mid, seam_glow.filter(ImageFilter.GaussianBlur(radius=16)))
    md = ImageDraw.Draw(mid, "RGBA")
    md.line((0, int(h * 0.19), w, int(h * 0.21)), fill=(10, 12, 18, 255), width=9)

    # Wooden timber purlins & cross-rafters
    for ry in (int(h * 0.10), int(h * 0.28)):
        md.rectangle((0, ry, w, ry + 34), fill=(48, 32, 22, 255), outline=OUTLINE, width=5)

    # Woven bamboo / sawali wall slats
    floor_y = int(h * 0.74)
    for wx in range(0, w, 46):
        tone = 34 if (wx // 46) % 2 == 0 else 28
        md.rectangle((wx, roof_h, wx + 40, floor_y), fill=(tone + 8, tone, tone - 6, 255), outline=OUTLINE, width=3)
    md.rectangle((0, roof_h - 14, w, roof_h + 34), fill=(52, 34, 22, 255), outline=OUTLINE, width=5)
    md.rectangle((0, int(h * 0.58), w, int(h * 0.605)), fill=(44, 28, 18, 255), outline=OUTLINE, width=4)

    # Hardwood structural wall posts
    for px in (int(w * 0.08), int(w * 0.90)):
        md.rectangle((px, roof_h, px + 44, floor_y), fill=(36, 24, 16, 255), outline=OUTLINE, width=5)

    # Small wooden shutter window ajar showing dark banana leaves
    wx1, wx2, wy1, wy2 = int(w * 0.66), int(w * 0.87), int(h * 0.44), int(h * 0.57)
    md.rectangle((wx1, wy1, wx2, wy2), fill=(12, 18, 32, 255), outline=OUTLINE, width=8)
    _draw_banana_leaf(md, (wx1 + 40, wy2 - 4), (wx2 - 30, wy1 + 44), 30, (14, 38, 32, 245), outline_w=3)
    md.rectangle((wx1, wy1, wx1 + 44, wy2), fill=(52, 34, 22, 255), outline=OUTLINE, width=4)

    # Bamboo slat floor
    md.rectangle((0, floor_y, w, h), fill=(16, 12, 10, 255))
    for fy in range(floor_y + 18, h, 42):
        md.line((0, fy, w, fy), fill=(8, 6, 6, 220), width=5)

    # Foreground depth rafter silhouettes & dust motes (moves 1.55x faster!)
    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fgd = ImageDraw.Draw(fg, "RGBA")
    fgd.rectangle((0, 0, w, int(h * 0.055)), fill=(8, 6, 8, 235))
    fgd.rectangle((0, 0, int(w * 0.045), h), fill=(8, 6, 8, 195))
    fgd.rectangle((int(w * 0.955), 0, w, h), fill=(8, 6, 8, 195))
    rng = np.random.default_rng(88)
    for _ in range(38):
        dx = int(rng.integers(60, w - 60))
        dy = int(rng.integers(240, h - 220))
        dr = int(rng.integers(2, 5))
        fgd.ellipse((dx - dr, dy - dr, dx + dr, dy + dr), fill=(210, 220, 238, 62))
    return far.convert("RGB"), mid, fg


def _build_tin_ceiling_closeup(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Low-angle upward close-up of trembling corrugated tin seam & claw gouges."""
    far = _vgrad(w, h, (10, 18, 36), (26, 14, 22)).convert("RGBA")
    far = _add_moon(far, int(w * 0.50), int(h * 0.44), int(w * 0.11), (206, 222, 255))

    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    # Perspective corrugated ridges converging upward
    md.rectangle((0, 0, w, h), fill=(24, 28, 38, 255))
    vx, vy = w * 0.5, -h * 0.15
    for i in range(-12, 13):
        bx = w * 0.5 + i * 95
        col = (16, 19, 28, 255) if i % 2 == 0 else (44, 52, 68, 255)
        md.polygon([(vx + i * 32, 0), (vx + (i + 1) * 32, 0), (bx + 95, h), (bx, h)], fill=col, outline=OUTLINE, width=4)

    # Heavy diagonal timber rafters framing the shot
    md.rectangle((0, int(h * 0.18), w, int(h * 0.24)), fill=(48, 32, 22, 255), outline=OUTLINE, width=7)
    md.rectangle((0, int(h * 0.68), w, int(h * 0.75)), fill=(42, 28, 18, 255), outline=OUTLINE, width=7)

    # Central horizontal tin overlap seam with fresh claw scrape gouges + crimson backlight
    seam_y = int(h * 0.45)
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((int(w * 0.18), seam_y - 34, int(w * 0.82), seam_y + 34), fill=(230, 57, 70, 145))
    mid = Image.alpha_composite(mid, glow.filter(ImageFilter.GaussianBlur(radius=22)))
    md = ImageDraw.Draw(mid, "RGBA")
    md.line((0, seam_y, w, seam_y), fill=OUTLINE, width=14)
    # 3 metallic claw scratch scars along seam
    for off in (-36, 0, 36):
        md.line((int(w * 0.24), seam_y + off - 120, int(w * 0.74), seam_y + off + 96), fill=(198, 210, 226, 220), width=7)
        md.line((int(w * 0.24) + 5, seam_y + off - 116, int(w * 0.74) + 5, seam_y + off + 100), fill=(12, 8, 14, 240), width=4)
    # Rusty nails along seam
    for nx in range(80, w - 40, 120):
        md.ellipse((nx - 9, seam_y - 26, nx + 9, seam_y - 8), fill=(112, 54, 34, 255), outline=OUTLINE, width=3)

    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rng = np.random.default_rng(99)
    fgd = ImageDraw.Draw(fg, "RGBA")
    for _ in range(44):
        fx = int(rng.integers(40, w - 40))
        fy = int(rng.integers(int(h * 0.35), int(h * 0.95)))
        fgd.ellipse((fx - 4, fy - 4, fx + 4, fy + 4), fill=(224, 198, 172, 95))
    return far.convert("RGB"), mid, fg


def _build_banana_grove_moonlit(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Folklore cutaway insert: eerie motionless severed lower half beside banana trees."""
    far = _vgrad(w, h, (5, 11, 22), (14, 26, 30)).convert("RGBA")
    far = _add_moon(far, int(w * 0.56), int(h * 0.21), int(w * 0.088), (186, 222, 255))
    fd = ImageDraw.Draw(far, "RGBA")
    # Distant dark barangay nipa roofline
    fd.polygon([(int(w * 0.08), int(h * 0.62)), (int(w * 0.26), int(h * 0.53)), (int(w * 0.44), int(h * 0.62))], fill=(8, 13, 20, 255))
    # Back-row misty banana stalks
    for tx in (int(w * 0.20), int(w * 0.80)):
        fd.rectangle((tx - 18, int(h * 0.36), tx + 18, int(h * 0.72)), fill=(12, 26, 24, 255))
        _draw_banana_leaf(fd, (tx, int(h * 0.38)), (tx - 180, int(h * 0.26)), 54, (12, 30, 28, 255))
        _draw_banana_leaf(fd, (tx, int(h * 0.38)), (tx + 170, int(h * 0.24)), 50, (12, 30, 28, 255))

    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    ground_y = int(h * 0.70)
    md.rectangle((0, ground_y, w, h), fill=(10, 16, 16, 255))
    # Moonlight puddle sheen behind lower half
    md.ellipse((int(w * 0.28), ground_y + 20, int(w * 0.78), ground_y + 92), fill=(138, 178, 224, 48))

    # Tall banana trunks framing the motionless figure
    for tx, tw in ((int(w * 0.30), 34), (int(w * 0.70), 38)):
        md.rectangle((tx - tw * 0.5, int(h * 0.30), tx + tw * 0.5, ground_y + 24), fill=(18, 42, 32, 255), outline=OUTLINE, width=5)
        _draw_banana_leaf(md, (tx, int(h * 0.34)), (tx - 230, int(h * 0.22)), 62, (16, 48, 38, 255))
        _draw_banana_leaf(md, (tx, int(h * 0.32)), (tx + 220, int(h * 0.19)), 58, (18, 52, 42, 255))

    # Eerie MOTIONLESS SEVERED LOWER HALF (minimalist dark-vector silhouette, Shorts-safe!)
    # Provincial wrap skirt (saya) + bare legs standing dead-still in wet grass
    lx = w * 0.50
    top_y = int(h * 0.525)
    feet_y = ground_y + 42

    # Soft cold moonlight rim halo behind severed waist
    eg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ed = ImageDraw.Draw(eg)
    ed.ellipse((lx - 90, top_y - 54, lx + 90, top_y + 42), fill=(186, 222, 255, 52))
    # Subtle drifting shadow wisps rising upward from severed waist
    for wi, off in enumerate((-38, -14, 12, 34)):
        ed.ellipse((lx + off - 18, top_y - 46 - wi * 14, lx + off + 18, top_y + 6 - wi * 10), fill=(16, 12, 22, 130))
    mid = Image.alpha_composite(mid, eg.filter(ImageFilter.GaussianBlur(radius=12)))
    md = ImageDraw.Draw(mid, "RGBA")

    # Bare lower calves & feet planted motionless
    md.rectangle((lx - 38, feet_y - 122, lx - 10, feet_y), fill=(124, 108, 102, 255), outline=OUTLINE, width=5)
    md.rectangle((lx + 10, feet_y - 122, lx + 38, feet_y), fill=(124, 108, 102, 255), outline=OUTLINE, width=5)
    md.ellipse((lx - 48, feet_y - 16, lx - 6, feet_y + 12), fill=(116, 100, 96, 255), outline=OUTLINE, width=4)
    md.ellipse((lx + 6, feet_y - 16, lx + 48, feet_y + 12), fill=(116, 100, 96, 255), outline=OUTLINE, width=4)
    # Dark provincial wrap skirt (saya) ending in jagged shadowed waist edge
    skirt = [
        (lx - 58, top_y + 18),
        (lx - 34, top_y - 10),
        (lx - 10, top_y + 12),
        (lx + 16, top_y - 14),
        (lx + 42, top_y + 14),
        (lx + 58, top_y + 4),
        (lx + 72, feet_y - 108),
        (lx - 72, feet_y - 108),
    ]
    md.polygon(skirt, fill=(24, 20, 32, 255), outline=OUTLINE, width=6)
    md.line((lx - 66, top_y + 20, lx + 64, top_y + 16), fill=(168, 204, 236, 95), width=3)

    # Tall grass tufts at ankles
    for gx in range(int(lx - 140), int(lx + 150), 28):
        md.polygon([(gx, feet_y + 22), (gx - 10, feet_y - 26), (gx + 6, feet_y + 22)], fill=(12, 28, 22, 255))

    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fgd = ImageDraw.Draw(fg, "RGBA")
    # Framing foreground banana fronds on edges
    _draw_banana_leaf(fgd, (-20, int(h * 0.44)), (int(w * 0.24), int(h * 0.26)), 74, (8, 20, 18, 240))
    _draw_banana_leaf(fgd, (w + 20, int(h * 0.48)), (int(w * 0.76), int(h * 0.28)), 78, (8, 20, 18, 240))
    _add_rain_fg(fg, 120, 67, alpha=36)
    return far.convert("RGB"), mid, fg


def _build_provincial_safehouse(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Replaces legacy brick bunker/radio/corkboard with dark provincial wood room."""
    far = _vgrad(w, h, (8, 12, 22), (16, 20, 32)).convert("RGBA")
    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    # Dark wooden plank wall
    for wx in range(0, w, 92):
        col = 30 if (wx // 92) % 2 == 0 else 24
        md.rectangle((wx, 0, wx + 88, int(h * 0.74)), fill=(col + 8, col + 2, col - 4, 255), outline=OUTLINE, width=4)
    # Timber rafters
    md.rectangle((0, int(h * 0.28), w, int(h * 0.31)), fill=(48, 32, 22, 255), outline=OUTLINE, width=6)
    # Wooden shuttered window with iron latch bar
    wx1, wx2, wy1, wy2 = int(w * 0.28), int(w * 0.72), int(h * 0.36), int(h * 0.56)
    md.rectangle((wx1, wy1, wx2, wy2), fill=(12, 18, 30, 255), outline=OUTLINE, width=10)
    md.rectangle((wx1 + 12, wy1 + 12, int(w * 0.49), wy2 - 12), fill=(44, 30, 22, 255), outline=OUTLINE, width=5)
    md.rectangle((int(w * 0.51), wy1 + 12, wx2 - 12, wy2 - 12), fill=(44, 30, 22, 255), outline=OUTLINE, width=5)
    md.rectangle((wx1 - 12, int(h * 0.455), wx2 + 12, int(h * 0.472)), fill=(62, 42, 28, 255), outline=OUTLINE, width=5)
    # Simple wooden table with extinguished candle silhouette
    md.rectangle((0, int(h * 0.74), w, h), fill=(14, 12, 12, 255))
    md.rectangle((int(w * 0.14), int(h * 0.64), int(w * 0.86), int(h * 0.67)), fill=(48, 34, 24, 255), outline=OUTLINE, width=6)
    md.rectangle((int(w * 0.18), int(h * 0.67), int(w * 0.22), int(h * 0.78)), fill=(36, 24, 18, 255), outline=OUTLINE, width=4)
    md.rectangle((int(w * 0.78), int(h * 0.67), int(w * 0.82), int(h * 0.78)), fill=(36, 24, 18, 255), outline=OUTLINE, width=4)
    md.rectangle((int(w * 0.28), int(h * 0.60), int(w * 0.305), int(h * 0.64)), fill=(224, 212, 192, 255), outline=OUTLINE, width=3)

    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fgd = ImageDraw.Draw(fg, "RGBA")
    fgd.rectangle((0, 0, int(w * 0.04), h), fill=(6, 6, 10, 200))
    fgd.rectangle((int(w * 0.96), 0, w, h), fill=(6, 6, 10, 200))
    return far.convert("RGB"), mid, fg


def _build_tubuhan_sugarcane(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Dense moonlit sugarcane field (tubuhan) with muddy track & concrete milepost."""
    far = _vgrad(w, h, (10, 10, 22), (24, 18, 28)).convert("RGBA")
    far = _add_moon(far, int(w * 0.62), int(h * 0.19), int(w * 0.078), (220, 214, 240))
    fd = ImageDraw.Draw(far, "RGBA")
    for sx in range(-10, w + 20, 26):
        tilt = ((sx * 7) % 36) - 18
        fd.line((sx, int(h * 0.72), sx + tilt, int(h * 0.34)), fill=(16, 22, 24, 220), width=6)

    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    ground_y = int(h * 0.70)
    md.rectangle((0, ground_y, w, h), fill=(12, 12, 14, 255))
    md.polygon([(int(w * 0.40), ground_y), (int(w * 0.60), ground_y), (int(w * 0.88), h), (int(w * 0.12), h)], fill=(22, 18, 16, 255))
    # Towering sugarcane stalks lining both sides of track
    rng = np.random.default_rng(303)
    for sx in list(range(16, int(w * 0.36), 34)) + list(range(int(w * 0.64), w - 10, 34)):
        sway = int(rng.integers(-48, 48))
        top_y = int(rng.integers(int(h * 0.18), int(h * 0.38)))
        md.line((sx, ground_y + 28, sx + sway, top_y), fill=(22, 38, 30, 255), width=10)
        _draw_banana_leaf(md, (sx + sway * 0.5, top_y + 120), (sx + sway - 90, top_y + 40), 22, (16, 36, 28, 245), outline_w=3)
    # Weathered concrete barangay milepost
    mx = int(w * 0.70)
    md.rounded_rectangle((mx - 34, ground_y - 96, mx + 34, ground_y + 30), radius=12, fill=(104, 108, 118, 255), outline=OUTLINE, width=6)
    md.rectangle((mx - 22, ground_y - 54, mx + 22, ground_y - 42), fill=(36, 40, 48, 220))

    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fgd = ImageDraw.Draw(fg, "RGBA")
    for side_x, tip_x in ((-20, int(w * 0.24)), (w + 20, int(w * 0.76))):
        _draw_banana_leaf(fgd, (side_x, int(h * 0.58)), (tip_x, int(h * 0.28)), 34, (8, 18, 16, 245), outline_w=4)
    _add_rain_fg(fg, 145, 77, alpha=42)
    return far.convert("RGB"), mid, fg


def _build_highway_rusted_jeepney(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Foggy provincial highway with abandoned rusted Philippine jeepney."""
    far = _vgrad(w, h, (7, 11, 22), (24, 28, 42)).convert("RGBA")
    far = _add_moon(far, int(w * 0.28), int(h * 0.18), int(w * 0.068), (218, 228, 250))
    fd = ImageDraw.Draw(far, "RGBA")
    fd.polygon([(0, int(h * 0.56)), (int(w * 0.22), int(h * 0.47)), (int(w * 0.50), int(h * 0.54)), (int(w * 0.76), int(h * 0.45)), (w, int(h * 0.54)), (w, int(h * 0.66)), (0, int(h * 0.66))], fill=(10, 14, 24, 255))

    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    road_y = int(h * 0.64)
    md.rectangle((0, road_y, w, h), fill=(12, 15, 22, 255))
    md.polygon([(int(w * 0.42), road_y), (int(w * 0.58), road_y), (int(w * 0.96), h), (int(w * 0.04), h)], fill=(19, 23, 34, 255))
    for i in range(5):
        y1 = road_y + 38 + i * 110
        md.polygon([(w * 0.5 - 5 - i, y1), (w * 0.5 + 5 + i, y1), (w * 0.5 + 8 + i * 2, y1 + 52), (w * 0.5 - 8 - i * 2, y1 + 52)], fill=(214, 174, 82, 185))

    # Authentic weathered Philippine jeepney on road shoulder (540px wide, chrome grille, dual lamps, route crown)
    jx, jy = int(w * 0.08), road_y - 245
    jw = 540
    # Roof signboard crown & extended steel roof
    md.polygon([(jx + 148, jy + 52), (jx + 168, jy - 8), (jx + jw - 22, jy - 8), (jx + jw, jy + 52)], fill=(48, 42, 46, 255), outline=OUTLINE, width=7)
    md.rounded_rectangle((jx + 184, jy + 6, jx + 310, jy + 32), radius=6, fill=(132, 34, 42, 240), outline=OUTLINE, width=4)
    # Main lower body + rusted weathering streaks
    md.rounded_rectangle((jx + 104, jy + 56, jx + jw, jy + 228), radius=14, fill=(78, 42, 34, 255), outline=OUTLINE, width=7)
    md.line((jx + 114, jy + 150, jx + jw - 10, jy + 150), fill=(156, 166, 178, 175), width=7)  # stainless trim stripe
    md.line((jx + 114, jy + 164, jx + jw - 10, jy + 164), fill=(96, 106, 118, 140), width=4)
    for rx in (jx + 195, jx + 310, jx + 425):
        md.line((rx, jy + 170, rx - 6, jy + 220), fill=(46, 22, 18, 200), width=8)
    # Open passenger rear cab & vertical steel grab pillars
    md.rectangle((jx + 266, jy + 58, jx + jw - 16, jy + 128), fill=(10, 14, 22, 255), outline=OUTLINE, width=6)
    for gx in (jx + 332, jx + 402, jx + 472):
        md.line((gx, jy + 58, gx, jy + 128), fill=(68, 76, 90, 255), width=6)
    # Split angled windshield
    md.rectangle((jx + 156, jy + 58, jx + 246, jy + 128), fill=(16, 24, 38, 255), outline=OUTLINE, width=6)
    md.line((jx + 200, jy + 58, jx + 200, jy + 128), fill=OUTLINE, width=5)
    # Iconic long hood + stainless vertical grille slats + bumper
    md.polygon([(jx + 8, jy + 132), (jx + 156, jy + 118), (jx + 156, jy + 228), (jx + 8, jy + 228)], fill=(86, 46, 36, 255), outline=OUTLINE, width=7)
    md.rectangle((jx + 8, jy + 148, jx + 56, jy + 210), fill=(46, 52, 62, 255), outline=OUTLINE, width=5)
    for sx in range(jx + 16, jx + 52, 9):
        md.line((sx, jy + 150, sx, jy + 208), fill=(176, 188, 204, 210), width=3)
    md.rounded_rectangle((jx - 14, jy + 210, jx + 74, jy + 236), radius=6, fill=(108, 118, 130, 255), outline=OUTLINE, width=5)
    # Dual round headlamps (one dead cracked, one flickering dim amber)
    md.ellipse((jx + 2, jy + 146, jx + 28, jy + 172), fill=(26, 30, 38, 255), outline=OUTLINE, width=4)
    md.ellipse((jx + 2, jy + 182, jx + 28, jy + 208), fill=(255, 198, 92, 255), outline=OUTLINE, width=4)
    # Flat dark tires
    for tx in (jx + 112, jx + 422):
        md.ellipse((tx - 46, jy + 194, tx + 46, jy + 278), fill=(18, 20, 26, 255), outline=OUTLINE, width=7)
        md.ellipse((tx - 20, jy + 218, tx + 20, jy + 254), fill=(72, 78, 90, 255), outline=OUTLINE, width=4)
    # Dim flickering amber headlight beam on wet road
    beam = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(beam).polygon([(jx + 6, jy + 195), (0, jy + 90), (0, jy + 365)], fill=(255, 183, 3, 66))
    mid = Image.alpha_composite(mid, beam.filter(ImageFilter.GaussianBlur(radius=14)))

    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _add_rain_fg(fg, 150, 81, alpha=44)
    return far.convert("RGB"), mid, fg


def _build_cemetery_mist(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    far = _vgrad(w, h, (6, 9, 18), (18, 22, 34)).convert("RGBA")
    far = _add_moon(far, int(w * 0.50), int(h * 0.20), int(w * 0.088), (196, 218, 248))
    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    gy = int(h * 0.70)
    md.rectangle((0, gy, w, h), fill=(12, 15, 20, 255))
    # Stone mausoleum & crosses
    md.rectangle((int(w * 0.28), gy - 260, int(w * 0.72), gy + 16), fill=(32, 36, 46, 255), outline=OUTLINE, width=7)
    md.polygon([(int(w * 0.24), gy - 260), (int(w * 0.50), gy - 340), (int(w * 0.76), gy - 260)], fill=(40, 44, 56, 255), outline=OUTLINE, width=7)
    md.rounded_rectangle((int(w * 0.43), gy - 170, int(w * 0.57), gy + 16), radius=34, fill=(10, 12, 18, 255), outline=OUTLINE, width=5)
    for cx in (int(w * 0.14), int(w * 0.86)):
        md.rectangle((cx - 10, gy - 160, cx + 10, gy + 10), fill=(52, 58, 70, 255), outline=OUTLINE, width=4)
        md.rectangle((cx - 42, gy - 122, cx + 42, gy - 102), fill=(52, 58, 70, 255), outline=OUTLINE, width=4)
    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _add_rain_fg(fg, 100, 91, alpha=34)
    return far.convert("RGB"), mid, fg


def _build_abandoned_ward(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    far = _vgrad(w, h, (8, 14, 20), (14, 26, 30)).convert("RGBA")
    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    md.polygon([(0, 0), (int(w * 0.22), int(h * 0.22)), (int(w * 0.22), int(h * 0.74)), (0, h)], fill=(26, 34, 38, 255), outline=OUTLINE, width=6)
    md.polygon([(w, 0), (int(w * 0.78), int(h * 0.22)), (int(w * 0.78), int(h * 0.74)), (w, h)], fill=(26, 34, 38, 255), outline=OUTLINE, width=6)
    md.rectangle((int(w * 0.36), int(h * 0.26), int(w * 0.64), int(h * 0.30)), fill=(124, 232, 255, 210))
    md.polygon([(int(w * 0.22), int(h * 0.74)), (int(w * 0.78), int(h * 0.74)), (w, h), (0, h)], fill=(16, 22, 26, 255))
    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    return far.convert("RGB"), mid, fg


def _build_bedroom_kulambo(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    far = _vgrad(w, h, (8, 10, 20), (16, 18, 30)).convert("RGBA")
    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    md.rectangle((0, int(h * 0.72), w, h), fill=(18, 13, 10, 255))
    # Capiz-shell window ajar
    md.rectangle((int(w * 0.62), int(h * 0.28), int(w * 0.88), int(h * 0.50)), fill=(22, 36, 58, 255), outline=OUTLINE, width=8)
    # Wooden bed & draped mosquito net (kulambo)
    md.rectangle((int(w * 0.14), int(h * 0.60), int(w * 0.76), int(h * 0.74)), fill=(48, 32, 22, 255), outline=OUTLINE, width=6)
    md.polygon([(int(w * 0.18), int(h * 0.14)), (int(w * 0.72), int(h * 0.14)), (int(w * 0.78), int(h * 0.62)), (int(w * 0.12), int(h * 0.62))], fill=(182, 198, 220, 72), outline=(210, 224, 244, 135), width=4)
    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    return far.convert("RGB"), mid, fg


def _build_mangrove_river(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    far = _vgrad(w, h, (5, 10, 20), (14, 24, 34)).convert("RGBA")
    far = _add_moon(far, int(w * 0.52), int(h * 0.20), int(w * 0.082), (186, 222, 255))
    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    wy = int(h * 0.60)
    md.rectangle((0, wy, w, h), fill=(9, 18, 28, 255))
    # Bridge pilings & bangka outrigger silhouette
    md.rectangle((0, int(h * 0.48), w, int(h * 0.52)), fill=(30, 36, 46, 255), outline=OUTLINE, width=5)
    for px in (int(w * 0.22), int(w * 0.78)):
        md.rectangle((px - 22, int(h * 0.52), px + 22, h), fill=(22, 26, 36, 255), outline=OUTLINE, width=5)
    md.polygon([(int(w * 0.24), wy + 120), (int(w * 0.74), wy + 120), (int(w * 0.66), wy + 168), (int(w * 0.32), wy + 168)], fill=(34, 24, 18, 255), outline=OUTLINE, width=5)
    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _add_rain_fg(fg, 120, 104, alpha=38)
    return far.convert("RGB"), mid, fg


def _build_universal_custom_env(bg_name: str, w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Deterministic procedural 3-plane horror environment for ANY future custom bg_name."""
    low = bg_name.lower()
    seed = sum((i + 1) * ord(ch) for i, ch in enumerate(low))
    rng = np.random.default_rng(seed)
    sky_top = (8, 10, 22) if "water" not in low else (5, 12, 24)
    sky_bot = (24, 16, 26) if any(k in low for k in ("blood", "hell", "fire", "balete")) else (18, 26, 44)
    far = _vgrad(w, h, sky_top, sky_bot).convert("RGBA")
    far = _add_moon(far, int(w * rng.uniform(0.28, 0.74)), int(h * rng.uniform(0.14, 0.24)), int(w * 0.068))
    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    gy = int(h * 0.68)
    md.rectangle((0, gy, w, h), fill=(11, 14, 22, 255))
    if any(k in low for k in ("house", "room", "hut", "wall", "door", "school")):
        for wx in range(0, w, 72):
            md.rectangle((wx, 0, wx + 66, gy), fill=(26, 24, 30, 255), outline=OUTLINE, width=3)
    else:
        for _ in range(7):
            tx = int(rng.integers(40, w - 40))
            tw = int(rng.integers(22, 54))
            md.rectangle((tx, int(h * 0.26), tx + tw, gy + 20), fill=(14, 22, 24, 245), outline=OUTLINE, width=4)
    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _add_rain_fg(fg, 125, seed % 997, alpha=38)
    return far.convert("RGB"), mid, fg


_BUILDERS = {
    "barangay_street_lantern.png": _build_barangay_street,
    "sari_sari_midnight.png": _build_sari_sari,
    "barred_steel_window.png": _build_barred_steel_window,
    "nipa_hut_tin_roof.png": _build_nipa_hut_tin_roof,
    "tin_ceiling_closeup.png": _build_tin_ceiling_closeup,
    "banana_grove_moonlit.png": _build_banana_grove_moonlit,
    "bunker_radio_room.png": _build_provincial_safehouse,
    "tubuhan_sugarcane_field.png": _build_tubuhan_sugarcane,
    "highway_rusted_jeepney.png": _build_highway_rusted_jeepney,
    "cemetery_mausoleum_mist.png": _build_cemetery_mist,
    "abandoned_ward_corridor.png": _build_abandoned_ward,
    "provincial_bedroom_kulambo.png": _build_bedroom_kulambo,
    "mangrove_river_bridge.png": _build_mangrove_river,
}


def _build_abandoned_bus_interior(w: int, h: int) -> tuple[Image.Image, Image.Image, Image.Image]:
    """3-plane parallax interior of a dark rusted Philippine provincial bus at 3 AM."""
    far = _vgrad(w, h, (8, 12, 22), (20, 28, 44)).convert("RGBA")
    fd = ImageDraw.Draw(far, "RGBA")
    far = _add_moon(far, int(w * 0.56), int(h * 0.34), int(w * 0.068))
    fd = ImageDraw.Draw(far, "RGBA")
    # Distant misty pine/banana silhouettes outside rear emergency window
    for x in range(0, w, 90):
        fd.ellipse((x - 60, int(h * 0.42), x + 80, int(h * 0.58)), fill=(10, 16, 26, 235))

    mid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(mid, "RGBA")
    # Curved rusted bus walls & ceiling shell
    md.rectangle((0, 0, w, int(h * 0.25)), fill=(28, 30, 36, 255))
    md.polygon([(0, int(h * 0.24)), (int(w * 0.20), int(h * 0.30)), (int(w * 0.20), int(h * 0.62)), (0, int(h * 0.78))], fill=(34, 32, 34, 255), outline=OUTLINE, width=6)
    md.polygon([(w, int(h * 0.24)), (int(w * 0.80), int(h * 0.30)), (int(w * 0.80), int(h * 0.62)), (w, int(h * 0.78))], fill=(34, 32, 34, 255), outline=OUTLINE, width=6)
    # Rear emergency window frame (transparent aperture reveals moonlit far plane!)
    wx1, wy1, wx2, wy2 = int(w * 0.22), int(h * 0.30), int(w * 0.78), int(h * 0.52)
    md.rectangle((wx1, wy1, wx2, wy2), outline=(18, 20, 26, 255), width=14)
    md.line((wx1 + 60, wy1 + 40, wx1 + 190, wy2 - 30), fill=(182, 208, 238, 90), width=4)
    md.line((wx2 - 80, wy1 + 20, wx2 - 170, wy2 - 50), fill=(182, 208, 238, 80), width=3)
    # Overhead metal luggage racks + handrail pipes
    for side in (-1, 1):
        cx = w * 0.5
        md.line((cx + side * w * 0.44, int(h * 0.14), cx + side * w * 0.28, int(h * 0.29)), fill=(62, 66, 74, 255), width=10)
        md.line((cx + side * w * 0.34, int(h * 0.12), cx + side * w * 0.22, int(h * 0.29)), fill=(52, 54, 60, 255), width=8)
    # Warm amber ceiling dome lamp glow
    lamp_halo = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    lhd = ImageDraw.Draw(lamp_halo)
    lhd.ellipse((w * 0.5 - 240, int(h * 0.08), w * 0.5 + 240, int(h * 0.38)), fill=(255, 198, 96, 62))
    mid = Image.alpha_composite(mid, lamp_halo.filter(ImageFilter.GaussianBlur(28)))
    md = ImageDraw.Draw(mid, "RGBA")
    md.rounded_rectangle((int(w * 0.43), int(h * 0.17), int(w * 0.57), int(h * 0.21)), radius=14, fill=(255, 224, 148, 255), outline=OUTLINE, width=6)

    # Wet center aisle floor with amber puddle reflection
    md.rectangle((0, int(h * 0.60), w, h), fill=(16, 18, 24, 255))
    md.polygon([(int(w * 0.35), int(h * 0.60)), (int(w * 0.65), int(h * 0.60)), (int(w * 0.88), h), (int(w * 0.12), h)], fill=(24, 28, 36, 255), outline=OUTLINE, width=4)
    for ri in range(6):
        py = int(h * (0.64 + ri * 0.055))
        pw = int(70 + ri * 38)
        md.ellipse((int(w * 0.5 - pw), py, int(w * 0.5 + pw), py + 24), fill=(255, 196, 102, max(16, 48 - ri * 5)))

    # Perspective torn vinyl bus seat rows (left & right of open center aisle!)
    for row in range(3):
        sc = 0.65 + row * 0.22
        ry = int(h * (0.52 + row * 0.09))
        sw = int(w * 0.24 * sc)
        sh = int(h * 0.16 * sc)
        md.rounded_rectangle((int(w * 0.12), ry, int(w * 0.12) + sw, ry + sh), radius=18, fill=(58, 66, 62, 255), outline=OUTLINE, width=6)
        md.rounded_rectangle((int(w * 0.88) - sw, ry, int(w * 0.88), ry + sh), radius=18, fill=(58, 66, 62, 255), outline=OUTLINE, width=6)
        # Torn foam patch
        md.polygon([(int(w * 0.16), ry + 26), (int(w * 0.21), ry + 48), (int(w * 0.18), ry + 84)], fill=(122, 92, 62, 255))

    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fgd = ImageDraw.Draw(fg, "RGBA")
    # Dark outer seat-back silhouettes framing far left & right edges (center aisle stays clean!)
    fgd.rounded_rectangle((-30, int(h * 0.66), int(w * 0.16), h + 20), radius=34, fill=(10, 12, 18, 245))
    fgd.rounded_rectangle((int(w * 0.84), int(h * 0.66), w + 30, h + 20), radius=34, fill=(10, 12, 18, 245))
    _add_rain_fg(fg, 120, 91, alpha=38)
    return far.convert("RGB"), mid, fg


_BUILDERS["abandoned_bus_interior.png"] = _build_abandoned_bus_interior


def load_or_build_parallax_planes(
    bg_name: str,
    bg_dir: Path,
    over_w: int,
    over_h: int,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Return (far_rgb, mid_rgba, fg_rgba) at overscaled dimensions for 3-plane parallax."""
    builder = _BUILDERS.get(bg_name)
    if builder is not None:
        return builder(over_w, over_h)

    bg_path = bg_dir / bg_name
    if bg_path.is_file():
        with Image.open(bg_path) as raw:
            base = raw.convert("RGB").resize((over_w, over_h), Image.Resampling.LANCZOS)
        empty_mid = Image.new("RGBA", (over_w, over_h), (0, 0, 0, 0))
        fg = Image.new("RGBA", (over_w, over_h), (0, 0, 0, 0))
        _add_rain_fg(fg, 110, 19, alpha=34)
        return base, empty_mid, fg
    return _build_universal_custom_env(bg_name, over_w, over_h)


def ensure_single_background_png(bg_name: str, bg_dir: Path, force: bool = False) -> bool:
    """Composite and write 1080x1920 static PNG on demand for ANY custom bg_name."""
    bg_dir.mkdir(parents=True, exist_ok=True)
    target = bg_dir / bg_name
    if target.exists() and not force:
        return False
    builder = _BUILDERS.get(bg_name, lambda ww, hh: _build_universal_custom_env(bg_name, ww, hh))
    far_rgb, mid_rgba, fg_rgba = builder(VIDEO_WIDTH, VIDEO_HEIGHT)
    comp = far_rgb.convert("RGBA")
    comp.alpha_composite(mid_rgba, (0, 0))
    comp.alpha_composite(fg_rgba, (0, 0))
    comp.convert("RGB").save(target, "PNG", optimize=True)
    return True


def seed_background_pngs(bg_dir: Path, force: bool = False) -> list[str]:
    """Composite and save 1080x1920 static PNG previews for Gate 1 & UI thumbnails."""
    written: list[str] = []
    for name in _BUILDERS:
        if ensure_single_background_png(name, bg_dir, force=force):
            written.append(name)
    return written


def draw_tin_tear_open_overlay(
    canvas: Image.Image,
    event_dt: float,
    width: int = VIDEO_WIDTH,
    height: int = VIDEO_HEIGHT,
) -> Image.Image:
    """Animate claws scraping corrugated tin, sparks/dust, then ripping open to moonlight + red glow."""
    if event_dt < -0.55:
        return canvas

    cx = width * 0.5
    seam_y = height * 0.21
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    if event_dt < 0.0:
        # Pre-breach: 3 metallic claws punching & dragging downward with sparks
        p = max(0.0, min(1.0, (event_dt + 0.55) / 0.55))
        tear_len = 190 * p
        for off in (-42, 0, 42):
            d.line((cx + off, seam_y - 34, cx + off * 1.15, seam_y + tear_len), fill=(10, 8, 12, 245), width=12)
            d.line((cx + off + 3, seam_y - 32, cx + off * 1.15 + 3, seam_y + tear_len), fill=(255, 198, 92, 235), width=4)
        # Sparks & falling rust dust
        rng = np.random.default_rng(int(p * 1000) + 7)
        for _ in range(18):
            sx = cx + float(rng.uniform(-90, 90))
            sy = seam_y + tear_len + float(rng.uniform(-20, 110))
            d.ellipse((sx - 3, sy - 3, sx + 3, sy + 3), fill=(255, 214, 112, 220))
        return Image.alpha_composite(canvas, layer)

    # Breach opened: ease-out widening gap with curled jagged sheet-metal teeth + light shaft
    p_open = min(1.0, event_dt / 0.28)
    ease = 1.0 - (1.0 - p_open) ** 3
    half_w = 18 + 245 * ease
    half_h = 26 + 150 * ease

    # Volumetric moonlight + crimson warning backlight cone (1/4-res blur = ~20x faster!)
    pulse = 0.85 + 0.15 * math.sin(event_dt * 12.0)
    qw, qh = max(1, width // 4), max(1, height // 4)
    cone_q = Image.new("RGBA", (qw, qh), (0, 0, 0, 0))
    cd = ImageDraw.Draw(cone_q)
    cd.polygon(
        [
            ((cx - half_w * 0.8) * 0.25, (seam_y + half_h * 0.2) * 0.25),
            ((cx + half_w * 0.8) * 0.25, (seam_y + half_h * 0.2) * 0.25),
            ((cx + width * 0.46) * 0.25, (height * 0.82) * 0.25),
            ((cx - width * 0.46) * 0.25, (height * 0.82) * 0.25),
        ],
        fill=(182, 212, 255, int(68 * ease)),
    )
    cd.polygon(
        [
            ((cx - half_w * 0.55) * 0.25, seam_y * 0.25),
            ((cx + half_w * 0.55) * 0.25, seam_y * 0.25),
            ((cx + width * 0.34) * 0.25, (height * 0.72) * 0.25),
            ((cx - width * 0.34) * 0.25, (height * 0.72) * 0.25),
        ],
        fill=(230, 57, 70, int(92 * ease * pulse)),
    )
    cone_full = cone_q.filter(ImageFilter.GaussianBlur(radius=6)).resize((width, height), Image.Resampling.BILINEAR)
    canvas = Image.alpha_composite(canvas, cone_full)

    # Ripped sky aperture
    gap_pts = [
        (cx - half_w, seam_y - 6),
        (cx - half_w * 0.52, seam_y - half_h * 0.72),
        (cx + half_w * 0.08, seam_y - half_h * 0.84),
        (cx + half_w * 0.56, seam_y - half_h * 0.68),
        (cx + half_w, seam_y - 4),
        (cx + half_w * 0.62, seam_y + half_h * 0.74),
        (cx - half_w * 0.06, seam_y + half_h * 0.88),
        (cx - half_w * 0.60, seam_y + half_h * 0.70),
    ]
    d.polygon(gap_pts, fill=(14, 24, 48, 255), outline=(230, 57, 70, 210), width=5)

    # Curled jagged tin roof edges around breach
    for i in range(0, len(gap_pts)):
        x1, y1 = gap_pts[i]
        x2, y2 = gap_pts[(i + 1) % len(gap_pts)]
        mx = (x1 + x2) * 0.5
        my = (y1 + y2) * 0.5 + (14 if i >= 4 else -14)
        d.polygon([(x1, y1), (mx, my), (x2, y2)], fill=(54, 62, 78, 255), outline=OUTLINE, width=4)

    # Falling tin debris / dust motes
    rng = np.random.default_rng(int(event_dt * 100) + 19)
    for _ in range(16):
        dx = cx + float(rng.uniform(-half_w, half_w))
        dy = seam_y + float(rng.uniform(0, min(640, event_dt * 420.0 + 40)))
        d.ellipse((dx - 4, dy - 4, dx + 4, dy + 4), fill=(210, 220, 238, 175))

    return Image.alpha_composite(canvas, layer)
