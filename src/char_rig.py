"""Procedural minimalist dark-vector character & Philippine folklore rigging engine.

Keeps the core dark-vector horror aesthetic (thick #0A0C12 outlines, deep
midnight-navy/slate/maroon palette, crisp geometric forms) while adding:
- Grounded shoulders, tapered torsos, and articulated layered arms + hands.
- Redesigned Maria (NO headset, NO dark chin/neck beard shape, clear hair silhouette).
- Redesigned Juan (NO oversized dark circle behind head).
- Barangay survival props: kerosene lantern (lit/snuffed + smoke), flashlight,
  burlap salt pouch (asin), raised warning hand.
- Dynamic facial acting: eye-tracking, pupil shrink, brow tilt, terror jitter,
  and 4-shape amplitude mouth strictly gated to in-universe speech.
- Upgraded Manananggal vector rig: asymmetric ragged bat wings, jagged hanging
  hair, hollow glowing pale-yellow/crimson predator eyes (NO frown), elongated
  3-clawed reaching hands, and jagged severed torso fading into drifting mist.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.schema import EyeTarget, ExpressionType, PropType

OUTLINE = (10, 12, 18, 255)
HUMAN_W, HUMAN_H = 580, 980
MONSTER_W, MONSTER_H = 760, 1040

_GLOW_CACHE: dict[tuple[int, tuple[int, int, int], int], Image.Image] = {}


def _get_radial_glow(radius: int, rgb: tuple[int, int, int], peak_alpha: int) -> Image.Image:
    """Pre-baked cached radial glow sprite (eliminates per-frame GaussianBlur!)."""
    key = (radius, rgb, peak_alpha)
    cached = _GLOW_CACHE.get(key)
    if cached is not None:
        return cached
    size = radius * 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = radius - 0.5
    dist2 = ((xx - cx) ** 2 + (yy - cx) ** 2) / max(1.0, float(radius * radius))
    alpha = np.clip(np.exp(-dist2 * 2.8) * float(peak_alpha) * (dist2 <= 1.0), 0, 255).astype(np.uint8)
    arr = np.empty((size, size, 4), dtype=np.uint8)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3] = rgb[0], rgb[1], rgb[2], alpha
    sprite = Image.fromarray(arr, mode="RGBA")
    _GLOW_CACHE[key] = sprite
    return sprite


def normalize_expression(expr: str) -> str:
    e = expr.lower().strip()
    if e == "scared":
        return "wide_panic"
    if e == "alert":
        return "dread"
    if e in ("neutral", "dread", "wide_panic", "whisper_tense"):
        return e
    return "neutral"


def _draw_capsule_solid(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    radius: float,
    color: tuple[int, int, int, int],
) -> None:
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    draw.ellipse((p1[0] - radius, p1[1] - radius, p1[0] + radius, p1[1] + radius), fill=color)
    draw.ellipse((p2[0] - radius, p2[1] - radius, p2[0] + radius, p2[1] + radius), fill=color)
    if length < 1e-3:
        return
    nx = -dy / length
    ny = dx / length
    quad = [
        (p1[0] + nx * radius, p1[1] + ny * radius),
        (p2[0] + nx * radius, p2[1] + ny * radius),
        (p2[0] - nx * radius, p2[1] - ny * radius),
        (p1[0] - nx * radius, p1[1] - ny * radius),
    ]
    draw.polygon(quad, fill=color)


def _draw_bent_arm(
    draw: ImageDraw.ImageDraw,
    sh: tuple[float, float],
    el: tuple[float, float],
    wr: tuple[float, float],
    w_upper: float,
    w_fore: float,
    fill: tuple[int, int, int, int],
    outline_w: int = 7,
    outline: tuple[int, int, int, int] = OUTLINE,
) -> None:
    """Seamless 2-pass bent sleeve/arm (all outlines first, then fills — zero elbow rings!)."""
    ru = w_upper * 0.5
    rf = w_fore * 0.5
    _draw_capsule_solid(draw, sh, el, ru + outline_w, outline)
    _draw_capsule_solid(draw, el, wr, rf + outline_w, outline)
    _draw_capsule_solid(draw, sh, el, ru, fill)
    _draw_capsule_solid(draw, el, wr, rf, fill)


def _draw_capsule(
    draw: ImageDraw.ImageDraw,
    p1: tuple[float, float],
    p2: tuple[float, float],
    width: float,
    fill: tuple[int, int, int, int],
    outline_w: int = 7,
    outline: tuple[int, int, int, int] = OUTLINE,
) -> None:
    """Draw a clean thick-outlined rounded limb segment from p1 to p2."""
    r_in = width * 0.5
    _draw_capsule_solid(draw, p1, p2, r_in + outline_w * 0.65, outline)
    _draw_capsule_solid(draw, p1, p2, r_in, fill)


def _draw_kerosene_lantern(
    img: Image.Image,
    hand_pos: tuple[float, float],
    lit: bool,
    t: float,
    smoke_alpha: float = 0.0,
) -> Image.Image:
    """Draw a provincial glass kerosene lantern (gasera) held at hand_pos."""
    hx, hy = hand_pos
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # Wire bail handle
    d.arc((hx - 32, hy - 8, hx + 32, hy + 56), start=190, end=350, fill=(68, 74, 86, 255), width=5)
    # Lantern cap & frame
    top_y = hy + 30
    d.polygon([(hx - 30, top_y + 18), (hx - 14, top_y), (hx + 14, top_y), (hx + 30, top_y + 18)], fill=(44, 48, 58, 255), outline=OUTLINE, width=4)
    # Glass chimney
    if lit:
        flicker = 0.85 + 0.15 * math.sin(t * 19.0) * math.cos(t * 11.3)
        glass_fill = (255, int(206 * flicker + 28), 108, 245)
    else:
        glass_fill = (32, 42, 58, 225)
    d.rounded_rectangle((hx - 24, top_y + 18, hx + 24, top_y + 92), radius=10, fill=glass_fill, outline=OUTLINE, width=5)
    # Wire cage guards
    d.line((hx - 28, top_y + 20, hx - 28, top_y + 92), fill=(22, 26, 34, 255), width=4)
    d.line((hx + 28, top_y + 20, hx + 28, top_y + 92), fill=(22, 26, 34, 255), width=4)
    d.line((hx - 28, top_y + 56, hx + 28, top_y + 56), fill=(22, 26, 34, 255), width=3)
    # Brass/iron fuel tank base
    d.rounded_rectangle((hx - 36, top_y + 88, hx + 36, top_y + 122), radius=12, fill=(72, 56, 40, 255), outline=OUTLINE, width=5)
    d.line((hx - 24, top_y + 98, hx + 24, top_y + 98), fill=(116, 92, 62, 200), width=3)

    if lit:
        sway = math.sin(t * 15.0) * 3.0
        fh = 26 + 6 * math.sin(t * 23.0)
        d.polygon([(hx - 9, top_y + 78), (hx + sway, top_y + 78 - fh), (hx + 9, top_y + 78)], fill=(255, 168, 48, 255))
        d.ellipse((hx - 5, top_y + 62, hx + 5, top_y + 78), fill=(255, 248, 210, 255))
        # Cached warm radial glow (quantized radius = max 2 cache entries, zero GaussianBlur!)
        glow_r = 116 if math.sin(t * 17.0) >= 0.0 else 108
        glow_sp = _get_radial_glow(glow_r, (255, 192, 82), 118)
        img.alpha_composite(glow_sp, (int(hx - glow_r), int(top_y + 52 - glow_r)))
    elif smoke_alpha > 0.02:
        pts = [
            (hx + math.sin(t * 4.0 + i * 0.7) * (5 + i * 3.2), top_y - i * 16)
            for i in range(6)
        ]
        sa = int(min(180, smoke_alpha * 160))
        d.line(pts, fill=(175, 188, 206, sa), width=5)

    return Image.alpha_composite(img, layer)


def _draw_flashlight(
    draw: ImageDraw.ImageDraw,
    hand_pos: tuple[float, float],
    t: float,
) -> None:
    hx, hy = hand_pos
    ang = math.radians(-16.0 + math.sin(t * 2.1) * 9.0)
    ca, sa = math.cos(ang), math.sin(ang)
    p1 = (hx - ca * 18, hy - sa * 18)
    p2 = (hx + ca * 56, hy + sa * 56)
    _draw_capsule(draw, p1, p2, 22, (46, 54, 66, 255), outline_w=5)
    # Bezel head
    px = p2[0] + ca * 8
    py = p2[1] + sa * 8
    draw.ellipse((px - 18, py - 18, px + 18, py + 18), fill=(62, 72, 86, 255), outline=OUTLINE, width=5)
    draw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=(255, 244, 198, 245))


def _draw_salt_pouch(draw: ImageDraw.ImageDraw, hand_pos: tuple[float, float]) -> None:
    hx, hy = hand_pos
    # Tied burlap asin pouch with sparkling white salt crystals peeking at top
    draw.polygon(
        [(hx - 18, hy - 26), (hx - 4, hy - 44), (hx + 12, hy - 34), (hx + 22, hy - 26)],
        fill=(242, 246, 252, 255),
        outline=OUTLINE,
        width=4,
    )
    draw.ellipse((hx - 34, hy - 18, hx + 34, hy + 52), fill=(154, 118, 82, 255), outline=OUTLINE, width=5)
    draw.line((hx - 20, hy - 12, hx + 20, hy - 12), fill=(88, 52, 34, 255), width=6)
    # Salt crystals sparkle
    for sx, sy in ((hx - 8, hy - 32), (hx + 4, hy - 36), (hx + 10, hy - 28)):
        draw.ellipse((sx - 3, sy - 3, sx + 3, sy + 3), fill=(255, 255, 255, 255))


_FEMALE_SURVIVORS = {"maria", "clara", "ana", "elena", "rosa", "nina", "lola", "bea", "joy", "grace"}
_SURVIVOR_PALETTES = [
    ((53, 79, 62, 255), (34, 52, 40, 255), (242, 198, 102, 255)),   # olive-drab
    ((38, 78, 88, 255), (24, 50, 58, 255), (124, 232, 255, 255)),   # slate-teal
    ((110, 59, 40, 255), (72, 36, 24, 255), (245, 178, 72, 255)),   # rust-ochre
    ((62, 50, 75, 255), (40, 32, 50, 255), (228, 186, 120, 255)),   # charcoal-plum
    ((36, 62, 94, 255), (21, 38, 60, 255), (242, 178, 72, 255)),    # midnight-navy
    ((122, 46, 62, 255), (78, 28, 40, 255), (228, 186, 120, 255)),  # deep-maroon
]


_MALE_PALETTES = [
    ((36, 62, 94, 255), (21, 38, 60, 255), (242, 178, 72, 255)),   # midnight-navy
    ((53, 79, 62, 255), (34, 52, 40, 255), (242, 198, 102, 255)),  # olive-drab
    ((110, 68, 39, 255), (72, 44, 26, 255), (245, 178, 72, 255)),  # rust-tan
    ((46, 55, 68, 255), (30, 36, 46, 255), (124, 232, 255, 255)),  # charcoal-slate
]
_FEMALE_PALETTES = [
    ((122, 46, 62, 255), (78, 28, 40, 255), (228, 186, 120, 255)),  # deep-maroon
    ((34, 80, 94, 255), (20, 52, 62, 255), (124, 232, 255, 255)),   # teal-indigo
    ((74, 46, 86, 255), (48, 30, 58, 255), (242, 186, 128, 255)),   # plum-noir
    ((36, 75, 62, 255), (22, 48, 40, 255), (242, 198, 102, 255)),   # forest-emerald
]


def _human_palette_for_id(char_id: str) -> tuple[bool, tuple, tuple, tuple, tuple, tuple, tuple, tuple, tuple]:
    cid = char_id.lower().strip()
    if cid == "juan":
        return (False, *_MALE_PALETTES[0][:2], (22, 26, 36, 255), _MALE_PALETTES[0][2], (206, 158, 122, 255), (164, 118, 86, 255), (20, 19, 25, 255), (124, 232, 255, 92))
    if cid == "pedro":
        return (False, *_MALE_PALETTES[1][:2], (24, 28, 34, 255), _MALE_PALETTES[1][2], (196, 146, 112, 255), (154, 110, 80, 255), (24, 20, 20, 255), (242, 198, 102, 92))
    if cid == "maria":
        return (True, *_FEMALE_PALETTES[0][:2], (28, 34, 48, 255), _FEMALE_PALETTES[0][2], (216, 170, 138, 255), (172, 128, 98, 255), (28, 20, 24, 255), (255, 196, 128, 96))
    if cid == "clara":
        return (True, *_FEMALE_PALETTES[1][:2], (22, 28, 38, 255), _FEMALE_PALETTES[1][2], (218, 172, 140, 255), (174, 130, 100, 255), (22, 18, 24, 255), (124, 232, 255, 96))
    is_fem = cid in _FEMALE_SURVIVORS or (cid.endswith(("a", "ia", "na", "ra")) and cid not in ("joshua", "kuya"))
    hval = sum((i + 1) * ord(ch) for i, ch in enumerate(cid))
    pool = _FEMALE_PALETTES if is_fem else _MALE_PALETTES
    coat, coat_dark, accent = pool[hval % len(pool)]
    skin_tone = [(208, 160, 124, 255), (218, 172, 140, 255), (192, 142, 108, 255)][hval % 3]
    skin_sh = (max(0, skin_tone[0] - 42), max(0, skin_tone[1] - 40), max(0, skin_tone[2] - 36), 255)
    hair_col = [(20, 18, 24, 255), (30, 22, 22, 255), (24, 24, 30, 255)][hval % 3]
    return (is_fem, coat, coat_dark, (24, 28, 38, 255), accent, skin_tone, skin_sh, hair_col, (accent[0], accent[1], accent[2], 92))


def _render_human_rig(
    char_id: str,
    expression: ExpressionType,
    eye_target: EyeTarget,
    prop: PropType,
    mouth_amp: float,
    is_speaking_in_universe: bool,
    blink: bool,
    time_sec: float,
    smoke_alpha: float = 0.0,
) -> Image.Image:
    w, h = HUMAN_W, HUMAN_H
    expr = normalize_expression(expression)
    is_female, coat, coat_dark, inner_shirt, accent, skin, skin_shadow, hair, rim = _human_palette_for_id(char_id)
    phase = 0.0 if not is_female else 1.7
    breath = math.sin(time_sec * 2.25 + phase)

    # Terror jitter on wide_panic
    jx = math.sin(time_sec * 47.0) * 2.4 if expr == "wide_panic" else (math.sin(time_sec * 18.0) * 0.8 if expr == "whisper_tense" else 0.0)
    jy = math.cos(time_sec * 53.0) * 1.8 if expr == "wide_panic" else 0.0
    bob = breath * 4.5 + jy
    cx = w * 0.5 + jx

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    # 1. Female back hair (side-swept loose ponytail strictly BEHIND head/shoulders)
    if is_female:
        sway = math.sin(time_sec * 1.9 + phase) * 5.0
        # Back shoulder-length volume framing high sides of head/ears only
        draw.polygon(
            [
                (cx - 122, 182 + bob),
                (cx - 144 + sway * 0.4, 348 + bob),
                (cx - 118 + sway * 0.5, 434 + bob),
                (cx - 88, 382 + bob),
                (cx - 72, 260 + bob),
            ],
            fill=hair,
            outline=OUTLINE,
            width=7,
        )
        # Side-swept loose ponytail falling behind right shoulder
        draw.polygon(
            [
                (cx + 82, 182 + bob),
                (cx + 138, 230 + bob),
                (cx + 172 + sway, 376 + bob),
                (cx + 148 + sway, 512 + bob),
                (cx + 102 + sway * 0.6, 486 + bob),
                (cx + 108, 348 + bob),
                (cx + 76, 260 + bob),
            ],
            fill=hair,
            outline=OUTLINE,
            width=7,
        )
        # Small hair-tie band on ponytail
        draw.rounded_rectangle((cx + 104, 254 + bob, cx + 138, 274 + bob), radius=8, fill=accent, outline=OUTLINE, width=4)

    # 2. Grounded Lower Torso & Shoulders (proper silhouette, NOT an armless pill)
    torso_top = 418 + bob
    sh_l = (cx - 128, torso_top + 38)
    sh_r = (cx + 128, torso_top + 38)

    # Compute arm joints per prop
    if prop in ("lantern", "lantern_off"):
        l_el, l_ha = (cx - 156, torso_top + 168), (cx - 128, torso_top + 278)
        r_el, r_ha = (cx + 166, torso_top + 150), (cx + 148, torso_top + 82 + breath * 3.0)
    elif prop == "flashlight":
        l_el, l_ha = (cx - 154, torso_top + 170), (cx - 124, torso_top + 286)
        r_el, r_ha = (cx + 162, torso_top + 162), (cx + 178, torso_top + 96 + math.sin(time_sec * 2.1) * 8.0)
    elif prop == "salt_pouch":
        l_el, l_ha = (cx - 152, torso_top + 166), (cx - 56, torso_top + 186)
        r_el, r_ha = (cx + 152, torso_top + 166), (cx + 58, torso_top + 184)
    elif prop == "warning_hand":
        l_el, l_ha = (cx - 154, torso_top + 176), (cx - 130, torso_top + 292)
        r_el, r_ha = (cx + 146, torso_top + 152), (cx + 68, torso_top + 48 + math.sin(time_sec * 5.0) * 2.5)
    else:
        l_el, l_ha = (cx - 160, torso_top + 168), (cx - 144, torso_top + 306)
        r_el, r_ha = (cx + 160, torso_top + 168), (cx + 144, torso_top + 306)

    # Grounded contact shadow + dark trousers + boots (fixes floating waist-cut!)
    draw.ellipse((cx - 138, 926, cx + 138, 968), fill=(4, 6, 12, 142))
    pants_col = (20, 24, 34, 255)
    boot_col = (14, 16, 22, 255)
    _draw_capsule(draw, (cx - 56, 780), (cx - 60, 926), 56, pants_col, outline_w=6)
    _draw_capsule(draw, (cx + 56, 780), (cx + 60, 926), 56, pants_col, outline_w=6)
    draw.rounded_rectangle((cx - 98, 916, cx - 24, 956), radius=14, fill=boot_col, outline=OUTLINE, width=6)
    draw.rounded_rectangle((cx + 24, 916, cx + 98, 956), radius=14, fill=boot_col, outline=OUTLINE, width=6)

    # Back/left arm behind torso rim (seamless 2-pass bent sleeve)
    _draw_bent_arm(draw, sh_l, l_el, l_ha, 54, 44, coat_dark, outline_w=6)
    draw.ellipse((l_ha[0] - 24, l_ha[1] - 22, l_ha[0] + 24, l_ha[1] + 22), fill=skin, outline=OUTLINE, width=6)

    # Tapered grounded torso ending naturally at jacket hem (y=812) with center vent
    torso_poly = [
        (cx - 134, torso_top + 24),
        (cx - 72, torso_top - 4),
        (cx + 72, torso_top - 4),
        (cx + 134, torso_top + 24),
        (cx + 138, 814),
        (cx + 10, 814),
        (cx, 796),
        (cx - 10, 814),
        (cx - 138, 814),
    ]
    draw.polygon(torso_poly, fill=coat, outline=OUTLINE, width=8)

    # Inner shirt & lapels
    draw.polygon([(cx - 56, torso_top - 2), (cx, torso_top + 132), (cx + 56, torso_top - 2)], fill=inner_shirt, outline=OUTLINE, width=6)
    draw.polygon([(cx - 58, torso_top - 4), (cx - 102, torso_top + 96), (cx - 28, torso_top + 138), (cx, torso_top + 132)], fill=coat_dark, outline=OUTLINE, width=5)
    draw.polygon([(cx + 58, torso_top - 4), (cx + 102, torso_top + 96), (cx + 28, torso_top + 138), (cx, torso_top + 132)], fill=coat_dark, outline=OUTLINE, width=5)
    draw.line((cx, torso_top + 132, cx, 796), fill=OUTLINE, width=7)

    if not is_female:
        # Provincial rain jacket chest pocket & shoulder strap
        draw.rounded_rectangle((cx - 94, torso_top + 168, cx - 34, torso_top + 214), radius=8, fill=coat_dark, outline=OUTLINE, width=4)
        draw.line((cx - 90, torso_top + 182, cx - 38, torso_top + 182), fill=accent, width=5)
        # Subtle zipper tab
        draw.rounded_rectangle((cx + 8, torso_top + 160, cx + 24, torso_top + 190), radius=4, fill=accent, outline=OUTLINE, width=3)
    else:
        # Cardigan buttons & hem seam (3 buttons stay cleanly above jacket hem vent!)
        for bi in range(3):
            by = torso_top + 178 + bi * 66
            draw.ellipse((cx - 9, by - 9, cx + 9, by + 9), fill=coat_dark, outline=OUTLINE, width=4)
        draw.line((cx - 104, torso_top + 290, cx - 36, torso_top + 290), fill=coat_dark, width=6)
        draw.line((cx + 36, torso_top + 290, cx + 104, torso_top + 290), fill=coat_dark, width=6)

    # 3. Clean Neck & Defined Head (NO beard-like dark block behind neck!)
    neck_y = 352 + bob
    draw.rounded_rectangle((cx - 38, neck_y, cx + 38, torso_top + 36), radius=14, fill=skin, outline=OUTLINE, width=6)
    # Soft under-chin shadow crescent strictly at top of neck
    draw.pieslice((cx - 36, neck_y - 10, cx + 36, neck_y + 38), start=0, end=180, fill=skin_shadow)

    # Ears
    draw.ellipse((cx - 134, 218 + bob, cx - 94, 286 + bob), fill=skin, outline=OUTLINE, width=6)
    draw.ellipse((cx + 94, 218 + bob, cx + 134, 286 + bob), fill=skin, outline=OUTLINE, width=6)

    # Face contour (clean tapered oval jaw)
    face_box = (cx - 110, 114 + bob, cx + 110, 384 + bob)
    draw.ellipse(face_box, fill=skin, outline=OUTLINE, width=7)

    # Crisp rim light on cheek/jaw edge
    draw.arc((cx - 106, 118 + bob, cx + 106, 380 + bob), start=300, end=42, fill=rim, width=5)

    # Hair crown & natural bangs
    if not is_female:
        draw.pieslice((cx - 118, 92 + bob, cx + 118, 282 + bob), start=172, end=368, fill=hair, outline=OUTLINE, width=7)
        # Short tousled front locks + sideburns connecting cleanly to upper ears
        draw.polygon(
            [
                (cx - 110, 184 + bob),
                (cx - 72, 162 + bob),
                (cx - 46, 198 + bob),
                (cx - 8, 160 + bob),
                (cx + 30, 192 + bob),
                (cx + 68, 156 + bob),
                (cx + 110, 186 + bob),
                (cx + 98, 126 + bob),
                (cx - 98, 126 + bob),
            ],
            fill=hair,
        )
        draw.polygon([(cx - 114, 178 + bob), (cx - 102, 232 + bob), (cx - 92, 184 + bob)], fill=hair)
        draw.polygon([(cx + 114, 178 + bob), (cx + 102, 232 + bob), (cx + 92, 184 + bob)], fill=hair)
    else:
        # Maria clean parted front hair & temple wisps (seamless dark crown, no inner outlines!)
        draw.pieslice((cx - 120, 96 + bob, cx + 120, 294 + bob), start=172, end=368, fill=hair, outline=OUTLINE, width=7)
        draw.polygon(
            [
                (cx - 116, 212 + bob),
                (cx - 96, 162 + bob),
                (cx - 14, 154 + bob),
                (cx - 58, 198 + bob),
                (cx - 92, 246 + bob),
            ],
            fill=hair,
        )
        draw.polygon(
            [
                (cx + 116, 212 + bob),
                (cx + 96, 162 + bob),
                (cx + 14, 154 + bob),
                (cx + 58, 198 + bob),
                (cx + 92, 246 + bob),
            ],
            fill=hair,
        )

    # 4. Dynamic Facial Acting: Eye Tracking + Pupil Shrink + Brows
    ey = 248 + bob
    eye_h = 26 if expr == "wide_panic" else (16 if expr == "whisper_tense" else 20)
    pupil_r = 6 if expr == "wide_panic" else (9 if expr in ("dread", "whisper_tense") else 12)
    px_off = -9.0 if eye_target == "look_left" else (9.0 if eye_target == "look_right" else 0.0)
    py_off = -7.0 if eye_target == "look_up_roof" else 0.0

    if blink:
        draw.line((cx - 72, ey + 2, cx - 26, ey + 5), fill=OUTLINE, width=7)
        draw.line((cx + 26, ey + 5, cx + 72, ey + 2), fill=OUTLINE, width=7)
    else:
        for ex in (cx - 48, cx + 48):
            draw.ellipse((ex - 25, ey - eye_h, ex + 25, ey + eye_h), fill=(248, 250, 255, 255), outline=OUTLINE, width=5)
            ix = ex + px_off
            iy = ey + py_off
            draw.ellipse((ix - pupil_r, iy - pupil_r, ix + pupil_r, iy + pupil_r), fill=(16, 18, 26, 255))
            draw.ellipse((ix - pupil_r * 0.45, iy - pupil_r * 0.55, ix - pupil_r * 0.08, iy - pupil_r * 0.15), fill=(255, 255, 255, 255))

    # Eyebrows
    if expr == "wide_panic":
        draw.line((cx - 78, ey - 38, cx - 24, ey - 54), fill=hair, width=9)
        draw.line((cx + 24, ey - 54, cx + 78, ey - 38), fill=hair, width=9)
    elif expr == "whisper_tense":
        draw.line((cx - 76, ey - 28, cx - 22, ey - 40), fill=hair, width=8)
        draw.line((cx + 22, ey - 40, cx + 76, ey - 28), fill=hair, width=8)
    elif expr == "dread":
        draw.line((cx - 76, ey - 44, cx - 22, ey - 30), fill=hair, width=9)
        draw.line((cx + 22, ey - 30, cx + 76, ey - 44), fill=hair, width=9)
    else:
        draw.line((cx - 74, ey - 36, cx - 24, ey - 36), fill=hair, width=8)
        draw.line((cx + 24, ey - 36, cx + 74, ey - 36), fill=hair, width=8)

    # Subtle nose bridge & nostril shadow
    draw.line((cx + 2, 272 + bob, cx - 5, 298 + bob), fill=skin_shadow, width=4)
    draw.line((cx - 5, 298 + bob, cx + 6, 300 + bob), fill=skin_shadow, width=3)

    # 5. Strict Lip-Flap Fix: 4 smooth shapes ONLY during in-universe speech
    my = 334 + bob
    amp = max(0.0, min(1.0, mouth_amp)) if is_speaking_in_universe else 0.0
    if amp < 0.06:
        if expr == "wide_panic":
            draw.rounded_rectangle((cx - 22, my - 5, cx + 22, my + 8), radius=6, fill=(64, 22, 28, 255), outline=OUTLINE, width=4)
        elif expr in ("dread", "whisper_tense"):
            draw.line((cx - 22, my + 2, cx + 22, my), fill=OUTLINE, width=6)
        else:
            draw.line((cx - 24, my, cx + 24, my), fill=OUTLINE, width=6)
    elif amp < 0.20:
        # Parted
        draw.rounded_rectangle((cx - 18, my - 5, cx + 18, my + 6), radius=5, fill=(76, 24, 34, 255), outline=OUTLINE, width=5)
    elif amp < 0.44:
        # Mid-open
        draw.rounded_rectangle((cx - 22, my - 9, cx + 22, my + 12), radius=9, fill=(74, 20, 30, 255), outline=OUTLINE, width=5)
        draw.rectangle((cx - 14, my - 6, cx + 14, my - 1), fill=(242, 240, 236, 255))
    else:
        # Wide-open
        draw.rounded_rectangle((cx - 26, my - 12, cx + 26, my + 18), radius=12, fill=(68, 16, 26, 255), outline=OUTLINE, width=5)
        draw.rectangle((cx - 18, my - 9, cx + 18, my - 2), fill=(242, 240, 236, 255))
        draw.ellipse((cx - 12, my + 6, cx + 12, my + 15), fill=(152, 54, 64, 255))

    # 6. Front/Right Articulated Arm & Barangay Survival Prop (seamless 2-pass sleeve!)
    _draw_bent_arm(draw, sh_r, r_el, r_ha, 54, 44, coat, outline_w=6)
    draw.ellipse((sh_r[0] - 28, sh_r[1] - 28, sh_r[0] + 22, sh_r[1] + 28), fill=coat)

    if prop == "flashlight":
        _draw_flashlight(draw, r_ha, time_sec)
        draw.ellipse((r_ha[0] - 24, r_ha[1] - 22, r_ha[0] + 24, r_ha[1] + 22), fill=skin, outline=OUTLINE, width=6)
    elif prop == "salt_pouch":
        _draw_salt_pouch(draw, ((l_ha[0] + r_ha[0]) * 0.5, (l_ha[1] + r_ha[1]) * 0.5))
        draw.ellipse((r_ha[0] - 23, r_ha[1] - 20, r_ha[0] + 23, r_ha[1] + 20), fill=skin, outline=OUTLINE, width=6)
    elif prop == "warning_hand":
        # Raised open hand / "hush / stop" index finger gesture near chest
        draw.rounded_rectangle((r_ha[0] - 20, r_ha[1] - 24, r_ha[0] + 22, r_ha[1] + 22), radius=12, fill=skin, outline=OUTLINE, width=6)
        _draw_capsule(draw, (r_ha[0] - 4, r_ha[1] - 18), (r_ha[0] - 6, r_ha[1] - 58), 14, skin, outline_w=5)
    else:
        draw.ellipse((r_ha[0] - 24, r_ha[1] - 22, r_ha[0] + 24, r_ha[1] + 22), fill=skin, outline=OUTLINE, width=6)

    if prop in ("lantern", "lantern_off"):
        img = _draw_kerosene_lantern(img, r_ha, lit=(prop == "lantern"), t=time_sec, smoke_alpha=smoke_alpha)

    return img


def _render_manananggal_rig(
    expression: ExpressionType,
    mouth_amp: float,
    time_sec: float,
) -> Image.Image:
    """Unsettling minimalist dark-vector Manananggal:
    - Asymmetric ragged bat wings with procedural flap/twitch
    - 11 jagged swaying hair strands
    - Hollow glowing pale-yellow/crimson predator eyes + sharp V-brows (NO frown!)
    - Elongated 3-clawed reaching hands
    - Jagged severed torso fading into drifting dark mist particles
    """
    w, h = MONSTER_W, MONSTER_H
    cx = w * 0.5
    expr = normalize_expression(expression)
    hover_y = math.sin(time_sec * 2.8) * 14.0
    flap = math.sin(time_sec * 4.4) * 20.0 + (math.sin(time_sec * 12.3) ** 3) * 10.0

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    wing_fill = (12, 10, 18, 248)
    wing_bone = (28, 20, 32, 255)
    body_fill = (16, 12, 22, 252)
    outline = (6, 4, 10, 255)

    sh_y = 310 + hover_y

    # Asymmetric Left Wing (higher & wider with torn V-notches)
    lw_wrist = (cx - 278, 126 + hover_y + flap)
    lw_tip = (cx - 362, 204 + hover_y + flap * 1.15)
    left_wing = [
        (cx - 46, sh_y + 20),
        (cx - 178, 174 + hover_y + flap * 0.55),
        lw_wrist,
        (cx - 284, 96 + hover_y + flap),  # crooked thumb spur
        (cx - 294, 134 + hover_y + flap),
        lw_tip,
        (cx - 302, 344 + hover_y + flap * 0.8),
        (cx - 270, 290 + hover_y + flap * 0.6),  # torn notch
        (cx - 238, 434 + hover_y + flap * 0.5),
        (cx - 182, 368 + hover_y + flap * 0.3),  # torn notch
        (cx - 134, 488 + hover_y + flap * 0.2),
        (cx - 62, 412 + hover_y),
    ]
    draw.polygon(left_wing, fill=wing_fill, outline=outline, width=6)
    for target in (lw_tip, (cx - 302, 344 + hover_y + flap * 0.8), (cx - 238, 434 + hover_y + flap * 0.5)):
        draw.line((lw_wrist[0], lw_wrist[1], target[0], target[1]), fill=wing_bone, width=5)

    # Asymmetric Right Wing (cocked lower/tighter, ragged trailing edge)
    rw_wrist = (cx + 252, 166 + hover_y - flap * 0.82)
    rw_tip = (cx + 354, 292 + hover_y - flap * 0.95)
    right_wing = [
        (cx + 46, sh_y + 20),
        (cx + 162, 206 + hover_y - flap * 0.48),
        rw_wrist,
        (cx + 258, 134 + hover_y - flap * 0.82),  # thumb spur
        (cx + 270, 174 + hover_y - flap * 0.82),
        rw_tip,
        (cx + 292, 424 + hover_y - flap * 0.65),
        (cx + 242, 356 + hover_y - flap * 0.5),  # notch
        (cx + 196, 474 + hover_y - flap * 0.38),
        (cx + 148, 392 + hover_y - flap * 0.25),
        (cx + 96, 456 + hover_y - flap * 0.12),
        (cx + 58, 408 + hover_y),
    ]
    draw.polygon(right_wing, fill=wing_fill, outline=outline, width=6)
    for target in (rw_tip, (cx + 292, 424 + hover_y - flap * 0.65), (cx + 196, 474 + hover_y - flap * 0.38)):
        draw.line((rw_wrist[0], rw_wrist[1], target[0], target[1]), fill=wing_bone, width=5)

    # Subtle drifting mist wisps behind severed torso (cached radial glow sprites, zero GaussianBlur!)
    dark_wisp = _get_radial_glow(36, (28, 12, 22), 72)
    red_wisp = _get_radial_glow(32, (168, 32, 44), 52)
    for i in range(12):
        phase_m = (time_sec * 0.85 + i * 0.23) % 1.0
        mx = int(cx + math.sin(i * 2.3 + time_sec * 1.4) * (36 + (i % 5) * 20))
        my = int(560 + hover_y + phase_m * 200.0)
        sp = red_wisp if i % 4 == 0 else dark_wisp
        img.alpha_composite(sp, (mx - sp.width // 2, my - sp.height // 2))
    draw = ImageDraw.Draw(img, "RGBA")

    # Jagged Severed Torso fading downward into tendrils
    torso_pts = [
        (cx - 88, sh_y),
        (cx + 88, sh_y),
        (cx + 76, 516 + hover_y),
        (cx + 58, 636 + hover_y),
        (cx + 32, 548 + hover_y),
        (cx + 12, 668 + hover_y),
        (cx - 16, 558 + hover_y),
        (cx - 42, 650 + hover_y),
        (cx - 64, 542 + hover_y),
        (cx - 80, 610 + hover_y),
    ]
    draw.polygon(torso_pts, fill=body_fill, outline=outline, width=6)
    for ry in (392, 434, 476):
        draw.arc((cx - 58, ry + hover_y, cx + 58, ry + 32 + hover_y), start=20, end=160, fill=(44, 30, 44, 180), width=4)

    # Elongated 3-Clawed Reaching Hands (seamless 2-pass arms + dark bone-slate claws!)
    twitch = math.sin(time_sec * 8.5) * 8.0
    for side in (-1, 1):
        sh = (cx + side * 86, sh_y + 20)
        el = (cx + side * 144, sh_y + 152 + side * twitch * 0.4)
        wr = (cx + side * 126, sh_y + 286 + twitch * side)
        _draw_bent_arm(draw, sh, el, wr, 34, 24, body_fill, outline_w=6, outline=outline)
        for ci, c_ang in enumerate((-0.42, 0.0, 0.42)):
            ang = math.pi * 0.5 + side * (-0.28 + c_ang)
            clen = 56 - abs(ci - 1) * 6
            px_n, py_n = -math.sin(ang), math.cos(ang)
            tx = wr[0] + math.cos(ang) * clen
            ty = wr[1] + math.sin(ang) * clen
            draw.polygon(
                [
                    (wr[0] + px_n * 7, wr[1] + py_n * 7),
                    (wr[0] - px_n * 7, wr[1] - py_n * 7),
                    (tx, ty),
                ],
                fill=(68, 60, 74, 255),
                outline=outline,
                width=3,
            )
            draw.ellipse((tx - 3, ty - 3, tx + 3, ty + 3), fill=(186, 48, 58, 235))

    # Gaunt Head + Arched Jagged Hair Crown + 11 Asymmetric Hanging Hair Strands
    head_y = 148 + hover_y
    hair_sway = math.sin(time_sec * 2.6) * 6.0
    draw.polygon(
        [
            (cx - 92, head_y + 28),
            (cx - 72, head_y - 10),
            (cx - 32, head_y - 18),
            (cx, head_y - 24),
            (cx + 34, head_y - 16),
            (cx + 74, head_y - 8),
            (cx + 92, head_y + 28),
        ],
        fill=(10, 7, 14, 255),
    )
    for hi in range(11):
        hx = cx - 92 + hi * 18.4
        hlen = 142 + ((hi * 37) % 108)
        sw = hair_sway * (0.6 + (hi % 3) * 0.35)
        draw.polygon(
            [
                (hx - 12, head_y + 12),
                (hx + 12, head_y + 12),
                (hx + sw + (4 if hi % 2 else -5), head_y + hlen),
            ],
            fill=(10, 7, 14, 255),
        )

    draw.polygon(
        [
            (cx - 64, head_y + 20),
            (cx - 72, head_y + 104),
            (cx - 46, head_y + 178),
            (cx, head_y + 204),
            (cx + 46, head_y + 178),
            (cx + 72, head_y + 104),
            (cx + 64, head_y + 20),
            (cx, head_y - 4),
        ],
        fill=(32, 24, 36, 255),
        outline=outline,
        width=6,
    )

    # Hollow Glowing Pale-Yellow + Crimson Predator Eyes (cached glow sprite!)
    eye_y = head_y + 100
    eye_sp = _get_radial_glow(28, (230, 57, 70), 150)
    for ex in (cx - 30, cx + 30):
        img.alpha_composite(eye_sp, (int(ex - 28), int(eye_y - 28)))
    draw = ImageDraw.Draw(img, "RGBA")

    for side, ex in ((-1, cx - 30), (1, cx + 30)):
        # Hollow dark eye socket
        draw.ellipse((ex - 18, eye_y - 13, ex + 18, eye_y + 13), fill=(6, 4, 10, 255))
        # Narrow predatory glowing iris slit
        draw.ellipse((ex - 9, eye_y - 5, ex + 9, eye_y + 5), fill=(255, 230, 109, 255))
        draw.ellipse((ex - 3, eye_y - 3, ex + 3, eye_y + 3), fill=(255, 252, 235, 255))
        # Sharp narrowed V-brow
        draw.line((ex + side * 22, eye_y - 24, ex - side * 14, eye_y - 8), fill=(8, 6, 12, 255), width=8)

    # Predator maw (thin sharp slit when idle, wide fanged maw on lunge/wide_panic)
    maw_y = head_y + 154
    if mouth_amp > 0.25 or expr == "wide_panic":
        draw.polygon(
            [(cx - 26, maw_y - 6), (cx + 26, maw_y - 6), (cx + 18, maw_y + 28), (cx, maw_y + 34), (cx - 18, maw_y + 28)],
            fill=(44, 6, 14, 255),
            outline=outline,
            width=4,
        )
        # Sharp fang points
        for fx in (cx - 16, cx + 16):
            draw.polygon([(fx - 5, maw_y - 4), (fx + 5, maw_y - 4), (fx, maw_y + 12)], fill=(238, 232, 224, 255))
    else:
        draw.line([(cx - 24, maw_y + 2), (cx - 8, maw_y - 2), (cx + 8, maw_y + 2), (cx + 24, maw_y - 2)], fill=(118, 26, 38, 240), width=4)

    return img


def _render_kapre_rig(mouth_amp: float, time_sec: float) -> Image.Image:
    w, h = MONSTER_W, MONSTER_H
    cx = w * 0.5
    sway = math.sin(time_sec * 1.4) * 6.0
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    draw.rounded_rectangle((cx - 205, 226, cx + 205, 910), radius=110, fill=(14, 11, 10, 252), outline=OUTLINE, width=7)
    draw.ellipse((cx - 132, 74, cx + 132, 342), fill=(16, 12, 11, 255), outline=OUTLINE, width=7)
    draw.ellipse((cx - 245, 212, cx - 72, 412), fill=(18, 24, 18, 248))
    draw.ellipse((cx + 72, 212, cx + 245, 412), fill=(18, 24, 18, 248))
    # Glowing amber eyes (cached glow sprite!)
    amber_sp = _get_radial_glow(32, (255, 162, 42), 165)
    for ex in (cx - 52, cx + 52):
        img.alpha_composite(amber_sp, (int(ex - 32), int(193 - 32)))
    draw = ImageDraw.Draw(img, "RGBA")
    for ex in (cx - 52, cx + 52):
        draw.ellipse((ex - 12, 184, ex + 12, 202), fill=(255, 226, 108, 255))
    # Oversized cigar + ember
    draw.rectangle((cx + 12, 254, cx + 148 + sway * 0.3, 278), fill=(68, 42, 26, 255), outline=OUTLINE, width=4)
    draw.ellipse((cx + 138, 248, cx + 162, 282), fill=(255, 112, 44, 255))
    if mouth_amp > 0.2:
        draw.rounded_rectangle((cx - 34, 248, cx + 28, 286), radius=10, fill=(48, 12, 12, 255))
    return img


def _render_white_lady_rig(mouth_amp: float, time_sec: float) -> Image.Image:
    w, h = HUMAN_W, HUMAN_H
    cx = w * 0.5
    hover = math.sin(time_sec * 1.9) * 10.0
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gown_sp = _get_radial_glow(140, (190, 224, 248), 58)
    img.alpha_composite(gown_sp, (int(cx - 140), int(560 + hover - 140)))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.polygon(
        [(cx - 82, 310 + hover), (cx + 82, 310 + hover), (cx + 148, 858), (cx + 84, 822), (cx + 24, 858), (cx - 36, 820), (cx - 98, 858), (cx - 148, 826)],
        fill=(214, 228, 240, 238),
        outline=OUTLINE,
        width=5,
    )
    draw.rounded_rectangle((cx - 118, 96 + hover, cx + 118, 466 + hover), radius=110, fill=(18, 20, 28, 250))
    draw.ellipse((cx - 82, 144 + hover, cx + 82, 336 + hover), fill=(214, 222, 230, 255))
    for ex in (cx - 36, cx + 36):
        draw.ellipse((ex - 20, 214 + hover, ex + 20, 248 + hover), fill=(12, 16, 24, 255))
        draw.ellipse((ex - 5, 225 + hover, ex + 5, 235 + hover), fill=(140, 236, 255, 245))
    if mouth_amp > 0.2:
        draw.ellipse((cx - 18, 274 + hover, cx + 18, 316 + hover), fill=(16, 18, 24, 255))
    else:
        draw.line((cx - 18, 290 + hover, cx + 18, 290 + hover), fill=(36, 40, 48, 220), width=5)
    return img


def _render_tikbalang_rig(mouth_amp: float, time_sec: float) -> Image.Image:
    """Towering muscular Tikbalang: backward-jointed digitigrade legs + hooves + wild mane + crimson trails."""
    w, h = MONSTER_W, MONSTER_H
    cx = w * 0.5
    sway = math.sin(time_sec * 1.9) * 8.0
    breath = math.sin(time_sec * 2.4) * 5.0
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    body = (16, 12, 20, 252)
    muscle = (28, 22, 34, 255)
    outline = (6, 4, 10, 255)

    # Ground contact shadow
    draw.ellipse((cx - 180, 976, cx + 180, 1026), fill=(4, 4, 8, 165))

    # Backward-jointed digitigrade equine legs + cloven hooves
    for side in (-1, 1):
        hip = (cx + side * 66, 680)
        hock = (cx + side * 116, 848)
        hoof = (cx + side * 80, 992)
        _draw_bent_arm(draw, hip, hock, hoof, 68, 42, body, outline_w=6, outline=outline)
        draw.polygon(
            [(hoof[0] - 24, hoof[1] - 12), (hoof[0] + 24, hoof[1] - 12), (hoof[0] + 28, hoof[1] + 24), (hoof[0] + 2, hoof[1] + 24), (hoof[0], hoof[1] + 8), (hoof[0] - 2, hoof[1] + 24), (hoof[0] - 28, hoof[1] + 24)],
            fill=(42, 38, 46, 255),
            outline=outline,
            width=4,
        )

    # Long gaunt clawed arms reaching low past knees
    for side in (-1, 1):
        sh = (cx + side * 158, 274 + breath)
        el = (cx + side * 224, 492 + side * sway * 0.5)
        wr = (cx + side * 194, 742 + side * sway)
        _draw_bent_arm(draw, sh, el, wr, 52, 36, body, outline_w=6, outline=outline)
        for ci, c_ang in enumerate((-0.38, 0.0, 0.38)):
            ang = math.pi * 0.5 + side * (-0.18 + c_ang)
            clen = 62 - abs(ci - 1) * 6
            px_n, py_n = -math.sin(ang), math.cos(ang)
            tx = wr[0] + math.cos(ang) * clen
            ty = wr[1] + math.sin(ang) * clen
            draw.polygon([(wr[0] + px_n * 7, wr[1] + py_n * 7), (wr[0] - px_n * 7, wr[1] - py_n * 7), (tx, ty)], fill=(76, 66, 80, 255), outline=outline, width=3)

    # Tapered muscular V-torso (NO boxy rectangle!)
    draw.polygon(
        [
            (cx - 178, 258 + breath),
            (cx - 90, 212 + breath),
            (cx + 90, 212 + breath),
            (cx + 178, 258 + breath),
            (cx + 126, 490 + breath * 0.5),
            (cx + 78, 690),
            (cx - 78, 690),
            (cx - 126, 490 + breath * 0.5),
        ],
        fill=body,
        outline=outline,
        width=7,
    )
    for ry in (368, 424, 476):
        draw.arc((cx - 88, ry + breath, cx + 88, ry + 36 + breath), start=22, end=158, fill=muscle, width=5)

    # Wild windblown dark mane spines
    for mi in range(8):
        my = 96 + mi * 28 + breath * 0.6
        msw = math.sin(time_sec * 3.1 + mi) * 8.0
        draw.polygon([(cx - 60, my), (cx - 148 - (mi % 2) * 28 + msw, my + 12), (cx - 56, my + 32)], fill=(10, 6, 14, 255))
        draw.polygon([(cx + 60, my), (cx + 148 + (mi % 2) * 28 + msw, my + 12), (cx + 56, my + 32)], fill=(10, 6, 14, 255))

    # Tall pointed equine ears & horned crest silhouette
    draw.polygon([(cx - 72, 140 + breath), (cx - 122, 14 + breath), (cx - 28, 108 + breath)], fill=body, outline=outline, width=6)
    draw.polygon([(cx + 72, 140 + breath), (cx + 122, 14 + breath), (cx + 28, 108 + breath)], fill=body, outline=outline, width=6)

    # Elongated equine skull / angular muzzle with flared nostrils & bared fangs
    draw.polygon(
        [
            (cx - 80, 124 + breath),
            (cx + 80, 124 + breath),
            (cx + 68, 258 + breath),
            (cx + 46, 366 + breath),
            (cx, 382 + breath),
            (cx - 46, 366 + breath),
            (cx - 68, 258 + breath),
        ],
        fill=(26, 20, 32, 255),
        outline=outline,
        width=6,
    )
    # Searing crimson eye trails
    eye_sp = _get_radial_glow(36, (230, 57, 70), 185)
    for ex in (cx - 38, cx + 38):
        img.alpha_composite(eye_sp, (int(ex - 36), int(186 + breath - 36)))
    draw = ImageDraw.Draw(img, "RGBA")
    for side, ex in ((-1, cx - 38), (1, cx + 38)):
        draw.polygon([(ex, 178 + breath), (ex + side * 44, 166 + breath + sway), (ex + side * 12, 192 + breath)], fill=(230, 57, 70, 130))
        draw.ellipse((ex - 11, 178 + breath, ex + 11, 196 + breath), fill=(255, 230, 109, 255))

    # Flared nostrils + parted fanged jaws
    jaw_open = 36 if mouth_amp > 0.15 else 18
    draw.polygon([(cx - 32, 316 + breath), (cx + 32, 316 + breath), (cx + 22, 316 + jaw_open + breath), (cx - 22, 316 + jaw_open + breath)], fill=(58, 10, 18, 255), outline=outline, width=4)
    for fx in (cx - 18, cx - 6, cx + 6, cx + 18):
        draw.polygon([(fx - 4, 316 + breath), (fx + 4, 316 + breath), (fx, 330 + breath)], fill=(232, 224, 214, 255))
    draw.ellipse((cx - 22, 294 + breath, cx - 10, 306 + breath), fill=(8, 6, 12, 255))
    draw.ellipse((cx + 10, 294 + breath, cx + 22, 306 + breath), fill=(8, 6, 12, 255))
    return img


def _render_tiyanak_rig(mouth_amp: float, time_sec: float) -> Image.Image:
    w, h = HUMAN_W, HUMAN_H
    cx = w * 0.5
    jitter = math.sin(time_sec * 16.0) * 3.0
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    body = (22, 16, 26, 252)
    draw.rounded_rectangle((cx - 96, 560, cx + 96, 845), radius=54, fill=body, outline=OUTLINE, width=6)
    draw.ellipse((cx - 118 + jitter, 370, cx + 118 + jitter, 610), fill=(36, 28, 40, 255), outline=OUTLINE, width=6)
    eye_sp = _get_radial_glow(24, (230, 57, 70), 165)
    for ex in (cx - 42 + jitter, cx + 42 + jitter):
        img.alpha_composite(eye_sp, (int(ex - 24), int(484 - 24)))
    draw = ImageDraw.Draw(img, "RGBA")
    for ex in (cx - 42 + jitter, cx + 42 + jitter):
        draw.ellipse((ex - 9, 476, ex + 9, 492), fill=(255, 198, 92, 255))
    draw.polygon([(cx - 44 + jitter, 540), (cx + 44 + jitter, 540), (cx + 30 + jitter, 588 if mouth_amp > 0.15 else 564), (cx - 30 + jitter, 588 if mouth_amp > 0.15 else 564)], fill=(68, 12, 18, 255))
    return img


def _render_aswang_rig(mouth_amp: float, time_sec: float) -> Image.Image:
    w, h = MONSTER_W, MONSTER_H
    cx = w * 0.5
    twitch = math.sin(time_sec * 9.0) * 6.0
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    body = (16, 12, 20, 252)
    outline = (6, 4, 10, 255)
    for side in (-1, 1):
        _draw_bent_arm(draw, (cx + side * 108, 340), (cx + side * 188, 520), (cx + side * 150, 720 + twitch * side), 42, 30, body, outline_w=6, outline=outline)
    draw.polygon([(cx - 118, 320), (cx, 258), (cx + 118, 320), (cx + 96, 840), (cx - 96, 840)], fill=body, outline=outline, width=7)
    for si in range(5):
        sx = cx - 96 + si * 48
        draw.polygon([(sx - 12, 310), (sx, 232 - (si % 2) * 24), (sx + 12, 310)], fill=(28, 20, 32, 255))
    draw.ellipse((cx - 82, 160, cx + 82, 346), fill=(26, 20, 30, 255), outline=outline, width=6)
    eye_sp = _get_radial_glow(28, (230, 57, 70), 175)
    for ex in (cx - 32, cx + 32):
        img.alpha_composite(eye_sp, (int(ex - 28), int(248 - 28)))
    draw = ImageDraw.Draw(img, "RGBA")
    for ex in (cx - 32, cx + 32):
        draw.ellipse((ex - 9, 242, ex + 9, 256), fill=(255, 224, 102, 255))
    if mouth_amp > 0.15:
        draw.ellipse((cx - 32, 286, cx + 32, 330), fill=(68, 10, 18, 255))
    return img


def _render_duwende_rig(mouth_amp: float, time_sec: float) -> Image.Image:
    w, h = HUMAN_W, HUMAN_H
    cx = w * 0.5
    bob = math.sin(time_sec * 2.5) * 4.0
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rounded_rectangle((cx - 86, 560 + bob, cx + 86, 850), radius=46, fill=(26, 22, 20, 252), outline=OUTLINE, width=6)
    # Wide pointed salakot / mushroom hat
    draw.polygon([(cx - 178, 520 + bob), (cx, 356 + bob), (cx + 178, 520 + bob)], fill=(58, 42, 26, 255), outline=OUTLINE, width=6)
    draw.ellipse((cx - 182, 504 + bob, cx + 182, 548 + bob), fill=(36, 26, 18, 255), outline=OUTLINE, width=5)
    eye_sp = _get_radial_glow(22, (124, 232, 168), 165)
    for ex in (cx - 34, cx + 34):
        img.alpha_composite(eye_sp, (int(ex - 22), int(552 + bob - 22)))
    draw = ImageDraw.Draw(img, "RGBA")
    for ex in (cx - 34, cx + 34):
        draw.ellipse((ex - 7, 546 + bob, ex + 7, 558 + bob), fill=(224, 255, 210, 255))
    del mouth_amp
    return img


def _render_generic_monster_rig(char_id: str, mouth_amp: float, time_sec: float) -> Image.Image:
    w, h = MONSTER_W, MONSTER_H
    cx = w * 0.5
    hover = math.sin(time_sec * 2.2) * 12.0
    seed = sum(ord(c) for c in char_id)
    hue_rgb = (230, 57, 70) if seed % 2 == 0 else (255, 183, 3)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    wisp = _get_radial_glow(44, (24, 14, 28), 88)
    for i in range(6):
        mx = int(cx + math.sin(time_sec * 1.4 + i) * 60)
        my = int(600 + hover + i * 28)
        img.alpha_composite(wisp, (mx - 44, my - 44))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.polygon([(cx - 110, 280 + hover), (cx + 110, 280 + hover), (cx + 88, 690 + hover), (cx, 620 + hover), (cx - 88, 690 + hover)], fill=(14, 12, 22, 250), outline=OUTLINE, width=6)
    # Horns scaled from seed
    h_spread = 92 + (seed % 38)
    draw.polygon([(cx - 56, 168 + hover), (cx - h_spread, 64 + hover), (cx - 22, 134 + hover)], fill=(20, 16, 28, 255), outline=OUTLINE, width=5)
    draw.polygon([(cx + 56, 168 + hover), (cx + h_spread, 64 + hover), (cx + 22, 134 + hover)], fill=(20, 16, 28, 255), outline=OUTLINE, width=5)
    draw.ellipse((cx - 82, 138 + hover, cx + 82, 314 + hover), fill=(24, 18, 32, 255), outline=OUTLINE, width=6)
    eye_sp = _get_radial_glow(28, hue_rgb, 175)
    for ex in (cx - 34, cx + 34):
        img.alpha_composite(eye_sp, (int(ex - 28), int(224 + hover - 28)))
    draw = ImageDraw.Draw(img, "RGBA")
    for ex in (cx - 34, cx + 34):
        draw.ellipse((ex - 9, 218 + hover, ex + 9, 232 + hover), fill=(255, 248, 220, 255))
    del mouth_amp
    return img


_MONSTER_IDS = {
    "manananggal_shadow", "kapre_shadow", "white_lady",
    "tikbalang_shadow", "tiyanak_shadow", "aswang_shadow", "duwende_shadow",
}


def render_character_rig(
    char_id: str,
    expression: ExpressionType = "neutral",
    eye_target: EyeTarget = "look_camera",
    prop: PropType = "none",
    mouth_amp: float = 0.0,
    is_speaking_in_universe: bool = False,
    blink: bool = False,
    time_sec: float = 0.0,
    smoke_alpha: float = 0.0,
) -> Image.Image:
    """Render one live minimalist dark-vector character or folklore monster RGBA patch."""
    cid = char_id.lower().strip()
    if cid == "manananggal_shadow":
        return _render_manananggal_rig(expression, mouth_amp, time_sec)
    if cid == "kapre_shadow":
        return _render_kapre_rig(mouth_amp, time_sec)
    if cid == "white_lady":
        return _render_white_lady_rig(mouth_amp, time_sec)
    if cid == "tikbalang_shadow":
        return _render_tikbalang_rig(mouth_amp, time_sec)
    if cid == "tiyanak_shadow":
        return _render_tiyanak_rig(mouth_amp, time_sec)
    if cid == "aswang_shadow":
        return _render_aswang_rig(mouth_amp, time_sec)
    if cid == "duwende_shadow":
        return _render_duwende_rig(mouth_amp, time_sec)
    if cid.endswith("_shadow") or cid.startswith("monster_"):
        return _render_generic_monster_rig(cid, mouth_amp, time_sec)
    return _render_human_rig(
        char_id=cid,
        expression=expression,
        eye_target=eye_target,
        prop=prop,
        mouth_amp=mouth_amp,
        is_speaking_in_universe=is_speaking_in_universe,
        blink=blink,
        time_sec=time_sec,
        smoke_alpha=smoke_alpha,
    )


def export_single_char_sprites(chars_dir: Path, char_id: str, force: bool = False) -> list[str]:
    """Export real-alpha PNG previews on demand for ANY survivor or monster char_id."""
    chars_dir.mkdir(parents=True, exist_ok=True)
    cid = char_id.lower().strip()
    is_monster = cid in _MONSTER_IDS or cid.endswith("_shadow") or cid.startswith("monster_")
    exprs: tuple[str, ...] = ("alert", "wide_panic") if is_monster else ("neutral", "dread", "wide_panic", "whisper_tense", "scared", "alert")
    default_prop: PropType = "none" if is_monster else ("warning_hand" if cid in _FEMALE_SURVIVORS else "lantern")

    written: list[str] = []
    for expr in exprs:
        for state, amp, blink in (
            ("mouth_closed", 0.0, False),
            ("mouth_half", 0.30, False),
            ("mouth_open", 0.72, False),
            ("blink", 0.0, True),
        ):
            target = chars_dir / f"{cid}_{expr}_{state}.png"
            if target.exists() and not force:
                continue
            img = render_character_rig(
                char_id=cid,
                expression=expr,  # type: ignore[arg-type]
                eye_target="look_up_roof" if expr in ("whisper_tense", "wide_panic") else "look_camera",
                prop=default_prop if expr != "neutral" else "none",
                mouth_amp=amp,
                is_speaking_in_universe=(amp > 0.0),
                blink=blink,
                time_sec=0.35,
            )
            img.save(target, "PNG", optimize=True)
            written.append(target.name)

    fallback = chars_dir / f"{cid}.png"
    src_expr = "alert" if is_monster else "neutral"
    if force or not fallback.exists():
        shutil.copy2(chars_dir / f"{cid}_{src_expr}_mouth_closed.png", fallback)
        written.append(fallback.name)
    return written


def export_static_char_sprites(chars_dir: Path, force: bool = False) -> list[str]:
    """Export real-alpha PNG previews in assets/chars/ for core cast & folklore entities."""
    written: list[str] = []
    for cid in ("juan", "maria", "manananggal_shadow", "kapre_shadow", "white_lady", "tikbalang_shadow"):
        written.extend(export_single_char_sprites(chars_dir, cid, force=force))
    return written
