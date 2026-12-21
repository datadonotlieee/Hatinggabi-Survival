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

from src.prop_animator import parse_hex_rgba
from src.schema import ActorOutfitSpec, CreatureAnatomySpec, EyeTarget, ExpressionType, PropType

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
    aim_deg: float = -16.0,
) -> tuple[float, float]:
    hx, hy = hand_pos
    ang = math.radians(aim_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    p1 = (hx - ca * 18, hy - sa * 18)
    p2 = (hx + ca * 56, hy + sa * 56)
    _draw_capsule(draw, p1, p2, 22, (46, 54, 66, 255), outline_w=5)
    # Bezel head
    px = p2[0] + ca * 8
    py = p2[1] + sa * 8
    draw.ellipse((px - 18, py - 18, px + 18, py + 18), fill=(62, 72, 86, 255), outline=OUTLINE, width=5)
    draw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=(255, 248, 210, 255))
    return (px + ca * 12, py + sa * 12)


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
    # High-contrast Spike-Effect-inspired cartoon skin tones so 2D faces POP unmistakably on dark 3D stages!
    skin_hi = (242, 224, 204, 255)
    skin_hi_sh = (204, 174, 150, 255)
    skin_f = (246, 228, 212, 255)
    skin_f_sh = (208, 178, 156, 255)
    if cid == "juan":
        return (False, (58, 92, 68, 255), (34, 56, 42, 255), (22, 26, 36, 255), (255, 198, 86, 255), skin_hi, skin_hi_sh, (22, 20, 26, 255), (124, 232, 255, 165))
    if cid == "pedro":
        return (False, (46, 76, 114, 255), (28, 46, 72, 255), (24, 28, 34, 255), (255, 198, 86, 255), skin_hi, skin_hi_sh, (26, 22, 22, 255), (255, 206, 112, 165))
    if cid == "maria":
        return (True, (148, 48, 66, 255), (96, 30, 44, 255), (28, 34, 48, 255), (255, 204, 128, 255), skin_f, skin_f_sh, (26, 19, 24, 255), (255, 212, 148, 170))
    if cid == "clara":
        return (True, (40, 102, 118, 255), (24, 62, 74, 255), (22, 28, 38, 255), (124, 232, 255, 255), skin_f, skin_f_sh, (22, 18, 24, 255), (124, 232, 255, 175))
    is_fem = cid in _FEMALE_SURVIVORS or (cid.endswith(("a", "ia", "na", "ra")) and cid not in ("joshua", "kuya"))
    hval = sum((i + 1) * ord(ch) for i, ch in enumerate(cid))
    pool = _FEMALE_PALETTES if is_fem else _MALE_PALETTES
    coat, coat_dark, accent = pool[hval % len(pool)]
    skin_tone = [(242, 224, 204, 255), (246, 228, 212, 255), (234, 210, 188, 255)][hval % 3]
    skin_sh = (max(0, skin_tone[0] - 40), max(0, skin_tone[1] - 48), max(0, skin_tone[2] - 52), 255)
    hair_col = [(20, 18, 24, 255), (30, 22, 22, 255), (24, 24, 30, 255)][hval % 3]
    return (is_fem, coat, coat_dark, (24, 28, 38, 255), accent, skin_tone, skin_sh, hair_col, (accent[0], accent[1], accent[2], 165))


def _facing_yaw(facing: str, action: str, time_sec: float) -> float:
    if action == "turn_look":
        return 0.68 * math.cos(time_sec * 1.9)
    if facing == "three_quarter_left":
        return -0.62
    if facing == "three_quarter_right":
        return 0.62
    if facing == "back_three_quarter":
        return 0.90
    return 0.0


def _flashlight_aim_deg(action: str, facing: str, time_sec: float) -> float:
    if action == "sweep_flashlight":
        return -8.0 + math.sin(time_sec * 2.3) * 28.0
    if facing == "three_quarter_left":
        return -155.0 + math.sin(time_sec * 2.1) * 8.0
    return -18.0 + math.sin(time_sec * 2.1) * 8.0


def get_flashlight_anchor_norm(action: str, facing: str, time_sec: float, walk_phase: float = 0.0) -> tuple[float, float, float]:
    """Return normalized (x_frac, y_frac, aim_deg) of a human rig's flashlight tip for live volumetric beam anchoring."""
    del walk_phase
    crouch = 112.0 if action == "crouch_hide" else 0.0
    torso_top = 418.0 + crouch
    hx = HUMAN_W * 0.5 + (178.0 if facing != "three_quarter_left" else -152.0)
    hy = torso_top + 92.0
    aim_deg = _flashlight_aim_deg(action, facing, time_sec)
    ang = math.radians(aim_deg)
    tx = hx + math.cos(ang) * 76.0
    ty = hy + math.sin(ang) * 76.0
    return (tx / HUMAN_W, ty / HUMAN_H, aim_deg)


def _draw_custom_headwear(
    draw: ImageDraw.ImageDraw,
    hcx: float,
    bob: float,
    headwear: str,
    coat_color: tuple[int, int, int, int],
    accent_color: tuple[int, int, int, int],
) -> None:
    if headwear == "guard_cap":
        draw.polygon([(hcx - 128, 128 + bob), (hcx - 102, 54 + bob), (hcx + 102, 54 + bob), (hcx + 128, 128 + bob)], fill=(22, 34, 58, 255), outline=OUTLINE, width=8)
        draw.rounded_rectangle((hcx - 134, 118 + bob, hcx + 148, 152 + bob), radius=10, fill=(14, 18, 26, 255), outline=OUTLINE, width=7)
        draw.ellipse((hcx - 18, 72 + bob, hcx + 18, 108 + bob), fill=(255, 206, 78, 255), outline=OUTLINE, width=4)
    elif headwear == "hood":
        draw.pieslice((hcx - 156, 56 + bob, hcx + 156, 368 + bob), start=165, end=375, fill=coat_color, outline=OUTLINE, width=9)
        draw.line((hcx - 140, 178 + bob, hcx - 120, 344 + bob), fill=OUTLINE, width=8)
        draw.line((hcx + 140, 178 + bob, hcx + 120, 344 + bob), fill=OUTLINE, width=8)
    elif headwear == "bandana":
        draw.rounded_rectangle((hcx - 128, 116 + bob, hcx + 128, 168 + bob), radius=14, fill=accent_color, outline=OUTLINE, width=7)
        draw.polygon([(hcx + 114, 134 + bob), (hcx + 178, 120 + bob), (hcx + 168, 166 + bob)], fill=accent_color, outline=OUTLINE, width=6)
    elif headwear == "salakot":
        draw.polygon([(hcx - 210, 158 + bob), (hcx, 18 + bob), (hcx + 210, 158 + bob)], fill=(124, 88, 52, 255), outline=OUTLINE, width=8)
        draw.line((hcx - 140, 108 + bob, hcx + 140, 108 + bob), fill=(76, 50, 28, 255), width=5)
    elif headwear == "nurse_cap":
        draw.polygon([(hcx - 98, 118 + bob), (hcx - 72, 46 + bob), (hcx + 72, 46 + bob), (hcx + 98, 118 + bob)], fill=(246, 248, 252, 255), outline=OUTLINE, width=7)
        draw.rectangle((hcx - 8, 66 + bob, hcx + 8, 104 + bob), fill=(224, 48, 58, 255))
        draw.rectangle((hcx - 20, 78 + bob, hcx + 20, 92 + bob), fill=(224, 48, 58, 255))


def _draw_custom_hand_item(img: Image.Image, draw: ImageDraw.ImageDraw, r_ha: tuple[float, float], item: str, t: float) -> Image.Image:
    hx, hy = r_ha
    it = item.lower().strip()
    if it == "phone":
        glow = _get_radial_glow(96, (112, 224, 255), 118)
        img.alpha_composite(glow, (int(hx - 96), int(hy - 48 - 96)))
        d = ImageDraw.Draw(img, "RGBA")
        d.rounded_rectangle((hx - 24, hy - 88, hx + 28, hy + 8), radius=8, fill=(20, 26, 36, 255), outline=OUTLINE, width=6)
        d.rounded_rectangle((hx - 17, hy - 78, hx + 21, hy - 6), radius=5, fill=(172, 238, 255, 255))
        d.line((hx - 10, hy - 50, hx + 14, hy - 50), fill=(18, 42, 64, 255), width=4)
        d.line((hx - 8, hy - 36, hx + 10, hy - 36), fill=(18, 42, 64, 255), width=3)
        return img
    if it == "bolo":
        draw.polygon([(hx + 6, hy - 22), (hx + 28, hy - 148), (hx + 12, hy - 176), (hx - 6, hy - 122), (hx - 8, hy - 22)], fill=(206, 218, 232, 255), outline=OUTLINE, width=6)
        draw.rounded_rectangle((hx - 14, hy - 26, hx + 14, hy + 18), radius=6, fill=(92, 56, 32, 255), outline=OUTLINE, width=5)
        return img
    if it == "rosary":
        sw = math.sin(t * 3.8) * 14.0
        for bi in range(6):
            bx = hx + sw * (bi / 6.0)
            by = hy + 14 + bi * 14
            draw.ellipse((bx - 6, by - 6, bx + 6, by + 6), fill=(212, 184, 128, 255), outline=OUTLINE, width=3)
        cx_r, cy_r = hx + sw, hy + 108
        draw.line((cx_r, cy_r - 18, cx_r, cy_r + 28), fill=(238, 206, 118, 255), width=8)
        draw.line((cx_r - 16, cy_r - 2, cx_r + 16, cy_r - 2), fill=(238, 206, 118, 255), width=8)
        return img
    if it == "hammer":
        draw.rectangle((hx - 7, hy - 74, hx + 7, hy + 16), fill=(96, 62, 34, 255), outline=OUTLINE, width=5)
        draw.polygon([(hx - 34, hy - 86), (hx + 34, hy - 86), (hx + 26, hy - 62), (hx - 26, hy - 62)], fill=(218, 48, 52, 255), outline=OUTLINE, width=6)
        return img
    if it == "candle":
        glow = _get_radial_glow(110, (255, 196, 86), 128)
        img.alpha_composite(glow, (int(hx - 110), int(hy - 90 - 110)))
        d = ImageDraw.Draw(img, "RGBA")
        d.rounded_rectangle((hx - 12, hy - 72, hx + 12, hy + 14), radius=4, fill=(248, 240, 220, 255), outline=OUTLINE, width=5)
        sw = math.sin(t * 16.0) * 3.0
        d.polygon([(hx - 9, hy - 74), (hx + sw, hy - 108), (hx + 9, hy - 74)], fill=(255, 178, 48, 255))
        return img
    return img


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
    action: str = "idle_breathe",
    facing: str = "three_quarter_right",
    walk_phase: float = 0.0,
    outfit: ActorOutfitSpec | None = None,
) -> Image.Image:
    w, h = HUMAN_W, HUMAN_H
    expr = normalize_expression(expression)
    is_female, coat, coat_dark, inner_shirt, accent, skin, skin_shadow, hair, rim = _human_palette_for_id(char_id)
    if outfit is not None:
        if outfit.top_color.strip():
            coat = parse_hex_rgba(outfit.top_color, 255, coat)
            coat_dark = (max(0, coat[0] - 32), max(0, coat[1] - 32), max(0, coat[2] - 32), 255)
        if outfit.accent_color.strip():
            accent = parse_hex_rgba(outfit.accent_color, 255, accent)
            rim = (accent[0], accent[1], accent[2], 175)
    phase = 0.0 if not is_female else 1.7
    breath = math.sin(time_sec * 2.25 + phase)
    yaw = _facing_yaw(facing, action, time_sec)
    is_back = facing == "back_three_quarter" and action != "turn_look"

    is_walking = action in ("walk_in_left", "walk_in_right", "walk_forward", "sprint")
    is_sprint = action == "sprint"
    is_crouch = action == "crouch_hide"
    is_recoil = action == "step_back_recoil"

    stride = walk_phase * math.pi * 2.0
    leg_amp = (1.15 if is_sprint else 0.72) if is_walking else 0.0
    walk_bob = -abs(math.sin(stride)) * (26.0 if is_sprint else 15.0) if is_walking else 0.0
    crouch_drop = 112.0 if is_crouch else 0.0
    lean_x = (36.0 if is_sprint else (14.0 if is_walking else (-34.0 if is_recoil else 0.0))) * (1.0 if yaw >= -0.05 else -1.0)

    # Subtle micro-jitter ONLY on wide_panic
    jx = math.sin(time_sec * 42.0) * 2.0 if expr == "wide_panic" else 0.0
    jy = math.cos(time_sec * 47.0) * 1.4 if expr == "wide_panic" else 0.0
    bob = breath * 4.5 + walk_bob + crouch_drop + jy
    cx = w * 0.5 + jx
    hcx = cx + lean_x * 0.75  # head center shifts slightly with sprint/recoil lean

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    # 1. Female back hair (ponytail shifts dynamically opposite facing yaw!)
    if is_female:
        sway = math.sin(time_sec * 2.4 + phase) * 8.0 + (-14.0 if is_sprint else 0.0)
        pt_side = -1.0 if yaw > 0.15 else 1.0
        draw.polygon(
            [
                (hcx + pt_side * 76, 170 + bob),
                (hcx + pt_side * 138, 224 + bob),
                (hcx + pt_side * 176 + sway, 376 + bob),
                (hcx + pt_side * 150 + sway, 514 + bob),
                (hcx + pt_side * 102 + sway * 0.6, 486 + bob),
                (hcx + pt_side * 104, 344 + bob),
                (hcx + pt_side * 72, 248 + bob),
            ],
            fill=hair,
            outline=OUTLINE,
            width=8,
        )
        draw.rounded_rectangle((hcx + pt_side * 102 - 14, 246 + bob, hcx + pt_side * 102 + 18, 268 + bob), radius=8, fill=accent, outline=OUTLINE, width=4)

    # 2. Grounded Articulated 2-Joint Legs & Boots (REAL walking, sprinting, crouching, recoil!)
    torso_top = 418 + bob
    hip_y = 746 + crouch_drop * 0.45 + walk_bob * 0.35
    draw.ellipse((cx - 148, 922, cx + 148, 968), fill=(4, 6, 12, 165))
    pants_col = (24, 28, 38, 255)
    boot_col = (14, 16, 22, 255)

    for leg_idx, side in enumerate((-1, 1)):
        hip_pt = (cx + side * 52, hip_y)
        if is_walking:
            ph = stride + (math.pi if leg_idx == 1 else 0.0)
            swing = math.sin(ph) * leg_amp
            lift = max(0.0, -math.cos(ph)) * (68.0 if is_sprint else 38.0)
            dir_sgn = 1.0 if yaw >= -0.05 else -1.0
            knee_pt = (hip_pt[0] + swing * 58.0 * dir_sgn + 14.0 * dir_sgn, hip_pt[1] + 92.0 - lift * 0.45)
            ankle_pt = (hip_pt[0] + swing * 96.0 * dir_sgn - 10.0 * dir_sgn, 922.0 - lift)
        elif is_crouch:
            knee_pt = (hip_pt[0] + side * 58, hip_pt[1] + 54)
            ankle_pt = (hip_pt[0] + side * 38, 922.0)
        elif is_recoil:
            if leg_idx == 0:
                knee_pt = (hip_pt[0] - 58, hip_pt[1] + 96)
                ankle_pt = (hip_pt[0] - 88, 922.0)
            else:
                knee_pt = (hip_pt[0] + 44, hip_pt[1] + 92)
                ankle_pt = (hip_pt[0] + 64, 922.0)
        else:
            knee_pt = (hip_pt[0] + side * 8, hip_pt[1] + 92)
            ankle_pt = (hip_pt[0] + side * 12, 922.0)
        _draw_bent_arm(draw, hip_pt, knee_pt, ankle_pt, 58, 48, pants_col, outline_w=7)
        toe_dir = 1.0 if yaw >= -0.05 else -1.0
        bx1 = ankle_pt[0] - (36 if toe_dir < 0 else 24)
        bx2 = ankle_pt[0] + (44 if toe_dir > 0 else 24)
        draw.rounded_rectangle((bx1, ankle_pt[1] - 12, bx2, ankle_pt[1] + 28), radius=14, fill=boot_col, outline=OUTLINE, width=6)

    # 3. Articulated Shoulders & Counter-Swinging Arms
    sh_l = (cx + lean_x * 0.55 - 126, torso_top + 42)
    sh_r = (cx + lean_x * 0.55 + 126, torso_top + 42)
    arm_swing = math.sin(stride) * (66.0 if is_sprint else 38.0) if is_walking else 0.0
    aim_deg = _flashlight_aim_deg(action, facing, time_sec)

    if action == "point_warn" or prop == "warning_hand":
        l_el, l_ha = (sh_l[0] - 28, torso_top + 168 + arm_swing * 0.4), (sh_l[0] - 14 - arm_swing * 0.6, torso_top + 286)
        r_el, r_ha = (sh_r[0] + 38, torso_top + 108), (sh_r[0] + 82, torso_top - 4 + math.sin(time_sec * 4.5) * 6.0)
    elif action == "sweep_flashlight" or prop == "flashlight":
        sw_ang = math.radians(aim_deg)
        l_el, l_ha = (sh_l[0] - 28, torso_top + 168 + arm_swing * 0.4), (sh_l[0] - 10 - arm_swing * 0.6, torso_top + 286)
        r_el = (sh_r[0] + 34, torso_top + 150)
        r_ha = (sh_r[0] + 52 + math.cos(sw_ang) * 28, torso_top + 96 + math.sin(sw_ang) * 44)
    elif prop in ("lantern", "lantern_off"):
        l_el, l_ha = (sh_l[0] - 28, torso_top + 168 + arm_swing * 0.4), (sh_l[0] - 10 - arm_swing * 0.6, torso_top + 280)
        r_el, r_ha = (sh_r[0] + 42, torso_top + 146), (sh_r[0] + 24, torso_top + 78 + breath * 3.0)
    elif is_recoil:
        l_el, l_ha = (sh_l[0] - 54, torso_top + 116), (sh_l[0] - 88, torso_top + 38)
        r_el, r_ha = (sh_r[0] + 58, torso_top + 112), (sh_r[0] + 92, torso_top + 26)
    elif prop == "salt_pouch":
        l_el, l_ha = (sh_l[0] - 24, torso_top + 166), (cx - 54, torso_top + 186)
        r_el, r_ha = (sh_r[0] + 24, torso_top + 166), (cx + 56, torso_top + 184)
    else:
        l_el = (sh_l[0] - 32, torso_top + 166 - arm_swing * 0.5)
        l_ha = (sh_l[0] - 16 - arm_swing, torso_top + 296 - abs(arm_swing) * 0.25)
        r_el = (sh_r[0] + 32, torso_top + 166 + arm_swing * 0.5)
        r_ha = (sh_r[0] + 16 + arm_swing, torso_top + 296 - abs(arm_swing) * 0.25)

    # Back/left arm behind torso
    _draw_bent_arm(draw, sh_l, l_el, l_ha, 52, 42, coat_dark, outline_w=7)
    draw.ellipse((l_ha[0] - 25, l_ha[1] - 23, l_ha[0] + 25, l_ha[1] + 23), fill=skin, outline=OUTLINE, width=6)

    # Tapered grounded torso with bold 9px Spike-Effect ink outline
    hem_y = 780 + crouch_drop * 0.45 + walk_bob * 0.35
    torso_poly = [
        (sh_l[0] - 8, torso_top + 26),
        (cx + lean_x * 0.55 - 70, torso_top - 4),
        (cx + lean_x * 0.55 + 70, torso_top - 4),
        (sh_r[0] + 8, torso_top + 26),
        (cx + 128, hem_y),
        (cx + 10, hem_y),
        (cx, hem_y - 16),
        (cx - 10, hem_y),
        (cx - 128, hem_y),
    ]
    draw.polygon(torso_poly, fill=coat, outline=OUTLINE, width=9)
    # Bright rim highlight arc along torso shoulder
    draw.line((cx + lean_x * 0.55 + 70, torso_top + 2, sh_r[0] + 2, torso_top + 32), fill=rim, width=6)

    if not is_back:
        tx = cx + lean_x * 0.55 + yaw * 14.0
        draw.polygon([(tx - 52, torso_top - 2), (tx, torso_top + 126), (tx + 52, torso_top - 2)], fill=inner_shirt, outline=OUTLINE, width=6)
        draw.polygon([(tx - 54, torso_top - 4), (tx - 98, torso_top + 96), (tx - 26, torso_top + 134), (tx, torso_top + 126)], fill=coat_dark, outline=OUTLINE, width=5)
        draw.polygon([(tx + 54, torso_top - 4), (tx + 98, torso_top + 96), (tx + 26, torso_top + 134), (tx, torso_top + 126)], fill=coat_dark, outline=OUTLINE, width=5)
        draw.line((tx, torso_top + 126, cx, hem_y - 16), fill=OUTLINE, width=7)
        if not is_female:
            draw.rounded_rectangle((tx - 90, torso_top + 162, tx - 30, torso_top + 206), radius=8, fill=coat_dark, outline=OUTLINE, width=4)
            draw.line((tx - 86, torso_top + 176, tx - 34, torso_top + 176), fill=accent, width=5)
        else:
            for bi in range(3):
                by = torso_top + 170 + bi * 56
                draw.ellipse((tx - 9, by - 9, tx + 9, by + 9), fill=coat_dark, outline=OUTLINE, width=4)

    # 4. Expressive Bold-Outlined 2.5D Head (LARGER for Spike-Effect readability!)
    neck_y = 354 + bob
    draw.rounded_rectangle((hcx - 34, neck_y, hcx + 34, torso_top + 32), radius=14, fill=skin, outline=OUTLINE, width=7)
    draw.pieslice((hcx - 32, neck_y - 8, hcx + 32, neck_y + 34), start=0, end=180, fill=skin_shadow)

    # Far & near ears shift with yaw
    ear_rx = 128.0
    if yaw > -0.35:
        draw.ellipse((hcx - ear_rx - 18, 210 + bob, hcx - ear_rx + 22, 278 + bob), fill=skin, outline=OUTLINE, width=7)
    if yaw < 0.35:
        draw.ellipse((hcx + ear_rx - 22, 210 + bob, hcx + ear_rx + 18, 278 + bob), fill=skin, outline=OUTLINE, width=7)

    # Bold high-contrast cartoon head
    face_box = (hcx - 126, 98 + bob, hcx + 126, 382 + bob)
    draw.ellipse(face_box, fill=hair if is_back else skin, outline=OUTLINE, width=9)
    draw.arc((hcx - 120, 104 + bob, hcx + 120, 376 + bob), start=295, end=48, fill=rim, width=7)

    if is_back:
        # Back-three-quarter view: full hair head + subtle side cheek sliver!
        draw.pieslice((hcx - 122, 118 + bob, hcx + 126, 372 + bob), start=300, end=52, fill=skin, outline=OUTLINE, width=6)
    else:
        fx = hcx + yaw * 34.0
        # Hair crown & bangs shifted slightly for 2.5D head turn (NO flat helmet chord across forehead!)
        if not is_female:
            draw.pieslice((hcx - 134, 80 + bob, hcx + 134, 272 + bob), start=172, end=368, fill=hair)
            draw.arc((hcx - 134, 80 + bob, hcx + 134, 272 + bob), start=175, end=365, fill=OUTLINE, width=9)
            draw.polygon(
                [
                    (hcx - 120, 178 + bob), (fx - 64, 152 + bob), (fx - 34, 194 + bob),
                    (fx + 2, 148 + bob), (fx + 42, 186 + bob), (fx + 76, 150 + bob),
                    (hcx + 120, 182 + bob), (hcx + 108, 116 + bob), (hcx - 108, 116 + bob),
                ],
                fill=hair,
            )
        else:
            draw.pieslice((hcx - 136, 82 + bob, hcx + 136, 286 + bob), start=172, end=368, fill=hair)
            draw.arc((hcx - 136, 82 + bob, hcx + 136, 286 + bob), start=175, end=365, fill=OUTLINE, width=9)
            draw.polygon([(hcx - 128, 210 + bob), (hcx - 102, 154 + bob), (fx - 12, 146 + bob), (fx - 54, 196 + bob), (hcx - 98, 248 + bob)], fill=hair)
            draw.polygon([(hcx + 128, 210 + bob), (hcx + 102, 154 + bob), (fx + 12, 146 + bob), (fx + 54, 196 + bob), (hcx + 98, 248 + bob)], fill=hair)

        # Oversized Spike-Effect expressive eyes + pupil shrink + dart saccades
        ey = 238 + bob
        eye_h = 30 if expr == "wide_panic" else (18 if expr == "whisper_tense" else 23)
        pupil_r = 7 if expr == "wide_panic" else (10 if expr in ("dread", "whisper_tense") else 13)
        dart = math.sin(time_sec * 3.7) * 4.0 if expr in ("dread", "wide_panic") else 0.0
        px_off = (-9.0 if eye_target == "look_left" else (9.0 if eye_target == "look_right" else 0.0)) + dart
        py_off = -8.0 if eye_target == "look_up_roof" else 0.0

        l_ex = fx - 46
        r_ex = fx + 46
        if blink:
            draw.line((l_ex - 26, ey + 2, l_ex + 22, ey + 6), fill=OUTLINE, width=8)
            draw.line((r_ex - 22, ey + 6, r_ex + 26, ey + 2), fill=OUTLINE, width=8)
        else:
            for side_i, ex in ((-1, l_ex), (1, r_ex)):
                ew = 29 if (yaw * side_i <= 0.1) else 24
                draw.ellipse((ex - ew, ey - eye_h, ex + ew, ey + eye_h), fill=(252, 253, 255, 255), outline=OUTLINE, width=6)
                ix = ex + px_off
                iy = ey + py_off
                draw.ellipse((ix - pupil_r, iy - pupil_r, ix + pupil_r, iy + pupil_r), fill=(12, 14, 22, 255))
                draw.ellipse((ix - pupil_r * 0.45, iy - pupil_r * 0.55, ix, iy - pupil_r * 0.10), fill=(255, 255, 255, 255))

        # Bold expressive eyebrows
        if expr == "wide_panic":
            draw.line((l_ex - 32, ey - 38, l_ex + 24, ey - 58), fill=hair, width=10)
            draw.line((r_ex - 24, ey - 58, r_ex + 32, ey - 38), fill=hair, width=10)
        elif expr == "whisper_tense":
            draw.line((l_ex - 30, ey - 30, l_ex + 22, ey - 44), fill=hair, width=9)
            draw.line((r_ex - 22, ey - 44, r_ex + 30, ey - 30), fill=hair, width=9)
        elif expr == "dread":
            draw.line((l_ex - 30, ey - 48, l_ex + 24, ey - 32), fill=hair, width=10)
            draw.line((r_ex - 24, ey - 32, r_ex + 30, ey - 48), fill=hair, width=10)
        else:
            draw.line((l_ex - 28, ey - 40, l_ex + 24, ey - 40), fill=hair, width=9)
            draw.line((r_ex - 24, ey - 40, r_ex + 28, ey - 40), fill=hair, width=9)

        # Animated rolling cartoon sweat drop on fear beats!
        if expr in ("dread", "wide_panic", "whisper_tense"):
            sw_p = (time_sec * 0.75) % 1.0
            sx = hcx + (-90 if yaw > 0 else 90)
            sy = 166 + bob + sw_p * 54.0
            draw.polygon([(sx, sy - 18), (sx - 11, sy + 4), (sx + 11, sy + 4)], fill=(158, 228, 255, 240), outline=OUTLINE, width=3)
            draw.ellipse((sx - 11, sy - 4, sx + 11, sy + 18), fill=(158, 228, 255, 240), outline=OUTLINE, width=3)

        # Clean nose line & expressive mouth
        draw.line((fx + 2, 266 + bob, fx - 5, 290 + bob), fill=skin_shadow, width=4)
        draw.line((fx - 5, 290 + bob, fx + 7, 292 + bob), fill=skin_shadow, width=4)

        my = 326 + bob
        amp = max(0.0, min(1.0, mouth_amp)) if is_speaking_in_universe else 0.0
        if amp < 0.06:
            if expr == "wide_panic":
                draw.rounded_rectangle((fx - 26, my - 7, fx + 26, my + 12), radius=8, fill=(72, 18, 28, 255), outline=OUTLINE, width=5)
            elif expr in ("dread", "whisper_tense"):
                draw.line([(fx - 24, my + 2), (fx - 8, my - 3), (fx + 8, my + 3), (fx + 24, my - 2)], fill=OUTLINE, width=6)
            else:
                draw.line((fx - 24, my, fx + 24, my), fill=OUTLINE, width=6)
        elif amp < 0.22:
            draw.rounded_rectangle((fx - 20, my - 6, fx + 20, my + 8), radius=6, fill=(76, 22, 32, 255), outline=OUTLINE, width=5)
        elif amp < 0.48:
            draw.rounded_rectangle((fx - 25, my - 10, fx + 25, my + 15), radius=10, fill=(74, 18, 28, 255), outline=OUTLINE, width=5)
            draw.rectangle((fx - 16, my - 7, fx + 16, my - 1), fill=(248, 246, 242, 255))
        else:
            draw.rounded_rectangle((fx - 28, my - 14, fx + 28, my + 22), radius=13, fill=(68, 14, 24, 255), outline=OUTLINE, width=5)
            draw.rectangle((fx - 19, my - 10, fx + 19, my - 2), fill=(248, 246, 242, 255))
            draw.ellipse((fx - 13, my + 7, fx + 13, my + 18), fill=(172, 58, 70, 255))

    if outfit is not None and outfit.headwear != "none":
        _draw_custom_headwear(draw, hcx, bob, outfit.headwear, coat, accent)

    # 5. Front/Right Articulated Arm & Barangay Survival Prop
    _draw_bent_arm(draw, sh_r, r_el, r_ha, 52, 42, coat, outline_w=7)
    draw.ellipse((sh_r[0] - 26, sh_r[1] - 26, sh_r[0] + 22, sh_r[1] + 26), fill=coat)

    custom_item = (outfit.hand_item.strip().lower() if outfit and outfit.hand_item else "")
    if custom_item in ("phone", "bolo", "rosary", "hammer", "candle"):
        img = _draw_custom_hand_item(img, draw, r_ha, custom_item, time_sec)
        d_h = ImageDraw.Draw(img, "RGBA")
        d_h.ellipse((r_ha[0] - 25, r_ha[1] - 23, r_ha[0] + 25, r_ha[1] + 23), fill=skin, outline=OUTLINE, width=6)
        return img

    if prop == "flashlight" or action == "sweep_flashlight":
        _draw_flashlight(draw, r_ha, time_sec, aim_deg=aim_deg)
        draw.ellipse((r_ha[0] - 25, r_ha[1] - 23, r_ha[0] + 25, r_ha[1] + 23), fill=skin, outline=OUTLINE, width=6)
    elif prop == "salt_pouch":
        _draw_salt_pouch(draw, ((l_ha[0] + r_ha[0]) * 0.5, (l_ha[1] + r_ha[1]) * 0.5))
        draw.ellipse((r_ha[0] - 24, r_ha[1] - 22, r_ha[0] + 24, r_ha[1] + 22), fill=skin, outline=OUTLINE, width=6)
    elif prop == "warning_hand" or action == "point_warn":
        draw.rounded_rectangle((r_ha[0] - 20, r_ha[1] - 24, r_ha[0] + 22, r_ha[1] + 22), radius=12, fill=skin, outline=OUTLINE, width=6)
        _draw_capsule(draw, (r_ha[0] - 2, r_ha[1] - 18), (r_ha[0] + 18, r_ha[1] - 62), 14, skin, outline_w=5)
    else:
        draw.ellipse((r_ha[0] - 25, r_ha[1] - 23, r_ha[0] + 25, r_ha[1] + 23), fill=skin, outline=OUTLINE, width=6)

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


def _render_tiyanak_rig(mouth_amp: float, time_sec: float, action: str = "drop_lunge") -> Image.Image:
    """Upgraded 2D articulated crawling/lunging Tiyanak with 4 scrambling clawed limbs & fanged jaw."""
    w, h = MONSTER_W, MONSTER_H
    cx = w * 0.5
    fast = action in ("drop_lunge", "stalk_closer", "sprint")
    freq = 9.5 if fast else 4.2
    scram = math.sin(time_sec * freq)
    scram_c = math.cos(time_sec * freq)
    lunge_bob = abs(scram) * (18.0 if fast else 8.0)

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    outline = (6, 4, 10, 255)
    skin_ash = (168, 174, 182, 255)
    skin_dark = (112, 118, 130, 255)
    blood_red = (182, 28, 40, 240)

    # Scrambling digitigrade hind legs (kick outward dynamically!)
    for idx, side in enumerate((-1, 1)):
        ph = scram if idx == 0 else -scram
        hip = (cx + side * 66, 610 + lunge_bob)
        knee = (cx + side * (162 + ph * 26), 720 + ph * 34)
        foot = (cx + side * (126 - ph * 18), 896 + abs(ph) * 28)
        _draw_bent_arm(draw, hip, knee, foot, 50, 34, skin_dark, outline_w=8, outline=outline)
        for ci, c_ang in enumerate((-0.45, 0.0, 0.45)):
            ang = math.pi * 0.5 + side * (0.15 + c_ang)
            tx = foot[0] + math.cos(ang) * 44
            ty = foot[1] + math.sin(ang) * 44
            draw.line((foot[0], foot[1], tx, ty), fill=(232, 224, 214, 255), width=7)

    # Hunched gaunt ribcage torso
    draw.polygon(
        [
            (cx - 104, 430 + lunge_bob), (cx + 104, 430 + lunge_bob),
            (cx + 84, 650 + lunge_bob), (cx, 690 + lunge_bob), (cx - 84, 650 + lunge_bob),
        ],
        fill=skin_dark,
        outline=outline,
        width=9,
    )
    for ry in (492, 536, 580):
        draw.arc((cx - 64, ry + lunge_bob, cx + 64, ry + 30 + lunge_bob), start=18, end=162, fill=(68, 72, 84, 255), width=5)

        # Oversized expressive pale-ash demonic head with thick 9px ink outline & dark messy hair crown
    hy = 290 + lunge_bob
    for hi in range(9):
        hx = cx - 128 + hi * 32
        hlen = 128 + ((hi * 31) % 66)
        hsw = math.sin(time_sec * 6.0 + hi) * 8.0
        draw.polygon([(hx - 24, hy - 86), (hx + 24, hy - 86), (hx + hsw, hy - 86 - hlen * 0.45)], fill=(12, 10, 16, 255), outline=outline, width=4)
    draw.ellipse((cx - 152, hy - 146, cx + 152, hy + 158), fill=skin_ash, outline=outline, width=10)
    # Recessed lower cheek & brow cel-shadow for dramatic horror depth
    draw.pieslice((cx - 144, hy - 140, cx + 144, hy + 150), start=188, end=352, fill=(134, 140, 152, 255))
    draw.pieslice((cx - 140, hy - 134, cx + 140, hy - 4), start=180, end=360, fill=(16, 12, 20, 255))
    draw.polygon([(cx - 138, hy - 68), (cx - 90, hy - 34), (cx - 32, hy - 80), (cx + 12, hy - 26), (cx + 72, hy - 74), (cx + 138, hy - 58), (cx + 132, hy - 118), (cx - 132, hy - 118)], fill=(16, 12, 20, 255))
    # Dark under-eye hollows + crimson-amber predator eyes with radial glow
    eye_sp = _get_radial_glow(42, (230, 57, 70), 190)
    for ex in (cx - 58, cx + 58):
        img.alpha_composite(eye_sp, (int(ex - 42), int(hy - 18 - 42)))
    draw = ImageDraw.Draw(img, "RGBA")
    for side, ex in ((-1, cx - 58), (1, cx + 58)):
        draw.ellipse((ex - 34, hy - 42, ex + 34, hy + 6), fill=(10, 6, 12, 255))
        draw.ellipse((ex - 15, hy - 30, ex + 15, hy - 6), fill=(255, 224, 92, 255))
        draw.ellipse((ex - 6, hy - 26, ex + 6, hy - 14), fill=(255, 255, 240, 255))
        # Fierce slanted brow ridge
        draw.line((ex + side * 42, hy - 54, ex - side * 24, hy - 34), fill=outline, width=10)

    # Snapping wide needle-fang jaw
    jaw_open = 64 if (fast or mouth_amp > 0.15) else 40
    draw.polygon(
        [(cx - 86, hy + 40), (cx + 86, hy + 40), (cx + 68, hy + 40 + jaw_open), (cx, hy + 56 + jaw_open), (cx - 68, hy + 40 + jaw_open)],
        fill=(54, 6, 14, 255),
        outline=outline,
        width=8,
    )
    for fi in range(-3, 4):
        fx = cx + fi * 18
        fh = 26 if abs(fi) in (1, 3) else 18
        draw.polygon([(fx - 7, hy + 42), (fx + 7, hy + 42), (fx, hy + 42 + fh)], fill=(248, 246, 240, 255))
        draw.polygon([(fx - 6, hy + 38 + jaw_open), (fx + 6, hy + 38 + jaw_open), (fx, hy + 38 + jaw_open - fh * 0.7)], fill=(248, 246, 240, 255))
    # Subtle blood drool streak from fang corner
    draw.line((cx + 42, hy + 68, cx + 46, hy + 112 + abs(scram) * 20), fill=blood_red, width=6)

    # Reaching foreground clawed arms lunging toward viewer!
    for idx, side in enumerate((-1, 1)):
        ph = scram_c if idx == 0 else -scram_c
        sh = (cx + side * 98, 456 + lunge_bob)
        el = (cx + side * (224 + ph * 22), 516 - ph * 28)
        wr = (cx + side * (252 + ph * 18), 356 + ph * 48)
        _draw_bent_arm(draw, sh, el, wr, 46, 36, skin_ash, outline_w=9, outline=outline)
        for ci, c_ang in enumerate((-0.48, 0.0, 0.48)):
            ang = -math.pi * 0.5 + side * (0.28 + c_ang)
            clen = 78 - abs(ci - 1) * 8
            px_n, py_n = -math.sin(ang), math.cos(ang)
            tx = wr[0] + math.cos(ang) * clen
            ty = wr[1] + math.sin(ang) * clen
            draw.polygon([(wr[0] + px_n * 9, wr[1] + py_n * 9), (wr[0] - px_n * 9, wr[1] - py_n * 9), (tx, ty)], fill=(238, 234, 224, 255), outline=outline, width=4)
            draw.ellipse((tx - 4, ty - 4, tx + 4, ty + 4), fill=blood_red)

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


def _render_parametric_creature_rig(
    char_id: str,
    anatomy: CreatureAnatomySpec,
    mouth_amp: float,
    time_sec: float,
    action: str = "stalk_closer",
) -> Image.Image:
    """Universal bold-outlined 2D folklore creature builder driven by LLM CreatureAnatomySpec."""
    w, h = MONSTER_W, MONSTER_H
    cx = w * 0.5
    body = parse_hex_rgba(anatomy.body_color, 252, (98, 102, 118, 252))
    body_dark = (max(0, body[0] - 34), max(0, body[1] - 34), max(0, body[2] - 34), 255)
    eye_col = parse_hex_rgba(anatomy.eye_color, 255, (255, 59, 48, 255))
    eye_glow = _get_radial_glow(38, eye_col[:3], 185)
    outline = (6, 4, 10, 255)
    fast = action in ("drop_lunge", "stalk_closer", "sprint")
    ph = time_sec * (7.5 if fast else 3.2)
    bob = abs(math.sin(ph)) * (16.0 if fast else 7.0)
    arch = anatomy.archetype
    if arch == "auto":
        cid = char_id.lower()
        if any(k in cid for k in ("sigbin", "hound", "dog", "beast", "amomo")):
            arch = "quadruped_crawler"
        elif any(k in cid for k in ("pugot", "headless", "priest")):
            arch = "headless_humanoid"
        elif any(k in cid for k in ("santelmo", "orb", "fire", "spirit", "ghost")):
            arch = "floating_spirit_orb"
        elif any(k in cid for k in ("wing", "bird", "bat", "wakwak")):
            arch = "winged_predator"
        else:
            arch = "crawling_imp"

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")

    if arch == "quadruped_crawler":
        # Grounded contact shadow + 4 articulated prowling/lunging legs
        d.ellipse((cx - 210, 910, cx + 210, 962), fill=(4, 4, 8, 155))
        for li, (hx_o, back) in enumerate(((-145, True), (-88, True), (82, False), (140, False))):
            swing = math.sin(ph + li * 1.5) * (36.0 if fast else 18.0)
            lift = max(0.0, -math.cos(ph + li * 1.5)) * 34.0
            hip = (cx + hx_o, 650 - (48 if back else 0) + bob * 0.6)
            knee = (hip[0] + swing * 0.55 - (34 if back else -22), hip[1] + 128 - lift * 0.4)
            paw = (hip[0] + swing, 922 - lift)
            _draw_bent_arm(d, hip, knee, paw, 52 if back else 44, 34, body_dark if li % 2 else body, outline_w=8, outline=outline)
            d.ellipse((paw[0] - 24, paw[1] - 12, paw[0] + 28, paw[1] + 22), fill=body_dark, outline=outline, width=5)
        # Hunched muscular predator torso + ridged spine
        d.polygon([(cx - 178, 560 + bob), (cx - 48, 490 + bob), (cx + 158, 548 + bob), (cx + 168, 704 + bob), (cx - 148, 728 + bob)], fill=body, outline=outline, width=9)
        for sx in range(-120, 130, 50):
            d.polygon([(cx + sx - 16, 535 + bob), (cx + sx, 482 + bob), (cx + sx + 16, 535 + bob)], fill=body_dark, outline=outline, width=5)
        # Snarling head projecting forward-right
        hx, hy = cx + 166, 522 + bob
        if anatomy.has_horns:
            d.polygon([(hx - 36, hy - 68), (hx - 92, hy - 186), (hx + 4, hy - 94)], fill=(28, 22, 32, 255), outline=outline, width=7)
            d.polygon([(hx + 14, hy - 72), (hx - 18, hy - 196), (hx + 54, hy - 86)], fill=(28, 22, 32, 255), outline=outline, width=7)
        d.ellipse((hx - 98, hy - 90, hx + 118, hy + 88), fill=body, outline=outline, width=9)
        img.alpha_composite(eye_glow, (int(hx + 28 - 38), int(hy - 24 - 38)))
        d = ImageDraw.Draw(img, "RGBA")
        d.ellipse((hx + 12, hy - 38, hx + 46, hy - 8), fill=eye_col, outline=outline, width=5)
        if anatomy.has_fangs:
            jaw = 46 if (fast or mouth_amp > 0.15) else 24
            d.polygon([(hx + 20, hy + 20), (hx + 124, hy + 22), (hx + 108, hy + 22 + jaw), (hx + 16, hy + 30 + jaw)], fill=(52, 8, 16, 255), outline=outline, width=6)
            for fx in (hx + 46, hx + 76, hx + 102):
                d.polygon([(fx - 7, hy + 22), (fx + 7, hy + 22), (fx, hy + 46)], fill=(248, 246, 238, 255))
        return img

    if arch == "headless_humanoid":
        wisp = _get_radial_glow(64, (190, 28, 44), 108)
        for i in range(6):
            my = int(280 - ((time_sec * 95 + i * 28) % 160))
            mx = int(cx + math.sin(time_sec * 2.8 + i) * 38)
            img.alpha_composite(wisp, (mx - 64, my - 64))
        d = ImageDraw.Draw(img, "RGBA")
        d.ellipse((cx - 170, 940, cx + 170, 992), fill=(4, 4, 8, 160))
        d.polygon([(cx - 168, 340 + bob * 0.4), (cx + 168, 340 + bob * 0.4), (cx + 132, 926), (cx + 54, 878), (cx, 940), (cx - 58, 882), (cx - 134, 926)], fill=body, outline=outline, width=9)
        d.ellipse((cx - 58, 304 + bob * 0.4, cx + 58, 356 + bob * 0.4), fill=(92, 16, 24, 255), outline=outline, width=7)
        for side in (-1, 1):
            sw = math.sin(ph) * 26.0 * side
            _draw_bent_arm(d, (cx + side * 158, 390 + bob * 0.4), (cx + side * 246, 560 + sw), (cx + side * 224, 740 + sw * 1.3), 56, 42, body_dark, outline_w=8, outline=outline)
        img.alpha_composite(eye_glow, (int(cx - 38), int(480 - 38)))
        d = ImageDraw.Draw(img, "RGBA")
        # Glowing cursed eyes burning inside the chest!
        for ex in (cx - 42, cx + 42):
            d.ellipse((ex - 16, 466, ex + 16, 496), fill=eye_col, outline=outline, width=4)
        return img

    if arch == "floating_spirit_orb":
        hy = 460 + math.sin(time_sec * 3.1) * 42.0
        aura = _get_radial_glow(220, body[:3], 155)
        img.alpha_composite(aura, (int(cx - 220), int(hy - 220)))
        d = ImageDraw.Draw(img, "RGBA")
        for wi in range(5):
            ang = time_sec * 2.8 + wi * (math.pi * 0.4)
            wx = cx + math.cos(ang) * 185.0
            wy = hy + math.sin(ang) * 110.0
            d.ellipse((wx - 22, wy - 22, wx + 22, wy + 22), fill=(eye_col[0], eye_col[1], eye_col[2], 220), outline=outline, width=4)
        d.ellipse((cx - 128, hy - 128, cx + 128, hy + 128), fill=body, outline=outline, width=9)
        d.ellipse((cx - 86, hy - 86, cx + 86, hy + 86), fill=(min(255, body[0] + 65), min(255, body[1] + 65), min(255, body[2] + 65), 240))
        for ex in (cx - 38, cx + 38):
            d.ellipse((ex - 18, hy - 22, ex + 18, hy + 18), fill=(10, 8, 16, 255))
            d.ellipse((ex - 8, hy - 10, ex + 8, hy + 6), fill=eye_col)
        return img

    # winged_predator / towering_brute / crawling_imp fallback
    if arch == "winged_predator":
        flap = math.sin(ph * 1.1) * 32.0
        for side in (-1, 1):
            d.polygon([(cx + side * 60, 420 + bob), (cx + side * 320, 210 + flap + bob), (cx + side * 356, 480 + flap * 0.6), (cx + side * 140, 560 + bob)], fill=body_dark, outline=outline, width=8)
    hy = 270 + bob
    d.polygon([(cx - 126, 410 + bob), (cx + 126, 410 + bob), (cx + 98, 760 + bob), (cx - 98, 760 + bob)], fill=body, outline=outline, width=9)
    for side in (-1, 1):
        sw = math.sin(ph) * 30.0 * side
        _draw_bent_arm(d, (cx + side * 116, 436 + bob), (cx + side * 214, 580 + sw), (cx + side * 196, 790 + sw), 50, 38, body_dark, outline_w=8, outline=outline)
        _draw_bent_arm(d, (cx + side * 62, 740 + bob), (cx + side * 94, 860), (cx + side * 78, 956), 54, 38, body_dark, outline_w=8, outline=outline)
    if anatomy.has_horns:
        d.polygon([(cx - 72, hy - 68), (cx - 148, hy - 188), (cx - 18, hy - 96)], fill=(26, 20, 32, 255), outline=outline, width=7)
        d.polygon([(cx + 72, hy - 68), (cx + 148, hy - 188), (cx + 18, hy - 96)], fill=(26, 20, 32, 255), outline=outline, width=7)
    d.ellipse((cx - 118, hy - 118, cx + 118, hy + 124), fill=body, outline=outline, width=9)
    for ex in (cx - 46, cx + 46):
        img.alpha_composite(eye_glow, (int(ex - 38), int(hy - 12 - 38)))
    d = ImageDraw.Draw(img, "RGBA")
    for ex in (cx - 46, cx + 46):
        d.ellipse((ex - 20, hy - 26, ex + 20, hy + 8), fill=eye_col, outline=outline, width=5)
    if anatomy.has_fangs:
        d.polygon([(cx - 56, hy + 46), (cx + 56, hy + 46), (cx + 42, hy + 94), (cx - 42, hy + 94)], fill=(52, 8, 16, 255), outline=outline, width=6)
        for fx in (cx - 32, cx, cx + 32):
            d.polygon([(fx - 8, hy + 48), (fx + 8, hy + 48), (fx, hy + 72)], fill=(248, 246, 240, 255))
    return img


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
    action: str = "idle_breathe",
    facing: str = "three_quarter_right",
    walk_phase: float = 0.0,
    outfit: ActorOutfitSpec | None = None,
    creature: CreatureAnatomySpec | None = None,
) -> Image.Image:
    """Render one live bold-outlined 2D character or articulated/parametric folklore monster RGBA patch."""
    cid = char_id.lower().strip()
    if creature is not None and creature.archetype != "auto":
        return _render_parametric_creature_rig(cid, creature, mouth_amp, time_sec, action=action)
    if cid == "manananggal_shadow":
        return _render_manananggal_rig(expression, mouth_amp, time_sec * (1.8 if action in ("drop_lunge", "stalk_closer") else 1.0))
    if cid == "kapre_shadow":
        return _render_kapre_rig(mouth_amp, time_sec * (1.5 if action in ("drop_lunge", "stalk_closer") else 1.0))
    if cid == "white_lady":
        return _render_white_lady_rig(mouth_amp, time_sec * (1.6 if action in ("drop_lunge", "stalk_closer") else 1.0))
    if cid == "tikbalang_shadow":
        return _render_tikbalang_rig(mouth_amp, time_sec * (1.8 if action in ("drop_lunge", "stalk_closer") else 1.0))
    if cid == "tiyanak_shadow":
        return _render_tiyanak_rig(mouth_amp, time_sec, action=action)
    if cid == "aswang_shadow":
        return _render_aswang_rig(mouth_amp, time_sec * (1.8 if action in ("drop_lunge", "stalk_closer") else 1.0))
    if cid == "duwende_shadow":
        return _render_duwende_rig(mouth_amp, time_sec)
    if creature is not None:
        return _render_parametric_creature_rig(cid, creature, mouth_amp, time_sec, action=action)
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
        action=action,
        facing=facing,
        walk_phase=walk_phase,
        outfit=outfit,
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
