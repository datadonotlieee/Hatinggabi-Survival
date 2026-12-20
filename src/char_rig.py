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

from PIL import Image, ImageDraw, ImageFilter

from src.schema import EyeTarget, ExpressionType, PropType

OUTLINE = (10, 12, 18, 255)
HUMAN_W, HUMAN_H = 580, 860
MONSTER_W, MONSTER_H = 760, 920


def normalize_expression(expr: str) -> str:
    e = expr.lower().strip()
    if e == "scared":
        return "wide_panic"
    if e == "alert":
        return "dread"
    if e in ("neutral", "dread", "wide_panic", "whisper_tense"):
        return e
    return "neutral"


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
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        r = width * 0.5
        draw.ellipse((p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r), fill=fill, outline=outline, width=outline_w)
        return
    nx = -dy / length
    ny = dx / length
    r_out = width * 0.5 + outline_w * 0.65
    r_in = width * 0.5

    # Outer outline capsule
    quad_out = [
        (p1[0] + nx * r_out, p1[1] + ny * r_out),
        (p2[0] + nx * r_out, p2[1] + ny * r_out),
        (p2[0] - nx * r_out, p2[1] - ny * r_out),
        (p1[0] - nx * r_out, p1[1] - ny * r_out),
    ]
    draw.ellipse((p1[0] - r_out, p1[1] - r_out, p1[0] + r_out, p1[1] + r_out), fill=outline)
    draw.ellipse((p2[0] - r_out, p2[1] - r_out, p2[0] + r_out, p2[1] + r_out), fill=outline)
    draw.polygon(quad_out, fill=outline)

    # Inner fill capsule
    quad_in = [
        (p1[0] + nx * r_in, p1[1] + ny * r_in),
        (p2[0] + nx * r_in, p2[1] + ny * r_in),
        (p2[0] - nx * r_in, p2[1] - ny * r_in),
        (p1[0] - nx * r_in, p1[1] - ny * r_in),
    ]
    draw.ellipse((p1[0] - r_in, p1[1] - r_in, p1[0] + r_in, p1[1] + r_in), fill=fill)
    draw.ellipse((p2[0] - r_in, p2[1] - r_in, p2[0] + r_in, p2[1] + r_in), fill=fill)
    draw.polygon(quad_in, fill=fill)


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
        # Subtle warm radial aura around glass
        glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        r = 108 + 12 * math.sin(t * 17.0)
        gd.ellipse((hx - r, top_y + 52 - r, hx + r, top_y + 52 + r), fill=(255, 184, 72, 74))
        gd.ellipse((hx - 56, top_y + 52 - 56, hx + 56, top_y + 52 + 56), fill=(255, 222, 128, 105))
        img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(radius=18)))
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
    phase = 0.0 if char_id == "juan" else 1.7
    breath = math.sin(time_sec * 2.25 + phase)

    # Terror jitter on wide_panic
    jx = math.sin(time_sec * 47.0) * 2.4 if expr == "wide_panic" else (math.sin(time_sec * 18.0) * 0.8 if expr == "whisper_tense" else 0.0)
    jy = math.cos(time_sec * 53.0) * 1.8 if expr == "wide_panic" else 0.0
    bob = breath * 4.5 + jy
    cx = w * 0.5 + jx

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    if char_id == "juan":
        coat = (36, 62, 94, 255)
        coat_dark = (21, 38, 60, 255)
        inner_shirt = (22, 26, 36, 255)
        accent = (242, 178, 72, 255)
        skin = (206, 158, 122, 255)
        skin_shadow = (164, 118, 86, 255)
        hair = (20, 19, 25, 255)
        rim = (124, 232, 255, 92)
    else:
        # Maria: warm barangay maroon cardigan/jacket, clean hair silhouette (NO headset, NO dark neck shape!)
        coat = (122, 46, 62, 255)
        coat_dark = (78, 28, 40, 255)
        inner_shirt = (28, 34, 48, 255)
        accent = (228, 186, 120, 255)
        skin = (216, 170, 138, 255)
        skin_shadow = (172, 128, 98, 255)
        hair = (28, 20, 24, 255)
        rim = (255, 196, 128, 96)

    # 1. Maria back hair (side-swept loose ponytail & shoulder drape strictly BEHIND head/shoulders,
    #    keeping neck & jawline bright and uncluttered so nothing reads like a beard!)
    if char_id == "maria":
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

    # Back/left arm behind torso rim
    _draw_capsule(draw, sh_l, l_el, 54, coat_dark, outline_w=7)
    _draw_capsule(draw, l_el, l_ha, 44, coat_dark, outline_w=7)
    draw.ellipse((l_ha[0] - 24, l_ha[1] - 22, l_ha[0] + 24, l_ha[1] + 22), fill=skin, outline=OUTLINE, width=6)

    # Tapered grounded torso + jacket silhouette
    torso_poly = [
        (cx - 126, torso_top + 22),
        (cx - 72, torso_top - 4),
        (cx + 72, torso_top - 4),
        (cx + 126, torso_top + 22),
        (cx + 142, 854),
        (cx - 142, 854),
    ]
    draw.polygon(torso_poly, fill=coat, outline=OUTLINE, width=8)
    # Rounded shoulder caps
    draw.ellipse((sh_l[0] - 42, sh_l[1] - 34, sh_l[0] + 44, sh_l[1] + 54), fill=coat, outline=OUTLINE, width=7)
    draw.ellipse((sh_r[0] - 44, sh_r[1] - 34, sh_r[0] + 42, sh_r[1] + 54), fill=coat, outline=OUTLINE, width=7)

    # Inner shirt & lapels
    draw.polygon([(cx - 56, torso_top - 2), (cx, torso_top + 132), (cx + 56, torso_top - 2)], fill=inner_shirt, outline=OUTLINE, width=6)
    draw.polygon([(cx - 58, torso_top - 4), (cx - 102, torso_top + 96), (cx - 28, torso_top + 138), (cx, torso_top + 132)], fill=coat_dark, outline=OUTLINE, width=5)
    draw.polygon([(cx + 58, torso_top - 4), (cx + 102, torso_top + 96), (cx + 28, torso_top + 138), (cx, torso_top + 132)], fill=coat_dark, outline=OUTLINE, width=5)
    draw.line((cx, torso_top + 132, cx, 852), fill=OUTLINE, width=7)

    if char_id == "juan":
        # Provincial rain jacket chest pocket & shoulder strap
        draw.rounded_rectangle((cx - 94, torso_top + 168, cx - 34, torso_top + 214), radius=8, fill=coat_dark, outline=OUTLINE, width=4)
        draw.line((cx - 90, torso_top + 182, cx - 38, torso_top + 182), fill=accent, width=5)
        # Subtle zipper tab
        draw.rounded_rectangle((cx + 8, torso_top + 160, cx + 24, torso_top + 190), radius=4, fill=accent, outline=OUTLINE, width=3)
    else:
        # Maria cardigan buttons & hem seam
        for bi in range(4):
            by = torso_top + 178 + bi * 74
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
    if char_id == "juan":
        draw.pieslice((cx - 118, 92 + bob, cx + 118, 282 + bob), start=172, end=368, fill=hair, outline=OUTLINE, width=7)
        # Short tousled front locks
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
    else:
        # Maria clean parted front hair & temple wisps (keeps ears/jaw/neck clearly visible!)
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
            outline=OUTLINE,
            width=4,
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
            outline=OUTLINE,
            width=4,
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

    # 6. Front/Right Articulated Arm & Barangay Survival Prop
    _draw_capsule(draw, sh_r, r_el, 54, coat, outline_w=7)
    _draw_capsule(draw, r_el, r_ha, 44, coat, outline_w=7)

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

    # Subtle crimson rim glow behind severed mist torso
    mist_glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    mgd = ImageDraw.Draw(mist_glow)
    for i in range(18):
        phase_m = (time_sec * 0.85 + i * 0.19) % 1.0
        mx = cx + math.sin(i * 2.3 + time_sec * 1.4) * (36 + (i % 5) * 20)
        my = 560 + hover_y + phase_m * 220.0
        rad = 18 + (i % 4) * 14
        alpha = int((1.0 - phase_m) * (105 if i % 3 else 78))
        col = (28, 12, 22, alpha) if i % 4 else (168, 32, 44, int(alpha * 0.55))
        mgd.ellipse((mx - rad, my - rad, mx + rad, my + rad), fill=col)
    img = Image.alpha_composite(img, mist_glow.filter(ImageFilter.GaussianBlur(radius=14)))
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
    # Faint rib silhouette arcs
    for ry in (392, 434, 476):
        draw.arc((cx - 58, ry + hover_y, cx + 58, ry + 32 + hover_y), start=20, end=160, fill=(44, 30, 44, 180), width=4)

    # Elongated 3-Clawed Reaching Hands
    twitch = math.sin(time_sec * 8.5) * 8.0
    for side in (-1, 1):
        sh = (cx + side * 86, sh_y + 20)
        el = (cx + side * 144, sh_y + 152 + side * twitch * 0.4)
        wr = (cx + side * 126, sh_y + 286 + twitch * side)
        _draw_capsule(draw, sh, el, 34, body_fill, outline_w=6, outline=outline)
        _draw_capsule(draw, el, wr, 24, body_fill, outline_w=6, outline=outline)
        # 3 long razor claws
        for ci, c_ang in enumerate((-0.42, 0.0, 0.42)):
            ang = math.pi * 0.5 + side * (-0.28 + c_ang)
            tx = wr[0] + math.cos(ang) * (54 - abs(ci - 1) * 6)
            ty = wr[1] + math.sin(ang) * (56 - abs(ci - 1) * 6)
            mx = (wr[0] + tx) * 0.5 - side * 8
            my = (wr[1] + ty) * 0.5
            draw.line([wr, (mx, my), (tx, ty)], fill=(208, 198, 212, 245), width=6)

    # Gaunt Head + 11 Asymmetric Hanging Jagged Hair Strands
    head_y = 148 + hover_y
    hair_sway = math.sin(time_sec * 2.6) * 6.0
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

    # Angular gaunt head contour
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

    # Hollow Glowing Pale-Yellow + Crimson Predator Eyes with sharp V-brows (NO frown!)
    eye_y = head_y + 100
    eye_glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    eg = ImageDraw.Draw(eye_glow)
    for ex in (cx - 30, cx + 30):
        eg.ellipse((ex - 26, eye_y - 18, ex + 26, eye_y + 18), fill=(230, 57, 70, 175))
        eg.ellipse((ex - 13, eye_y - 10, ex + 13, eye_y + 10), fill=(255, 230, 109, 215))
    img = Image.alpha_composite(img, eye_glow.filter(ImageFilter.GaussianBlur(radius=9)))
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
    # Glowing amber eyes
    eg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ed = ImageDraw.Draw(eg)
    for ex in (cx - 52, cx + 52):
        ed.ellipse((ex - 26, 172, ex + 26, 214), fill=(255, 162, 42, 185))
    img = Image.alpha_composite(img, eg.filter(ImageFilter.GaussianBlur(radius=10)))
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
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(glow).polygon([(cx - 88, 290 + hover), (cx + 88, 290 + hover), (cx + 178, 858), (cx - 178, 858)], fill=(190, 224, 248, 72))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(radius=22)))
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


def export_static_char_sprites(chars_dir: Path, force: bool = False) -> list[str]:
    """Export real-alpha PNG previews in assets/chars/ for Gate 1 & UI thumbnails."""
    chars_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    char_specs: list[tuple[str, tuple[str, ...], PropType]] = [
        ("juan", ("neutral", "dread", "wide_panic", "whisper_tense", "scared", "alert"), "lantern"),
        ("maria", ("neutral", "dread", "wide_panic", "whisper_tense", "scared", "alert"), "warning_hand"),
        ("manananggal_shadow", ("alert", "wide_panic"), "none"),
        ("kapre_shadow", ("alert",), "none"),
        ("white_lady", ("alert",), "none"),
    ]

    for cid, exprs, default_prop in char_specs:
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
        src_expr = "alert" if cid in ("manananggal_shadow", "kapre_shadow", "white_lady") else "neutral"
        if force or not fallback.exists():
            shutil.copy2(chars_dir / f"{cid}_{src_expr}_mouth_closed.png", fallback)
            written.append(fallback.name)

    return written
