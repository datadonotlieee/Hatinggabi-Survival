"""Procedural offline horror asset & episode generator for hatinggabi-studio.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, CPU-only (Pillow + NumPy only).
2. Memory safety: Writes real-alpha RGBA PNG sprites, 1080x1920 horror PNG
   backgrounds, and 24 kHz mono PCM WAV foley/drone directly to disk.
3. Local export ONLY: Seeds strictly inside `./assets/` and `./episodes/`.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.schema import EpisodeScript

SAMPLE_RATE = 24000


def _write_wav_mono_int16(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _vertical_gradient(width: int, height: int, top_rgb: tuple[int, int, int], bottom_rgb: tuple[int, int, int]) -> Image.Image:
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    top = np.array(top_rgb, dtype=np.float32)[None, :]
    bot = np.array(bottom_rgb, dtype=np.float32)[None, :]
    grad = np.clip(top * (1.0 - t) + bot * t, 0, 255).astype(np.uint8)
    arr = np.repeat(grad[:, None, :], width, axis=1)
    return Image.fromarray(arr)


def _generate_sari_sari_bg(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    w, h = 1080, 1920
    img = _vertical_gradient(w, h, (6, 9, 20), (20, 28, 52)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    rng = np.random.default_rng(42)
    for _ in range(95):
        sx = int(rng.integers(20, w - 20))
        sy = int(rng.integers(20, 760))
        sr = int(rng.integers(1, 3))
        draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(220, 232, 255, int(rng.integers(100, 230))))

    moon_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(moon_layer)
    mx, my = 805, 310
    md.ellipse((mx - 190, my - 190, mx + 190, my + 190), fill=(165, 195, 245, 36))
    md.ellipse((mx - 115, my - 115, mx + 115, my + 115), fill=(205, 222, 255, 64))
    img = Image.alpha_composite(img, moon_layer.filter(ImageFilter.GaussianBlur(radius=28)))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((mx - 62, my - 62, mx + 62, my + 62), fill=(238, 244, 255, 255))

    for x in range(-40, w + 80, 95):
        th = int(rng.integers(130, 240))
        draw.ellipse((x - 75, 1080 - th, x + 75, 1180), fill=(9, 14, 26, 255))

    # Utility poles & sagging wires
    draw.rectangle((145, 210, 168, 1280), fill=(12, 16, 26, 255))
    draw.rectangle((92, 260, 222, 276), fill=(12, 16, 26, 255))
    draw.rectangle((915, 250, 936, 1280), fill=(12, 16, 26, 255))
    draw.rectangle((866, 295, 984, 310), fill=(12, 16, 26, 255))
    for wy_off in (0, 28, 56):
        pts = [(-20 + (i / 39.0) * (w + 40), 266 + wy_off + 64.0 * math.sin((i / 39.0) * math.pi)) for i in range(40)]
        draw.line(pts, fill=(10, 14, 24, 220), width=4)

    # Storefront & corrugated roof
    draw.polygon([(250, 825), (860, 795), (890, 850), (220, 878)], fill=(38, 48, 68, 255))
    draw.rectangle((270, 858, 840, 1280), fill=(24, 30, 44, 255))
    for rx in range(258, 865, 34):
        draw.line((rx, 822, rx - 14, 870), fill=(16, 22, 32, 190), width=4)

    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.rectangle((335, 910, 765, 1145), fill=(255, 178, 72, 130))
    gd.polygon([(335, 1145), (765, 1145), (930, 1650), (170, 1650)], fill=(255, 168, 60, 42))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(radius=34)))
    draw = ImageDraw.Draw(img, "RGBA")

    draw.rectangle((355, 930, 745, 1125), fill=(255, 192, 98, 232), outline=(18, 22, 32, 255), width=8)
    for gx in range(395, 735, 42):
        draw.line((gx, 930, gx, 1125), fill=(36, 34, 42, 215), width=5)
    for gy in (995, 1060):
        draw.line((355, gy, 745, gy), fill=(36, 34, 42, 215), width=5)
    draw.rectangle((325, 1122, 775, 1152), fill=(58, 42, 30, 255))
    draw.rectangle((370, 868, 730, 914), fill=(158, 38, 42, 255), outline=(22, 16, 20, 255), width=4)

    draw.rectangle((0, 1280, w, h), fill=(12, 15, 24, 255))
    for i in range(18):
        py = 1300 + i * 32
        spread = 170 + i * 16
        draw.ellipse((540 - spread, py, 540 + spread, py + 22), fill=(255, 185, 90, max(12, 68 - i * 3)))

    rain = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rain)
    for _ in range(160):
        rx = int(rng.integers(0, w))
        ry = int(rng.integers(0, h))
        rd.line((rx, ry, rx - 8, ry + int(rng.integers(26, 70))), fill=(185, 210, 245, 38), width=2)
    img = Image.alpha_composite(img, rain)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "PNG", optimize=True)
    return True


def _generate_bunker_bg(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    w, h = 1080, 1920
    img = _vertical_gradient(w, h, (8, 12, 18), (18, 28, 38)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    for row in range(0, 1240, 110):
        draw.line((0, row, w, row), fill=(28, 38, 48, 160), width=3)
        offset = 90 if (row // 110) % 2 else 0
        for col in range(-offset, w, 180):
            draw.line((col, row, col, row + 110), fill=(28, 38, 48, 140), width=3)

    draw.rectangle((80, 620, 1000, 646), fill=(36, 44, 52, 255))
    draw.rectangle((534, 0, 546, 260), fill=(16, 20, 26, 255))
    draw.polygon([(475, 290), (605, 290), (635, 326), (445, 326)], fill=(48, 56, 68, 255))

    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.polygon([(495, 326), (585, 326), (980, 1420), (100, 1420)], fill=(255, 208, 128, 44))
    gd.ellipse((460, 270, 620, 410), fill=(255, 218, 140, 150))
    gd.rectangle((140, 960, 480, 1175), fill=(46, 232, 160, 88))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(radius=32)))
    draw = ImageDraw.Draw(img, "RGBA")

    draw.ellipse((518, 314, 562, 358), fill=(255, 238, 190, 255))
    draw.rectangle((0, 1220, w, 1280), fill=(58, 42, 30, 255))
    draw.rectangle((0, 1280, w, h), fill=(16, 20, 26, 255))

    draw.rounded_rectangle((150, 990, 465, 1220), radius=14, fill=(30, 38, 46, 255), outline=(66, 82, 96, 255), width=5)
    draw.rectangle((180, 1022, 435, 1096), fill=(10, 34, 28, 255), outline=(46, 214, 152, 220), width=3)
    for dx in range(195, 425, 16):
        dh = 24 if dx % 32 == 0 else 12
        draw.line((dx, 1086, dx, 1086 - dh), fill=(84, 248, 180, 230), width=3)
    draw.line((312, 1026, 312, 1092), fill=(255, 107, 107, 255), width=4)
    for kx in (212, 272):
        draw.ellipse((kx - 20, 1134, kx + 20, 1174), fill=(56, 66, 78, 255), outline=(120, 140, 156, 255), width=3)
    for gy in range(1126, 1196, 12):
        draw.line((332, gy, 432, gy), fill=(14, 18, 22, 255), width=5)
    draw.line((448, 990, 490, 560), fill=(120, 134, 148, 255), width=6)

    draw.rectangle((635, 760, 955, 1095), fill=(72, 50, 34, 255), outline=(34, 24, 18, 255), width=10)
    draw.rectangle((670, 795, 795, 925), fill=(224, 214, 188, 230))
    draw.rectangle((818, 820, 920, 945), fill=(210, 204, 182, 230))
    draw.rectangle((715, 952, 880, 1055), fill=(218, 198, 162, 230))
    draw.line((735, 818, 870, 845), fill=(185, 48, 48, 220), width=4)
    draw.line((870, 845, 795, 975), fill=(185, 48, 48, 220), width=4)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "PNG", optimize=True)
    return True


def _generate_nipa_hut_bg(path: Path, force: bool = False) -> bool:
    """Claustrophobic dark bamboo interior under a corrugated tin roof."""
    if path.exists() and not force:
        return False
    w, h = 1080, 1920
    img = _vertical_gradient(w, h, (16, 10, 18), (9, 12, 20)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    # Corrugated tin roof ceiling with crimson moonlight bleeding through a crack
    draw.polygon([(0, 0), (w, 0), (w, 690), (0, 740)], fill=(26, 28, 36, 255))
    for rx in range(-20, w + 40, 56):
        draw.line((rx, 0, rx - 40, 725), fill=(14, 16, 22, 220), width=10)
        draw.line((rx + 18, 0, rx - 22, 725), fill=(46, 50, 64, 120), width=4)

    # Eerie crimson crack light from torn roof seam
    crack_glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cd = ImageDraw.Draw(crack_glow)
    cd.polygon([(460, 410), (620, 410), (880, 1280), (190, 1280)], fill=(220, 48, 62, 65))
    cd.polygon([(470, 420), (610, 390), (640, 425), (440, 455)], fill=(255, 110, 118, 175))
    img = Image.alpha_composite(img, crack_glow.filter(ImageFilter.GaussianBlur(radius=30)))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.polygon([(478, 416), (602, 398), (618, 418), (464, 434)], fill=(255, 198, 202, 220))

    # Bamboo wall slats & cross-rafters
    for wx in range(0, w, 46):
        draw.rectangle((wx, 690, wx + 38, 1490), fill=(36, 26, 20, 255), outline=(14, 10, 8, 210), width=2)
    draw.rectangle((0, 680, w, 728), fill=(52, 34, 22, 255))
    draw.rectangle((0, 1160, w, 1200), fill=(42, 28, 18, 255))
    # Window with wooden shutter slightly ajar + banana leaves outside
    draw.rectangle((700, 830, 960, 1140), fill=(14, 20, 34, 255), outline=(28, 18, 12, 255), width=12)
    draw.polygon([(705, 1135), (810, 930), (855, 1135)], fill=(12, 36, 28, 220))
    draw.polygon([(835, 1135), (945, 900), (955, 1135)], fill=(10, 28, 24, 235))
    draw.rectangle((700, 830, 745, 1140), fill=(48, 32, 20, 255))
    # Claw scratch gouges on left wall
    for s_off in (-18, 0, 18):
        draw.line((200 + s_off, 870, 290 + s_off, 1030), fill=(12, 8, 10, 225), width=6)

    # Dark bamboo slat floor
    draw.rectangle((0, 1490, w, h), fill=(18, 14, 12, 255))
    for fy in range(1505, h, 42):
        draw.line((0, fy, w, fy), fill=(8, 6, 6, 200), width=5)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "PNG", optimize=True)
    return True


def _generate_balete_forest_bg(path: Path, force: bool = False) -> bool:
    """Twisted Balete tree with hanging aerial roots, amber mist & fireflies."""
    if path.exists() and not force:
        return False
    w, h = 1080, 1920
    img = _vertical_gradient(w, h, (6, 12, 16), (18, 22, 20)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    rng = np.random.default_rng(606)

    # Eerie crimson-amber moon behind branches
    moon = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(moon)
    md.ellipse((280, 260, 800, 780), fill=(215, 84, 58, 52))
    md.ellipse((410, 380, 670, 640), fill=(248, 188, 120, 105))
    img = Image.alpha_composite(img, moon.filter(ImageFilter.GaussianBlur(radius=34)))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((460, 430, 620, 590), fill=(252, 212, 164, 210))

    # Distant forest trunks
    for tx in range(30, w, 130):
        tw = int(rng.integers(32, 68))
        draw.rectangle((tx, 460, tx + tw, 1540), fill=(10, 16, 16, 220))

    # Giant central Balete canopy & gnarled trunk
    draw.polygon([(400, 1540), (430, 800), (260, 460), (820, 440), (650, 800), (700, 1540)], fill=(12, 10, 12, 255))
    draw.ellipse((40, 200, 1040, 680), fill=(8, 14, 14, 250))
    draw.ellipse((-40, 80, 620, 520), fill=(6, 12, 12, 255))
    draw.ellipse((460, 60, 1140, 540), fill=(6, 12, 12, 255))

    # Hanging aerial roots
    for rx in range(95, 985, 42):
        rlen = int(rng.integers(420, 980))
        sway = int(rng.integers(-30, 30))
        draw.line((rx, 500, rx + sway, 500 + rlen), fill=(18, 14, 14, 235), width=int(rng.integers(4, 11)))

    # Glowing fireflies & ember dust
    ff = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(ff)
    for _ in range(42):
        fx = int(rng.integers(80, w - 80))
        fy = int(rng.integers(580, 1560))
        fd.ellipse((fx - 8, fy - 8, fx + 8, fy + 8), fill=(255, 208, 92, 175))
    img = Image.alpha_composite(img, ff.filter(ImageFilter.GaussianBlur(radius=4)))
    draw = ImageDraw.Draw(img, "RGBA")

    # Muddy jungle path
    draw.polygon([(0, 1500), (w, 1500), (w, h), (0, h)], fill=(12, 11, 10, 255))
    draw.polygon([(460, 1500), (620, 1500), (790, h), (290, h)], fill=(26, 20, 16, 255))

    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "PNG", optimize=True)
    return True


def _generate_highway_fog_bg(path: Path, force: bool = False) -> bool:
    """Wet provincial highway at 3 AM with lonely waiting shed & sodium lamp."""
    if path.exists() and not force:
        return False
    w, h = 1080, 1920
    img = _vertical_gradient(w, h, (8, 12, 24), (24, 30, 44)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    rng = np.random.default_rng(707)

    # Distant mountain ridge
    pts = [(0, 1060), (200, 920), (420, 990), (660, 880), (900, 960), (w, 900), (w, 1160), (0, 1160)]
    draw.polygon(pts, fill=(11, 15, 26, 255))

    # Lonely waiting shed on right side
    draw.polygon([(620, 940), (980, 920), (1000, 960), (600, 980)], fill=(38, 44, 58, 255))
    draw.rectangle((640, 968, 960, 1290), fill=(18, 22, 32, 255), outline=(44, 52, 68, 255), width=4)
    draw.rectangle((660, 1160, 940, 1190), fill=(68, 52, 38, 255))

    # Flickering amber sodium streetlight on left
    draw.rectangle((210, 480, 232, 1340), fill=(26, 30, 38, 255))
    draw.rectangle((210, 480, 355, 498), fill=(26, 30, 38, 255))
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.polygon([(310, 510), (390, 510), (740, 1520), (40, 1520)], fill=(255, 178, 72, 68))
    gd.ellipse((260, 445, 440, 570), fill=(255, 210, 128, 190))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(radius=32)))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((326, 492, 378, 522), fill=(255, 236, 178, 255))

    # Wet asphalt perspective road
    draw.rectangle((0, 1280, w, h), fill=(13, 16, 24, 255))
    draw.polygon([(470, 1280), (610, 1280), (960, h), (120, h)], fill=(20, 24, 34, 255))
    for i in range(6):
        y1 = 1310 + i * 105
        y2 = y1 + 52
        draw.polygon([(534 - i, y1), (546 + i, y1), (550 + i * 2, y2), (530 - i * 2, y2)], fill=(226, 184, 88, 190))

    # Rain streaks
    rain = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rain)
    for _ in range(130):
        rx = int(rng.integers(0, w))
        ry = int(rng.integers(0, h))
        rd.line((rx, ry, rx - 10, ry + int(rng.integers(28, 72))), fill=(210, 224, 248, 34), width=2)
    img = Image.alpha_composite(img, rain)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "PNG", optimize=True)
    return True


def _generate_abandoned_chapel_bg(path: Path, force: bool = False) -> bool:
    """Dark abandoned chapel corridor with arched moonbeam & candle altar."""
    if path.exists() and not force:
        return False
    w, h = 1080, 1920
    img = _vertical_gradient(w, h, (10, 8, 16), (22, 16, 26)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")

    # Side stone corridor walls converging slightly
    draw.polygon([(0, 0), (260, 420), (260, 1380), (0, h)], fill=(24, 20, 28, 255))
    draw.polygon([(w, 0), (820, 420), (820, 1380), (w, h)], fill=(24, 20, 28, 255))

    # Arched stained-glass window at end of corridor
    draw.rounded_rectangle((410, 470, 670, 1080), radius=130, fill=(28, 42, 74, 255), outline=(14, 10, 16, 255), width=12)
    draw.line((540, 470, 540, 1080), fill=(18, 14, 22, 255), width=10)
    draw.line((410, 740, 670, 740), fill=(18, 14, 22, 255), width=10)

    # Moonbeam & warm candle altar glow
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.polygon([(420, 620), (660, 620), (840, 1650), (240, 1650)], fill=(150, 185, 245, 58))
    for cx in (460, 540, 620):
        gd.ellipse((cx - 56, 1060, cx + 56, 1180), fill=(255, 168, 62, 110))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(radius=28)))
    draw = ImageDraw.Draw(img, "RGBA")

    # Wooden altar & candles
    draw.rectangle((400, 1180, 680, 1360), fill=(48, 30, 22, 255), outline=(18, 12, 10, 255), width=6)
    for cx in (460, 540, 620):
        draw.rectangle((cx - 8, 1126, cx + 8, 1180), fill=(238, 228, 206, 255))
        draw.ellipse((cx - 7, 1104, cx + 7, 1128), fill=(255, 214, 96, 255))

    # Stone tile floor
    draw.polygon([(260, 1380), (820, 1380), (w, h), (0, h)], fill=(16, 13, 18, 255))
    for fy in range(1420, h, 85):
        draw.line((0, fy, w, fy), fill=(8, 6, 10, 210), width=4)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "PNG", optimize=True)
    return True


def _draw_character_sprite(
    char_id: str,
    expression: str,
    state: str,
    out_path: Path,
    force: bool = False,
) -> bool:
    if out_path.exists() and not force:
        return False

    w, h = 560, 840
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")

    if char_id == "manananggal_shadow":
        # Terrifying winged folklore silhouette with glowing crimson eyes
        wing_color = (14, 10, 18, 248)
        glow_eye = (255, 48, 68, 255)
        # Bat-like outstretched wings
        draw.polygon([(280, 260), (24, 80), (18, 390), (140, 320), (200, 440), (255, 360)], fill=wing_color)
        draw.polygon([(280, 260), (536, 80), (542, 390), (420, 320), (360, 440), (305, 360)], fill=wing_color)
        # Upper torso (severed drifting waist wisps)
        draw.polygon([(195, 290), (365, 290), (340, 620), (295, 560), (275, 650), (240, 560), (210, 610)], fill=(18, 12, 22, 250))
        # Tangled hair & pale skull silhouette
        draw.ellipse((195, 92, 365, 310), fill=(12, 8, 16, 255))
        draw.ellipse((218, 130, 342, 292), fill=(36, 28, 38, 255))
        # Glowing eyes (blink dims them)
        if state != "blink":
            eye_glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            eg = ImageDraw.Draw(eye_glow)
            eg.ellipse((232, 186, 272, 220), fill=(255, 36, 56, 175))
            eg.ellipse((288, 186, 328, 220), fill=(255, 36, 56, 175))
            img = Image.alpha_composite(img, eye_glow.filter(ImageFilter.GaussianBlur(radius=8)))
            draw = ImageDraw.Draw(img, "RGBA")
            draw.ellipse((244, 196, 262, 210), fill=glow_eye)
            draw.ellipse((298, 196, 316, 210), fill=glow_eye)
        # Snarling jaw mouth
        if state == "mouth_open":
            draw.ellipse((254, 238, 306, 286), fill=(68, 8, 16, 255))
        elif state == "mouth_half":
            draw.rounded_rectangle((256, 244, 304, 268), radius=8, fill=(68, 8, 16, 255))
        else:
            draw.arc((254, 236, 306, 272), start=190, end=350, fill=(220, 60, 72, 220), width=5)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, "PNG", optimize=True)
        return True

    if char_id == "kapre_shadow":
        # Towering tree-giant silhouette with glowing amber eyes & cigar ember
        draw.rounded_rectangle((70, 210, 490, 835), radius=120, fill=(14, 11, 10, 250))
        draw.ellipse((150, 56, 410, 326), fill=(16, 12, 11, 255))
        # Wild mossy shoulder ridge
        draw.ellipse((36, 200, 220, 390), fill=(18, 24, 18, 245))
        draw.ellipse((340, 200, 524, 390), fill=(18, 24, 18, 245))
        if state != "blink":
            eg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            ed = ImageDraw.Draw(eg)
            ed.ellipse((212, 156, 264, 202), fill=(255, 162, 42, 190))
            ed.ellipse((296, 156, 348, 202), fill=(255, 162, 42, 190))
            img = Image.alpha_composite(img, eg.filter(ImageFilter.GaussianBlur(radius=10)))
            draw = ImageDraw.Draw(img, "RGBA")
            draw.ellipse((226, 168, 250, 188), fill=(255, 224, 102, 255))
            draw.ellipse((310, 168, 334, 188), fill=(255, 224, 102, 255))
        # Glowing oversized cigar + ember smoke
        draw.rectangle((290, 240, 430, 266), fill=(68, 42, 26, 255))
        cg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(cg).ellipse((410, 228, 466, 282), fill=(255, 72, 28, 210))
        img = Image.alpha_composite(img, cg.filter(ImageFilter.GaussianBlur(radius=10)))
        draw = ImageDraw.Draw(img, "RGBA")
        draw.ellipse((426, 242, 446, 264), fill=(255, 196, 110, 255))
        if state == "mouth_open":
            draw.rounded_rectangle((242, 232, 318, 282), radius=12, fill=(58, 12, 12, 255))
        elif state == "mouth_half":
            draw.rounded_rectangle((246, 238, 314, 264), radius=10, fill=(58, 12, 12, 255))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, "PNG", optimize=True)
        return True

    if char_id == "white_lady":
        # Pale veiled Kaperosa apparition in tattered white gown
        gown_glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(gown_glow)
        gd.polygon([(195, 290), (365, 290), (455, 836), (105, 836)], fill=(190, 224, 248, 85))
        img = Image.alpha_composite(img, gown_glow.filter(ImageFilter.GaussianBlur(radius=22)))
        draw = ImageDraw.Draw(img, "RGBA")
        draw.polygon([(205, 310), (355, 310), (430, 838), (370, 800), (310, 838), (255, 798), (195, 838), (130, 810)], fill=(214, 228, 240, 238))
        # Long dark veil / hair draping shoulders
        draw.rounded_rectangle((156, 86, 404, 470), radius=120, fill=(18, 20, 28, 250))
        draw.ellipse((194, 134, 366, 336), fill=(214, 222, 230, 255))
        # Hollow dark eye sockets with pale cyan pinpoint
        if state != "blink":
            draw.ellipse((220, 206, 268, 246), fill=(12, 16, 24, 255))
            draw.ellipse((292, 206, 340, 246), fill=(12, 16, 24, 255))
            draw.ellipse((238, 220, 250, 232), fill=(150, 242, 255, 240))
            draw.ellipse((310, 220, 322, 232), fill=(150, 242, 255, 240))
        if state == "mouth_open":
            draw.ellipse((254, 266, 306, 318), fill=(16, 18, 24, 255))
        elif state == "mouth_half":
            draw.ellipse((258, 272, 302, 302), fill=(16, 18, 24, 255))
        else:
            draw.line((258, 286, 302, 286), fill=(36, 40, 48, 220), width=5)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, "PNG", optimize=True)
        return True

    if char_id == "juan":
        coat, coat_dark, accent = (38, 66, 98, 255), (22, 40, 62, 255), (245, 178, 72, 255)
        skin, hair, outline = (212, 164, 128, 255), (24, 22, 28, 255), (10, 12, 18, 255)
    else:
        coat, coat_dark, accent = (118, 44, 58, 255), (74, 26, 36, 255), (82, 226, 178, 255)
        skin, hair, outline = (220, 176, 144, 255), (30, 20, 26, 255), (14, 10, 16, 255)

    draw.rounded_rectangle((112, 430, 448, 830), radius=76, fill=coat, outline=outline, width=8)
    draw.polygon([(210, 430), (280, 560), (350, 430)], fill=coat_dark)
    draw.line((280, 560, 280, 822), fill=outline, width=7)
    if char_id == "juan":
        draw.rectangle((164, 432, 198, 610), fill=(26, 30, 38, 255), outline=outline, width=4)
        draw.rounded_rectangle((158, 520, 204, 560), radius=8, fill=accent, outline=outline, width=4)
    else:
        draw.rounded_rectangle((340, 540, 404, 590), radius=8, fill=(24, 34, 44, 255), outline=accent, width=4)

    draw.rectangle((236, 365, 324, 456), fill=skin, outline=outline, width=6)
    if char_id == "juan":
        draw.ellipse((116, 70, 444, 412), fill=coat_dark, outline=outline, width=8)
    else:
        draw.rounded_rectangle((132, 112, 428, 468), radius=120, fill=hair, outline=outline, width=8)

    draw.ellipse((158, 128, 402, 392), fill=skin, outline=outline, width=8)
    draw.pieslice((152, 110, 408, 308), start=180, end=360, fill=hair, outline=outline, width=6)
    if char_id == "maria":
        draw.arc((126, 86, 434, 336), start=185, end=355, fill=(32, 38, 48, 255), width=16)
        draw.rounded_rectangle((116, 232, 166, 314), radius=16, fill=(42, 48, 58, 255), outline=accent, width=4)
        draw.rounded_rectangle((394, 232, 444, 314), radius=16, fill=(42, 48, 58, 255), outline=accent, width=4)
        draw.line((142, 294, 232, 344), fill=(36, 42, 52, 255), width=8)
        draw.ellipse((222, 334, 248, 358), fill=accent, outline=outline, width=3)

    ey = 252
    if state == "blink":
        draw.line((198, ey, 254, ey + 4), fill=outline, width=8)
        draw.line((306, ey + 4, 362, ey), fill=outline, width=8)
    else:
        pupil_r = 10 if expression == "scared" else 14
        eye_h = 26 if expression == "scared" else 20
        for ex in (226, 334):
            draw.ellipse((ex - 26, ey - eye_h, ex + 26, ey + eye_h), fill=(250, 252, 255, 255), outline=outline, width=5)
            draw.ellipse((ex - pupil_r, ey - pupil_r, ex + pupil_r, ey + pupil_r), fill=(18, 22, 30, 255))
            draw.ellipse((ex - 6, ey - 8, ex - 1, ey - 3), fill=(255, 255, 255, 255))

    if expression == "scared":
        draw.line((194, 210, 252, 194), fill=hair, width=9)
        draw.line((308, 194, 366, 210), fill=hair, width=9)
    elif expression == "alert":
        draw.line((194, 200, 252, 214), fill=hair, width=9)
        draw.line((308, 214, 366, 200), fill=hair, width=9)
    else:
        draw.line((196, 208, 252, 206), fill=hair, width=8)
        draw.line((308, 206, 364, 208), fill=hair, width=8)

    draw.line((280, 272, 274, 300), fill=(168, 120, 90, 255), width=4)
    my = 338
    if state in ("mouth_closed", "blink"):
        if expression == "scared":
            draw.arc((254, my - 8, 306, my + 24), start=195, end=345, fill=outline, width=7)
        else:
            draw.line((254, my, 306, my), fill=outline, width=7)
    elif state == "mouth_half":
        draw.rounded_rectangle((250, my - 10, 310, my + 16), radius=12, fill=(92, 28, 38, 255), outline=outline, width=6)
    else:
        draw.rounded_rectangle((246, my - 16, 314, my + 26), radius=16, fill=(78, 18, 28, 255), outline=outline, width=6)
        draw.rectangle((258, my - 12, 302, my - 2), fill=(242, 240, 236, 255))

    draw.arc((154, 124, 406, 396), start=295, end=40, fill=(accent[0], accent[1], accent[2], 125), width=5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, "PNG", optimize=True)
    return True


def _generate_rain_ambience(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    duration = 4.0
    n = int(SAMPLE_RATE * duration)
    rng = np.random.default_rng(101)
    noise = rng.normal(0.0, 0.35, n).astype(np.float32)
    rain = np.convolve(noise, np.ones(9, dtype=np.float32) / 9.0, mode="same")
    rain -= np.convolve(rain, np.ones(45, dtype=np.float32) / 45.0, mode="same")
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rumble = 0.08 * np.sin(2.0 * math.pi * 48.0 * t) * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.25 * t))
    fade = int(SAMPLE_RATE * 0.08)
    env = np.ones(n, dtype=np.float32)
    env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    _write_wav_mono_int16(path, (rain * 0.72 + rumble) * env * 0.55)
    return True


def _generate_horror_drone_low(path: Path, force: bool = False) -> bool:
    """6.0s eerie low sub-bass + detuned tritone horror drone."""
    if path.exists() and not force:
        return False
    duration = 6.0
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    sub = 0.48 * np.sin(2.0 * math.pi * 41.2 * t)
    dissonance = 0.22 * np.sin(2.0 * math.pi * 58.3 * t + 0.4)
    wobble = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.33 * t)
    air_rng = np.random.default_rng(777)
    air = np.convolve(air_rng.normal(0.0, 0.08, n).astype(np.float32), np.ones(25, dtype=np.float32) / 25.0, mode="same")
    fade = int(SAMPLE_RATE * 0.12)
    env = np.ones(n, dtype=np.float32)
    env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    _write_wav_mono_int16(path, ((sub + dissonance) * wobble + air) * env * 0.75)
    return True


def _generate_tin_roof_scratch(path: Path, force: bool = False) -> bool:
    """Metallic corrugated claw scrape across tin roof."""
    if path.exists() and not force:
        return False
    duration = 1.4
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(404)
    screech = np.sin(2.0 * math.pi * (1450.0 + 380.0 * np.sin(2.0 * math.pi * 3.5 * t)) * t)
    scrape = np.convolve(rng.normal(0.0, 0.6, n).astype(np.float32), np.ones(3, dtype=np.float32) / 3.0, mode="same")
    corrugation = 0.35 + 0.65 * np.abs(np.sin(2.0 * math.pi * 9.0 * t))
    env = np.minimum(1.0, t / 0.06) * np.minimum(1.0, (duration - t) / 0.18)
    _write_wav_mono_int16(path, (screech * 0.25 + scrape * 0.65) * corrugation * env * 0.65)
    return True


def _generate_rafter_impact(path: Path, force: bool = False) -> bool:
    """Violent heavy roof slam / thud impact."""
    if path.exists() and not force:
        return False
    duration = 0.95
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(505)
    boom = np.sin(2.0 * math.pi * (95.0 - 52.0 * np.minimum(1.0, t / 0.25)) * t) * np.exp(-9.0 * t)
    crack = rng.normal(0.0, 0.65, n).astype(np.float32) * np.exp(-26.0 * t)
    _write_wav_mono_int16(path, (boom * 0.92 + crack * 0.45) * 0.92)
    return True


def _generate_heavy_knock(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    duration = 0.85
    n = int(SAMPLE_RATE * duration)
    sig = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(202)
    for start_s, amp in ((0.05, 0.85), (0.31, 0.75), (0.58, 0.95)):
        idx = int(start_s * SAMPLE_RATE)
        length = int(0.14 * SAMPLE_RATE)
        t = np.linspace(0.0, 0.14, length, endpoint=False, dtype=np.float32)
        wood = np.sin(2.0 * math.pi * (112.0 - 46.0 * (t / 0.14)) * t) * np.exp(-30.0 * t)
        thump = rng.normal(0.0, 0.25, length).astype(np.float32) * np.exp(-55.0 * t)
        sig[idx : idx + length] += (wood * 0.9 + thump * 0.4) * amp
    _write_wav_mono_int16(path, sig)
    return True


def _generate_radio_static(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    duration = 0.65
    n = int(SAMPLE_RATE * duration)
    rng = np.random.default_rng(303)
    smooth = np.convolve(rng.normal(0.0, 0.55, n).astype(np.float32), np.ones(4, dtype=np.float32) / 4.0, mode="same")
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    squelch = 0.25 * np.sin(2.0 * math.pi * (920.0 + 420.0 * t) * t) * np.exp(-6.0 * t)
    env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (duration - t) / 0.08)
    _write_wav_mono_int16(path, (smooth * 0.65 + squelch) * env * 0.72)
    return True


def _generate_heartbeat(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    duration = 1.1
    n = int(SAMPLE_RATE * duration)
    sig = np.zeros(n, dtype=np.float32)
    for start_s, freq, amp in ((0.08, 62.0, 0.90), (0.34, 52.0, 0.68)):
        idx = int(start_s * SAMPLE_RATE)
        length = int(0.18 * SAMPLE_RATE)
        t = np.linspace(0.0, 0.18, length, endpoint=False, dtype=np.float32)
        sig[idx : idx + length] += np.sin(2.0 * math.pi * freq * t) * np.exp(-19.0 * t) * amp
    _write_wav_mono_int16(path, sig)
    return True


def _write_episode(path: Path, script: EpisodeScript, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(script.model_dump(), indent=2), encoding="utf-8")
    return True


def _build_demo_midnight_knock() -> EpisodeScript:
    return EpisodeScript(
        episode_id="demo_midnight_knock",
        title="Rule #1 After Midnight",
        subtitle="Hatinggabi Survival",
        night_number=1,
        dawn_countdown_start="01:30",
        max_word_cap=120,
        tts_engine="auto",
        caption_style="horror_3color",
        scenes=[
            {
                "scene_id": "scene_01_storefront",
                "background": "sari_sari_midnight.png",
                "dawn_timer_start": "01:30",
                "ambient_sfx": "rain_ambience.wav",
                "drone_sfx": "horror_drone_low.wav",
                "camera": {"effect": "slow_zoom_in", "intensity": 0.06},
                "lighting": {"fog_density": 0.25, "darkness_level": 0.22, "flashlight_sweep": False},
                "sfx_triggers": [{"sfx_id": "heavy_knock.wav", "offset_sec": 0.35, "gain_db": -5.0}],
                "characters": [{"char_id": "juan", "position": "center", "scale": 1.0, "expression": "alert"}],
                "dialogue": [
                    {
                        "speaker": "juan",
                        "text": "If you hear three knocks after midnight, lock the shutter.",
                        "delivery": "baritone",
                        "red_keywords": ["three", "knocks", "midnight", "lock"],
                        "pause_after_sec": 0.35,
                    },
                ],
            },
            {
                "scene_id": "scene_02_radio_room",
                "background": "bunker_radio_room.png",
                "ambient_sfx": "rain_ambience.wav",
                "drone_sfx": "horror_drone_low.wav",
                "camera": {"effect": "handheld_tremor", "intensity": 0.05},
                "lighting": {"fog_density": 0.14, "darkness_level": 0.28, "flashlight_sweep": True},
                "sfx_triggers": [{"sfx_id": "radio_static.wav", "offset_sec": 0.2, "gain_db": -8.0}],
                "characters": [
                    {"char_id": "maria", "position": "left", "scale": 0.94, "expression": "scared"},
                    {"char_id": "juan", "position": "right", "scale": 0.94, "expression": "scared"},
                ],
                "dialogue": [
                    {
                        "speaker": "maria",
                        "text": "Do not answer the voice outside the door.",
                        "delivery": "whisper",
                        "whisper_silence_cut": True,
                        "red_keywords": ["not", "voice"],
                        "pause_after_sec": 0.35,
                    },
                ],
            },
        ],
    )


def _build_night_05_manananggal() -> EpisodeScript:
    """Flagship ~50-55s Philippine folklore horror Short exercising every feature."""
    return EpisodeScript(
        episode_id="night_05_manananggal_roof",
        title="The Third Scratch on the Roof",
        subtitle="Hatinggabi Survival",
        night_number=5,
        dawn_countdown_start="02:15",
        continues_from_choice="B",
        max_word_cap=190,
        tts_engine="auto",
        caption_style="horror_3color",
        scenes=[
            {
                "scene_id": "scene_01_choice_bridge",
                "background": "sari_sari_midnight.png",
                "dawn_timer_start": "02:15",
                "ambient_sfx": "rain_ambience.wav",
                "ambient_gain_db": -20.0,
                "drone_sfx": "horror_drone_low.wav",
                "drone_gain_db": -22.0,
                "camera": {"effect": "slow_zoom_in", "intensity": 0.08},
                "lighting": {"fog_density": 0.30, "darkness_level": 0.26, "flashlight_sweep": False},
                "transition_in": "fade_black",
                "sfx_triggers": [{"sfx_id": "heavy_knock.wav", "offset_sec": 0.4, "gain_db": -5.0}],
                "characters": [{"char_id": "juan", "position": "center", "scale": 1.0, "expression": "alert"}],
                "dialogue": [
                    {
                        "speaker": "juan",
                        "text": "Since you chose B and killed the lantern, the street went blind before three A.M.",
                        "delivery": "baritone",
                        "red_keywords": ["killed", "blind", "three"],
                        "speed": 0.96,
                        "pause_after_sec": 0.32,
                    },
                    {
                        "speaker": "juan",
                        "text": "Every dog in the barangay stopped barking at the exact same second.",
                        "delivery": "baritone",
                        "red_keywords": ["stopped", "barking"],
                        "speed": 0.96,
                        "pause_after_sec": 0.30,
                    },
                ],
            },
            {
                "scene_id": "scene_02_split_rafters",
                "background": "nipa_hut_tin_roof.png",
                "dawn_timer_start": "01:58",
                "ambient_sfx": "rain_ambience.wav",
                "ambient_gain_db": -21.0,
                "drone_sfx": "horror_drone_low.wav",
                "drone_gain_db": -22.0,
                "camera": {"effect": "pan_right", "intensity": 0.07},
                "lighting": {"fog_density": 0.24, "darkness_level": 0.32, "flashlight_sweep": True},
                "split_screen": {
                    "enabled": True,
                    "layout": "top_bottom",
                    "panel_a_background": "sari_sari_midnight.png",
                    "panel_a_char_id": "juan",
                    "panel_a_label": "CHOICE A — BARRED DOOR",
                    "panel_b_label": "CHOICE B — UNDER THE ROOF",
                },
                "transition_in": "glitch_cut",
                "sfx_triggers": [
                    {"sfx_id": "tin_roof_scratch.wav", "offset_sec": 0.45, "gain_db": -6.0},
                    {"sfx_id": "radio_static.wav", "offset_sec": 3.4, "gain_db": -10.0},
                ],
                "characters": [
                    {"char_id": "maria", "position": "left", "scale": 0.90, "expression": "scared"},
                    {"char_id": "juan", "position": "right", "scale": 0.90, "expression": "alert"},
                ],
                "dialogue": [
                    {
                        "speaker": "juan",
                        "text": "If you took Choice A, you stayed behind steel bars. Instead, you crawled under corrugated tin.",
                        "delivery": "urgent",
                        "red_keywords": ["steel", "bars", "corrugated", "tin"],
                        "speed": 1.0,
                        "pause_after_sec": 0.28,
                    },
                    {
                        "speaker": "maria",
                        "text": "Then the first scratch slid straight down the seam above our heads.",
                        "delivery": "urgent",
                        "red_keywords": ["scratch", "above"],
                        "speed": 0.98,
                        "pause_after_sec": 0.28,
                    },
                ],
            },
            {
                "scene_id": "scene_03_whisper_cut",
                "background": "bunker_radio_room.png",
                "dawn_timer_start": "01:41",
                "ambient_sfx": "rain_ambience.wav",
                "ambient_gain_db": -22.0,
                "drone_sfx": "horror_drone_low.wav",
                "drone_gain_db": -22.0,
                "camera": {"effect": "slow_zoom_in", "intensity": 0.11},
                "lighting": {"fog_density": 0.34, "darkness_level": 0.44, "flashlight_sweep": True},
                "transition_in": "fade_black",
                "sfx_triggers": [{"sfx_id": "heartbeat.wav", "offset_sec": 0.2, "gain_db": -8.0}],
                "characters": [{"char_id": "maria", "position": "center", "scale": 1.02, "expression": "scared"}],
                "dialogue": [
                    {
                        "speaker": "maria",
                        "text": "Hold your breath... do not look up at the crack.",
                        "delivery": "whisper",
                        "whisper_silence_cut": True,
                        "red_keywords": ["breath", "not", "crack"],
                        "speed": 0.92,
                        "pause_after_sec": 0.38,
                    },
                    {
                        "speaker": "maria",
                        "text": "The lower half of that manananggal is standing beside the banana trees.",
                        "delivery": "whisper",
                        "whisper_silence_cut": True,
                        "red_keywords": ["manananggal", "banana"],
                        "speed": 0.92,
                        "pause_after_sec": 0.32,
                    },
                ],
            },
            {
                "scene_id": "scene_04_roof_lunge",
                "background": "nipa_hut_tin_roof.png",
                "dawn_timer_start": "01:26",
                "ambient_sfx": "rain_ambience.wav",
                "ambient_gain_db": -19.0,
                "drone_sfx": "horror_drone_low.wav",
                "drone_gain_db": -20.0,
                "camera": {"effect": "jumpscare_lunge", "intensity": 0.16},
                "lighting": {
                    "fog_density": 0.28,
                    "darkness_level": 0.30,
                    "flashlight_sweep": False,
                    "impact_flash_at_sec": 1.6,
                },
                "transition_in": "glitch_cut",
                "sfx_triggers": [
                    {"sfx_id": "rafter_impact.wav", "offset_sec": 1.6, "gain_db": -2.5},
                    {"sfx_id": "heartbeat.wav", "offset_sec": 3.0, "gain_db": -6.0},
                ],
                "characters": [{"char_id": "manananggal_shadow", "position": "center", "scale": 1.12, "expression": "alert"}],
                "dialogue": [
                    {
                        "speaker": "juan",
                        "text": "The third scratch tore the tin wide open. Now you decide: salt the gap, or sprint into the dark.",
                        "delivery": "urgent",
                        "red_keywords": ["tore", "wide", "open", "salt", "sprint", "dark"],
                        "speed": 1.0,
                        "pause_after_sec": 0.45,
                    },
                ],
            },
        ],
    )


def ensure_demo_assets(root_dir: Path | None = None, force: bool = False) -> dict[str, list[str]]:
    """Create procedural horror backgrounds, real-alpha RGBA sprites, SFX, and episodes."""
    base = (root_dir or Path(__file__).resolve().parent.parent).resolve()
    bg_dir = base / "assets" / "bg"
    char_dir = base / "assets" / "chars"
    sfx_dir = base / "assets" / "sfx"
    ep_dir = base / "episodes"
    for d in (bg_dir, char_dir, sfx_dir, ep_dir, base / "exports", base / "assets" / "overrides"):
        d.mkdir(parents=True, exist_ok=True)

    created: dict[str, list[str]] = {"bg": [], "chars": [], "sfx": [], "episodes": []}

    for name, fn in (
        ("sari_sari_midnight.png", _generate_sari_sari_bg),
        ("bunker_radio_room.png", _generate_bunker_bg),
        ("nipa_hut_tin_roof.png", _generate_nipa_hut_bg),
        ("balete_forest_midnight.png", _generate_balete_forest_bg),
        ("provincial_highway_fog.png", _generate_highway_fog_bg),
        ("abandoned_chapel_corridor.png", _generate_abandoned_chapel_bg),
    ):
        target = bg_dir / name
        if fn(target, force=force):
            created["bg"].append(str(target.relative_to(base)))

    for char_id in ("juan", "maria", "manananggal_shadow", "kapre_shadow", "white_lady"):
        exprs = ("alert",) if char_id in ("manananggal_shadow", "kapre_shadow", "white_lady") else ("neutral", "scared", "alert")
        for expr in exprs:
            for state in ("mouth_closed", "mouth_half", "mouth_open", "blink"):
                target = char_dir / f"{char_id}_{expr}_{state}.png"
                if _draw_character_sprite(char_id, expr, state, target, force=force):
                    created["chars"].append(str(target.relative_to(base)))
        fallback = char_dir / f"{char_id}.png"
        src_expr = "alert" if char_id in ("manananggal_shadow", "kapre_shadow", "white_lady") else "neutral"
        if force or not fallback.exists():
            shutil.copy2(char_dir / f"{char_id}_{src_expr}_mouth_closed.png", fallback)
            created["chars"].append(str(fallback.relative_to(base)))

    for name, fn in (
        ("rain_ambience.wav", _generate_rain_ambience),
        ("horror_drone_low.wav", _generate_horror_drone_low),
        ("tin_roof_scratch.wav", _generate_tin_roof_scratch),
        ("rafter_impact.wav", _generate_rafter_impact),
        ("heavy_knock.wav", _generate_heavy_knock),
        ("radio_static.wav", _generate_radio_static),
        ("heartbeat.wav", _generate_heartbeat),
    ):
        target = sfx_dir / name
        if fn(target, force=force):
            created["sfx"].append(str(target.relative_to(base)))

    for fname, builder in (
        ("demo_midnight_knock.json", _build_demo_midnight_knock),
        ("night_05_manananggal_roof.json", _build_night_05_manananggal),
    ):
        target = ep_dir / fname
        if _write_episode(target, builder(), force=force):
            created["episodes"].append(str(target.relative_to(base)))

    return created


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Regenerate all demo assets and scripts.")
    args = parser.parse_args()
    result = ensure_demo_assets(force=args.force)
    total = sum(len(v) for v in result.values())
    print(f"Seeded {total} horror asset file(s):")
    for category, files in result.items():
        if files:
            print(f"  [{category}] {len(files)} file(s)")
