"""Procedural offline demo asset and episode generator for hatinggabi-studio.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
   Uses Pillow and NumPy only — zero external API calls or diffusion models.
2. Memory safety: Generates compact PNG backgrounds/sprites and 24 kHz mono
   PCM WAV ambience/foley files directly to disk.
3. Local export ONLY: Seeds files strictly under `./assets/` and `./episodes/`.
"""

from __future__ import annotations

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
    img = _vertical_gradient(w, h, (7, 11, 25), (22, 32, 58))
    draw = ImageDraw.Draw(img, "RGBA")

    # Distant starry sky
    rng = np.random.default_rng(42)
    for _ in range(95):
        sx = int(rng.integers(20, w - 20))
        sy = int(rng.integers(20, 760))
        sr = int(rng.integers(1, 3))
        alpha = int(rng.integers(110, 235))
        draw.ellipse((sx - sr, sy - sr, sx + sr, sy + sr), fill=(220, 232, 255, alpha))

    # Misty moon glow
    moon_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(moon_layer)
    mx, my = 805, 295
    md.ellipse((mx - 190, my - 190, mx + 190, my + 190), fill=(165, 195, 245, 36))
    md.ellipse((mx - 115, my - 115, mx + 115, my + 115), fill=(205, 222, 255, 64))
    moon_layer = moon_layer.filter(ImageFilter.GaussianBlur(radius=28))
    img = Image.alpha_composite(img.convert("RGBA"), moon_layer)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((mx - 62, my - 62, mx + 62, my + 62), fill=(238, 244, 255, 255))

    # Distant treeline silhouette
    for x in range(-40, w + 80, 95):
        th = int(rng.integers(130, 240))
        draw.ellipse((x - 75, 1080 - th, x + 75, 1180), fill=(10, 16, 30, 255))

    # Utility poles and wires
    draw.rectangle((145, 210, 168, 1280), fill=(14, 18, 30, 255))
    draw.rectangle((92, 260, 222, 276), fill=(14, 18, 30, 255))
    draw.rectangle((915, 250, 936, 1280), fill=(14, 18, 30, 255))
    draw.rectangle((866, 295, 984, 310), fill=(14, 18, 30, 255))
    for wy_off in (0, 28, 56):
        pts = []
        for i in range(40):
            u = i / 39.0
            wx = -20 + u * (w + 40)
            sag = 64.0 * math.sin(u * math.pi)
            pts.append((wx, 266 + wy_off + sag))
        draw.line(pts, fill=(10, 14, 24, 220), width=4)

    # Sari-sari storefront silhouette & corrugated roof
    draw.polygon([(250, 825), (860, 795), (890, 850), (220, 878)], fill=(38, 48, 68, 255))
    draw.rectangle((270, 858, 840, 1280), fill=(26, 32, 46, 255))
    # Corrugated roof stripes
    for rx in range(258, 865, 34):
        draw.line((rx, 822, rx - 14, 870), fill=(18, 24, 36, 180), width=4)

    # Warm tungsten window glow
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.rectangle((335, 910, 765, 1145), fill=(255, 184, 77, 130))
    gd.polygon([(335, 1145), (765, 1145), (930, 1650), (170, 1650)], fill=(255, 175, 65, 42))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=34))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    draw = ImageDraw.Draw(img, "RGBA")

    # Store window frame & steel grille bars
    draw.rectangle((355, 930, 745, 1125), fill=(255, 198, 102, 235), outline=(18, 22, 32, 255), width=8)
    for gx in range(395, 735, 42):
        draw.line((gx, 930, gx, 1125), fill=(36, 34, 42, 210), width=5)
    for gy in (995, 1060):
        draw.line((355, gy, 745, gy), fill=(36, 34, 42, 210), width=5)
    # Wooden counter shelf
    draw.rectangle((325, 1122, 775, 1152), fill=(58, 42, 30, 255))
    # Signage bar
    draw.rectangle((370, 868, 730, 914), fill=(158, 42, 43, 255), outline=(22, 16, 20, 255), width=4)

    # Wet asphalt road & puddles
    draw.rectangle((0, 1280, w, h), fill=(13, 17, 26, 255))
    for i in range(18):
        py = 1300 + i * 32
        alpha = max(12, 70 - i * 3)
        spread = 170 + i * 16
        draw.ellipse((540 - spread, py, 540 + spread, py + 22), fill=(255, 185, 90, alpha))

    # Rain streaks (subtle cinematic texture)
    rain_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rain_layer)
    for _ in range(150):
        rx = int(rng.integers(0, w))
        ry = int(rng.integers(0, h))
        rlen = int(rng.integers(26, 68))
        rd.line((rx, ry, rx - 8, ry + rlen), fill=(185, 210, 245, 38), width=2)
    img = Image.alpha_composite(img, rain_layer)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "PNG", optimize=True)
    return True


def _generate_bunker_bg(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    w, h = 1080, 1920
    img = _vertical_gradient(w, h, (9, 13, 20), (20, 30, 40))
    draw = ImageDraw.Draw(img, "RGBA")

    # Concrete block wall pattern
    for row in range(0, 1240, 110):
        draw.line((0, row, w, row), fill=(28, 38, 48, 160), width=3)
        offset = 90 if (row // 110) % 2 else 0
        for col in range(-offset, w, 180):
            draw.line((col, row, col, row + 110), fill=(28, 38, 48, 140), width=3)

    # Reinforced shelf & hanging lantern cone
    draw.rectangle((80, 620, 1000, 646), fill=(36, 44, 52, 255))
    draw.rectangle((534, 0, 546, 260), fill=(16, 20, 26, 255))
    draw.polygon([(475, 290), (605, 290), (635, 326), (445, 326)], fill=(48, 56, 68, 255))

    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.polygon([(495, 326), (585, 326), (980, 1420), (100, 1420)], fill=(255, 208, 128, 44))
    gd.ellipse((460, 270, 620, 410), fill=(255, 218, 140, 150))
    # Emerald transceiver glow
    gd.rectangle((140, 960, 480, 1175), fill=(46, 232, 160, 88))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=32))
    img = Image.alpha_composite(img.convert("RGBA"), glow)
    draw = ImageDraw.Draw(img, "RGBA")

    # Hanging bulb
    draw.ellipse((518, 314, 562, 358), fill=(255, 238, 190, 255))

    # Wooden desk
    draw.rectangle((0, 1220, w, 1280), fill=(58, 42, 30, 255))
    draw.rectangle((0, 1280, w, h), fill=(16, 20, 26, 255))

    # Radio transceiver box on desk
    draw.rounded_rectangle((150, 990, 465, 1220), radius=14, fill=(30, 38, 46, 255), outline=(66, 82, 96, 255), width=5)
    # Frequency dial
    draw.rectangle((180, 1022, 435, 1096), fill=(10, 34, 28, 255), outline=(46, 214, 152, 220), width=3)
    for dx in range(195, 425, 16):
        dh = 24 if dx % 32 == 0 else 12
        draw.line((dx, 1086, dx, 1086 - dh), fill=(84, 248, 180, 230), width=3)
    draw.line((312, 1026, 312, 1092), fill=(255, 107, 107, 255), width=4)
    # Knobs & speaker grille
    for kx in (212, 272):
        draw.ellipse((kx - 20, 1134, kx + 20, 1174), fill=(56, 66, 78, 255), outline=(120, 140, 156, 255), width=3)
    for gy in range(1126, 1196, 12):
        draw.line((332, gy, 432, gy), fill=(14, 18, 22, 255), width=5)
    # Antenna
    draw.line((448, 990, 490, 560), fill=(120, 134, 148, 255), width=6)

    # Corkboard on right wall
    draw.rectangle((635, 760, 955, 1095), fill=(72, 50, 34, 255), outline=(34, 24, 18, 255), width=10)
    draw.rectangle((670, 795, 795, 925), fill=(224, 214, 188, 230))
    draw.rectangle((818, 820, 920, 945), fill=(210, 204, 182, 230))
    draw.rectangle((715, 952, 880, 1055), fill=(218, 198, 162, 230))
    draw.line((735, 818, 870, 845), fill=(185, 48, 48, 220), width=4)
    draw.line((870, 845, 795, 975), fill=(185, 48, 48, 220), width=4)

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

    if char_id == "juan":
        coat = (38, 66, 98, 255)
        coat_dark = (22, 40, 62, 255)
        accent = (245, 178, 72, 255)
        skin = (212, 164, 128, 255)
        hair = (24, 22, 28, 255)
        outline = (10, 12, 18, 255)
    else:  # maria
        coat = (118, 44, 58, 255)
        coat_dark = (74, 26, 36, 255)
        accent = (82, 226, 178, 255)
        skin = (220, 176, 144, 255)
        hair = (30, 20, 26, 255)
        outline = (14, 10, 16, 255)

    # Torso / jacket
    draw.rounded_rectangle((112, 430, 448, 830), radius=76, fill=coat, outline=outline, width=8)
    draw.polygon([(210, 430), (280, 560), (350, 430)], fill=coat_dark)
    # Center zipper & badge
    draw.line((280, 560, 280, 822), fill=outline, width=7)
    if char_id == "juan":
        # Flashlight clip on strap
        draw.rectangle((164, 432, 198, 610), fill=(26, 30, 38, 255), outline=outline, width=4)
        draw.rounded_rectangle((158, 520, 204, 560), radius=8, fill=accent, outline=outline, width=4)
    else:
        # Radio badge
        draw.rounded_rectangle((340, 540, 404, 590), radius=8, fill=(24, 34, 44, 255), outline=accent, width=4)

    # Neck
    draw.rectangle((236, 365, 324, 456), fill=skin, outline=outline, width=6)

    # Hood / back hair silhouette
    if char_id == "juan":
        draw.ellipse((116, 70, 444, 412), fill=coat_dark, outline=outline, width=8)
    else:
        draw.rounded_rectangle((132, 112, 428, 468), radius=120, fill=hair, outline=outline, width=8)

    # Head shape
    draw.ellipse((158, 128, 402, 392), fill=skin, outline=outline, width=8)

    # Front hair bangs
    if char_id == "juan":
        draw.pieslice((152, 110, 408, 308), start=180, end=360, fill=hair, outline=outline, width=6)
    else:
        draw.pieslice((148, 108, 412, 300), start=180, end=360, fill=hair, outline=outline, width=6)
        # Headset arc & boom mic
        draw.arc((126, 86, 434, 336), start=185, end=355, fill=(32, 38, 48, 255), width=16)
        draw.rounded_rectangle((116, 232, 166, 314), radius=16, fill=(42, 48, 58, 255), outline=accent, width=4)
        draw.rounded_rectangle((394, 232, 444, 314), radius=16, fill=(42, 48, 58, 255), outline=accent, width=4)
        draw.line((142, 294, 232, 344), fill=(36, 42, 52, 255), width=8)
        draw.ellipse((222, 334, 248, 358), fill=accent, outline=outline, width=3)

    # Eyes
    ey = 252
    if state == "blink":
        draw.line((198, ey, 254, ey + 4), fill=outline, width=8)
        draw.line((306, ey + 4, 362, ey), fill=outline, width=8)
    else:
        pupil_r = 11 if expression == "scared" else 14
        eye_h = 26 if expression == "scared" else 20
        for ex in (226, 334):
            draw.ellipse((ex - 26, ey - eye_h, ex + 26, ey + eye_h), fill=(250, 252, 255, 255), outline=outline, width=5)
            draw.ellipse((ex - pupil_r, ey - pupil_r, ex + pupil_r, ey + pupil_r), fill=(18, 22, 30, 255))
            draw.ellipse((ex - 6, ey - 8, ex - 1, ey - 3), fill=(255, 255, 255, 255))

    # Eyebrows based on expression
    if expression == "scared":
        draw.line((194, 210, 252, 194), fill=hair, width=9)
        draw.line((308, 194, 366, 210), fill=hair, width=9)
    elif expression == "alert":
        draw.line((194, 200, 252, 214), fill=hair, width=9)
        draw.line((308, 214, 366, 200), fill=hair, width=9)
    else:
        draw.line((196, 208, 252, 206), fill=hair, width=8)
        draw.line((308, 206, 364, 208), fill=hair, width=8)

    # Subtle nose line
    draw.line((280, 272, 274, 300), fill=(168, 120, 90, 255), width=4)

    # Mouth based on lip-sync state
    my = 338
    if state in ("mouth_closed", "blink"):
        if expression == "scared":
            draw.arc((254, my - 8, 306, my + 24), start=195, end=345, fill=outline, width=7)
        else:
            draw.line((254, my, 306, my), fill=outline, width=7)
    elif state == "mouth_half":
        draw.rounded_rectangle((250, my - 10, 310, my + 16), radius=12, fill=(92, 28, 38, 255), outline=outline, width=6)
    else:  # mouth_open
        draw.rounded_rectangle((246, my - 16, 314, my + 26), radius=16, fill=(78, 18, 28, 255), outline=outline, width=6)
        draw.rectangle((258, my - 12, 302, my - 2), fill=(242, 240, 236, 255))

    # Subtle rim lighting highlight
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
    # Simple moving-average smoothing for warm rain hiss (no scipy needed)
    kernel = np.ones(9, dtype=np.float32) / 9.0
    rain = np.convolve(noise, kernel, mode="same")
    # Subtract ultra-low DC drift
    rain -= np.convolve(rain, np.ones(45, dtype=np.float32) / 45.0, mode="same")
    # Gentle low thunder swell
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rumble = 0.08 * np.sin(2.0 * math.pi * 48.0 * t) * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.25 * t))
    sig = rain * 0.72 + rumble
    # Cross-fade ends for seamless looping
    fade = int(SAMPLE_RATE * 0.08)
    env = np.ones(n, dtype=np.float32)
    env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    _write_wav_mono_int16(path, sig * env * 0.55)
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
        burst = (wood * 0.9 + thump * 0.4) * amp
        end = min(n, idx + length)
        sig[idx:end] += burst[: end - idx]
    _write_wav_mono_int16(path, sig)
    return True


def _generate_radio_static(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    duration = 0.65
    n = int(SAMPLE_RATE * duration)
    rng = np.random.default_rng(303)
    raw = rng.normal(0.0, 0.55, n).astype(np.float32)
    # Band-ish shaping + crackle modulation
    smooth = np.convolve(raw, np.ones(4, dtype=np.float32) / 4.0, mode="same")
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
        pulse = np.sin(2.0 * math.pi * freq * t) * np.exp(-19.0 * t) * amp
        sig[idx : idx + length] += pulse
    _write_wav_mono_int16(path, sig)
    return True


def _generate_demo_episode(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    script = EpisodeScript(
        episode_id="demo_midnight_knock",
        title="Rule #1 After Midnight",
        subtitle="Hatinggabi Survival",
        width=1080,
        height=1920,
        fps=30,
        caption_style="karaoke_bottom",
        scenes=[
            {
                "scene_id": "scene_01_storefront",
                "background": "sari_sari_midnight.png",
                "ambient_sfx": "rain_ambience.wav",
                "ambient_gain_db": -19.0,
                "camera": {"effect": "slow_zoom_in", "intensity": 0.06},
                "transition_in": "fade_black",
                "min_duration_sec": 3.0,
                "sfx_triggers": [
                    {"sfx_id": "heavy_knock.wav", "offset_sec": 0.35, "gain_db": -4.0},
                ],
                "characters": [
                    {"char_id": "juan", "position": "center", "scale": 1.0, "expression": "alert"},
                ],
                "dialogue": [
                    {
                        "speaker": "juan",
                        "text": "If you hear three knocks after midnight, lock the sari-sari shutter.",
                        "speed": 1.0,
                        "pause_after_sec": 0.4,
                    },
                    {
                        "speaker": "juan",
                        "text": "Do not ask who is standing in the rain.",
                        "speed": 0.96,
                        "pause_after_sec": 0.35,
                    },
                ],
            },
            {
                "scene_id": "scene_02_radio_room",
                "background": "bunker_radio_room.png",
                "ambient_sfx": "rain_ambience.wav",
                "ambient_gain_db": -22.0,
                "camera": {"effect": "handheld_tremor", "intensity": 0.04},
                "transition_in": "fade_black",
                "min_duration_sec": 3.0,
                "sfx_triggers": [
                    {"sfx_id": "radio_static.wav", "offset_sec": 0.2, "gain_db": -8.0},
                    {"sfx_id": "heartbeat.wav", "offset_sec": 1.6, "gain_db": -7.0},
                ],
                "characters": [
                    {"char_id": "maria", "position": "left", "scale": 0.94, "expression": "scared"},
                    {"char_id": "juan", "position": "right", "scale": 0.94, "expression": "scared"},
                ],
                "dialogue": [
                    {
                        "speaker": "maria",
                        "text": "Juan, stay back from the door. The radio just warned us.",
                        "speed": 1.02,
                        "pause_after_sec": 0.35,
                    },
                    {
                        "speaker": "juan",
                        "text": "Lights off. Wait until the morning bell.",
                        "speed": 0.95,
                        "pause_after_sec": 0.5,
                    },
                ],
            },
        ],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(script.model_dump(), indent=2), encoding="utf-8")
    return True


def ensure_demo_assets(root_dir: Path | None = None, force: bool = False) -> dict[str, list[str]]:
    """Create procedural demo backgrounds, sprites, SFX, and demo episode if missing."""
    base = (root_dir or Path(__file__).resolve().parent.parent).resolve()
    bg_dir = base / "assets" / "bg"
    char_dir = base / "assets" / "chars"
    sfx_dir = base / "assets" / "sfx"
    ep_dir = base / "episodes"
    for d in (bg_dir, char_dir, sfx_dir, ep_dir, base / "exports"):
        d.mkdir(parents=True, exist_ok=True)

    created: dict[str, list[str]] = {"bg": [], "chars": [], "sfx": [], "episodes": []}

    for name, fn in (
        ("sari_sari_midnight.png", _generate_sari_sari_bg),
        ("bunker_radio_room.png", _generate_bunker_bg),
    ):
        target = bg_dir / name
        if fn(target, force=force):
            created["bg"].append(str(target.relative_to(base)))

    for char_id in ("juan", "maria"):
        for expr in ("neutral", "scared", "alert"):
            for state in ("mouth_closed", "mouth_half", "mouth_open", "blink"):
                target = char_dir / f"{char_id}_{expr}_{state}.png"
                if _draw_character_sprite(char_id, expr, state, target, force=force):
                    created["chars"].append(str(target.relative_to(base)))
        fallback = char_dir / f"{char_id}.png"
        if force or not fallback.exists():
            shutil.copy2(char_dir / f"{char_id}_neutral_mouth_closed.png", fallback)
            created["chars"].append(str(fallback.relative_to(base)))

    for name, fn in (
        ("rain_ambience.wav", _generate_rain_ambience),
        ("heavy_knock.wav", _generate_heavy_knock),
        ("radio_static.wav", _generate_radio_static),
        ("heartbeat.wav", _generate_heartbeat),
    ):
        target = sfx_dir / name
        if fn(target, force=force):
            created["sfx"].append(str(target.relative_to(base)))

    demo_ep = ep_dir / "demo_midnight_knock.json"
    if _generate_demo_episode(demo_ep, force=force):
        created["episodes"].append(str(demo_ep.relative_to(base)))

    return created


if __name__ == "__main__":
    result = ensure_demo_assets()
    total = sum(len(v) for v in result.values())
    print(f"Seeded {total} demo asset file(s):")
    for category, files in result.items():
        if files:
            print(f"  [{category}] {len(files)} file(s)")
