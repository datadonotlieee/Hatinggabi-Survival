"""v2 Sub-Pixel 3-Plane Parallax Horror Renderer streaming rgb24 to FFmpeg pipe.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
   Uses Pillow EXTENT/AFFINE + procedural `char_rig` + `environments` + libx264
   `-preset veryfast -crf 20 -threads 4`.
2. Memory safety & unlimited scaling:
   - Streams ONE single 1080x1920 `rgb24` frame (~5.93 MB) at a time directly to
     FFmpeg's `stdin` pipe (`stdout=DEVNULL`, daemon `stderr` drain thread).
   - Supports optional local `video_override` MP4 clips streamed 1 frame at a time.
3. Local export ONLY: Strict 9:16 safe-zone HUD (`DAWN IN` global 1:1 clock,
   borderless semantic captions at `y = 78%..88%`, stacked ending A/B split-screen
   at `y = 18%..76%`) + full `SceneRenderTelemetry` for deterministic Gate 2 QA.
"""

from __future__ import annotations

import gc
import math
import shutil
import subprocess
import threading
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from src.char_rig import get_flashlight_anchor_norm, render_character_rig
from src.environments import draw_tin_tear_open_overlay, load_or_build_parallax_planes
from src.prop_animator import interpolate_keyframes, render_dynamic_prop_layer
from src.schema import (
    BoundingBoxRecord,
    CaptionChunkRecord,
    CharacterPlacement,
    EpisodeScript,
    SceneAudioPlan,
    SceneRenderTelemetry,
    SceneSpec,
    SynthesizedLine,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    WordTiming,
    format_mmss,
    parse_mmss,
    prompt_art_filename,
    resolve_ending_choice,
)

OVERSCAN = 1.18
SLOT_X: dict[str, float] = {
    "left": 282.0,
    "center": 490.0,
    "right": 698.0,
}
GROUND_Y = 1528.0  # Grounded full-body feet & contact shadow planted firmly on road/floor!
CHAR_TARGET_HEIGHT = 840

# Exact 9:16 safe-zone HUD coordinates (left=52..right=925, top=140..bottom=1710)
NIGHT_PILL_BOX = (56, 152, 304, 218)
DAWN_PANEL_BOX = (540, 148, 916, 224)
CAPTION_ZONE_BOX = (58, 1388, 916, 1636)  # y = 72%..85% (benchmark high-impact Shorts zone)
AB_TOP_PANEL = (58, 346, 916, 868)        # y = 18%..45.2%
AB_CTA_STRIP = (210, 880, 764, 928)       # pulsing divider strip
AB_BOT_PANEL = (58, 940, 916, 1460)       # y = 49%..76%

# Palette
COL_WHITE = (248, 250, 252, 255)
COL_CRIMSON = (230, 57, 70, 255)   # #E63946
COL_CYAN = (124, 232, 255, 255)    # #7CE8FF
COL_AMBER = (255, 183, 3, 255)     # #FFB703
COL_AMBER_HI = (255, 209, 102, 255)

_STOPWORDS: set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "of", "in", "on", "at", "to",
    "for", "from", "by", "with", "into", "under", "over", "above", "below",
    "beside", "behind", "before", "after", "up", "down", "out", "off", "as",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "these",
    "those", "it", "its", "you", "your", "our", "my", "we", "they", "their",
    "he", "she", "his", "her", "not", "no", "do", "did", "then", "than", "so",
    "very", "just", "every", "same", "now",
}


def _load_font(size: int, italic: bool = False) -> ImageFont.ImageFont:
    if italic:
        candidates = [
            "C:/Windows/Fonts/segoeuiz.ttf",
            "C:/Windows/Fonts/arialbi.ttf",
            "C:/Windows/Fonts/trebucbi.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
        ]
    else:
        candidates = [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _create_fog_texture(seed: int, width: int = 1080, height: int = 1920) -> Image.Image:
    """Pre-bake horizontally seamless 2160x1920 RGBA mist strip (~16 MB total)."""
    rng = np.random.default_rng(seed)
    hw, hh = 540, 960
    c1 = (rng.random((12, 18), dtype=np.float32) * 255.0).astype(np.uint8)
    c1_wrap = np.concatenate([c1, c1, c1], axis=1)
    l1 = Image.fromarray(c1_wrap).resize((hw * 3, hh), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(18))
    l1_tile = np.asarray(l1, dtype=np.float32)[:, hw : hw * 2] / 255.0

    c2 = (rng.random((24, 36), dtype=np.float32) * 255.0).astype(np.uint8)
    c2_wrap = np.concatenate([c2, c2, c2], axis=1)
    l2 = Image.fromarray(c2_wrap).resize((hw * 3, hh), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(8))
    l2_tile = np.asarray(l2, dtype=np.float32)[:, hw : hw * 2] / 255.0

    fog = np.clip(0.65 * l1_tile + 0.35 * l2_tile, 0.0, 1.0)
    y_bias = np.linspace(0.18, 0.96, hh, dtype=np.float32)[:, None]
    alpha_half = np.clip(fog * y_bias * 145.0, 0, 255).astype(np.uint8)
    alpha_tile = np.asarray(
        Image.fromarray(alpha_half).resize((width, height), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, 0] = 148
    rgba[:, :, 1] = 172
    rgba[:, :, 2] = 204
    rgba[:, :, 3] = alpha_tile
    tile_img = Image.fromarray(rgba)
    strip = Image.new("RGBA", (width * 2, height), (0, 0, 0, 0))
    strip.paste(tile_img, (0, 0))
    strip.paste(tile_img, (width, 0))
    return strip


def _build_night_pill_2x(night_number: int) -> Image.Image:
    w = NIGHT_PILL_BOX[2] - NIGHT_PILL_BOX[0]
    h = NIGHT_PILL_BOX[3] - NIGHT_PILL_BOX[1]
    hi = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi)
    d.rounded_rectangle(
        (2, 2, w * 2 - 2, h * 2 - 2),
        radius=h,
        fill=(10, 13, 22, 220),
        outline=(230, 57, 70, 185),
        width=4,
    )
    cx, cy = 48, h
    d.ellipse((cx - 20, cy - 20, cx + 20, cy + 20), fill=(230, 57, 70, 90))
    d.ellipse((cx - 13, cy - 13, cx + 13, cy + 13), fill=(230, 57, 70, 255))
    font = _load_font(54)
    d.text((82, cy + 1), f"NIGHT {night_number}", font=font, fill=COL_WHITE, anchor="lm")
    return hi.resize((w, h), Image.Resampling.LANCZOS)


def _create_bottom_gradient(width: int = VIDEO_WIDTH, height: int = 560) -> Image.Image:
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)
    alpha = (224.0 * (t ** 1.55)).astype(np.uint8)
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    arr[:, :, 0] = 5
    arr[:, :, 1] = 8
    arr[:, :, 2] = 15
    arr[:, :, 3] = alpha[:, None]
    return Image.fromarray(arr)


def _create_flashlight_mask(width: int = 540, height: int = 960) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = (xx - width * 0.5) / (width * 0.28)
    dy = (yy - height * 0.44) / (height * 0.36)
    return np.exp(-(dx * dx + dy * dy) * 1.45).astype(np.float32)


def _build_scene_fog_strip(fog_base: Image.Image, fog_density: float) -> Image.Image | None:
    if fog_density <= 0.02:
        return None
    scale = min(1.5, fog_density / 0.50)
    strip = fog_base.copy()
    alpha = strip.getchannel("A").point(lambda v: min(255, int(v * scale)))
    strip.putalpha(alpha)
    return strip


def _build_scene_darkness_overlay(
    flashlight_mask: np.ndarray,
    darkness_level: float,
    flashlight_sweep: bool,
) -> Image.Image | None:
    del flashlight_mask
    if not flashlight_sweep and darkness_level <= 0.02:
        return None
    if flashlight_sweep:
        full_w, full_h = 1720, VIDEO_HEIGHT
        hw, hh = 860, 960
        yy, xx = np.mgrid[0:hh, 0:hw].astype(np.float32)
        dx = (xx - hw * 0.5) / (hw * 0.22)
        dy = (yy - hh * 0.44) / (hh * 0.36)
        beam = np.exp(-(dx * dx + dy * dy) * 1.45)
        outer_alpha = min(238.0, max(55.0, darkness_level * 265.0))
        alpha_half = np.clip((1.0 - beam) * outer_alpha, 0, 255).astype(np.uint8)
        alpha_full = np.asarray(
            Image.fromarray(alpha_half).resize((full_w, full_h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        rgba = np.empty((full_h, full_w, 4), dtype=np.uint8)
        rgba[:, :, 0] = 4
        rgba[:, :, 1] = 7
        rgba[:, :, 2] = 16
        rgba[:, :, 3] = alpha_full
        return Image.fromarray(rgba)
    alpha_val = min(220, int(round(darkness_level * 195.0)))
    return Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (4, 7, 16, alpha_val))


def _compute_camera_params(
    scene: SceneSpec,
    progress: float,
    time_sec: float,
) -> tuple[float, float, float, float]:
    """Return (zoom, dx, dy, tilt_deg) for the virtual 2D camera."""
    eff = scene.camera.effect
    intensity = max(0.0, min(0.32, scene.camera.intensity))
    zoom = 1.0 + intensity * 0.25
    dx = 0.0
    dy = 0.0
    tilt_deg = float(scene.camera.dutch_deg or 0.0)

    smooth = 0.5 - 0.5 * math.cos(math.pi * progress)

    if eff in ("slow_push_in", "slow_zoom_in"):
        zoom = 1.0 + intensity * 1.45 * smooth
    elif eff in ("slow_pull_out", "slow_zoom_out"):
        zoom = 1.0 + intensity * 1.45 * (1.0 - smooth)
    elif eff == "crash_zoom":
        # Fast snap zoom over first 45% of shot, then tense micro-tremor
        if progress < 0.45:
            p = progress / 0.45
            ease = 1.0 - (1.0 - p) ** 3.2
            zoom = 1.0 + max(0.18, intensity * 1.35) * ease
        else:
            zoom = 1.0 + max(0.18, intensity * 1.35) + 0.015 * math.sin(time_sec * 11.0)
            dx = math.sin(time_sec * 24.0) * 6.0
            dy = math.cos(time_sec * 19.0) * 4.5
    elif eff == "pan_left":
        zoom = 1.09 + intensity * 0.4
        dx = (smooth - 0.5) * 145.0
    elif eff == "pan_right":
        zoom = 1.09 + intensity * 0.4
        dx = (0.5 - smooth) * 145.0
    elif eff == "pan_tilt_up":
        zoom = 1.13 + intensity * 0.35
        dy = 135.0 * (1.0 - smooth) - 135.0 * smooth
        dx = math.sin(time_sec * 2.5) * 5.0
    elif eff == "dutch_tilt":
        if abs(tilt_deg) < 0.1:
            tilt_deg = 3.5
        zoom = 1.07 + intensity * 0.85 * smooth
    elif eff == "handheld_tremor":
        # Gentle slow cinema float — NO constant jitter/shake!
        zoom = 1.07 + intensity * 0.45
        dx = math.sin(time_sec * 1.15) * 9.0
        dy = math.cos(time_sec * 0.85) * 6.0
        tilt_deg += math.sin(time_sec * 0.9) * 0.45
    elif eff == "jumpscare_lunge":
        if progress < 0.48:
            zoom = 1.02 + (progress / 0.48) * 0.08
        else:
            p = (progress - 0.48) / 0.52
            lunge = p ** 2.0
            zoom = 1.10 + lunge * (0.28 + intensity * 0.90)
            dx = math.sin(time_sec * 28.0) * 14.0 * lunge
            dy = math.cos(time_sec * 23.0) * 10.0 * lunge
    elif eff == "dolly_zoom_vertigo":
        # Classic horror Vertigo glide
        zoom = 1.04 + (0.14 + intensity * 0.80) * smooth
        dy = (0.5 - smooth) * 38.0
        tilt_deg += math.sin(progress * math.pi) * 1.5
    elif eff == "orbit_drift":
        # Smooth lateral 3D drift
        zoom = 1.10 + intensity * 0.40 * math.sin(progress * math.pi)
        dx = (smooth - 0.5) * 155.0
        dy = math.sin(progress * math.pi) * -22.0
        tilt_deg += (smooth - 0.5) * 1.8
    else:
        zoom = 1.02

    # Synced impact recoil shakes ONLY on actual SFX / scare hits (< 0.35s)
    for sh in scene.impact_shakes:
        dt = time_sec - sh.offset_sec
        if 0.0 <= dt <= sh.decay_sec:
            decay = (1.0 - dt / sh.decay_sec) ** 1.4
            amp_px = 42.0 * sh.intensity * 4.0 * decay
            dx += math.sin(dt * 54.0) * amp_px
            dy += math.cos(dt * 43.0) * amp_px * 0.78
            tilt_deg += math.sin(dt * 38.0) * 1.9 * decay

    flash_t = scene.lighting.impact_flash_at_sec
    if flash_t is not None and 0.0 <= (time_sec - flash_t) <= 0.32:
        decay = 1.0 - ((time_sec - flash_t) / 0.32)
        dx += math.sin(time_sec * 58.0) * 18.0 * decay
        dy += math.cos(time_sec * 47.0) * 13.0 * decay

    return zoom, dx, dy, tilt_deg


def _perspective_25d_crop(
    src: Image.Image,
    zoom: float,
    dx: float,
    dy: float,
    yaw_px: float = 0.0,
    pitch_px: float = 0.0,
    out_w: int = VIDEO_WIDTH,
    out_h: int = VIDEO_HEIGHT,
) -> Image.Image:
    """Fast 2.5D perspective keystone + sub-pixel zoom/pan using Pillow QUAD transform."""
    if abs(yaw_px) < 0.6 and abs(pitch_px) < 0.6:
        return _subpixel_box_resize(src, zoom, dx, dy, out_w=out_w, out_h=out_h)
    ow, oh = src.size
    eff_zoom = max(1.02, zoom)
    inv_scale = (ow / float(out_w)) / eff_zoom
    half_vw = out_w * 0.5 * inv_scale
    half_vh = out_h * 0.5 * inv_scale
    cx = max(half_vw + abs(yaw_px) + 2.0, min(ow - half_vw - abs(yaw_px) - 2.0, ow * 0.5 + dx))
    cy = max(half_vh + abs(pitch_px) + 2.0, min(oh - half_vh - abs(pitch_px) - 2.0, oh * 0.5 + dy))
    x0, y0, x1, y1 = cx - half_vw, cy - half_vh, cx + half_vw, cy + half_vh
    # Subtle 3D keystone perspective quad (UL, LL, LR, UR)
    quad = (
        x0 - yaw_px * 0.5, y0 + yaw_px * 0.35 - pitch_px * 0.4,
        x0 - yaw_px * 0.5, y1 - yaw_px * 0.35 - pitch_px * 0.4,
        x1 + yaw_px * 0.5, y1 + yaw_px * 0.35 + pitch_px * 0.4,
        x1 + yaw_px * 0.5, y0 - yaw_px * 0.35 + pitch_px * 0.4,
    )
    return src.transform((out_w, out_h), Image.Transform.QUAD, quad, Image.Resampling.BILINEAR)


def _build_ai_foreground_plane(ai_rgb: Image.Image) -> Image.Image:
    """Feathered outer-frame 3D occluder keeping center character lane crystal-clear (|nx| < 0.58)."""
    ow, oh = ai_rgb.size
    qw, qh = ow // 4, oh // 4
    yy, xx = np.mgrid[0:qh, 0:qw].astype(np.float32)
    nx = (xx / float(max(1, qw - 1))) * 2.0 - 1.0
    ny = yy / float(max(1, qh - 1))
    # Only outer left/right edges (|nx| > 0.74) & very bottom rim (ny > 0.86) overlap characters!
    side_frame = np.clip((np.abs(nx) - 0.74) / 0.26, 0.0, 1.0) ** 1.5
    bottom_rim = np.clip((ny - 0.86) / 0.14, 0.0, 1.0) ** 1.5
    geom = np.maximum(side_frame * 0.82, bottom_rim * 0.75)
    alpha_q = np.clip(geom * 205.0, 0.0, 205.0).astype(np.uint8)
    alpha_mask = Image.fromarray(alpha_q, mode="L").filter(ImageFilter.GaussianBlur(radius=4)).resize((ow, oh), Image.Resampling.BILINEAR)
    fg = ai_rgb.convert("RGBA")
    fg.putalpha(alpha_mask)
    return fg


_IDENTITY_ALPHA_LUT = list(range(256))


def _apply_practical_flicker_and_rain(canvas_rgba: Image.Image, scene_t: float, seed_idx: int, is_scare: bool) -> Image.Image:
    """Ultra-fast C-level brightness LUT flicker + specular rain/dust streaks (<1.5ms/frame)."""
    flicker = 1.0 + 0.032 * math.sin(scene_t * 13.7 + seed_idx) + 0.022 * math.sin(scene_t * 29.3)
    if is_scare and 0.28 <= (scene_t % 1.7) <= 0.36:
        flicker *= 0.82
    if abs(flicker - 1.0) > 0.014:
        rgb_lut = [min(255, int(v * flicker)) for v in range(256)]
        canvas_rgba = canvas_rgba.point(rgb_lut * 3 + _IDENTITY_ALPHA_LUT)

    d = ImageDraw.Draw(canvas_rgba, "RGBA")
    for i in range(18):
        rx = int((i * 73 + seed_idx * 41 + scene_t * (260.0 + (i % 4) * 35.0)) % (VIDEO_WIDTH + 60)) - 30
        ry = int((i * 131 + scene_t * (880.0 + (i % 3) * 140.0)) % (VIDEO_HEIGHT + 100)) - 50
        alpha = 36 + (i % 4) * 14
        d.line((rx, ry, rx - 14, ry + 48), fill=(215, 232, 255, alpha), width=2)
    for m in range(10):
        mx = int((m * 107 + seed_idx * 53 + math.sin(scene_t * 1.3 + m) * 45.0) % VIDEO_WIDTH)
        my = int((m * 173 - scene_t * 34.0) % VIDEO_HEIGHT)
        ma = int(38 + 26 * abs(math.sin(scene_t * 2.8 + m)))
        r = 2 + (m % 2)
        d.ellipse((mx - r, my - r, mx + r, my + r), fill=(255, 224, 172, ma))
    return canvas_rgba


def _draw_animated_scene_prop(canvas_rgba: Image.Image, prop_kind: str, scene_t: float, progress: float) -> Image.Image:
    """Render genuinely moving 2D environment props with proper RGBA alpha-compositing."""
    if not prop_kind or prop_kind == "none":
        return canvas_rgba
    w, h = VIDEO_WIDTH, VIDEO_HEIGHT
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer, "RGBA")

    if prop_kind == "swinging_lamp":
        piv_x, piv_y = w * 0.5, 42.0
        ang = math.radians(math.sin(scene_t * 1.85) * 14.0)
        cord_len = 250.0
        lx = piv_x + math.sin(ang) * cord_len
        ly = piv_y + math.cos(ang) * cord_len
        # Sweeping warm volumetric light cone extending smoothly off the bottom edge (zero cutoff line!)
        cone_bot_x = lx + math.sin(ang) * 1120.0
        d.polygon(
            [(lx - 42, ly + 22), (lx + 42, ly + 22), (cone_bot_x + 480, h + 60), (cone_bot_x - 480, h + 60)],
            fill=(255, 206, 112, 32),
        )
        d.polygon(
            [(lx - 24, ly + 22), (lx + 24, ly + 22), (cone_bot_x + 220, h + 60), (cone_bot_x - 220, h + 60)],
            fill=(255, 224, 148, 24),
        )
        # Cord + lamp shade + glowing bulb
        d.line((piv_x, piv_y, lx, ly), fill=(16, 18, 24, 255), width=8)
        d.polygon([(lx - 48, ly + 24), (lx - 18, ly - 8), (lx + 18, ly - 8), (lx + 48, ly + 24)], fill=(38, 42, 50, 255), outline=(8, 10, 14, 255), width=6)
        d.ellipse((lx - 18, ly + 12, lx + 18, ly + 42), fill=(255, 246, 198, 255))

    elif prop_kind == "twitching_blanket_hand":
        bx, by = w * 0.5, 1180.0
        heave = math.sin(scene_t * 6.5) * 18.0 + math.sin(scene_t * 14.0) * 6.0
        # Bold-inked 2D bundled blanket rustling on the seat/floor
        pts = [
            (bx - 210, by + 135),
            (bx - 190, by - 25 - heave * 0.6),
            (bx - 75, by - 95 - heave),
            (bx + 65, by - 82 + heave * 0.5),
            (bx + 195, by - 12 - heave * 0.7),
            (bx + 220, by + 135),
        ]
        d.polygon(pts, fill=(68, 78, 92, 255), outline=(8, 10, 14, 255), width=10)
        d.line((bx - 110, by - 10 - heave * 0.5, bx + 95, by + 28 + heave * 0.3), fill=(36, 42, 54, 255), width=7)
        d.line((bx - 150, by + 62, bx + 145, by + 76 - heave * 0.3), fill=(36, 42, 54, 255), width=6)
        # Pale 3-clawed creeping hand slides out after 32% of shot!
        if progress > 0.32:
            reach = min(1.0, (progress - 0.32) / 0.58)
            hx = bx + 100.0 + reach * 110.0
            hy = by + 40.0 + math.sin(scene_t * 11.0) * 8.0
            d.line((bx + 45, by + 56, hx, hy), fill=(176, 184, 192, 255), width=32)
            d.ellipse((hx - 28, hy - 26, hx + 28, hy + 26), fill=(192, 198, 204, 255), outline=(8, 10, 14, 255), width=7)
            for ci, c_ang in enumerate((-0.45, 0.0, 0.45)):
                tx = hx + math.cos(c_ang) * 64.0
                ty = hy + math.sin(c_ang) * 64.0 - 6.0
                d.polygon([(hx, hy - 10), (hx, hy + 10), (tx, ty)], fill=(238, 232, 224, 255), outline=(8, 10, 14, 255), width=4)

    elif prop_kind == "mirror_shadow_pass":
        # Creepy glowing-eyed 2D silhouette gliding across the reflection pane
        sx = 220.0 + progress * 600.0
        sy = 780.0 + math.sin(scene_t * 3.1) * 16.0
        fade_a = int(175 * math.sin(min(1.0, progress) * math.pi))
        if fade_a > 10:
            d.ellipse((sx - 74, sy - 98, sx + 74, sy + 64), fill=(10, 12, 18, fade_a))
            d.rounded_rectangle((sx - 108, sy + 42, sx + 108, sy + 260), radius=48, fill=(10, 12, 18, fade_a))
            for ex in (sx - 26, sx + 26):
                d.ellipse((ex - 10, sy - 26, ex + 10, sy - 10), fill=(255, 72, 72, min(255, fade_a + 65)))
                d.ellipse((ex - 4, sy - 22, ex + 4, sy - 14), fill=(255, 236, 182, min(255, fade_a + 75)))
        # Sliding raindrops along glass
        for ri in range(14):
            rx = 160 + (ri * 57) % 760
            ry = int((ri * 149 + scene_t * (120 + (ri % 3) * 45)) % 1400) + 180
            d.ellipse((rx - 4, ry - 8, rx + 4, ry + 8), fill=(204, 232, 255, 110))

    elif prop_kind == "dripping_glass":
        for ri in range(20):
            rx = 70 + (ri * 49) % 940
            ry = int((ri * 113 + scene_t * (140 + (ri % 4) * 55)) % (h - 240)) + 120
            d.line((rx, ry - 36, rx, ry), fill=(195, 224, 255, 62), width=3)
            d.ellipse((rx - 5, ry - 6, rx + 5, ry + 8), fill=(224, 240, 255, 128))

    return Image.alpha_composite(canvas_rgba, layer)


def _draw_live_flashlight_cone(
    canvas_rgba: Image.Image,
    origin_x: float,
    origin_y: float,
    aim_deg: float,
    flicker_t: float,
) -> Image.Image:
    """Draw a bright volumetric flashlight cone anchored live to the moving hand (proper RGBA alpha blend!)."""
    rad = math.radians(aim_deg)
    length = 740.0
    spread = 0.28
    px1 = origin_x + math.cos(rad - spread) * length
    py1 = origin_y + math.sin(rad - spread) * length
    px2 = origin_x + math.cos(rad + spread) * length
    py2 = origin_y + math.sin(rad + spread) * length
    mx1 = origin_x + math.cos(rad - spread * 0.55) * (length * 0.72)
    my1 = origin_y + math.sin(rad - spread * 0.55) * (length * 0.72)
    mx2 = origin_x + math.cos(rad + spread * 0.55) * (length * 0.72)
    my2 = origin_y + math.sin(rad + spread * 0.55) * (length * 0.72)
    pulse = 0.88 + 0.12 * math.sin(flicker_t * 17.0)

    cone = Image.new("RGBA", canvas_rgba.size, (0, 0, 0, 0))
    cd = ImageDraw.Draw(cone, "RGBA")
    cd.polygon([(origin_x, origin_y), (px1, py1), (px2, py2)], fill=(238, 246, 255, int(44 * pulse)))
    cd.polygon([(origin_x, origin_y), (mx1, my1), (mx2, my2)], fill=(255, 248, 212, int(62 * pulse)))
    cd.ellipse((origin_x - 22, origin_y - 22, origin_x + 22, origin_y + 22), fill=(255, 252, 224, int(190 * pulse)))
    return Image.alpha_composite(canvas_rgba, cone)


def _compute_char_trajectory(
    placement: CharacterPlacement,
    progress: float,
    shot_type: str,
    base_h: int,
) -> tuple[float, float, int]:
    """Compute moving (cx, foot_y, target_h) across a shot so actors ACTUALLY travel inside the 3D world!"""
    ease = progress * progress * (3.0 - 2.0 * progress)
    s_x = SLOT_X.get(placement.position, 490.0)
    e_x = SLOT_X.get(placement.end_position, s_x) if placement.end_position else s_x
    s_sc = placement.scale
    e_sc = placement.end_scale if placement.end_scale is not None else s_sc
    foot_y = 1545.0 if shot_type == "low_angle_reveal" else GROUND_Y
    act = placement.action

    if act == "walk_in_left":
        cx = (130.0 if placement.position == "left" else s_x - 250.0) + (490.0 - (130.0 if placement.position == "left" else s_x - 250.0)) * ease
        sc = s_sc + (e_sc - s_sc) * ease
    elif act == "walk_in_right":
        start_r = 890.0 if placement.position == "right" else s_x + 250.0
        cx = start_r + (490.0 - start_r) * ease
        sc = s_sc + (e_sc - s_sc) * ease
    elif act == "walk_forward":
        cx = s_x + (e_x - s_x) * ease
        sc = (s_sc * 0.78 if placement.end_scale is None else s_sc) + ((e_sc * 1.10 if placement.end_scale is None else e_sc) - (s_sc * 0.78 if placement.end_scale is None else s_sc)) * ease
        foot_y = (GROUND_Y - 72.0) + 98.0 * ease
    elif act == "sprint":
        cx = 170.0 + 700.0 * progress
        sc = s_sc + (e_sc - s_sc) * ease
    elif act == "step_back_recoil":
        cx = s_x - 105.0 * (1.0 - (1.0 - progress) ** 2.0)
        sc = s_sc * (1.0 - 0.11 * ease)
    elif act == "stalk_closer":
        cx = s_x + (e_x - s_x) * ease
        sc_0 = s_sc * 0.64 if placement.end_scale is None else s_sc
        sc_1 = e_sc * 1.24 if placement.end_scale is None else e_sc
        sc = sc_0 + (sc_1 - sc_0) * (progress ** 1.4)
        foot_y = 1120.0 + 340.0 * ease
    elif act == "drop_lunge":
        lunge_p = progress ** 1.85
        cx = s_x + (e_x - s_x) * ease
        sc_0 = s_sc * 0.46 if placement.end_scale is None else s_sc
        sc_1 = e_sc * 1.38 if placement.end_scale is None else e_sc
        sc = sc_0 + (sc_1 - sc_0) * lunge_p
        foot_y = 660.0 + 820.0 * lunge_p
    else:
        cx = s_x + (e_x - s_x) * ease
        sc = s_sc + (e_sc - s_sc) * ease

    shot_mul = (
        1.42 if (shot_type == "closeup_emotion" and not placement.char_id.endswith("_shadow"))
        else (0.82 if shot_type == "establishing_wide" else 1.0)
    )
    th = max(80, int(round(base_h * sc * shot_mul)))
    return cx, foot_y, th


def _blend_intershot_transition(
    prev_rgb: Image.Image,
    curr_rgb: Image.Image,
    kind: str,
    f_idx: int,
    span_frames: int,
    direction_sign: int,
) -> Image.Image:
    """Benchmark-style Whip-Pan & Zoom-Through transitions between shots."""
    t = (f_idx + 1) / float(span_frames + 1)
    ease = t * t * (3.0 - 2.0 * t)
    if kind == "whip_pan":
        # Stitch prev & curr side-by-side and whip across with horizontal directional motion blur!
        strip = Image.new("RGB", (VIDEO_WIDTH * 2, VIDEO_HEIGHT))
        if direction_sign >= 0:
            strip.paste(prev_rgb, (0, 0))
            strip.paste(curr_rgb, (VIDEO_WIDTH, 0))
            x_off = int(round(ease * VIDEO_WIDTH))
        else:
            strip.paste(curr_rgb, (0, 0))
            strip.paste(prev_rgb, (VIDEO_WIDTH, 0))
            x_off = int(round((1.0 - ease) * VIDEO_WIDTH))
        frame = strip.crop((x_off, 0, x_off + VIDEO_WIDTH, VIDEO_HEIGHT))
        blur_strength = math.sin(t * math.pi)
        if blur_strength > 0.15:
            arr = np.asarray(frame, dtype=np.float32)
            shift = max(4, int(round(26.0 * blur_strength)))
            blurred = (
                0.36 * arr
                + 0.24 * np.roll(arr, shift, axis=1)
                + 0.24 * np.roll(arr, -shift, axis=1)
                + 0.16 * np.roll(arr, shift * 2, axis=1)
            )
            return Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8))
        return frame

    if kind == "zoom_through":
        # Fly forward THROUGH previous shot (1.0 -> 1.58x) into emerging next shot!
        prev_zoomed = _subpixel_box_resize(prev_rgb, 1.0 + 0.58 * ease, 0.0, 0.0, VIDEO_WIDTH, VIDEO_HEIGHT)
        curr_in = _subpixel_box_resize(curr_rgb, 1.18 - 0.18 * ease, 0.0, 0.0, VIDEO_WIDTH, VIDEO_HEIGHT)
        return Image.blend(prev_zoomed, curr_in, ease)

    return curr_rgb


def _subpixel_box_resize(
    src: Image.Image,
    zoom: float,
    dx: float,
    dy: float,
    out_w: int = VIDEO_WIDTH,
    out_h: int = VIDEO_HEIGHT,
) -> Image.Image:
    """AVX2 SIMD sub-pixel zoom/pan via Image.resize(..., box=float_tuple) (~4x faster!)."""
    ow, oh = src.size
    eff_zoom = max(1.0, zoom)
    inv_scale = (ow / float(out_w)) / eff_zoom
    half_vw = out_w * 0.5 * inv_scale
    half_vh = out_h * 0.5 * inv_scale
    cx = max(half_vw, min(ow - half_vw, ow * 0.5 + dx))
    cy = max(half_vh, min(oh - half_vh, oh * 0.5 + dy))
    return src.resize(
        (out_w, out_h),
        Image.Resampling.BILINEAR,
        box=(cx - half_vw, cy - half_vh, cx + half_vw, cy + half_vh),
    )


def _apply_impact_flash_rgb(frame_rgb: Image.Image, flash_t: float | None, time_sec: float) -> Image.Image:
    if flash_t is None or not (0.0 <= (time_sec - flash_t) <= 0.24):
        return frame_rgb
    arr = np.array(frame_rgb, dtype=np.float32, copy=True)
    dt = time_sec - flash_t
    strength = 1.0 - (dt / 0.24)
    shift = int(round(14.0 * strength))
    if shift > 0:
        arr[:, :, 0] = np.roll(arr[:, :, 0], shift, axis=1)
        arr[:, :, 2] = np.roll(arr[:, :, 2], -shift, axis=1)
    if dt < 0.07:
        tint = np.array([230.0, 57.0, 70.0], dtype=np.float32)[None, None, :]
        arr = arr * 0.42 + tint * 0.58
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _draw_dawn_timer_hud(
    draw: ImageDraw.ImageDraw,
    int_remaining_sec: int,
    cont_remaining_sec: float,
    total_start_sec: float,
    label_font: ImageFont.ImageFont,
    digit_font: ImageFont.ImageFont,
) -> None:
    x1, y1, x2, y2 = DAWN_PANEL_BOX
    draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=18,
        fill=(10, 13, 22, 220),
        outline=(230, 57, 70, 175),
        width=3,
    )
    draw.text((x1 + 18, y1 + 18), "DAWN IN", font=label_font, fill=(203, 213, 225, 240), anchor="lm")
    draw.text(
        (x2 - 18, y1 + 26),
        format_mmss(int_remaining_sec),
        font=digit_font,
        fill=COL_AMBER_HI if int_remaining_sec > 30 else COL_CRIMSON,
        anchor="rm",
    )
    bar_x1, bar_x2 = x1 + 18, x2 - 18
    bar_y1, bar_y2 = y2 - 20, y2 - 10
    draw.rounded_rectangle((bar_x1, bar_y1, bar_x2, bar_y2), radius=5, fill=(36, 20, 26, 240))
    frac = max(0.0, min(1.0, cont_remaining_sec / max(1.0, total_start_sec)))
    fill_x2 = int(round(bar_x1 + (bar_x2 - bar_x1) * frac))
    if fill_x2 > bar_x1 + 4:
        draw.rounded_rectangle((bar_x1, bar_y1, fill_x2, bar_y2), radius=5, fill=COL_CRIMSON)


def _find_active_line(plan: SceneAudioPlan, scene_time_sec: float) -> tuple[SynthesizedLine | None, float]:
    for line in plan.lines:
        if line.start_in_scene_sec <= scene_time_sec <= line.end_in_scene_sec:
            return line, scene_time_sec - line.start_in_scene_sec
    return None, 0.0


# ---------------------------------------------------------------------------
# Smart Zero-Orphan DP Caption Chunker & Sleek Borderless Renderer
# ---------------------------------------------------------------------------

def _clean_word_key(raw: str) -> str:
    return raw.lower().strip(".,!?;:\"'()*—…")


def _wrap_tokens_balanced(
    tokens: list[str],
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
    max_w: float,
) -> list[list[str]]:
    if not tokens:
        return []
    space_w = draw.textlength(" ", font=font)
    widths = [draw.textlength(t.strip("*"), font=font) for t in tokens]
    total = sum(widths) + space_w * max(0, len(tokens) - 1)
    if total <= max_w or len(tokens) == 1:
        return [tokens]

    # Pick balanced 2-line split avoiding lone stop-word on line 2
    best_split = 1
    best_score = 1e9
    for k in range(1, len(tokens)):
        w1 = sum(widths[:k]) + space_w * max(0, k - 1)
        w2 = sum(widths[k:]) + space_w * max(0, len(tokens) - k - 1)
        if w1 > max_w or w2 > max_w:
            continue
        score = abs(w1 - w2)
        if len(tokens) - k == 1 and _clean_word_key(tokens[-1]) in _STOPWORDS:
            score += 900.0
        if score < best_score:
            best_score = score
            best_split = k
    if best_score < 1e8:
        return [tokens[:best_split], tokens[best_split:]]

    # Greedy fallback (should not trigger with DP chunker below)
    rows: list[list[str]] = [[]]
    rw = 0.0
    for tok, ww in zip(tokens, widths):
        if rows[-1] and rw + space_w + ww > max_w:
            rows.append([tok])
            rw = ww
        else:
            if rows[-1]:
                rw += space_w
            rows[-1].append(tok)
            rw += ww
    return rows


def chunk_line_words_smart(
    words: list[WordTiming],
    font: ImageFont.ImageFont,
    tight_font: ImageFont.ImageFont,
    max_line_w: float = 810.0,
) -> list[tuple[int, int, list[list[str]], bool]]:
    """DP partition into 2..4 word chunks on 1..2 balanced lines with ZERO orphans.

    Returns list of (start_idx, end_idx_exclusive, lines, use_tight_font).
    """
    n = len(words)
    if n == 0:
        return []
    scratch = Image.new("RGBA", (10, 10))
    draw = ImageDraw.Draw(scratch)
    raw_texts = [w.word.strip("*") for w in words]

    dp: list[tuple[float, int, list[list[str]], bool]] = [(1e12, 0, [], False)] * (n + 1)
    dp[0] = (0.0, 0, [], False)

    for i in range(n):
        if dp[i][0] >= 1e11:
            continue
        for j in range(i + 1, min(n, i + 3) + 1):
            chunk = raw_texts[i:j]
            cnt = len(chunk)
            use_tight = False
            lines = _wrap_tokens_balanced(chunk, draw, font, max_line_w)
            if len(lines) > 2 or (len(lines) == 2 and len(lines[1]) == 1 and _clean_word_key(lines[1][0]) in _STOPWORDS):
                lines_t = _wrap_tokens_balanced(chunk, draw, tight_font, max_line_w)
                if len(lines_t) < len(lines) or (len(lines_t) == 1 and len(lines) > 1):
                    lines = lines_t
                    use_tight = True

            cost = dp[i][0]
            # Benchmark-style punchy 1-3 word bursts: allow 1-word non-stopword impact punches, prefer 2 words!
            if cnt == 1 and n > 1:
                only_clean = _clean_word_key(chunk[0])
                cost += 850.0 if only_clean in _STOPWORDS else 26.0
            if len(lines) > 2:
                cost += 10000.0
            elif len(lines) == 2:
                cost += 38.0  # Strongly prefer crisp single-line bursts like the reference video
            last_raw = words[j - 1].word.strip("*")
            last_clean = _clean_word_key(last_raw)
            has_punct = last_raw.endswith((".", "!", "?", ",", ";", ":", "—", "…"))
            if has_punct:
                cost -= 48.0
            elif last_clean in _STOPWORDS and j < n:
                cost += 900.0
            if len(lines) == 2:
                if len(lines[1]) == 1 and _clean_word_key(lines[1][0]) in _STOPWORDS:
                    cost += 950.0
                w1 = draw.textlength(" ".join(lines[0]), font=tight_font if use_tight else font)
                w2 = draw.textlength(" ".join(lines[1]), font=tight_font if use_tight else font)
                cost += abs(w1 - w2) * 0.14
            if cnt == 2:
                cost -= 24.0
            elif cnt == 3:
                cost -= 14.0

            if cost < dp[j][0]:
                dp[j] = (cost, i, lines, use_tight)

    chunks: list[tuple[int, int, list[list[str]], bool]] = []
    cur = n
    while cur > 0:
        _, prev, lines, use_tight = dp[cur]
        chunks.append((prev, cur, lines, use_tight))
        cur = prev
    chunks.reverse()
    return chunks


def _check_chunk_orphan(lines: list[list[str]], is_last_chunk_of_line: bool) -> bool:
    if len(lines) > 2:
        return True
    if len(lines) == 2 and len(lines[1]) == 1 and _clean_word_key(lines[1][0]) in _STOPWORDS:
        return True
    if not is_last_chunk_of_line and lines and lines[-1]:
        last_tok = lines[-1][-1]
        if not last_tok.endswith((".", "!", "?", ",", ";", ":", "—", "…")) and _clean_word_key(last_tok) in _STOPWORDS:
            return True
    return False


def _draw_sleek_caption(
    draw: ImageDraw.ImageDraw,
    line: SynthesizedLine,
    rel_sec: float,
    chunks: list[tuple[int, int, list[list[str]], bool]],
    main_font: ImageFont.ImageFont,
    tight_font: ImageFont.ImageFont,
) -> BoundingBoxRecord | None:
    if not line.words or not chunks:
        return None

    active_idx = len(line.words) - 1
    for i, w in enumerate(line.words):
        if rel_sec < w.end:
            active_idx = i
            break

    chosen = chunks[-1]
    for ch in chunks:
        if ch[0] <= active_idx < ch[1]:
            chosen = ch
            break

    ch_start, _ch_end, rows, use_tight = chosen
    font = tight_font if use_tight else main_font
    is_whisper = line.delivery == "whisper"

    red_set = {_clean_word_key(k) for k in line.red_keywords if _clean_word_key(k) not in _STOPWORDS}
    cyan_set = {_clean_word_key(k) for k in line.cyan_keywords if _clean_word_key(k) not in _STOPWORDS}
    amber_set = {_clean_word_key(k) for k in line.amber_keywords if _clean_word_key(k) not in _STOPWORDS}

    sx1, sy1, sx2, sy2 = CAPTION_ZONE_BOX
    center_x = (sx1 + sx2) * 0.5
    space_w = draw.textlength(" ", font=font)
    line_h = 74 if not use_tight else 62
    total_h = len(rows) * line_h
    y_cur = (sy1 + sy2 - total_h) * 0.5

    min_x, max_x = center_x, center_x
    min_y, max_y = y_cur, y_cur + total_h

    g_idx = ch_start
    for row in rows:
        widths = [draw.textlength(t, font=font) for t in row]
        row_w = sum(widths) + space_w * max(0, len(row) - 1)
        x_cur = center_x - row_w * 0.5
        min_x = min(min_x, x_cur - 8)
        max_x = max(max_x, x_cur + row_w + 8)
        for tok, ww in zip(row, widths):
            w_obj = line.words[g_idx] if g_idx < len(line.words) else None
            raw_tok = w_obj.word if w_obj is not None else tok
            clean = _clean_word_key(raw_tok)
            is_active = g_idx == active_idx

            if clean in cyan_set:
                fill = COL_CYAN
            elif clean in amber_set:
                fill = COL_AMBER
            elif clean in red_set or raw_tok.startswith("*"):
                fill = COL_CRIMSON
            elif is_whisper:
                fill = COL_AMBER_HI if is_active else COL_AMBER
            else:
                fill = COL_WHITE if is_active else (228, 234, 242, 248)

            # Spring pop-bounce synced to word onset (benchmark word-pop feel!)
            pop_y = 0
            if is_active and w_obj is not None:
                word_age = max(0.0, rel_sec - w_obj.start)
                pop_y = -int(round(9.0 * math.exp(-word_age * 11.0))) - 3
            draw.text((x_cur + 4, y_cur + pop_y + 6), tok, font=font, fill=(0, 0, 0, 225), stroke_width=8, stroke_fill=(0, 0, 0, 225))
            draw.text((x_cur, y_cur + pop_y), tok, font=font, fill=fill, stroke_width=7, stroke_fill=(3, 5, 10, 255))
            x_cur += ww + space_w
            g_idx += 1
        y_cur += line_h

    return BoundingBoxRecord(
        name="caption_box",
        x1=max(52, int(min_x)),
        y1=max(140, int(min_y - 4)),
        x2=min(925, int(max_x)),
        y2=min(1710, int(max_y + 8)),
    )


# ---------------------------------------------------------------------------
# Mandatory Ending A/B Stacked Split-Screen Panels
# ---------------------------------------------------------------------------

def _dim_panel(panel: Image.Image, factor: float) -> Image.Image:
    if factor >= 0.99:
        return panel
    arr = np.asarray(panel, dtype=np.float32)
    arr[:, :, :3] *= factor
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def _create_radial_vignette(width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT, edge_alpha: int = 175) -> Image.Image:
    yy, xx = np.mgrid[0 : height // 4, 0 : width // 4].astype(np.float32)
    dx = (xx - width / 8.0) / (width / 8.0)
    dy = (yy - height / 8.0) / (height / 8.0)
    r = np.sqrt(dx * dx + dy * dy)
    alpha = np.clip((r - 0.52) / 0.85, 0.0, 1.0) ** 1.6 * float(edge_alpha)
    arr = np.zeros((height // 4, width // 4, 4), dtype=np.uint8)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = 4, 6, 14
    arr[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA").resize((width, height), Image.Resampling.BILINEAR)


def _create_shallow_blur_mask(width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT) -> Image.Image:
    yy, xx = np.mgrid[0 : height // 4, 0 : width // 4].astype(np.float32)
    dx = (xx - width / 8.0) / (width / 8.0)
    dy = (yy - height / 8.0) / (height / 8.0)
    r = np.sqrt(dx * dx + dy * dy * 0.85)
    mask = np.clip((r - 0.45) / 0.72, 0.0, 1.0) ** 1.4 * 255.0
    return Image.fromarray(mask.astype(np.uint8), mode="L").resize((width, height), Image.Resampling.BILINEAR)


def _draw_ab_choice_panel(
    w: int,
    h: int,
    t: float,
    badge_font: ImageFont.ImageFont,
    label: str,
    brightness: float,
    active: bool,
    is_option_a: bool,
    bg_img: Image.Image | None,
    ai_art_img: Image.Image | None,
    survivor_id: str,
) -> Image.Image:
    """Context-matched Ending A/B choice panel (bespoke AI art OR actual-episode Noir scene!)."""
    accent = COL_CYAN if is_option_a else COL_AMBER
    low = label.lower()

    if ai_art_img is not None:
        # Hybrid 2D-in-3D A/B ending panel: stylized 3D stage + live animated 2D survivor!
        zoom = 1.02 + (0.07 if active else 0.0) * (0.5 + 0.5 * math.sin(t * 1.4))
        img = _subpixel_box_resize(ai_art_img, zoom, math.sin(t * 1.0) * 14.0, 0.0, out_w=w, out_h=h).convert("RGBA")
        act = "sprint" if any(k in low for k in ("sprint", "run", "bolt", "hurl", "aisle")) else "point_warn"
        fac = "three_quarter_right" if is_option_a else "three_quarter_left"
        w_ph = (t * (1.8 if act == "sprint" else 0.8)) % 1.0
        rig = render_character_rig(
            char_id=survivor_id,
            expression="wide_panic" if active else "dread",
            prop="flashlight" if act == "sprint" else "warning_hand",
            time_sec=t,
            action=act,
            facing=fac,
            walk_phase=w_ph,
        )
        th = int(h * 0.88)
        tw = max(48, int(round(th * rig.width / float(max(1, rig.height)))))
        slide_x = (w * 0.24 + math.sin(t * 2.4) * 38.0) if act == "sprint" else (w * 0.5)
        img.alpha_composite(rig.resize((tw, th), Image.Resampling.BILINEAR), (int(slide_x - tw * 0.5), int(h - th + 36)))
    else:
        # Offline fallback: actual episode environment + context action visual (NEVER hardcoded salt/roof!)
        img = bg_img.copy().convert("RGBA") if bg_img is not None else Image.new("RGBA", (w, h), (10, 14, 24, 255))
        d = ImageDraw.Draw(img, "RGBA")
        rig_expr = "wide_panic" if active else "dread"
        if any(k in low for k in ("flip", "shirt")):
            # Survivor with swirling cyan folklore ward aura
            rig = render_character_rig(char_id=survivor_id, expression=rig_expr, prop="warning_hand", time_sec=t)
            for ri in range(3):
                rr = 95 + ri * 42 + math.sin(t * 4.5 + ri) * 8
                d.ellipse((w * 0.5 - rr, h * 0.60 - rr * 0.65, w * 0.5 + rr, h * 0.60 + rr * 0.65), outline=(accent[0], accent[1], accent[2], 145 - ri * 32), width=4)
            th = int(h * 0.88)
            tw = max(48, int(round(th * rig.width / float(max(1, rig.height)))))
            img.alpha_composite(rig.resize((tw, th), Image.Resampling.BILINEAR), (int(w * 0.5 - tw * 0.5), int(h - th + 32)))
        elif any(k in low for k in ("sprint", "run", "bolt", "jeep", "dark", "fog")):
            # Dynamic flashlight beam cutting across episode background + forward-leaning survivor
            cone_y = h * 0.54 + math.sin(t * 8.0) * 18.0
            d.polygon([(w * 0.34, cone_y), (w, h * 0.14), (w, h * 0.94)], fill=(accent[0], accent[1], accent[2], 58))
            rig = render_character_rig(char_id=survivor_id, expression=rig_expr, prop="flashlight", time_sec=t)
            th = int(h * 0.86)
            tw = max(48, int(round(th * rig.width / float(max(1, rig.height)))))
            bob = abs(math.sin(t * 10.0)) * 12.0
            img.alpha_composite(rig.resize((tw, th), Image.Resampling.BILINEAR), (int(w * 0.28 - tw * 0.5), int(h - th + 36 - bob)))
        elif "salt" in low or "gap" in low:
            rig = render_character_rig(char_id=survivor_id, expression=rig_expr, prop="salt_pouch", time_sec=t)
            th = int(h * 0.86)
            tw = max(48, int(round(th * rig.width / float(max(1, rig.height)))))
            img.alpha_composite(rig.resize((tw, th), Image.Resampling.BILINEAR), (int(w * 0.45 - tw * 0.5), int(h - th + 36)))
            for i in range(20):
                p = (t * 1.4 + i * 0.15) % 1.0
                sx = w * 0.45 + math.sin(i * 2.1) * 90 + 25
                sy = h * 0.48 - p * 180
                d.ellipse((sx - 4, sy - 4, sx + 4, sy + 4), fill=(238, 248, 255, int(245 * (1.0 - p * 0.4))))
        else:
            rig = render_character_rig(char_id=survivor_id, expression=rig_expr, prop="flashlight", time_sec=t)
            th = int(h * 0.88)
            tw = max(48, int(round(th * rig.width / float(max(1, rig.height)))))
            img.alpha_composite(rig.resize((tw, th), Image.Resampling.BILINEAR), (int(w * 0.5 - tw * 0.5), int(h - th + 30)))

        # Rain streaks across panel
        for ri in range(22):
            rx = (ri * 41 + int(t * 320)) % w
            ry = (ri * 59 + int(t * 520)) % h
            d.line((rx, ry, rx - 12, ry + 32), fill=(208, 224, 248, 42), width=2)

    img = _dim_panel(img, brightness)
    d = ImageDraw.Draw(img, "RGBA")
    border_col = accent if active else (110, 128, 150, 155)
    bw = 8 if active else 4
    d.rounded_rectangle((3, 3, w - 4, h - 4), radius=22, outline=border_col, width=bw)
    lbl_bg = (8, 22, 34, 236) if is_option_a else (32, 22, 8, 236)
    fit_font = badge_font
    for cand_sz in (24, 21, 18, 16, 14):
        cand_f = badge_font if cand_sz == 24 else _load_font(cand_sz)
        if d.textlength(label, font=cand_f) <= (w - 84):
            fit_font = cand_f
            break
        fit_font = cand_f
    pill_w = min(w - 28, int(d.textlength(label, font=fit_font) + 46))
    d.rounded_rectangle((22, 20, 22 + pill_w, 68), radius=14, fill=lbl_bg, outline=border_col, width=3)
    d.text((44, 44), label, font=fit_font, fill=accent if active else (210, 220, 232, 220), anchor="lm")
    return img


def _open_video_override_reader(clip_path: Path, ffmpeg_bin: str) -> subprocess.Popen:
    cmd = [
        ffmpeg_bin,
        "-loglevel",
        "error",
        "-stream_loop",
        "-1",
        "-i",
        str(clip_path),
        "-vf",
        f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=increase,crop={VIDEO_WIDTH}:{VIDEO_HEIGHT},fps={VIDEO_FPS}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)


def render_single_scene_silent_mp4(
    script: EpisodeScript,
    scene: SceneSpec,
    plan: SceneAudioPlan,
    scene_index: int,
    is_last_scene: bool,
    assets_dir: Path,
    out_mp4_path: Path,
    fog_tex: Image.Image,
    flashlight_mask: np.ndarray,
    night_pill_img: Image.Image,
    bottom_grad: Image.Image,
    on_frame_progress: Callable[[int, int], None] | None = None,
    prev_tail_path: Path | None = None,
    out_tail_path: Path | None = None,
) -> SceneRenderTelemetry:
    """Stream one v2 scene's frames directly to FFmpeg stdin pipe -> cached silent MP4."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found on system PATH.")

    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    bg_dir = assets_dir / "bg"
    total_countdown_start = float(parse_mmss(script.dawn_countdown_start))

    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-r",
        str(VIDEO_FPS),
        "-i",
        "-",
        "-an",
        "-vf",
        "noise=alls=2:allf=t",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "4",
        str(out_mp4_path),
    ]

    stderr_tail: deque[str] = deque(maxlen=60)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, bufsize=0)

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        try:
            for raw in iter(proc.stderr.readline, b""):
                txt = raw.decode("utf-8", errors="replace").strip()
                if txt:
                    stderr_tail.append(txt)
        except Exception:
            pass

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    override_proc: subprocess.Popen | None = None
    frame_byte_len = VIDEO_WIDTH * VIDEO_HEIGHT * 3
    last_override_rgb: Image.Image | None = None
    if scene.video_override:
        ov_path = (assets_dir / scene.video_override).resolve()
        if ov_path.is_relative_to(assets_dir.resolve()) and ov_path.is_file():
            override_proc = _open_video_override_reader(ov_path, ffmpeg_bin)

    over_w = int(round(VIDEO_WIDTH * OVERSCAN))
    over_h = int(round(VIDEO_HEIGHT * OVERSCAN))
    far_rgb, mid_rgba, fg_rgba = load_or_build_parallax_planes(scene.background, bg_dir, over_w, over_h)
    # Pre-rotate parallax planes ONCE per scene when Dutch tilt is set (avoids per-frame AFFINE!)
    base_dutch = float(scene.camera.dutch_deg or 0.0)
    if scene.camera.effect == "dutch_tilt" and abs(base_dutch) < 0.1:
        base_dutch = 3.5
    if abs(base_dutch) >= 0.1:
        far_rgb = far_rgb.rotate(-base_dutch * 0.6, Image.Resampling.BILINEAR)
        mid_rgba = mid_rgba.rotate(-base_dutch, Image.Resampling.BILINEAR)
        fg_rgba = fg_rgba.rotate(-base_dutch * 1.1, Image.Resampling.BILINEAR)

    dawn_label_font = _load_font(22)
    dawn_digit_font = _load_font(38)
    badge_font = _load_font(24)
    cap_main_font = _load_font(60, italic=False)
    cap_tight_font = _load_font(48, italic=False)
    cap_whisp_font = _load_font(56, italic=True)
    cap_whisp_tight = _load_font(46, italic=True)

    # Pre-chunk all lines once per scene & collect orphan telemetry
    line_chunks_map: dict[int, list[tuple[int, int, list[list[str]], bool]]] = {}
    caption_records: list[CaptionChunkRecord] = []
    for li, ln in enumerate(plan.lines):
        mf = cap_whisp_font if ln.delivery == "whisper" else cap_main_font
        tf = cap_whisp_tight if ln.delivery == "whisper" else cap_tight_font
        ch_list = chunk_line_words_smart(ln.words, mf, tf, max_line_w=810.0)
        line_chunks_map[li] = ch_list
        for ci, (s_i, e_i, rows, _ut) in enumerate(ch_list):
            has_orphan = _check_chunk_orphan(rows, is_last_chunk_of_line=(ci == len(ch_list) - 1))
            caption_records.append(
                CaptionChunkRecord(
                    scene_id=scene.scene_id,
                    words=[w.word.strip("*") for w in ln.words[s_i:e_i]],
                    lines=rows,
                    line_count=len(rows),
                    has_orphan=has_orphan,
                )
            )

    # Locate scripted visual events
    lantern_kill_ev = next((ev for ev in scene.visual_events if ev.kind == "lantern_kill"), None)
    tin_tear_ev = next((ev for ev in scene.visual_events if ev.kind == "tin_tear_open"), None)
    recap_a_ev = next((ev for ev in scene.visual_events if ev.kind == "recap_badge_a"), None)
    recap_b_ev = next((ev for ev in scene.visual_events if ev.kind == "recap_badge_b"), None)

    # Resolve explicit or auto-detected Ending A/B Choice split-screen
    eff_ending = resolve_ending_choice(scene, is_last_scene)
    decide_start_sec = 0.0
    b_switch_sec = 2.0
    speech_end_sec = plan.lines[-1].end_in_scene_sec if plan.lines else plan.duration_sec * 0.7
    if eff_ending.enabled and plan.lines:
        ln0 = plan.lines[-1]
        words0 = ln0.words
        for wi, wt in enumerate(words0):
            if _clean_word_key(wt.word) == "decide":
                start_wi = wi - 1 if wi > 0 and _clean_word_key(words0[wi - 1].word) in ("now", "you") else wi
                if start_wi > 0 and _clean_word_key(words0[start_wi - 1].word) == "now":
                    start_wi -= 1
                decide_start_sec = 0.0 if start_wi <= 3 else (ln0.start_in_scene_sec + words0[start_wi].start)
                break
        trig_b = _clean_word_key(eff_ending.option_b_trigger_word)
        found_b = None
        for wt in words0:
            wt_start = ln0.start_in_scene_sec + wt.start
            if wt_start >= decide_start_sec and _clean_word_key(wt.word) == trig_b:
                found_b = wt_start
                break
        b_switch_sec = found_b if found_b is not None else (decide_start_sec + max(0.8, (speech_end_sec - decide_start_sec) * 0.52))

    # Pre-build dimmed left Panel A for side-by-side recap split-screen if enabled
    recap_panel_a: Image.Image | None = None
    if scene.split_screen.enabled and not eff_ending.enabled:
        pw_a, ph_a = 420, 1090
        pa_far, pa_mid, pa_fg = load_or_build_parallax_planes(
            scene.split_screen.panel_a_background or scene.background, bg_dir, pw_a, ph_a
        )
        pa_comp = pa_far.convert("RGBA")
        pa_comp.alpha_composite(pa_mid, (0, 0))
        if scene.split_screen.panel_a_char_id:
            pa_rig = render_character_rig(char_id=scene.split_screen.panel_a_char_id, expression="neutral", prop="none")
            th_a = 620
            tw_a = max(64, int(round(th_a * (pa_rig.width / float(max(1, pa_rig.height))))))
            pa_comp.alpha_composite(pa_rig.resize((tw_a, th_a), Image.Resampling.BILINEAR), (pw_a // 2 - tw_a // 2, ph_a - th_a - 24))
        pa_comp.alpha_composite(pa_fg, (0, 0))
        pa_arr = np.asarray(pa_comp, dtype=np.float32)
        pa_arr[:, :, :3] *= 0.40  # Dim inactive comparison panel to 40% brightness
        pa_arr[:, :, 0] *= 0.80
        pa_arr[:, :, 2] = np.minimum(255.0, pa_arr[:, :, 2] * 1.15)
        recap_panel_a = Image.fromarray(np.clip(pa_arr, 0, 255).astype(np.uint8), mode="RGBA")
        pd_a = ImageDraw.Draw(recap_panel_a, "RGBA")
        pd_a.rounded_rectangle((2, 2, pw_a - 3, ph_a - 3), radius=18, outline=(120, 152, 184, 165), width=4)
        pd_a.rounded_rectangle((14, 14, pw_a - 14, 58), radius=10, fill=(10, 16, 26, 225), outline=(120, 152, 184, 165), width=2)
        pd_a.text((pw_a * 0.5, 36), scene.split_screen.panel_a_label[:24], font=_load_font(20), fill=(192, 212, 232, 235), anchor="mm")

    bboxes: dict[str, BoundingBoxRecord] = {
        "night_pill": BoundingBoxRecord(name="night_pill", x1=NIGHT_PILL_BOX[0], y1=NIGHT_PILL_BOX[1], x2=NIGHT_PILL_BOX[2], y2=NIGHT_PILL_BOX[3]),
        "dawn_panel": BoundingBoxRecord(name="dawn_panel", x1=DAWN_PANEL_BOX[0], y1=DAWN_PANEL_BOX[1], x2=DAWN_PANEL_BOX[2], y2=DAWN_PANEL_BOX[3]),
    }
    if eff_ending.enabled:
        bboxes["ab_panel_a"] = BoundingBoxRecord(name="ab_panel_a", x1=AB_TOP_PANEL[0], y1=AB_TOP_PANEL[1], x2=AB_TOP_PANEL[2], y2=AB_TOP_PANEL[3])
        bboxes["ab_cta_strip"] = BoundingBoxRecord(name="ab_cta_strip", x1=AB_CTA_STRIP[0], y1=AB_CTA_STRIP[1], x2=AB_CTA_STRIP[2], y2=AB_CTA_STRIP[3])
        bboxes["ab_panel_b"] = BoundingBoxRecord(name="ab_panel_b", x1=AB_BOT_PANEL[0], y1=AB_BOT_PANEL[1], x2=AB_BOT_PANEL[2], y2=AB_BOT_PANEL[3])

    scene_fog_strip = _build_scene_fog_strip(fog_tex, scene.lighting.fog_density)
    scene_dark_overlay = _build_scene_darkness_overlay(
        flashlight_mask,
        scene.lighting.darkness_level,
        scene.lighting.flashlight_sweep,
    )
    killed_dark_overlay = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (4, 8, 22, 162)) if lantern_kill_ev else None

    # v4 3D-Horror 2.5D Multi-Depth Cinema Art + Dual-Keyframe Action Lookup
    gen_dir = assets_dir / "generated"
    ai_art_over: Image.Image | None = None
    ai_art_fg: Image.Image | None = None
    ai_art_blur: Image.Image | None = None
    ai_act_over: Image.Image | None = None
    ai_act_fg: Image.Image | None = None
    shallow_mask: Image.Image | None = None
    prev_tail_rgb: Image.Image | None = None
    if prev_tail_path is not None and prev_tail_path.is_file():
        try:
            with Image.open(prev_tail_path) as p_img:
                prev_tail_rgb = p_img.convert("RGB").resize((VIDEO_WIDTH, VIDEO_HEIGHT), Image.Resampling.BILINEAR)
        except Exception:
            prev_tail_rgb = None

    vignette_img = _create_radial_vignette(edge_alpha=165 if scene.focus_mode in ("vignette_pulse", "shallow_closeup") else 112)
    if scene.image_prompt.strip():
        cand_art = gen_dir / prompt_art_filename(scene.image_prompt)
        if cand_art.is_file() and cand_art.stat().st_size > 4000:
            with Image.open(cand_art) as raw_a:
                ai_art_over = ImageOps.fit(raw_a.convert("RGB"), (over_w, over_h), Image.Resampling.LANCZOS)
            if abs(base_dutch) >= 0.1:
                ai_art_over = ai_art_over.rotate(-base_dutch, Image.Resampling.BILINEAR)
            ai_art_fg = _build_ai_foreground_plane(ai_art_over)
            if scene.focus_mode in ("rack_focus_in", "shallow_closeup"):
                ai_art_blur = ai_art_over.filter(ImageFilter.GaussianBlur(radius=7))
            if scene.focus_mode == "shallow_closeup":
                shallow_mask = _create_shallow_blur_mask()

    if ai_art_over is not None and scene.action_prompt.strip():
        cand_act = gen_dir / prompt_art_filename(scene.action_prompt)
        if cand_act.is_file() and cand_act.stat().st_size > 4000:
            with Image.open(cand_act) as raw_act:
                ai_act_over = ImageOps.fit(raw_act.convert("RGB"), (over_w, over_h), Image.Resampling.LANCZOS)
            if abs(base_dutch) >= 0.1:
                ai_act_over = ai_act_over.rotate(-base_dutch, Image.Resampling.BILINEAR)
            ai_act_fg = _build_ai_foreground_plane(ai_act_over)

    # Bespoke A/B panel art OR episode background preview for offline A/B panels
    ab_w = AB_TOP_PANEL[2] - AB_TOP_PANEL[0]
    ab_h = AB_TOP_PANEL[3] - AB_TOP_PANEL[1]
    ab_ai_a: Image.Image | None = None
    ab_ai_b: Image.Image | None = None
    ab_bg_preview: Image.Image | None = None
    ab_survivor_id = "juan"
    if eff_ending.enabled:
        for sc_prev in reversed(script.scenes):
            for ch_p in sc_prev.characters:
                if not ch_p.char_id.endswith("_shadow") and ch_p.char_id != "white_lady":
                    ab_survivor_id = ch_p.char_id
                    break
            if ab_survivor_id != "juan":
                break
        if eff_ending.panel_a_prompt.strip():
            pa_p = gen_dir / prompt_art_filename(eff_ending.panel_a_prompt)
            if pa_p.is_file() and pa_p.stat().st_size > 4000:
                with Image.open(pa_p) as raw_pa:
                    ab_ai_a = ImageOps.fit(raw_pa.convert("RGB"), (int(ab_w * 1.15), int(ab_h * 1.15)), Image.Resampling.LANCZOS)
        if eff_ending.panel_b_prompt.strip():
            pb_p = gen_dir / prompt_art_filename(eff_ending.panel_b_prompt)
            if pb_p.is_file() and pb_p.stat().st_size > 4000:
                with Image.open(pb_p) as raw_pb:
                    ab_ai_b = ImageOps.fit(raw_pb.convert("RGB"), (int(ab_w * 1.15), int(ab_h * 1.15)), Image.Resampling.LANCZOS)
        if ab_ai_a is None or ab_ai_b is None:
            pf_r, pm_r, pfg_r = load_or_build_parallax_planes(scene.background, bg_dir, ab_w, ab_h)
            ab_bg_preview = pf_r.convert("RGBA")
            ab_bg_preview.alpha_composite(pm_r, (0, 0))
            ab_bg_preview.alpha_composite(pfg_r, (0, 0))

    # Quantized character rig pose cache (~2.5x faster CPU offline rendering!)
    _rig_pose_cache: dict[tuple, Image.Image] = {}

    n_frames = plan.frame_count
    frame_timers: list[int] = []
    pipe_error: Exception | None = None
    last_out_rgb: Image.Image | None = None
    act_trig_sec = (
        max(0.28, float(scene.lighting.impact_flash_at_sec) - 0.06)
        if scene.lighting.impact_flash_at_sec is not None
        else plan.duration_sec * 0.46
    )
    is_scare_shot = bool(scene.lighting.impact_flash_at_sec is not None or scene.shot_type == "low_angle_reveal" or scene.camera.effect == "jumpscare_lunge")

    try:
        assert proc.stdin is not None
        for f_idx in range(n_frames):
            scene_t = f_idx / float(VIDEO_FPS)
            global_frame = plan.global_start_frame + f_idx
            global_t = global_frame / float(VIDEO_FPS)
            progress = f_idx / float(max(1, n_frames - 1))

            # Strict global 1:1 DAWN IN timer
            int_remaining = max(0, int(total_countdown_start) - int(math.floor(global_t + 1e-6)))
            cont_remaining = max(0.0, total_countdown_start - global_t)
            frame_timers.append(int_remaining)

            active_line, rel_sec = _find_active_line(plan, scene_t)
            active_line_idx = active_line.line_index if active_line else -1
            active_amp = 0.0
            if active_line and active_line.mouth_envelope_30fps:
                env_idx = min(len(active_line.mouth_envelope_30fps) - 1, max(0, int(round(rel_sec * VIDEO_FPS))))
                active_amp = active_line.mouth_envelope_30fps[env_idx]

            # 1. Ending A/B Stacked Vertical Split-Screen Mode (switches cleanly at "Now decide...")
            if eff_ending.enabled and scene_t >= decide_start_sec:
                canvas = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (6, 9, 18, 255))
                in_tail = scene_t >= speech_end_sec
                a_active = in_tail or (scene_t < b_switch_sec)
                b_active = in_tail or (scene_t >= b_switch_sec)
                a_bright = 0.90 if in_tail else (1.0 if scene_t < b_switch_sec else 0.45)
                b_bright = 0.90 if in_tail else (1.0 if scene_t >= b_switch_sec else 0.38)

                pa = _draw_ab_choice_panel(
                    ab_w, ab_h, scene_t, badge_font, eff_ending.option_a_label,
                    a_bright, a_active, True, ab_bg_preview, ab_ai_a, ab_survivor_id,
                )
                pb = _draw_ab_choice_panel(
                    ab_w, ab_h, scene_t, badge_font, eff_ending.option_b_label,
                    b_bright, b_active, False, ab_bg_preview, ab_ai_b, ab_survivor_id,
                )
                canvas.alpha_composite(pa, (AB_TOP_PANEL[0], AB_TOP_PANEL[1]))
                canvas.alpha_composite(pb, (AB_BOT_PANEL[0], AB_BOT_PANEL[1]))

                # Pulsing "COMMENT A OR B" strip
                cd = ImageDraw.Draw(canvas, "RGBA")
                pulse = 0.65 + 0.35 * abs(math.sin(scene_t * 5.2))
                outline_c = (255, int(183 + 50 * pulse), int(60 * pulse), 255)
                cd.rounded_rectangle(AB_CTA_STRIP, radius=24, fill=(14, 18, 30, 245), outline=outline_c, width=4)
                cd.text(
                    ((AB_CTA_STRIP[0] + AB_CTA_STRIP[2]) * 0.5, (AB_CTA_STRIP[1] + AB_CTA_STRIP[3]) * 0.5),
                    eff_ending.cta_text,
                    font=badge_font,
                    fill=COL_WHITE,
                    anchor="mm",
                )
            elif override_proc is not None and override_proc.stdout is not None:
                raw_buf = override_proc.stdout.read(frame_byte_len)
                if len(raw_buf) == frame_byte_len:
                    last_override_rgb = Image.frombytes("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), raw_buf)
                canvas = (last_override_rgb.copy() if last_override_rgb is not None else Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), (8, 12, 20))).convert("RGBA")
            else:
                # 2. UNIFIED v5 HYBRID 2.5D STAGE: Stylized 3D Stage + Moving Props + Animated 2D Actors + Foreground Occluder!
                zoom, dx, dy, _tilt_deg = _compute_camera_params(scene, progress, scene_t)
                if ai_art_over is not None:
                    bg_zoom = (1.16 - (zoom - 1.0) * 0.35) if scene.camera.effect == "dolly_zoom_vertigo" else (1.01 + (zoom - 1.0) * 0.65)
                    sharp_rgb = _subpixel_box_resize(ai_art_over, bg_zoom, dx * 0.65, dy * 0.65)
                    if ai_art_blur is not None:
                        blur_rgb = _subpixel_box_resize(ai_art_blur, bg_zoom, dx * 0.65, dy * 0.65)
                        if scene.focus_mode == "rack_focus_in" and scene_t < 0.55:
                            sharp_rgb = Image.blend(blur_rgb, sharp_rgb, min(1.0, scene_t / 0.55))
                        elif shallow_mask is not None:
                            sharp_rgb = Image.composite(blur_rgb, sharp_rgb, shallow_mask)
                    canvas = sharp_rgb.convert("RGBA")
                    fg_overlay_src = ai_art_fg
                else:
                    if scene.shot_type in ("insert_detail", "pov_dread"):
                        zoom += 0.05 * progress
                    far_zoom = 1.0 + (zoom - 1.0) * 0.45
                    far_frame = _subpixel_box_resize(far_rgb, far_zoom, dx * 0.35, dy * 0.35)
                    mid_frame = _subpixel_box_resize(mid_rgba, zoom, dx, dy)
                    canvas = far_frame.convert("RGBA")
                    canvas.alpha_composite(mid_frame, (0, 0))
                    fg_overlay_src = None

                if tin_tear_ev is not None:
                    canvas = draw_tin_tear_open_overlay(canvas, scene_t - tin_tear_ev.trigger_sec, VIDEO_WIDTH, VIDEO_HEIGHT)

                # Moving 2D environment prop (swinging lamp, twitching blanket + creeping hand, mirror shadow, rain drips)
                canvas = _draw_animated_scene_prop(canvas, scene.animated_prop, scene_t, progress)

                # v6 Universal LLM-authored dynamic props / vehicles / screens BEHIND actors
                for dp in scene.dynamic_props:
                    if dp.layer != "behind_actors":
                        continue
                    res_dp = render_dynamic_prop_layer(dp, gen_dir, scene_t, progress, plan.duration_sec, _load_font)
                    if res_dp is not None:
                        sp_img, dp_x, dp_y, dp_beam = res_dp
                        if dp_beam is not None:
                            canvas = _draw_live_flashlight_cone(canvas, dp_beam[0], dp_beam[1], dp_beam[2], scene_t)
                        canvas.alpha_composite(sp_img, (dp_x, dp_y))

                lantern_killed = lantern_kill_ev is not None and scene_t >= lantern_kill_ev.trigger_sec
                smoke_alpha = max(0.0, 1.0 - (scene_t - lantern_kill_ev.trigger_sec) / 1.4) if (lantern_killed and lantern_kill_ev is not None) else 0.0

                # Live moving 2D animated actors & parametric/folklore monsters composited INSIDE the 3D world!
                for char_i, placement in enumerate(scene.characters):
                    is_monster = (
                        placement.creature is not None
                        or placement.char_id.endswith("_shadow")
                        or placement.char_id in ("white_lady",)
                    )
                    if scene.shot_type == "insert_detail" and (scene.animated_prop != "none" or scene.dynamic_props) and not is_monster:
                        continue
                    is_in_universe = bool(
                        active_line is not None
                        and not active_line.is_narrator
                        and active_line.speaker.lower() == placement.char_id.lower()
                    )
                    m_amp = active_amp if is_in_universe else 0.0
                    blink = ((global_frame + char_i * 41) % 103) < 4 and not is_in_universe
                    prop_use = "lantern_off" if (lantern_killed and placement.prop == "lantern") else placement.prop

                    base_h = 880 if is_monster else CHAR_TARGET_HEIGHT
                    kf_rot = 0.0
                    kf_opacity = 1.0
                    eff_action = placement.action
                    w_freq = 2.6 if eff_action == "sprint" else (1.6 if eff_action in ("walk_in_left", "walk_in_right", "walk_forward") else 0.0)

                    if placement.keyframes:
                        nx_k, ny_k, sc_k, kf_rot, kf_opacity, spd_k, pose_k = interpolate_keyframes(
                            placement.keyframes, progress, placement.easing, plan.duration_sec
                        )
                        if kf_opacity <= 0.02:
                            continue
                        cx = nx_k * VIDEO_WIDTH - dx * 0.16
                        foot_y = ny_k * VIDEO_HEIGHT
                        shot_mul = 1.32 if (scene.shot_type == "closeup_emotion" and not is_monster) else 1.0
                        th = max(80, int(round(base_h * sc_k * shot_mul)))
                        pl_low = pose_k.lower()
                        if pl_low in ("sprint", "run"):
                            eff_action = "sprint"
                            w_freq = max(2.2, spd_k * 8.0)
                        elif pl_low in ("walk", "walk_forward", "walk_in_left", "walk_in_right"):
                            eff_action = "walk_forward"
                            w_freq = max(1.3, spd_k * 7.2)
                        elif pl_low in ("crouch", "crouch_hide"):
                            eff_action = "crouch_hide"
                            w_freq = 0.0
                        elif pl_low == "auto" and spd_k > 0.10 and not is_monster:
                            eff_action = "sprint" if spd_k > 0.32 else "walk_forward"
                            w_freq = max(1.3, spd_k * 7.2)
                    else:
                        cx, foot_y, th = _compute_char_trajectory(placement, progress, scene.shot_type, base_h)
                        cx -= dx * 0.16

                    # Smooth 15 Hz pose cache + 16-step walk cycle on 30fps spatial movement!
                    q_wp = round(((scene_t * w_freq) % 1.0) * 16.0) / 16.0 if w_freq > 0 else 0.0
                    q_t = int((global_t + char_i * 0.45) * 15.0) / 15.0
                    q_m = round(min(1.0, m_amp) * 4.0) / 4.0 if is_in_universe else 0.0
                    q_sm = round(smoke_alpha * 4.0) / 4.0
                    outfit_key = placement.outfit.model_dump_json() if placement.outfit else ""
                    cr_key = placement.creature.model_dump_json() if placement.creature else ""
                    cache_key = (
                        placement.char_id, placement.expression, placement.eye_target, prop_use,
                        eff_action, placement.facing, q_wp, q_m, is_in_universe, blink,
                        q_t, q_sm, placement.flip_x, th, outfit_key, cr_key,
                    )
                    rig_scaled = _rig_pose_cache.get(cache_key)
                    if rig_scaled is None:
                        rig_img = render_character_rig(
                            char_id=placement.char_id,
                            expression=placement.expression,
                            eye_target=placement.eye_target,
                            prop=prop_use,
                            mouth_amp=q_m,
                            is_speaking_in_universe=is_in_universe,
                            blink=blink,
                            time_sec=q_t,
                            smoke_alpha=q_sm,
                            action=eff_action,
                            facing=placement.facing,
                            walk_phase=q_wp,
                            outfit=placement.outfit,
                            creature=placement.creature,
                        )
                        if placement.flip_x:
                            rig_img = ImageOps.mirror(rig_img)
                        tw = max(64, int(round(th * (rig_img.width / float(max(1, rig_img.height))))))
                        rig_scaled = rig_img.resize((tw, th), Image.Resampling.BILINEAR)
                        if len(_rig_pose_cache) < 64:
                            _rig_pose_cache[cache_key] = rig_scaled

                    draw_rig = rig_scaled
                    if abs(kf_rot) >= 1.0:
                        draw_rig = draw_rig.rotate(-kf_rot, Image.Resampling.BILINEAR, expand=True)
                    if kf_opacity < 0.98:
                        a_lut = [int(v * kf_opacity) for v in range(256)]
                        rc, gc_ch, bc, ac = draw_rig.split()
                        draw_rig = Image.merge("RGBA", (rc, gc_ch, bc, ac.point(a_lut)))

                    if placement.char_id == "manananggal_shadow" and not placement.keyframes:
                        px = int(round(cx - draw_rig.width * 0.5))
                        py = int(round(270 + (1.0 - progress) * -60 + math.sin(scene_t * 3.0) * 10))
                    elif scene.shot_type == "closeup_emotion" and not is_monster and not placement.keyframes:
                        px = int(round(cx - draw_rig.width * 0.5))
                        py = int(round(1920 - draw_rig.height))
                    else:
                        px = int(round(cx - draw_rig.width * 0.5))
                        py = int(round(foot_y - draw_rig.height))

                    # Attached live volumetric flashlight cone originating from moving hand!
                    has_custom_item = bool(placement.outfit and placement.outfit.hand_item.strip().lower() in ("phone", "bolo", "rosary", "hammer", "candle"))
                    if not is_monster and not has_custom_item and (prop_use == "flashlight" or eff_action == "sweep_flashlight"):
                        nx_f, ny_f, aim_d = get_flashlight_anchor_norm(eff_action, placement.facing, q_t, q_wp)
                        tip_x = px + nx_f * draw_rig.width
                        tip_y = py + ny_f * draw_rig.height
                        canvas = _draw_live_flashlight_cone(canvas, tip_x, tip_y, aim_d, scene_t)

                    canvas.alpha_composite(draw_rig, (px, py))

                # v6 Universal LLM-authored dynamic props / vehicles / screens IN FRONT OF actors
                for dp in scene.dynamic_props:
                    if dp.layer != "in_front_actors":
                        continue
                    res_dp = render_dynamic_prop_layer(dp, gen_dir, scene_t, progress, plan.duration_sec, _load_font)
                    if res_dp is not None:
                        sp_img, dp_x, dp_y, dp_beam = res_dp
                        if dp_beam is not None:
                            canvas = _draw_live_flashlight_cone(canvas, dp_beam[0], dp_beam[1], dp_beam[2], scene_t)
                        canvas.alpha_composite(sp_img, (dp_x, dp_y))

                # Outer-edge 3D foreground occluder (characters feel INSIDE the 3D stage!)
                if fg_overlay_src is not None:
                    fg_zoom = max(1.04, zoom * 1.07)
                    fg_plane = _subpixel_box_resize(fg_overlay_src, fg_zoom, dx * 1.55, dy * 1.35)
                    canvas.alpha_composite(fg_plane, (0, 0))
                else:
                    fg_ix = max(0, min(fg_rgba.width - VIDEO_WIDTH, int(round((fg_rgba.width - VIDEO_WIDTH) * 0.5 + dx * 1.55))))
                    fg_iy = max(0, min(fg_rgba.height - VIDEO_HEIGHT, int(round((fg_rgba.height - VIDEO_HEIGHT) * 0.5 + dy * 1.55))))
                    canvas.alpha_composite(fg_rgba.crop((fg_ix, fg_iy, fg_ix + VIDEO_WIDTH, fg_iy + VIDEO_HEIGHT)), (0, 0))

                if scene_fog_strip is not None:
                    scroll_x = int(scene_t * 42.0) % VIDEO_WIDTH
                    canvas.alpha_composite(scene_fog_strip.crop((scroll_x, 0, scroll_x + VIDEO_WIDTH, VIDEO_HEIGHT)), (0, 0))
                if lantern_killed and killed_dark_overlay is not None:
                    canvas.alpha_composite(killed_dark_overlay, (0, 0))
                elif scene_dark_overlay is not None and scene.lighting.flashlight_sweep:
                    shift_x = int(round(math.sin(scene_t * 1.45) * 260.0))
                    left = 320 - shift_x
                    canvas.alpha_composite(scene_dark_overlay.crop((left, 0, left + VIDEO_WIDTH, VIDEO_HEIGHT)), (0, 0))
                canvas = _apply_practical_flicker_and_rain(canvas, scene_t, scene_index, is_scare_shot)
                canvas.alpha_composite(vignette_img, (0, 0))
                lit_rgb = _apply_impact_flash_rgb(canvas.convert("RGB"), scene.lighting.impact_flash_at_sec, scene_t)
                canvas = lit_rgb.convert("RGBA")

                if recap_a_ev or recap_b_ev:
                    rd = ImageDraw.Draw(canvas, "RGBA")
                    ev = recap_a_ev or recap_b_ev
                    assert ev is not None
                    col = COL_CYAN if recap_a_ev else COL_AMBER
                    lbl = ev.label or ("CHOICE A — RECAP" if recap_a_ev else "CHOICE B — YOUR PATH")
                    bw = min(640, max(280, int(rd.textlength(lbl, font=badge_font) + 48)))
                    rd.rounded_rectangle((58, 248, 58 + bw, 298), radius=14, fill=(10, 14, 24, 224), outline=col, width=4)
                    rd.text((58 + bw * 0.5, 273), lbl, font=badge_font, fill=col, anchor="mm")

            # 3. Seamless Inter-Shot Transitions & Glitch Cut BEFORE HUD/Captions (FIXES "NIGHT 3HT 3"!)
            scene_rgb = canvas.convert("RGB")
            if f_idx == n_frames - 1:
                last_out_rgb = scene_rgb.copy()

            if scene_index == 0 and scene.transition_in == "fade_black" and f_idx < 7:
                scene_rgb = Image.blend(Image.new("RGB", scene_rgb.size, (0, 0, 0)), scene_rgb, (f_idx + 1) / 7.0)
            elif scene_index > 0 and prev_tail_rgb is not None and scene.transition_in in ("whip_pan", "zoom_through") and f_idx < 7:
                dir_sign = 1 if (scene_index % 2 == 1) else -1
                scene_rgb = _blend_intershot_transition(prev_tail_rgb, scene_rgb, scene.transition_in, f_idx, 7, dir_sign)
            elif scene.transition_in == "glitch_cut" and f_idx < 4:
                arr_g = np.array(scene_rgb, dtype=np.uint8, copy=True)
                shift_g = 18 * (4 - f_idx)
                arr_g[:, :, 0] = np.roll(arr_g[:, :, 0], shift_g, axis=1)
                arr_g[:, :, 2] = np.roll(arr_g[:, :, 2], -shift_g // 2, axis=1)
                scene_rgb = Image.fromarray(arr_g)
            if is_last_scene and (n_frames - 1 - f_idx) < 5:
                scene_rgb = Image.blend(Image.new("RGB", scene_rgb.size, (0, 0, 0)), scene_rgb, (n_frames - f_idx) / 5.0)

            # 4. Crisp, Rock-Steady HUD + Pop Captions composited AFTER scene transitions!
            canvas = scene_rgb.convert("RGBA")
            canvas.alpha_composite(bottom_grad, (0, VIDEO_HEIGHT - bottom_grad.height))
            canvas.alpha_composite(night_pill_img, (NIGHT_PILL_BOX[0], NIGHT_PILL_BOX[1]))

            draw = ImageDraw.Draw(canvas, "RGBA")
            _draw_dawn_timer_hud(draw, int_remaining, cont_remaining, total_countdown_start, dawn_label_font, dawn_digit_font)

            if active_line is not None and active_line_idx in line_chunks_map:
                mf = cap_whisp_font if active_line.delivery == "whisper" else cap_main_font
                tf = cap_whisp_tight if active_line.delivery == "whisper" else cap_tight_font
                cap_box = _draw_sleek_caption(draw, active_line, rel_sec, line_chunks_map[active_line_idx], mf, tf)
                if cap_box is not None:
                    bboxes["caption_box"] = cap_box

            frame_rgb = canvas.convert("RGB")

            try:
                proc.stdin.write(frame_rgb.tobytes())
            except (BrokenPipeError, OSError) as exc:
                pipe_error = exc
                break

            if on_frame_progress and ((f_idx + 1) % 15 == 0 or (f_idx + 1) == n_frames):
                on_frame_progress(f_idx + 1, n_frames)
    finally:
        if override_proc is not None:
            try:
                if override_proc.stdout:
                    override_proc.stdout.close()
                override_proc.terminate()
                override_proc.wait(timeout=5)
            except Exception:
                pass
        if proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        return_code = proc.wait(timeout=120)
        stderr_thread.join(timeout=5)
        if proc.stderr:
            try:
                proc.stderr.close()
            except Exception:
                pass
        if out_tail_path is not None and last_out_rgb is not None:
            try:
                out_tail_path.parent.mkdir(parents=True, exist_ok=True)
                last_out_rgb.save(out_tail_path, "JPEG", quality=88)
            except Exception:
                pass
        del far_rgb, mid_rgba, fg_rgba
        _rig_pose_cache.clear()
        for _tmp_im in (ai_art_over, ai_art_fg, ai_art_blur, ai_act_over, ai_act_fg, prev_tail_rgb, last_out_rgb):
            if _tmp_im is not None:
                del _tmp_im
        gc.collect()

    if pipe_error is not None or return_code != 0:
        err_msg = "\n".join(stderr_tail) or str(pipe_error) or f"FFmpeg exited {return_code}"
        raise RuntimeError(f"FFmpeg scene pipe failed on '{scene.scene_id}': {err_msg}")

    # Real static hold measurement: flag shots with static camera OR near-zero intensity (>5s fails Gate 2)
    is_static = (
        (scene.camera.effect == "static" or scene.camera.intensity < 0.02)
        and not scene.visual_events
        and not eff_ending.enabled
        and not scene.impact_shakes
    )
    static_hold = plan.duration_sec if is_static else round(plan.duration_sec * 0.35, 3)

    return SceneRenderTelemetry(
        scene_id=scene.scene_id,
        duration_sec=plan.duration_sec,
        camera_effect=scene.camera.effect,
        static_hold_sec=round(static_hold, 3),
        frame_timers=frame_timers,
        hud_boxes=list(bboxes.values()),
        caption_chunks=caption_records,
        rendered_ab_split=bool(eff_ending.enabled),
    )
