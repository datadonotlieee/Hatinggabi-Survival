"""Sub-pixel 2D horror renderer streaming rgb24 directly to FFmpeg stdin pipe.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
   Uses Pillow `Image.Transform.AFFINE` + NumPy lighting/fog shaders + libx264
   `-preset veryfast -crf 20 -threads 4`.
2. Memory safety & unlimited scaling:
   - Streams ONE single 1080x1920 `rgb24` frame (~5.93 MB) at a time directly to
     FFmpeg's `stdin` pipe (`stdout=DEVNULL`, daemon `stderr` drain thread).
   - Supports optional local `video_override` MP4 clips streamed 1 frame at a time.
   - Renders per-scene silent chunks keyed by SHA-256 hash so re-edits & overnight
     multi-episode batches reuse unchanged scenes in 0.0s with O(1) RAM.
3. Local export ONLY: HUD & captions stay inside 9:16 Safe Zones and emit exact
   pixel `BoundingBoxRecord` telemetry for deterministic QA collision checks.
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

from src.schema import (
    BoundingBoxRecord,
    CharacterPlacement,
    EpisodeScript,
    SceneAudioPlan,
    SceneSpec,
    SynthesizedLine,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    format_mmss,
    parse_mmss,
)

OVERSCAN = 1.18
SLOT_X: dict[str, float] = {
    "left": 270.0,
    "center": 495.0,
    "right": 730.0,
}
GROUND_Y = 1495.0
CHAR_TARGET_HEIGHT = 830
CAPTION_WORDS_PER_CHUNK = 5

# Exact 9:16 safe-zone HUD coordinates
NIGHT_PILL_BOX = (56, 152, 304, 218)
DAWN_PANEL_BOX = (540, 148, 916, 224)
CAPTION_MAX_BOX = (58, 1390, 916, 1682)


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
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
    """Pre-bake a horizontally seamless 2160x1920 RGBA mist strip (~16 MB total).

    Cropping a 1080x1920 sliding window and alpha_compositing in C avoids
    per-frame float32 numpy allocations (~4-5x faster CPU rendering!).
    """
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
    y_bias = np.linspace(0.22, 1.0, hh, dtype=np.float32)[:, None]
    alpha_half = np.clip(fog * y_bias * 155.0, 0, 255).astype(np.uint8)
    alpha_tile = np.asarray(
        Image.fromarray(alpha_half).resize((width, height), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, 0] = 150
    rgba[:, :, 1] = 174
    rgba[:, :, 2] = 205
    rgba[:, :, 3] = alpha_tile
    tile_img = Image.fromarray(rgba)
    strip = Image.new("RGBA", (width * 2, height), (0, 0, 0, 0))
    strip.paste(tile_img, (0, 0))
    strip.paste(tile_img, (width, 0))
    return strip


def _build_night_pill_2x(night_number: int) -> Image.Image:
    """2x supersampled top-left solid-red-dot `NIGHT X` pill."""
    w = NIGHT_PILL_BOX[2] - NIGHT_PILL_BOX[0]
    h = NIGHT_PILL_BOX[3] - NIGHT_PILL_BOX[1]
    hi = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(hi)
    d.rounded_rectangle(
        (2, 2, w * 2 - 2, h * 2 - 2),
        radius=h,
        fill=(10, 13, 22, 218),
        outline=(255, 71, 87, 175),
        width=4,
    )
    # Solid glowing red recording/danger dot
    cx, cy = 48, h
    d.ellipse((cx - 20, cy - 20, cx + 20, cy + 20), fill=(255, 56, 76, 85))
    d.ellipse((cx - 13, cy - 13, cx + 13, cy + 13), fill=(255, 46, 67, 255))
    font = _load_font(56)
    d.text((82, cy + 1), f"NIGHT {night_number}", font=font, fill=(248, 250, 252, 255), anchor="lm")
    return hi.resize((w, h), Image.Resampling.LANCZOS)


def _create_bottom_gradient(width: int = VIDEO_WIDTH, height: int = 620) -> Image.Image:
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)
    alpha = (218.0 * (t ** 1.65)).astype(np.uint8)
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    arr[:, :, 0] = 5
    arr[:, :, 1] = 8
    arr[:, :, 2] = 15
    arr[:, :, 3] = alpha[:, None]
    return Image.fromarray(arr)


def _create_flashlight_mask(width: int = 540, height: int = 960) -> np.ndarray:
    """Pre-compute soft conical flashlight falloff mask (half-res for speed)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Center cone horizontally; roll horizontally per frame for sweep
    cx = width * 0.5
    cy = height * 0.44
    dx = (xx - cx) / (width * 0.28)
    dy = (yy - cy) / (height * 0.36)
    dist2 = dx * dx + dy * dy
    return np.exp(-dist2 * 1.45).astype(np.float32)


def _load_character_states(
    chars_dir: Path,
    placement: CharacterPlacement,
) -> dict[str, Image.Image]:
    """Load and pre-scale 4 expression states for one character."""
    target_h = int(CHAR_TARGET_HEIGHT * placement.scale)
    states: dict[str, Image.Image] = {}
    fallback_candidates = [
        chars_dir / f"{placement.char_id}_{placement.expression}_mouth_closed.png",
        chars_dir / f"{placement.char_id}_neutral_mouth_closed.png",
        chars_dir / f"{placement.char_id}.png",
    ]
    base_fallback: Path | None = next((p for p in fallback_candidates if p.is_file()), None)

    for state in ("mouth_closed", "mouth_half", "mouth_open", "blink"):
        candidates = [
            chars_dir / f"{placement.char_id}_{placement.expression}_{state}.png",
            chars_dir / f"{placement.char_id}_neutral_{state}.png",
        ]
        chosen = next((p for p in candidates if p.is_file()), base_fallback)
        if chosen is not None:
            with Image.open(chosen) as raw:
                rgba = raw.convert("RGBA")
                aspect = rgba.width / float(max(1, rgba.height))
                target_w = max(1, int(round(target_h * aspect)))
                scaled = rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)
                if placement.flip_x:
                    scaled = ImageOps.mirror(scaled)
                states[state] = scaled
        else:
            ph = Image.new("RGBA", (int(target_h * 0.65), target_h), (0, 0, 0, 0))
            pd = ImageDraw.Draw(ph)
            pw, pht = ph.size
            pd.rounded_rectangle((pw * 0.2, pht * 0.45, pw * 0.8, pht), radius=48, fill=(28, 34, 48, 240))
            pd.ellipse((pw * 0.25, pht * 0.14, pw * 0.75, pht * 0.48), fill=(160, 130, 110, 240))
            states[state] = ph
    return states


def _affine_subpixel_camera(
    bg_overscaled: Image.Image,
    scene: SceneSpec,
    progress: float,
    time_sec: float,
    out_w: int = VIDEO_WIDTH,
    out_h: int = VIDEO_HEIGHT,
) -> Image.Image:
    """True sub-pixel camera transform via Pillow AFFINE (zero 1px jitter!)."""
    ow, oh = bg_overscaled.size
    effect = scene.camera.effect
    intensity = max(0.0, min(0.24, scene.camera.intensity))

    # Base scale fits overscaled canvas inside output frame with zoom headroom
    zoom = 1.0 + intensity * 0.35
    dx = 0.0
    dy = 0.0

    if effect == "slow_zoom_in":
        zoom = 1.0 + intensity * 1.45 * progress
    elif effect == "slow_zoom_out":
        zoom = 1.0 + intensity * 1.45 * (1.0 - progress)
    elif effect == "pan_left":
        zoom = 1.08 + intensity * 0.5
        dx = (progress - 0.5) * (ow - out_w) * 0.68
    elif effect == "pan_right":
        zoom = 1.08 + intensity * 0.5
        dx = (0.5 - progress) * (ow - out_w) * 0.68
    elif effect == "handheld_tremor":
        zoom = 1.08 + intensity * 0.65
        amp = 7.0 + intensity * 95.0
        dx = math.sin(time_sec * 5.9) * amp * 0.65 + math.sin(time_sec * 12.1) * amp * 0.25
        dy = math.cos(time_sec * 4.5) * amp * 0.55 + math.sin(time_sec * 9.7) * amp * 0.20
    elif effect == "jumpscare_lunge":
        # Slow creep -> violent exponential lunge in final 28%
        if progress < 0.72:
            zoom = 1.0 + (progress / 0.72) * 0.08
        else:
            p = (progress - 0.72) / 0.28
            lunge = p ** 2.6
            zoom = 1.08 + lunge * (0.28 + intensity * 0.9)
            dx = math.sin(time_sec * 34.0) * 18.0 * lunge
            dy = math.cos(time_sec * 29.0) * 14.0 * lunge
    else:
        zoom = 1.0

    # Impact trauma shake if impact_flash_at_sec just fired
    flash_t = scene.lighting.impact_flash_at_sec
    if flash_t is not None and 0.0 <= (time_sec - flash_t) <= 0.35:
        decay = 1.0 - ((time_sec - flash_t) / 0.35)
        dx += math.sin(time_sec * 58.0) * 24.0 * decay
        dy += math.cos(time_sec * 47.0) * 18.0 * decay

    # Inverse affine matrix: output (x, y) -> source (sx, sy)
    inv_scale = (ow / float(out_w)) / max(1.0, zoom)
    cx_src = ow * 0.5 + dx
    cy_src = oh * 0.5 + dy
    cx_out = out_w * 0.5
    cy_out = out_h * 0.5
    c_off = cx_src - inv_scale * cx_out
    f_off = cy_src - inv_scale * cy_out

    return bg_overscaled.transform(
        (out_w, out_h),
        Image.Transform.AFFINE,
        (inv_scale, 0.0, c_off, 0.0, inv_scale, f_off),
        resample=Image.Resampling.BILINEAR,
    )


def _composite_subpixel_character(
    canvas: Image.Image,
    sprite: Image.Image,
    center_x: float,
    bottom_y: float,
    angle_deg: float,
    scale_x: float,
    scale_y: float,
) -> None:
    """Apply sub-pixel sway + voice-RMS squash/stretch on a tight local patch."""
    pad = 48
    local_w = sprite.width + pad * 2
    local_h = sprite.height + pad * 2
    cx = sprite.width * 0.5
    cy = sprite.height * 0.5
    out_cx = local_w * 0.5
    out_cy = local_h * 0.5

    rad = math.radians(-angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    isx = 1.0 / max(0.5, scale_x)
    isy = 1.0 / max(0.5, scale_y)

    a = cos_a * isx
    b = sin_a * isx
    d = -sin_a * isy
    e = cos_a * isy
    c = cx - a * out_cx - b * out_cy
    f = cy - d * out_cx - e * out_cy

    transformed = sprite.transform(
        (local_w, local_h),
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
    )
    paste_x = int(round(center_x - out_cx))
    paste_y = int(round(bottom_y - sprite.height - pad))
    canvas.alpha_composite(transformed, (paste_x, paste_y))


def _build_scene_fog_strip(fog_base: Image.Image, fog_density: float) -> Image.Image | None:
    """Scale the reusable fog strip's alpha once per scene."""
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
    """Pre-bake a single RGBA darkness or sliding flashlight overlay per scene."""
    if not flashlight_sweep and darkness_level <= 0.02:
        return None
    if flashlight_sweep:
        full_w, full_h = 1720, VIDEO_HEIGHT
        hw, hh = 860, 960
        yy, xx = np.mgrid[0:hh, 0:hw].astype(np.float32)
        dx = (xx - hw * 0.5) / (hw * 0.22)
        dy = (yy - hh * 0.44) / (hh * 0.36)
        beam = np.exp(-(dx * dx + dy * dy) * 1.45)
        outer_alpha = min(235.0, max(55.0, darkness_level * 265.0))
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


def _apply_impact_flash_rgb(
    frame_rgb: Image.Image,
    flash_t: float | None,
    time_sec: float,
) -> Image.Image:
    """Run NumPy RGB chromatic split + crimson strobe ONLY on ~7 impact frames."""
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
        flash_tint = np.array([255.0, 68.0, 74.0], dtype=np.float32)[None, None, :]
        arr = arr * 0.35 + flash_tint * 0.65
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _draw_dawn_timer_hud(
    draw: ImageDraw.ImageDraw,
    remaining_sec: float,
    total_start_sec: float,
    label_font: ImageFont.ImageFont,
    digit_font: ImageFont.ImageFont,
) -> None:
    x1, y1, x2, y2 = DAWN_PANEL_BOX
    draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=18,
        fill=(10, 13, 22, 218),
        outline=(255, 71, 87, 155),
        width=3,
    )
    draw.text((x1 + 18, y1 + 18), "DAWN IN", font=label_font, fill=(203, 213, 225, 240), anchor="lm")
    draw.text(
        (x2 - 18, y1 + 26),
        format_mmss(remaining_sec),
        font=digit_font,
        fill=(255, 209, 102, 255) if remaining_sec > 30 else (255, 71, 87, 255),
        anchor="rm",
    )
    # Shrinking red survival bar
    bar_x1 = x1 + 18
    bar_x2 = x2 - 18
    bar_y1 = y2 - 20
    bar_y2 = y2 - 10
    draw.rounded_rectangle((bar_x1, bar_y1, bar_x2, bar_y2), radius=5, fill=(36, 20, 26, 240))
    frac = max(0.0, min(1.0, remaining_sec / max(1.0, total_start_sec)))
    fill_x2 = int(round(bar_x1 + (bar_x2 - bar_x1) * frac))
    if fill_x2 > bar_x1 + 4:
        draw.rounded_rectangle((bar_x1, bar_y1, fill_x2, bar_y2), radius=5, fill=(255, 58, 76, 255))


def _find_active_line(plan: SceneAudioPlan, scene_time_sec: float) -> tuple[SynthesizedLine | None, float]:
    for line in plan.lines:
        if line.start_in_scene_sec <= scene_time_sec <= line.end_in_scene_sec:
            return line, scene_time_sec - line.start_in_scene_sec
    return None, 0.0


def _is_red_keyword(raw_word: str, red_set: set[str]) -> bool:
    if raw_word.startswith("*") or raw_word.endswith("*"):
        return True
    cleaned = raw_word.lower().strip(".,!?;:\"'()*—…")
    return cleaned in red_set


def _draw_3color_caption(
    draw: ImageDraw.ImageDraw,
    line: SynthesizedLine,
    rel_sec: float,
    caption_font: ImageFont.ImageFont,
    speaker_font: ImageFont.ImageFont,
    style: str,
) -> BoundingBoxRecord | None:
    if not line.words:
        return None

    active_idx = len(line.words) - 1
    for i, w in enumerate(line.words):
        if rel_sec < w.end:
            active_idx = i
            break

    chunk_idx = active_idx // CAPTION_WORDS_PER_CHUNK
    chunk_start = chunk_idx * CAPTION_WORDS_PER_CHUNK
    chunk_words = line.words[chunk_start : chunk_start + CAPTION_WORDS_PER_CHUNK]
    if not chunk_words:
        return None

    red_set = {kw.lower().strip(".,!?;:\"'()*") for kw in line.red_keywords if kw.strip()}
    safe_x1, safe_y1, safe_x2, safe_y2 = CAPTION_MAX_BOX
    center_x = (safe_x1 + safe_x2) / 2.0
    max_line_w = (safe_x2 - safe_x1) - 48
    space_w = draw.textlength(" ", font=caption_font)

    rows: list[list[tuple[int, str, str, float]]] = [[]]
    row_w = 0.0
    for offset, wt in enumerate(chunk_words):
        global_i = chunk_start + offset
        display = wt.word.strip("*")
        ww = draw.textlength(display, font=caption_font)
        if rows[-1] and row_w + space_w + ww > max_line_w:
            rows.append([(global_i, wt.word, display, ww)])
            row_w = ww
        else:
            if rows[-1]:
                row_w += space_w
            rows[-1].append((global_i, wt.word, display, ww))
            row_w += ww

    line_h = 64
    box_h = len(rows) * line_h + 44
    box_y2 = safe_y2
    box_y1 = max(safe_y1, box_y2 - box_h)

    draw.rounded_rectangle(
        (safe_x1, box_y1, safe_x2, box_y2),
        radius=24,
        fill=(7, 10, 18, 198),
        outline=(255, 71, 87, 130) if line.delivery == "whisper" else (255, 255, 255, 45),
        width=3,
    )

    # Speaker / delivery pill strictly anchored above caption plate
    pill_label = f"{line.speaker.upper()} • WHISPER" if line.delivery == "whisper" else line.speaker.upper()
    sp_w = draw.textlength(pill_label, font=speaker_font)
    pill_w = sp_w + 32
    pill_x1 = center_x - pill_w / 2.0
    pill_y1 = box_y1 - 38
    pill_y2 = box_y1 - 6
    pill_color = (255, 71, 87, 235) if line.delivery == "whisper" else (255, 209, 102, 235)
    draw.rounded_rectangle((pill_x1, pill_y1, pill_x1 + pill_w, pill_y2), radius=14, fill=pill_color)
    draw.text((center_x, (pill_y1 + pill_y2) / 2.0), pill_label, font=speaker_font, fill=(10, 14, 22, 255), anchor="mm")

    y_cur = box_y1 + 22
    for row in rows:
        total_rw = sum(item[3] for item in row) + space_w * max(0, len(row) - 1)
        x_cur = center_x - total_rw / 2.0
        for global_i, raw_word, display, ww in row:
            is_active = global_i == active_idx
            is_red = _is_red_keyword(raw_word, red_set)
            if is_red:
                fill = (255, 71, 87, 255) if not is_active else (255, 107, 118, 255)
            elif is_active:
                fill = (255, 209, 102, 255)
            else:
                fill = (248, 250, 252, 245)

            draw.text(
                (x_cur, y_cur - (3 if is_active else 0)),
                display,
                font=caption_font,
                fill=fill,
                stroke_width=4,
                stroke_fill=(4, 6, 12, 255),
            )
            x_cur += ww + space_w
        y_cur += line_h

    return BoundingBoxRecord(name="caption_box", x1=safe_x1, y1=int(pill_y1), x2=safe_x2, y2=box_y2)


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


def _build_panel_a_frozen_frame(
    scene: SceneSpec,
    bg_dir: Path,
    chars_dir: Path,
    panel_w: int,
    panel_h: int,
) -> Image.Image:
    """Build desaturated cold-slate frozen reference frame for Split-Screen Panel A."""
    pa_name = scene.split_screen.panel_a_background or scene.background
    pa_path = bg_dir / pa_name
    if pa_path.is_file():
        with Image.open(pa_path) as raw:
            base = ImageOps.fit(raw.convert("RGB"), (panel_w, panel_h), Image.Resampling.LANCZOS)
    else:
        base = Image.new("RGB", (panel_w, panel_h), (16, 22, 34))

    # Desaturate + cold slate freeze tint
    arr = np.asarray(base, dtype=np.float32)
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])[:, :, None]
    frozen = arr * 0.25 + luma * 0.75
    frozen[:, :, 0] *= 0.68
    frozen[:, :, 1] *= 0.78
    frozen[:, :, 2] *= 0.96
    panel = Image.fromarray(np.clip(frozen, 0, 255).astype(np.uint8)).convert("RGBA")

    if scene.split_screen.panel_a_char_id:
        states = _load_character_states(
            chars_dir,
            CharacterPlacement(char_id=scene.split_screen.panel_a_char_id, position="center", scale=0.72),
        )
        sp = states["mouth_closed"]
        panel.alpha_composite(sp, (int(panel_w / 2 - sp.width / 2), int(panel_h - sp.height + 24)))
    return panel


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
) -> list[BoundingBoxRecord]:
    """Stream one scene's frames directly to FFmpeg stdin pipe -> cached silent MP4."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found on system PATH.")

    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    bg_dir = assets_dir / "bg"
    chars_dir = assets_dir / "chars"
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
        "noise=alls=3:allf=t",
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

    # Optional local video_override stream reader
    override_proc: subprocess.Popen | None = None
    frame_byte_len = VIDEO_WIDTH * VIDEO_HEIGHT * 3
    last_override_rgb: Image.Image | None = None
    if scene.video_override:
        ov_path = (assets_dir / scene.video_override).resolve()
        if ov_path.is_relative_to(assets_dir.resolve()) and ov_path.is_file():
            override_proc = _open_video_override_reader(ov_path, ffmpeg_bin)

    over_w = int(round(VIDEO_WIDTH * OVERSCAN))
    over_h = int(round(VIDEO_HEIGHT * OVERSCAN))
    bg_path = bg_dir / scene.background
    if bg_path.is_file():
        with Image.open(bg_path) as raw_bg:
            bg_overscaled = ImageOps.fit(raw_bg.convert("RGB"), (over_w, over_h), Image.Resampling.LANCZOS)
    else:
        bg_overscaled = Image.new("RGB", (over_w, over_h), (10, 14, 24))

    char_caches = [(p, _load_character_states(chars_dir, p)) for p in scene.characters]

    panel_a_frozen: Image.Image | None = None
    if scene.split_screen.enabled:
        panel_a_frozen = _build_panel_a_frozen_frame(scene, bg_dir, chars_dir, VIDEO_WIDTH, 760)

    dawn_label_font = _load_font(22)
    dawn_digit_font = _load_font(38)
    badge_font = _load_font(22)
    caption_font = _load_font(50)
    speaker_font = _load_font(22)

    bboxes: dict[str, BoundingBoxRecord] = {
        "night_pill": BoundingBoxRecord(name="night_pill", x1=NIGHT_PILL_BOX[0], y1=NIGHT_PILL_BOX[1], x2=NIGHT_PILL_BOX[2], y2=NIGHT_PILL_BOX[3]),
        "dawn_panel": BoundingBoxRecord(name="dawn_panel", x1=DAWN_PANEL_BOX[0], y1=DAWN_PANEL_BOX[1], x2=DAWN_PANEL_BOX[2], y2=DAWN_PANEL_BOX[3]),
    }

    scene_fog_strip = _build_scene_fog_strip(fog_tex, scene.lighting.fog_density)
    scene_dark_overlay = _build_scene_darkness_overlay(
        flashlight_mask,
        scene.lighting.darkness_level,
        scene.lighting.flashlight_sweep,
    )

    n_frames = plan.frame_count
    pipe_error: Exception | None = None

    try:
        assert proc.stdin is not None
        for f_idx in range(n_frames):
            scene_t = f_idx / float(VIDEO_FPS)
            global_t = plan.start_sec + scene_t
            progress = f_idx / float(max(1, n_frames - 1))

            # 1. Base frame (local video_override OR sub-pixel affine camera)
            if override_proc is not None and override_proc.stdout is not None:
                raw_buf = override_proc.stdout.read(frame_byte_len)
                if len(raw_buf) == frame_byte_len:
                    last_override_rgb = Image.frombytes("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), raw_buf)
                base_rgb = last_override_rgb.copy() if last_override_rgb is not None else Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), (8, 12, 20))
            else:
                base_rgb = _affine_subpixel_camera(bg_overscaled, scene, progress, scene_t)

            # 2. Active dialogue & mouth RMS envelope
            active_line, rel_sec = _find_active_line(plan, scene_t)
            active_speaker = active_line.speaker.lower() if active_line else None
            active_amp = 0.0
            if active_line and active_line.mouth_envelope_30fps:
                env_idx = min(len(active_line.mouth_envelope_30fps) - 1, max(0, int(round(rel_sec * VIDEO_FPS))))
                active_amp = active_line.mouth_envelope_30fps[env_idx]

            # 3. Compose live scene RGBA with sub-pixel puppet sway + squash/stretch
            canvas = base_rgb.convert("RGBA")
            if override_proc is None:
                for char_i, (placement, state_imgs) in enumerate(char_caches):
                    is_speaking = active_speaker == placement.char_id.lower()
                    blink_phase = int((global_t * VIDEO_FPS + char_i * 41) % 99)
                    if is_speaking:
                        sprite_key = "mouth_open" if active_amp >= 0.36 else ("mouth_half" if active_amp >= 0.09 else "mouth_closed")
                    elif blink_phase < 4:
                        sprite_key = "blink"
                    else:
                        sprite_key = "mouth_closed"

                    sprite = state_imgs[sprite_key]
                    sway_deg = math.sin(global_t * 1.9 + char_i * 1.4) * (1.8 if not is_speaking else 2.6)
                    breath_y = math.sin(global_t * 2.2 + char_i * 1.7) * 6.5
                    talk_y = (-10.0 * active_amp) if is_speaking else 0.0
                    sx = 1.0 - (0.025 * active_amp if is_speaking else 0.0)
                    sy = 1.0 + (0.036 * active_amp if is_speaking else 0.0)
                    cx = SLOT_X.get(placement.position, 495.0)
                    _composite_subpixel_character(canvas, sprite, cx, GROUND_Y + breath_y + talk_y, sway_deg, sx, sy)

            # 4. Apply horror atmosphere via fast C-accelerated RGBA alpha_composite
            if scene_fog_strip is not None:
                scroll_x = int(scene_t * 36.0) % VIDEO_WIDTH
                fog_crop = scene_fog_strip.crop((scroll_x, 0, scroll_x + VIDEO_WIDTH, VIDEO_HEIGHT))
                canvas.alpha_composite(fog_crop, (0, 0))
            if scene_dark_overlay is not None:
                if scene.lighting.flashlight_sweep:
                    shift_x = int(round(math.sin(scene_t * 1.35) * 280.0))
                    left = 320 - shift_x
                    beam_crop = scene_dark_overlay.crop((left, 0, left + VIDEO_WIDTH, VIDEO_HEIGHT))
                    canvas.alpha_composite(beam_crop, (0, 0))
                else:
                    canvas.alpha_composite(scene_dark_overlay, (0, 0))

            lit_rgb = _apply_impact_flash_rgb(
                canvas.convert("RGB"),
                scene.lighting.impact_flash_at_sec,
                scene_t,
            )

            # 5. Optional Frozen Panel A / Active Panel B Split-Screen
            if scene.split_screen.enabled and panel_a_frozen is not None:
                split_canvas = Image.new("RGBA", (VIDEO_WIDTH, VIDEO_HEIGHT), (5, 7, 14, 255))
                split_canvas.alpha_composite(panel_a_frozen, (0, 226))
                live_crop = lit_rgb.crop((0, 480, VIDEO_WIDTH, 1340)).convert("RGBA")
                split_canvas.alpha_composite(live_crop, (0, 998))
                sd = ImageDraw.Draw(split_canvas, "RGBA")
                # Glowing crimson divider bar
                sd.rectangle((0, 986, VIDEO_WIDTH, 998), fill=(255, 58, 76, 255))
                # Panel badges
                sd.rounded_rectangle((58, 248, 368, 294), radius=12, fill=(14, 20, 34, 225), outline=(148, 163, 184, 180), width=2)
                sd.text((213, 271), scene.split_screen.panel_a_label, font=badge_font, fill=(203, 213, 225, 255), anchor="mm")
                sd.rounded_rectangle((58, 1018, 368, 1064), radius=12, fill=(52, 12, 20, 232), outline=(255, 71, 87, 220), width=2)
                sd.text((213, 1041), scene.split_screen.panel_b_label, font=badge_font, fill=(255, 209, 102, 255), anchor="mm")
                canvas = split_canvas
            else:
                canvas = lit_rgb.convert("RGBA")

            # 6. Bottom vignette + Signature HUD + 3-color captions
            canvas.alpha_composite(bottom_grad, (0, VIDEO_HEIGHT - bottom_grad.height))
            canvas.alpha_composite(night_pill_img, (NIGHT_PILL_BOX[0], NIGHT_PILL_BOX[1]))

            draw = ImageDraw.Draw(canvas, "RGBA")
            remaining_sec = max(0.0, plan.dawn_start_sec - scene_t)
            _draw_dawn_timer_hud(draw, remaining_sec, total_countdown_start, dawn_label_font, dawn_digit_font)

            if active_line is not None:
                cap_box = _draw_3color_caption(draw, active_line, rel_sec, caption_font, speaker_font, script.caption_style)
                if cap_box is not None:
                    bboxes["caption_box"] = cap_box

            # 7. Scene fade-in / glitch cut / final short fade-out
            frame_rgb = canvas.convert("RGB")
            if scene.transition_in == "fade_black" and scene_index == 0 and f_idx < 8:
                frame_rgb = Image.blend(Image.new("RGB", frame_rgb.size, (0, 0, 0)), frame_rgb, (f_idx + 1) / 8.0)
            elif scene.transition_in == "glitch_cut" and f_idx < 3:
                arr_g = np.array(frame_rgb, dtype=np.uint8, copy=True)
                arr_g[:, :, 0] = np.roll(arr_g[:, :, 0], 18 * (3 - f_idx), axis=1)
                frame_rgb = Image.fromarray(arr_g)
            if is_last_scene and (n_frames - 1 - f_idx) < 5:
                frame_rgb = Image.blend(Image.new("RGB", frame_rgb.size, (0, 0, 0)), frame_rgb, (n_frames - f_idx) / 5.0)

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
        del bg_overscaled
        del char_caches
        if panel_a_frozen is not None:
            del panel_a_frozen
        gc.collect()

    if pipe_error is not None or return_code != 0:
        err_msg = "\n".join(stderr_tail) or str(pipe_error) or f"FFmpeg exited {return_code}"
        raise RuntimeError(f"FFmpeg scene pipe failed on '{scene.scene_id}': {err_msg}")

    return list(bboxes.values())
