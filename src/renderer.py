"""Memory-safe 2D frame compositor streaming directly to FFmpeg stdin pipe.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
   Uses Pillow + libx264 `-preset veryfast -threads 4` on CPU only.
2. Memory safety: NEVER buffers full video frame sequences in RAM. Composites
   one 1080x1920 `rgb24` frame (~5.93 MB) at a time and writes `frame.tobytes()`
   directly to FFmpeg's `stdin` pipe. Drains `stderr` in a daemon thread to
   prevent Windows pipe deadlocks and frees per-scene caches via `gc.collect()`.
3. Local export ONLY: Writes intermediate silent MP4 strictly inside the
   episode's temporary `_build/` folder under `./exports/<episode_stem>/`.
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

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.schema import (
    CharacterPlacement,
    EpisodeScript,
    SceneAudioPlan,
    SceneSpec,
    SynthesizedLine,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
)

OVERSCAN = 1.14
SLOT_X: dict[str, int] = {
    "left": 295,
    "center": 540,
    "right": 785,
}
GROUND_Y = 1485
CHAR_TARGET_HEIGHT = 820
CAPTION_WORDS_PER_CHUNK = 5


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


def _create_bottom_gradient(width: int = VIDEO_WIDTH, height: int = 640) -> Image.Image:
    grad = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(grad)
    for y in range(height):
        alpha = int(205 * ((y / float(height - 1)) ** 1.65))
        draw.line((0, y, width, y), fill=(5, 8, 16, alpha))
    return grad


def _load_character_states(
    chars_dir: Path,
    placement: CharacterPlacement,
) -> dict[str, Image.Image]:
    """Load & pre-scale the 4 sprite states for one character placement."""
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
            # Minimal procedural silhouette fallback if user forgot to drop sprite PNG
            placeholder = Image.new("RGBA", (int(target_h * 0.65), target_h), (0, 0, 0, 0))
            pd = ImageDraw.Draw(placeholder)
            pw, ph = placeholder.size
            pd.rounded_rectangle((pw * 0.2, ph * 0.46, pw * 0.8, ph), radius=48, fill=(52, 68, 92, 235))
            pd.ellipse((pw * 0.26, ph * 0.14, pw * 0.74, ph * 0.48), fill=(195, 160, 132, 240))
            states[state] = placeholder

    return states


def _crop_camera_frame(
    bg_overscaled: Image.Image,
    scene: SceneSpec,
    progress: float,
    time_sec: float,
) -> Image.Image:
    """Compute a fast CPU camera crop/resize from the overscaled background."""
    ow, oh = bg_overscaled.size
    effect = scene.camera.effect
    intensity = max(0.0, min(0.14, scene.camera.intensity))

    # Default crop window is full 1080x1920 centered inside overscaled canvas
    crop_scale = 1.0
    dx = 0.0
    dy = 0.0

    if effect == "slow_zoom_in":
        crop_scale = 1.0 + (intensity * 1.4) * (1.0 - progress)
    elif effect == "slow_zoom_out":
        crop_scale = 1.0 + (intensity * 1.4) * progress
    elif effect == "pan_left":
        crop_scale = 1.0 + intensity * 0.8
        dx = (0.5 - progress) * (ow - VIDEO_WIDTH) * 0.65
    elif effect == "pan_right":
        crop_scale = 1.0 + intensity * 0.8
        dx = (progress - 0.5) * (ow - VIDEO_WIDTH) * 0.65
    elif effect == "handheld_tremor":
        crop_scale = 1.0 + intensity * 0.9
        amp = 9.0 + intensity * 120.0
        dx = math.sin(time_sec * 5.7) * amp * 0.65 + math.sin(time_sec * 11.3) * amp * 0.25
        dy = math.cos(time_sec * 4.3) * amp * 0.55 + math.sin(time_sec * 9.1) * amp * 0.20
    else:  # static
        crop_scale = 1.0

    cw = min(ow, max(VIDEO_WIDTH, int(round(VIDEO_WIDTH * crop_scale))))
    ch = min(oh, max(VIDEO_HEIGHT, int(round(VIDEO_HEIGHT * crop_scale))))

    max_x = max(0.0, ow - cw)
    max_y = max(0.0, oh - ch)
    left = int(round(max(0.0, min(max_x, (max_x / 2.0) + dx))))
    top = int(round(max(0.0, min(max_y, (max_y / 2.0) + dy))))

    cropped = bg_overscaled.crop((left, top, left + cw, top + ch))
    if cropped.size != (VIDEO_WIDTH, VIDEO_HEIGHT):
        return cropped.resize((VIDEO_WIDTH, VIDEO_HEIGHT), Image.Resampling.BILINEAR)
    return cropped


def _find_active_line(plan: SceneAudioPlan, scene_time_sec: float) -> tuple[SynthesizedLine | None, float]:
    for line in plan.lines:
        if line.start_in_scene_sec <= scene_time_sec <= line.end_in_scene_sec:
            return line, scene_time_sec - line.start_in_scene_sec
    return None, 0.0


def _draw_karaoke_caption(
    draw: ImageDraw.ImageDraw,
    line: SynthesizedLine,
    rel_sec: float,
    caption_font: ImageFont.ImageFont,
    speaker_font: ImageFont.ImageFont,
    style: str,
) -> None:
    if not line.words:
        return

    # Find current word index
    active_idx = len(line.words) - 1
    for i, w in enumerate(line.words):
        if rel_sec < w.end:
            active_idx = i
            break

    chunk_idx = active_idx // CAPTION_WORDS_PER_CHUNK
    chunk_start = chunk_idx * CAPTION_WORDS_PER_CHUNK
    chunk_words = line.words[chunk_start : chunk_start + CAPTION_WORDS_PER_CHUNK]
    if not chunk_words:
        return

    # Measure layout across up to 2 lines cleanly inside 940px safe width
    max_line_w = 900
    space_w = draw.textlength(" ", font=caption_font)
    rows: list[list[tuple[int, str, float]]] = [[]]
    row_w = 0.0
    for offset, wt in enumerate(chunk_words):
        global_i = chunk_start + offset
        ww = draw.textlength(wt.word, font=caption_font)
        if rows[-1] and row_w + space_w + ww > max_line_w:
            rows.append([(global_i, wt.word, ww)])
            row_w = ww
        else:
            if rows[-1]:
                row_w += space_w
            rows[-1].append((global_i, wt.word, ww))
            row_w += ww

    line_height = 68
    box_h = len(rows) * line_height + 46
    box_y1 = 1690 - box_h
    box_y2 = 1690

    if style == "cinematic_box":
        draw.rounded_rectangle(
            (66, box_y1, VIDEO_WIDTH - 66, box_y2),
            radius=24,
            fill=(8, 12, 22, 205),
            outline=(255, 209, 102, 140),
            width=3,
        )
    else:
        draw.rounded_rectangle(
            (72, box_y1, VIDEO_WIDTH - 72, box_y2),
            radius=28,
            fill=(7, 10, 20, 178),
        )

    # Small speaker pill above caption box
    speaker_label = line.speaker.upper()
    sp_w = draw.textlength(speaker_label, font=speaker_font)
    pill_w = sp_w + 36
    pill_x = (VIDEO_WIDTH - pill_w) / 2.0
    draw.rounded_rectangle(
        (pill_x, box_y1 - 42, pill_x + pill_w, box_y1 - 6),
        radius=16,
        fill=(255, 209, 102, 235) if line.speaker.lower() == "juan" else (82, 226, 178, 235),
    )
    draw.text(
        (VIDEO_WIDTH / 2.0, box_y1 - 24),
        speaker_label,
        font=speaker_font,
        fill=(12, 16, 26, 255),
        anchor="mm",
    )

    # Render caption rows with active karaoke highlight
    y_cursor = box_y1 + 24
    for row in rows:
        total_rw = sum(item[2] for item in row) + space_w * max(0, len(row) - 1)
        x_cursor = (VIDEO_WIDTH - total_rw) / 2.0
        for global_i, word_text, ww in row:
            is_active = global_i == active_idx
            fill = (255, 209, 102, 255) if is_active else (248, 250, 252, 245)
            draw.text(
                (x_cursor, y_cursor),
                word_text,
                font=caption_font,
                fill=fill,
                stroke_width=4,
                stroke_fill=(5, 8, 16, 255),
            )
            x_cursor += ww + space_w
        y_cursor += line_height


def _apply_fade_black(frame_rgb: Image.Image, brightness: float) -> Image.Image:
    if brightness >= 0.999:
        return frame_rgb
    black = Image.new("RGB", frame_rgb.size, (0, 0, 0))
    return Image.blend(black, frame_rgb, max(0.0, min(1.0, brightness)))


def render_episode_to_silent_mp4(
    script: EpisodeScript,
    scene_plans: list[SceneAudioPlan],
    assets_dir: Path,
    out_mp4_path: Path,
    on_progress: Callable[[float, str], None] | None = None,
) -> tuple[Path, int]:
    """Stream 1080x1920 @ 30fps rgb24 frames directly to FFmpeg stdin pipe."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found on system PATH.")

    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    bg_dir = assets_dir / "bg"
    chars_dir = assets_dir / "chars"

    total_frames = sum(p.frame_count for p in scene_plans)
    if total_frames <= 0:
        raise ValueError("Episode has zero frames to render.")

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
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "4",
        str(out_mp4_path),
    ]

    stderr_tail: deque[str] = deque(maxlen=60)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        bufsize=0,
    )

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        try:
            for raw_line in iter(proc.stderr.readline, b""):
                text = raw_line.decode("utf-8", errors="replace").strip()
                if text:
                    stderr_tail.append(text)
        except Exception:
            pass

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    # Reusable lightweight overlays (kept tiny across the entire render)
    bottom_grad = _create_bottom_gradient()
    title_font = _load_font(30)
    subtitle_font = _load_font(22)
    caption_font = _load_font(52)
    speaker_font = _load_font(24)

    frames_written = 0
    pipe_error: Exception | None = None

    try:
        assert proc.stdin is not None
        for scene_idx, (scene, plan) in enumerate(zip(script.scenes, scene_plans)):
            # Per-scene overscaled background cache
            bg_path = bg_dir / scene.background
            over_w = int(round(VIDEO_WIDTH * OVERSCAN))
            over_h = int(round(VIDEO_HEIGHT * OVERSCAN))
            if bg_path.is_file():
                with Image.open(bg_path) as raw_bg:
                    bg_rgb = raw_bg.convert("RGB")
                    bg_overscaled = ImageOps.fit(
                        bg_rgb,
                        (over_w, over_h),
                        method=Image.Resampling.LANCZOS,
                    )
            else:
                bg_overscaled = Image.new("RGB", (over_w, over_h), (12, 16, 28))

            # Per-scene character sprite caches
            char_caches = [
                (placement, _load_character_states(chars_dir, placement))
                for placement in scene.characters
            ]

            n_frames = plan.frame_count
            is_last_scene = scene_idx == len(scene_plans) - 1

            for f_idx in range(n_frames):
                scene_t = f_idx / float(VIDEO_FPS)
                global_t = (frames_written) / float(VIDEO_FPS)
                progress = f_idx / float(max(1, n_frames - 1))

                # 1. Background with lightweight camera crop
                canvas = _crop_camera_frame(bg_overscaled, scene, progress, scene_t).convert("RGBA")

                # 2. Active dialogue & lip-sync amplitude
                active_line, rel_sec = _find_active_line(plan, scene_t)
                active_speaker = active_line.speaker.lower() if active_line else None
                active_amp = 0.0
                if active_line and active_line.mouth_envelope_30fps:
                    env_idx = min(
                        len(active_line.mouth_envelope_30fps) - 1,
                        max(0, int(round(rel_sec * VIDEO_FPS))),
                    )
                    active_amp = active_line.mouth_envelope_30fps[env_idx]

                # 3. 2D character compositing (breathing, periodic blink, lip-sync)
                for char_i, (placement, state_imgs) in enumerate(char_caches):
                    is_speaking = active_speaker == placement.char_id.lower()
                    blink_phase = int((global_t * VIDEO_FPS + char_i * 41) % 99)
                    if is_speaking:
                        if active_amp >= 0.38:
                            sprite_key = "mouth_open"
                        elif active_amp >= 0.10:
                            sprite_key = "mouth_half"
                        else:
                            sprite_key = "mouth_closed"
                    elif blink_phase < 4:
                        sprite_key = "blink"
                    else:
                        sprite_key = "mouth_closed"

                    sprite = state_imgs[sprite_key]
                    breath_y = math.sin(global_t * 2.3 + char_i * 1.7) * 6.0
                    talk_bounce = (-12.0 * active_amp) if is_speaking else 0.0
                    slot_x = SLOT_X.get(placement.position, 540)
                    paste_x = int(round(slot_x - sprite.width / 2.0))
                    paste_y = int(round(GROUND_Y - sprite.height + breath_y + talk_bounce))
                    canvas.alpha_composite(sprite, (paste_x, paste_y))

                # 4. Bottom gradient vignette for readable vertical captions
                canvas.alpha_composite(bottom_grad, (0, VIDEO_HEIGHT - bottom_grad.height))

                draw = ImageDraw.Draw(canvas, "RGBA")

                # 5. Subtle top title watermark pill
                draw.rounded_rectangle((46, 54, VIDEO_WIDTH - 46, 146), radius=24, fill=(8, 12, 22, 165))
                draw.text((80, 82), script.subtitle.upper(), font=subtitle_font, fill=(255, 209, 102, 240))
                draw.text((80, 108), script.title, font=title_font, fill=(248, 250, 252, 255))

                # 6. Karaoke / cinematic captions
                if active_line is not None:
                    _draw_karaoke_caption(
                        draw=draw,
                        line=active_line,
                        rel_sec=rel_sec,
                        caption_font=caption_font,
                        speaker_font=speaker_font,
                        style=script.caption_style,
                    )

                # 7. Convert single frame to RGB and apply scene fade-in / final fade-out
                frame_rgb = canvas.convert("RGB")
                brightness = 1.0
                if scene.transition_in == "fade_black" and f_idx < 10:
                    brightness = min(brightness, (f_idx + 1) / 10.0)
                if is_last_scene and (n_frames - 1 - f_idx) < 6:
                    brightness = min(brightness, (n_frames - f_idx) / 6.0)
                if brightness < 0.999:
                    frame_rgb = _apply_fade_black(frame_rgb, brightness)

                # Stream straight into FFmpeg stdin pipe (zero frame buffer accumulation!)
                try:
                    proc.stdin.write(frame_rgb.tobytes())
                except (BrokenPipeError, OSError) as exc:
                    pipe_error = exc
                    break

                frames_written += 1
                if on_progress and (frames_written % 10 == 0 or frames_written == total_frames):
                    pct = round((frames_written / float(total_frames)) * 100.0, 1)
                    on_progress(
                        pct,
                        f"Piped frame {frames_written}/{total_frames} ({scene.scene_id})",
                    )

            # Release per-scene image memory explicitly
            del bg_overscaled
            del char_caches
            gc.collect()

            if pipe_error is not None:
                break
    finally:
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

    if pipe_error is not None or return_code != 0:
        err_msg = "\n".join(stderr_tail) or str(pipe_error) or f"FFmpeg exited {return_code}"
        raise RuntimeError(f"FFmpeg stdin pipe render failed (code {return_code}): {err_msg}")

    return out_mp4_path, frames_written
