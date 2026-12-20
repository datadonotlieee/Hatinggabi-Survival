"""Multi-track audio mixer, fast A/V muxer, and FFprobe QA inspector.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
   Uses `pydub` CPU PCM mixing and FFmpeg `-c:v copy` muxing (no re-encode).
2. Memory safety: Streams AAC encoding in FFmpeg; checks clipping headroom
   before final export.
3. Local export ONLY: Enforces that final MP4 and `qa_report.json` reside
   strictly under `./exports/<episode_stem>/`. Never uploads anywhere.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from pydub import AudioSegment

from src.schema import (
    EpisodeScript,
    QAReport,
    SceneAudioPlan,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
)

MIX_SAMPLE_RATE = 24000
TARGET_DIALOGUE_DBFS = -14.0


def _loop_to_length(seg: AudioSegment, target_ms: int) -> AudioSegment:
    if len(seg) <= 0 or target_ms <= 0:
        return AudioSegment.silent(duration=max(0, target_ms), frame_rate=MIX_SAMPLE_RATE)
    repeats = (target_ms // len(seg)) + 1
    return (seg * repeats)[:target_ms]


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str:
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return round(float(num) / d, 3) if d else 0.0
        except ValueError:
            return 0.0
    try:
        return round(float(rate_str), 3)
    except ValueError:
        return 0.0


def mix_episode_audio(
    script: EpisodeScript,
    scene_plans: list[SceneAudioPlan],
    assets_dir: Path,
    out_wav_path: Path,
) -> tuple[Path, float]:
    """Mix ambience, triggered SFX, and dialogue lines into one master WAV."""
    total_frames = sum(p.frame_count for p in scene_plans)
    total_ms = int(round((total_frames / float(VIDEO_FPS)) * 1000.0))
    sfx_dir = assets_dir / "sfx"

    master = AudioSegment.silent(duration=total_ms, frame_rate=MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2)

    for scene, plan in zip(script.scenes, scene_plans):
        scene_start_ms = int(round(plan.start_sec * 1000.0))
        scene_dur_ms = int(round(plan.duration_sec * 1000.0))

        # 1. Ambient bed (softly ducked by -4 dB whenever dialogue is present)
        if scene.ambient_sfx:
            amb_path = sfx_dir / scene.ambient_sfx
            if amb_path.is_file():
                amb_raw = AudioSegment.from_file(amb_path).set_frame_rate(MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2)
                duck_db = -4.0 if plan.lines else 0.0
                amb_seg = _loop_to_length(amb_raw, scene_dur_ms).apply_gain(scene.ambient_gain_db + duck_db)
                fade_ms = min(120, scene_dur_ms // 4)
                if fade_ms > 0:
                    amb_seg = amb_seg.fade_in(fade_ms).fade_out(fade_ms)
                master = master.overlay(amb_seg, position=scene_start_ms)

        # 2. One-shot SFX triggers
        for trigger in scene.sfx_triggers:
            trig_path = sfx_dir / trigger.sfx_id
            if trig_path.is_file():
                trig_seg = (
                    AudioSegment.from_file(trig_path)
                    .set_frame_rate(MIX_SAMPLE_RATE)
                    .set_channels(1)
                    .set_sample_width(2)
                    .apply_gain(trigger.gain_db)
                )
                pos_ms = scene_start_ms + int(round(trigger.offset_sec * 1000.0))
                if pos_ms < total_ms:
                    master = master.overlay(trig_seg, position=pos_ms)

        # 3. Synthesized dialogue lines normalized to comfortable target level
        for line in plan.lines:
            wav_path = Path(line.wav_path)
            if wav_path.is_file():
                dlg = AudioSegment.from_file(wav_path).set_frame_rate(MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2)
                if dlg.dBFS != float("-inf"):
                    delta = max(-18.0, min(14.0, TARGET_DIALOGUE_DBFS - dlg.dBFS))
                    dlg = dlg.apply_gain(delta)
                pos_ms = scene_start_ms + int(round(line.start_in_scene_sec * 1000.0))
                if pos_ms < total_ms:
                    master = master.overlay(dlg, position=pos_ms)

    # Headroom safety guard against clipping
    peak = master.max_dBFS
    if peak != float("-inf") and peak > -1.0:
        master = master.apply_gain(-1.0 - peak)
        peak = master.max_dBFS

    peak_clean = round(float(peak), 2) if peak != float("-inf") else -96.0
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    master.export(str(out_wav_path), format="wav")
    return out_wav_path, peak_clean


def mux_video_and_audio(silent_mp4: Path, master_wav: Path, final_mp4: Path) -> Path:
    """Fast-mux H.264 video stream (copied) with AAC audio into final MP4."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found on system PATH.")

    final_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-i",
        str(silent_mp4),
        "-i",
        str(master_wav),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-ar",
        "44100",
        "-movflags",
        "+faststart",
        "-shortest",
        str(final_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg A/V mux failed (code {proc.returncode}): {proc.stderr.strip()}")
    return final_mp4


def run_ffprobe_qa(
    episode_stem: str,
    final_mp4: Path,
    exports_root: Path,
    qa_json_path: Path,
    peak_dbfs: float,
    tts_backend_used: str,
    whisper_model: str,
    render_time_sec: float,
) -> QAReport:
    """Validate final local MP4 using ffprobe and persist `qa_report.json`."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("ffprobe executable not found on system PATH.")

    resolved_exports = exports_root.resolve()
    resolved_mp4 = final_mp4.resolve()
    resolved_qa = qa_json_path.resolve()
    confined = resolved_mp4.is_relative_to(resolved_exports) and resolved_qa.is_relative_to(resolved_exports)

    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(resolved_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed (code {proc.returncode}): {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), {})

    width = int(v_stream.get("width", 0))
    height = int(v_stream.get("height", 0))
    fps = _parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate"))
    v_codec = str(v_stream.get("codec_name", ""))
    a_codec = str(a_stream.get("codec_name", ""))
    pix_fmt = str(v_stream.get("pix_fmt", ""))

    fmt_dur = float(fmt.get("duration", 0.0) or 0.0)
    v_dur = float(v_stream.get("duration", fmt_dur) or fmt_dur)
    a_dur = float(a_stream.get("duration", fmt_dur) or fmt_dur)
    drift = round(abs(v_dur - a_dur), 4)
    file_size = int(resolved_mp4.stat().st_size) if resolved_mp4.exists() else 0

    checks = {
        "resolution_1080x1920": (width == VIDEO_WIDTH and height == VIDEO_HEIGHT),
        "fps_30": abs(fps - VIDEO_FPS) <= 0.1,
        "video_codec_h264": v_codec == "h264",
        "audio_codec_aac": a_codec == "aac",
        "pixel_format_yuv420p": pix_fmt == "yuv420p",
        "av_sync_within_0_15s": drift <= 0.15,
        "no_audio_clipping": peak_dbfs <= -0.1,
        "local_export_confined": confined,
    }

    warnings: list[str] = []
    if tts_backend_used == "sine-mock":
        warnings.append(
            "Rendered with built-in sine-mock TTS fallback. Install piper-tts or kokoro-onnx + voice model for natural speech."
        )

    report = QAReport(
        episode_stem=episode_stem,
        passed=all(checks.values()),
        output_mp4=str(resolved_mp4),
        width=width,
        height=height,
        fps=fps,
        video_codec=v_codec,
        audio_codec=a_codec,
        pixel_format=pix_fmt,
        video_duration_sec=round(v_dur, 3),
        audio_duration_sec=round(a_dur, 3),
        av_sync_drift_sec=drift,
        file_size_bytes=file_size,
        peak_dbfs=peak_dbfs,
        tts_backend_used=tts_backend_used,
        whisper_model=whisper_model,
        render_time_sec=round(render_time_sec, 2),
        checks=checks,
        warnings=warnings,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )

    resolved_qa.parent.mkdir(parents=True, exist_ok=True)
    resolved_qa.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return report
