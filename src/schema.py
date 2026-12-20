"""Pydantic v2 schemas for hatinggabi-studio.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
2. Memory safety: Audio plans store compact 30fps normalized mouth envelopes
   (`list[float]`) so the renderer never holds raw audio waveforms or frame
   buffers in RAM while streaming rgb24 frames to FFmpeg stdin pipes.
3. Local export ONLY: `episode_id` and `episode_stem` are strictly constrained
   to safe path characters (`^[a-zA-Z0-9_-]+$`) and exports reside exclusively
   under `./exports/<episode_stem>/`.
"""

from __future__ import annotations

import re
import time
from typing import Literal

from pydantic import BaseModel, Field

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
VIDEO_FPS = 30

EmployeeId = Literal["tala", "boses", "guhit", "timpla", "bantay"]
EmployeeStatus = Literal["idle", "working", "done", "error"]

_SAFE_STEM_RE = re.compile(r"[^a-zA-Z0-9_-]")


def sanitize_episode_stem(raw: str) -> str:
    """Return a filesystem-safe episode stem containing only [a-zA-Z0-9_-]."""
    cleaned = _SAFE_STEM_RE.sub("_", raw.strip()).strip("_")
    return cleaned or "episode"


class WordTiming(BaseModel):
    """Per-word timestamp relative to the start of its dialogue line (seconds)."""

    word: str
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)


class SFXTrigger(BaseModel):
    """One-shot sound effect trigger placed relative to scene start."""

    sfx_id: str = Field(..., pattern=r"^[a-zA-Z0-9_.-]+$")
    offset_sec: float = Field(default=0.0, ge=0.0)
    gain_db: float = Field(default=-6.0, ge=-48.0, le=6.0)


class CharacterPlacement(BaseModel):
    """2D character placement and baseline expression for a scene."""

    char_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    position: Literal["left", "center", "right"] = "center"
    scale: float = Field(default=1.0, ge=0.3, le=2.5)
    expression: Literal["neutral", "scared", "alert"] = "neutral"
    flip_x: bool = False


class DialogueLine(BaseModel):
    """Single spoken line inside a scene."""

    speaker: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=500)
    voice: str = "default"
    speed: float = Field(default=1.0, ge=0.6, le=1.6)
    pause_after_sec: float = Field(default=0.35, ge=0.0, le=5.0)


class CameraMotion(BaseModel):
    """Lightweight CPU crop/pan camera movement over an overscaled background."""

    effect: Literal[
        "static",
        "slow_zoom_in",
        "slow_zoom_out",
        "pan_left",
        "pan_right",
        "handheld_tremor",
    ] = "slow_zoom_in"
    intensity: float = Field(default=0.05, ge=0.0, le=0.2)


class SceneSpec(BaseModel):
    """Definition of one vertical 1080x1920 animated scene."""

    scene_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    background: str = Field(..., pattern=r"^[a-zA-Z0-9_.-]+$")
    ambient_sfx: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.-]+$")
    ambient_gain_db: float = Field(default=-18.0, ge=-48.0, le=0.0)
    camera: CameraMotion = Field(default_factory=CameraMotion)
    characters: list[CharacterPlacement] = Field(default_factory=list)
    dialogue: list[DialogueLine] = Field(default_factory=list)
    sfx_triggers: list[SFXTrigger] = Field(default_factory=list)
    min_duration_sec: float = Field(default=2.0, ge=0.5, le=120.0)
    transition_in: Literal["none", "fade_black"] = "fade_black"


class EpisodeScript(BaseModel):
    """Top-level validated episode script stored in `./episodes/<stem>.json`."""

    episode_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    title: str = Field(..., min_length=1, max_length=120)
    subtitle: str = Field(default="Hatinggabi Survival", max_length=120)
    width: Literal[1080] = VIDEO_WIDTH
    height: Literal[1920] = VIDEO_HEIGHT
    fps: Literal[30] = VIDEO_FPS
    caption_style: Literal["karaoke_bottom", "cinematic_box"] = "karaoke_bottom"
    scenes: list[SceneSpec] = Field(..., min_length=1)


class SynthesizedLine(BaseModel):
    """Audio synthesis and word-alignment result for a single dialogue line."""

    scene_id: str
    line_index: int
    speaker: str
    text: str
    wav_path: str
    duration_sec: float = Field(..., ge=0.0)
    start_in_scene_sec: float = Field(..., ge=0.0)
    end_in_scene_sec: float = Field(..., ge=0.0)
    tts_backend: str
    alignment_backend: str
    words: list[WordTiming] = Field(default_factory=list)
    mouth_envelope_30fps: list[float] = Field(default_factory=list)


class SceneAudioPlan(BaseModel):
    """Timed audio layout for one scene, driving both mixer and frame pipe."""

    scene_id: str
    start_sec: float = Field(..., ge=0.0)
    duration_sec: float = Field(..., gt=0.0)
    frame_count: int = Field(..., ge=1)
    lines: list[SynthesizedLine] = Field(default_factory=list)


class QAReport(BaseModel):
    """Local FFprobe QA inspection report saved to `./exports/<stem>/qa_report.json`."""

    episode_stem: str
    passed: bool
    output_mp4: str
    width: int
    height: int
    fps: float
    video_codec: str
    audio_codec: str
    pixel_format: str
    video_duration_sec: float
    audio_duration_sec: float
    av_sync_drift_sec: float
    file_size_bytes: int
    peak_dbfs: float
    tts_backend_used: str
    whisper_model: str
    render_time_sec: float
    checks: dict[str, bool]
    warnings: list[str] = Field(default_factory=list)
    created_at_utc: str


class EmployeeEvent(BaseModel):
    """Telemetry event emitted by one of the 5 Little Employees over SSE."""

    employee_id: EmployeeId
    name: str
    role: str
    status: EmployeeStatus
    progress: float = Field(default=0.0, ge=0.0, le=100.0)
    message: str
    episode_stem: str | None = None
    timestamp: float = Field(default_factory=time.time)
