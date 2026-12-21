"""Pydantic v2 schemas for hatinggabi-studio v0.2 (Unlimited Series Horror Factory).

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
2. Memory safety: Audio plans store compact 30fps normalized mouth envelopes
   (`list[float]`) and scene hash signatures so rendering & mixing run in
   constant O(1) RAM for unlimited episode lengths and overnight batches.
3. Local export ONLY: `episode_id`, `episode_stem`, and asset paths are
   strictly confined (`^[a-zA-Z0-9_-]+$` / `is_relative_to`) under local folders.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Literal

from pydantic import BaseModel, Field

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
VIDEO_FPS = 30

# 9:16 Safe-Zone boundaries (avoids Shorts/TikTok right buttons & bottom metadata)
SAFE_ZONE_LEFT = 52
SAFE_ZONE_RIGHT = 925
SAFE_ZONE_TOP = 140
SAFE_ZONE_BOTTOM = 1710

EmployeeId = Literal[
    "director",
    "asset_artist",
    "sound_booth",
    "animator",
    "horror_mixer",
    "qa_inspector",
]
EmployeeStatus = Literal["idle", "working", "done", "error"]
DeliveryStyle = Literal["baritone", "urgent", "whisper"]
ExpressionType = Literal["neutral", "dread", "wide_panic", "whisper_tense", "scared", "alert"]
EyeTarget = Literal["look_camera", "look_up_roof", "look_left", "look_right"]
PropType = Literal["none", "lantern", "lantern_off", "flashlight", "salt_pouch", "warning_hand"]
CharAction = Literal[
    "idle_breathe",
    "walk_in_left",
    "walk_in_right",
    "walk_forward",
    "step_back_recoil",
    "crouch_hide",
    "sweep_flashlight",
    "turn_look",
    "point_warn",
    "sprint",
    "stalk_closer",
    "drop_lunge",
]
CharFacing = Literal[
    "front",
    "three_quarter_left",
    "three_quarter_right",
    "back_three_quarter",
]
AnimatedPropKind = Literal[
    "none",
    "swinging_lamp",
    "twitching_blanket_hand",
    "mirror_shadow_pass",
    "dripping_glass",
]
ShotType = Literal[
    "establishing_wide",
    "medium_action",
    "closeup_emotion",
    "insert_detail",
    "pov_dread",
    "over_shoulder",
    "low_angle_reveal",
    "high_angle_stalk",
    "ab_cliffhanger",
]
FocusMode = Literal["deep", "rack_focus_in", "shallow_closeup", "vignette_pulse"]


def prompt_art_filename(prompt: str) -> str:
    """Deterministic SHA-256 cached filename for a graphic-novel art prompt."""
    digest = hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()[:16]
    return f"art_{digest}.png"


def prompt_cutout_filename(prompt: str) -> str:
    """Deterministic SHA-256 cached filename for a 2D chroma-cutout sprite."""
    digest = hashlib.sha256(f"cutout:{prompt.strip()}".encode("utf-8")).hexdigest()[:16]
    return f"cutout_{digest}.png"

_SAFE_STEM_RE = re.compile(r"[^a-zA-Z0-9_-]")


def sanitize_episode_stem(raw: str) -> str:
    """Return a filesystem-safe episode stem containing only [a-zA-Z0-9_-]."""
    cleaned = _SAFE_STEM_RE.sub("_", raw.strip()).strip("_")
    return cleaned or "episode"


def parse_mmss(value: str) -> int:
    """Convert `MM:SS` countdown string into total integer seconds."""
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected MM:SS timer format, got '{value}'")
    mins, secs = int(parts[0]), int(parts[1])
    if mins < 0 or secs < 0 or secs >= 60:
        raise ValueError(f"Invalid MM:SS values in '{value}'")
    return mins * 60 + secs


def format_mmss(total_sec: float) -> str:
    """Format seconds (>= 0) as zero-padded `MM:SS`."""
    clamped = max(0, int(total_sec))
    return f"{clamped // 60:02d}:{clamped % 60:02d}"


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


EasingType = Literal["smooth", "linear", "ease_in", "ease_out", "overshoot", "pendulum"]


class KeyframePoint(BaseModel):
    """Normalized keyframe node authored by the LLM Animator (or compiler)."""

    t: float = Field(default=0.0, ge=0.0, le=1.0)
    x: float = Field(default=0.5, ge=-0.4, le=1.4)
    y: float = Field(default=0.80, ge=-0.3, le=1.3)
    scale: float = Field(default=1.0, ge=0.15, le=3.0)
    rot_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    pose: str = Field(default="auto", max_length=32)


class ActorOutfitSpec(BaseModel):
    """LLM-customizable survivor clothing, headwear & held item."""

    top_color: str = Field(default="", max_length=16)
    accent_color: str = Field(default="", max_length=16)
    headwear: Literal["none", "guard_cap", "hood", "bandana", "salakot", "nurse_cap"] = "none"
    hand_item: str = Field(default="", max_length=32)


class CreatureAnatomySpec(BaseModel):
    """Parametric folklore creature builder for ANY new monster prompted in a story."""

    archetype: Literal[
        "auto",
        "quadruped_crawler",
        "headless_humanoid",
        "floating_spirit_orb",
        "winged_predator",
        "towering_brute",
        "crawling_imp",
    ] = "auto"
    body_color: str = Field(default="#8E96A4", max_length=16)
    eye_color: str = Field(default="#FF3B30", max_length=16)
    has_horns: bool = False
    has_fangs: bool = True


class VectorShapeSpec(BaseModel):
    """Declarative 2D vector shape primitive (0..100 local coordinate space)."""

    kind: Literal["rect", "round_rect", "ellipse", "polygon", "line", "wheel", "glow", "label"] = "round_rect"
    box: list[float] = Field(default_factory=list)
    points: list[list[float]] = Field(default_factory=list)
    fill: str = Field(default="#3A4454", max_length=16)
    outline: str = Field(default="#080A10", max_length=16)
    outline_w: int = Field(default=6, ge=0, le=14)
    alpha: int = Field(default=255, ge=0, le=255)
    text: str = Field(default="", max_length=32)
    spin_rpm: float = Field(default=0.0, ge=-360.0, le=360.0)
    swing_deg: float = Field(default=0.0, ge=-90.0, le=90.0)


class DynamicPropLayer(BaseModel):
    """Universal LLM-authored moving 2D prop / vehicle / FX layer with keyframe curves."""

    prop_id: str = Field(default="prop_01", max_length=48)
    layer: Literal["behind_actors", "in_front_actors"] = "behind_actors"
    width_px: int = Field(default=320, ge=48, le=1080)
    height_px: int = Field(default=320, ge=48, le=1400)
    sprite_prompt: str = Field(default="", max_length=400)
    shapes: list[VectorShapeSpec] = Field(default_factory=list)
    keyframes: list[KeyframePoint] = Field(default_factory=list)
    easing: EasingType = "smooth"
    light_cone_deg: float | None = Field(default=None, ge=-180.0, le=180.0)


class CharacterPlacement(BaseModel):
    """2D character placement, layered props, eye-tracking, locomotion, keyframes & outfits."""

    char_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    position: Literal["left", "center", "right"] = "center"
    scale: float = Field(default=1.0, ge=0.3, le=2.5)
    expression: ExpressionType = "neutral"
    eye_target: EyeTarget = "look_camera"
    prop: PropType = "none"
    action: CharAction = "idle_breathe"
    facing: CharFacing = "three_quarter_right"
    end_position: Literal["left", "center", "right"] | None = None
    end_scale: float | None = Field(default=None, ge=0.25, le=2.8)
    keyframes: list[KeyframePoint] = Field(default_factory=list)
    easing: EasingType = "smooth"
    outfit: ActorOutfitSpec | None = None
    creature: CreatureAnatomySpec | None = None
    flip_x: bool = False


class SplitScreenSpec(BaseModel):
    """Frozen Panel A / Active Panel B split-screen layout for choice payoffs."""

    enabled: bool = False
    layout: Literal["top_bottom", "left_right", "side_by_side_recap"] = "top_bottom"
    panel_a_background: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_.-]+$")
    panel_a_char_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]+$")
    panel_a_label: str = Field(default="CHOICE A — FROZEN", max_length=48)
    panel_b_label: str = Field(default="ACTIVE — YOUR PATH", max_length=48)


class ImpactShake(BaseModel):
    """Camera impact recoil shake synced to an SFX hit."""

    offset_sec: float = Field(default=0.0, ge=0.0)
    intensity: float = Field(default=0.14, ge=0.0, le=0.5)
    decay_sec: float = Field(default=0.38, ge=0.05, le=2.0)


class VisualEvent(BaseModel):
    """Triggerable animated storytelling event inside a beat."""

    kind: Literal["lantern_kill", "flashlight_sweep", "tin_tear_open", "recap_badge_a", "recap_badge_b"]
    trigger_sec: float = Field(default=0.0, ge=0.0)
    duration_sec: float = Field(default=1.5, ge=0.1, le=30.0)
    label: str = Field(default="", max_length=64)


class EndingChoiceSpec(BaseModel):
    """Mandatory stacked vertical A/B cliffhanger split-screen spec."""

    enabled: bool = False
    option_a_label: str = Field(default="[A] SALT THE GAP", max_length=64)
    option_b_label: str = Field(default="[B] SPRINT INTO THE DARK", max_length=64)
    cta_text: str = Field(default="COMMENT A OR B", max_length=36)
    option_a_trigger_word: str = Field(default="salt", max_length=32)
    option_b_trigger_word: str = Field(default="sprint", max_length=32)
    sting_tail_sec: float = Field(default=1.20, ge=0.85, le=3.0)
    panel_a_prompt: str = Field(default="", max_length=600)
    panel_b_prompt: str = Field(default="", max_length=600)


class LightingFX(BaseModel):
    """Lightweight NumPy horror lighting, fog, flashlight beam, and 2.5D impact VFX."""

    fog_density: float = Field(default=0.22, ge=0.0, le=0.8)
    flashlight_sweep: bool = False
    darkness_level: float = Field(default=0.26, ge=0.0, le=0.85)
    impact_flash_at_sec: float | None = Field(default=None, ge=0.0)


class DialogueLine(BaseModel):
    """Single spoken line inside a scene with horror delivery & semantic caption emphasis."""

    speaker: str = Field(..., min_length=1, max_length=64)
    text: str = Field(..., min_length=1, max_length=500)
    delivery: DeliveryStyle = "baritone"
    is_narrator: bool | None = None
    whisper_silence_cut: bool = False
    red_keywords: list[str] = Field(default_factory=list)
    cyan_keywords: list[str] = Field(default_factory=list)
    amber_keywords: list[str] = Field(default_factory=list)
    voice: str = "default"
    speed: float = Field(default=1.0, ge=0.6, le=1.6)
    pause_after_sec: float = Field(default=0.30, ge=0.0, le=5.0)


class CameraMotion(BaseModel):
    """Sub-pixel floating-point virtual 2D camera motion over 3 parallax planes."""

    effect: Literal[
        "static",
        "slow_push_in",
        "slow_zoom_in",
        "slow_pull_out",
        "slow_zoom_out",
        "crash_zoom",
        "pan_left",
        "pan_right",
        "pan_tilt_up",
        "dutch_tilt",
        "handheld_tremor",
        "jumpscare_lunge",
        "dolly_zoom_vertigo",
        "orbit_drift",
    ] = "slow_push_in"
    intensity: float = Field(default=0.08, ge=0.0, le=0.35)
    dutch_deg: float = Field(default=0.0, ge=-15.0, le=15.0)


class SceneSpec(BaseModel):
    """Definition of one vertical 1080x1920 animated horror scene/shot."""

    scene_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    background: str = Field(..., pattern=r"^[a-zA-Z0-9_.-]+$")
    shot_type: ShotType = "medium_action"
    focus_mode: FocusMode = "deep"
    animated_prop: AnimatedPropKind = "none"
    image_prompt: str = Field(default="", max_length=800)
    action_prompt: str = Field(default="", max_length=800)
    dawn_timer_start: str | None = Field(default=None, pattern=r"^\d{2}:\d{2}$")
    video_override: str | None = Field(default=None, max_length=240)
    ambient_sfx: str | None = Field(default="rain_ambience.wav", pattern=r"^[a-zA-Z0-9_.-]+$")
    ambient_gain_db: float = Field(default=-20.0, ge=-48.0, le=0.0)
    drone_sfx: str | None = Field(default="horror_drone_low.wav", pattern=r"^[a-zA-Z0-9_.-]+$")
    drone_gain_db: float = Field(default=-20.0, ge=-48.0, le=-6.0)
    riser_swell: bool = False
    camera: CameraMotion = Field(default_factory=CameraMotion)
    impact_shakes: list[ImpactShake] = Field(default_factory=list)
    visual_events: list[VisualEvent] = Field(default_factory=list)
    ending_choice: EndingChoiceSpec = Field(default_factory=EndingChoiceSpec)
    lighting: LightingFX = Field(default_factory=LightingFX)
    split_screen: SplitScreenSpec = Field(default_factory=SplitScreenSpec)
    characters: list[CharacterPlacement] = Field(default_factory=list)
    dynamic_props: list[DynamicPropLayer] = Field(default_factory=list)
    dialogue: list[DialogueLine] = Field(default_factory=list)
    sfx_triggers: list[SFXTrigger] = Field(default_factory=list)
    min_duration_sec: float = Field(default=1.6, ge=0.5, le=300.0)
    transition_in: Literal["none", "fade_black", "glitch_cut", "whip_pan", "zoom_through"] = "whip_pan"


class EpisodeScript(BaseModel):
    """Top-level validated episode script stored in `./episodes/<stem>.json`."""

    episode_id: str = Field(..., pattern=r"^[a-zA-Z0-9_-]+$")
    title: str = Field(..., min_length=1, max_length=120)
    subtitle: str = Field(default="Hatinggabi Survival", max_length=120)
    night_number: int = Field(default=5, ge=1, le=999)
    dawn_countdown_start: str = Field(default="02:30", pattern=r"^\d{2}:\d{2}$")
    continues_from_choice: Literal["A", "B"] | None = None
    max_word_cap: int = Field(default=190, ge=20, le=5000)
    tts_engine: Literal["auto", "kokoro", "edge", "aura", "sine-mock"] = "auto"
    width: Literal[1080] = VIDEO_WIDTH
    height: Literal[1920] = VIDEO_HEIGHT
    fps: Literal[30] = VIDEO_FPS
    caption_style: Literal["horror_3color", "karaoke_bottom", "cinematic_box"] = "horror_3color"
    scenes: list[SceneSpec] = Field(..., min_length=1)


class SynthesizedLine(BaseModel):
    """Audio synthesis and word-alignment result for a single dialogue line."""

    scene_id: str
    line_index: int
    speaker: str
    text: str
    delivery: DeliveryStyle = "baritone"
    is_narrator: bool = False
    whisper_silence_cut: bool = False
    red_keywords: list[str] = Field(default_factory=list)
    cyan_keywords: list[str] = Field(default_factory=list)
    amber_keywords: list[str] = Field(default_factory=list)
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
    global_start_frame: int = Field(default=0, ge=0)
    duration_sec: float = Field(..., gt=0.0)
    frame_count: int = Field(..., ge=1)
    dawn_start_sec: float = Field(default=150.0, ge=0.0)
    lines: list[SynthesizedLine] = Field(default_factory=list)


class BoundingBoxRecord(BaseModel):
    """Exact rendered pixel bounds for deterministic HUD/Safe-Zone QA."""

    name: str
    x1: int
    y1: int
    x2: int
    y2: int


class CaptionChunkRecord(BaseModel):
    """Telemetry record for one rendered caption chunk (orphan/line-count QA)."""

    scene_id: str
    words: list[str]
    lines: list[list[str]]
    line_count: int
    has_orphan: bool = False


class SceneRenderTelemetry(BaseModel):
    """Per-scene deterministic render telemetry feeding Gate 2 QA."""

    scene_id: str
    duration_sec: float
    camera_effect: str
    static_hold_sec: float
    frame_timers: list[int] = Field(default_factory=list)
    hud_boxes: list[BoundingBoxRecord] = Field(default_factory=list)
    caption_chunks: list[CaptionChunkRecord] = Field(default_factory=list)
    rendered_ab_split: bool = False


class PreFlightReport(BaseModel):
    """Gate 1 pre-render QA report produced by the Director."""

    passed: bool
    total_words: int
    estimated_duration_sec: float
    checks: dict[str, bool]
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class QAReport(BaseModel):
    """Combined Gate 1 + Gate 2 QA report saved to `./exports/<stem>/qa_report.json`."""

    episode_stem: str
    passed: bool
    output_mp4: str
    contact_sheet_path: str = ""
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
    integrated_lufs: float = -14.0
    true_peak_dbtp: float = -1.2
    black_frames_detected: int = 0
    unexpected_freezes_detected: int = 0
    whisper_silence_cuts_verified: bool = True
    safe_zone_clean: bool = True
    timer_monotonic_1to1: bool = True
    max_static_shot_sec: float = 0.0
    caption_orphan_free: bool = True
    ending_ab_split_verified: bool = True
    ending_audio_tail_sec: float = 0.0
    cached_scenes_reused: int = 0
    total_scenes: int = 0
    gdrive_synced: bool = False
    gdrive_url: str = ""
    gdrive_status: str = ""
    ai_art_requested: int = 0
    ai_art_ready: int = 0
    ai_art_status: str = ""
    tts_backend_used: str
    alignment_backend_used: str = ""
    render_time_sec: float
    preflight: PreFlightReport | None = None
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


class StoryboardSubmission(BaseModel):
    """Plain-text storyboard submitted directly by the user — zero JSON needed!"""

    title: str = Field(default="", max_length=120)
    episode_id: str | None = Field(default=None, max_length=80)
    night_number: int = Field(default=6, ge=1, le=999)
    continues_from_choice: Literal["A", "B"] | None = None
    dawn_countdown_start: str = Field(default="02:30", pattern=r"^\d{2}:\d{2}$")
    tts_engine: Literal["auto", "kokoro", "edge", "aura", "sine-mock"] = "auto"
    storyboard_text: str = Field(..., min_length=8, max_length=8000)


class GDriveSettings(BaseModel):
    """Optional post-render Google Drive backup settings (no social auto-upload)."""

    enabled: bool = False
    mode: Literal["folder", "oauth_api"] = "oauth_api"
    local_sync_folder: str = ""
    drive_folder_id: str = ""


class AISettings(BaseModel):
    """Optional free-tier AI graphic-novel art & LLM cinematographer config."""

    art_mode: Literal["auto_free_ai", "offline_noir"] = "auto_free_ai"
    llm_provider: Literal["auto", "gemini", "groq", "cloudflare", "offline"] = "auto"
    image_provider: Literal["auto", "cloudflare", "huggingface", "aihorde", "offline"] = "auto"
    gemini_api_key: str = ""
    groq_api_key: str = ""
    hf_token: str = ""
    cf_account_id: str = ""
    cf_api_token: str = ""
    aihorde_api_key: str = "0000000000"
    aihorde_max_wait_sec: int = Field(default=38, ge=10, le=180)


_AB_AUTO_RE = re.compile(
    r"(?i)\bnow(?:\s+you)?\s+decide\s*:\s*([^,.;!?]+?)\s*,?\s+or\s+([^.!?]+)"
)
_TRIGGER_SKIP = {
    "the", "a", "an", "and", "or", "for", "into", "your", "out", "inside",
    "to", "in", "on", "at", "back", "down", "up", "now", "with", "from",
}


def _first_trigger_word(phrase: str, fallback: str) -> str:
    for raw in phrase.split():
        clean = re.sub(r"[^a-zA-Z]", "", raw).lower()
        if len(clean) >= 3 and clean not in _TRIGGER_SKIP:
            return clean
    return fallback


def _smart_choice_badge(prefix: str, phrase: str, max_chars: int = 44) -> str:
    up = re.sub(r"\s+", " ", phrase.strip()).upper()
    if len(up) <= max_chars:
        return f"{prefix} {up}"
    words = up.split()
    acc: list[str] = []
    for w in words:
        cand = " ".join(acc + [w])
        if len(cand) > max_chars and acc:
            break
        acc.append(w)
    return f"{prefix} {' '.join(acc)}"


def resolve_ending_choice(scene: SceneSpec, is_last_scene: bool) -> EndingChoiceSpec:
    """Return explicit ending_choice or auto-detect A/B dilemma on the final scene."""
    if scene.ending_choice.enabled:
        return scene.ending_choice
    if is_last_scene and scene.dialogue:
        text = scene.dialogue[-1].text
        m = _AB_AUTO_RE.search(text)
        if m:
            opt_a = m.group(1).strip()
            opt_b = m.group(2).strip()
            return EndingChoiceSpec(
                enabled=True,
                option_a_label=_smart_choice_badge("[A]", opt_a, max_chars=44),
                option_b_label=_smart_choice_badge("[B]", opt_b, max_chars=44),
                cta_text="COMMENT A OR B",
                option_a_trigger_word=_first_trigger_word(opt_a, "salt"),
                option_b_trigger_word=_first_trigger_word(opt_b, "sprint"),
                sting_tail_sec=1.20,
            )
    return scene.ending_choice
