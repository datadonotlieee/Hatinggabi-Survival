"""CPU-only TTS synthesis and `int8` Whisper (`tiny.en`) word alignment.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
   Never uses CUDA or float16.
2. Memory safety: Uses lightweight local CPU TTS (`piper-tts` -> `kokoro-onnx`
   -> `espeak-ng` -> deterministic NumPy `sine-mock` fallback). Whisper runs
   strictly with `device="cpu"`, `compute_type="int8"`, `model="tiny.en"` and is
   explicitly released (`gc.collect()`) before the video renderer starts.
3. Local export ONLY: All generated line WAVs stay in the episode's temporary
   `_build/` directory under `./exports/<episode_stem>/`.
"""

from __future__ import annotations

import gc
import importlib
import math
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from src.schema import (
    EpisodeScript,
    SceneAudioPlan,
    SynthesizedLine,
    VIDEO_FPS,
    WordTiming,
)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SAMPLE_RATE = 24000
WHISPER_MODEL_NAME = "tiny.en"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

_SPEAKER_PITCH_HZ: dict[str, float] = {
    "juan": 148.0,
    "maria": 216.0,
    "narrator": 136.0,
}


def _find_piper_model(voices_dir: Path) -> Path | None:
    env_model = os.getenv("HATINGGABI_PIPER_MODEL")
    if env_model and Path(env_model).is_file():
        return Path(env_model)
    if voices_dir.is_dir():
        for candidate in sorted(voices_dir.glob("*.onnx")):
            if "kokoro" not in candidate.name.lower() and candidate.with_suffix(".onnx.json").is_file():
                return candidate
    return None


def _find_kokoro_files(voices_dir: Path) -> tuple[Path, Path] | None:
    env_model = os.getenv("HATINGGABI_KOKORO_MODEL")
    env_voices = os.getenv("HATINGGABI_KOKORO_VOICES")
    if env_model and env_voices and Path(env_model).is_file() and Path(env_voices).is_file():
        return Path(env_model), Path(env_voices)
    if voices_dir.is_dir():
        model = next(iter(sorted(voices_dir.glob("kokoro*.onnx"))), None)
        voices = next(iter(sorted(voices_dir.glob("voices*.bin"))), None)
        if model and voices:
            return model, voices
    return None


def detect_tts_backend(voices_dir: Path | None = None) -> str:
    """Return the first usable CPU-only local TTS backend."""
    if os.getenv("HATINGGABI_FORCE_MOCK_TTS") == "1":
        return "sine-mock"

    vdir = voices_dir or (Path(__file__).resolve().parent.parent / "assets" / "voices")

    # 1. piper-tts
    try:
        importlib.import_module("piper")
        if _find_piper_model(vdir) is not None:
            return "piper-tts"
    except ImportError:
        pass

    # 2. kokoro-onnx
    try:
        importlib.import_module("kokoro_onnx")
        if _find_kokoro_files(vdir) is not None:
            return "kokoro-onnx"
    except ImportError:
        pass

    # 3. espeak-ng / espeak CLI
    if shutil.which("espeak-ng") or shutil.which("espeak"):
        return "espeak-ng"

    # 4. Deterministic NumPy harmonic sine-tone mock (CI / offline fallback)
    return "sine-mock"


def _count_syllables(word: str) -> int:
    clean = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not clean:
        return 1
    groups = re.findall(r"[aeiouy]+", clean)
    return max(1, len(groups))


def _write_wav_mono_int16(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _get_wav_duration_sec(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    return frames / float(rate) if rate > 0 else 0.0


def _proportional_word_timings(text: str, duration_sec: float) -> list[WordTiming]:
    tokens = text.split()
    if not tokens:
        return []
    weights = [max(1, _count_syllables(tok)) for tok in tokens]
    total_w = float(sum(weights))
    cursor = 0.0
    timings: list[WordTiming] = []
    for tok, w in zip(tokens, weights):
        span = duration_sec * (w / total_w)
        timings.append(WordTiming(word=tok, start=round(cursor, 3), end=round(cursor + span, 3)))
        cursor += span
    return timings


def _synthesize_sine_mock(
    text: str,
    speaker: str,
    speed: float,
    out_wav: Path,
) -> tuple[float, list[WordTiming]]:
    """Pure NumPy harmonic syllable-cadence synthesizer with exact word timings."""
    tokens = text.split()
    base_hz = _SPEAKER_PITCH_HZ.get(speaker.lower(), 175.0)
    gap_sec = 0.045 / max(0.6, speed)
    chunks: list[np.ndarray] = []
    timings: list[WordTiming] = []
    cursor_sec = 0.0

    for idx, tok in enumerate(tokens):
        syllables = _count_syllables(tok)
        word_dur = max(0.11, (0.125 * syllables + 0.03) / max(0.6, speed))
        # Add natural micro-pause after punctuation
        extra_pause = 0.14 if tok.endswith((".", "!", "?")) else (0.07 if tok.endswith(",") else 0.0)
        n = max(1, int(word_dur * SAMPLE_RATE))
        t = np.linspace(0.0, word_dur, n, endpoint=False, dtype=np.float32)

        # Gentle pitch contour per word for expressive cadence
        pitch = base_hz * (1.0 + 0.09 * math.sin(idx * 1.15) - 0.04 * (t / max(word_dur, 1e-4)))
        phase = 2.0 * math.pi * np.cumsum(pitch) / SAMPLE_RATE
        wave_sig = (
            np.sin(phase)
            + 0.36 * np.sin(2.0 * phase)
            + 0.14 * np.sin(3.0 * phase)
        ).astype(np.float32)

        # Syllable amplitude modulation + soft ADSR envelope
        mod = 0.65 + 0.35 * np.abs(np.sin(math.pi * syllables * (t / max(word_dur, 1e-4))))
        fade = min(n // 4, int(0.014 * SAMPLE_RATE))
        env = np.ones(n, dtype=np.float32)
        if fade > 0:
            env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

        burst = wave_sig * mod * env
        peak = float(np.max(np.abs(burst))) or 1.0
        # Target ~ -14 dBFS peak-ish comfortable level
        burst = burst * (0.28 / peak)
        chunks.append(burst)

        timings.append(
            WordTiming(word=tok, start=round(cursor_sec, 3), end=round(cursor_sec + word_dur, 3))
        )
        cursor_sec += word_dur

        silence_dur = gap_sec + extra_pause
        if idx < len(tokens) - 1 or extra_pause > 0:
            silence_n = int(silence_dur * SAMPLE_RATE)
            if silence_n > 0:
                chunks.append(np.zeros(silence_n, dtype=np.float32))
                cursor_sec += silence_n / float(SAMPLE_RATE)

    full = np.concatenate(chunks) if chunks else np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
    _write_wav_mono_int16(out_wav, full, SAMPLE_RATE)
    duration = len(full) / float(SAMPLE_RATE)
    return duration, timings


def _synthesize_piper(text: str, speed: float, out_wav: Path, model_path: Path) -> float:
    from piper import PiperVoice  # type: ignore[import-not-found]
    from piper.config import SynthesisConfig  # type: ignore[import-not-found]

    voice = PiperVoice.load(str(model_path))
    syn_cfg = SynthesisConfig(length_scale=1.0 / max(0.6, speed))
    with wave.open(str(out_wav), "wb") as wf:
        voice.synthesize_wav(text, wf, syn_config=syn_cfg)
    return _get_wav_duration_sec(out_wav)


def _synthesize_kokoro(
    text: str,
    speaker: str,
    speed: float,
    out_wav: Path,
    model_path: Path,
    voices_path: Path,
) -> float:
    from kokoro_onnx import Kokoro  # type: ignore[import-not-found]

    kokoro = Kokoro(str(model_path), str(voices_path))
    voice_name = "af_heart" if speaker.lower() in ("maria", "female") else "am_adam"
    samples, sr = kokoro.create(text, voice=voice_name, speed=speed)
    arr = np.asarray(samples, dtype=np.float32)
    _write_wav_mono_int16(out_wav, arr, int(sr))
    return _get_wav_duration_sec(out_wav)


def _synthesize_espeak(text: str, speed: float, out_wav: Path) -> float:
    binary = shutil.which("espeak-ng") or shutil.which("espeak")
    if not binary:
        raise RuntimeError("espeak-ng binary not found on PATH")
    wpm = int(max(100, min(260, round(165 * speed))))
    subprocess.run(
        [binary, "-s", str(wpm), "-w", str(out_wav), text],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=30,
    )
    return _get_wav_duration_sec(out_wav)


def compute_mouth_envelope_30fps(wav_path: Path, fps: int = VIDEO_FPS) -> list[float]:
    """Compute a compact 0.0..1.0 RMS mouth-open envelope sampled at `fps`."""
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_width != 2 or n_frames == 0 or rate <= 0:
        return [0.0]

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    win = max(1, int(round(rate / float(fps))))
    n_slots = max(1, int(math.ceil(len(samples) / float(win))))
    rms_vals = np.zeros(n_slots, dtype=np.float32)
    for i in range(n_slots):
        seg = samples[i * win : (i + 1) * win]
        if seg.size > 0:
            rms_vals[i] = float(np.sqrt(np.mean(seg * seg)))

    peak = float(np.max(rms_vals))
    if peak < 1e-4:
        return [0.0] * n_slots
    norm = np.clip(rms_vals / peak, 0.0, 1.0)
    return [round(float(v), 3) for v in norm]


class WhisperWordAligner:
    """Lazy-loaded `faster-whisper` (`tiny.en`, `cpu`, `int8`) word aligner."""

    def __init__(self) -> None:
        self._model = None
        self._load_failed = False

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        if self._load_failed or os.getenv("HATINGGABI_OFFLINE") == "1":
            return None
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            cpu_threads = min(4, max(1, os.cpu_count() or 2))
            self._model = WhisperModel(
                WHISPER_MODEL_NAME,
                device=WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE_TYPE,
                cpu_threads=cpu_threads,
            )
            return self._model
        except Exception:
            self._load_failed = True
            return None

    def align(
        self,
        wav_path: Path,
        text: str,
        duration_sec: float,
        fallback_words: list[WordTiming],
        run_whisper: bool,
    ) -> tuple[list[WordTiming], str]:
        if not run_whisper:
            return fallback_words, "deterministic-syllable-fallback"

        model = self._ensure_loaded()
        if model is None:
            return fallback_words, "deterministic-syllable-fallback"

        try:
            segments, _ = model.transcribe(
                str(wav_path),
                word_timestamps=True,
                vad_filter=False,
                beam_size=1,
                language="en",
            )
            extracted: list[WordTiming] = []
            for seg in segments:
                for w in (seg.words or []):
                    token = (w.word or "").strip()
                    if token:
                        start = max(0.0, float(w.start))
                        end = max(start + 0.02, min(duration_sec, float(w.end)))
                        extracted.append(WordTiming(word=token, start=round(start, 3), end=round(end, 3)))
            if extracted:
                return extracted, f"faster-whisper-{WHISPER_MODEL_NAME}-{WHISPER_COMPUTE_TYPE}"
        except Exception:
            pass

        return fallback_words, "deterministic-syllable-fallback"

    def close(self) -> None:
        """Explicitly release Whisper int8 weights from RAM before video rendering."""
        self._model = None
        gc.collect()


def build_episode_audio_plan(
    script: EpisodeScript,
    build_dir: Path,
    voices_dir: Path | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> tuple[list[SceneAudioPlan], str]:
    """Synthesize all dialogue lines, align words, build 30fps mouth envelopes."""
    tts_dir = build_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    vdir = voices_dir or (Path(__file__).resolve().parent.parent / "assets" / "voices")
    backend = detect_tts_backend(vdir)

    total_lines = max(1, sum(len(s.dialogue) for s in script.scenes))
    processed_lines = 0
    scene_plans: list[SceneAudioPlan] = []
    timeline_cursor_sec = 0.0

    aligner = WhisperWordAligner()
    try:
        for scene in script.scenes:
            scene_lines: list[SynthesizedLine] = []
            scene_cursor_sec = 0.25 if scene.dialogue else 0.0

            for line_idx, line in enumerate(scene.dialogue):
                out_wav = tts_dir / f"{scene.scene_id}_line_{line_idx:02d}.wav"
                fallback_words: list[WordTiming]
                actual_backend = backend

                try:
                    if backend == "piper-tts":
                        model_path = _find_piper_model(vdir)
                        assert model_path is not None
                        duration = _synthesize_piper(line.text, line.speed, out_wav, model_path)
                        fallback_words = _proportional_word_timings(line.text, duration)
                    elif backend == "kokoro-onnx":
                        pair = _find_kokoro_files(vdir)
                        assert pair is not None
                        duration = _synthesize_kokoro(line.text, line.speaker, line.speed, out_wav, pair[0], pair[1])
                        fallback_words = _proportional_word_timings(line.text, duration)
                    elif backend == "espeak-ng":
                        duration = _synthesize_espeak(line.text, line.speed, out_wav)
                        fallback_words = _proportional_word_timings(line.text, duration)
                    else:
                        duration, fallback_words = _synthesize_sine_mock(line.text, line.speaker, line.speed, out_wav)
                except Exception:
                    actual_backend = "sine-mock"
                    duration, fallback_words = _synthesize_sine_mock(line.text, line.speaker, line.speed, out_wav)

                should_run_whisper = actual_backend != "sine-mock" or os.getenv("HATINGGABI_RUN_WHISPER_ON_MOCK") == "1"
                words, align_backend = aligner.align(
                    wav_path=out_wav,
                    text=line.text,
                    duration_sec=duration,
                    fallback_words=fallback_words,
                    run_whisper=should_run_whisper,
                )
                envelope = compute_mouth_envelope_30fps(out_wav, fps=script.fps)

                scene_lines.append(
                    SynthesizedLine(
                        scene_id=scene.scene_id,
                        line_index=line_idx,
                        speaker=line.speaker,
                        text=line.text,
                        wav_path=str(out_wav),
                        duration_sec=round(duration, 4),
                        start_in_scene_sec=round(scene_cursor_sec, 4),
                        end_in_scene_sec=round(scene_cursor_sec + duration, 4),
                        tts_backend=actual_backend,
                        alignment_backend=align_backend,
                        words=words,
                        mouth_envelope_30fps=envelope,
                    )
                )
                scene_cursor_sec += duration + line.pause_after_sec
                processed_lines += 1
                if on_progress:
                    pct = round((processed_lines / total_lines) * 100.0, 1)
                    on_progress(pct, f"Voiced {processed_lines}/{total_lines} ({actual_backend} / {align_backend})")

            raw_duration = max(scene.min_duration_sec, scene_cursor_sec + 0.15)
            frame_count = max(1, int(math.ceil(raw_duration * script.fps)))
            exact_duration = frame_count / float(script.fps)

            scene_plans.append(
                SceneAudioPlan(
                    scene_id=scene.scene_id,
                    start_sec=round(timeline_cursor_sec, 4),
                    duration_sec=round(exact_duration, 4),
                    frame_count=frame_count,
                    lines=scene_lines,
                )
            )
            timeline_cursor_sec += exact_duration
    finally:
        # Release Whisper int8 memory BEFORE renderer spawns FFmpeg
        aligner.close()

    return scene_plans, backend
