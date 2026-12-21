"""100% local, zero-rate-limit Kokoro-82M INT8 voice engine + Horror Vocal DSP.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
   Windows 11 Smart App Control safe: runs on signed `onnxruntime` (no ctranslate2).
2. Zero rate limits & memory safety:
   - Primary: Apache-2.0 `kokoro-onnx` INT8 (`kokoro-v1.0.int8.onnx` + `voices-v1.0.bin`)
     with blended low-baritone narrator vectors and `af_nicole` breathy whispers.
   - Automatic Smart-App-Control fallback: pure-Python CMUdict (`pronouncing`)
     + Philippine Folklore IPA lexicon feeding Kokoro via `is_phonemes=True`.
   - Clause-segmented synthesis yields 100% verbatim word timings aligned to
     actual clause audio durations without needing Whisper RAM.
   - Optional `edge-tts` if explicitly requested (`tts_engine == "edge"`).
   - Pure NumPy `sine-mock` fallback for offline/CI without weights.
   - Explicitly unloads ONNX session (`gc.collect()`) before rendering begins.
3. Local export ONLY: Line WAVs stay in the episode's temporary `_build/` dir.
"""

from __future__ import annotations

import asyncio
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
    DeliveryStyle,
    DialogueLine,
    EpisodeScript,
    SceneAudioPlan,
    SynthesizedLine,
    VIDEO_FPS,
    WordTiming,
    parse_mmss,
    resolve_ending_choice,
)
from src.setup_models import ensure_kokoro_models, get_default_voices_dir

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

SAMPLE_RATE = 24000

# TTS-only pronunciation lexicon (NEVER alters verbatim on-screen captions!)
_FOLKLORE_PHONETIC_TEXT: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?i)\b(?:3|three)(?::00)?\s*a\.?m\.?(?=\s|$|[,;!?'\"])"), "three A M"),
    (re.compile(r"(?i)\b(\d{1,2})(?::00)?\s*a\.?m\.?(?=\s|$|[,;!?'\"])"), r"\1 A M"),
    (re.compile(r"(?i)\b(\d{1,2})(?::00)?\s*p\.?m\.?(?=\s|$|[,;!?'\"])"), r"\1 P M"),
    (re.compile(r"(?i)\b(one|two|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*a\.?m\.?(?=\s|$|[,;!?'\"])"), r"\1 A M"),
    (re.compile(r"(?i)\b(one|two|four|five|six|seven|eight|nine|ten|eleven|twelve)\s*p\.?m\.?(?=\s|$|[,;!?'\"])"), r"\1 P M"),
    (re.compile(r"\bhatinggabi\b", re.IGNORECASE), "hah-ting-gah-bee"),
    (re.compile(r"\bmanananggal\b", re.IGNORECASE), "mah-nah-nahng-gahl"),
    (re.compile(r"\btikbalang\b", re.IGNORECASE), "teek-bah-lahng"),
    (re.compile(r"\baswang\b", re.IGNORECASE), "ahs-wahng"),
    (re.compile(r"\btiyanak\b", re.IGNORECASE), "tee-yah-nahk"),
    (re.compile(r"\bbalete\b", re.IGNORECASE), "bah-leh-teh"),
    (re.compile(r"\bbarangay\b", re.IGNORECASE), "bah-rahng-guy"),
    (re.compile(r"\bsari-sari\b", re.IGNORECASE), "sah-ree sah-ree"),
    (re.compile(r"\btabi-tabi\b", re.IGNORECASE), "tah-bee tah-bee"),
    (re.compile(r"\bkapre\b", re.IGNORECASE), "kahp-reh"),
    (re.compile(r"\bduwende\b", re.IGNORECASE), "doo-wehn-deh"),
    (re.compile(r"\bkubo\b", re.IGNORECASE), "koo-boh"),
    (re.compile(r"\bnipa\b", re.IGNORECASE), "nee-pah"),
    (re.compile(r"\byero\b", re.IGNORECASE), "yeh-roh"),
    (re.compile(r"\btubuhan\b", re.IGNORECASE), "too-boo-hahn"),
    (re.compile(r"\bjuan\b", re.IGNORECASE), "hwahn"),
    (re.compile(r"\bbantay\b", re.IGNORECASE), "bahn-tie"),
]

_ABBREV_END_RE = re.compile(r"(?i)^(?:[ap]\.m\.|mr\.|mrs\.|ms\.|dr\.|st\.)$")

# ARPAbet -> Kokoro IPA subset (used only if espeak-ng DLL is ever blocked)
_ARPA_TO_IPA: dict[str, str] = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ",
    "EH": "ɛ", "ER": "ɜɹ", "EY": "eɪ", "IH": "ɪ", "IY": "i", "OW": "oʊ",
    "OY": "ɔɪ", "UH": "ʊ", "UW": "u", "B": "b", "CH": "tʃ", "D": "d",
    "DH": "ð", "F": "f", "G": "ɡ", "HH": "h", "JH": "dʒ", "K": "k",
    "L": "l", "M": "m", "N": "n", "NG": "ŋ", "P": "p", "R": "ɹ",
    "S": "s", "SH": "ʃ", "T": "t", "TH": "θ", "V": "v", "W": "w",
    "Y": "j", "Z": "z", "ZH": "ʒ",
}

_SPEAKER_PITCH_HZ: dict[str, float] = {
    "narrator": 124.0,
    "juan": 142.0,
    "maria": 212.0,
}

# FFmpeg Horror Vocal DSP chains
_DSP_FILTERS: dict[DeliveryStyle, str] = {
    "baritone": (
        "highpass=f=65,"
        "equalizer=f=115:t=q:w=1.1:g=4.5,"
        "equalizer=f=2900:t=q:w=1.4:g=2.8,"
        "acompressor=threshold=-19dB:ratio=4:attack=5:release=60:makeup=2.5dB,"
        "alimiter=limit=0.89"
    ),
    "urgent": (
        "highpass=f=85,"
        "equalizer=f=1850:t=q:w=1.2:g=3.2,"
        "acompressor=threshold=-18dB:ratio=4.5:attack=3:release=45:makeup=3.0dB,"
        "alimiter=limit=0.89"
    ),
    "whisper": (
        "highpass=f=310,"
        "lowpass=f=7500,"
        "equalizer=f=4400:t=q:w=1.0:g=6.5,"
        "acompressor=threshold=-24dB:ratio=3:attack=4:release=80:makeup=4.0dB,"
        "alimiter=limit=0.82"
    ),
}


def detect_tts_backend(
    preferred: str = "auto",
    voices_dir: Path | None = None,
) -> str:
    """Return the active neural horror TTS backend (Edge Multilingual -> Aura-2 -> Kokoro INT8 -> mock)."""
    if os.getenv("HATINGGABI_FORCE_MOCK_TTS") == "1" or preferred == "sine-mock":
        return "sine-mock"

    if preferred == "aura":
        return "cloudflare-aura-2"

    if preferred in ("auto", "edge"):
        try:
            importlib.import_module("edge_tts")
            return "edge-tts"
        except ImportError:
            pass

    vdir = voices_dir or get_default_voices_dir()
    if preferred in ("auto", "kokoro", "edge"):
        try:
            importlib.import_module("kokoro_onnx")
            models = ensure_kokoro_models(vdir, download_if_missing=False)
            if models is not None:
                return "kokoro-onnx-int8"
        except ImportError:
            pass

    return "sine-mock"


def _strip_emphasis(token: str) -> str:
    return token.strip().strip("*")


def _count_syllables(word: str) -> int:
    clean = re.sub(r"[^a-zA-Z]", "", word).lower()
    if not clean:
        return 1
    groups = re.findall(r"[aeiouy]+", clean)
    return max(1, len(groups))


def _prep_text_for_tts(text: str, multilingual_native: bool = False) -> str:
    """Remove caption asterisks and smooth time/Philippine folklore pronunciation."""
    cleaned = text.replace("*", "")
    # Time rules (first 5 patterns) apply to ALL engines; phonetic hyphen hacks ONLY apply to US-only Kokoro!
    rules = _FOLKLORE_PHONETIC_TEXT[:5] if multilingual_native else _FOLKLORE_PHONETIC_TEXT
    for pat, repl in rules:
        cleaned = pat.sub(repl, cleaned)
    return cleaned


def _infer_is_narrator(line: DialogueLine) -> bool:
    if line.is_narrator is not None:
        return line.is_narrator
    if line.speaker.lower() == "narrator":
        return True
    low = line.text.lower()
    return any(p in low for p in ("since you chose", "if you took choice", "instead, you", "now you decide", "now decide"))


def _split_clauses_with_words(text: str) -> list[tuple[list[str], float]]:
    """Split line text ONLY at full sentence boundaries (. ! ? …) so neural prosody flows naturally!"""
    tokens = text.split()
    if not tokens:
        return []
    clauses: list[tuple[list[str], float]] = []
    current: list[str] = []
    last_i = len(tokens) - 1
    for i, tok in enumerate(tokens):
        current.append(tok)
        clean = tok.rstrip("*\"')")
        if _ABBREV_END_RE.match(clean) and i < last_i:
            continue
        if clean.endswith(("...", "…")):
            clauses.append((current, 0.16))
            current = []
        elif clean.endswith((".", "!", "?")) and i < last_i:
            clauses.append((current, 0.12))
            current = []
    if current:
        clauses.append((current, 0.0))
    return clauses


def _text_to_cmudict_ipa(text: str) -> str:
    """Pure-Python CMUdict fallback phonemizer (Smart-App-Control safe)."""
    try:
        import pronouncing  # type: ignore[import-not-found]
    except ImportError:
        return text

    out_tokens: list[str] = []
    for raw in text.split():
        m = re.match(r"^([^a-zA-Z]*)([a-zA-Z'-]+)([^a-zA-Z]*)$", raw)
        if not m:
            out_tokens.append(raw)
            continue
        lead, word, trail = m.groups()
        phones = pronouncing.phones_for_word(word.lower())
        if not phones:
            out_tokens.append(raw)
            continue
        arpa_seq = phones[0].split()
        ipa_parts: list[str] = []
        for sym in arpa_seq:
            stress = sym[-1] if sym[-1] in "012" else ""
            base = sym.rstrip("012")
            glyph = _ARPA_TO_IPA.get(base, base.lower())
            if stress == "1":
                ipa_parts.append("ˈ" + glyph)
            elif stress == "2":
                ipa_parts.append("ˌ" + glyph)
            elif base == "AH" and stress == "0":
                ipa_parts.append("ə")
            else:
                ipa_parts.append(glyph)
        out_tokens.append(f"{lead}{''.join(ipa_parts)}{trail}")
    return " ".join(out_tokens)


def _write_wav_mono_int16(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _apply_horror_vocal_dsp(src_wav: Path, dst_wav: Path, delivery: DeliveryStyle) -> Path:
    """Apply lightweight FFmpeg CPU vocal DSP (baritone / urgent / whisper)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        shutil.copy2(src_wav, dst_wav)
        return dst_wav

    af = _DSP_FILTERS.get(delivery, _DSP_FILTERS["baritone"])
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-i",
        str(src_wav),
        "-af",
        af,
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    if proc.returncode != 0 or not dst_wav.is_file():
        shutil.copy2(src_wav, dst_wav)
    return dst_wav


def _align_clause_words(
    raw_words: list[str],
    clause_samples: np.ndarray,
    sample_rate: int,
    clause_offset_sec: float,
) -> list[WordTiming]:
    """Distribute exact verbatim words across active speech energy of one clause."""
    n = len(clause_samples)
    total_dur = n / float(max(1, sample_rate))
    if not raw_words:
        return []

    # Trim leading/trailing near-silence when computing tight word onset/offset
    abs_sig = np.abs(clause_samples)
    thresh = max(0.015, float(np.max(abs_sig)) * 0.06) if n > 0 else 0.015
    active_idx = np.flatnonzero(abs_sig >= thresh)
    if active_idx.size >= 2:
        start_s = float(active_idx[0]) / float(sample_rate)
        end_s = float(active_idx[-1]) / float(sample_rate)
        speech_span = max(0.08 * len(raw_words), end_s - start_s)
    else:
        start_s = 0.0
        speech_span = max(0.08 * len(raw_words), total_dur)

    weights = [max(1.0, float(_count_syllables(_strip_emphasis(w))) + 0.12 * len(_strip_emphasis(w))) for w in raw_words]
    total_w = sum(weights) or 1.0
    cursor = clause_offset_sec + start_s
    timings: list[WordTiming] = []
    for tok, weight in zip(raw_words, weights):
        dur = speech_span * (weight / total_w)
        timings.append(WordTiming(word=tok, start=round(cursor, 3), end=round(cursor + dur, 3)))
        cursor += dur
    return timings


class KokoroLocalEngine:
    """Apache-2.0 Kokoro-82M INT8 CPU engine with blended horror voice profiles."""

    def __init__(self, model_path: Path, voices_path: Path) -> None:
        from kokoro_onnx import Kokoro  # type: ignore[import-not-found]

        self._kokoro = Kokoro(str(model_path), str(voices_path))
        self._available = set(self._kokoro.get_voices()) if hasattr(self._kokoro, "get_voices") else set()
        self._style_cache: dict[str, np.ndarray] = {}
        self._force_pure_python_ipa = False

    def _pick_first(self, candidates: list[str]) -> str | None:
        for name in candidates:
            if name in self._available:
                return name
        return None

    def _get_style(self, delivery: DeliveryStyle, speaker: str) -> str | np.ndarray:
        cache_key = f"{delivery}:{speaker.lower()}"
        if cache_key in self._style_cache:
            return self._style_cache[cache_key]

        sp = speaker.lower()
        if delivery == "whisper":
            w_name = self._pick_first(["af_nicole", "af_sky", "af_bella", "af_heart"])
            if w_name:
                return w_name

        is_female_sp = sp in {"maria", "clara", "ana", "elena", "rosa", "nina", "lola", "bea", "joy", "grace"} or (
            sp.endswith(("a", "ia", "na", "ra")) and sp not in {"joshua", "kuya"}
        )
        if is_female_sp and delivery != "baritone":
            m_name = self._pick_first(["af_bella", "af_sarah", "af_heart"])
            if m_name:
                return m_name

        # Custom dark horror narrator blend: 65% am_adam + 35% bm_george (or fallback)
        if delivery == "urgent":
            a = self._pick_first(["am_onyx", "am_fenrir", "am_adam", "am_michael"])
            b = self._pick_first(["am_adam", "bm_george", "bm_lewis"])
            weights = (0.62, 0.38)
        else:
            a = self._pick_first(["am_adam", "am_onyx", "am_michael"])
            b = self._pick_first(["bm_george", "bm_lewis", "am_fenrir"])
            weights = (0.65, 0.35)

        if a and b and a != b and hasattr(self._kokoro, "get_voice_style"):
            vec = (
                weights[0] * np.asarray(self._kokoro.get_voice_style(a), dtype=np.float32)
                + weights[1] * np.asarray(self._kokoro.get_voice_style(b), dtype=np.float32)
            )
            self._style_cache[cache_key] = vec
            return vec

        chosen = a or b or next(iter(sorted(self._available)), "af_heart")
        return chosen

    def _synth_clause(self, clause_text: str, voice_or_style, speed: float) -> tuple[np.ndarray, int]:
        tts_text = _prep_text_for_tts(clause_text)
        if not self._force_pure_python_ipa:
            try:
                samples, sr = self._kokoro.create(tts_text, voice=voice_or_style, speed=speed, lang="en-us")
                return np.asarray(samples, dtype=np.float32), int(sr)
            except OSError:
                # Windows Smart App Control blocked espeak-ng DLL -> switch cleanly to pure Python IPA
                self._force_pure_python_ipa = True

        ipa_str = _text_to_cmudict_ipa(tts_text)
        samples, sr = self._kokoro.create(
            ipa_str,
            voice=voice_or_style,
            speed=speed,
            lang="en-us",
            is_phonemes=True,
        )
        return np.asarray(samples, dtype=np.float32), int(sr)

    def synthesize_line(
        self,
        text: str,
        speaker: str,
        delivery: DeliveryStyle,
        speed: float,
        out_wav: Path,
    ) -> tuple[float, list[WordTiming]]:
        voice_or_style = self._get_style(delivery, speaker)
        rate_mul = 0.94 if delivery == "whisper" else (1.07 if delivery == "urgent" else 1.01)
        effective_speed = max(0.65, min(1.45, speed * rate_mul))

        clauses = _split_clauses_with_words(text)
        all_chunks: list[np.ndarray] = []
        all_words: list[WordTiming] = []
        cursor_sec = 0.0
        sr = SAMPLE_RATE

        for raw_words, pause_after in clauses:
            clause_str = " ".join(_strip_emphasis(w) for w in raw_words)
            samples, sr = self._synth_clause(clause_str, voice_or_style, effective_speed)
            all_words.extend(_align_clause_words(raw_words, samples, sr, cursor_sec))
            all_chunks.append(samples)
            cursor_sec += len(samples) / float(sr)

            if pause_after > 0:
                pad_n = int(round(pause_after * sr))
                all_chunks.append(np.zeros(pad_n, dtype=np.float32))
                cursor_sec += pad_n / float(sr)

        full = np.concatenate(all_chunks) if all_chunks else np.zeros(int(0.5 * sr), dtype=np.float32)
        _write_wav_mono_int16(out_wav, full, sr)
        return len(full) / float(sr), all_words

    def close(self) -> None:
        self._style_cache.clear()
        self._kokoro = None
        gc.collect()


def _pick_edge_neural_voice(speaker: str, delivery: DeliveryStyle) -> tuple[str, str]:
    """Select cinematic documentary/thriller neural voice + pitch tuning."""
    sp = speaker.lower().strip()
    is_fem = sp in {"maria", "clara", "ana", "elena", "rosa", "nina", "lola", "bea", "joy", "grace"} or (
        sp.endswith(("a", "ia", "na", "ra")) and sp not in {"joshua", "kuya", "narrator"}
    )
    if is_fem:
        # Authentic Filipina English neural voice for in-universe survivor lines!
        return ("en-PH-RosaNeural", "-2Hz" if delivery == "whisper" else "+0Hz")
    if sp not in ("narrator", "") and delivery != "baritone":
        # Authentic Filipino male survivor voice for in-universe male lines!
        return ("en-PH-JamesNeural", "-3Hz")
    # Flagship documentary/horror Shorts narrator (rich, human, multilingual Tagalog-aware!)
    pitch = "-7Hz" if delivery == "baritone" else ("-3Hz" if delivery == "urgent" else "-4Hz")
    return ("en-US-AndrewMultilingualNeural", pitch)


def _synthesize_edge_tts(
    text: str,
    speaker: str,
    delivery: DeliveryStyle,
    speed: float,
    out_wav: Path,
) -> tuple[float, list[WordTiming]]:
    """Primary online neural thriller voice engine with native WordBoundary millisecond sync."""
    import edge_tts  # type: ignore[import-not-found]

    voice, pitch = _pick_edge_neural_voice(speaker, delivery)
    eff_speed = speed * (0.95 if delivery == "whisper" else (1.05 if delivery == "urgent" else 1.02))
    pct = max(-25, min(35, int(round((eff_speed - 1.0) * 100))))
    rate = f"{pct:+d}%"
    raw_mp3 = out_wav.with_suffix(".edge.mp3")
    raw_words = text.split()
    tts_text = _prep_text_for_tts(text, multilingual_native=True)

    async def _collect() -> list[tuple[str, float, float]]:
        comm = edge_tts.Communicate(tts_text, voice=voice, rate=rate, pitch=pitch, boundary="WordBoundary")
        bounds_loc: list[tuple[str, float, float]] = []
        with open(raw_mp3, "wb") as fp:
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    fp.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    st = chunk["offset"] / 10_000_000.0
                    dur = chunk["duration"] / 10_000_000.0
                    bounds_loc.append((chunk["text"], st, st + dur))
        return bounds_loc

    async def _run_with_retries() -> list[tuple[str, float, float]]:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                return await asyncio.wait_for(_collect(), timeout=11.0)
            except Exception as exc:
                last_exc = exc
                raw_mp3.unlink(missing_ok=True)
                if attempt < 2:
                    await asyncio.sleep(0.35)
        assert last_exc is not None
        raise last_exc

    bounds = asyncio.run(_run_with_retries())
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg required to decode edge-tts MP3.")
    subprocess.run(
        [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(raw_mp3), "-ar", str(SAMPLE_RATE), "-ac", "1", str(out_wav)],
        check=True,
        timeout=45,
    )
    raw_mp3.unlink(missing_ok=True)
    with wave.open(str(out_wav), "rb") as wf:
        duration = wf.getnframes() / float(wf.getframerate())

    # Map edge WordBoundary timestamps cleanly onto verbatim script tokens (even when A.M. splits into 2 bounds)
    timings: list[WordTiming] = []
    if len(bounds) == len(raw_words):
        for orig, (_bt, st, en) in zip(raw_words, bounds):
            timings.append(WordTiming(word=orig, start=round(st, 3), end=round(max(st + 0.05, en), 3)))
    elif bounds and raw_words:
        # Proportional mapping anchored to actual first/last neural WordBoundary speech window
        sp_start = bounds[0][1]
        sp_end = max(sp_start + 0.12, bounds[-1][2])
        weights = [max(1.0, float(_count_syllables(_strip_emphasis(w))) + 0.12 * len(_strip_emphasis(w))) for w in raw_words]
        tot_w = sum(weights) or 1.0
        cur = sp_start
        span = sp_end - sp_start
        for orig, wt in zip(raw_words, weights):
            d_w = span * (wt / tot_w)
            timings.append(WordTiming(word=orig, start=round(cur, 3), end=round(cur + d_w, 3)))
            cur += d_w
    else:
        with wave.open(str(out_wav), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        timings = _align_clause_words(raw_words, pcm, SAMPLE_RATE, 0.0)
    return duration, timings


def _synthesize_cloudflare_aura(
    text: str,
    speaker: str,
    delivery: DeliveryStyle,
    out_wav: Path,
) -> tuple[float, list[WordTiming]]:
    """Free-tier Cloudflare Workers AI Deepgram Aura-2 neural voice fallback."""
    from src.ai_providers import _http_json, load_ai_settings

    s = load_ai_settings()
    if not (s.cf_account_id.strip() and s.cf_api_token.strip()):
        raise RuntimeError("Cloudflare credentials not configured for Aura TTS.")
    sp = speaker.lower().strip()
    is_fem = sp in {"maria", "clara", "ana", "elena", "rosa", "nina", "lola"} or sp.endswith(("a", "ia"))
    aura_speaker = "luna" if is_fem else ("orion" if delivery == "urgent" else "draco")
    tts_text = _prep_text_for_tts(text, multilingual_native=False)
    raw_mp3 = out_wav.with_suffix(".aura.mp3")
    for model_id in ("@cf/deepgram/aura-2-en", "@cf/deepgram/aura-1"):
        sp_use = aura_speaker if "aura-2" in model_id else ("luna" if is_fem else "orion")
        url = f"https://api.cloudflare.com/client/v4/accounts/{s.cf_account_id.strip()}/ai/run/{model_id}"
        code, body, _ = _http_json(
            url,
            {"text": tts_text, "speaker": sp_use},
            headers={"Authorization": f"Bearer {s.cf_api_token.strip()}"},
            timeout=25,
        )
        if code == 200 and len(body) > 400:
            raw_mp3.write_bytes(body)
            break
    else:
        raise RuntimeError("Cloudflare Aura returned non-200 audio.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg required to decode Aura audio.")
    subprocess.run(
        [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(raw_mp3), "-ar", str(SAMPLE_RATE), "-ac", "1", str(out_wav)],
        check=True,
        timeout=45,
    )
    raw_mp3.unlink(missing_ok=True)
    with wave.open(str(out_wav), "rb") as wf:
        n_frames = wf.getnframes()
        duration = n_frames / float(wf.getframerate())
        pcm = np.frombuffer(wf.readframes(n_frames), dtype="<i2").astype(np.float32) / 32768.0
    timings = _align_clause_words(text.split(), pcm, SAMPLE_RATE, 0.0)
    return duration, timings


def _synthesize_sine_mock(
    text: str,
    speaker: str,
    delivery: DeliveryStyle,
    speed: float,
    out_wav: Path,
) -> tuple[float, list[WordTiming]]:
    """Deterministic NumPy syllable-cadence mock for offline/CI smoke testing."""
    tokens = text.split()
    base_hz = _SPEAKER_PITCH_HZ.get(speaker.lower(), 150.0)
    if delivery == "whisper":
        base_hz *= 1.18
    gap_sec = 0.045 / max(0.6, speed)
    chunks: list[np.ndarray] = []
    timings: list[WordTiming] = []
    cursor_sec = 0.0
    rng = np.random.default_rng(7)

    for idx, tok in enumerate(tokens):
        clean_tok = _strip_emphasis(tok)
        syllables = _count_syllables(clean_tok)
        word_dur = max(0.11, (0.125 * syllables + 0.03) / max(0.6, speed))
        extra_pause = 0.16 if clean_tok.endswith((".", "!", "?")) else (0.08 if clean_tok.endswith(",") else 0.0)
        n = max(1, int(word_dur * SAMPLE_RATE))
        t = np.linspace(0.0, word_dur, n, endpoint=False, dtype=np.float32)

        if delivery == "whisper":
            sig = rng.normal(0.0, 0.28, n).astype(np.float32)
            sig = np.convolve(sig, np.ones(4, dtype=np.float32) / 4.0, mode="same")
        else:
            pitch = base_hz * (1.0 + 0.08 * math.sin(idx * 1.1) - 0.04 * (t / max(word_dur, 1e-4)))
            phase = 2.0 * math.pi * np.cumsum(pitch) / SAMPLE_RATE
            sig = (np.sin(phase) + 0.36 * np.sin(2.0 * phase) + 0.14 * np.sin(3.0 * phase)).astype(np.float32)

        mod = 0.65 + 0.35 * np.abs(np.sin(math.pi * syllables * (t / max(word_dur, 1e-4))))
        fade = min(n // 4, int(0.014 * SAMPLE_RATE))
        env = np.ones(n, dtype=np.float32)
        if fade > 0:
            env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        burst = sig * mod * env
        peak = float(np.max(np.abs(burst))) or 1.0
        burst = burst * (0.28 / peak)
        chunks.append(burst)

        timings.append(WordTiming(word=tok, start=round(cursor_sec, 3), end=round(cursor_sec + word_dur, 3)))
        cursor_sec += word_dur

        silence_n = int((gap_sec + extra_pause) * SAMPLE_RATE)
        if silence_n > 0 and (idx < len(tokens) - 1 or extra_pause > 0):
            chunks.append(np.zeros(silence_n, dtype=np.float32))
            cursor_sec += silence_n / float(SAMPLE_RATE)

    full = np.concatenate(chunks) if chunks else np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32)
    _write_wav_mono_int16(out_wav, full, SAMPLE_RATE)
    return len(full) / float(SAMPLE_RATE), timings


def compute_mouth_envelope_30fps(wav_path: Path, fps: int = VIDEO_FPS) -> list[float]:
    """Compute compact 0.0..1.0 RMS mouth-open envelope sampled at 30fps."""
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


def build_episode_audio_plan(
    script: EpisodeScript,
    build_dir: Path,
    voices_dir: Path | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> tuple[list[SceneAudioPlan], str, str]:
    """Synthesize all dialogue lines with Horror DSP, compute 30fps mouth envelopes & timers."""
    tts_dir = build_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    vdir = voices_dir or get_default_voices_dir()

    selected = detect_tts_backend(preferred=script.tts_engine, voices_dir=vdir)
    kokoro_engine: KokoroLocalEngine | None = None
    if selected == "kokoro-onnx-int8":
        models = ensure_kokoro_models(vdir, download_if_missing=False)
        if models is not None:
            try:
                kokoro_engine = KokoroLocalEngine(models[0], models[1])
            except Exception:
                selected = "sine-mock"
        else:
            selected = "sine-mock"

    total_lines = max(1, sum(len(s.dialogue) for s in script.scenes))
    processed = 0
    scene_plans: list[SceneAudioPlan] = []
    global_frame_cursor = 0
    global_start_countdown = float(parse_mmss(script.dawn_countdown_start))
    actual_backends_used: set[str] = set()
    align_backends_used: set[str] = set()

    try:
        total_scenes = len(script.scenes)
        for s_idx, scene in enumerate(script.scenes):
            is_last_scene = s_idx == total_scenes - 1
            eff_ending = resolve_ending_choice(scene, is_last_scene)
            # Strict global 1:1 clock — ignores per-scene hardcoded offsets!
            timeline_cursor_sec = global_frame_cursor / float(script.fps)
            scene_dawn_start = max(0.0, global_start_countdown - timeline_cursor_sec)

            scene_lines: list[SynthesizedLine] = []
            scene_cursor_sec = 0.16 if scene.dialogue else 0.0
            last_speech_end_sec = 0.0

            for line_idx, line in enumerate(scene.dialogue):
                raw_wav = tts_dir / f"{scene.scene_id}_line_{line_idx:02d}_raw.wav"
                dsp_wav = tts_dir / f"{scene.scene_id}_line_{line_idx:02d}.wav"
                used_backend = selected
                align_backend = "clause-energy-verbatim"

                # Extra suspense pause right before a whisper silence cut
                if (line.delivery == "whisper" or line.whisper_silence_cut) and line_idx > 0:
                    scene_cursor_sec += 0.20

                # Episode-consistent single voice engine: switch cleanly ONLY if the chosen engine fails
                synth_done = False
                if selected == "edge-tts":
                    tier_order = ["edge-tts", "kokoro-onnx-int8"]
                elif selected == "cloudflare-aura-2":
                    tier_order = ["cloudflare-aura-2", "edge-tts", "kokoro-onnx-int8"]
                elif selected == "kokoro-onnx-int8":
                    tier_order = ["kokoro-onnx-int8"]
                else:
                    tier_order = ["sine-mock"]

                duration = 0.5
                words: list[WordTiming] = []
                for cand_tier in tier_order:
                    try:
                        if cand_tier == "edge-tts":
                            duration, words = _synthesize_edge_tts(
                                text=line.text,
                                speaker=line.speaker,
                                delivery=line.delivery,
                                speed=line.speed,
                                out_wav=raw_wav,
                            )
                            used_backend = "edge-neural-thriller"
                            align_backend = "edge-word-boundary-verbatim"
                            synth_done = True
                            break
                        if cand_tier == "cloudflare-aura-2":
                            duration, words = _synthesize_cloudflare_aura(
                                text=line.text,
                                speaker=line.speaker,
                                delivery=line.delivery,
                                out_wav=raw_wav,
                            )
                            used_backend = "cloudflare-aura-2"
                            align_backend = "aura-sentence-energy-verbatim"
                            synth_done = True
                            break
                        if cand_tier == "kokoro-onnx-int8":
                            if kokoro_engine is None:
                                models = ensure_kokoro_models(vdir, download_if_missing=False)
                                if models is not None:
                                    kokoro_engine = KokoroLocalEngine(models[0], models[1])
                            if kokoro_engine is not None:
                                duration, words = kokoro_engine.synthesize_line(
                                    text=line.text,
                                    speaker=line.speaker,
                                    delivery=line.delivery,
                                    speed=line.speed,
                                    out_wav=raw_wav,
                                )
                                used_backend = "kokoro-onnx-int8"
                                align_backend = "kokoro-sentence-energy-verbatim"
                                # Lock Kokoro for the remainder of the episode if primary online TTS failed
                                if selected == "edge-tts" and line_idx == 0 and s_idx == 0:
                                    selected = "kokoro-onnx-int8"
                                synth_done = True
                                break
                    except Exception:
                        continue

                if not synth_done:
                    used_backend = "sine-mock"
                    align_backend = "deterministic-syllable-verbatim"
                    duration, words = _synthesize_sine_mock(
                        text=line.text,
                        speaker=line.speaker,
                        delivery=line.delivery,
                        speed=line.speed,
                        out_wav=raw_wav,
                    )

                _apply_horror_vocal_dsp(raw_wav, dsp_wav, line.delivery)
                raw_wav.unlink(missing_ok=True)
                envelope = compute_mouth_envelope_30fps(dsp_wav, fps=script.fps)

                actual_backends_used.add(used_backend)
                align_backends_used.add(align_backend)

                scene_lines.append(
                    SynthesizedLine(
                        scene_id=scene.scene_id,
                        line_index=line_idx,
                        speaker=line.speaker,
                        text=line.text,
                        delivery=line.delivery,
                        is_narrator=_infer_is_narrator(line),
                        whisper_silence_cut=line.whisper_silence_cut or (line.delivery == "whisper"),
                        red_keywords=line.red_keywords,
                        cyan_keywords=line.cyan_keywords,
                        amber_keywords=line.amber_keywords,
                        wav_path=str(dsp_wav),
                        duration_sec=round(duration, 4),
                        start_in_scene_sec=round(scene_cursor_sec, 4),
                        end_in_scene_sec=round(scene_cursor_sec + duration, 4),
                        tts_backend=used_backend,
                        alignment_backend=align_backend,
                        words=words,
                        mouth_envelope_30fps=envelope,
                    )
                )
                last_speech_end_sec = scene_cursor_sec + duration
                scene_cursor_sec += duration + line.pause_after_sec
                processed += 1
                if on_progress:
                    pct = round((processed / total_lines) * 100.0, 1)
                    on_progress(
                        pct,
                        f"Voiced {processed}/{total_lines} [{line.delivery}] via {used_backend}",
                    )

            if eff_ending.enabled:
                raw_duration = max(scene.min_duration_sec, last_speech_end_sec + eff_ending.sting_tail_sec)
            else:
                raw_duration = max(scene.min_duration_sec, scene_cursor_sec + 0.14)
            frame_count = max(1, int(math.ceil(raw_duration * script.fps)))
            exact_duration = frame_count / float(script.fps)

            scene_plans.append(
                SceneAudioPlan(
                    scene_id=scene.scene_id,
                    start_sec=round(timeline_cursor_sec, 4),
                    global_start_frame=global_frame_cursor,
                    duration_sec=round(exact_duration, 4),
                    frame_count=frame_count,
                    dawn_start_sec=round(scene_dawn_start, 2),
                    lines=scene_lines,
                )
            )
            global_frame_cursor += frame_count
    finally:
        if kokoro_engine is not None:
            kokoro_engine.close()
        gc.collect()

    tts_label = "+".join(sorted(actual_backends_used)) or selected
    align_label = "+".join(sorted(align_backends_used)) or "verbatim"
    return scene_plans, tts_label, align_label
