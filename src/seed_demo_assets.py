"""Procedural offline horror asset & episode generator for hatinggabi-studio v2.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, CPU-only (Pillow + NumPy only).
2. Memory safety: Delegates real-alpha vector sprites to `src/char_rig.py`,
   3-plane parallax barangay backgrounds to `src/environments.py`, and generates
   band-passed cinema horror Foley/drones (24 kHz mono PCM16, zero harsh clipping).
3. Local export ONLY: Seeds strictly inside `./assets/` and `./episodes/`.
"""

from __future__ import annotations

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from src.char_rig import export_static_char_sprites
from src.environments import seed_background_pngs
from src.schema import EpisodeScript

SAMPLE_RATE = 24000


def _write_wav_mono_int16(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Soft-clip guard against harsh digital clipping
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 0.92:
        samples = np.tanh(samples * (0.90 / peak) * 1.15) * 0.85
    clipped = np.clip(samples, -0.95, 0.95)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _bandpass_fft(sig: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    """Zero-dependency smooth cosine-taper FFT bandpass filter."""
    n = len(sig)
    if n < 8:
        return sig
    spec = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    mask = np.ones_like(freqs, dtype=np.float32)
    if low_hz > 0:
        lo_edge = max(10.0, low_hz * 0.65)
        mask = np.where(freqs < lo_edge, 0.0, mask)
        ramp = (freqs >= lo_edge) & (freqs < low_hz)
        if np.any(ramp):
            mask[ramp] = 0.5 - 0.5 * np.cos(math.pi * (freqs[ramp] - lo_edge) / max(1.0, low_hz - lo_edge))
    if high_hz < sr * 0.5:
        hi_edge = min(sr * 0.49, high_hz * 1.35)
        mask = np.where(freqs > hi_edge, 0.0, mask)
        ramp = (freqs > high_hz) & (freqs <= hi_edge)
        if np.any(ramp):
            mask[ramp] = 0.5 + 0.5 * np.cos(math.pi * (freqs[ramp] - high_hz) / max(1.0, hi_edge - high_hz))
    return np.fft.irfft(spec * mask, n=n).astype(np.float32)


def _norm_peak(sig: np.ndarray, target: float = 0.72) -> np.ndarray:
    peak = float(np.max(np.abs(sig))) if sig.size else 0.0
    return sig * (target / peak) if peak > 1e-6 else sig


def _vertical_gradient(width: int, height: int, top_rgb: tuple[int, int, int], bottom_rgb: tuple[int, int, int]) -> Image.Image:
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    top = np.array(top_rgb, dtype=np.float32)[None, :]
    bot = np.array(bottom_rgb, dtype=np.float32)[None, :]
    grad = np.clip(top * (1.0 - t) + bot * t, 0, 255).astype(np.uint8)
    return Image.fromarray(np.repeat(grad[:, None, :], width, axis=1))


def _generate_balete_forest_bg(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    w, h = 1080, 1920
    img = _vertical_gradient(w, h, (6, 12, 16), (18, 22, 20)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    rng = np.random.default_rng(606)
    moon = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    md = ImageDraw.Draw(moon)
    md.ellipse((280, 260, 800, 780), fill=(215, 84, 58, 52))
    md.ellipse((410, 380, 670, 640), fill=(248, 188, 120, 105))
    img = Image.alpha_composite(img, moon.filter(ImageFilter.GaussianBlur(radius=34)))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((460, 430, 620, 590), fill=(252, 212, 164, 210))
    for tx in range(30, w, 130):
        tw = int(rng.integers(32, 68))
        draw.rectangle((tx, 460, tx + tw, 1540), fill=(10, 16, 16, 220))
    draw.polygon([(400, 1540), (430, 800), (260, 460), (820, 440), (650, 800), (700, 1540)], fill=(12, 10, 12, 255))
    draw.ellipse((40, 200, 1040, 680), fill=(8, 14, 14, 250))
    draw.ellipse((-40, 80, 620, 520), fill=(6, 12, 12, 255))
    draw.ellipse((460, 60, 1140, 540), fill=(6, 12, 12, 255))
    for rx in range(95, 985, 42):
        rlen = int(rng.integers(420, 980))
        sway = int(rng.integers(-30, 30))
        draw.line((rx, 500, rx + sway, 500 + rlen), fill=(18, 14, 14, 235), width=int(rng.integers(4, 11)))
    ff = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fd = ImageDraw.Draw(ff)
    for _ in range(42):
        fx = int(rng.integers(80, w - 80))
        fy = int(rng.integers(580, 1560))
        fd.ellipse((fx - 8, fy - 8, fx + 8, fy + 8), fill=(255, 208, 92, 175))
    img = Image.alpha_composite(img, ff.filter(ImageFilter.GaussianBlur(radius=4)))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.polygon([(0, 1500), (w, 1500), (w, h), (0, h)], fill=(12, 11, 10, 255))
    draw.polygon([(460, 1500), (620, 1500), (790, h), (290, h)], fill=(26, 20, 16, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "PNG", optimize=True)
    return True


def _generate_highway_fog_bg(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    w, h = 1080, 1920
    img = _vertical_gradient(w, h, (8, 12, 24), (24, 30, 44)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    pts = [(0, 1060), (200, 920), (420, 990), (660, 880), (900, 960), (w, 900), (w, 1160), (0, 1160)]
    draw.polygon(pts, fill=(11, 15, 26, 255))
    draw.polygon([(620, 940), (980, 920), (1000, 960), (600, 980)], fill=(38, 44, 58, 255))
    draw.rectangle((640, 968, 960, 1290), fill=(18, 22, 32, 255), outline=(44, 52, 68, 255), width=4)
    draw.rectangle((660, 1160, 940, 1190), fill=(68, 52, 38, 255))
    draw.rectangle((210, 480, 232, 1340), fill=(26, 30, 38, 255))
    draw.rectangle((210, 480, 355, 498), fill=(26, 30, 38, 255))
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.polygon([(310, 510), (390, 510), (740, 1520), (40, 1520)], fill=(255, 178, 72, 68))
    gd.ellipse((260, 445, 440, 570), fill=(255, 210, 128, 190))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(radius=32)))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((326, 492, 378, 522), fill=(255, 236, 178, 255))
    draw.rectangle((0, 1280, w, h), fill=(13, 16, 24, 255))
    draw.polygon([(470, 1280), (610, 1280), (960, h), (120, h)], fill=(20, 24, 34, 255))
    for i in range(6):
        y1 = 1310 + i * 105
        y2 = y1 + 52
        draw.polygon([(534 - i, y1), (546 + i, y1), (550 + i * 2, y2), (530 - i * 2, y2)], fill=(226, 184, 88, 190))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "PNG", optimize=True)
    return True


def _generate_abandoned_chapel_bg(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    w, h = 1080, 1920
    img = _vertical_gradient(w, h, (10, 8, 16), (22, 16, 26)).convert("RGBA")
    draw = ImageDraw.Draw(img, "RGBA")
    draw.polygon([(0, 0), (260, 420), (260, 1380), (0, h)], fill=(24, 20, 28, 255))
    draw.polygon([(w, 0), (820, 420), (820, 1380), (w, h)], fill=(24, 20, 28, 255))
    draw.rounded_rectangle((410, 470, 670, 1080), radius=130, fill=(28, 42, 74, 255), outline=(14, 10, 16, 255), width=12)
    draw.line((540, 470, 540, 1080), fill=(18, 14, 22, 255), width=10)
    draw.line((410, 740, 670, 740), fill=(18, 14, 22, 255), width=10)
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.polygon([(420, 620), (660, 620), (840, 1650), (240, 1650)], fill=(150, 185, 245, 58))
    for cx in (460, 540, 620):
        gd.ellipse((cx - 56, 1060, cx + 56, 1180), fill=(255, 168, 62, 110))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(radius=28)))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle((400, 1180, 680, 1360), fill=(48, 30, 22, 255), outline=(18, 12, 10, 255), width=6)
    for cx in (460, 540, 620):
        draw.rectangle((cx - 8, 1126, cx + 8, 1180), fill=(238, 228, 206, 255))
        draw.ellipse((cx - 7, 1104, cx + 7, 1128), fill=(255, 214, 96, 255))
    draw.polygon([(260, 1380), (820, 1380), (w, h), (0, h)], fill=(16, 13, 18, 255))
    for fy in range(1420, h, 85):
        draw.line((0, fy, w, fy), fill=(8, 6, 10, 210), width=4)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "PNG", optimize=True)
    return True


# ---------------------------------------------------------------------------
# Band-Passed Layered Cinema Horror SFX (Zero harsh white-noise bursts!)
# ---------------------------------------------------------------------------

def _generate_rain_ambience(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    duration = 6.0
    n = int(SAMPLE_RATE * duration)
    rng = np.random.default_rng(101)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    raw = rng.normal(0.0, 0.35, n).astype(np.float32)
    rain = _bandpass_fft(raw, SAMPLE_RATE, 320.0, 3400.0)
    # Soft tropical drop patter modulation
    patter = 0.78 + 0.22 * np.sin(2.0 * math.pi * 0.42 * t)
    thunder = 0.14 * np.sin(2.0 * math.pi * 55.0 * t) * (0.45 + 0.55 * np.sin(2.0 * math.pi * 0.17 * t))
    sig = _norm_peak(rain * patter + thunder, 0.48)
    fade = int(SAMPLE_RATE * 0.15)
    sig[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    _write_wav_mono_int16(path, sig)
    return True


def _generate_horror_drone_low(path: Path, force: bool = False) -> bool:
    """8.0s dark cinema sub-bass tension drone (< 320 Hz so speech stays crisp)."""
    if path.exists() and not force:
        return False
    duration = 8.0
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(777)
    sub = 0.56 * np.sin(2.0 * math.pi * 38.9 * t)
    fifth = 0.28 * np.sin(2.0 * math.pi * 58.3 * t + 0.5)
    bow = 0.18 * np.sin(2.0 * math.pi * 79.1 * t) * (0.6 + 0.4 * np.sin(2.0 * math.pi * 0.25 * t))
    air = _bandpass_fft(rng.normal(0.0, 0.15, n).astype(np.float32), SAMPLE_RATE, 70.0, 290.0)
    combined = _bandpass_fft((sub + fifth + bow + air), SAMPLE_RATE, 28.0, 320.0)
    sig = _norm_peak(combined, 0.70)
    fade = int(SAMPLE_RATE * 0.20)
    sig[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    _write_wav_mono_int16(path, sig)
    return True


def _generate_tin_roof_scratch(path: Path, force: bool = False) -> bool:
    """Modal metallic sheet-metal scrape across corrugated yero ridges."""
    if path.exists() and not force:
        return False
    duration = 1.45
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(404)
    # Inharmonic sheet-metal modes modulated by corrugated ridge cadence
    ridge = 0.40 + 0.60 * np.abs(np.sin(2.0 * math.pi * 8.5 * t))
    fm = 1.0 + 0.08 * np.sin(2.0 * math.pi * 3.1 * t)
    modes = (
        0.34 * np.sin(2.0 * math.pi * 580.0 * fm * t)
        + 0.28 * np.sin(2.0 * math.pi * 940.0 * fm * t)
        + 0.22 * np.sin(2.0 * math.pi * 1480.0 * fm * t)
        + 0.16 * np.sin(2.0 * math.pi * 2190.0 * fm * t)
    )
    friction = _bandpass_fft(rng.normal(0.0, 0.55, n).astype(np.float32), SAMPLE_RATE, 480.0, 3200.0)
    timber = 0.26 * np.sin(2.0 * math.pi * 130.0 * t) * ridge
    env = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (duration - t) / 0.22)
    sig = _norm_peak((modes * 0.55 + friction * 0.55) * ridge * env + timber * env, 0.71)
    _write_wav_mono_int16(path, sig)
    return True


def _generate_wood_rafter_creak(path: Path, force: bool = False) -> bool:
    """Stick-slip wood rafter groan exciting resonant timber formants."""
    if path.exists() and not force:
        return False
    duration = 1.30
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    sig = np.zeros(n, dtype=np.float32)
    cursor = 0.05
    idx = 0
    while cursor < duration - 0.12:
        rate_hz = 18.0 - 11.0 * (cursor / duration)
        pos = int(cursor * SAMPLE_RATE)
        blen = int(0.08 * SAMPLE_RATE)
        if pos + blen <= n:
            lt = np.linspace(0.0, 0.08, blen, endpoint=False, dtype=np.float32)
            pulse = (
                0.5 * np.sin(2.0 * math.pi * 165.0 * lt)
                + 0.35 * np.sin(2.0 * math.pi * 290.0 * lt)
                + 0.2 * np.sin(2.0 * math.pi * 510.0 * lt)
            ) * np.exp(-36.0 * lt)
            sig[pos : pos + blen] += pulse * (0.75 + 0.25 * math.sin(idx * 1.9))
        cursor += 1.0 / max(5.0, rate_hz)
        idx += 1
    sig = _bandpass_fft(sig, SAMPLE_RATE, 90.0, 900.0)
    env = np.minimum(1.0, t / 0.08) * np.minimum(1.0, (duration - t) / 0.18)
    _write_wav_mono_int16(path, _norm_peak(sig * env, 0.68))
    return True


def _generate_distant_dog_cutoff(path: Path, force: bool = False) -> bool:
    """Two distant barangay dog barks + a 3rd bark cut dead mid-bark."""
    if path.exists() and not force:
        return False
    duration = 1.55
    n = int(SAMPLE_RATE * duration)
    sig = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(512)
    barks = [(0.08, 0.16, 1.0), (0.52, 0.15, 0.88), (0.98, 0.13, 0.96)]
    for b_idx, (st, dur, amp) in enumerate(barks):
        s_i = int(st * SAMPLE_RATE)
        b_n = int(dur * SAMPLE_RATE)
        lt = np.linspace(0.0, dur, b_n, endpoint=False, dtype=np.float32)
        f_env = 460.0 + 260.0 * np.sin(math.pi * lt / dur)
        phase = 2.0 * math.pi * np.cumsum(f_env) / SAMPLE_RATE
        bark = (np.sin(phase) + 0.45 * np.sin(2.0 * phase) + 0.25 * rng.normal(0.0, 0.22, b_n).astype(np.float32))
        bark = _bandpass_fft(bark, SAMPLE_RATE, 320.0, 1250.0)
        b_env = np.minimum(1.0, lt / 0.018)
        if b_idx < 2:
            b_env *= np.minimum(1.0, (dur - lt) / 0.045)
        else:
            # Third bark chops off dead abruptly!
            b_env[-int(0.008 * SAMPLE_RATE) :] *= np.linspace(1.0, 0.0, int(0.008 * SAMPLE_RATE), dtype=np.float32)
        sig[s_i : s_i + b_n] += bark * b_env * amp
        # Subtle alley slapback echo for first two barks only
        if b_idx < 2:
            e_i = s_i + int(0.11 * SAMPLE_RATE)
            if e_i + b_n <= n:
                sig[e_i : e_i + b_n] += bark * b_env * amp * 0.26
    # Enforce absolute silence after 1.12s
    cut_i = int(1.12 * SAMPLE_RATE)
    sig[cut_i:] = 0.0
    _write_wav_mono_int16(path, _norm_peak(sig, 0.62))
    return True


def _generate_lantern_snuff(path: Path, force: bool = False) -> bool:
    """Tin latch click + soft low-mid kerosene flame extinguish whoosh."""
    if path.exists() and not force:
        return False
    duration = 0.55
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(615)
    click = np.sin(2.0 * math.pi * 1780.0 * t) * np.exp(-140.0 * t) * 0.55
    whoosh_raw = rng.normal(0.0, 0.5, n).astype(np.float32)
    whoosh = _bandpass_fft(whoosh_raw, SAMPLE_RATE, 180.0, 950.0)
    w_env = np.where(t >= 0.04, np.exp(-11.0 * (t - 0.04)), 0.0).astype(np.float32)
    sig = _norm_peak(click + whoosh * w_env * 0.9, 0.68)
    _write_wav_mono_int16(path, sig)
    return True


def _generate_roof_breach_boom(path: Path, force: bool = False) -> bool:
    """Deep cinema sub-bass roof tear impact + band-passed metal screech + wood crack."""
    if path.exists() and not force:
        return False
    duration = 1.60
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(808)
    f_drop = 92.0 - 59.0 * np.minimum(1.0, t / 0.35)
    phase = 2.0 * math.pi * np.cumsum(f_drop) / SAMPLE_RATE
    sub = np.sin(phase) * np.exp(-3.8 * t) * 1.15
    metal = _bandpass_fft(rng.normal(0.0, 0.6, n).astype(np.float32), SAMPLE_RATE, 500.0, 2800.0) * np.exp(-5.5 * t)
    crack = _bandpass_fft(rng.normal(0.0, 0.9, n).astype(np.float32), SAMPLE_RATE, 140.0, 1400.0) * np.exp(-26.0 * t)
    sig = np.tanh((sub + metal * 0.55 + crack * 0.65) * 1.2)
    _write_wav_mono_int16(path, _norm_peak(sig, 0.80))
    return True


def _generate_rafter_impact(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    duration = 1.10
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(505)
    boom = np.sin(2.0 * math.pi * (88.0 - 48.0 * np.minimum(1.0, t / 0.28)) * t) * np.exp(-6.5 * t)
    crack = _bandpass_fft(rng.normal(0.0, 0.7, n).astype(np.float32), SAMPLE_RATE, 60.0, 750.0) * np.exp(-18.0 * t)
    _write_wav_mono_int16(path, _norm_peak(np.tanh((boom + crack * 0.5) * 1.15), 0.78))
    return True


def _generate_string_riser_tension(path: Path, force: bool = False) -> bool:
    """6.5s dissonant minor-second horror string riser building toward breach."""
    if path.exists() and not force:
        return False
    duration = 6.50
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    u = t / duration
    f1 = 185.0 * (2.0 ** (1.08 * u))
    f2 = 196.0 * (2.0 ** (1.08 * u))
    p1 = 2.0 * math.pi * np.cumsum(f1) / SAMPLE_RATE
    p2 = 2.0 * math.pi * np.cumsum(f2) / SAMPLE_RATE
    bow = 0.45 * np.sin(p1) + 0.25 * np.sin(2.0 * p1) + 0.40 * np.sin(p2) + 0.20 * np.sin(2.0 * p2)
    bow = _bandpass_fft(bow.astype(np.float32), SAMPLE_RATE, 160.0, 2400.0)
    env = (u ** 2.1) * np.minimum(1.0, (duration - t) / 0.08)
    _write_wav_mono_int16(path, _norm_peak(bow * env, 0.70))
    return True


def _generate_vote_ticking_sting(path: Path, force: bool = False) -> bool:
    """6.8s taut 120 BPM clockwork ticking + heartbeat + final 1.3s sub-bass sting tail."""
    if path.exists() and not force:
        return False
    duration = 6.80
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    sig = np.zeros(n, dtype=np.float32)

    # Ticking percussion every 0.5s up to sting start
    tick_t = 0.0
    i = 0
    while tick_t < duration - 1.25:
        pos = int(tick_t * SAMPLE_RATE)
        tl = int(0.045 * SAMPLE_RATE)
        if pos + tl <= n:
            lt = np.linspace(0.0, 0.045, tl, endpoint=False, dtype=np.float32)
            freq = 1040.0 if i % 2 == 0 else 860.0
            tick = (np.sin(2.0 * math.pi * freq * lt) + 0.45 * np.sin(2.0 * math.pi * 2120.0 * lt)) * np.exp(-95.0 * lt)
            sig[pos : pos + tl] += tick * 0.46
            # Low pulse on even beats
            if i % 2 == 0:
                hl = int(0.18 * SAMPLE_RATE)
                if pos + hl <= n:
                    ht = np.linspace(0.0, 0.18, hl, endpoint=False, dtype=np.float32)
                    sig[pos : pos + hl] += np.sin(2.0 * math.pi * 54.0 * ht) * np.exp(-16.0 * ht) * 0.58
        tick_t += 0.50
        i += 1

    # Final 1.3s dark sub-bass sting tail
    sting_s = int((duration - 1.35) * SAMPLE_RATE)
    st_t = np.linspace(0.0, 1.35, n - sting_s, endpoint=False, dtype=np.float32)
    sting = (
        0.75 * np.sin(2.0 * math.pi * (62.0 - 20.0 * (st_t / 1.35)) * st_t)
        + 0.32 * np.sin(2.0 * math.pi * 185.0 * st_t)
    ) * np.exp(-2.4 * st_t)
    sig[sting_s:] += sting
    sig = _bandpass_fft(sig, SAMPLE_RATE, 32.0, 3200.0)
    _write_wav_mono_int16(path, _norm_peak(sig, 0.72))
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
        thump = _bandpass_fft(rng.normal(0.0, 0.35, length).astype(np.float32), SAMPLE_RATE, 80.0, 620.0) * np.exp(-42.0 * t)
        sig[idx : idx + length] += (wood * 0.85 + thump * 0.45) * amp
    _write_wav_mono_int16(path, _norm_peak(sig, 0.74))
    return True


def _generate_radio_static(path: Path, force: bool = False) -> bool:
    if path.exists() and not force:
        return False
    duration = 0.65
    n = int(SAMPLE_RATE * duration)
    rng = np.random.default_rng(303)
    smooth = _bandpass_fft(rng.normal(0.0, 0.5, n).astype(np.float32), SAMPLE_RATE, 450.0, 2900.0)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    squelch = 0.22 * np.sin(2.0 * math.pi * (920.0 + 420.0 * t) * t) * np.exp(-6.0 * t)
    env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (duration - t) / 0.08)
    _write_wav_mono_int16(path, _norm_peak((smooth * 0.6 + squelch) * env, 0.58))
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
    _write_wav_mono_int16(path, _norm_peak(sig, 0.72))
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
                "scene_id": "shot_01_storefront",
                "background": "sari_sari_midnight.png",
                "ambient_sfx": "rain_ambience.wav",
                "drone_sfx": "horror_drone_low.wav",
                "camera": {"effect": "slow_push_in", "intensity": 0.08},
                "lighting": {"fog_density": 0.25, "darkness_level": 0.22, "flashlight_sweep": False},
                "sfx_triggers": [{"sfx_id": "heavy_knock.wav", "offset_sec": 0.35, "gain_db": -5.0}],
                "characters": [{"char_id": "juan", "position": "center", "scale": 1.0, "expression": "dread", "eye_target": "look_camera", "prop": "lantern"}],
                "dialogue": [
                    {
                        "speaker": "juan",
                        "is_narrator": True,
                        "text": "If you hear three knocks after midnight, lock the shutter.",
                        "delivery": "baritone",
                        "red_keywords": ["knocks", "midnight", "lock"],
                        "pause_after_sec": 0.30,
                    },
                ],
            },
            {
                "scene_id": "shot_02_safehouse",
                "background": "bunker_radio_room.png",
                "ambient_sfx": "rain_ambience.wav",
                "drone_sfx": "horror_drone_low.wav",
                "camera": {"effect": "handheld_tremor", "intensity": 0.06},
                "lighting": {"fog_density": 0.18, "darkness_level": 0.32, "flashlight_sweep": True},
                "sfx_triggers": [{"sfx_id": "wood_rafter_creak.wav", "offset_sec": 0.2, "gain_db": -7.5}],
                "characters": [
                    {"char_id": "maria", "position": "left", "scale": 0.94, "expression": "whisper_tense", "eye_target": "look_left", "prop": "warning_hand"},
                    {"char_id": "juan", "position": "right", "scale": 0.94, "expression": "dread", "eye_target": "look_left", "prop": "flashlight"},
                ],
                "dialogue": [
                    {
                        "speaker": "maria",
                        "is_narrator": False,
                        "text": "Do not answer the voice outside the door.",
                        "delivery": "whisper",
                        "whisper_silence_cut": True,
                        "red_keywords": ["voice"],
                        "pause_after_sec": 0.35,
                    },
                ],
            },
        ],
    )


def _build_night_05_manananggal() -> EpisodeScript:
    """Flagship v2 fast-paced 10-shot Philippine folklore horror Short (~36-42s)."""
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
                "scene_id": "shot_01_lantern_kill",
                "background": "barangay_street_lantern.png",
                "camera": {"effect": "slow_push_in", "intensity": 0.09},
                "visual_events": [{"kind": "lantern_kill", "trigger_sec": 1.35, "duration_sec": 1.6}],
                "lighting": {"fog_density": 0.28, "darkness_level": 0.20, "flashlight_sweep": False},
                "transition_in": "fade_black",
                "sfx_triggers": [{"sfx_id": "lantern_snuff.wav", "offset_sec": 1.35, "gain_db": -3.5}],
                "characters": [
                    {"char_id": "juan", "position": "center", "scale": 1.0, "expression": "dread", "eye_target": "look_camera", "prop": "lantern"}
                ],
                "dialogue": [
                    {
                        "speaker": "narrator",
                        "is_narrator": True,
                        "text": "Since you chose B and killed the lantern,",
                        "delivery": "baritone",
                        "amber_keywords": ["B"],
                        "red_keywords": ["killed"],
                        "speed": 0.98,
                        "pause_after_sec": 0.16,
                    }
                ],
            },
            {
                "scene_id": "shot_02_blind_street",
                "background": "sari_sari_midnight.png",
                "camera": {"effect": "dutch_tilt", "intensity": 0.08, "dutch_deg": 3.2},
                "lighting": {"fog_density": 0.34, "darkness_level": 0.52, "flashlight_sweep": False},
                "transition_in": "none",
                "sfx_triggers": [],
                "characters": [
                    {"char_id": "juan", "position": "center", "scale": 0.98, "expression": "dread", "eye_target": "look_left", "prop": "lantern_off"}
                ],
                "dialogue": [
                    {
                        "speaker": "narrator",
                        "is_narrator": True,
                        "text": "the street went blind before three A.M.",
                        "delivery": "baritone",
                        "red_keywords": ["blind"],
                        "speed": 0.98,
                        "pause_after_sec": 0.22,
                    }
                ],
            },
            {
                "scene_id": "shot_03_dogs_silent",
                "background": "sari_sari_midnight.png",
                "camera": {"effect": "handheld_tremor", "intensity": 0.08},
                "lighting": {"fog_density": 0.30, "darkness_level": 0.42, "flashlight_sweep": False},
                "transition_in": "none",
                "sfx_triggers": [{"sfx_id": "distant_dog_cutoff.wav", "offset_sec": 0.12, "gain_db": -5.5}],
                "characters": [
                    {"char_id": "maria", "position": "left", "scale": 0.92, "expression": "dread", "eye_target": "look_left", "prop": "none"},
                    {"char_id": "juan", "position": "right", "scale": 0.94, "expression": "dread", "eye_target": "look_up_roof", "prop": "lantern_off"},
                ],
                "dialogue": [
                    {
                        "speaker": "narrator",
                        "is_narrator": True,
                        "text": "Every dog in the barangay stopped barking at the exact same second.",
                        "delivery": "baritone",
                        "red_keywords": ["stopped", "barking"],
                        "speed": 1.0,
                        "pause_after_sec": 0.22,
                    }
                ],
            },
            {
                "scene_id": "shot_04_recap_choice_a",
                "background": "barred_steel_window.png",
                "camera": {"effect": "pan_left", "intensity": 0.08},
                "visual_events": [{"kind": "recap_badge_a", "trigger_sec": 0.0, "duration_sec": 4.0, "label": "CHOICE A — STEEL BARS"}],
                "lighting": {"fog_density": 0.18, "darkness_level": 0.22, "flashlight_sweep": False},
                "transition_in": "glitch_cut",
                "sfx_triggers": [],
                "characters": [
                    {"char_id": "juan", "position": "center", "scale": 0.96, "expression": "neutral", "eye_target": "look_right", "prop": "flashlight"}
                ],
                "dialogue": [
                    {
                        "speaker": "narrator",
                        "is_narrator": True,
                        "text": "If you took Choice A, you stayed behind steel bars.",
                        "delivery": "urgent",
                        "cyan_keywords": ["Choice", "A", "steel", "bars"],
                        "speed": 1.02,
                        "pause_after_sec": 0.18,
                    }
                ],
            },
            {
                "scene_id": "shot_05_recap_under_tin",
                "background": "nipa_hut_tin_roof.png",
                "camera": {"effect": "handheld_tremor", "intensity": 0.09},
                "visual_events": [{"kind": "recap_badge_b", "trigger_sec": 0.0, "duration_sec": 4.0, "label": "CHOICE B — CORRUGATED TIN"}],
                "lighting": {"fog_density": 0.24, "darkness_level": 0.34, "flashlight_sweep": True},
                "transition_in": "none",
                "sfx_triggers": [{"sfx_id": "wood_rafter_creak.wav", "offset_sec": 0.20, "gain_db": -6.0}],
                "characters": [
                    {"char_id": "maria", "position": "left", "scale": 0.92, "expression": "dread", "eye_target": "look_up_roof", "prop": "none"},
                    {"char_id": "juan", "position": "right", "scale": 0.92, "expression": "dread", "eye_target": "look_up_roof", "prop": "flashlight"},
                ],
                "dialogue": [
                    {
                        "speaker": "narrator",
                        "is_narrator": True,
                        "text": "Instead, you crawled under corrugated tin.",
                        "delivery": "urgent",
                        "amber_keywords": ["corrugated", "tin"],
                        "speed": 1.02,
                        "pause_after_sec": 0.18,
                    }
                ],
            },
            {
                "scene_id": "shot_06_first_scratch",
                "background": "tin_ceiling_closeup.png",
                "camera": {"effect": "pan_tilt_up", "intensity": 0.14, "dutch_deg": -3.0},
                "riser_swell": True,
                "impact_shakes": [{"offset_sec": 0.40, "intensity": 0.16, "decay_sec": 0.45}],
                "lighting": {"fog_density": 0.26, "darkness_level": 0.28, "flashlight_sweep": False},
                "transition_in": "none",
                "sfx_triggers": [{"sfx_id": "tin_roof_scratch.wav", "offset_sec": 0.35, "gain_db": -4.5}],
                "characters": [],
                "dialogue": [
                    {
                        "speaker": "narrator",
                        "is_narrator": True,
                        "text": "Then the first scratch slid straight down the seam above our heads.",
                        "delivery": "urgent",
                        "red_keywords": ["scratch", "seam"],
                        "speed": 1.02,
                        "pause_after_sec": 0.22,
                    }
                ],
            },
            {
                "scene_id": "shot_07_maria_whisper",
                "background": "nipa_hut_tin_roof.png",
                "camera": {"effect": "slow_push_in", "intensity": 0.11},
                "lighting": {"fog_density": 0.30, "darkness_level": 0.46, "flashlight_sweep": True},
                "transition_in": "fade_black",
                "sfx_triggers": [{"sfx_id": "heartbeat.wav", "offset_sec": 0.20, "gain_db": -7.5}],
                "characters": [
                    {"char_id": "maria", "position": "center", "scale": 1.04, "expression": "whisper_tense", "eye_target": "look_up_roof", "prop": "warning_hand"}
                ],
                "dialogue": [
                    {
                        "speaker": "maria",
                        "is_narrator": False,
                        "text": "Hold your breath... do not look up at the crack.",
                        "delivery": "whisper",
                        "whisper_silence_cut": True,
                        "red_keywords": ["crack"],
                        "speed": 0.94,
                        "pause_after_sec": 0.28,
                    }
                ],
            },
            {
                "scene_id": "shot_08_banana_grove_insert",
                "background": "banana_grove_moonlit.png",
                "camera": {"effect": "slow_push_in", "intensity": 0.10, "dutch_deg": 2.4},
                "lighting": {"fog_density": 0.34, "darkness_level": 0.28, "flashlight_sweep": False},
                "transition_in": "none",
                "sfx_triggers": [],
                "characters": [],
                "dialogue": [
                    {
                        "speaker": "maria",
                        "is_narrator": True,
                        "text": "The lower half of that manananggal is standing beside the banana trees.",
                        "delivery": "whisper",
                        "whisper_silence_cut": True,
                        "red_keywords": ["manananggal"],
                        "speed": 0.94,
                        "pause_after_sec": 0.24,
                    }
                ],
            },
            {
                "scene_id": "shot_09_tin_tear_breach",
                "background": "nipa_hut_tin_roof.png",
                "camera": {"effect": "crash_zoom", "intensity": 0.20, "dutch_deg": -4.0},
                "visual_events": [{"kind": "tin_tear_open", "trigger_sec": 0.55, "duration_sec": 2.6}],
                "impact_shakes": [{"offset_sec": 0.55, "intensity": 0.28, "decay_sec": 0.55}],
                "lighting": {"fog_density": 0.28, "darkness_level": 0.24, "flashlight_sweep": False, "impact_flash_at_sec": 0.55},
                "transition_in": "glitch_cut",
                "sfx_triggers": [
                    {"sfx_id": "tin_roof_scratch.wav", "offset_sec": 0.10, "gain_db": -5.5},
                    {"sfx_id": "roof_breach_boom.wav", "offset_sec": 0.50, "gain_db": -2.0},
                ],
                "characters": [
                    {"char_id": "manananggal_shadow", "position": "center", "scale": 1.12, "expression": "wide_panic", "eye_target": "look_camera", "prop": "none"}
                ],
                "dialogue": [
                    {
                        "speaker": "narrator",
                        "is_narrator": True,
                        "text": "The third scratch tore the tin wide open.",
                        "delivery": "urgent",
                        "red_keywords": ["scratch", "tore", "open"],
                        "speed": 1.03,
                        "pause_after_sec": 0.22,
                    }
                ],
            },
            {
                "scene_id": "shot_10_ab_cliffhanger",
                "background": "nipa_hut_tin_roof.png",
                "camera": {"effect": "handheld_tremor", "intensity": 0.09},
                "ending_choice": {
                    "enabled": True,
                    "option_a_label": "[A] SALT THE GAP",
                    "option_b_label": "[B] SPRINT INTO THE DARK",
                    "cta_text": "COMMENT A OR B",
                    "option_a_trigger_word": "salt",
                    "option_b_trigger_word": "sprint",
                    "sting_tail_sec": 1.20,
                },
                "lighting": {"fog_density": 0.20, "darkness_level": 0.28, "flashlight_sweep": False},
                "transition_in": "glitch_cut",
                "sfx_triggers": [{"sfx_id": "heartbeat.wav", "offset_sec": 0.30, "gain_db": -6.0}],
                "characters": [],
                "dialogue": [
                    {
                        "speaker": "narrator",
                        "is_narrator": True,
                        "text": "Now you decide: salt the gap, or sprint into the dark.",
                        "delivery": "urgent",
                        "cyan_keywords": ["salt"],
                        "amber_keywords": ["sprint"],
                        "red_keywords": ["dark"],
                        "speed": 1.0,
                        "pause_after_sec": 0.20,
                    }
                ],
            },
        ],
    )


def ensure_demo_assets(root_dir: Path | None = None, force: bool = False) -> dict[str, list[str]]:
    """Create v2 parallax barangay backgrounds, real-alpha vector sprites, band-passed SFX & episodes."""
    base = (root_dir or Path(__file__).resolve().parent.parent).resolve()
    bg_dir = base / "assets" / "bg"
    char_dir = base / "assets" / "chars"
    sfx_dir = base / "assets" / "sfx"
    ep_dir = base / "episodes"
    for d in (bg_dir, char_dir, sfx_dir, ep_dir, base / "exports", base / "assets" / "overrides"):
        d.mkdir(parents=True, exist_ok=True)

    created: dict[str, list[str]] = {"bg": [], "chars": [], "sfx": [], "episodes": []}

    created["bg"].extend(seed_background_pngs(bg_dir, force=force))
    for name, fn in (
        ("balete_forest_midnight.png", _generate_balete_forest_bg),
        ("provincial_highway_fog.png", _generate_highway_fog_bg),
        ("abandoned_chapel_corridor.png", _generate_abandoned_chapel_bg),
    ):
        target = bg_dir / name
        if fn(target, force=force):
            created["bg"].append(name)

    created["chars"].extend(export_static_char_sprites(char_dir, force=force))

    for name, fn in (
        ("rain_ambience.wav", _generate_rain_ambience),
        ("horror_drone_low.wav", _generate_horror_drone_low),
        ("tin_roof_scratch.wav", _generate_tin_roof_scratch),
        ("wood_rafter_creak.wav", _generate_wood_rafter_creak),
        ("distant_dog_cutoff.wav", _generate_distant_dog_cutoff),
        ("lantern_snuff.wav", _generate_lantern_snuff),
        ("roof_breach_boom.wav", _generate_roof_breach_boom),
        ("rafter_impact.wav", _generate_rafter_impact),
        ("string_riser_tension.wav", _generate_string_riser_tension),
        ("vote_ticking_sting.wav", _generate_vote_ticking_sting),
        ("heavy_knock.wav", _generate_heavy_knock),
        ("radio_static.wav", _generate_radio_static),
        ("heartbeat.wav", _generate_heartbeat),
    ):
        target = sfx_dir / name
        if fn(target, force=force):
            created["sfx"].append(name)

    for fname, builder in (
        ("demo_midnight_knock.json", _build_demo_midnight_knock),
        ("night_05_manananggal_roof.json", _build_night_05_manananggal),
    ):
        target = ep_dir / fname
        if _write_episode(target, builder(), force=force):
            created["episodes"].append(fname)

    return created


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Regenerate all v2 demo assets and scripts.")
    args = parser.parse_args()
    result = ensure_demo_assets(force=args.force)
    total = sum(len(v) for v in result.values())
    print(f"Seeded {total} v2 horror asset file(s):")
    for category, files in result.items():
        if files:
            print(f"  [{category}] {len(files)} file(s)")
