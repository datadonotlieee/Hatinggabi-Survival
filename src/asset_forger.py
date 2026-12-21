"""Worker #2 — Universal Asset Artist (`asset_artist`).

Automatically inspects ANY `EpisodeScript` (whether hand-edited JSON or compiled
from a plain-text storyboard prompt) and procedurally generates every missing
background, rigged character/monster sprite sheet, and band-passed horror Foley
WAV locally on CPU before Gate 1 Pre-Flight QA and rendering begin.

100% free, local, zero-rate-limit, CPU-only, Smart App Control safe.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np

from src.ai_providers import (
    generate_2d_cutout_sprite,
    generate_dark_horror_art,
    image_provider_order,
    is_cloudflare_on_cooldown,
    load_ai_settings,
)
from src.char_rig import export_single_char_sprites
from src.environments import ensure_single_background_png
from src.schema import EpisodeScript, prompt_art_filename, prompt_cutout_filename
from src.seed_demo_assets import (
    SAMPLE_RATE,
    _bandpass_fft,
    _norm_peak,
    _write_wav_mono_int16,
    ensure_demo_assets,
)


def _gen_hoof_steps(path: Path) -> None:
    """Hollow heavy equine hooves clopping slowly on wet provincial asphalt."""
    duration = 1.90
    n = int(SAMPLE_RATE * duration)
    sig = np.zeros(n, dtype=np.float32)
    rng = np.random.default_rng(901)
    for st, amp, f0 in ((0.12, 0.85, 290.0), (0.36, 0.62, 340.0), (0.98, 0.94, 265.0), (1.22, 0.72, 320.0)):
        idx = int(st * SAMPLE_RATE)
        ln = int(0.11 * SAMPLE_RATE)
        if idx + ln > n:
            continue
        t = np.linspace(0.0, 0.11, ln, endpoint=False, dtype=np.float32)
        clop = (
            0.65 * np.sin(2.0 * math.pi * f0 * t)
            + 0.35 * np.sin(2.0 * math.pi * f0 * 2.15 * t)
        ) * np.exp(-38.0 * t)
        grit = _bandpass_fft(rng.normal(0.0, 0.45, ln).astype(np.float32), SAMPLE_RATE, 500.0, 2600.0) * np.exp(-46.0 * t)
        hit = (clop + grit * 0.5) * amp
        sig[idx : idx + ln] += hit
        # Eerie wet-road slapback echo
        e_idx = idx + int(0.16 * SAMPLE_RATE)
        if e_idx + ln <= n:
            sig[e_idx : e_idx + ln] += hit * 0.24
    _write_wav_mono_int16(path, _norm_peak(_bandpass_fft(sig, SAMPLE_RATE, 110.0, 2900.0), 0.72))


def _gen_cane_rustle(path: Path) -> None:
    """Dry band-passed sugarcane/bamboo stalk rustle sweeping through wind."""
    duration = 1.65
    n = int(SAMPLE_RATE * duration)
    rng = np.random.default_rng(902)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    raw = rng.normal(0.0, 0.5, n).astype(np.float32)
    swish = _bandpass_fft(raw, SAMPLE_RATE, 700.0, 3800.0)
    env = (0.25 + 0.75 * np.abs(np.sin(2.0 * math.pi * 1.4 * t))) * np.minimum(1.0, t / 0.14) * np.minimum(1.0, (duration - t) / 0.22)
    _write_wav_mono_int16(path, _norm_peak(swish * env, 0.62))


def _gen_engine_stall(path: Path) -> None:
    """Low diesel engine sputter coughing down to dead silence."""
    duration = 1.75
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(903)
    freq = 56.0 - 34.0 * np.minimum(1.0, t / 1.45)
    phase = 2.0 * math.pi * np.cumsum(freq) / SAMPLE_RATE
    chug = (np.sin(phase) + 0.5 * np.sin(2.0 * phase)) * (0.45 + 0.55 * np.sin(2.0 * math.pi * (12.0 - 7.0 * t / duration) * t))
    rattle = _bandpass_fft(rng.normal(0.0, 0.35, n).astype(np.float32), SAMPLE_RATE, 120.0, 950.0)
    env = np.minimum(1.0, t / 0.06) * np.exp(-1.55 * t)
    _write_wav_mono_int16(path, _norm_peak((chug * 0.75 + rattle * 0.35) * env, 0.70))


def _gen_distant_bell_toll(path: Path) -> None:
    """Inharmonic dark chapel/cemetery bronze bell toll with 2.2s decay."""
    duration = 2.40
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    bell = (
        0.55 * np.sin(2.0 * math.pi * 220.0 * t) * np.exp(-1.35 * t)
        + 0.30 * np.sin(2.0 * math.pi * 446.0 * t) * np.exp(-2.1 * t)
        + 0.18 * np.sin(2.0 * math.pi * 665.0 * t) * np.exp(-2.9 * t)
    )
    _write_wav_mono_int16(path, _norm_peak(bell * np.minimum(1.0, t / 0.015), 0.72))


def _gen_eerie_cry_echo(path: Path) -> None:
    """Formant-swept distant wail/cry echoing through mist."""
    duration = 1.95
    n = int(SAMPLE_RATE * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    f = 480.0 + 440.0 * np.sin(math.pi * np.minimum(1.0, t / 1.1))
    phase = 2.0 * math.pi * np.cumsum(f) / SAMPLE_RATE
    wail = _bandpass_fft((np.sin(phase) + 0.35 * np.sin(2.0 * phase)).astype(np.float32), SAMPLE_RATE, 360.0, 2100.0)
    env = np.minimum(1.0, t / 0.18) * np.exp(-1.4 * t)
    _write_wav_mono_int16(path, _norm_peak(wail * env, 0.58))


_CUSTOM_SFX_BUILDERS: dict[str, Callable[[Path], None]] = {
    "hoof_steps.wav": _gen_hoof_steps,
    "cane_rustle.wav": _gen_cane_rustle,
    "engine_stall.wav": _gen_engine_stall,
    "distant_bell_toll.wav": _gen_distant_bell_toll,
    "eerie_cry_echo.wav": _gen_eerie_cry_echo,
}


def _generate_universal_sfx(sfx_id: str, path: Path) -> None:
    """Synthesize ANY missing custom SFX filename deterministically from keyword profile."""
    builder = _CUSTOM_SFX_BUILDERS.get(sfx_id)
    if builder is not None:
        builder(path)
        return
    low = sfx_id.lower()
    if any(k in low for k in ("hoof", "step", "walk", "foot")):
        _gen_hoof_steps(path)
    elif any(k in low for k in ("rustle", "leaf", "leaves", "cane", "grass", "wind")):
        _gen_cane_rustle(path)
    elif any(k in low for k in ("engine", "car", "jeep", "stall", "motor")):
        _gen_engine_stall(path)
    elif any(k in low for k in ("bell", "toll", "chime", "gong")):
        _gen_distant_bell_toll(path)
    elif any(k in low for k in ("cry", "scream", "wail", "baby", "ghost")):
        _gen_eerie_cry_echo(path)
    else:
        # Clean low suspense boom/pulse seeded by sfx_id
        duration = 1.15
        n = int(SAMPLE_RATE * duration)
        t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
        seed = sum(ord(c) for c in low)
        f0 = 62.0 + float(seed % 58)
        sig = np.sin(2.0 * math.pi * f0 * t) * np.exp(-3.8 * t)
        _write_wav_mono_int16(path, _norm_peak(_bandpass_fft(sig, SAMPLE_RATE, 40.0, 900.0), 0.68))


def forge_episode_assets(
    script: EpisodeScript,
    assets_dir: Path,
    on_progress: Callable[[float, str], None] | None = None,
    allow_remote_art: bool = True,
) -> dict[str, list[str]]:
    """Ensure every BG, rigged character/monster, Foley SFX & optional AI graphic-novel art exists."""
    bg_dir = assets_dir / "bg"
    chars_dir = assets_dir / "chars"
    sfx_dir = assets_dir / "sfx"
    gen_dir = assets_dir / "generated"
    for d in (bg_dir, chars_dir, sfx_dir, gen_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Guarantee baseline horror beds (drone, rain, riser, vote sting) exist once
    ensure_demo_assets(assets_dir.parent, force=False)

    created: dict[str, list[str]] = {"bg": [], "chars": [], "sfx": [], "ai_art": [], "ai_art_failed": [], "ai_art_requested": []}
    ai_settings = load_ai_settings(assets_dir.parent) if allow_remote_art else None

    # Collect unique required assets
    bgs: list[str] = []
    seen_bg: set[str] = set()
    chars: list[str] = []
    seen_ch: set[str] = set()
    sfxs: list[str] = []
    seen_sfx: set[str] = set()

    for sc in script.scenes:
        for bg in (sc.background, sc.split_screen.panel_a_background):
            if bg and bg not in seen_bg:
                seen_bg.add(bg)
                bgs.append(bg)
        for pl in sc.characters:
            if pl.char_id not in seen_ch:
                seen_ch.add(pl.char_id)
                chars.append(pl.char_id)
        if sc.split_screen.panel_a_char_id and sc.split_screen.panel_a_char_id not in seen_ch:
            seen_ch.add(sc.split_screen.panel_a_char_id)
            chars.append(sc.split_screen.panel_a_char_id)
        for trig in sc.sfx_triggers:
            if trig.sfx_id not in seen_sfx:
                seen_sfx.add(trig.sfx_id)
                sfxs.append(trig.sfx_id)

    art_jobs: list[tuple[str, int]] = []
    cutout_jobs: list[tuple[str, int]] = []
    seen_art: set[str] = set()
    seen_cut: set[str] = set()
    ep_base_seed = 4200 + script.night_number * 131
    if ai_settings and ai_settings.art_mode == "auto_free_ai" and image_provider_order(ai_settings):
        for si, sc in enumerate(script.scenes):
            shot_seed = ep_base_seed + si * 17
            for pr in (sc.image_prompt, sc.ending_choice.panel_a_prompt, sc.ending_choice.panel_b_prompt):
                clean = (pr or "").strip()
                if clean and clean not in seen_art:
                    seen_art.add(clean)
                    art_jobs.append((clean, shot_seed))
            for dp in sc.dynamic_props:
                cp = (dp.sprite_prompt or "").strip()
                if cp and cp not in seen_cut and (not dp.shapes):
                    seen_cut.add(cp)
                    cutout_jobs.append((cp, shot_seed + 5))

    total_items = max(1, len(bgs) + len(chars) + len(sfxs) + len(art_jobs) + len(cutout_jobs))
    done = 0

    for bg_name in bgs:
        if ensure_single_background_png(bg_name, bg_dir, force=False):
            created["bg"].append(bg_name)
            msg = f"Painted 3-plane environment '{bg_name}'"
        else:
            msg = f"Verified environment '{bg_name}'"
        done += 1
        if on_progress:
            on_progress(round((done / total_items) * 100.0, 1), msg)

    for char_id in chars:
        fallback = chars_dir / f"{char_id}.png"
        if not fallback.is_file():
            files = export_single_char_sprites(chars_dir, char_id, force=False)
            created["chars"].extend(files)
            msg = f"Rigged vector character '{char_id}' ({len(files)} sprites)"
        else:
            msg = f"Verified character rig '{char_id}'"
        done += 1
        if on_progress:
            on_progress(round((done / total_items) * 100.0, 1), msg)

    for sfx_id in sfxs:
        sp = sfx_dir / sfx_id
        if not sp.is_file():
            _generate_universal_sfx(sfx_id, sp)
            created["sfx"].append(sfx_id)
            msg = f"Synthesized band-passed Foley '{sfx_id}'"
        else:
            msg = f"Verified Foley '{sfx_id}'"
        done += 1
        if on_progress:
            on_progress(round((done / total_items) * 100.0, 1), msg)

    if ai_settings and art_jobs:
        for pr, seed in art_jobs:
            fname = prompt_art_filename(pr)
            target = gen_dir / fname
            created["ai_art_requested"].append(fname)
            was_cached = target.is_file() and target.stat().st_size > 4000
            ok = generate_dark_horror_art(
                pr,
                target,
                ai_settings,
                seed=seed,
                on_status=(lambda m: on_progress(round((done / total_items) * 100.0, 1), m)) if on_progress else None,
            )
            if ok:
                created["ai_art"].append(fname)
                msg = f"Graphic-novel frame {'reused from cache' if was_cached else 'ready'}: {fname}"
            else:
                created["ai_art_failed"].append(fname)
                msg = f"WARNING: AI art FAILED for {fname} -> drawn fallback used for this shot"
            done += 1
            if on_progress:
                on_progress(round((done / total_items) * 100.0, 1), msg)

    if ai_settings and cutout_jobs:
        for cp, seed in cutout_jobs:
            if is_cloudflare_on_cooldown() and not ai_settings.hf_token.strip():
                done += 1
                continue
            cname = prompt_cutout_filename(cp)
            target = gen_dir / cname
            ok = generate_2d_cutout_sprite(
                cp,
                target,
                ai_settings,
                seed=seed,
                on_status=(lambda m: on_progress(round((done / total_items) * 100.0, 1), m)) if on_progress else None,
            )
            if ok:
                created["ai_art"].append(cname)
            done += 1
            if on_progress:
                on_progress(round((done / total_items) * 100.0, 1), f"2D cutout {'ready' if ok else 'vector fallback'}: {cname}")

    return created
