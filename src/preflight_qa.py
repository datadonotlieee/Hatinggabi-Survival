"""Gate 1 — Director Pre-Flight QA Validator (< 150 ms before rendering).

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, CPU-only. Catches script, timer,
   and asset errors in milliseconds before spending CPU rendering frames.
2. Memory safety: Reads only tiny image corner patches to verify real alpha.
3. Local export ONLY: Confines `video_override` and asset lookups strictly
   inside `./assets/`.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.ffmpeg_locator import ensure_ffmpeg_on_path
from src.schema import EpisodeScript, PreFlightReport, parse_mmss


def _has_real_transparency(png_path: Path) -> tuple[bool, str]:
    """Reject non-RGBA images or fake checkerboard JPEGs renamed to .png."""
    try:
        with Image.open(png_path) as img:
            if img.mode != "RGBA":
                return False, f"{png_path.name} mode is '{img.mode}', expected 'RGBA' with transparent background."
            w, h = img.size
            if w < 16 or h < 16:
                return False, f"{png_path.name} is unexpectedly tiny ({w}x{h})."
            alpha = img.getchannel("A")
            # Sample 4 corner 8x8 patches
            corners = [
                alpha.crop((0, 0, 8, 8)),
                alpha.crop((w - 8, 0, w, 8)),
                alpha.crop((0, h - 8, 8, h)),
                alpha.crop((w - 8, h - 8, w, h)),
            ]
            min_alpha = min(patch.getextrema()[0] for patch in corners)
            if min_alpha > 15:
                return False, (
                    f"{png_path.name} has opaque corners (min alpha={min_alpha}); "
                    "possible fake checkerboard background."
                )
            return True, "ok"
    except Exception as exc:
        return False, f"{png_path.name} could not be inspected: {exc}"


def _find_char_sprite(chars_dir: Path, char_id: str, expression: str) -> Path | None:
    expr_map = {
        "wide_panic": "scared",
        "dread": "alert",
        "whisper_tense": "scared",
    }
    alt_expr = expr_map.get(expression, expression)
    for name in (
        f"{char_id}_{expression}_mouth_closed.png",
        f"{char_id}_{alt_expr}_mouth_closed.png",
        f"{char_id}_neutral_mouth_closed.png",
        f"{char_id}_alert_mouth_closed.png",
        f"{char_id}.png",
    ):
        cand = chars_dir / name
        if cand.is_file():
            return cand
    return None


def run_preflight_qa(script: EpisodeScript, assets_dir: Path) -> PreFlightReport:
    """Execute Gate 1 checks on an EpisodeScript before starting TTS/rendering."""
    errors: list[str] = []
    warnings: list[str] = []

    bg_dir = (assets_dir / "bg").resolve()
    chars_dir = (assets_dir / "chars").resolve()
    sfx_dir = (assets_dir / "sfx").resolve()
    assets_root = assets_dir.resolve()

    # 0. Verify FFmpeg & FFprobe are ready (fails in <10ms before spending TTS CPU!)
    ff_bin, fp_bin = ensure_ffmpeg_on_path()
    ffmpeg_ok = bool(ff_bin and fp_bin)
    if not ffmpeg_ok:
        errors.append(
            "ffmpeg/ffprobe not found on system PATH or WinGet packages. "
            "Install Gyan.FFmpeg (`winget install --id Gyan.FFmpeg`)."
        )

    # 1. Word cap & speaking rate audit
    total_words = 0
    est_duration_sec = 0.0
    rushed_lines: list[str] = []
    for scene in script.scenes:
        scene_dur = 0.25 if scene.dialogue else 0.0
        for idx, line in enumerate(scene.dialogue):
            wc = len(line.text.split())
            total_words += wc
            # Rough horror narration pace: ~2.65 words/sec scaled by speed
            line_est = max(0.8, (wc / (2.65 * max(0.6, line.speed))))
            scene_dur += line_est + line.pause_after_sec
            cps = len(line.text) / max(0.4, line_est)
            if cps > 26.0:
                rushed_lines.append(f"{scene.scene_id}#L{idx + 1} ({cps:.1f} cps)")
        est_duration_sec += max(scene.min_duration_sec, scene_dur + 0.2)

    word_cap_ok = 4 <= total_words <= script.max_word_cap
    if not word_cap_ok:
        if total_words < 4:
            errors.append(f"Script too short ({total_words} words; minimum 4).")
        else:
            errors.append(
                f"Script exceeds max_word_cap ({total_words} > {script.max_word_cap} words). "
                "Trim copy or raise max_word_cap for long-form episodes."
            )
    if rushed_lines:
        warnings.append(f"Fast speaking rate on: {', '.join(rushed_lines)}")

    # 2. Law 13 continuity bridge check
    law13_ok = True
    if script.continues_from_choice in ("A", "B"):
        expected_phrase = f"since you chose {script.continues_from_choice.lower()}"
        first_line_text = ""
        for sc in script.scenes:
            if sc.dialogue:
                first_line_text = sc.dialogue[0].text.lower()
                break
        if expected_phrase not in first_line_text:
            law13_ok = False
            errors.append(
                f"Law 13 failed: continues_from_choice='{script.continues_from_choice}' requires "
                f"the opening line to include 'Since you chose {script.continues_from_choice}...'."
            )

    # 3. Monotonic MM:SS DAWN IN timer validation
    timers_ok = True
    try:
        prev_sec = parse_mmss(script.dawn_countdown_start)
        if prev_sec <= 0:
            timers_ok = False
            errors.append("dawn_countdown_start must be greater than 00:00.")
        for scene in script.scenes:
            if scene.dawn_timer_start is not None:
                cur_sec = parse_mmss(scene.dawn_timer_start)
                if cur_sec > prev_sec:
                    timers_ok = False
                    errors.append(
                        f"Monotonic timer failed in {scene.scene_id}: "
                        f"{scene.dawn_timer_start} jumps backward above previous timer ({prev_sec}s)."
                    )
                if cur_sec <= 0:
                    timers_ok = False
                    errors.append(f"Timer in {scene.scene_id} must be > 00:00.")
                prev_sec = cur_sec
    except ValueError as exc:
        timers_ok = False
        errors.append(str(exc))

    # 4. Referenced asset existence & confinement
    assets_ok = True
    split_ok = True
    alpha_ok = True
    checked_chars: set[Path] = set()

    for scene in script.scenes:
        bg_path = (bg_dir / scene.background).resolve()
        if not bg_path.is_relative_to(bg_dir) or not bg_path.is_file():
            assets_ok = False
            errors.append(f"Missing background '{scene.background}' in assets/bg/.")

        if scene.ambient_sfx:
            amb = (sfx_dir / scene.ambient_sfx).resolve()
            if not amb.is_relative_to(sfx_dir) or not amb.is_file():
                warnings.append(f"Optional ambient_sfx '{scene.ambient_sfx}' not found in assets/sfx/.")

        if scene.drone_sfx:
            drone = (sfx_dir / scene.drone_sfx).resolve()
            if not drone.is_relative_to(sfx_dir) or not drone.is_file():
                warnings.append(f"Optional drone_sfx '{scene.drone_sfx}' not found in assets/sfx/.")

        for trig in scene.sfx_triggers:
            tp = (sfx_dir / trig.sfx_id).resolve()
            if not tp.is_relative_to(sfx_dir) or not tp.is_file():
                assets_ok = False
                errors.append(f"Missing SFX trigger '{trig.sfx_id}' in assets/sfx/ ({scene.scene_id}).")

        if scene.video_override:
            ov_path = (assets_root / scene.video_override).resolve()
            if not ov_path.is_relative_to(assets_root) or not ov_path.is_file():
                assets_ok = False
                errors.append(
                    f"video_override '{scene.video_override}' not found inside ./assets/ ({scene.scene_id})."
                )

        if scene.split_screen.enabled:
            pa_name = scene.split_screen.panel_a_background or scene.background
            pa_path = (bg_dir / pa_name).resolve()
            if not pa_path.is_relative_to(bg_dir) or not pa_path.is_file():
                split_ok = False
                errors.append(
                    f"Split-screen Panel A background '{pa_name}' missing in assets/bg/ ({scene.scene_id})."
                )
            if scene.split_screen.panel_a_char_id:
                pa_char = _find_char_sprite(chars_dir, scene.split_screen.panel_a_char_id, "neutral")
                if pa_char is None:
                    split_ok = False
                    errors.append(
                        f"Split-screen Panel A char '{scene.split_screen.panel_a_char_id}' missing in assets/chars/."
                    )

        for placement in scene.characters:
            sprite = _find_char_sprite(chars_dir, placement.char_id, placement.expression)
            if sprite is None:
                assets_ok = False
                errors.append(
                    f"Missing character sprite for '{placement.char_id}' ({placement.expression}) in assets/chars/."
                )
                continue
            if sprite not in checked_chars:
                checked_chars.add(sprite)
                ok, reason = _has_real_transparency(sprite)
                if not ok:
                    alpha_ok = False
                    errors.append(f"Character alpha check failed: {reason}")

    checks = {
        "ffmpeg_ready": ffmpeg_ok,
        "word_cap_within_limit": word_cap_ok,
        "law_13_choice_bridge": law13_ok,
        "monotonic_dawn_timers": timers_ok,
        "assets_exist": assets_ok,
        "character_png_real_alpha": alpha_ok,
        "split_screen_valid": split_ok,
    }

    return PreFlightReport(
        passed=all(checks.values()),
        total_words=total_words,
        estimated_duration_sec=round(est_duration_sec, 1),
        checks=checks,
        errors=errors,
        warnings=warnings,
    )
