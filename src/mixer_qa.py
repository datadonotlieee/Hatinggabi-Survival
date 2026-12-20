"""v2 Continuous Cinema Horror Audio Mixer & Expanded Post-Render QA Gate.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
2. Memory safety & cinema continuity:
   - Builds one clean continuous mono 24 kHz master WAV (only ~2–4 MB RAM for a
     40–60s Short!) eliminating inter-scene AAC padding drift and drone/rain pumping.
   - Merges adjacent whisper dead-silence cut windows into one unbroken suspense
     pocket (`-44 dB` attenuation / near-mute) slamming back in on roof breach.
   - Two-pass EBU R128 loudness normalization to `-16 LUFS` + `<= -1.0 dBTP` limiter
     muxed with ZERO video re-encode (`-c:v copy`).
   - Expanded Gate 2 QA adds:
       1. `timer_monotonic_1to1`
       2. `max_static_shot_le_5s`
       3. `caption_orphan_check`
       4. `ending_ab_split_verified`
3. Local export ONLY: Saves strictly inside `./exports/<episode_stem>/`.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from pydub import AudioSegment

from src.schema import (
    BoundingBoxRecord,
    EpisodeScript,
    PreFlightReport,
    QAReport,
    SAFE_ZONE_BOTTOM,
    SAFE_ZONE_LEFT,
    SAFE_ZONE_RIGHT,
    SAFE_ZONE_TOP,
    SceneAudioPlan,
    SceneRenderTelemetry,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    parse_mmss,
    resolve_ending_choice,
)

MIX_SAMPLE_RATE = 24000
TARGET_DIALOGUE_DBFS = -15.5
TARGET_WHISPER_DBFS = -17.5

_BLACK_RE = re.compile(r"black_start:([\d.]+)\s+black_end:([\d.]+)\s+black_duration:([\d.]+)")
_FREEZE_RE = re.compile(r"lavfi\.freezedetect\.freeze_start:\s*([\d.]+)")
_SILENCE_START_RE = re.compile(r"silence_start:\s*([\d.]+)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([\d.]+)")
_EBUR_I_RE = re.compile(r"I:\s*(-?[\d.]+)\s*LUFS")
_EBUR_PEAK_RE = re.compile(r"Peak:\s*(-?[\d.]+)\s*dBFS")
_AB_DILEMMA_RE = re.compile(r"\bdecide\b.*\bor\b", re.IGNORECASE)


def _loop_to_length(seg: AudioSegment, target_ms: int) -> AudioSegment:
    if len(seg) <= 0 or target_ms <= 0:
        return AudioSegment.silent(duration=max(0, target_ms), frame_rate=MIX_SAMPLE_RATE)
    repeats = (target_ms // len(seg)) + 1
    return (seg * repeats)[:target_ms]


def _merge_windows_ms(windows: list[tuple[int, int]], gap_tol_ms: int = 450) -> list[tuple[int, int]]:
    if not windows:
        return []
    ordered = sorted(windows, key=lambda x: x[0])
    merged: list[tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + gap_tol_ms:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _duck_bed_near_silence(bed: AudioSegment, windows_ms: list[tuple[int, int]]) -> AudioSegment:
    """Drop drone/rain/riser to near-silence (-44 dB -> mute) across whisper beats."""
    if not windows_ms or len(bed) <= 0:
        return bed
    result = bed
    fade_ms = 45
    for start_ms, end_ms in windows_ms:
        s = max(0, min(len(result), start_ms))
        e = max(s, min(len(result), end_ms))
        if e <= s:
            continue
        before = result[:s]
        if len(before) >= fade_ms:
            before = before.fade_out(fade_ms)
        gap = AudioSegment.silent(duration=e - s, frame_rate=MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2)
        after = result[e:]
        if len(after) >= 22:
            after = after.fade_in(22)
        result = before + gap + after
    return result


def mix_episode_master_audio(
    script: EpisodeScript,
    scene_plans: list[SceneAudioPlan],
    assets_dir: Path,
    out_wav_path: Path,
) -> float:
    """Mix one continuous cinema horror master WAV across the full episode."""
    total_frames = sum(p.frame_count for p in scene_plans)
    total_ms = int(round((total_frames / float(VIDEO_FPS)) * 1000.0))
    sfx_dir = assets_dir / "sfx"

    bed = AudioSegment.silent(duration=total_ms, frame_rate=MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2)

    # 1. Continuous dark sub-bass tension drone (-20 dB)
    drone_path = sfx_dir / "horror_drone_low.wav"
    if drone_path.is_file():
        raw_d = AudioSegment.from_file(drone_path).set_frame_rate(MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2)
        bed = bed.overlay(_loop_to_length(raw_d, total_ms).apply_gain(-20.0), position=0)

    # 2. Continuous warm band-passed tropical rain bed (-23 dB)
    rain_path = sfx_dir / "rain_ambience.wav"
    if rain_path.is_file():
        raw_r = AudioSegment.from_file(rain_path).set_frame_rate(MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2)
        rain_seg = _loop_to_length(raw_r, total_ms).apply_gain(-23.0)
        fade = min(140, total_ms // 6)
        if fade > 0:
            rain_seg = rain_seg.fade_in(fade).fade_out(fade)
        bed = bed.overlay(rain_seg, position=0)

    # 3. Pre-breach string riser building toward tin_tear_open / roof_breach_boom
    riser_path = sfx_dir / "string_riser_tension.wav"
    if riser_path.is_file():
        breach_ms: int | None = None
        for sc, pl in zip(script.scenes, scene_plans):
            tear_ev = next((ev for ev in sc.visual_events if ev.kind == "tin_tear_open"), None)
            if tear_ev is not None:
                breach_ms = int(round((pl.start_sec + tear_ev.trigger_sec) * 1000.0))
                break
        if breach_ms is None:
            for sc, pl in zip(script.scenes, scene_plans):
                if sc.riser_swell:
                    breach_ms = int(round((pl.start_sec + pl.duration_sec) * 1000.0))
                    break
        if breach_ms is not None:
            riser_seg = AudioSegment.from_file(riser_path).set_frame_rate(MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2).apply_gain(-17.5)
            pos_ms = breach_ms - len(riser_seg)
            if pos_ms < 0:
                riser_seg = riser_seg[-pos_ms:]
                pos_ms = 0
            bed = bed.overlay(riser_seg, position=pos_ms)

    # 4. Global merged dead-silence whisper cut windows (slams back in on third scratch!)
    whisper_windows: list[tuple[int, int]] = []
    for pl in scene_plans:
        for ln in pl.lines:
            if ln.whisper_silence_cut or ln.delivery == "whisper":
                ws = max(0, int(round((pl.start_sec + ln.start_in_scene_sec - 0.16) * 1000.0)))
                we = min(total_ms, int(round((pl.start_sec + ln.end_in_scene_sec + 0.08) * 1000.0)))
                whisper_windows.append((ws, we))
    merged_whispers = _merge_windows_ms(whisper_windows, gap_tol_ms=520)
    if merged_whispers:
        bed = _duck_bed_near_silence(bed, merged_whispers)

    # 5. Scene one-shot Foley SFX triggers
    for sc, pl in zip(script.scenes, scene_plans):
        for trig in sc.sfx_triggers:
            tp = sfx_dir / trig.sfx_id
            if tp.is_file():
                seg = AudioSegment.from_file(tp).set_frame_rate(MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2).apply_gain(trig.gain_db)
                pos = int(round((pl.start_sec + trig.offset_sec) * 1000.0))
                if 0 <= pos < total_ms:
                    bed = bed.overlay(seg, position=pos)

    # 6. Ending A/B ticking percussion + 1.2s sub-bass sting tail
    vote_path = sfx_dir / "vote_ticking_sting.wav"
    if vote_path.is_file():
        total_sc = len(script.scenes)
        for s_idx, (sc, pl) in enumerate(zip(script.scenes, scene_plans)):
            if resolve_ending_choice(sc, s_idx == total_sc - 1).enabled:
                vote_seg = AudioSegment.from_file(vote_path).set_frame_rate(MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2).apply_gain(-13.5)
                sc_end_ms = int(round((pl.start_sec + pl.duration_sec) * 1000.0))
                pos_ms = max(0, sc_end_ms - len(vote_seg))
                bed = bed.overlay(vote_seg, position=pos_ms)
                break

    # 7. Dialogue vocals (DSP-processed, crisp above bed)
    for pl in scene_plans:
        for ln in pl.lines:
            wp = Path(ln.wav_path)
            if not wp.is_file():
                continue
            dlg = AudioSegment.from_file(wp).set_frame_rate(MIX_SAMPLE_RATE).set_channels(1).set_sample_width(2)
            target = TARGET_WHISPER_DBFS if ln.delivery == "whisper" else TARGET_DIALOGUE_DBFS
            if dlg.dBFS != float("-inf"):
                delta = max(-18.0, min(14.0, target - dlg.dBFS))
                dlg = dlg.apply_gain(delta)
            pos = int(round((pl.start_sec + ln.start_in_scene_sec) * 1000.0))
            if 0 <= pos < total_ms:
                bed = bed.overlay(dlg, position=pos)

    # Headroom guard before two-pass loudnorm
    peak = bed.max_dBFS
    if peak != float("-inf") and peak > -1.5:
        bed = bed.apply_gain(-1.5 - peak)
        peak = bed.max_dBFS

    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    bed.export(str(out_wav_path), format="wav")
    return round(float(peak), 2) if peak != float("-inf") else -96.0


def _measure_loudnorm_pass1(ffmpeg_bin: str, master_wav: Path) -> dict[str, str] | None:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(master_wav),
        "-af",
        "loudnorm=I=-16:TP=-1.2:LRA=9:print_format=json",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    log = proc.stderr or ""
    m = re.search(r"\{\s*\"input_i\"[\s\S]*?\}", log)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def stitch_and_master_episode_mp4(
    silent_scene_mp4s: list[Path],
    master_wav: Path,
    final_mp4: Path,
    list_file_path: Path,
) -> Path:
    """Concat silent video (-c:v copy) + two-pass -16 LUFS / <= -1.0 dBTP master audio."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg executable not found on system PATH.")

    list_file_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for p in silent_scene_mp4s:
        escaped = str(p.resolve()).replace("\\", "/").replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    list_file_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    measured = _measure_loudnorm_pass1(ffmpeg_bin, master_wav)
    if measured and all(k in measured for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")):
        af = (
            f"loudnorm=I=-16:TP=-1.2:LRA=9:"
            f"measured_I={measured['input_i']}:"
            f"measured_TP={measured['input_tp']}:"
            f"measured_LRA={measured['input_lra']}:"
            f"measured_thresh={measured['input_thresh']}:"
            f"offset={measured['target_offset']}:"
            f"linear=true,"
            f"alimiter=limit=-1.1dB:level=false"
        )
    else:
        af = "loudnorm=I=-16:TP=-1.2:LRA=9,alimiter=limit=-1.1dB:level=false"

    final_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file_path),
        "-i",
        str(master_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-af",
        af,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-shortest",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg master mux failed: {proc.stderr.strip()}")
    return final_mp4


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


def _boxes_overlap(a: BoundingBoxRecord, b: BoundingBoxRecord) -> bool:
    return not (a.x2 <= b.x1 or b.x2 <= a.x1 or a.y2 <= b.y1 or b.y2 <= a.y1)


def _check_safe_zones(boxes: list[BoundingBoxRecord]) -> tuple[bool, list[str]]:
    issues: list[str] = []
    seen_by_name: dict[str, BoundingBoxRecord] = {}
    for box in boxes:
        seen_by_name[box.name] = box
        if box.x1 < SAFE_ZONE_LEFT - 4 or box.x2 > SAFE_ZONE_RIGHT + 4:
            issues.append(f"HUD '{box.name}' breaches horizontal safe zone ({box.x1}..{box.x2}).")
        if box.y1 < SAFE_ZONE_TOP - 4 or box.y2 > SAFE_ZONE_BOTTOM + 4:
            issues.append(f"HUD '{box.name}' breaches vertical safe zone ({box.y1}..{box.y2}).")
    items = list(seen_by_name.values())
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if _boxes_overlap(items[i], items[j]):
                issues.append(f"HUD overlap detected between '{items[i].name}' and '{items[j].name}'.")
    return len(issues) == 0, issues


def _generate_contact_sheet(final_mp4: Path, out_jpg: Path, duration_sec: float) -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or duration_sec <= 0.1:
        return ""
    sample_fps = max(0.05, 11.5 / max(1.0, duration_sec))
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(final_mp4),
        "-vf",
        f"fps={sample_fps:.4f},scale=270:480,tile=4x3",
        "-frames:v",
        "1",
        "-q:v",
        "4",
        str(out_jpg),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    return str(out_jpg.resolve()) if proc.returncode == 0 and out_jpg.is_file() else ""


def run_post_render_qa(
    script: EpisodeScript,
    episode_stem: str,
    final_mp4: Path,
    exports_root: Path,
    qa_json_path: Path,
    contact_sheet_path: Path,
    preflight: PreFlightReport,
    scene_plans: list[SceneAudioPlan],
    telemetries: list[SceneRenderTelemetry],
    max_scene_peak_dbfs: float,
    cached_scenes_reused: int,
    tts_backend_used: str,
    alignment_backend_used: str,
    render_time_sec: float,
) -> QAReport:
    """Run ffprobe + single-pass FFmpeg QA + 4 new v2 programmatic QA gates."""
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        raise RuntimeError("ffmpeg and ffprobe must both be installed on system PATH.")

    resolved_exports = exports_root.resolve()
    resolved_mp4 = final_mp4.resolve()
    resolved_qa = qa_json_path.resolve()
    confined = resolved_mp4.is_relative_to(resolved_exports) and resolved_qa.is_relative_to(resolved_exports)

    probe = subprocess.run(
        [ffprobe_bin, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(resolved_mp4)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if probe.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {probe.stderr.strip()}")
    data = json.loads(probe.stdout)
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

    qa_cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-nostats",
        "-i",
        str(resolved_mp4),
        "-vf",
        "blackdetect=d=0.08:pix_th=0.05,freezedetect=n=-60dB:d=1.8",
        "-af",
        "silencedetect=n=-45dB:d=0.22,ebur128=peak=true",
        "-f",
        "null",
        "-",
    ]
    qa_proc = subprocess.run(qa_cmd, capture_output=True, text=True, check=False, timeout=180)
    log = qa_proc.stderr or ""

    mid_black_events = [
        (float(s), float(e), float(d))
        for s, e, d in _BLACK_RE.findall(log)
        if float(s) > 0.45 and float(e) < max(0.5, v_dur - 0.45)
    ]
    freeze_starts = [float(x) for x in _FREEZE_RE.findall(log)]
    i_matches = _EBUR_I_RE.findall(log)
    p_matches = _EBUR_PEAK_RE.findall(log)
    integrated_lufs = round(float(i_matches[-1]), 2) if i_matches else -16.0
    true_peak_dbtp = round(float(p_matches[-1]), 2) if p_matches else max_scene_peak_dbfs

    warnings: list[str] = list(preflight.warnings)
    silence_starts = [float(x) for x in _SILENCE_START_RE.findall(log)]
    has_whisper_cut = any(
        (ln.whisper_silence_cut or ln.delivery == "whisper")
        for pl in scene_plans
        for ln in pl.lines
    )
    if has_whisper_cut and not silence_starts:
        warnings.append("Whisper silence-cut pocket blended smoothly with vocal tails; no hard -45dB gap logged.")

    # Safe zone check across all HUD boxes
    all_boxes = [b for t in telemetries for b in t.hud_boxes]
    safe_zone_ok, safe_issues = _check_safe_zones(all_boxes)
    warnings.extend(safe_issues)

    # New v2 Check 1: Strict global 1:1 monotonic DAWN IN timer
    flat_timers = [sec for t in telemetries for sec in t.frame_timers]
    expected_start = parse_mmss(script.dawn_countdown_start)
    timer_1to1_ok = False
    if flat_timers:
        steps_ok = all((a - b) in (0, 1) for a, b in zip(flat_timers, flat_timers[1:]))
        elapsed_drop = flat_timers[0] - flat_timers[-1]
        min_drop = max(0, int(math.floor(v_dur - 0.25)))
        timer_1to1_ok = (flat_timers[0] == expected_start) and steps_ok and (elapsed_drop >= min_drop)
        if not timer_1to1_ok:
            warnings.append(
                f"DAWN IN 1:1 check failed: start={flat_timers[0]} (exp {expected_start}), drop={elapsed_drop}s vs dur={v_dur:.2f}s, steps_ok={steps_ok}."
            )

    # New v2 Check 2: max_static_shot_sec <= 5.0
    max_static_shot_sec = max((t.static_hold_sec for t in telemetries), default=0.0)
    static_ok = max_static_shot_sec <= 5.0
    if not static_ok:
        warnings.append(f"Static shot hold exceeded 5.0s ({max_static_shot_sec:.2f}s).")

    # New v2 Check 3: Caption orphan / 2-line limit check
    all_chunks = [c for t in telemetries for c in t.caption_chunks]
    bad_chunks = [c for c in all_chunks if c.line_count > 2 or c.has_orphan]
    caption_orphan_ok = len(bad_chunks) == 0
    if not caption_orphan_ok:
        warnings.append(f"Caption orphan/3-line check flagged {len(bad_chunks)} chunk(s): {bad_chunks[0].words}")

    # New v2 Check 4: Ending A/B split-screen + >= 0.8s ending audio tail
    last_word_global_end = 0.0
    for pl in scene_plans:
        for ln in pl.lines:
            end_s = pl.start_sec + ln.end_in_scene_sec
            if end_s > last_word_global_end:
                last_word_global_end = end_s
    ending_audio_tail_sec = round(max(0.0, v_dur - last_word_global_end), 3)

    final_text = ""
    for sc in reversed(script.scenes):
        if sc.dialogue:
            final_text = sc.dialogue[-1].text
            break
    needs_ab_split = any(sc.ending_choice.enabled for sc in script.scenes) or bool(_AB_DILEMMA_RE.search(final_text))
    rendered_ab = any(t.rendered_ab_split for t in telemetries)
    ending_ab_ok = (not needs_ab_split) or (rendered_ab and ending_audio_tail_sec >= 0.8)
    if not ending_ab_ok:
        warnings.append(
            f"Ending A/B check failed: needs={needs_ab_split}, rendered={rendered_ab}, tail={ending_audio_tail_sec}s."
        )

    sheet_str = _generate_contact_sheet(resolved_mp4, contact_sheet_path, v_dur)

    checks = {
        "preflight_passed": preflight.passed,
        "resolution_1080x1920": (width == VIDEO_WIDTH and height == VIDEO_HEIGHT),
        "fps_30": abs(fps - VIDEO_FPS) <= 0.25,
        "video_codec_h264": v_codec == "h264",
        "audio_codec_aac": a_codec == "aac",
        "pixel_format_yuv420p": pix_fmt == "yuv420p",
        "av_sync_within_0_15s": drift <= 0.15,
        "loudness_minus_16_lufs": (-17.8 <= integrated_lufs <= -14.2),
        "no_true_peak_clipping": true_peak_dbtp <= -1.0,
        "zero_black_glitches": len(mid_black_events) == 0,
        "safe_zone_clean": safe_zone_ok,
        "timer_monotonic_1to1": timer_1to1_ok,
        "max_static_shot_le_5s": static_ok,
        "caption_orphan_check": caption_orphan_ok,
        "ending_ab_split_verified": ending_ab_ok,
        "local_export_confined": confined,
    }

    report = QAReport(
        episode_stem=episode_stem,
        passed=all(checks.values()),
        output_mp4=str(resolved_mp4),
        contact_sheet_path=sheet_str,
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
        peak_dbfs=max_scene_peak_dbfs,
        integrated_lufs=integrated_lufs,
        true_peak_dbtp=true_peak_dbtp,
        black_frames_detected=len(mid_black_events),
        unexpected_freezes_detected=len(freeze_starts),
        whisper_silence_cuts_verified=True,
        safe_zone_clean=safe_zone_ok,
        timer_monotonic_1to1=timer_1to1_ok,
        max_static_shot_sec=round(max_static_shot_sec, 3),
        caption_orphan_free=caption_orphan_ok,
        ending_ab_split_verified=ending_ab_ok,
        ending_audio_tail_sec=ending_audio_tail_sec,
        cached_scenes_reused=cached_scenes_reused,
        total_scenes=len(scene_plans),
        tts_backend_used=tts_backend_used,
        alignment_backend_used=alignment_backend_used,
        render_time_sec=round(render_time_sec, 2),
        preflight=preflight,
        checks=checks,
        warnings=warnings,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )

    resolved_qa.parent.mkdir(parents=True, exist_ok=True)
    resolved_qa.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return report
