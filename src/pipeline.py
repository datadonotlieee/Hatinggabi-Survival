"""v2 Two-Gate, Scene-Cached, Continuous-Master Horror Shorts Pipeline & CLI.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
2. Memory safety & unlimited scaling:
   - Executes 5 Little Employees sequentially (`director` -> `sound_booth` ->
     `animator` -> `horror_mixer` -> `qa_inspector`).
   - Releases Kokoro ONNX session RAM before frame rendering begins.
   - Caches rendered silent scene MP4 chunks + `SceneRenderTelemetry` JSON in
     `./exports/_scene_cache/` keyed by SHA-256 content hash (`v3.0-horror-engine-v2`).
   - Builds one continuous cinema horror master WAV + two-pass `-16 LUFS` mux
     with zero video re-encode (`-c:v copy`).
3. Local export ONLY: Saves strictly inside `./exports/<stem>/`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable

from src.asset_forger import forge_episode_assets
from src.audio_engine import build_episode_audio_plan
from src.gdrive_sync import load_gdrive_settings, sync_export_to_gdrive
from src.mixer_qa import (
    mix_episode_master_audio,
    run_post_render_qa,
    stitch_and_master_episode_mp4,
)
from src.preflight_qa import run_preflight_qa
from src.renderer import (
    _build_night_pill_2x,
    _create_bottom_gradient,
    _create_flashlight_mask,
    _create_fog_texture,
    render_single_scene_silent_mp4,
)
from src.schema import (
    EmployeeEvent,
    EmployeeId,
    EmployeeStatus,
    EpisodeScript,
    QAReport,
    SceneAudioPlan,
    SceneRenderTelemetry,
    SceneSpec,
    prompt_art_filename,
    prompt_cutout_filename,
    sanitize_episode_stem,
)
from src.seed_demo_assets import ensure_demo_assets

EMPLOYEE_META: dict[EmployeeId, tuple[str, str]] = {
    "director": ("Director", "Storyboard Audit & Law 13"),
    "asset_artist": ("Asset Artist", "Procedural BG, Rig & Foley"),
    "sound_booth": ("Sound Booth", "Kokoro INT8 + Lexicon DSP"),
    "animator": ("2D Animator", "3-Plane Rig & Sub-Pixel Pipe"),
    "horror_mixer": ("Horror Mixer", "Continuous Bus & -16 LUFS"),
    "qa_inspector": ("QA Inspector", "v2 Gate 2 Signal & HUD QA"),
}

RENDER_CACHE_VERSION = "v6.0-universal-llm-animator"


def _emit(
    callback: Callable[[EmployeeEvent], None] | None,
    employee_id: EmployeeId,
    status: EmployeeStatus,
    progress: float,
    message: str,
    episode_stem: str,
) -> None:
    if not callback:
        return
    name, role = EMPLOYEE_META[employee_id]
    callback(
        EmployeeEvent(
            employee_id=employee_id,
            name=name,
            role=role,
            status=status,
            progress=max(0.0, min(100.0, progress)),
            message=message,
            episode_stem=episode_stem,
            timestamp=time.time(),
        )
    )


def _file_sig(path: Path) -> str:
    try:
        st = path.stat()
        return f"{path.name}:{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        return f"{path.name}:missing"


def _compute_scene_hash(
    script: EpisodeScript,
    scene: SceneSpec,
    plan: SceneAudioPlan,
    scene_index: int,
    is_last_scene: bool,
    assets_dir: Path,
    prev_tail_sig: str = "",
) -> str:
    file_sigs: list[str] = [_file_sig(assets_dir / "bg" / scene.background)]
    if scene.video_override:
        file_sigs.append(_file_sig(assets_dir / scene.video_override))
    for pr in (scene.image_prompt, scene.action_prompt, scene.ending_choice.panel_a_prompt, scene.ending_choice.panel_b_prompt):
        if pr and pr.strip():
            file_sigs.append(_file_sig(assets_dir / "generated" / prompt_art_filename(pr)))
    for dp in scene.dynamic_props:
        if dp.sprite_prompt and dp.sprite_prompt.strip():
            file_sigs.append(_file_sig(assets_dir / "generated" / prompt_cutout_filename(dp.sprite_prompt)))
    if prev_tail_sig:
        file_sigs.append(f"prev:{prev_tail_sig}")

    payload = {
        "cache_ver": RENDER_CACHE_VERSION,
        "night_number": script.night_number,
        "dawn_countdown_start": script.dawn_countdown_start,
        "caption_style": script.caption_style,
        "scene_index": scene_index,
        "is_last_scene": is_last_scene,
        "global_start_frame": plan.global_start_frame,
        "scene": scene.model_dump(),
        "plan_frames": plan.frame_count,
        "lines": [
            {
                "text": ln.text,
                "speaker": ln.speaker,
                "is_narrator": ln.is_narrator,
                "delivery": ln.delivery,
                "start": ln.start_in_scene_sec,
                "end": ln.end_in_scene_sec,
                "tts": ln.tts_backend,
                "words": [w.model_dump() for w in ln.words],
                "env_sum": round(sum(ln.mouth_envelope_30fps), 2),
                "red": ln.red_keywords,
                "cyan": ln.cyan_keywords,
                "amber": ln.amber_keywords,
            }
            for ln in plan.lines
        ],
        "assets": file_sigs,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def run_episode_pipeline(
    episode_path: Path,
    project_root: Path | None = None,
    on_event: Callable[[EmployeeEvent], None] | None = None,
    use_cache: bool = True,
) -> QAReport:
    """Execute the full v2 Two-Gate, scene-cached 1080x1920 @ 30fps horror pipeline."""
    t_start = time.perf_counter()
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    assets_dir = root / "assets"
    exports_root = root / "exports"
    cache_root = exports_root / "_scene_cache"
    episode_stem = sanitize_episode_stem(episode_path.stem)

    export_dir = (exports_root / episode_stem).resolve()
    if not export_dir.is_relative_to(exports_root.resolve()):
        raise ValueError(f"Unsafe export path outside exports/: {export_dir}")

    build_dir = export_dir / "_build"
    final_mp4 = export_dir / f"{episode_stem}.mp4"
    qa_json_path = export_dir / "qa_report.json"
    contact_sheet_path = export_dir / "qa_contact_sheet.jpg"

    export_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    active_emp: EmployeeId = "director"
    try:
        # 1. DIRECTOR — Storyboard parsing & dispatch
        active_emp = "director"
        _emit(on_event, "director", "working", 20.0, f"Auditing storyboard '{episode_path.name}'...", episode_stem)
        script = EpisodeScript.model_validate(json.loads(episode_path.read_text(encoding="utf-8")))
        _emit(
            on_event,
            "director",
            "done",
            100.0,
            f"Dispatched '{script.title}' ({len(script.scenes)} shots) -> Asset Artist.",
            episode_stem,
        )

        # 2. ASSET ARTIST — Universal procedural BG, character rig & Foley forger
        active_emp = "asset_artist"
        _emit(on_event, "asset_artist", "working", 10.0, "Scanning storyboard for missing BGs, rigs & Foley SFX...", episode_stem)
        forged = forge_episode_assets(
            script,
            assets_dir,
            on_progress=lambda pct, msg: _emit(on_event, "asset_artist", "working", pct, msg, episode_stem),
        )
        forged_count = sum(len(forged.get(k, [])) for k in ("bg", "chars", "sfx"))
        art_requested = len(forged.get("ai_art_requested", []))
        art_ready = len(forged.get("ai_art", []))
        art_failed = len(forged.get("ai_art_failed", []))
        if art_requested == 0:
            ai_art_status = "AI art OFF (no image prompts, art mode offline, or image provider offline) -> drawn art only."
        elif art_failed == 0:
            ai_art_status = f"{art_ready}/{art_requested} AI frames painted."
        else:
            ai_art_status = f"WARNING: only {art_ready}/{art_requested} AI frames painted -> {art_failed} shot(s) use drawn fallback."
        preflight = run_preflight_qa(script, assets_dir)
        if not preflight.passed:
            raise ValueError(f"Pre-Flight QA FAILED: {' | '.join(preflight.errors)}")
        _emit(
            on_event,
            "asset_artist",
            "done",
            100.0,
            f"{ai_art_status} Forged {forged_count} drawn asset(s); Gate 1 PASS ({preflight.total_words} words, {len(script.scenes)} shots).",
            episode_stem,
        )

        # 2. SOUND BOOTH — Kokoro INT8 + TTS Lexicon + Horror Vocal DSP
        active_emp = "sound_booth"
        _emit(on_event, "sound_booth", "working", 5.0, "Loading local zero-rate-limit voice booth...", episode_stem)
        scene_plans, tts_backend, align_backend = build_episode_audio_plan(
            script=script,
            build_dir=build_dir,
            voices_dir=assets_dir / "voices",
            on_progress=lambda pct, msg: _emit(on_event, "sound_booth", "working", pct, msg, episode_stem),
        )
        total_frames = sum(p.frame_count for p in scene_plans)
        _emit(
            on_event,
            "sound_booth",
            "done",
            100.0,
            f"Voices ready via '{tts_backend}' ({total_frames / 30.0:.2f}s / {total_frames} frames). ONNX freed.",
            episode_stem,
        )

        fog_tex = _create_fog_texture(seed=13 + script.night_number)
        flashlight_mask = _create_flashlight_mask()
        night_pill_img = _build_night_pill_2x(script.night_number)
        bottom_grad = _create_bottom_gradient()

        scene_silent_paths: list[Path] = []
        telemetries: list[SceneRenderTelemetry] = []
        cached_reused = 0
        total_scenes = len(script.scenes)

        # 3. 2D ANIMATOR — v4 3D-Horror 2.5D Multi-Plane Parallax + Whip/Zoom-Through Cuts
        active_emp = "animator"
        _emit(on_event, "animator", "working", 2.0, f"Rendering {total_scenes} v4 cinema shot(s) with 2.5D depth & whip/zoom transitions...", episode_stem)
        prev_tail_path: Path | None = None
        prev_tail_sig = ""
        for s_idx, (scene, plan) in enumerate(zip(script.scenes, scene_plans)):
            is_last = s_idx == total_scenes - 1
            sc_hash = _compute_scene_hash(script, scene, plan, s_idx, is_last, assets_dir, prev_tail_sig=prev_tail_sig)
            cached_silent = cache_root / f"{scene.scene_id}_{sc_hash}_silent.mp4"
            cached_tail = cache_root / f"{scene.scene_id}_{sc_hash}_tail.jpg"
            meta_json = cache_root / f"{scene.scene_id}_{sc_hash}_telemetry.json"

            if use_cache and cached_silent.is_file() and cached_silent.stat().st_size > 1000 and meta_json.is_file():
                cached_reused += 1
                scene_silent_paths.append(cached_silent)
                telemetries.append(SceneRenderTelemetry.model_validate(json.loads(meta_json.read_text(encoding="utf-8"))))
                prev_tail_path = cached_tail if cached_tail.is_file() else None
                prev_tail_sig = sc_hash
                pct = ((s_idx + 1) / float(total_scenes)) * 100.0
                _emit(on_event, "animator", "working", pct, f"Cache HIT on {scene.scene_id} [{sc_hash}] (0.0s!)", episode_stem)
                continue

            def _on_frame(done_f: int, total_f: int, _idx: int = s_idx, _sid: str = scene.scene_id) -> None:
                base = (_idx / float(total_scenes)) * 100.0
                span = (done_f / float(max(1, total_f))) * (100.0 / float(total_scenes))
                _emit(on_event, "animator", "working", base + span, f"{_sid}: piped frame {done_f}/{total_f}", episode_stem)

            tmp_silent = build_dir / f"{scene.scene_id}_{sc_hash}_silent.tmp.mp4"
            telem = render_single_scene_silent_mp4(
                script=script,
                scene=scene,
                plan=plan,
                scene_index=s_idx,
                is_last_scene=is_last,
                assets_dir=assets_dir,
                out_mp4_path=tmp_silent,
                fog_tex=fog_tex,
                flashlight_mask=flashlight_mask,
                night_pill_img=night_pill_img,
                bottom_grad=bottom_grad,
                on_frame_progress=_on_frame,
                prev_tail_path=prev_tail_path,
                out_tail_path=cached_tail,
            )
            os.replace(tmp_silent, cached_silent)
            meta_json.write_text(json.dumps(telem.model_dump()), encoding="utf-8")
            telemetries.append(telem)
            scene_silent_paths.append(cached_silent)
            prev_tail_path = cached_tail if cached_tail.is_file() else None
            prev_tail_sig = sc_hash

        # Crash-proof cache check: re-render any missing chunk into build_dir before stitch
        for s_idx, (scene, plan, sp) in enumerate(zip(script.scenes, scene_plans, scene_silent_paths)):
            if not sp.is_file() or sp.stat().st_size < 1000:
                fallback_mp4 = build_dir / f"recover_{s_idx:02d}_{scene.scene_id}_silent.mp4"
                _emit(on_event, "animator", "working", 98.0, f"Recovering missing chunk {scene.scene_id}...", episode_stem)
                render_single_scene_silent_mp4(
                    script=script,
                    scene=scene,
                    plan=plan,
                    scene_index=s_idx,
                    is_last_scene=(s_idx == total_scenes - 1),
                    assets_dir=assets_dir,
                    out_mp4_path=fallback_mp4,
                    fog_tex=fog_tex,
                    flashlight_mask=flashlight_mask,
                    night_pill_img=night_pill_img,
                    bottom_grad=bottom_grad,
                )
                scene_silent_paths[s_idx] = fallback_mp4

        del fog_tex, flashlight_mask, night_pill_img, bottom_grad
        gc.collect()
        _emit(
            on_event,
            "animator",
            "done",
            100.0,
            f"All {total_scenes} shot(s) ready ({cached_reused} cache hit(s), {total_scenes - cached_reused} rendered).",
            episode_stem,
        )

        # 4. HORROR MIXER — Continuous cinema mix + two-pass -16 LUFS master mux
        active_emp = "horror_mixer"
        _emit(on_event, "horror_mixer", "working", 20.0, "Mixing continuous drone (-20 dB), rain, riser, dead-silence cut & sting...", episode_stem)
        master_wav = build_dir / "master_mix.wav"
        peak_dbfs = mix_episode_master_audio(script, scene_plans, assets_dir, master_wav)

        concat_list = build_dir / "concat_list.txt"
        _emit(on_event, "horror_mixer", "working", 68.0, "Two-pass EBU R128 -16 LUFS / <=-1.0 dBTP master mux (-c:v copy)...", episode_stem)
        stitch_and_master_episode_mp4(scene_silent_paths, master_wav, final_mp4, concat_list)
        _emit(on_event, "horror_mixer", "done", 100.0, f"Mastered {final_mp4.name} locally (-16 LUFS target).", episode_stem)

        # 5. QA INSPECTOR — Gate 2 Expanded v2 Automated QA
        active_emp = "qa_inspector"
        _emit(on_event, "qa_inspector", "working", 30.0, "Running v2 Gate 2 QA (1:1 timer, shot rhythm, caption orphans, A/B split)...", episode_stem)
        elapsed = time.perf_counter() - t_start
        report = run_post_render_qa(
            script=script,
            episode_stem=episode_stem,
            final_mp4=final_mp4,
            exports_root=exports_root,
            qa_json_path=qa_json_path,
            contact_sheet_path=contact_sheet_path,
            preflight=preflight,
            scene_plans=scene_plans,
            telemetries=telemetries,
            max_scene_peak_dbfs=peak_dbfs,
            cached_scenes_reused=cached_reused,
            tts_backend_used=tts_backend,
            alignment_backend_used=align_backend,
            render_time_sec=elapsed,
        )
        verdict = "PASSED" if report.passed else "FAILED"
        report.ai_art_requested = art_requested
        report.ai_art_ready = art_ready
        report.ai_art_status = ai_art_status
        if art_requested == 0 or art_failed > 0:
            report.warnings.append(ai_art_status)
        qa_json_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")

        if load_gdrive_settings(root).enabled:
            _emit(on_event, "qa_inspector", "working", 92.0, "Backing up MP4 & QA report to Google Drive...", episode_stem)
            sync_files = [final_mp4, qa_json_path]
            if contact_sheet_path.is_file():
                sync_files.append(contact_sheet_path)
            synced, gd_url, gd_msg = sync_export_to_gdrive(
                project_root=root,
                episode_stem=episode_stem,
                files=sync_files,
                on_log=lambda m: _emit(on_event, "qa_inspector", "working", 96.0, m, episode_stem),
            )
            report.gdrive_synced = synced
            report.gdrive_url = gd_url
            report.gdrive_status = gd_msg
            qa_json_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")

        _emit(
            on_event,
            "qa_inspector",
            "done" if report.passed else "error",
            100.0,
            f"QA {verdict} in {elapsed:.1f}s | {report.integrated_lufs} LUFS | 1:1={report.timer_monotonic_1to1} | orphans={report.caption_orphan_free}",
            episode_stem,
        )
        return report
    except Exception as exc:
        _emit(on_event, active_emp, "error", 0.0, f"Error: {exc}", episode_stem)
        raise
    finally:
        if build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)
        gc.collect()


def _print_summary(report: QAReport) -> None:
    print("\n" + "=" * 68)
    print(f"  QA SUMMARY: {'PASSED' if report.passed else 'FAILED'} ({report.episode_stem})")
    print("=" * 68)
    print(f"  MP4 Output    : {report.output_mp4}")
    print(f"  Contact Sheet : {report.contact_sheet_path}")
    print(f"  Resolution    : {report.width}x{report.height} @ {report.fps} fps")
    print(f"  Codecs        : {report.video_codec} ({report.pixel_format}) / {report.audio_codec}")
    print(f"  Duration      : video={report.video_duration_sec}s | audio={report.audio_duration_sec}s | drift={report.av_sync_drift_sec}s")
    print(f"  Loudness      : {report.integrated_lufs} LUFS | True Peak: {report.true_peak_dbtp} dBTP")
    print(f"  v2 Gates      : timer_1to1={report.timer_monotonic_1to1} | max_static={report.max_static_shot_sec}s | orphan_free={report.caption_orphan_free} | ab_split={report.ending_ab_split_verified} (tail={report.ending_audio_tail_sec}s)")
    print(f"  Glitches      : black={report.black_frames_detected} | freezes={report.unexpected_freezes_detected} | safe_zone={report.safe_zone_clean}")
    print(f"  Cache Reuse   : {report.cached_scenes_reused}/{report.total_scenes} shot(s)")
    print(f"  TTS Backend   : {report.tts_backend_used}")
    print(f"  File Size     : {report.file_size_bytes / (1024 * 1024):.2f} MB | Time: {report.render_time_sec}s")
    if report.warnings:
        for w in report.warnings:
            print(f"  WARNING       : {w}")
    failed_checks = [k for k, v in report.checks.items() if not v]
    if failed_checks:
        print(f"  FAILED CHECKS : {', '.join(failed_checks)}")
    print("=" * 68)


def _cli() -> int:
    parser = argparse.ArgumentParser(
        prog="hatinggabi-studio",
        description="100% local, zero-rate-limit CPU-only v2 2D horror Shorts factory (1080x1920 @ 30fps).",
    )
    parser.add_argument("episode", nargs="?", default="episodes/night_05_manananggal_roof.json")
    parser.add_argument("--seed", action="store_true", help="Ensure v2 demo horror assets exist first.")
    parser.add_argument("--batch", action="store_true", help="Render ALL episodes in ./episodes/ sequentially.")
    parser.add_argument("--preflight-only", action="store_true", help="Run Gate 1 Pre-Flight QA only.")
    parser.add_argument("--no-cache", action="store_true", help="Force re-render all scenes ignoring hash cache.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    if args.seed:
        ensure_demo_assets(root)

    targets: list[Path]
    if args.batch:
        targets = sorted((root / "episodes").glob("*.json"))
    else:
        ep = Path(args.episode)
        targets = [ep if ep.is_absolute() else (root / ep).resolve()]

    if not targets:
        print("No episode JSON files found.")
        return 1

    if args.preflight_only:
        all_ok = True
        for ep_path in targets:
            script = EpisodeScript.model_validate(json.loads(ep_path.read_text(encoding="utf-8")))
            pf = run_preflight_qa(script, root / "assets")
            all_ok = all_ok and pf.passed
            print(f"[{'PASS' if pf.passed else 'FAIL'}] {ep_path.name} ({pf.total_words} words, ~{pf.estimated_duration_sec}s)")
            for err in pf.errors:
                print(f"   ERROR: {err}")
        return 0 if all_ok else 1

    def _print_event(ev: EmployeeEvent) -> None:
        print(f"[{ev.name:<12} | {ev.status:<7} | {ev.progress:5.1f}%] {ev.message}")

    any_failed = False
    for ep_path in targets:
        if not ep_path.is_file():
            print(f"ERROR: Episode not found: {ep_path}")
            any_failed = True
            continue
        report = run_episode_pipeline(
            episode_path=ep_path,
            project_root=root,
            on_event=_print_event,
            use_cache=not args.no_cache,
        )
        _print_summary(report)
        if not report.passed:
            any_failed = True

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(_cli())
