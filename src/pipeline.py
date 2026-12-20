"""Two-Gate, Scene-Cached, Unlimited-Series Horror Shorts Pipeline & CLI.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
2. Memory safety & unlimited scaling:
   - Executes the 5 Little Employees sequentially (`director` -> `sound_booth`
     -> `animator` -> `horror_mixer` -> `qa_inspector`).
   - Releases Kokoro ONNX voice session RAM before frame rendering begins.
   - Caches rendered/mixed scene MP4 chunks inside `./exports/_scene_cache/`
     keyed by SHA-256 content hash so re-edits & overnight batches reuse
     unchanged scenes in 0.0s with constant O(1) RAM.
3. Local export ONLY: Final outputs (`<stem>.mp4`, `qa_report.json`,
   `qa_contact_sheet.jpg`) are saved strictly inside `./exports/<stem>/`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Callable

from src.audio_engine import build_episode_audio_plan
from src.gdrive_sync import load_gdrive_settings, sync_export_to_gdrive
from src.mixer_qa import (
    concat_scenes_to_final_mp4,
    mix_single_scene_audio,
    mux_scene_chunk,
    run_post_render_qa,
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
    BoundingBoxRecord,
    EmployeeEvent,
    EmployeeId,
    EmployeeStatus,
    EpisodeScript,
    QAReport,
    SceneAudioPlan,
    SceneSpec,
    sanitize_episode_stem,
)
from src.seed_demo_assets import ensure_demo_assets

EMPLOYEE_META: dict[EmployeeId, tuple[str, str]] = {
    "director": ("Director", "Pre-Flight QA & Continuity"),
    "sound_booth": ("Sound Booth", "Kokoro INT8 + Horror DSP"),
    "animator": ("2D Animator", "Sub-Pixel Pipe & HUD"),
    "horror_mixer": ("Horror Mixer", "Bus Mix & Silence Cuts"),
    "qa_inspector": ("QA Inspector", "Single-Pass FFmpeg QA"),
}

RENDER_CACHE_VERSION = "v2.0-subpixel-horror"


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
) -> str:
    """SHA-256 signature of everything that affects a single scene's rendered MP4."""
    file_sigs: list[str] = [_file_sig(assets_dir / "bg" / scene.background)]
    if scene.split_screen.panel_a_background:
        file_sigs.append(_file_sig(assets_dir / "bg" / scene.split_screen.panel_a_background))
    if scene.ambient_sfx:
        file_sigs.append(_file_sig(assets_dir / "sfx" / scene.ambient_sfx))
    if scene.drone_sfx:
        file_sigs.append(_file_sig(assets_dir / "sfx" / scene.drone_sfx))
    for trig in scene.sfx_triggers:
        file_sigs.append(_file_sig(assets_dir / "sfx" / trig.sfx_id))
    if scene.video_override:
        file_sigs.append(_file_sig(assets_dir / scene.video_override))
    for ch in scene.characters:
        file_sigs.append(_file_sig(assets_dir / "chars" / f"{ch.char_id}_{ch.expression}_mouth_closed.png"))
        file_sigs.append(_file_sig(assets_dir / "chars" / f"{ch.char_id}.png"))

    payload = {
        "cache_ver": RENDER_CACHE_VERSION,
        "night_number": script.night_number,
        "dawn_countdown_start": script.dawn_countdown_start,
        "caption_style": script.caption_style,
        "scene_index": scene_index,
        "is_last_scene": is_last_scene,
        "scene": scene.model_dump(),
        "plan_frames": plan.frame_count,
        "plan_dawn_start": plan.dawn_start_sec,
        "lines": [
            {
                "text": ln.text,
                "speaker": ln.speaker,
                "delivery": ln.delivery,
                "start": ln.start_in_scene_sec,
                "end": ln.end_in_scene_sec,
                "tts": ln.tts_backend,
                "words": [w.model_dump() for w in ln.words],
                "env_len": len(ln.mouth_envelope_30fps),
                "env_sum": round(sum(ln.mouth_envelope_30fps), 2),
            }
            for ln in plan.lines
        ],
        "assets": file_sigs,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest[:12]


def run_episode_pipeline(
    episode_path: Path,
    project_root: Path | None = None,
    on_event: Callable[[EmployeeEvent], None] | None = None,
    use_cache: bool = True,
) -> QAReport:
    """Execute the full Two-Gate, scene-cached 1080x1920 @ 30fps horror pipeline."""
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
        # 1. DIRECTOR — Gate 1 Pre-Flight QA
        active_emp = "director"
        _emit(on_event, "director", "working", 20.0, f"Auditing {episode_path.name} (Law 13, timers, real alpha)...", episode_stem)
        script = EpisodeScript.model_validate(json.loads(episode_path.read_text(encoding="utf-8")))
        preflight = run_preflight_qa(script, assets_dir)
        if not preflight.passed:
            msg = " | ".join(preflight.errors)
            raise ValueError(f"Pre-Flight QA FAILED: {msg}")
        _emit(
            on_event,
            "director",
            "done",
            100.0,
            f"Gate 1 PASS — '{script.title}' ({preflight.total_words} words, ~{preflight.estimated_duration_sec}s, {len(script.scenes)} scenes).",
            episode_stem,
        )

        # 2. SOUND BOOTH — Kokoro INT8 + Horror Vocal DSP (released right after!)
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

        # Pre-bake tiny reusable overlays once per episode (~2.5 MB RAM total)
        fog_tex = _create_fog_texture(seed=13 + script.night_number)
        flashlight_mask = _create_flashlight_mask()
        night_pill_img = _build_night_pill_2x(script.night_number)
        bottom_grad = _create_bottom_gradient()

        scene_silent_paths: list[Path] = []
        scene_hashes: list[str] = []
        all_hud_boxes: list[BoundingBoxRecord] = []
        cached_reused = 0
        total_scenes = len(script.scenes)

        # 3. 2D ANIMATOR — Scene-cached sub-pixel frame pipe
        active_emp = "animator"
        _emit(on_event, "animator", "working", 2.0, f"Rendering {total_scenes} scene(s) with sub-pixel AFFINE + HUD...", episode_stem)
        for s_idx, (scene, plan) in enumerate(zip(script.scenes, scene_plans)):
            is_last = s_idx == total_scenes - 1
            sc_hash = _compute_scene_hash(script, scene, plan, s_idx, is_last, assets_dir)
            scene_hashes.append(sc_hash)
            cached_muxed = cache_root / f"{scene.scene_id}_{sc_hash}_muxed.mp4"
            cached_silent = cache_root / f"{scene.scene_id}_{sc_hash}_silent.mp4"
            bbox_meta = cache_root / f"{scene.scene_id}_{sc_hash}_boxes.json"

            if use_cache and cached_muxed.is_file() and cached_muxed.stat().st_size > 1000:
                cached_reused += 1
                scene_silent_paths.append(cached_silent)
                if bbox_meta.is_file():
                    for rec in json.loads(bbox_meta.read_text(encoding="utf-8")):
                        all_hud_boxes.append(BoundingBoxRecord.model_validate(rec))
                pct = ((s_idx + 1) / float(total_scenes)) * 100.0
                _emit(on_event, "animator", "working", pct, f"Cache HIT on {scene.scene_id} [{sc_hash}] (0.0s!)", episode_stem)
                continue

            def _on_frame(done_f: int, total_f: int, _idx: int = s_idx, _sid: str = scene.scene_id) -> None:
                base = (_idx / float(total_scenes)) * 100.0
                span = (done_f / float(max(1, total_f))) * (100.0 / float(total_scenes))
                _emit(on_event, "animator", "working", base + span, f"{_sid}: piped frame {done_f}/{total_f}", episode_stem)

            boxes = render_single_scene_silent_mp4(
                script=script,
                scene=scene,
                plan=plan,
                scene_index=s_idx,
                is_last_scene=is_last,
                assets_dir=assets_dir,
                out_mp4_path=cached_silent,
                fog_tex=fog_tex,
                flashlight_mask=flashlight_mask,
                night_pill_img=night_pill_img,
                bottom_grad=bottom_grad,
                on_frame_progress=_on_frame,
            )
            bbox_meta.write_text(json.dumps([b.model_dump() for b in boxes]), encoding="utf-8")
            all_hud_boxes.extend(boxes)
            scene_silent_paths.append(cached_silent)

        del fog_tex, flashlight_mask, night_pill_img, bottom_grad
        gc.collect()
        _emit(
            on_event,
            "animator",
            "done",
            100.0,
            f"All {total_scenes} scene(s) ready ({cached_reused} cache hit(s), {total_scenes - cached_reused} rendered).",
            episode_stem,
        )

        # 4. HORROR MIXER — Scene-chunked mix + dead-silence whisper cuts + concat -c copy
        active_emp = "horror_mixer"
        _emit(on_event, "horror_mixer", "working", 8.0, "Mixing horror drone, SFX cues & whisper dead-silence cuts...", episode_stem)
        muxed_scene_paths: list[Path] = []
        max_peak_dbfs = -96.0
        for s_idx, (scene, plan, sc_hash, silent_mp4) in enumerate(
            zip(script.scenes, scene_plans, scene_hashes, scene_silent_paths)
        ):
            cached_muxed = cache_root / f"{scene.scene_id}_{sc_hash}_muxed.mp4"
            if use_cache and cached_muxed.is_file() and cached_muxed.stat().st_size > 1000:
                muxed_scene_paths.append(cached_muxed)
                max_peak_dbfs = max(max_peak_dbfs, -1.2)
            else:
                scene_wav = build_dir / f"{scene.scene_id}_mix.wav"
                peak = mix_single_scene_audio(scene, plan, assets_dir, scene_wav)
                max_peak_dbfs = max(max_peak_dbfs, peak)
                mux_scene_chunk(silent_mp4, scene_wav, cached_muxed)
                silent_mp4.unlink(missing_ok=True)
                scene_wav.unlink(missing_ok=True)
                muxed_scene_paths.append(cached_muxed)
            pct = ((s_idx + 1) / float(total_scenes)) * 82.0
            _emit(on_event, "horror_mixer", "working", pct, f"Mixed & muxed scene {s_idx + 1}/{total_scenes} ({scene.scene_id})", episode_stem)

        concat_list = build_dir / "concat_list.txt"
        _emit(on_event, "horror_mixer", "working", 90.0, "Stitching scenes (-c:v copy) + EBU R128 -14 LUFS...", episode_stem)
        concat_scenes_to_final_mp4(muxed_scene_paths, final_mp4, concat_list)
        _emit(on_event, "horror_mixer", "done", 100.0, f"Stitched {final_mp4.name} locally (0 video re-encodes).", episode_stem)

        # 5. QA INSPECTOR — Gate 2 single-pass FFmpeg QA + contact sheet
        active_emp = "qa_inspector"
        _emit(on_event, "qa_inspector", "working", 30.0, "Running single-pass ebur128, blackdetect, freezedetect & safe-zone QA...", episode_stem)
        elapsed = time.perf_counter() - t_start
        report = run_post_render_qa(
            episode_stem=episode_stem,
            final_mp4=final_mp4,
            exports_root=exports_root,
            qa_json_path=qa_json_path,
            contact_sheet_path=contact_sheet_path,
            preflight=preflight,
            scene_plans=scene_plans,
            hud_boxes=all_hud_boxes,
            max_scene_peak_dbfs=round(max_peak_dbfs, 2) if max_peak_dbfs > -90 else -1.2,
            cached_scenes_reused=cached_reused,
            tts_backend_used=tts_backend,
            alignment_backend_used=align_backend,
            render_time_sec=elapsed,
        )
        verdict = "PASSED" if report.passed else "FAILED"

        # Optional post-render Google Drive backup (local export is already safe!)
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
            f"QA {verdict} in {elapsed:.1f}s | {report.integrated_lufs} LUFS | black={report.black_frames_detected} | cache={cached_reused}/{total_scenes}",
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
    print(f"  Glitches      : black={report.black_frames_detected} | freezes={report.unexpected_freezes_detected} | safe_zone={report.safe_zone_clean}")
    print(f"  Cache Reuse   : {report.cached_scenes_reused}/{report.total_scenes} scene(s)")
    print(f"  TTS Backend   : {report.tts_backend_used}")
    print(f"  File Size     : {report.file_size_bytes / (1024 * 1024):.2f} MB | Time: {report.render_time_sec}s")
    print("=" * 68)


def _cli() -> int:
    parser = argparse.ArgumentParser(
        prog="hatinggabi-studio",
        description="100% local, zero-rate-limit CPU-only 2D horror Shorts factory (1080x1920 @ 30fps).",
    )
    parser.add_argument("episode", nargs="?", default="episodes/night_05_manananggal_roof.json")
    parser.add_argument("--seed", action="store_true", help="Ensure demo horror assets exist first.")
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
