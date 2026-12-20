"""Sequential 5-stage CPU-only video factory orchestrator & CLI.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
2. Memory safety: Runs each of the 5 Little Employees strictly sequentially so
   Whisper `int8` RAM is freed before FFmpeg stdin-pipe rendering begins. Always
   removes temporary `_build/` files in a `finally:` block.
3. Local export ONLY: Saves final MP4 and `qa_report.json` strictly into
   `./exports/<episode_stem>/`. Never uploads to external platforms.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Callable

from src.audio_engine import (
    WHISPER_COMPUTE_TYPE,
    WHISPER_MODEL_NAME,
    build_episode_audio_plan,
)
from src.mixer_qa import mix_episode_audio, mux_video_and_audio, run_ffprobe_qa
from src.renderer import render_episode_to_silent_mp4
from src.schema import (
    EmployeeEvent,
    EmployeeId,
    EmployeeStatus,
    EpisodeScript,
    QAReport,
    sanitize_episode_stem,
)
from src.seed_demo_assets import ensure_demo_assets

EMPLOYEE_META: dict[EmployeeId, tuple[str, str]] = {
    "tala": ("Tala", "Script Clerk"),
    "boses": ("Boses", "Voice & Whisper Artist"),
    "guhit": ("Guhit", "2D Pipe Animator"),
    "timpla": ("Timpla", "Foley & Bus Mixer"),
    "bantay": ("Bantay", "FFprobe QA Inspector"),
}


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


def run_episode_pipeline(
    episode_path: Path,
    project_root: Path | None = None,
    on_event: Callable[[EmployeeEvent], None] | None = None,
) -> QAReport:
    """Execute the full local 1080x1920 @ 30fps render pipeline for one episode."""
    t_start = time.perf_counter()
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    assets_dir = root / "assets"
    exports_root = root / "exports"
    episode_stem = sanitize_episode_stem(episode_path.stem)

    export_dir = (exports_root / episode_stem).resolve()
    if not export_dir.is_relative_to(exports_root.resolve()):
        raise ValueError(f"Unsafe export directory resolved outside exports/: {export_dir}")

    build_dir = export_dir / "_build"
    silent_mp4 = build_dir / "silent_video.mp4"
    master_wav = build_dir / "master_audio.wav"
    final_mp4 = export_dir / f"{episode_stem}.mp4"
    qa_json_path = export_dir / "qa_report.json"

    export_dir.mkdir(parents=True, exist_ok=True)
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    active_emp: EmployeeId = "tala"
    try:
        # 1. TALA — Validate script JSON & paths
        active_emp = "tala"
        _emit(on_event, "tala", "working", 15.0, f"Validating {episode_path.name}...", episode_stem)
        raw_text = episode_path.read_text(encoding="utf-8")
        script = EpisodeScript.model_validate(json.loads(raw_text))
        if script.episode_id != episode_stem:
            _emit(
                on_event,
                "tala",
                "working",
                70.0,
                f"Using filename stem '{episode_stem}' (script id '{script.episode_id}').",
                episode_stem,
            )
        _emit(
            on_event,
            "tala",
            "done",
            100.0,
            f"Approved '{script.title}' ({len(script.scenes)} scene(s), 1080x1920 @ 30fps).",
            episode_stem,
        )

        # 2. BOSES — CPU TTS + Whisper tiny.en int8 word alignment
        active_emp = "boses"
        _emit(on_event, "boses", "working", 5.0, "Synthesizing dialogue & computing 30fps mouth envelopes...", episode_stem)
        scene_plans, tts_backend = build_episode_audio_plan(
            script=script,
            build_dir=build_dir,
            voices_dir=assets_dir / "voices",
            on_progress=lambda pct, msg: _emit(on_event, "boses", "working", pct, msg, episode_stem),
        )
        total_frames = sum(p.frame_count for p in scene_plans)
        total_sec = round(total_frames / 30.0, 2)
        _emit(
            on_event,
            "boses",
            "done",
            100.0,
            f"Audio ready via '{tts_backend}' ({total_sec:.2f}s / {total_frames} frames). Whisper freed.",
            episode_stem,
        )

        # 3. GUHIT — Single-frame 2D compositor streaming directly to FFmpeg stdin
        active_emp = "guhit"
        _emit(on_event, "guhit", "working", 2.0, "Opening FFmpeg rawvideo rgb24 stdin pipe...", episode_stem)
        render_episode_to_silent_mp4(
            script=script,
            scene_plans=scene_plans,
            assets_dir=assets_dir,
            out_mp4_path=silent_mp4,
            on_progress=lambda pct, msg: _emit(on_event, "guhit", "working", pct, msg, episode_stem),
        )
        _emit(
            on_event,
            "guhit",
            "done",
            100.0,
            f"Streamed {total_frames} frames to H.264 yuv420p (zero frame buffer backlog).",
            episode_stem,
        )

        # 4. TIMPLA — pydub bus mixing & fast A/V mux
        active_emp = "timpla"
        _emit(on_event, "timpla", "working", 20.0, "Mixing ambient rain, SFX cues, and dialogue bus...", episode_stem)
        _, peak_dbfs = mix_episode_audio(
            script=script,
            scene_plans=scene_plans,
            assets_dir=assets_dir,
            out_wav_path=master_wav,
        )
        _emit(on_event, "timpla", "working", 72.0, f"Peak {peak_dbfs:.2f} dBFS. Muxing AAC 160k + H.264 copy...", episode_stem)
        mux_video_and_audio(silent_mp4=silent_mp4, master_wav=master_wav, final_mp4=final_mp4)
        _emit(on_event, "timpla", "done", 100.0, f"Exported {final_mp4.name} locally.", episode_stem)

        # 5. BANTAY — FFprobe QA inspection & local report export
        active_emp = "bantay"
        _emit(on_event, "bantay", "working", 35.0, "Running ffprobe stream, codec, and A/V sync checks...", episode_stem)
        elapsed = time.perf_counter() - t_start
        report = run_ffprobe_qa(
            episode_stem=episode_stem,
            final_mp4=final_mp4,
            exports_root=exports_root,
            qa_json_path=qa_json_path,
            peak_dbfs=peak_dbfs,
            tts_backend_used=tts_backend,
            whisper_model=f"{WHISPER_MODEL_NAME} ({WHISPER_COMPUTE_TYPE} cpu)",
            render_time_sec=elapsed,
        )
        status_word = "PASSED" if report.passed else "FAILED"
        _emit(
            on_event,
            "bantay",
            "done" if report.passed else "error",
            100.0,
            f"QA {status_word} in {elapsed:.1f}s | {report.width}x{report.height}@{report.fps}fps | drift {report.av_sync_drift_sec*1000:.1f}ms",
            episode_stem,
        )
        return report
    except Exception as exc:
        _emit(on_event, active_emp, "error", 0.0, f"Error: {exc}", episode_stem)
        raise
    finally:
        # Always clean temporary _build/ files so exports/<stem>/ holds only MP4 + qa_report.json
        if build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)
        gc.collect()


def _cli() -> int:
    parser = argparse.ArgumentParser(
        prog="hatinggabi-studio",
        description="100% local CPU-only 2D animated vertical video factory (1080x1920 @ 30fps).",
    )
    parser.add_argument(
        "episode",
        nargs="?",
        default="episodes/demo_midnight_knock.json",
        help="Path to an EpisodeScript JSON file.",
    )
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Ensure procedural demo assets and demo episode exist before rendering.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    if args.seed:
        ensure_demo_assets(root)

    ep_path = Path(args.episode)
    if not ep_path.is_absolute():
        ep_path = (root / ep_path).resolve()
    if not ep_path.is_file():
        print(f"ERROR: Episode file not found: {ep_path}")
        return 1

    def _print_event(ev: EmployeeEvent) -> None:
        print(f"[{ev.name:<6} | {ev.status:<7} | {ev.progress:5.1f}%] {ev.message}")

    report = run_episode_pipeline(episode_path=ep_path, project_root=root, on_event=_print_event)
    print("\n" + "=" * 64)
    print(f"  QA SUMMARY: {'PASSED' if report.passed else 'FAILED'} ({report.episode_stem})")
    print("=" * 64)
    print(f"  MP4 Output   : {report.output_mp4}")
    print(f"  Resolution   : {report.width}x{report.height} @ {report.fps} fps")
    print(f"  Codecs       : {report.video_codec} ({report.pixel_format}) / {report.audio_codec}")
    print(f"  Duration     : video={report.video_duration_sec}s | audio={report.audio_duration_sec}s | drift={report.av_sync_drift_sec}s")
    print(f"  Peak Level   : {report.peak_dbfs} dBFS")
    print(f"  File Size    : {report.file_size_bytes / (1024 * 1024):.2f} MB")
    print(f"  TTS Backend  : {report.tts_backend_used}")
    print(f"  Render Time  : {report.render_time_sec}s")
    print("=" * 64)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
