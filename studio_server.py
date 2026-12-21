"""FastAPI local studio server & live SSE hub for hatinggabi-studio v0.2.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
2. Memory safety & unlimited batch queue: Runs renders inside a single-worker
   ThreadPoolExecutor (`max_workers=1`) so multi-episode batches execute
   sequentially with flat RAM.
3. Local export ONLY: Serves only local `./exports/<episode_stem>/` MP4s,
   `qa_report.json`, and `qa_contact_sheet.jpg`. Zero auto-upload endpoints.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import shutil
import subprocess
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src import STUDIO_NAME, TARGET_FPS, TARGET_HEIGHT, TARGET_WIDTH, __version__
from src.ai_providers import load_ai_settings, masked_ai_status, save_ai_settings, test_ai_providers
from src.asset_forger import forge_episode_assets
from src.audio_engine import detect_tts_backend
from src.ffmpeg_locator import ensure_ffmpeg_on_path
from src.gdrive_sync import (
    get_oauth_status,
    load_gdrive_settings,
    save_client_secret_json,
    save_gdrive_settings,
    start_oauth_browser_flow,
    sync_export_to_gdrive,
)
from src.pipeline import EMPLOYEE_META, run_episode_pipeline
from src.preflight_qa import run_preflight_qa
from src.schema import (
    AISettings,
    EmployeeEvent,
    EmployeeId,
    EpisodeScript,
    GDriveSettings,
    StoryboardSubmission,
    sanitize_episode_stem,
)
from src.seed_demo_assets import ensure_demo_assets
from src.setup_models import ensure_kokoro_models
from src.storyboard_compiler import LAST_DIRECTOR_INFO, STORYBOARD_TEMPLATES, compile_storyboard

ensure_ffmpeg_on_path()

PROJECT_ROOT = Path(__file__).resolve().parent
EPISODES_DIR = PROJECT_ROOT / "episodes"
EXPORTS_DIR = PROJECT_ROOT / "exports"
ASSETS_DIR = PROJECT_ROOT / "assets"
STATIC_DIR = PROJECT_ROOT / "static"

EMPLOYEE_ORDER: tuple[EmployeeId, ...] = (
    "director",
    "asset_artist",
    "sound_booth",
    "animator",
    "horror_mixer",
    "qa_inspector",
)


def _binary_version(name: str) -> dict[str, str | bool]:
    path = shutil.which(name)
    if not path:
        return {"found": False, "path": "", "version": "missing"}
    try:
        proc = subprocess.run([path, "-version"], capture_output=True, text=True, timeout=8, check=False)
        out = proc.stdout or proc.stderr or ""
        line = out.splitlines()[0].strip() if out.splitlines() else ""
        return {"found": proc.returncode == 0, "path": path, "version": line}
    except Exception as exc:
        return {"found": False, "path": path, "version": str(exc)}


def _default_employees() -> dict[EmployeeId, dict[str, Any]]:
    now = time.time()
    return {
        emp_id: EmployeeEvent(
            employee_id=emp_id,
            name=name,
            role=role,
            status="idle",
            progress=0.0,
            message="Standing by at desk.",
            episode_stem=None,
            timestamp=now,
        ).model_dump()
        for emp_id, (name, role) in EMPLOYEE_META.items()
    }


class StudioState:
    """Thread-safe studio state + async SSE fan-out + sequential batch queue."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.employees: dict[EmployeeId, dict[str, Any]] = _default_employees()
        self.logs: deque[dict[str, Any]] = deque(maxlen=250)
        self.active_episode: str | None = None
        self.queue_pending: list[str] = []
        self.last_error: str | None = None
        self.last_completed: str | None = None
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hatinggabi-worker")

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def _broadcast(self, payload: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _push() -> None:
            dead: list[asyncio.Queue[dict[str, Any]]] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(payload)
                except asyncio.QueueFull:
                    try:
                        q.get_nowait()
                        q.put_nowait(payload)
                    except Exception:
                        dead.append(q)
            for q in dead:
                self._subscribers.discard(q)

        loop.call_soon_threadsafe(_push)

    def add_log(self, level: str, source: str, message: str) -> None:
        entry = {"timestamp": time.time(), "level": level, "source": source, "message": message}
        with self._lock:
            self.logs.append(entry)
        self._broadcast({"type": "log", "data": entry})

    def update_employee(self, event: EmployeeEvent) -> None:
        data = event.model_dump()
        with self._lock:
            self.employees[event.employee_id] = data
            entry = {
                "timestamp": event.timestamp,
                "level": "error" if event.status == "error" else "info",
                "source": event.name,
                "message": f"[{event.status.upper()} {event.progress:.0f}%] {event.message}",
            }
            self.logs.append(entry)
        self._broadcast({"type": "employee", "data": data})
        self._broadcast({"type": "log", "data": entry})

    def _reset_employees_locked(self, stem: str) -> None:
        now = time.time()
        for emp_id, (name, role) in EMPLOYEE_META.items():
            self.employees[emp_id] = EmployeeEvent(
                employee_id=emp_id,
                name=name,
                role=role,
                status="idle",
                progress=0.0,
                message=f"Queued for '{stem}'.",
                episode_stem=stem,
                timestamp=now,
            ).model_dump()

    def enqueue(self, stems: list[str]) -> list[str]:
        added: list[str] = []
        with self._lock:
            for s in stems:
                if s != self.active_episode and s not in self.queue_pending:
                    self.queue_pending.append(s)
                    added.append(s)
        self._broadcast({"type": "snapshot", "data": self.snapshot()})
        return added

    def pop_next_job(self) -> str | None:
        with self._lock:
            if not self.queue_pending:
                self.active_episode = None
                return None
            nxt = self.queue_pending.pop(0)
            self.active_episode = nxt
            self.last_error = None
            self._reset_employees_locked(nxt)
        self._broadcast({"type": "snapshot", "data": self.snapshot()})
        return nxt

    def finish_job(self, episode_stem: str, passed: bool, error: str | None = None) -> None:
        with self._lock:
            self.active_episode = None
            if error:
                self.last_error = error
            else:
                self.last_completed = episode_stem
            remaining = len(self.queue_pending)
        self._broadcast(
            {
                "type": "job_finished",
                "data": {
                    "episode_stem": episode_stem,
                    "passed": passed,
                    "error": error,
                    "queue_remaining": remaining,
                    "timestamp": time.time(),
                },
            }
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_episode": self.active_episode,
                "queue_pending": list(self.queue_pending),
                "last_completed": self.last_completed,
                "last_error": self.last_error,
                "employees": [self.employees[k] for k in EMPLOYEE_ORDER],
                "logs": list(self.logs)[-80:],
            }

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=150)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)


state = StudioState()
_worker_busy = threading.Lock()


def _drain_queue_worker() -> None:
    if not _worker_busy.acquire(blocking=False):
        return
    try:
        while True:
            stem = state.pop_next_job()
            if stem is None:
                break
            ep_path = (EPISODES_DIR / f"{stem}.json").resolve()
            if not ep_path.is_relative_to(EPISODES_DIR.resolve()) or not ep_path.is_file():
                state.add_log("error", "Studio", f"Missing episode file: {stem}.json")
                state.finish_job(stem, passed=False, error="Episode file missing")
                continue
            try:
                report = run_episode_pipeline(
                    episode_path=ep_path,
                    project_root=PROJECT_ROOT,
                    on_event=state.update_employee,
                    use_cache=True,
                )
                state.add_log(
                    "info",
                    "Studio",
                    f"Finished '{stem}' -> ./exports/{stem}/{stem}.mp4 (QA PASS={report.passed}, cache={report.cached_scenes_reused}/{report.total_scenes})",
                )
                state.finish_job(stem, passed=report.passed)
            except Exception as exc:
                state.add_log("error", "Studio", f"Render failed on '{stem}': {exc}")
                state.finish_job(stem, passed=False, error=str(exc))
    finally:
        _worker_busy.release()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    for d in (EPISODES_DIR, EXPORTS_DIR, ASSETS_DIR / "bg", ASSETS_DIR / "chars", ASSETS_DIR / "sfx", ASSETS_DIR / "voices", ASSETS_DIR / "overrides", STATIC_DIR):
        d.mkdir(parents=True, exist_ok=True)
    ensure_demo_assets(PROJECT_ROOT)
    state.bind_loop(asyncio.get_running_loop())
    state.add_log("info", "Studio", "hatinggabi-studio v0.2 online (Zero-rate-limit local Kokoro INT8 + scene cache).")
    yield
    state.executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title=STUDIO_NAME,
    version=__version__,
    description="100% local, zero-rate-limit, CPU-only 2D horror Shorts factory (1080x1920 @ 30fps).",
    lifespan=lifespan,
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/exports", StaticFiles(directory=str(EXPORTS_DIR)), name="exports")
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    kokoro_ready = ensure_kokoro_models(ASSETS_DIR / "voices", download_if_missing=False) is not None
    return {
        "studio": STUDIO_NAME,
        "version": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()}",
        "cpu_threads": os.cpu_count() or 1,
        "video_spec": {"width": TARGET_WIDTH, "height": TARGET_HEIGHT, "fps": TARGET_FPS},
        "constraints": {
            "cpu_only": True,
            "zero_rate_limits": True,
            "streaming_ffmpeg_stdin": True,
            "scene_hash_cache": True,
            "local_export_only": True,
            "max_concurrent_renders": 1,
        },
        "kokoro_models_ready": kokoro_ready,
        "tts_backend": detect_tts_backend(voices_dir=ASSETS_DIR / "voices"),
        "ffmpeg": _binary_version("ffmpeg"),
        "ffprobe": _binary_version("ffprobe"),
    }


@app.get("/api/state")
async def api_state() -> dict[str, Any]:
    return state.snapshot()


@app.get("/api/events")
async def api_events(request: Request) -> StreamingResponse:
    q = state.subscribe()

    async def _stream():
        try:
            yield f"data: {json.dumps({'type': 'snapshot', 'data': state.snapshot()})}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
        finally:
            state.unsubscribe(q)

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.get("/api/episodes")
async def api_list_episodes() -> list[dict[str, Any]]:
    EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for path in sorted(EPISODES_DIR.glob("*.json")):
        try:
            script = EpisodeScript.model_validate(json.loads(path.read_text(encoding="utf-8")))
            items.append(
                {
                    "stem": path.stem,
                    "episode_id": script.episode_id,
                    "title": script.title,
                    "night_number": script.night_number,
                    "continues_from_choice": script.continues_from_choice,
                    "scene_count": len(script.scenes),
                    "word_count": sum(len(ln.text.split()) for s in script.scenes for ln in s.dialogue),
                }
            )
        except Exception as exc:
            items.append({"stem": path.stem, "episode_id": path.stem, "title": f"[Invalid] {path.name}", "error": str(exc)})
    return items


@app.get("/api/episodes/{stem}")
async def api_get_episode(stem: str) -> dict[str, Any]:
    safe_stem = sanitize_episode_stem(stem)
    path = (EPISODES_DIR / f"{safe_stem}.json").resolve()
    if not path.is_relative_to(EPISODES_DIR.resolve()) or not path.is_file():
        raise HTTPException(status_code=404, detail=f"Episode '{safe_stem}' not found.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/episodes")
async def api_save_episode(script: EpisodeScript) -> dict[str, Any]:
    safe_stem = sanitize_episode_stem(script.episode_id)
    target = (EPISODES_DIR / f"{safe_stem}.json").resolve()
    if not target.is_relative_to(EPISODES_DIR.resolve()):
        raise HTTPException(status_code=400, detail="Invalid episode_id.")
    target.write_text(json.dumps(script.model_dump(), indent=2), encoding="utf-8")
    state.add_log("info", "Director", f"Saved script '{safe_stem}.json'.")
    return {"saved": True, "stem": safe_stem, "path": str(target)}


@app.post("/api/preflight")
async def api_preflight(script: EpisodeScript) -> dict[str, Any]:
    forge_episode_assets(script, ASSETS_DIR, allow_remote_art=False)
    report = run_preflight_qa(script, ASSETS_DIR)
    state.add_log(
        "info" if report.passed else "error",
        "Director",
        f"Pre-Flight {'PASS' if report.passed else 'FAIL'}: {report.total_words} words, ~{report.estimated_duration_sec}s",
    )
    return report.model_dump()


@app.get("/api/storyboard/templates")
async def api_storyboard_templates() -> list[dict[str, Any]]:
    return STORYBOARD_TEMPLATES


@app.post("/api/storyboard/compile")
async def api_storyboard_compile(sub: StoryboardSubmission) -> dict[str, Any]:
    script = compile_storyboard(sub, PROJECT_ROOT)
    forge_episode_assets(script, ASSETS_DIR, allow_remote_art=False)
    preflight = run_preflight_qa(script, ASSETS_DIR)
    return {
        "stem": sanitize_episode_stem(script.episode_id),
        "script": script.model_dump(),
        "preflight": preflight.model_dump(),
    }


@app.post("/api/storyboard/submit")
async def api_storyboard_submit(sub: StoryboardSubmission) -> dict[str, Any]:
    script = compile_storyboard(sub, PROJECT_ROOT)
    forge_episode_assets(script, ASSETS_DIR, allow_remote_art=False)
    preflight = run_preflight_qa(script, ASSETS_DIR)
    if not preflight.passed:
        raise HTTPException(status_code=422, detail=preflight.errors)

    safe_stem = sanitize_episode_stem(script.episode_id)
    target = (EPISODES_DIR / f"{safe_stem}.json").resolve()
    if not target.is_relative_to(EPISODES_DIR.resolve()):
        raise HTTPException(status_code=400, detail="Invalid generated episode_id.")
    target.write_text(json.dumps(script.model_dump(), indent=2), encoding="utf-8")

    added = state.enqueue([safe_stem])
    director_note = LAST_DIRECTOR_INFO.get("note", "")
    state.add_log(
        "warning" if director_note.startswith("WARNING") else "info",
        "Director",
        director_note,
    )
    state.add_log(
        "info",
        "Director",
        f"Compiled storyboard '{script.title}' ({len(script.scenes)} scenes, {preflight.total_words}w) -> Cage Office dispatched!",
    )
    state.executor.submit(_drain_queue_worker)
    return {
        "queued": added,
        "stem": safe_stem,
        "director_note": director_note,
        "script": script.model_dump(),
        "preflight": preflight.model_dump(),
    }


@app.post("/api/seed")
async def api_seed_assets() -> dict[str, Any]:
    created = ensure_demo_assets(PROJECT_ROOT)
    total = sum(len(v) for v in created.values())
    state.add_log("info", "Studio", f"Verified horror demo assets ({total} new file(s)).")
    return {"seeded": total, "files": created}


@app.post("/api/setup-voices")
async def api_setup_voices() -> dict[str, Any]:
    def _cb(msg: str) -> None:
        state.add_log("info", "Sound Booth", msg)

    res = await asyncio.to_thread(ensure_kokoro_models, ASSETS_DIR / "voices", _cb, True)
    return {"ready": res is not None, "backend": detect_tts_backend(voices_dir=ASSETS_DIR / "voices")}


@app.post("/api/render/{stem}")
async def api_render_episode(stem: str) -> dict[str, Any]:
    safe_stem = sanitize_episode_stem(stem)
    ep_path = (EPISODES_DIR / f"{safe_stem}.json").resolve()
    if not ep_path.is_relative_to(EPISODES_DIR.resolve()) or not ep_path.is_file():
        raise HTTPException(status_code=404, detail=f"Episode '{safe_stem}' not found.")
    added = state.enqueue([safe_stem])
    state.add_log("info", "Studio", f"Queued '{safe_stem}' (single-worker 8 GB RAM safe queue).")
    state.executor.submit(_drain_queue_worker)
    return {"queued": added, "active_episode": state.active_episode}


@app.post("/api/render-batch")
async def api_render_batch() -> dict[str, Any]:
    stems = [p.stem for p in sorted(EPISODES_DIR.glob("*.json"))]
    if not stems:
        raise HTTPException(status_code=404, detail="No episode JSON files found in ./episodes/.")
    added = state.enqueue(stems)
    state.add_log("info", "Studio", f"Queued batch series ({len(added)} episode(s)): {', '.join(added)}")
    state.executor.submit(_drain_queue_worker)
    return {"queued": added, "total_in_episodes": len(stems)}


@app.get("/api/exports")
async def api_list_exports() -> list[dict[str, Any]]:
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for folder in sorted(EXPORTS_DIR.iterdir(), reverse=True):
        if not folder.is_dir() or folder.name.startswith("_"):
            continue
        stem = folder.name
        mp4 = folder / f"{stem}.mp4"
        qa_path = folder / "qa_report.json"
        sheet = folder / "qa_contact_sheet.jpg"
        if not mp4.is_file() and not qa_path.is_file():
            continue
        qa_data: dict[str, Any] | None = None
        if qa_path.is_file():
            try:
                qa_data = json.loads(qa_path.read_text(encoding="utf-8"))
            except Exception:
                qa_data = None
        results.append(
            {
                "episode_stem": stem,
                "mp4_url": f"/exports/{stem}/{stem}.mp4" if mp4.is_file() else None,
                "qa_url": f"/exports/{stem}/qa_report.json" if qa_path.is_file() else None,
                "sheet_url": f"/exports/{stem}/qa_contact_sheet.jpg" if sheet.is_file() else None,
                "local_dir": f"./exports/{stem}/",
                "modified_ts": mp4.stat().st_mtime if mp4.is_file() else qa_path.stat().st_mtime,
                "qa_report": qa_data,
            }
        )
    results.sort(key=lambda r: float(r["modified_ts"]), reverse=True)
    return results


@app.get("/api/gdrive/status")
async def api_gdrive_status() -> dict[str, Any]:
    return {
        "settings": load_gdrive_settings(PROJECT_ROOT).model_dump(),
        "oauth": get_oauth_status(PROJECT_ROOT),
    }


@app.post("/api/gdrive/settings")
async def api_gdrive_save_settings(settings: GDriveSettings) -> dict[str, Any]:
    saved = save_gdrive_settings(PROJECT_ROOT, settings)
    state.add_log("info", "Studio", f"Google Drive settings updated (enabled={saved.enabled}, mode={saved.mode}).")
    return {"saved": True, "settings": saved.model_dump()}


@app.post("/api/gdrive/client-secret")
async def api_gdrive_client_secret(request: Request) -> dict[str, Any]:
    body = await request.json()
    raw = body.get("json_text", "") if isinstance(body, dict) else ""
    try:
        save_client_secret_json(PROJECT_ROOT, str(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    state.add_log("info", "Studio", "Saved Google OAuth Desktop client_secret.json locally.")
    return {"saved": True, "oauth": get_oauth_status(PROJECT_ROOT)}


@app.post("/api/gdrive/connect")
async def api_gdrive_connect() -> dict[str, Any]:
    try:
        res = start_oauth_browser_flow(PROJECT_ROOT)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    state.add_log("info", "Studio", "Opened browser for Google Drive OAuth sign-in.")
    return res


@app.post("/api/gdrive/sync/{stem}")
async def api_gdrive_sync_export(stem: str) -> dict[str, Any]:
    safe_stem = sanitize_episode_stem(stem)
    folder = (EXPORTS_DIR / safe_stem).resolve()
    if not folder.is_relative_to(EXPORTS_DIR.resolve()) or not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"Export '{safe_stem}' not found.")
    files = [
        folder / f"{safe_stem}.mp4",
        folder / "qa_report.json",
        folder / "qa_contact_sheet.jpg",
    ]
    synced, url, msg = await asyncio.to_thread(
        sync_export_to_gdrive,
        PROJECT_ROOT,
        safe_stem,
        files,
        True,
        lambda m: state.add_log("info", "Drive Sync", m),
    )
    qa_path = folder / "qa_report.json"
    if qa_path.is_file():
        try:
            qa_data = json.loads(qa_path.read_text(encoding="utf-8"))
            qa_data["gdrive_synced"] = synced
            qa_data["gdrive_url"] = url
            qa_data["gdrive_status"] = msg
            qa_path.write_text(json.dumps(qa_data, indent=2), encoding="utf-8")
        except Exception:
            pass
    return {"synced": synced, "url": url, "message": msg}


@app.get("/api/ai/status")
async def api_ai_status() -> dict[str, Any]:
    return masked_ai_status(PROJECT_ROOT)


@app.post("/api/ai/settings")
async def api_ai_save_settings(settings: AISettings) -> dict[str, Any]:
    save_ai_settings(PROJECT_ROOT, settings)
    st = masked_ai_status(PROJECT_ROOT)
    state.add_log("info", "Asset Artist", f"AI engine updated (mode={st['art_mode']}, llm={st['active_llm']}, img={st['active_image']}).")
    return {"saved": True, "status": st}


@app.post("/api/ai/test")
async def api_ai_test() -> dict[str, Any]:
    res = await asyncio.to_thread(test_ai_providers, PROJECT_ROOT)
    state.add_log("info", "Asset Artist", f"AI provider check: {res['checks']}")
    return res
