"""FastAPI local studio server & live SSE hub for hatinggabi-studio.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
2. Memory safety: Runs renders inside a single-worker ThreadPoolExecutor
   (`max_workers=1`) so two video jobs never overlap on 8 GB RAM.
3. Local export ONLY: Binds locally (`127.0.0.1:8000`) and serves only local
   `./exports/<episode_stem>/` MP4s and `qa_report.json` files. Zero cloud or
   social-media auto-upload endpoints exist anywhere in this server.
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
from src.audio_engine import WHISPER_COMPUTE_TYPE, WHISPER_MODEL_NAME, detect_tts_backend
from src.pipeline import EMPLOYEE_META, run_episode_pipeline
from src.schema import (
    EmployeeEvent,
    EmployeeId,
    EpisodeScript,
    sanitize_episode_stem,
)
from src.seed_demo_assets import ensure_demo_assets

PROJECT_ROOT = Path(__file__).resolve().parent
EPISODES_DIR = PROJECT_ROOT / "episodes"
EXPORTS_DIR = PROJECT_ROOT / "exports"
ASSETS_DIR = PROJECT_ROOT / "assets"
STATIC_DIR = PROJECT_ROOT / "static"


def _binary_version(name: str) -> dict[str, str | bool]:
    path = shutil.which(name)
    if not path:
        return {"found": False, "path": "", "version": "missing"}
    try:
        proc = subprocess.run([path, "-version"], capture_output=True, text=True, timeout=8, check=False)
        line = (proc.stdout or proc.stderr).splitlines()[0].strip() if (proc.stdout or proc.stderr) else ""
        return {"found": proc.returncode == 0, "path": path, "version": line}
    except Exception as exc:
        return {"found": False, "path": path, "version": str(exc)}


def _default_employees() -> dict[EmployeeId, dict[str, Any]]:
    now = time.time()
    out: dict[EmployeeId, dict[str, Any]] = {}
    for emp_id, (name, role) in EMPLOYEE_META.items():
        out[emp_id] = EmployeeEvent(
            employee_id=emp_id,
            name=name,
            role=role,
            status="idle",
            progress=0.0,
            message="Standing by on the studio floor.",
            episode_stem=None,
            timestamp=now,
        ).model_dump()
    return out


class StudioState:
    """Thread-safe state + async SSE fan-out for the 5 Little Employees."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.employees: dict[EmployeeId, dict[str, Any]] = _default_employees()
        self.logs: deque[dict[str, Any]] = deque(maxlen=200)
        self.active_episode: str | None = None
        self.last_error: str | None = None
        self.last_completed: str | None = None
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hatinggabi-worker")

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def _broadcast_threadsafe(self, payload: dict[str, Any]) -> None:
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
        entry = {
            "timestamp": time.time(),
            "level": level,
            "source": source,
            "message": message,
        }
        with self._lock:
            self.logs.append(entry)
        self._broadcast_threadsafe({"type": "log", "data": entry})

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
        self._broadcast_threadsafe({"type": "employee", "data": data})
        self._broadcast_threadsafe({"type": "log", "data": entry})

    def reset_for_job(self, episode_stem: str) -> bool:
        with self._lock:
            if self.active_episode is not None:
                return False
            self.active_episode = episode_stem
            self.last_error = None
            now = time.time()
            for emp_id, (name, role) in EMPLOYEE_META.items():
                self.employees[emp_id] = EmployeeEvent(
                    employee_id=emp_id,
                    name=name,
                    role=role,
                    status="idle",
                    progress=0.0,
                    message=f"Queued for '{episode_stem}'.",
                    episode_stem=episode_stem,
                    timestamp=now,
                ).model_dump()
        self._broadcast_threadsafe({"type": "snapshot", "data": self.snapshot()})
        return True

    def finish_job(self, episode_stem: str, passed: bool, error: str | None = None) -> None:
        with self._lock:
            self.active_episode = None
            if error:
                self.last_error = error
            else:
                self.last_completed = episode_stem
        payload = {
            "type": "job_finished",
            "data": {
                "episode_stem": episode_stem,
                "passed": passed,
                "error": error,
                "timestamp": time.time(),
            },
        }
        self._broadcast_threadsafe(payload)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_episode": self.active_episode,
                "last_completed": self.last_completed,
                "last_error": self.last_error,
                "employees": [self.employees[k] for k in ("tala", "boses", "guhit", "timpla", "bantay")],
                "logs": list(self.logs)[-80:],
            }

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=120)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)


state = StudioState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    for d in (EPISODES_DIR, EXPORTS_DIR, ASSETS_DIR / "bg", ASSETS_DIR / "chars", ASSETS_DIR / "sfx", STATIC_DIR):
        d.mkdir(parents=True, exist_ok=True)
    ensure_demo_assets(PROJECT_ROOT)
    state.bind_loop(asyncio.get_running_loop())
    state.add_log("info", "Studio", "hatinggabi-studio online (CPU-only, local export only).")
    yield
    state.executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(
    title=STUDIO_NAME,
    version=__version__,
    description="100% local, free, CPU-only 2D vertical video factory (1080x1920 @ 30fps).",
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
    return {
        "studio": STUDIO_NAME,
        "version": __version__,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.release()}",
        "cpu_threads": os.cpu_count() or 1,
        "video_spec": {"width": TARGET_WIDTH, "height": TARGET_HEIGHT, "fps": TARGET_FPS},
        "constraints": {
            "cpu_only": True,
            "streaming_ffmpeg_stdin": True,
            "whisper_model": f"{WHISPER_MODEL_NAME} ({WHISPER_COMPUTE_TYPE} cpu)",
            "local_export_only": True,
            "max_concurrent_renders": 1,
        },
        "tts_backend": detect_tts_backend(ASSETS_DIR / "voices"),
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
            init_payload = json.dumps({"type": "snapshot", "data": state.snapshot()})
            yield f"data: {init_payload}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
        finally:
            state.unsubscribe(q)

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/episodes")
async def api_list_episodes() -> list[dict[str, Any]]:
    EPISODES_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for path in sorted(EPISODES_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            script = EpisodeScript.model_validate(data)
            items.append(
                {
                    "stem": path.stem,
                    "episode_id": script.episode_id,
                    "title": script.title,
                    "subtitle": script.subtitle,
                    "scene_count": len(script.scenes),
                    "dialogue_count": sum(len(s.dialogue) for s in script.scenes),
                }
            )
        except Exception as exc:
            items.append(
                {
                    "stem": path.stem,
                    "episode_id": path.stem,
                    "title": f"[Invalid JSON] {path.name}",
                    "error": str(exc),
                    "scene_count": 0,
                    "dialogue_count": 0,
                }
            )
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
        raise HTTPException(status_code=400, detail="Invalid episode_id path.")
    target.write_text(json.dumps(script.model_dump(), indent=2), encoding="utf-8")
    state.add_log("info", "Tala", f"Saved episode script '{safe_stem}.json'.")
    return {"saved": True, "stem": safe_stem, "path": str(target)}


@app.post("/api/seed")
async def api_seed_assets() -> dict[str, Any]:
    created = ensure_demo_assets(PROJECT_ROOT)
    total = sum(len(v) for v in created.values())
    state.add_log("info", "Studio", f"Verified demo assets ({total} new file(s) generated).")
    return {"seeded": total, "files": created}


def _run_render_job(episode_path: Path, episode_stem: str) -> None:
    try:
        report = run_episode_pipeline(
            episode_path=episode_path,
            project_root=PROJECT_ROOT,
            on_event=state.update_employee,
        )
        state.add_log(
            "info",
            "Studio",
            f"Finished '{episode_stem}' -> ./exports/{episode_stem}/{episode_stem}.mp4 (QA passed={report.passed}).",
        )
        state.finish_job(episode_stem, passed=report.passed)
    except Exception as exc:
        state.add_log("error", "Studio", f"Render failed for '{episode_stem}': {exc}")
        state.finish_job(episode_stem, passed=False, error=str(exc))


@app.post("/api/render/{stem}")
async def api_render_episode(stem: str) -> dict[str, Any]:
    safe_stem = sanitize_episode_stem(stem)
    ep_path = (EPISODES_DIR / f"{safe_stem}.json").resolve()
    if not ep_path.is_relative_to(EPISODES_DIR.resolve()) or not ep_path.is_file():
        raise HTTPException(status_code=404, detail=f"Episode '{safe_stem}' not found.")

    if not state.reset_for_job(safe_stem):
        raise HTTPException(
            status_code=409,
            detail=f"Render already in progress for '{state.active_episode}'. Only 1 concurrent render is allowed on 8 GB RAM.",
        )

    state.add_log("info", "Studio", f"Dispatched the 5 Little Employees on '{safe_stem}'.")
    state.executor.submit(_run_render_job, ep_path, safe_stem)
    return {"started": True, "episode_stem": safe_stem}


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
                "local_dir": f"./exports/{stem}/",
                "modified_ts": mp4.stat().st_mtime if mp4.is_file() else qa_path.stat().st_mtime,
                "qa_report": qa_data,
            }
        )
    results.sort(key=lambda r: float(r["modified_ts"]), reverse=True)
    return results
