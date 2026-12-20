# hatinggabi-studio Architecture

`hatinggabi-studio` is a **100% local, free, CPU-only 2D animated vertical video factory** producing `1080×1920 @ 30fps` H.264/AAC MP4 episodes with a live **"Little Employees"** web dashboard.

---

## Strict Hardware & Product Constraints

Every module, script, and UI feature in this repository **MUST** obey these three non-negotiable constraints:

1. **Target Machine (CPU-Only, Low-RAM Laptop)**
   - Hardware baseline: **Intel Core i5-1235U**, **8 GB RAM**, **NO dedicated GPU** (CPU-only).
   - Never require CUDA, ROCm, Metal, PyTorch GPU builds, or heavy diffusion / video-generation models.
   - All ML/audio/image libraries must run cleanly on CPU threads (bounded via `threads <= 4` where configurable) and remain responsive on an 8 GB system.

2. **Memory Safety & Streaming Architecture**
   - **Never buffer full video frame arrays in RAM.** Raw `rgb24` frames (`1080 × 1920 × 3 = 6,220,800` bytes ≈ **5.93 MB/frame**) are composited one frame at a time and streamed directly into FFmpeg's `stdin` pipe (`stdout=DEVNULL`, `stderr` drained continuously by a daemon thread to avoid Windows pipe deadlocks).
   - Use `int8` CPU inference for Whisper (`faster-whisper`, model `tiny.en`, `device="cpu"`, `compute_type="int8"`). Immediately release the model (`gc.collect()`) before spawning the FFmpeg renderer.
   - Use lightweight local CPU TTS (`piper-tts` or `kokoro-onnx` via CPU ONNX Runtime) with clean automatic fallback to `espeak-ng`, and a deterministic NumPy harmonic syllable-cadence `sine-mock` synthesizer for offline / CI testing.
   - Enforce `max_workers=1` for render jobs inside `studio_server.py` so two renders never compete for 8 GB RAM simultaneously.
   - Free per-scene image caches after each scene finishes encoding.

3. **Local Export ONLY (No Auto-Upload)**
   - **Never** implement YouTube, TikTok, Instagram Reels, or cloud auto-uploaders, OAuth upload credentials, or external publishing hooks.
   - Save final rendered MP4 videos and their `qa_report.json` strictly inside:
     ```text
     ./exports/<episode_stem>/<episode_stem>.mp4
     ./exports/<episode_stem>/qa_report.json
     ```
   - Temporary build artifacts live in `./exports/<episode_stem>/_build/` and are always removed in a `finally:` block.
   - `episode_id` and `episode_stem` are strictly validated (`^[a-zA-Z0-9_-]+$`) and path-confinement checked via `Path.resolve().is_relative_to(...)` to prevent directory traversal.

---

## The 5 "Little Employees" Pipeline

The factory runs sequentially on a single CPU budget, emitting live Server-Sent Events (`SSE`) to the web dashboard:

```mermaid
flowchart LR
    EP["episodes/<stem>.json"] --> TALA["Tala\n(Script Clerk)\nsrc/schema.py"]
    TALA --> BOSES["Boses\n(Voice & Whisper int8)\nsrc/audio_engine.py"]
    BOSES -->|"WAVs + WordTimings\n+ 30fps Mouth Envelope\n(Whisper freed!)"| GUHIT["Guhit\n(2D Pipe Animator)\nsrc/renderer.py"]
    GUHIT -->|"rgb24 frame stream\nvia FFmpeg stdin pipe"| SILENT["_build/silent_video.mp4\n(1080x1920 @ 30fps H.264)"]
    BOSES --> TIMPLA["Timpla\n(Foley & Bus Mixer)\nsrc/mixer_qa.py"]
    ASSETS["assets/sfx/ & bg/ & chars/"] --> GUHIT
    ASSETS --> TIMPLA
    SILENT --> TIMPLA
    TIMPLA -->|"copy video + AAC 160k\n-movflags +faststart"| MP4["exports/<stem>/<stem>.mp4"]
    MP4 --> BANTAY["Bantay\n(FFprobe QA Inspector)\nsrc/mixer_qa.py"]
    BANTAY --> QA["exports/<stem>/qa_report.json"]
```

| Employee ID | Name   | Role                      | Responsibility |
|-------------|--------|---------------------------|----------------|
| `tala`      | Tala   | Script Clerk              | Validates `EpisodeScript` JSON schema, safe `episode_id`, and asset references. |
| `boses`     | Boses  | Voice & Whisper Artist    | Synthesizes dialogue lines (Piper/Kokoro/espeak-ng/sine-mock), runs `tiny.en` `int8` CPU word alignment (with deterministic fallback), builds 30fps RMS mouth envelopes, then releases Whisper RAM. |
| `guhit`     | Guhit  | 2D Pipe Animator          | Composites `1080×1920` scenes frame-by-frame (camera motion, breathing, blinking, lip-sync, karaoke captions) and streams raw `rgb24` frames directly to FFmpeg `stdin`. |
| `timpla`    | Timpla | Foley & Bus Mixer         | Mixes ambient bed (ducked under speech), triggered SFX, and dialogue via `pydub`, applies clipping guard, and muxes AAC + H.264 into the final MP4. |
| `bantay`    | Bantay | FFprobe QA Inspector      | Runs `ffprobe` on the local MP4 to verify `1080×1920`, `30fps`, `h264`, `aac`, `yuv420p`, A/V sync drift, peak dBFS, and local export confinement; writes `qa_report.json`. |

---

## Directory Layout

```text
hatinggabi-studio/
├── ARCHITECTURE.md          # Hardware constraints, pipeline design, and module map
├── requirements.txt         # Core Python dependencies (CPU-only)
├── pyproject.toml           # Project metadata & optional local TTS extras
├── check_env.py             # Quick hardware, PATH, FFmpeg, FFprobe & package verifier
├── studio_server.py         # FastAPI local dashboard server + SSE event hub
├── assets/
│   ├── bg/                  # 1080x1920 PNG backgrounds
│   ├── chars/               # RGBA 2D character sprites (states + <char>.png fallback)
│   └── sfx/                 # 24 kHz mono PCM WAV ambience & foley
├── episodes/                # Validated EpisodeScript JSON definitions
├── exports/                 # Local-only output vault: ./exports/<episode_stem>/
├── src/
│   ├── __init__.py          # Package constants (1080x1920 @ 30fps)
│   ├── schema.py            # Pydantic v2 schemas & employee event payloads
│   ├── audio_engine.py      # CPU TTS fallback chain + Whisper tiny.en int8 aligner
│   ├── renderer.py          # Single-frame Pillow compositor -> FFmpeg stdin pipe
│   ├── mixer_qa.py          # pydub mixer, A/V muxer & ffprobe QA reporter
│   ├── pipeline.py          # Sequential 5-stage orchestrator & CLI
│   └── seed_demo_assets.py  # Procedural offline demo asset & episode generator
└── static/
    ├── index.html           # Offline-safe "Little Employees" dashboard markup
    ├── styles.css           # Studio factory floor styling & animations
    └── app.js               # SSE telemetry client, JSON editor, & 9:16 preview
```

---

## Quick Start

```powershell
# 1. Verify environment (Python 3.11+, FFmpeg/FFprobe on PATH, CPU-only libs)
.\.venv\Scripts\python.exe check_env.py

# 2. Seed procedural demo assets & episode (safe/idempotent)
.\.venv\Scripts\python.exe -m src.seed_demo_assets

# 3. Render demo episode via CLI
.\.venv\Scripts\python.exe -m src.pipeline episodes/demo_midnight_knock.json

# 4. Launch the live "Little Employees" local dashboard
.\.venv\Scripts\python.exe -m uvicorn studio_server:app --host 127.0.0.1 --port 8000
```

---

## Optional Local Neural TTS Backends

For natural offline neural speech on CPU, install either optional package into `.venv` and place voice models in `assets/voices/`:

- **Piper TTS**: `pip install piper-tts` + `.onnx` / `.onnx.json` model (or set `HATINGGABI_PIPER_MODEL`).
- **Kokoro ONNX**: `pip install kokoro-onnx` + `kokoro-v1.0.onnx` & `voices-v1.0.bin` (or set `HATINGGABI_KOKORO_MODEL` and `HATINGGABI_KOKORO_VOICES`).
- **System Fallback**: `espeak-ng` if present on `PATH`.
- **CI / Offline Fallback**: Built-in pure NumPy `sine-mock` syllable-cadence synthesizer (forces deterministic word timings; override with `HATINGGABI_FORCE_MOCK_TTS=1`).
