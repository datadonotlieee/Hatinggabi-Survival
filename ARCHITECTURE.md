# hatinggabi-studio Architecture (`v0.3.0` — Universal 6-Worker 2.5D Graphic-Novel Edition)

`hatinggabi-studio` is a **100% local-compositing, free, CPU-only horror Shorts factory** producing `1080×1920 @ 30fps` H.264/AAC MP4 episodes (*Hatinggabi Survival*) with **6 "Little Employees"** (`Director → Asset Artist → Sound Booth → 2D Animator → Horror Mixer → QA Inspector`), **optional free-tier AI Dark Graphic-Novel art & LLM Cinematographer**, a **full-body 2.5D Noir offline fallback**, and a **Two-Gate QA System**.

- **Zero GPU / 8 GB RAM Safe:** Never installs PyTorch, CUDA, or local diffusion models. Optional free-tier LLM (`Gemini` / `Groq` / `Cloudflare`) and image APIs (`Cloudflare FLUX.1-schnell` / `Hugging Face Router FLUX.1-schnell` / `AI Horde`) run strictly via Python stdlib `urllib.request`, caching 1080×1920 noir-graded illustrations under `assets/generated/` (gitignored).
- **2.5D Cinema Motion Engine:** Composites sub-pixel AVX2 parallax camera (`slow_push_in`, `crash_zoom`, `dutch_tilt`, `pan_tilt_up`, `handheld_tremor`, `impact_shakes`), depth-of-field rack focus, shallow close-up blur, breathing horror vignette, scrolling fog/rain, context-matched Ending A/B split-screen, and borderless semantic captions.
- **Full-Body Grounded Offline Fallback:** `src/char_rig.py` renders full-body survivors (trousers, boots, contact shadows, distinct male/female coat palettes) and Philippine folklore entities (digitigrade hooved Tikbalang, asymmetric winged Manananggal, Kapre, White Lady, Tiyanak, Aswang, Duwende).

---

## Strict Hardware & Product Constraints

Every module, script, and dashboard control in this repository **MUST** obey these three non-negotiable constraints:

1. **Target Machine (CPU-Only, Low-RAM Laptop)**
   - Hardware baseline: **Intel Core i5-1235U**, **8 GB RAM**, **NO dedicated GPU** (CPU-only).
   - Never require CUDA, ROCm, Metal, PyTorch GPU builds, or heavy local diffusion models.
   - Worker threads are capped (`cpu_threads <= 4`, FFmpeg `-threads 4`, server `max_workers=1`) to prevent RAM spikes and thermal throttling during overnight multi-episode batch queues.
   - **Windows 11 Smart App Control safe:** Uses Microsoft-signed **`onnxruntime`** (`kokoro-onnx` `int8` + optional `onnx-asr`), **Pillow**, **NumPy**, and **FFmpeg** instead of unsigned `ctranslate2` (`faster-whisper`).

2. **Memory Safety, Zero Rate Limits & Unlimited Scaling**
   - **Zero frame buffers in RAM:** Raw `1080×1920` `rgb24` frames (`~5.93 MB/frame`) are composited one frame at a time and streamed directly into FFmpeg's `stdin` pipe (`stdout=DEVNULL`, `stderr` drained continuously by a daemon thread to avoid Windows pipe deadlocks).
   - **Scene-chunked `O(1)` RAM mixing & caching:** Each scene is rendered and mixed independently, cached by SHA-256 content hash inside `./exports/_scene_cache/`, and stitched with **`ffmpeg -f concat -c copy`** (zero video re-encode during stitching; flat RAM even on 30–60+ minute compilations!).
   - **Zero-rate-limit local neural TTS:** Primary voice engine is **Apache-2.0 `kokoro-onnx` (`kokoro-v1.0.int8.onnx`, ~88 MB)** on CPU `onnxruntime` (blended `am_adam`+`bm_george` narrator + `af_nicole` breathy whisper) followed by FFmpeg Horror Baritone / Urgent / Panic-Whisper DSP.
     - Automatically includes a Smart-App-Control-safe pure-Python CMUdict (`pronouncing`) + Philippine Folklore IPA phonemizer fallback if `espeak-ng.dll` is blocked by OS Code Integrity policy.
     - Clean offline/CI fallback to pure NumPy `sine-mock` when weights are absent or `HATINGGABI_FORCE_MOCK_TTS=1`.
     - Optional `edge-tts` (`tts_engine: "edge"`) is strictly opt-in and never required.
   - ONNX voice sessions are explicitly freed (`gc.collect()`) before the 2D frame renderer starts.

3. **Local-First Export + Optional Private Google Drive Backup (No Social Auto-Upload)**
   - **Never** implement YouTube, TikTok, or Instagram Reels social auto-uploaders.
   - Always save final rendered MP4 videos, `qa_report.json`, and `qa_contact_sheet.jpg` strictly inside:
     ```text
     ./exports/<episode_stem>/<episode_stem>.mp4
     ./exports/<episode_stem>/qa_report.json
     ./exports/<episode_stem>/qa_contact_sheet.jpg
     ```
   - Optional user-enabled **Google Drive post-render backup** (`src/gdrive_sync.py`) supports both locally mounted **Google Drive for Desktop** folders and direct **Google Drive API v3 OAuth** (`drive.file` scope, 4 MB resumable streaming uploads).
   - `episode_id` and `episode_stem` are strictly validated (`^[a-zA-Z0-9_-]+$`) and path-confinement checked via `Path.resolve().is_relative_to(...)`.
   - `src/ffmpeg_locator.py` automatically discovers WinGet/Registry `ffmpeg` and `ffprobe` binaries even when an older terminal session has a stale `PATH`.

---

## The 5 "Little Employees" Two-Gate Horror Factory

```mermaid
flowchart LR
    EP["episodes/<stem>.json"] --> DIR["1. Director\n(Gate 1 Pre-Flight QA)\nsrc/preflight_qa.py"]
    DIR -->|"Law 13, Word Cap,\nMonotonic MM:SS,\nReal-Alpha PNGs"| VOICE["2. Sound Booth\n(Kokoro INT8 + DSP)\nsrc/audio_engine.py"]
    VOICE -->|"DSP WAVs + WordTimings\n+ 30fps RMS Envelope\n(ONNX freed!)"| ANIM["3. 2D Animator\n(Sub-Pixel AFFINE +\nFog/Flashlight/HUD)\nsrc/renderer.py"]
    ANIM -->|"rgb24 -> FFmpeg stdin\n(Scene Hash Cache)"| MIX["4. Horror Mixer\n(Scene-Chunked Bus +\nWhisper Silence Cut +\nconcat -c copy + LUFS)\nsrc/mixer_qa.py"]
    MIX --> MP4["exports/<stem>/<stem>.mp4"]
    MP4 --> QA["5. QA Inspector\n(Gate 2 Single-Pass FFmpeg\nblack/freeze/silence/ebur128\n+ Safe-Zone + Sheet)\nsrc/mixer_qa.py"]
    QA --> REPORT["qa_report.json +\nqa_contact_sheet.jpg"]
```

| Employee ID    | Name         | Responsibility |
|----------------|--------------|----------------|
| `director`     | Director     | Validates `EpisodeScript`, Law 13 `"Since you chose [A/B]..."` spoken bridge, word caps, monotonic `MM:SS` `DAWN IN` timers, asset confinement, and fake-transparency RGBA PNG detection. |
| `sound_booth`  | Sound Booth  | Synthesizes neural speech via Apache-2.0 `kokoro-onnx` `int8` (zero rate limits), applies Horror Baritone / Urgent / Panic-Whisper FFmpeg DSP, computes clause-locked verbatim word timings & 30fps mouth envelopes, then releases RAM. |
| `animator`     | 2D Animator  | Renders `1080×1920 @ 30fps` with sub-pixel `Pillow AFFINE` sway/squash-and-stretch/lunge, NumPy scrolling fog & flashlight beam, 2.5D impact flash + RGB split, frozen Panel A / active Panel B split-screen, `2×` supersampled `● NIGHT X` + ticking `DAWN IN` HUD, and 3-color verbatim captions — streaming straight to FFmpeg `stdin` with scene caching & optional local `video_override` MP4 splicing. |
| `horror_mixer` | Horror Mixer | Mixes per-scene `-22 dB` horror drone, ducked rain ambience, SFX triggers, and hard dead-silence cuts right before whispered lines; stitches cached scenes via `ffmpeg -f concat -c copy` with `-14 LUFS` EBU R128 loudness normalization. |
| `qa_inspector` | QA Inspector | Single-pass FFmpeg analysis (`ebur128`, `blackdetect`, `freezedetect`, `silencedetect`), `ffprobe` codec/sync validation, deterministic 9:16 Safe-Zone & HUD collision verification, and `qa_contact_sheet.jpg` (`4×3` grid). |

---

## Signature Visual & Audio Rules

- **9:16 Safe-Zone Envelope:** All HUD pills, `DAWN IN` timer/bar, and captions stay inside `x: 56..916`, `y: 148..1688` (clearing YouTube Shorts / TikTok right-side buttons and bottom metadata overlay).
- **3-Color Verbatim Captions:**
  - **Bone White (`#F8FAFC`)** — normal spoken words
  - **Torch Gold (`#FFD166`)** — currently spoken word
  - **Horror Crimson (`#FF4757`)** — scripted `red_keywords` / `*emphasis*` threat words
- **Dead-Silence Whisper Cut:** Any line marked `"delivery": "whisper"` or `"whisper_silence_cut": true` drops both the `-22 dB` drone and ambience bed to `-96 dB` dead silence starting `180 ms` before the whisper hits.
- **Local `video_override` Hook:** Drop any `.mp4` inside `assets/overrides/` and reference it from a scene's `video_override` field; the renderer streams it frame-by-frame and composites the live HUD, timer, and captions seamlessly on top.

---

## CLI & Batch Series Commands

```powershell
# 1. Verify CPU-only environment, FFmpeg/FFprobe PATH, and Kokoro INT8 weights
.\.venv\Scripts\python.exe check_env.py

# 2. One-time download of Apache-2.0 Kokoro-82M INT8 weights (~115 MB total)
.\.venv\Scripts\python.exe -m src.setup_models

# 3. Seed procedural horror assets & sample episodes (demo + Night 5 flagship)
.\.venv\Scripts\python.exe -m src.seed_demo_assets

# 4. Pre-Flight QA only (< 150 ms)
.\.venv\Scripts\python.exe -m src.pipeline episodes/night_05_manananggal_roof.json --preflight-only

# 5. Render single episode (uses scene hash cache for instant re-edits)
.\.venv\Scripts\python.exe -m src.pipeline episodes/night_05_manananggal_roof.json

# 6. Render all episodes in ./episodes/ sequentially (unlimited local batch)
.\.venv\Scripts\python.exe -m src.pipeline --batch

# 7. Launch live "Little Employees" local dashboard
.\.venv\Scripts\python.exe -m uvicorn studio_server:app --host 127.0.0.1 --port 8000
```
