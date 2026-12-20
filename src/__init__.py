"""hatinggabi-studio: 100% local, zero-rate-limit, CPU-only 2D horror Shorts factory.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, CPU-only (no CUDA / no local diffusion).
   Smart-App-Control safe: uses signed `onnxruntime` (Kokoro INT8 + onnx-asr).
2. Memory safety & unlimited scaling: Raw 1080x1920 @ 30fps rgb24 frames stream
   directly to FFmpeg stdin pipes; audio mixing & rendering are scene-chunked with
   content-hash caching so unlimited episode lengths & batches run in O(1) RAM.
3. Local-first export + optional Google Drive backup: Always saves MP4s,
   `qa_report.json`, and `qa_contact_sheet.jpg` strictly inside
   `./exports/<episode_stem>/` first, with optional user-enabled private Google
   Drive post-render backup (`src/gdrive_sync.py`). No social auto-upload exists.
"""

from src.ffmpeg_locator import ensure_ffmpeg_on_path

# Auto-heal PATH before pydub / renderer / mixer inspect shutil.which("ffmpeg")
ensure_ffmpeg_on_path()

STUDIO_NAME = "hatinggabi-studio"
__version__ = "0.3.0"

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
TARGET_FPS = 30
