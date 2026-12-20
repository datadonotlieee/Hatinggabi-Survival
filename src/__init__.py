"""hatinggabi-studio: 100% local, CPU-only 2D vertical video factory.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, CPU-only (no CUDA / no heavy diffusion).
2. Memory safety: Raw 1080x1920 @ 30fps rgb24 frames stream directly to FFmpeg stdin
   pipes; Whisper uses `tiny.en` with `int8` CPU inference; lightweight local TTS
   uses `piper-tts` / `kokoro-onnx` with `espeak-ng` and `sine-mock` fallbacks.
3. Local export ONLY: Final MP4s and `qa_report.json` are written strictly inside
   `./exports/<episode_stem>/`. No social-media auto-upload is ever implemented.
"""

STUDIO_NAME = "hatinggabi-studio"
__version__ = "0.1.0"

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1920
TARGET_FPS = 30
