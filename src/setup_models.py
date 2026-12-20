"""One-time downloader for Apache-2.0 Kokoro-82M INT8 local voice weights.

Strict Hardware & Product Constraints:
1. Target machine: Intel i5-1235U, 8 GB RAM, NO dedicated GPU (CPU-only).
2. Zero rate limits: Downloads `kokoro-v1.0.int8.onnx` (~88 MB) and
   `voices-v1.0.bin` (~27 MB) once into `./assets/voices/` for unlimited
   offline commercial-safe synthesis via signed `onnxruntime`.
3. Local export ONLY: Never contacts any upload or cloud TTS API.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Callable

KOKORO_MODEL_FILENAME = "kokoro-v1.0.int8.onnx"
KOKORO_VOICES_FILENAME = "voices-v1.0.bin"

KOKORO_RELEASE_BASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
)
MODEL_URL = f"{KOKORO_RELEASE_BASE}/{KOKORO_MODEL_FILENAME}"
VOICES_URL = f"{KOKORO_RELEASE_BASE}/{KOKORO_VOICES_FILENAME}"

MIN_VALID_BYTES = 1_000_000


def get_default_voices_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "assets" / "voices"


def _download_file(
    url: str,
    dest: Path,
    on_progress: Callable[[str], None] | None = None,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")

    req = urllib.request.Request(
        url,
        headers={"User-Agent": "hatinggabi-studio/0.2 (+local-cpu-setup)"},
    )
    if on_progress:
        on_progress(f"Downloading {dest.name} ...")

    downloaded = 0
    last_reported_mb = -1
    with urllib.request.urlopen(req, timeout=120) as resp:
        total_hdr = resp.headers.get("Content-Length")
        total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
        with open(part_path, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                cur_mb = downloaded // (1024 * 1024)
                if on_progress and cur_mb != last_reported_mb and (cur_mb % 10 == 0 or cur_mb == 1):
                    last_reported_mb = cur_mb
                    if total_bytes > 0:
                        total_mb = total_bytes / (1024 * 1024)
                        on_progress(f"  {dest.name}: {downloaded / (1024 * 1024):.1f} / {total_mb:.1f} MB")
                    else:
                        on_progress(f"  {dest.name}: {downloaded / (1024 * 1024):.1f} MB")

    size = part_path.stat().st_size if part_path.exists() else 0
    if size < MIN_VALID_BYTES:
        part_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file {dest.name} looks incomplete ({size} bytes).")

    os.replace(part_path, dest)
    if on_progress:
        on_progress(f"Saved {dest.name} ({size / (1024 * 1024):.1f} MB).")
    return dest


def ensure_kokoro_models(
    voices_dir: Path | None = None,
    on_progress: Callable[[str], None] | None = None,
    download_if_missing: bool = True,
) -> tuple[Path, Path] | None:
    """Return `(model_path, voices_path)` if present or freshly downloaded."""
    vdir = (voices_dir or get_default_voices_dir()).resolve()
    vdir.mkdir(parents=True, exist_ok=True)

    env_model = os.getenv("HATINGGABI_KOKORO_MODEL")
    env_voices = os.getenv("HATINGGABI_KOKORO_VOICES")
    model_path = Path(env_model) if env_model else (vdir / KOKORO_MODEL_FILENAME)
    voices_path = Path(env_voices) if env_voices else (vdir / KOKORO_VOICES_FILENAME)

    def _valid(p: Path) -> bool:
        return p.is_file() and p.stat().st_size >= MIN_VALID_BYTES

    if _valid(model_path) and _valid(voices_path):
        if on_progress:
            on_progress(
                f"Kokoro INT8 models already ready in {vdir} "
                f"({model_path.stat().st_size / (1024 * 1024):.1f} MB + "
                f"{voices_path.stat().st_size / (1024 * 1024):.1f} MB)."
            )
        return model_path, voices_path

    if not download_if_missing:
        return None

    try:
        if not _valid(model_path):
            _download_file(MODEL_URL, model_path, on_progress=on_progress)
        if not _valid(voices_path):
            _download_file(VOICES_URL, voices_path, on_progress=on_progress)
    except Exception as exc:
        if on_progress:
            on_progress(f"Kokoro download failed: {exc}")
        return None

    return (model_path, voices_path) if (_valid(model_path) and _valid(voices_path)) else None


if __name__ == "__main__":
    result = ensure_kokoro_models(on_progress=print)
    if result is None:
        raise SystemExit(1)
    print(f"READY: {result[0].name}, {result[1].name}")
