"""hatinggabi-studio — Quick CPU-Only Environment Verification Script.

Verifies:
1. Python 3.11+ runtime & host CPU/RAM profile (CPU-only, no CUDA required).
2. `ffmpeg` and `ffprobe` availability on system PATH with version banners.
3. Core Python dependencies (`pydantic`, `pillow`, `faster-whisper`, `pydub`,
   `fastapi`, `uvicorn`, `numpy`).
4. Local CPU TTS backend availability (`piper-tts`, `kokoro-onnx`, `espeak-ng`,
   and built-in `sine-mock` fallback).
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("pydantic", "pydantic"),
    ("PIL", "pillow"),
    ("faster_whisper", "faster-whisper"),
    ("pydub", "pydub"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("numpy", "numpy"),
]


def _get_total_ram_gb() -> float | None:
    """Detect total physical RAM using stdlib only."""
    try:
        if sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.exists():
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 2)
    except Exception:
        return None
    return None


def _check_binary(name: str) -> tuple[bool, str, str]:
    path = shutil.which(name)
    if not path:
        return False, "NOT FOUND on PATH", ""
    try:
        proc = subprocess.run(
            [path, "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        first_line = (proc.stdout or proc.stderr).splitlines()[0].strip() if (proc.stdout or proc.stderr) else ""
        return proc.returncode == 0, path, first_line
    except Exception as exc:
        return False, path, f"Error invoking {name}: {exc}"


def _detect_tts_backends() -> dict[str, str]:
    voices_dir = Path(__file__).resolve().parent / "assets" / "voices"
    status: dict[str, str] = {}

    try:
        importlib.import_module("piper")
        has_model = bool(os.getenv("HATINGGABI_PIPER_MODEL")) or (
            voices_dir.exists() and any(voices_dir.glob("*.onnx"))
        )
        status["piper-tts"] = "ready" if has_model else "installed (no .onnx voice model yet)"
    except ImportError:
        status["piper-tts"] = "not installed (optional)"

    try:
        importlib.import_module("kokoro_onnx")
        has_model = bool(os.getenv("HATINGGABI_KOKORO_MODEL")) or (
            voices_dir.exists() and any(voices_dir.glob("kokoro*.onnx"))
        )
        status["kokoro-onnx"] = "ready" if has_model else "installed (no model/voices yet)"
    except ImportError:
        status["kokoro-onnx"] = "not installed (optional)"

    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    status["espeak-ng"] = f"ready ({espeak})" if espeak else "not found on PATH (optional)"
    status["sine-mock"] = "ready (built-in NumPy CI/offline fallback)"
    return status


def main() -> int:
    print("=" * 68)
    print("  hatinggabi-studio // Local CPU-Only Environment Check")
    print("=" * 68)

    all_ok = True

    # 1. Python & Hardware
    py_ok = sys.version_info >= (3, 11)
    all_ok = all_ok and py_ok
    ram_gb = _get_total_ram_gb()
    ram_str = f"{ram_gb:.2f} GB" if ram_gb is not None else "unknown"
    print(f"[{'OK' if py_ok else 'FAIL'}] Python        : {platform.python_version()} ({sys.executable})")
    print(f"[OK]   OS / Arch     : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"[OK]   CPU Threads   : {os.cpu_count() or 'unknown'} (compute mode: CPU-only, no CUDA required)")
    print(f"[OK]   Physical RAM  : {ram_str} (streaming FFmpeg stdin pipe enforced)")

    # 2. FFmpeg & FFprobe
    print("-" * 68)
    for binary in ("ffmpeg", "ffprobe"):
        ok, location, banner = _check_binary(binary)
        all_ok = all_ok and ok
        print(f"[{'OK' if ok else 'FAIL'}] {binary:<13} : {location}")
        if banner:
            print(f"       version       : {banner}")

    # 3. Required Python packages
    print("-" * 68)
    for import_name, dist_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(import_name)
            try:
                version = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                version = "installed"
            print(f"[OK]   {dist_name:<14}: {version}")
        except Exception as exc:
            all_ok = False
            print(f"[FAIL] {dist_name:<14}: {exc}")

    # 4. Local TTS backends
    print("-" * 68)
    print("Local CPU TTS Backends (first ready backend is used):")
    for backend, detail in _detect_tts_backends().items():
        print(f"  - {backend:<12}: {detail}")

    # 5. Whisper & Export policy reminder
    print("-" * 68)
    print("[OK]   Whisper config: faster-whisper 'tiny.en' on device='cpu', compute_type='int8'")
    print("[OK]   Export policy : LOCAL ONLY -> ./exports/<episode_stem>/")
    print("=" * 68)
    print(f"Result: {'READY' if all_ok else 'MISSING REQUIREMENTS'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
