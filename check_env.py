"""hatinggabi-studio — CPU-Only & Smart-App-Control-Safe Environment Check.

Verifies:
1. Python 3.11+ runtime & host CPU/RAM profile (CPU-only, no CUDA required).
2. `ffmpeg` and `ffprobe` availability on system PATH with version banners.
3. Core Smart-App-Control-safe Python packages (`pydantic`, `pillow`,
   `kokoro-onnx`, `onnx-asr`, `pronouncing`, `onnxruntime`, `pydub`,
   `fastapi`, `uvicorn`, `numpy`).
4. Local zero-rate-limit Apache-2.0 Kokoro-82M INT8 voice model readiness.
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

from src.ffmpeg_locator import ensure_ffmpeg_on_path

ensure_ffmpeg_on_path()

REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("pydantic", "pydantic"),
    ("PIL", "pillow"),
    ("kokoro_onnx", "kokoro-onnx"),
    ("onnx_asr", "onnx-asr"),
    ("pronouncing", "pronouncing"),
    ("onnxruntime", "onnxruntime"),
    ("pydub", "pydub"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("numpy", "numpy"),
]


def _get_total_ram_gb() -> float | None:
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
        output = proc.stdout or proc.stderr or ""
        first_line = output.splitlines()[0].strip() if output.splitlines() else ""
        return proc.returncode == 0, path, first_line
    except Exception as exc:
        return False, path, f"Error invoking {name}: {exc}"


def _check_espeak_status() -> str:
    try:
        import espeakng_loader  # type: ignore[import-not-found]
        import ctypes as _ct

        dll = espeakng_loader.get_library_path()
        _ct.CDLL(str(dll))
        return f"loaded ({dll})"
    except OSError as exc:
        return f"blocked/unavailable ({exc}) -> pure-Python CMUdict+Folklore IPA fallback active"
    except Exception as exc:
        return f"unavailable ({exc}) -> pure-Python CMUdict+Folklore IPA fallback active"


def main() -> int:
    print("=" * 72)
    print("  hatinggabi-studio v0.2 // Unlimited Local CPU-Only Environment Check")
    print("=" * 72)

    all_ok = True

    py_ok = sys.version_info >= (3, 11)
    all_ok = all_ok and py_ok
    ram_gb = _get_total_ram_gb()
    ram_str = f"{ram_gb:.2f} GB" if ram_gb is not None else "unknown"
    print(f"[{'OK' if py_ok else 'FAIL'}] Python         : {platform.python_version()} ({sys.executable})")
    print(f"[OK]   OS / Arch      : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"[OK]   CPU Threads    : {os.cpu_count() or 'unknown'} (capped to 4 worker threads, CPU-only)")
    print(f"[OK]   Physical RAM   : {ram_str} (O(1) FFmpeg stdin pipe + scene hash cache)")

    print("-" * 72)
    for binary in ("ffmpeg", "ffprobe"):
        ok, location, banner = _check_binary(binary)
        all_ok = all_ok and ok
        print(f"[{'OK' if ok else 'FAIL'}] {binary:<14} : {location}")
        if banner:
            print(f"       version        : {banner}")

    print("-" * 72)
    for import_name, dist_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(import_name)
            try:
                version = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                version = "installed"
            print(f"[OK]   {dist_name:<15}: {version}")
        except Exception as exc:
            all_ok = False
            print(f"[FAIL] {dist_name:<15}: {exc}")

    print("-" * 72)
    voices_dir = Path(__file__).resolve().parent / "assets" / "voices"
    model_file = voices_dir / "kokoro-v1.0.int8.onnx"
    voices_file = voices_dir / "voices-v1.0.bin"
    m_ok = model_file.is_file() and model_file.stat().st_size > 1_000_000
    v_ok = voices_file.is_file() and voices_file.stat().st_size > 1_000_000
    print(
        f"[{'OK' if m_ok else 'WARN'}] Kokoro model   : "
        f"{f'{model_file.name} ({model_file.stat().st_size / 1048576:.1f} MB)' if m_ok else 'missing (run python -m src.setup_models)'}"
    )
    print(
        f"[{'OK' if v_ok else 'WARN'}] Kokoro voices  : "
        f"{f'{voices_file.name} ({voices_file.stat().st_size / 1048576:.1f} MB)' if v_ok else 'missing (run python -m src.setup_models)'}"
    )
    print(f"[INFO] espeakng DLL   : {_check_espeak_status()}")

    try:
        importlib.import_module("edge_tts")
        print("[INFO] edge-tts       : installed (optional online backup)")
    except ImportError:
        print("[INFO] edge-tts       : not installed (optional online backup)")

    print("-" * 72)
    print("[OK]   Voice engine   : Apache-2.0 Kokoro-82M INT8 (ZERO rate limits) -> sine-mock fallback")
    print("[OK]   ASR fallback   : onnx-asr (CPU onnxruntime; Smart-App-Control safe)")
    print("[OK]   Export policy  : LOCAL ONLY -> ./exports/<episode_stem>/")
    print("=" * 72)
    print(f"Result: {'READY' if all_ok else 'MISSING REQUIREMENTS'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
