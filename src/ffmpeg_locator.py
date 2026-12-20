"""Auto-discovery helper for `ffmpeg` and `ffprobe` (stale-PATH immune).

Solves the classic Windows issue where a long-running IDE or terminal session
was opened before `winget install Gyan.FFmpeg` updated User `PATH`, causing
`shutil.which("ffmpeg")` to return `None` inside Python even though FFmpeg is
installed.
"""

from __future__ import annotations

import os
import shutil
import sys
import warnings
from pathlib import Path


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    if sys.platform != "win32":
        for p in ("/usr/local/bin", "/usr/bin", "/opt/homebrew/bin"):
            dirs.append(Path(p))
        return dirs

    # 1. Fresh Windows Registry PATH entries (HKCU + HKLM)
    try:
        import winreg

        for hive, subkey in (
            (winreg.HKEY_CURRENT_USER, r"Environment"),
            (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        ):
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    raw, _ = winreg.QueryValueEx(key, "Path")
                    for entry in str(raw).split(";"):
                        expanded = os.path.expandvars(entry.strip())
                        if expanded:
                            dirs.append(Path(expanded))
            except OSError:
                continue
    except ImportError:
        pass

    # 2. Well-known WinGet & manual FFmpeg install locations
    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        la = Path(local_app)
        dirs.append(la / "Microsoft" / "WinGet" / "Links")
        pkgs = la / "Microsoft" / "WinGet" / "Packages"
        if pkgs.is_dir():
            for pat in ("Gyan.FFmpeg*/*/bin", "*FFmpeg*/*/bin", "*ffmpeg*/bin"):
                dirs.extend(sorted(pkgs.glob(pat)))

    for fixed in (r"C:\ffmpeg\bin", r"C:\Program Files\ffmpeg\bin"):
        dirs.append(Path(fixed))

    return dirs


def ensure_ffmpeg_on_path() -> tuple[str | None, str | None]:
    """Ensure `ffmpeg` and `ffprobe` are discoverable on `os.environ['PATH']`.

    Returns `(ffmpeg_path, ffprobe_path)`. Safe to call repeatedly.
    """
    ff = shutil.which("ffmpeg")
    fp = shutil.which("ffprobe")

    if not ff or not fp:
        existing = {
            os.path.normcase(os.path.normpath(p.strip()))
            for p in os.environ.get("PATH", "").split(os.pathsep)
            if p.strip()
        }
        prepended: list[str] = []
        exe_ff = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
        exe_fp = "ffprobe.exe" if sys.platform == "win32" else "ffprobe"

        for d in _candidate_dirs():
            if not d.is_dir():
                continue
            if (d / exe_ff).is_file() or (d / exe_fp).is_file():
                norm = os.path.normcase(os.path.normpath(str(d)))
                if norm not in existing:
                    prepended.append(str(d))
                    existing.add(norm)

        if prepended:
            current_path = os.environ.get("PATH", "")
            os.environ["PATH"] = os.pathsep.join(prepended + ([current_path] if current_path else []))

        ff = shutil.which("ffmpeg")
        fp = shutil.which("ffprobe")

    # Point pydub cleanly at the resolved binary (if pydub is already loaded)
    if ff and "pydub.audio_segment" in sys.modules:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                from pydub import AudioSegment

                AudioSegment.converter = ff
        except Exception:
            pass

    return ff, fp
