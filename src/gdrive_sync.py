"""Optional private Google Drive post-render backup for hatinggabi-studio.

Uses 100% Python stdlib (`urllib.request`, `http.server`, `json`, `shutil`) —
zero extra dependencies and < 5 MB RAM via 4 MB resumable streaming uploads.

Supports two modes configured in the studio UI (`./studio_settings.json`):
1. `folder`: Copies finished MP4 + qa_report.json + qa_contact_sheet.jpg into
   a locally mounted Google Drive for Desktop folder (e.g. `G:\\My Drive\\...`).
2. `oauth_api`: Direct Google Drive API v3 upload using a user-supplied Desktop
   OAuth `client_secret.json` (`drive.file` least-privilege scope, token stored
   in gitignored `.gdrive_token.json`).

Note: Social-media auto-upload (YouTube/TikTok/Reels) is NEVER implemented.
"""

from __future__ import annotations

import http.server
import json
import mimetypes
import shutil
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Callable

from src.schema import GDriveSettings

SETTINGS_FILE = "studio_settings.json"
CLIENT_SECRET_FILE = "gdrive_client_secret.json"
TOKEN_FILE = ".gdrive_token.json"
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file"
DEFAULT_ROOT_FOLDER_NAME = "Hatinggabi-Studio-Exports"
CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB constant RAM streaming upload

_oauth_lock = threading.Lock()
_oauth_state: dict[str, object] = {"in_progress": False, "last_message": "", "last_error": ""}


def load_gdrive_settings(project_root: Path) -> GDriveSettings:
    path = project_root / SETTINGS_FILE
    if not path.is_file():
        return GDriveSettings()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return GDriveSettings.model_validate(data.get("gdrive", data))
    except Exception:
        return GDriveSettings()


def save_gdrive_settings(project_root: Path, settings: GDriveSettings) -> GDriveSettings:
    path = project_root / SETTINGS_FILE
    payload = {"gdrive": settings.model_dump()}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return settings


def save_client_secret_json(project_root: Path, raw_json: str) -> None:
    parsed = json.loads(raw_json)
    cfg = parsed.get("installed") or parsed.get("web")
    if not isinstance(cfg, dict) or not cfg.get("client_id") or not cfg.get("client_secret"):
        raise ValueError("Invalid OAuth JSON: expected Desktop 'installed' client_id and client_secret.")
    dest = project_root / CLIENT_SECRET_FILE
    dest.write_text(json.dumps(parsed, indent=2), encoding="utf-8")


def _read_client_config(project_root: Path) -> dict[str, str]:
    path = project_root / CLIENT_SECRET_FILE
    if not path.is_file():
        raise FileNotFoundError("Google OAuth client_secret.json not configured yet.")
    parsed = json.loads(path.read_text(encoding="utf-8"))
    cfg = parsed.get("installed") or parsed.get("web")
    if not isinstance(cfg, dict):
        raise ValueError("Malformed gdrive_client_secret.json")
    return cfg


def get_oauth_status(project_root: Path) -> dict[str, object]:
    with _oauth_lock:
        return {
            "has_client_secret": (project_root / CLIENT_SECRET_FILE).is_file(),
            "authorized": (project_root / TOKEN_FILE).is_file(),
            "oauth_in_progress": bool(_oauth_state["in_progress"]),
            "last_message": str(_oauth_state["last_message"]),
            "last_error": str(_oauth_state["last_error"]),
        }


def _exchange_token(token_uri: str, form_data: dict[str, str]) -> dict:
    body = urllib.parse.urlencode(form_data).encode("utf-8")
    req = urllib.request.Request(
        token_uri,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def start_oauth_browser_flow(project_root: Path) -> dict[str, object]:
    """Launch loopback OAuth browser flow in a background thread."""
    cfg = _read_client_config(project_root)
    with _oauth_lock:
        if _oauth_state["in_progress"]:
            return {"started": False, "message": "Google sign-in is already open in your browser."}
        _oauth_state["in_progress"] = True
        _oauth_state["last_error"] = ""
        _oauth_state["last_message"] = "Waiting for Google sign-in in browser..."

    result_box: dict[str, str | None] = {"code": None, "error": None}

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "code" in qs:
                result_box["code"] = qs["code"][0]
                msg = "<h2>Google Drive Connected!</h2><p>You may close this tab and return to Hatinggabi 3D Cage Office.</p>"
                self.send_response(200)
            else:
                result_box["error"] = qs.get("error", ["cancelled"])[0]
                msg = f"<h2>Google Drive Sign-In Failed</h2><p>{result_box['error']}</p>"
                self.send_response(400)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(msg.encode("utf-8"))

        def log_message(self, _format: str, *_args: object) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _CallbackHandler)
    port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/"
    auth_uri = cfg.get("auth_uri", "https://accounts.google.com/o/oauth2/v2/auth")
    token_uri = cfg.get("token_uri", "https://oauth2.googleapis.com/token")

    params = urllib.parse.urlencode(
        {
            "client_id": cfg["client_id"],
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": DRIVE_SCOPE,
            "access_type": "offline",
            "prompt": "consent",
        }
    )
    url = f"{auth_uri}?{params}"

    def _run() -> None:
        try:
            server.timeout = 180
            webbrowser.open(url)
            server.handle_request()
            if result_box["code"]:
                tok = _exchange_token(
                    token_uri,
                    {
                        "code": result_box["code"],
                        "client_id": cfg["client_id"],
                        "client_secret": cfg["client_secret"],
                        "redirect_uri": redirect_uri,
                        "grant_type": "authorization_code",
                    },
                )
                tok["expires_at"] = time.time() + float(tok.get("expires_in", 3600)) - 60.0
                (project_root / TOKEN_FILE).write_text(json.dumps(tok, indent=2), encoding="utf-8")
                with _oauth_lock:
                    _oauth_state["last_message"] = "Google Drive connected successfully!"
                    _oauth_state["last_error"] = ""
            else:
                with _oauth_lock:
                    _oauth_state["last_error"] = f"Authorization failed: {result_box['error'] or 'timeout'}"
        except Exception as exc:
            with _oauth_lock:
                _oauth_state["last_error"] = str(exc)
        finally:
            try:
                server.server_close()
            except Exception:
                pass
            with _oauth_lock:
                _oauth_state["in_progress"] = False

    threading.Thread(target=_run, daemon=True, name="gdrive-oauth").start()
    return {"started": True, "auth_url": url}


def _get_valid_access_token(project_root: Path) -> str:
    tok_path = project_root / TOKEN_FILE
    if not tok_path.is_file():
        raise RuntimeError("Google Drive not connected yet. Click 'Connect Google Account' first.")
    tok = json.loads(tok_path.read_text(encoding="utf-8"))
    if time.time() < float(tok.get("expires_at", 0.0)) and tok.get("access_token"):
        return str(tok["access_token"])

    refresh_token = tok.get("refresh_token")
    if not refresh_token:
        raise RuntimeError("Missing refresh_token; reconnect your Google Account.")
    cfg = _read_client_config(project_root)
    refreshed = _exchange_token(
        cfg.get("token_uri", "https://oauth2.googleapis.com/token"),
        {
            "client_id": cfg["client_id"],
            "client_secret": cfg["client_secret"],
            "refresh_token": str(refresh_token),
            "grant_type": "refresh_token",
        },
    )
    tok["access_token"] = refreshed["access_token"]
    tok["expires_at"] = time.time() + float(refreshed.get("expires_in", 3600)) - 60.0
    tok_path.write_text(json.dumps(tok, indent=2), encoding="utf-8")
    return str(tok["access_token"])


def _drive_json_request(url: str, access_token: str, method: str = "GET", payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Authorization": f"Bearer {access_token}"}
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=45) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _ensure_drive_subfolder(access_token: str, parent_id: str | None, name: str) -> tuple[str, str]:
    safe_name = name.replace("'", "")
    parent_clause = f" and '{parent_id}' in parents" if parent_id else ""
    q = f"name = '{safe_name}' and mimeType = 'application/vnd.google-apps.folder' and trashed = false{parent_clause}"
    query_url = (
        "https://www.googleapis.com/drive/v3/files?"
        + urllib.parse.urlencode({"q": q, "fields": "files(id,name,webViewLink)", "pageSize": 5})
    )
    found = _drive_json_request(query_url, access_token).get("files", [])
    if found:
        return str(found[0]["id"]), str(found[0].get("webViewLink", ""))

    meta: dict[str, object] = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
    if parent_id:
        meta["parents"] = [parent_id]
    created = _drive_json_request(
        "https://www.googleapis.com/drive/v3/files?fields=id,name,webViewLink",
        access_token,
        method="POST",
        payload=meta,
    )
    return str(created["id"]), str(created.get("webViewLink", ""))


def _upload_file_resumable(access_token: str, file_path: Path, parent_id: str) -> dict:
    """Stream file upload in 4 MB chunks so peak RAM stays flat (< 5 MB)."""
    mime_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    file_size = file_path.stat().st_size

    # Delete existing file with same name in this folder to avoid duplicates on re-render
    safe_name = file_path.name.replace("'", "")
    q = f"name = '{safe_name}' and '{parent_id}' in parents and trashed = false"
    list_url = "https://www.googleapis.com/drive/v3/files?" + urllib.parse.urlencode({"q": q, "fields": "files(id)"})
    for old in _drive_json_request(list_url, access_token).get("files", []):
        del_req = urllib.request.Request(
            f"https://www.googleapis.com/drive/v3/files/{old['id']}",
            headers={"Authorization": f"Bearer {access_token}"},
            method="DELETE",
        )
        try:
            urllib.request.urlopen(del_req, timeout=20).close()
        except Exception:
            pass

    init_body = json.dumps({"name": file_path.name, "parents": [parent_id]}).encode("utf-8")
    init_req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&fields=id,name,webViewLink",
        data=init_body,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": mime_type,
            "X-Upload-Content-Length": str(file_size),
        },
        method="POST",
    )
    with urllib.request.urlopen(init_req, timeout=30) as resp:
        upload_url = resp.headers.get("Location")
    if not upload_url:
        raise RuntimeError(f"Drive resumable upload init failed for {file_path.name}")

    offset = 0
    with open(file_path, "rb") as fp:
        while offset < file_size or file_size == 0:
            chunk = fp.read(CHUNK_BYTES)
            chunk_len = len(chunk)
            end = offset + chunk_len - 1
            headers = {
                "Content-Length": str(chunk_len),
                "Content-Range": f"bytes {offset}-{max(offset, end)}/{file_size}",
            }
            req = urllib.request.Request(upload_url, data=chunk, headers=headers, method="PUT")
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    raw = resp.read().decode("utf-8")
                    if resp.status in (200, 201):
                        return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as exc:
                if exc.code == 308:  # Resume Incomplete — continue next chunk
                    pass
                else:
                    raise
            offset += chunk_len
            if file_size == 0:
                break
    return {}


def sync_export_to_gdrive(
    project_root: Path,
    episode_stem: str,
    files: list[Path],
    force: bool = False,
    on_log: Callable[[str], None] | None = None,
) -> tuple[bool, str, str]:
    """Copy or upload finished episode files to Google Drive.

    Never raises: returns `(synced, url_or_path, status_message)`.
    """
    settings = load_gdrive_settings(project_root)
    if not settings.enabled and not force:
        return False, "", "Google Drive auto-save is disabled."

    valid_files = [p for p in files if p.is_file()]
    if not valid_files:
        return False, "", "No export files found to sync."

    try:
        if settings.mode == "folder":
            raw_dest = settings.local_sync_folder.strip()
            if not raw_dest:
                return False, "", "Local Google Drive folder path is empty."
            dest_dir = Path(raw_dest) / episode_stem
            dest_dir.mkdir(parents=True, exist_ok=True)
            for src in valid_files:
                shutil.copy2(src, dest_dir / src.name)
            msg = f"Copied {len(valid_files)} file(s) to Google Drive folder: {dest_dir}"
            if on_log:
                on_log(msg)
            return True, str(dest_dir), msg

        # OAuth API v3 resumable streaming upload
        token = _get_valid_access_token(project_root)
        root_id = settings.drive_folder_id.strip() or None
        if root_id is None:
            root_id, _ = _ensure_drive_subfolder(token, None, DEFAULT_ROOT_FOLDER_NAME)
        ep_folder_id, ep_folder_url = _ensure_drive_subfolder(token, root_id, episode_stem)

        mp4_link = ""
        for src in valid_files:
            if on_log:
                on_log(f"Uploading {src.name} to Google Drive...")
            meta = _upload_file_resumable(token, src, ep_folder_id)
            if src.suffix.lower() == ".mp4" and meta.get("webViewLink"):
                mp4_link = str(meta["webViewLink"])

        final_url = mp4_link or ep_folder_url
        msg = f"Uploaded {len(valid_files)} file(s) to Google Drive ({DEFAULT_ROOT_FOLDER_NAME}/{episode_stem})."
        if on_log:
            on_log(msg)
        return True, final_url, msg
    except Exception as exc:
        err = f"Google Drive sync failed (local export preserved): {exc}"
        if on_log:
            on_log(err)
        return False, "", err
