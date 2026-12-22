"""Loopback DNS-rebinding/CSRF middleware, player launch commands, and native file dialogs."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from core.media import INPUT_EXTENSIONS, VIDEO_EXTENSIONS

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def extract_hostname(raw_host_or_url: str, *, is_url: bool = False) -> str | None:
    value = (raw_host_or_url or "").strip()
    if not value:
        return None
    if value.lower() == "null":
        return "null"
    if not is_url and any(ch in value for ch in ("@", "/", "?", "#", " ", "\t")):
        return None
    try:
        parsed = urlsplit(value if is_url else f"http://{value}")
    except ValueError:
        return None
    host = (parsed.hostname or "").strip().lower()
    return host or None


def validate_local_request(
    method: str,
    path: str,
    headers: list[tuple[bytes, bytes]],
) -> str | None:
    """Return error reason string if request fails loopback Host/Origin/Sec-Fetch-Site checks."""
    host_values = [v.decode("latin-1").strip() for k, v in headers if k.lower() == b"host"]
    if len(host_values) != 1:
        return "Invalid or duplicate Host header"
    req_host = extract_hostname(host_values[0], is_url=False)
    if req_host not in {"127.0.0.1", "localhost", "::1"}:
        return f"Rejected non-loopback Host header: {host_values[0]}"

    is_api_or_mutating = path.startswith("/api/") or method.upper() not in SAFE_METHODS
    if not is_api_or_mutating:
        return None

    origin_values = [v.decode("latin-1").strip() for k, v in headers if k.lower() == b"origin"]
    for origin in origin_values:
        origin_host = extract_hostname(origin, is_url=True)
        if origin_host not in {"127.0.0.1", "localhost", "::1"}:
            return f"Rejected cross-origin request: {origin}"

    sec_site_values = [
        v.decode("latin-1").strip().lower()
        for k, v in headers
        if k.lower() == b"sec-fetch-site"
    ]
    for site in sec_site_values:
        if site not in {"same-origin", "none"}:
            return f"Rejected Sec-Fetch-Site: {site}"

    return None


class LocalOriginSecurityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Any) -> Response:
        problem = validate_local_request(
            request.method,
            request.url.path,
            list(request.scope.get("headers") or []),
        )
        if problem is not None:
            return JSONResponse({"detail": problem}, status_code=403)
        return await call_next(request)


def build_player_launch_command(
    player_exe: str | None,
    video_path: str,
    subtitle_path: str | None,
) -> list[str] | None:
    exe = (player_exe or "").strip()
    sub = (subtitle_path or "").strip()
    if not exe or not sub:
        return None
    name = Path(exe.replace("\\", "/")).name.lower()
    if name in {"potplayermini64.exe", "potplayermini.exe", "potplayer64.exe", "potplayer.exe"}:
        return [exe, video_path, f"/sub={sub}"]
    if name in {"mpv.exe", "mpv"}:
        return [exe, video_path, f"--sub-file={sub}"]
    if name in {"vlc.exe", "vlc"}:
        return [exe, video_path, f"--sub-file={sub}"]
    if name in {"mpc-hc64.exe", "mpc-hc.exe", "mpc-be64.exe", "mpc-be.exe"}:
        return [exe, video_path, "/sub", sub]
    if name in {"smplayer.exe", "smplayer"}:
        return [exe, video_path, "-sub", sub]
    return None


def _discover_windows_associated_player(ext: str) -> str | None:
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, ext) as k:
            prog_id, _ = winreg.QueryValueEx(k, "")
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, rf"{prog_id}\shell\open\command") as k:
            cmd_str, _ = winreg.QueryValueEx(k, "")
        cleaned = str(cmd_str).strip()
        if cleaned.startswith('"'):
            end_q = cleaned.find('"', 1)
            if end_q > 1:
                candidate = cleaned[1:end_q]
                if Path(candidate).is_file():
                    return candidate
    except Exception:
        pass
    return None


def open_video_with_subtitle(video_path: Path, subtitle_path: Path | None) -> None:
    vpath = Path(video_path).resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"视频文件不存在：{vpath}")
    spath = Path(subtitle_path).resolve() if subtitle_path and Path(subtitle_path).is_file() else None

    if os.name == "nt":
        player = _discover_windows_associated_player(vpath.suffix or ".mp4")
        cmd = build_player_launch_command(player, str(vpath), str(spath) if spath else None)
        if cmd is not None:
            subprocess.Popen(cmd, close_fds=True)
            return
        os.startfile(str(vpath))  # type: ignore[attr-defined]
        return
    subprocess.Popen(["xdg-open", str(vpath)], close_fds=True)


def reveal_in_folder(target_path: Path) -> None:
    resolved = Path(target_path).resolve()
    if os.name == "nt":
        if resolved.is_file():
            subprocess.Popen(["explorer.exe", f"/select,{resolved}"], close_fds=True)
        elif resolved.is_dir():
            subprocess.Popen(["explorer.exe", str(resolved)], close_fds=True)
        else:
            parent = resolved.parent
            if parent.is_dir():
                subprocess.Popen(["explorer.exe", str(parent)], close_fds=True)
            else:
                raise FileNotFoundError(f"目录不存在：{resolved}")
        return
    folder = resolved if resolved.is_dir() else resolved.parent
    subprocess.Popen(["xdg-open", str(folder)], close_fds=True)


def scan_video_folder(folder: Path, *, max_depth: int = 4, limit: int = 500) -> list[str]:
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"文件夹不存在：{root}")
    found: list[Path] = []

    def _walk(curr: Path, depth: int) -> None:
        if depth > max_depth or len(found) >= limit:
            return
        try:
            entries = sorted(curr.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for entry in entries:
            if len(found) >= limit:
                return
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                if entry.name.upper() in {"BACKUP", "CLIPINF", "PLAYLIST", "META", "AUXDATA"}:
                    continue
                _walk(entry, depth + 1)
            elif entry.is_file() and entry.suffix.lower() in VIDEO_EXTENSIONS:
                found.append(entry.resolve())

    _walk(root, 0)
    return [str(p) for p in found]


def pick_native_videos() -> list[str]:
    if os.name != "nt":
        return []
    video_exts = ";".join(f"*{e}" for e in sorted(VIDEO_EXTENSIONS))
    all_exts = ";".join(f"*{e}" for e in sorted(INPUT_EXTENSIONS))
    script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$dlg = New-Object System.Windows.Forms.OpenFileDialog; "
        "$dlg.Multiselect = $true; "
        "$dlg.Title = '选择视频或日文 SRT 文件'; "
        f"$dlg.Filter = '视频与字幕 ({all_exts})|{all_exts}|视频文件 ({video_exts})|{video_exts}|日文字幕 (*.srt)|*.srt|所有文件 (*.*)|*.*'; "
        "if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { "
        "  ConvertTo-Json -Compress @($dlg.FileNames) "
        "} else { '[]' }"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-STA", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    )
    raw = res.stdout.strip()
    if not raw:
        return []
    parsed = json.loads(raw)
    return [str(Path(p).resolve()) for p in parsed if isinstance(p, str) and p.strip()]


def pick_native_directory(title: str = "选择文件夹") -> str:
    if os.name != "nt":
        return ""
    safe_title = title.replace("'", "''")
    script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$dlg = New-Object System.Windows.Forms.FolderBrowserDialog; "
        f"$dlg.Description = '{safe_title}'; "
        "$dlg.UseDescriptionForTitle = $true; "
        "if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { "
        "  $dlg.SelectedPath "
        "}"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-STA", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    )
    selected = res.stdout.strip()
    return str(Path(selected).resolve()) if selected else ""


def pick_native_folder() -> list[str]:
    selected = pick_native_directory("选择包含视频文件的文件夹")
    if not selected:
        return []
    return scan_video_folder(Path(selected))


def resolve_dropped_video_paths(raw_paths: list[str]) -> list[str]:
    """Expand dropped files (video or `.srt`) and folders (video only) into resolved paths."""
    found: list[str] = []
    seen: set[str] = set()
    for raw in raw_paths:
        text = str(raw or "").strip()
        if not text:
            continue
        try:
            p = Path(text).expanduser().resolve()
        except OSError:
            continue
        candidates: list[str]
        if p.is_dir():
            candidates = scan_video_folder(p)
        elif p.is_file() and p.suffix.lower() in INPUT_EXTENSIONS:
            candidates = [str(p)]
        else:
            continue
        for item in candidates:
            key = item.lower()
            if key not in seen:
                seen.add(key)
                found.append(item)
    return found
