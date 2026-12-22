"""Pure-stdlib Windows release bootstrapper, environment installer, and self-updater.

Compiled into `jav-sub.exe` via `packaging/jav-sub-setup.spec`. Strictly limited
to the Python standard library so it runs before `.venv` exists.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

FROZEN = bool(getattr(sys, "frozen", False))
ROOT = (
    Path(sys.executable).resolve().parent
    if FROZEN
    else Path(__file__).resolve().parent
)

USER_AGENT = "jav-sub/1.1.9"
GITHUB_LATEST_RELEASE_URL = "https://api.github.com/repos/jaykwok/jav-sub/releases/latest"
PYPI_UV_JSON_URL = "https://pypi.org/pypi/uv/json"
PYPI_PROBE_HOST_URL = "https://pypi.org/simple/"

RELEASE_INDEX_NAME = "release-files.json"
RELEASE_INDEX_SCHEMA = "release_files_v1"
RELEASE_MANIFEST_NAME = "release-manifest.json"
RELEASE_MANIFEST_SCHEMA = "release_manifest_v2"
UPDATE_ARCHIVE_NAME = "jav-sub-windows-x64.zip"
UPDATE_SHA256_NAME = "jav-sub-windows-x64.zip.sha256"
UPDATE_LIGHT_ARCHIVE_NAME = "jav-sub-update.zip"
UPDATE_LIGHT_SHA256_NAME = "jav-sub-update.zip.sha256"
PENDING_UPDATE_NAME = "pending-update.json"
INSTALL_STAMP_FILE = ".jav-sub-env-stamp.json"
RESTART_FOR_UPDATE_EXIT_CODE = 42

REQUIRED_IMPORTS = (
    "fastapi",
    "filelock",
    "huggingface_hub",
    "httpx",
    "numpy",
    "opencc",
    "psutil",
    "uvicorn",
    "webview",
)
FORBIDDEN_UPDATE_ROOTS = frozenset(
    {".venv", ".python", "models", "config", "outputs", "cache", "logs", "tmp", ".git"}
)
ALLOWED_RELEASE_HOSTS = ("github.com", "githubusercontent.com", "githubassets.com")
CLI_PASSTHROUGH_SUBCOMMANDS = frozenset({"run", "doctor", "config"})

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_VERSION_LINE_RE = re.compile(r'^\s*version\s*=\s*"([^"]+)"', re.M)
_SHA256_HEX_RE = re.compile(r"\b([a-fA-F0-9]{64})\b")
_ALLOCATED_CONSOLE = False
_DEVNULL_STREAM_IDS: set[int] = set()
_CON_STREAMS: list[Any] = []


def _no_window_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _child_console_kwargs() -> dict[str, Any]:
    """Forward active console or redirected pipe handles to child CLI processes."""
    no_window = False
    if os.name == "nt":
        try:
            no_window = not ctypes.windll.kernel32.GetConsoleWindow()
        except Exception:
            no_window = False

    con_stream_ids = {id(s) for s in _CON_STREAMS}
    kw: dict[str, Any] = {}
    for name, stream in (("stdin", sys.stdin), ("stdout", sys.stdout), ("stderr", sys.stderr)):
        if stream is None:
            continue
        if no_window and (
            id(stream) in con_stream_ids
            or getattr(stream, "name", "") in ("CONIN$", "CONOUT$")
        ):
            kw[name] = subprocess.DEVNULL
            continue
        try:
            fd = stream.fileno()
        except Exception:
            continue
        if fd < 0:
            kw[name] = subprocess.DEVNULL
            continue
        try:
            os.fstat(fd)
        except OSError:
            kw[name] = subprocess.DEVNULL
            continue
        kw[name] = stream
    if no_window:
        kw.update(_no_window_kwargs())
    return kw


def _is_missing_stream(stream: Any) -> bool:
    return stream is None or id(stream) in _DEVNULL_STREAM_IDS


def _bind_devnull_if_missing() -> None:
    if sys.stdout is None:
        fh = open(os.devnull, "w", encoding="utf-8", errors="replace")
        _DEVNULL_STREAM_IDS.add(id(fh))
        sys.stdout = fh
    if sys.stderr is None:
        fh = open(os.devnull, "w", encoding="utf-8", errors="replace")
        _DEVNULL_STREAM_IDS.add(id(fh))
        sys.stderr = fh


def _bind_console_streams() -> None:
    global _CON_STREAMS
    try:
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
    except Exception:
        pass
    if _is_missing_stream(sys.stdin):
        try:
            fh_in = open("CONIN$", "r", encoding="utf-8", errors="replace")
            _CON_STREAMS.append(fh_in)
            sys.stdin = fh_in
        except OSError:
            pass
    if _is_missing_stream(sys.stdout):
        try:
            fh_out = open("CONOUT$", "w", encoding="utf-8", errors="replace")
            _CON_STREAMS.append(fh_out)
            sys.stdout = fh_out
        except OSError:
            pass
    if _is_missing_stream(sys.stderr):
        try:
            fh_err = open("CONOUT$", "w", encoding="utf-8", errors="replace")
            _CON_STREAMS.append(fh_err)
            sys.stderr = fh_err
        except OSError:
            pass


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ProcessID", ctypes.c_uint32),
        ("th32DefaultHeapID", ctypes.c_void_p),
        ("th32ModuleID", ctypes.c_uint32),
        ("cntThreads", ctypes.c_uint32),
        ("th32ParentProcessID", ctypes.c_uint32),
        ("pcPriClassBase", ctypes.c_int32),
        ("dwFlags", ctypes.c_uint32),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


def _ancestor_pids(max_depth: int = 4) -> list[int]:
    """Walk parent PIDs so PyInstaller onefile child can attach to an ancestor CMD/PowerShell console."""
    if os.name != "nt":
        return []
    k32 = ctypes.windll.kernel32
    k32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int
    snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)
    if not snap or snap == ctypes.c_void_p(-1).value:
        return []
    parent_map: dict[int, int] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if k32.Process32FirstW(snap, ctypes.byref(entry)):
            while True:
                parent_map[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                if not k32.Process32NextW(snap, ctypes.byref(entry)):
                    break
    finally:
        k32.CloseHandle(snap)
    ancestors: list[int] = []
    cur = os.getpid()
    seen: set[int] = {cur}
    for _ in range(max_depth):
        ppid = parent_map.get(cur, 0)
        if not ppid or ppid in seen:
            break
        ancestors.append(ppid)
        seen.add(ppid)
        cur = ppid
    return ancestors


def _attach_parent_console_if_needed() -> bool:
    if os.name != "nt":
        return True
    if not _is_missing_stream(sys.stdout) and not _is_missing_stream(sys.stderr):
        return True
    try:
        k32 = ctypes.windll.kernel32
        # Try direct parent first (-1), then ancestor PIDs (PyInstaller onefile spawns a console-less outer bootloader).
        for target_pid in (0xFFFFFFFF, *_ancestor_pids(4)):
            if k32.AttachConsole(ctypes.c_uint32(target_pid)):
                _bind_console_streams()
                return True
    except Exception:
        pass
    _bind_devnull_if_missing()
    return False


def _ensure_interactive_console() -> bool:
    global _ALLOCATED_CONSOLE
    if os.name != "nt":
        return True
    if not _is_missing_stream(sys.stdout) and not _is_missing_stream(sys.stderr):
        return True
    if _attach_parent_console_if_needed():
        return True
    try:
        if ctypes.windll.kernel32.AllocConsole():
            _ALLOCATED_CONSOLE = True
            _bind_console_streams()
            return True
    except Exception:
        pass
    _bind_devnull_if_missing()
    return False


def _release_allocated_console() -> None:
    global _ALLOCATED_CONSOLE, _CON_STREAMS
    if not _ALLOCATED_CONSOLE or os.name != "nt":
        return
    for stream in _CON_STREAMS:
        try:
            stream.flush()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass
    _CON_STREAMS = []
    sys.stdin = None
    sys.stdout = None
    sys.stderr = None
    try:
        ctypes.windll.kernel32.FreeConsole()
    except Exception:
        pass
    _ALLOCATED_CONSOLE = False
    _bind_devnull_if_missing()


def read_local_version(base: Path = ROOT) -> str:
    try:
        txt = (base / "pyproject.toml").read_text(encoding="utf-8")
        m = _VERSION_LINE_RE.search(txt)
        if m:
            return m.group(1).strip()
    except OSError:
        pass
    return "1.1.9"


def parse_semver(raw: str) -> tuple[int, int, int] | None:
    m = _SEMVER_RE.match((raw or "").strip())
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(512 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(0.03 * (attempt + 1))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, payload: Any) -> None:
    raw = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_bytes_atomic(path, raw)


# --- Config & Proxy (stdlib) -------------------------------------------------


def read_saved_config(base: Path = ROOT) -> dict[str, str]:
    cfg = base / "config" / "config.json"
    if not cfg.is_file():
        return {}
    try:
        parsed = json.loads(cfg.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items() if v is not None}
    except (OSError, ValueError):
        pass
    return {}


def save_proxy_to_config(proxy_url: str, base: Path = ROOT) -> None:
    parts = urlsplit(proxy_url if "://" in proxy_url else f"http://{proxy_url}")
    scheme = (parts.scheme or "http").lower()
    if scheme in ("socks5h", "socks"):
        scheme = "socks5"
    host = parts.hostname or ""
    port = str(parts.port or "")
    if not host or not port:
        return
    cfg_path = base / "config" / "config.json"
    existing: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
            else:
                return
        except (OSError, ValueError):
            # Never clobber a malformed config file.
            return
    existing["PROXY_PROTOCOL"] = scheme
    existing["PROXY_HOST"] = host
    existing["PROXY_PORT"] = port
    write_json_atomic(cfg_path, existing)


def resolve_effective_proxy(cli_proxy: str, cfg: dict[str, str]) -> str:
    if cli_proxy.strip():
        raw = cli_proxy.strip()
        return raw if "://" in raw else f"http://{raw}"
    host = cfg.get("PROXY_HOST", "").strip()
    port = cfg.get("PROXY_PORT", "").strip()
    proto = cfg.get("PROXY_PROTOCOL", "http").strip().lower() or "http"
    if host and port:
        h = f"[{host}]" if ":" in host and not host.startswith("[") else host
        return f"{proto}://{h}:{port}"
    return ""


class _Socks5HTTPConnection:
    """Minimal stdlib SOCKS5 tunnel helper for `urllib` HTTPS/HTTP downloads."""

    @staticmethod
    def connect_socks5(proxy_host: str, proxy_port: int, dst_host: str, dst_port: int, timeout: float = 20.0) -> socket.socket:
        sock = socket.create_connection((proxy_host, proxy_port), timeout=timeout)
        try:
            sock.sendall(b"\x05\x01\x00")
            greeting = sock.recv(2)
            if len(greeting) < 2 or greeting[0] != 5 or greeting[1] != 0:
                raise OSError("SOCKS5 代理握手失败或需要鉴权")
            host_bytes = dst_host.encode("idna")
            req = b"\x05\x01\x00\x03" + bytes([len(host_bytes)]) + host_bytes + dst_port.to_bytes(2, "big")
            sock.sendall(req)
            resp = sock.recv(4)
            if len(resp) < 4 or resp[1] != 0:
                raise OSError(f"SOCKS5 连接目标主机失败 (code={resp[1] if len(resp) > 1 else -1})")
            atyp = resp[3]
            if atyp == 1:
                sock.recv(4 + 2)
            elif atyp == 3:
                alen = sock.recv(1)[0]
                sock.recv(alen + 2)
            elif atyp == 4:
                sock.recv(16 + 2)
            return sock
        except BaseException:
            sock.close()
            raise


def is_allowed_release_url(url: str) -> bool:
    parts = urlsplit((url or "").strip())
    host = (parts.hostname or "").lower()
    if parts.scheme == "http" and host in ("127.0.0.1", "localhost"):
        return True
    if parts.scheme != "https" or not host:
        return False
    return any(
        host == suffix or host.endswith(f".{suffix}")
        for suffix in ALLOWED_RELEASE_HOSTS
    )


class _StrictReleaseRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if not is_allowed_release_url(newurl):
            raise ValueError(f"拒绝重定向至非受信任更新地址：{newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def http_get_bytes(
    url: str,
    *,
    proxy_url: str = "",
    timeout: float = 30.0,
    max_bytes: int = 0,
    require_allowed_release_host: bool = False,
) -> bytes:
    current_url = url
    for _redirect in range(6):
        if require_allowed_release_host and not is_allowed_release_url(current_url):
            raise ValueError(f"拒绝访问非受信任更新地址：{current_url}")
        parsed = urlsplit(current_url)
        if proxy_url and proxy_url.lower().startswith("socks5"):
            p = urlsplit(proxy_url)
            dst_port = parsed.port or (443 if parsed.scheme == "https" else 80)
            raw_sock = _Socks5HTTPConnection.connect_socks5(
                p.hostname or "127.0.0.1",
                int(p.port or 1080),
                parsed.hostname or "",
                dst_port,
                timeout=timeout,
            )
            if parsed.scheme == "https":
                ctx = ssl.create_default_context()
                conn_sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=parsed.hostname)
            else:
                conn_sock = raw_sock
            try:
                path_q = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
                req_head = (
                    f"GET {path_q} HTTP/1.1\r\n"
                    f"Host: {parsed.netloc}\r\n"
                    f"User-Agent: {USER_AGENT}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
                conn_sock.sendall(req_head)
                chunks: list[bytes] = []
                total_read = 0
                while True:
                    buf = conn_sock.recv(65536)
                    if not buf:
                        break
                    chunks.append(buf)
                    total_read += len(buf)
                    if max_bytes > 0 and total_read >= max_bytes + 16384:
                        break
                raw_resp = b"".join(chunks)
            finally:
                conn_sock.close()
            head_raw, _, body = raw_resp.partition(b"\r\n\r\n")
            headers_lines = head_raw.decode("iso-8859-1", errors="replace").splitlines()
            status_parts = headers_lines[0].split(" ", 2) if headers_lines else []
            code = int(status_parts[1]) if len(status_parts) >= 2 and status_parts[1].isdigit() else 0
            hdrs = {}
            for line in headers_lines[1:]:
                if ":" in line:
                    hk, hv = line.split(":", 1)
                    hdrs[hk.strip().lower()] = hv.strip()
            if code in (301, 302, 303, 307, 308) and "location" in hdrs:
                current_url = urljoin(current_url, hdrs["location"])
                continue
            if code != 200:
                raise urllib.error.HTTPError(current_url, code, f"HTTP {code}", None, None)  # type: ignore[arg-type]
            if hdrs.get("transfer-encoding", "").lower() == "chunked":
                decoded = bytearray()
                view = body
                while view:
                    rn = view.find(b"\r\n")
                    if rn < 0:
                        break
                    size_hex = view[:rn].split(b";", 1)[0].strip()
                    csize = int(size_hex, 16)
                    if csize == 0:
                        break
                    start = rn + 2
                    decoded.extend(view[start : start + csize])
                    view = view[start + csize + 2 :]
                body = bytes(decoded)
            return body[:max_bytes] if max_bytes > 0 else body

        handlers: list[Any] = []
        if require_allowed_release_host:
            handlers.append(_StrictReleaseRedirectHandler())
        if proxy_url:
            handlers.append(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
        else:
            handlers.append(urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*handlers)
        req = urllib.request.Request(current_url, headers={"User-Agent": USER_AGENT})
        with opener.open(req, timeout=timeout) as resp:
            return resp.read(max_bytes) if max_bytes > 0 else resp.read()
    raise OSError("HTTP 重定向次数过多")


# --- Dependency Fingerprint & Environment Management ------------------------


def compute_dependency_fingerprint(base: Path = ROOT) -> str:
    """Hash `pyproject.toml` + `uv.lock` while ignoring the project's own version bump."""
    pyproject_path = base / "pyproject.toml"
    lock_path = base / "uv.lock"
    try:
        py_data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        lock_data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
        pkgs = lock_data.get("package")
        if isinstance(pkgs, list):
            virtual_self = [
                p for p in pkgs
                if isinstance(p, dict)
                and p.get("name") == "jav-sub"
                and p.get("source") == {"virtual": "."}
            ]
            if len(virtual_self) == 1:
                if isinstance(py_data.get("project"), dict):
                    py_data["project"].pop("version", None)
                virtual_self[0].pop("version", None)
                blob = json.dumps([py_data, lock_data], sort_keys=True).encode("utf-8")
                return sha256_bytes(blob)
    except Exception:
        pass
    h = hashlib.sha256()
    for p in (pyproject_path, lock_path):
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def venv_python_exe(base: Path = ROOT) -> Path:
    if os.name == "nt":
        return base / ".venv" / "Scripts" / "python.exe"
    return base / ".venv" / "bin" / "python"


def venv_pythonw_exe(base: Path = ROOT) -> Path:
    if os.name == "nt":
        pyw = base / ".venv" / "Scripts" / "pythonw.exe"
        if pyw.is_file():
            return pyw
    return venv_python_exe(base)


def verify_venv_imports(base: Path = ROOT) -> tuple[bool, str]:
    py = venv_python_exe(base)
    if not py.is_file():
        return (False, "缺少 .venv Python 环境")
    check_code = (
        "import importlib.util, sys; "
        f"mods = {REQUIRED_IMPORTS!r}; "
        "missing = [m for m in mods if importlib.util.find_spec(m) is None]; "
        "sys.exit(0 if not missing else (print(','.join(missing)) or 1))"
    )
    try:
        res = subprocess.run(
            [str(py), "-c", check_code],
            capture_output=True,
            text=True,
            timeout=25,
            **_no_window_kwargs(),
        )
        if res.returncode == 0:
            return (True, "")
        return (False, f"缺少依赖包: {res.stdout.strip() or res.stderr.strip()}")
    except (OSError, subprocess.SubprocessError) as exc:
        return (False, str(exc))


def environment_is_current(base: Path = ROOT) -> bool:
    stamp_path = base / ".venv" / INSTALL_STAMP_FILE
    if not stamp_path.is_file() or not venv_python_exe(base).is_file():
        return False
    try:
        stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if stamp.get("fingerprint") != compute_dependency_fingerprint(base):
        return False
    ok, _ = verify_venv_imports(base)
    return ok


def find_or_bootstrap_uv(base: Path = ROOT, *, proxy_url: str = "") -> Path:
    exe_name = "uv.exe" if os.name == "nt" else "uv"
    for candidate in (base / exe_name, base / "bin" / exe_name):
        if candidate.is_file():
            return candidate
    found = shutil.which("uv")
    if found:
        return Path(found)

    print("正在准备 uv 包管理器...", flush=True)
    meta = json.loads(http_get_bytes(PYPI_UV_JSON_URL, proxy_url=proxy_url, timeout=25).decode("utf-8"))
    wheel_url = ""
    for item in meta.get("urls") or []:
        fn = str(item.get("filename") or "")
        if fn.endswith("win_amd64.whl") or ("py3-none-win_amd64" in fn):
            wheel_url = str(item.get("url") or "")
            break
    if not wheel_url:
        raise RuntimeError("未能从 PyPI 找到适用于 Windows x64 的 uv 安装包")

    wheel_bytes = http_get_bytes(wheel_url, proxy_url=proxy_url, timeout=90)
    target_uv = base / "bin" / exe_name
    target_uv.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_d:
        whl = Path(tmp_d) / "uv.whl"
        whl.write_bytes(wheel_bytes)
        with zipfile.ZipFile(whl, "r") as zf:
            for info in zf.infolist():
                if info.filename.endswith(f"/{exe_name}") or info.filename == exe_name:
                    write_bytes_atomic(target_uv, zf.read(info))
                    return target_uv
    raise RuntimeError("下载的 uv wheel 中未包含 uv.exe")


def maybe_prompt_first_run_proxy(base: Path, *, yes: bool) -> str:
    if yes or not sys.stdin or not sys.stdin.isatty():
        return ""
    print("正在测试依赖源连接速度...", flush=True)
    t0 = time.perf_counter()
    try:
        data = http_get_bytes(PYPI_PROBE_HOST_URL, timeout=8, max_bytes=256 * 1024)
        dt = max(0.05, time.perf_counter() - t0)
        kbps = (len(data) / 1024.0) / dt
        print(f"当前直连响应正常 ({kbps:.0f} KB/s)。直接按回车继续，或输入 y 配置本地代理: ", end="", flush=True)
    except Exception:
        print("直连测试较慢或失败。建议输入 y 配置本地代理（直接回车则继续直连）: ", end="", flush=True)
    choice = sys.stdin.readline().strip().lower()
    if choice != "y":
        return ""
    print("请输入代理地址（例如 http://127.0.0.1:7890 或 socks5://127.0.0.1:1080）: ", end="", flush=True)
    entered = sys.stdin.readline().strip()
    if entered:
        save_proxy_to_config(entered, base)
    return entered


def sync_environment(
    base: Path = ROOT,
    *,
    proxy_url: str = "",
    reinstall: bool = False,
    yes: bool = False,
    stdout_to_stderr: bool = False,
) -> None:
    if reinstall:
        shutil.rmtree(base / ".venv", ignore_errors=True)
    if not proxy_url and not (base / ".venv").exists():
        picked = maybe_prompt_first_run_proxy(base, yes=yes)
        if picked:
            proxy_url = picked if "://" in picked else f"http://{picked}"

    uv_exe = find_or_bootstrap_uv(base, proxy_url=proxy_url)
    env = dict(os.environ)
    env["UV_PYTHON_INSTALL_DIR"] = str((base / ".python").resolve())
    env["UV_CACHE_DIR"] = str((base / "cache" / "uv").resolve())
    env["UV_LINK_MODE"] = "copy"
    if proxy_url:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env[k] = proxy_url

    print("正在同步 Python 运行环境（约 75 MB，支持断点续传）...", flush=True)
    cmd = [str(uv_exe), "sync", "--frozen", "--no-dev"]
    if not (base / ".git").exists():
        cmd.append("--no-cache")
    sync_kw = _child_console_kwargs()
    if stdout_to_stderr and "stderr" in sync_kw:
        sync_kw["stdout"] = sync_kw["stderr"]
    res = subprocess.run(cmd, cwd=str(base), env=env, **sync_kw)
    if res.returncode != 0:
        raise RuntimeError(f"uv sync 执行失败 (退出码 {res.returncode})")

    ok, problem = verify_venv_imports(base)
    if not ok:
        raise RuntimeError(f"环境同步后依赖自检未通过：{problem}")

    write_json_atomic(
        base / ".venv" / INSTALL_STAMP_FILE,
        {
            "fingerprint": compute_dependency_fingerprint(base),
            "synced_at": int(time.time()),
        },
    )


# --- Release Index Sweep & Pending Update Overlay ----------------------------


def active_other_window_exists(base: Path = ROOT) -> bool:
    slots_dir = base / "tmp" / "launcher" / "slots"
    if not slots_dir.is_dir():
        return False
    my_pid = os.getpid()
    for slot_file in slots_dir.glob("slot-*.json"):
        try:
            data = json.loads(slot_file.read_text(encoding="utf-8"))
            pid = int(data.get("pid") or 0)
        except (OSError, ValueError):
            continue
        if pid <= 0 or pid == my_pid:
            continue
        if os.name == "nt":
            probe = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True,
                text=True,
                **_no_window_kwargs(),
            )
            if str(pid) in probe.stdout:
                return True
    return False


def cleanup_old_exe_backups(base: Path = ROOT) -> None:
    for old_file in base.glob("jav-sub.exe.old*"):
        try:
            old_file.unlink(missing_ok=True)
        except OSError:
            pass


def write_release_index(payload_root: Path) -> Path:
    root_resolved = Path(payload_root).resolve()
    files = sorted(
        p.relative_to(root_resolved).as_posix()
        for p in root_resolved.rglob("*")
        if p.is_file() and p.name != RELEASE_INDEX_NAME
    )
    files.append(RELEASE_INDEX_NAME)
    files.sort()
    index_path = root_resolved / RELEASE_INDEX_NAME
    write_json_atomic(index_path, {"schema": RELEASE_INDEX_SCHEMA, "files": files})
    return index_path


def read_release_index(payload_root: Path) -> list[str] | None:
    index_path = Path(payload_root).resolve() / RELEASE_INDEX_NAME
    if not index_path.is_file():
        return None
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        files = data.get("files")
        if data.get("schema") != RELEASE_INDEX_SCHEMA or not isinstance(files, list):
            return None
        normalized = [str(f).replace("\\", "/").strip("/") for f in files]
    except (OSError, ValueError):
        return None
    low = {f.lower() for f in normalized}
    if "launcher.py" not in low or not any(f.startswith("src/") for f in low):
        return None
    return normalized


def sweep_upgrade_leftovers(base: Path = ROOT) -> None:
    if (base / ".git").exists():
        return
    index_path = base / RELEASE_INDEX_NAME
    if not index_path.is_file():
        return
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        files = data.get("files")
        if data.get("schema") != RELEASE_INDEX_SCHEMA or not isinstance(files, list):
            return
        keep = {str(f).replace("\\", "/").strip("/").lower() for f in files}
    except (OSError, ValueError):
        return
    if "launcher.py" not in keep or not any(p.startswith("src/") for p in keep):
        return

    leftovers_root = base / "tmp" / "upgrade-leftovers" / time.strftime("%Y%m%d_%H%M%S")
    src_dir = base / "src"
    if src_dir.is_dir():
        for item in list(src_dir.rglob("*")):
            if not item.is_file() or "__pycache__" in item.parts or item.suffix in (".pyc", ".pyo"):
                continue
            rel = item.relative_to(base).as_posix().lower()
            if rel not in keep:
                dest = leftovers_root / item.relative_to(base)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(item), str(dest))


def _verify_staged_against_manifest(staged_dir: Path, manifest_path: Path) -> list[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != RELEASE_MANIFEST_SCHEMA:
        raise ValueError("升级清单 schema 不匹配")
    index_path = staged_dir / RELEASE_INDEX_NAME
    if not index_path.is_file():
        raise ValueError("更新包缺少 release-files.json 文件索引")
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index_data, dict) or index_data.get("schema") != RELEASE_INDEX_SCHEMA:
        raise ValueError("release-files.json schema 无效")
    files = [str(f).replace("\\", "/").strip("/") for f in (index_data.get("files") or [])]
    if not files:
        raise ValueError("升级索引文件为空")

    for rel in files:
        top = rel.split("/", 1)[0].lower()
        if top in FORBIDDEN_UPDATE_ROOTS or ".." in rel.split("/"):
            raise ValueError(f"非法升级目标路径: {rel}")

    dist_entries = [
        e for e in (manifest.get("files") or [])
        if isinstance(e, dict) and e.get("root") == "dist"
    ]
    if not dist_entries:
        raise ValueError("升级清单缺少 dist 条目")
    expected_paths: set[str] = set()
    for entry in dist_entries:
        rel = str(entry.get("path") or "").replace("\\", "/").strip("/")
        expected = str(entry.get("sha256") or "").lower()
        expected_paths.add(rel.lower())
        fpath = staged_dir / Path(*rel.split("/"))
        if not fpath.is_file() or sha256_file(fpath).lower() != expected:
            raise ValueError(f"暂存更新文件哈希校验未通过: {rel}")
    for path in staged_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(staged_dir).as_posix().lower()
        if rel not in expected_paths:
            raise ValueError(f"暂存更新包含未登记的额外文件: {rel}")
    return files


def apply_pending_update_if_present(base: Path = ROOT) -> str:
    """Return `'none'`, `'applied'`, or raise on transient lock/error."""
    updates_dir = base / "tmp" / "updates"
    pending_file = updates_dir / PENDING_UPDATE_NAME
    if not pending_file.is_file():
        return "none"
    if (base / ".git").exists():
        shutil.rmtree(updates_dir, ignore_errors=True)
        return "none"
    if active_other_window_exists(base):
        raise RuntimeError("检测到同目录下仍有其他 jav-sub 窗口正在运行，请先关闭后再完成升级。")

    try:
        meta = json.loads(pending_file.read_text(encoding="utf-8"))
        staged_dir = (updates_dir / str(meta.get("staged_dir") or "staged")).resolve()
        manifest_path = (updates_dir / str(meta.get("manifest_file") or RELEASE_MANIFEST_NAME)).resolve()
        if not staged_dir.is_dir() or not manifest_path.is_file():
            shutil.rmtree(updates_dir, ignore_errors=True)
            return "none"
        expected_man_sha = str(meta.get("manifest_sha256") or "").lower()
        if expected_man_sha and sha256_file(manifest_path).lower() != expected_man_sha:
            shutil.rmtree(updates_dir, ignore_errors=True)
            return "none"
        files = _verify_staged_against_manifest(staged_dir, manifest_path)
    except ValueError:
        shutil.rmtree(updates_dir, ignore_errors=True)
        return "none"

    manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_by_rel = {
        str(e.get("path") or "").replace("\\", "/").strip("/").lower(): str(e.get("sha256") or "").lower()
        for e in (manifest_obj.get("files") or [])
        if isinstance(e, dict) and e.get("root") == "dist"
    }

    print(f"正在应用新版本 v{meta.get('version', '')} ...", flush=True)
    exe_rel = "jav-sub.exe"
    non_exe = [f for f in files if f.lower() != exe_rel]

    for rel in non_exe:
        src = staged_dir / Path(*rel.split("/"))
        dst = base / Path(*rel.split("/"))
        # Skip rewriting already-identical files (e.g. hardlinked/reused bin/* DLLs).
        if dst.is_file() and not dst.is_symlink():
            try:
                if os.path.samefile(src, dst):
                    continue
            except OSError:
                pass
            exp_sha = expected_by_rel.get(rel.lower(), "")
            if exp_sha and sha256_file(dst).lower() == exp_sha:
                continue
        write_bytes_atomic(dst, src.read_bytes())

    staged_exe = staged_dir / exe_rel
    if staged_exe.is_file():
        live_exe = base / exe_rel
        backup_exe = base / f"jav-sub.exe.old.{os.getpid()}"
        backup_exe.unlink(missing_ok=True)
        had_live = live_exe.is_file()
        if had_live:
            os.replace(live_exe, backup_exe)
        try:
            write_bytes_atomic(live_exe, staged_exe.read_bytes())
        except BaseException:
            if had_live and backup_exe.is_file() and not live_exe.exists():
                os.replace(backup_exe, live_exe)
            raise

    shutil.rmtree(updates_dir, ignore_errors=True)
    sweep_upgrade_leftovers(base)
    return "applied"


def _extract_zip_to_stage_cli(zip_path: Path, stage_dir: Path) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = stage_dir.resolve()
    seen_casefold: set[str] = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if not infos:
            raise ValueError("更新压缩包为空")
        parts_all = [Path(i.filename.replace("\\", "/")).parts for i in infos]
        strip_top = (
            all(len(p) > 1 for p in parts_all)
            and len({p[0].lower() for p in parts_all}) == 1
            and parts_all[0][0].lower() == "jav-sub"
        )
        for info in infos:
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"更新压缩包不允许包含符号链接: {info.filename}")
            parts = Path(info.filename.replace("\\", "/")).parts
            if strip_top:
                parts = parts[1:]
            rel_p = "/".join(parts).strip("/")
            top = rel_p.split("/", 1)[0].lower() if rel_p else ""
            if not rel_p or top in FORBIDDEN_UPDATE_ROOTS or ".." in parts:
                raise ValueError(f"不安全的压缩包路径: {rel_p}")
            key = rel_p.lower()
            if key in seen_casefold:
                raise ValueError(f"更新压缩包存在大小写冲突路径: {rel_p}")
            seen_casefold.add(key)
            dest = (root_resolved / Path(*parts)).resolve()
            if not dest.is_relative_to(root_resolved):
                raise ValueError(f"不安全的压缩包路径: {rel_p}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=512 * 1024)
                dst.flush()
                os.fsync(dst.fileno())


def _local_bin_matches_manifest_cli(base: Path, manifest: dict[str, Any]) -> list[tuple[str, str]] | None:
    dist_entries = [
        e for e in (manifest.get("files") or [])
        if isinstance(e, dict) and e.get("root") == "dist"
    ]
    bin_entries: list[tuple[str, str]] = []
    for entry in dist_entries:
        rel = str(entry.get("path") or "").replace("\\", "/").strip("/")
        if not rel.lower().startswith("bin/"):
            continue
        if ".." in rel.split("/"):
            return None
        sha = str(entry.get("sha256") or "").strip().lower()
        if len(sha) != 64:
            return None
        bin_entries.append((rel, sha))
    if not bin_entries:
        return None
    root_resolved = base.resolve()
    for rel, expected_sha in bin_entries:
        candidate = base / Path(*rel.split("/"))
        try:
            if candidate.is_symlink() or not candidate.is_file():
                return None
            if not candidate.resolve().is_relative_to(root_resolved):
                return None
            if sha256_file(candidate).lower() != expected_sha:
                return None
        except OSError:
            return None
    return bin_entries


def _hydrate_staged_bin_cli(base: Path, stage_dir: Path, bin_entries: list[tuple[str, str]]) -> None:
    for rel, _sha in bin_entries:
        src = base / Path(*rel.split("/"))
        dest = stage_dir / Path(*rel.split("/"))
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"轻量更新包意外包含 bin 文件: {rel}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dest)
        except OSError:
            with src.open("rb") as fin, dest.open("wb") as fout:
                shutil.copyfileobj(fin, fout, length=1024 * 1024)
                fout.flush()
                os.fsync(fout.fileno())


def _resolve_asset_sha_cli(
    sha_url: str,
    asset: dict[str, Any],
    *,
    proxy_url: str,
    label: str,
    ignore_404: bool = False,
) -> str:
    sidecar_sha = ""
    if sha_url:
        sha_txt: str | None = None
        try:
            sha_txt = http_get_bytes(
                sha_url,
                proxy_url=proxy_url,
                timeout=20,
                require_allowed_release_host=True,
            ).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if not (ignore_404 and exc.code == 404):
                raise
        if sha_txt is not None:
            m = _SHA256_HEX_RE.search(sha_txt)
            if not m:
                raise RuntimeError(f"{label} .sha256 校验文件格式无效")
            sidecar_sha = m.group(1).lower()
    digest = str(asset.get("digest") or "")
    digest_sha = digest.split("sha256:", 1)[1].strip().lower() if digest.startswith("sha256:") else ""
    if sidecar_sha and digest_sha and sidecar_sha != digest_sha:
        raise RuntimeError(f"{label} GitHub 资产摘要与 .sha256 文件不一致")
    return sidecar_sha or digest_sha


def _has_unfinished_jobs_in_db(base: Path) -> bool:
    import sqlite3

    db_path = base / "cache" / "web" / "state.db"
    if not db_path.is_file():
        return False
    conn = None
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
        row = conn.execute(
            "SELECT 1 FROM jobs WHERE status IN ('queued', 'running', 'cancelling', 'paused') LIMIT 1"
        ).fetchone()
        return row is not None
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return False
        return True
    except sqlite3.Error:
        return True
    finally:
        if conn is not None:
            conn.close()


def run_cli_online_update(
    base: Path = ROOT,
    *,
    proxy_url: str = "",
    yes: bool = False,
    out_applied: list[bool] | None = None,
) -> int:
    if (base / ".git").exists():
        print("当前为 Git 源码目录，请使用 git pull 更新。")
        return 1
    if active_other_window_exists(base):
        print("请先关闭正在运行的 jav-sub 窗口后再执行 --update。", file=sys.stderr)
        return 1
    if _has_unfinished_jobs_in_db(base):
        print("队列中仍有未结束的任务，请完成或取消后再更新。", file=sys.stderr)
        return 1

    cur_ver = read_local_version(base)
    cur_sem = parse_semver(cur_ver) or (0, 0, 0)
    print(f"当前版本: v{cur_ver}，正在检查 GitHub 最新稳定版...", flush=True)

    raw_rel = http_get_bytes(
        GITHUB_LATEST_RELEASE_URL,
        proxy_url=proxy_url,
        timeout=25,
        require_allowed_release_host=True,
    )
    rel = json.loads(raw_rel.decode("utf-8"))
    if rel.get("draft") or rel.get("prerelease"):
        print("当前已是最新稳定版。")
        return 0
    remote_sem = parse_semver(str(rel.get("tag_name") or ""))
    if remote_sem is None or remote_sem <= cur_sem:
        print(f"当前已是最新版本 (v{cur_ver})。")
        return 0

    remote_ver = f"{remote_sem[0]}.{remote_sem[1]}.{remote_sem[2]}"
    if not yes and sys.stdin and sys.stdin.isatty():
        print(f"发现新版本 v{remote_ver}，是否立即下载并升级？[Y/n]: ", end="", flush=True)
        ans = sys.stdin.readline().strip().lower()
        if ans not in ("", "y", "yes"):
            print("已取消升级。")
            return 0

    assets = {str(a.get("name") or ""): a for a in (rel.get("assets") or []) if isinstance(a, dict)}
    zip_asset = assets.get(UPDATE_ARCHIVE_NAME) or {}
    zip_url = str(zip_asset.get("browser_download_url") or "")
    sha_url = str((assets.get(UPDATE_SHA256_NAME) or {}).get("browser_download_url") or "")
    light_asset = assets.get(UPDATE_LIGHT_ARCHIVE_NAME) or {}
    light_url = str(light_asset.get("browser_download_url") or "")
    light_sha_url = str((assets.get(UPDATE_LIGHT_SHA256_NAME) or {}).get("browser_download_url") or "")
    man_url = str((assets.get(RELEASE_MANIFEST_NAME) or {}).get("browser_download_url") or "")
    if not zip_url or not man_url:
        raise RuntimeError("新版本缺少升级压缩包或校验清单资产")

    updates_dir = base / "tmp" / "updates"
    shutil.rmtree(updates_dir, ignore_errors=True)
    updates_dir.mkdir(parents=True, exist_ok=True)
    man_path = updates_dir / RELEASE_MANIFEST_NAME
    active_stage_dir: Path | None = None

    try:
        man_bytes = http_get_bytes(
            man_url,
            proxy_url=proxy_url,
            timeout=30,
            require_allowed_release_host=True,
        )
        manifest = json.loads(man_bytes.decode("utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema") != RELEASE_MANIFEST_SCHEMA:
            raise RuntimeError("升级清单 schema 不匹配")
        git_meta = manifest.get("git")
        if git_meta is not None and (not isinstance(git_meta, dict) or bool(git_meta.get("dirty"))):
            raise RuntimeError("拒绝安装来自未提交脏工作区的发行包")
        if not any(
            isinstance(e, dict) and e.get("root") == "dist"
            for e in (manifest.get("files") or [])
        ):
            raise RuntimeError("升级清单缺少 dist 条目")
        write_bytes_atomic(man_path, man_bytes)

        files: list[str] | None = None
        bin_entries: list[tuple[str, str]] | None = None
        if light_url:
            print("正在校验本地 FFmpeg 组件...", flush=True)
            bin_entries = _local_bin_matches_manifest_cli(base, manifest)

        if light_url and bin_entries:
            light_expected_sha = _resolve_asset_sha_cli(
                light_sha_url,
                light_asset,
                proxy_url=proxy_url,
                label="轻量更新包",
                ignore_404=True,
            )
            if light_expected_sha:
                print(f"正在下载 v{remote_ver} 轻量更新包...", flush=True)
                light_bytes: bytes | None = None
                try:
                    light_bytes = http_get_bytes(
                        light_url,
                        proxy_url=proxy_url,
                        timeout=180,
                        require_allowed_release_host=True,
                    )
                except urllib.error.HTTPError as exc:
                    if exc.code != 404:
                        raise
                    print("轻量更新包不可用 (404)，改用完整更新包...", flush=True)

                if light_bytes is not None:
                    if sha256_bytes(light_bytes).lower() != light_expected_sha:
                        raise RuntimeError("轻量更新包 SHA-256 校验不匹配")
                    light_zip_path = updates_dir / UPDATE_LIGHT_ARCHIVE_NAME
                    write_bytes_atomic(light_zip_path, light_bytes)
                    light_stage_dir = Path(
                        tempfile.mkdtemp(prefix="staged-light-", dir=str(updates_dir))
                    )
                    try:
                        _extract_zip_to_stage_cli(light_zip_path, light_stage_dir)
                        light_zip_path.unlink(missing_ok=True)
                        _hydrate_staged_bin_cli(base, light_stage_dir, bin_entries)
                        files = _verify_staged_against_manifest(light_stage_dir, man_path)
                        active_stage_dir = light_stage_dir
                    except (ValueError, zipfile.BadZipFile) as exc:
                        light_zip_path.unlink(missing_ok=True)
                        shutil.rmtree(light_stage_dir, ignore_errors=True)
                        print(f"轻量更新包与清单不匹配 ({exc})，改用完整更新包...", flush=True)

        if files is None:
            expected_zip_sha = _resolve_asset_sha_cli(
                sha_url,
                zip_asset,
                proxy_url=proxy_url,
                label="完整更新包",
                ignore_404=False,
            )
            if not expected_zip_sha:
                raise RuntimeError("无法获取升级包 SHA-256 摘要")

            print(f"正在下载 v{remote_ver} 完整更新包...", flush=True)
            zip_bytes = http_get_bytes(
                zip_url,
                proxy_url=proxy_url,
                timeout=300,
                require_allowed_release_host=True,
            )
            if sha256_bytes(zip_bytes).lower() != expected_zip_sha:
                raise RuntimeError("完整更新包 SHA-256 校验不匹配")

            zip_path = updates_dir / UPDATE_ARCHIVE_NAME
            write_bytes_atomic(zip_path, zip_bytes)
            full_stage_dir = Path(
                tempfile.mkdtemp(prefix="staged-full-", dir=str(updates_dir))
            )
            _extract_zip_to_stage_cli(zip_path, full_stage_dir)
            zip_path.unlink(missing_ok=True)
            files = _verify_staged_against_manifest(full_stage_dir, man_path)
            active_stage_dir = full_stage_dir

        write_json_atomic(
            updates_dir / PENDING_UPDATE_NAME,
            {
                "schema": "pending_update_v2",
                "version": remote_ver,
                "staged_dir": active_stage_dir.name if active_stage_dir is not None else "staged",
                "manifest_file": RELEASE_MANIFEST_NAME,
                "manifest_sha256": sha256_bytes(man_bytes),
                "files": files,
            },
        )
    except BaseException:
        shutil.rmtree(updates_dir, ignore_errors=True)
        raise

    # Keep verified pending update files if overlay fails midway (e.g. locked file)
    # so the next launch can resume and finish installing cleanly.
    outcome = apply_pending_update_if_present(base)
    if outcome != "applied":
        raise RuntimeError(f"未能应用已暂存的更新 v{remote_ver}（状态: {outcome}）")

    if out_applied is not None:
        out_applied.append(True)
    print(f"已成功升级至 v{remote_ver}。", flush=True)
    return 0


def relaunch_clean_executable(base: Path, raw_args: list[str]) -> int:
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("_MEI", "_PYI"))
    }
    target = [str(base / "jav-sub.exe"), *raw_args] if FROZEN else [sys.executable, str(base / "bootstrap.py"), *raw_args]
    return subprocess.call(target, cwd=str(base), env=clean_env)


def run_doctor(base: Path, *, proxy_url: str, yes: bool) -> int:
    print(f"=== jav-sub v{read_local_version(base)} 启动器自检 ===", flush=True)
    for required in ("launcher.py", "pyproject.toml", "uv.lock", "src"):
        if not (base / required).exists():
            print(f"[ERROR] 程序文件不完整，缺少 {required}。请重新解压同版本发布包覆盖修复。", file=sys.stderr)
            return 1
    if not (base / ".git").exists() and not environment_is_current(base):
        print("检测到运行环境缺失或未同步，正在自动修复...", flush=True)
        sync_environment(base, proxy_url=proxy_url, yes=yes)
    py = venv_python_exe(base)
    if py.is_file():
        return subprocess.call(
            [str(py), str(base / "launcher.py"), "doctor"],
            cwd=str(base),
            **_child_console_kwargs(),
        )
    print("[ERROR] 缺少 .venv/Scripts/python.exe，请先在项目根目录运行 uv sync 初始化环境。", file=sys.stderr)
    return 1


def _configure_utf8_stdio() -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")
    if FROZEN:
        _attach_parent_console_if_needed()
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    raw_args = list(sys.argv[1:] if argv is None else argv)

    cleanup_old_exe_backups(ROOT)

    # Pass headless CLI subcommands straight through once environment is ready.
    if raw_args and raw_args[0] in CLI_PASSTHROUGH_SUBCOMMANDS:
        cfg = read_saved_config(ROOT)
        proxy = resolve_effective_proxy("", cfg)
        if not environment_is_current(ROOT):
            _ensure_interactive_console()
            if "--json" in raw_args:
                with contextlib.redirect_stdout(sys.stderr):
                    sync_environment(ROOT, proxy_url=proxy, yes=True, stdout_to_stderr=True)
            else:
                sync_environment(ROOT, proxy_url=proxy, yes=True)
        return subprocess.call(
            [str(venv_python_exe(ROOT)), str(ROOT / "launcher.py"), *raw_args],
            cwd=str(ROOT),
            **_child_console_kwargs(),
        )

    parser = argparse.ArgumentParser(prog="jav-sub", description="jav-sub 启动与安装引导器")
    parser.add_argument("--update", action="store_true", help="检查并在线升级到最新稳定版")
    parser.add_argument("--doctor", action="store_true", help="自检并修复运行环境")
    parser.add_argument("--keep-console", action="store_true", help="窗口打开后保留命令行窗口")
    parser.add_argument("--no-window", action="store_true", help="仅启动本地 HTTP/SSE 服务，不打开桌面窗口")
    parser.add_argument("--proxy", default="", help="指定本次使用的 HTTP/HTTPS/SOCKS5 代理地址")
    parser.add_argument("--yes", action="store_true", help="自动确认提示，不等待交互输入")
    parser.add_argument("--reinstall", action="store_true", help="重新安装 .venv 运行环境")
    parser.add_argument("--install-only", action="store_true", help="仅完成安装/自检/更新后退出，不启动主窗口")
    args = parser.parse_args(raw_args)

    try:
        if (ROOT / "tmp" / "updates" / PENDING_UPDATE_NAME).is_file():
            _ensure_interactive_console()
        if apply_pending_update_if_present(ROOT) == "applied":
            if args.install_only:
                return 0
            _release_allocated_console()
            return relaunch_clean_executable(ROOT, raw_args)

        sweep_upgrade_leftovers(ROOT)

        cfg = read_saved_config(ROOT)
        proxy = resolve_effective_proxy(args.proxy, cfg)
        if args.proxy.strip():
            os.environ["JAV_SUB_CLI_PROXY"] = proxy

        if args.update:
            _ensure_interactive_console()
            applied: list[bool] = []
            rc = run_cli_online_update(ROOT, proxy_url=proxy, yes=args.yes, out_applied=applied)
            if rc == 0 and applied and not args.install_only and FROZEN:
                _release_allocated_console()
                return relaunch_clean_executable(ROOT, [a for a in raw_args if a != "--update"])
            return rc

        if args.doctor:
            _ensure_interactive_console()
            rc = run_doctor(ROOT, proxy_url=proxy, yes=args.yes)
            if rc != 0 or args.install_only:
                return rc

        if args.reinstall or not environment_is_current(ROOT):
            _ensure_interactive_console()
            sync_environment(ROOT, proxy_url=proxy, reinstall=args.reinstall, yes=args.yes)

        if args.install_only:
            return 0

        if args.no_window:
            rc = subprocess.call(
                [str(venv_python_exe(ROOT)), str(ROOT / "launcher.py"), "--no-window"],
                cwd=str(ROOT),
                **_child_console_kwargs(),
            )
        elif args.keep_console:
            _ensure_interactive_console()
            rc = subprocess.call(
                [str(venv_python_exe(ROOT)), str(ROOT / "launcher.py"), "--keep-console"],
                cwd=str(ROOT),
                **_child_console_kwargs(),
            )
        else:
            _release_allocated_console()
            rc = subprocess.call(
                [str(venv_pythonw_exe(ROOT)), str(ROOT / "launcher.py")],
                cwd=str(ROOT),
                **_no_window_kwargs(),
            )
        if rc == RESTART_FOR_UPDATE_EXIT_CODE:
            if not args.no_window:
                _ensure_interactive_console()
            if apply_pending_update_if_present(ROOT) == "applied":
                _release_allocated_console()
                return relaunch_clean_executable(ROOT, raw_args)
            return 0
        if rc != 0 and FROZEN:
            if not args.no_window:
                _ensure_interactive_console()
            try:
                print(
                    f"\n[jav-sub 启动失败] 主程序异常退出（退出码 {rc}）。"
                    "请查看 logs\\ 目录日志，或双击 jav-sub-cli.cmd 进行环境自检。",
                    file=sys.stderr,
                    flush=True,
                )
            except OSError:
                pass
            if (
                not args.no_window
                and not args.yes
                and (_ALLOCATED_CONSOLE or (sys.stdin and sys.stdin.isatty()))
            ):
                print("按回车键关闭窗口...", end="", flush=True)
                sys.stdin.readline()
        return rc
    except Exception as exc:
        if not args.no_window:
            _ensure_interactive_console()
        try:
            print(f"\n[jav-sub 启动错误] {exc}", file=sys.stderr, flush=True)
        except OSError:
            pass
        if (
            FROZEN
            and not args.no_window
            and not args.yes
            and (_ALLOCATED_CONSOLE or (sys.stdin and sys.stdin.isatty()))
        ):
            print("按回车键关闭窗口...", end="", flush=True)
            sys.stdin.readline()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
