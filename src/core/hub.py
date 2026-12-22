"""Proxy-aware HTTP clients, HuggingFace GGUF resolution, and managed llama.cpp runtime."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import httpx

from core.errors import AppError, FatalCudaError, JobCancelledError
from core.events import AppEvent, EventBus
from core.paths import (
    WorkspacePaths,
    has_reparse_point_between,
    is_reparse_point,
    no_window_kwargs as _no_window_kwargs,
    read_app_version,
    replace_atomically,
    write_json_atomic,
)
from core.settings import ConfigSnapshot

logger = logging.getLogger(__name__)

USER_AGENT = f"jav-sub/{read_app_version()}"
PINNED_LLAMACPP_VERSION = "v1.1.1"
PINNED_LLAMACPP_ABI_TAG = "b12977"
REQUIRED_GGML_DLLS = ("ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "llama.dll")
REQUIRED_CUDA_DLL = "cublas64_13.dll"


@dataclass(frozen=True)
class PinnedRuntimeSpec:
    version: str
    tag: str
    archive_name: str
    archive_url: str
    archive_sha256: str
    cudart_name: str
    cudart_url: str
    cudart_sha256: str


PINNED_CUDA13_RUNTIME = PinnedRuntimeSpec(
    version=PINNED_LLAMACPP_VERSION,
    tag=PINNED_LLAMACPP_ABI_TAG,
    archive_name="llama-b12977-bin-win-cuda-13.5-x64.zip",
    archive_url=(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
        "llama-b12977-bin-win-cuda-13.5-x64.zip"
    ),
    archive_sha256="9498ee96fc0f1864422d0d9cc82edb0d5e604e3dc1b4dc80560d356a5d623a6e",
    cudart_name="cudart-llama-bin-win-cuda-13.5-x64.zip",
    cudart_url=(
        "https://github.com/ggml-org/llama.cpp/releases/download/b12977/"
        "cudart-llama-bin-win-cuda-13.5-x64.zip"
    ),
    cudart_sha256="c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
)

_RUNTIME_LOCK = threading.Condition(threading.Lock())
_RUNTIME_INSTALLING = False
_PREFETCH_LOCK = threading.Lock()
_PREFETCH_THREAD: threading.Thread | None = None


def is_rate_limit_response(resp: httpx.Response) -> bool:
    """Return True when an HTTP response indicates explicit rate limiting (429 or rate-limited 403)."""
    if resp.status_code == 429:
        return True
    if resp.status_code != 403:
        return False
    if str(resp.headers.get("x-ratelimit-remaining") or "").strip() == "0":
        return True
    if str(resp.headers.get("retry-after") or "").strip():
        return True
    try:
        return "rate limit" in resp.text[:1024].lower()
    except Exception:
        return False


def format_network_error(exc: Exception, *, action: str) -> tuple[str, str]:
    """Map low-level httpx/update errors to `(friendly_message, raw_detail)`."""
    raw = f"{type(exc).__name__}: {exc}".strip()
    if isinstance(exc, AppError):
        cause = exc.__cause__
        if isinstance(cause, httpx.HTTPError):
            return format_network_error(cause, action=action)
        return (f"{action}失败：{exc.user_message}", raw)
    if isinstance(exc, FatalCudaError):
        return (f"{action}失败：{exc}", raw)
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if is_rate_limit_response(exc.response):
            return (f"{action}失败：请求过于频繁，请稍后重试或切换网络代理", raw)
        if code == 403:
            return (f"{action}失败：远端拒绝访问（HTTP 403），请检查网络或代理设置", raw)
        if code == 404:
            return (f"{action}失败：未找到远端发布信息（HTTP 404）", raw)
        if code >= 500:
            return (f"{action}失败：远端服务暂时不可用（HTTP {code}），请稍后重试", raw)
        return (f"{action}失败：远端返回异常状态（HTTP {code}），请稍后重试", raw)
    if isinstance(exc, httpx.ProxyError):
        return (f"{action}失败：无法连接代理服务器，请检查网络代理设置", raw)
    if isinstance(exc, httpx.TimeoutException):
        return (f"{action}失败：连接超时，请检查网络或代理设置后重试", raw)
    if isinstance(exc, (httpx.ConnectError, httpx.NetworkError)):
        return (f"{action}失败：网络连接失败，请检查网络或代理设置后重试", raw)
    if isinstance(exc, ValueError):
        return (f"{action}失败：{exc}", raw)
    return (f"{action}失败：请稍后重试，可展开详细信息排查", raw)


def build_sync_http_client(
    snapshot: ConfigSnapshot,
    *,
    timeout_s: float = 60.0,
    follow_redirects: bool = True,
) -> httpx.Client:
    proxy = snapshot.proxy_url or None
    return httpx.Client(
        proxy=proxy,
        timeout=httpx.Timeout(timeout_s, connect=min(20.0, timeout_s)),
        follow_redirects=follow_redirects,
        headers={"User-Agent": USER_AGENT},
        trust_env=False,
    )


def build_async_http_client(
    snapshot: ConfigSnapshot,
    *,
    timeout_s: float = 180.0,
    extra_headers: dict[str, str] | None = None,
    use_proxy: bool = True,
) -> httpx.AsyncClient:
    proxy = (snapshot.proxy_url or None) if use_proxy else None
    headers = dict(extra_headers or {})
    return httpx.AsyncClient(
        proxy=proxy,
        timeout=httpx.Timeout(timeout_s, connect=min(30.0, timeout_s)),
        follow_redirects=True,
        headers=headers,
        trust_env=False,
    )


def repo_dir_slug(repo_id: str) -> str:
    return repo_id.strip().strip("/").replace("/", "-")


def _find_local_gguf(
    paths: WorkspacePaths,
    repo_id: str,
    filename: str,
    explicit_path: str = "",
) -> Path | None:
    if explicit_path.strip():
        candidate = Path(explicit_path.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = (paths.root / candidate).resolve()
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
        raise AppError("MODEL_FILE_MISSING", f"指定的本地模型文件不存在或为空：{candidate}")

    direct = paths.models_dir / repo_dir_slug(repo_id) / filename
    if direct.is_file() and direct.stat().st_size > 0:
        return direct.resolve()

    # Check HuggingFace Hub snapshot cache without triggering network calls.
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            repo_id=repo_id,
            filename=filename,
            cache_dir=str(paths.models_dir / "hub"),
        )
        if isinstance(cached, str):
            cpath = Path(cached)
            if cpath.is_file() and cpath.stat().st_size > 0:
                return cpath.resolve()
    except Exception:
        pass
    return None


# Exact official HuggingFace model repositories shipped by jav-sub across releases.
# Single source of truth shared between Hub cleanup and flat-dir cleanup.
OFFICIAL_RETIRED_HF_REPOS: frozenset[str] = frozenset(
    {
        "jaykwok/qwen3-asr-1.7b-ja-anime-galgame-hf",
        "jaykwok/qwen3-asr-0.6b-ja-anime-galgame-hf",
        "tencent/hy-mt1.5-7b-gguf",
        "tencent/hy-mt1.5-1.8b-gguf",
        "tencent/hy-mt2-7b-gguf",
    }
)
OFFICIAL_ACTIVE_HF_REPOS: frozenset[str] = frozenset(
    {
        "jaykwok/moss-transcribe-diarize-ja-nsfw-gguf",
        "tencent/hy-mt3-7b-gguf",
    }
)
OFFICIAL_MANAGED_HF_REPOS: frozenset[str] = OFFICIAL_RETIRED_HF_REPOS | OFFICIAL_ACTIVE_HF_REPOS


def is_known_managed_hf_repo(repo_id: str) -> bool:
    cleaned = str(repo_id or "").strip().strip("/").lower()
    return cleaned in OFFICIAL_MANAGED_HF_REPOS


def find_local_gguf_safe(
    paths: WorkspacePaths,
    repo_id: str,
    filename: str,
    explicit_path: str = "",
) -> tuple[Path | None, bool]:
    """Read-only lookup for a configured local GGUF; returns `(path, ok)` where `ok=False` on broken explicit path."""
    try:
        found = _find_local_gguf(paths, repo_id, filename, explicit_path)
        return (found, True)
    except AppError:
        return (None, False)
    except OSError:
        return (None, False)


def _format_hf_repo_label(repo_id: str, commit_hash: str) -> str:
    low = repo_id.lower()
    short_rev = commit_hash[:7] if commit_hash else ""
    if "qwen3-asr" in low:
        base = f"Qwen3-ASR 旧版模型 ({repo_id.split('/')[-1]})"
    elif "moss-transcribe-diarize" in low:
        base = "MOSS 语音模型历史缓存 (Hub)"
    elif "hy-mt1.5" in low or "hy-mt2" in low:
        base = f"Hy-MT 旧版翻译模型 ({repo_id.split('/')[-1]})"
    elif "hy-mt3" in low:
        base = "Hy-MT3 历史版本缓存 (Hub)"
    else:
        base = f"旧版模型缓存 ({repo_id})"
    return f"{base} [{short_rev}]" if short_rev else base


@dataclass(frozen=True)
class HubObsoleteRevision:
    item_id: str
    repo_id: str
    commit_hash: str
    repo_path: Path
    label: str
    size_bytes: int
    file_count: int


def _normalize_protected_set(paths_set: set[Path]) -> set[str]:
    out: set[str] = set()
    for p in paths_set:
        try:
            out.add(str(p).lower())
            out.add(str(p.resolve()).lower())
        except OSError:
            out.add(str(p).lower())
    return out


def _scan_dir_lstat_bytes_files(root: Path) -> tuple[int, int]:
    if not root.exists() or is_reparse_point(root):
        return (0, 0)
    total_b = 0
    total_c = 0
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if is_reparse_point(ep):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(ep)
                        elif entry.is_file(follow_symlinks=False):
                            total_b += int(entry.stat(follow_symlinks=False).st_size)
                            total_c += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return (total_b, total_c)


_STANDARD_HF_REPO_TOP_ENTRIES = frozenset({"blobs", "refs", "snapshots", ".no_exist"})


def _hf_repo_has_only_standard_entries(repo_root: Path) -> bool:
    """Ensure no unknown user files/folders sit inside an HF cache repo root before deleting the whole repo."""
    if not repo_root.is_dir() or is_reparse_point(repo_root):
        return False
    try:
        with os.scandir(repo_root) as it:
            for entry in it:
                if entry.name not in _STANDARD_HF_REPO_TOP_ENTRIES:
                    return False
                if is_reparse_point(Path(entry.path)):
                    return False
    except OSError:
        return False
    return True


def _strategy_paths_are_safe(
    strategy: object,
    *,
    hub_root: Path,
    repo_root: Path,
    protected_norm: set[str],
) -> bool:
    repos_to_delete = list(getattr(strategy, "repos", ()))
    for rpath in repos_to_delete:
        if not _hf_repo_has_only_standard_entries(Path(rpath)):
            return False
    candidates: list[Path] = []
    for attr in ("repos", "snapshots", "blobs", "refs"):
        candidates.extend(list(getattr(strategy, attr, ())))
    if not candidates:
        return False
    for target in candidates:
        tpath = Path(target)
        # Never follow/delete a directory junction escaping outside repo_root/hub_root.
        if tpath.is_dir() and is_reparse_point(tpath):
            return False
        try:
            resolved = tpath.resolve() if not tpath.is_symlink() else tpath.parent.resolve() / tpath.name
            if not resolved.is_relative_to(hub_root) or not resolved.is_relative_to(repo_root):
                return False
        except OSError:
            return False
        low = str(tpath).lower()
        low_res = str(resolved).lower()
        if low in protected_norm or low_res in protected_norm:
            return False
        # Guard against deleting a repo/snapshot dir that contains a protected file.
        if tpath.is_dir():
            prefix = low_res.rstrip("\\/") + os.sep
            if any(p.startswith(prefix) for p in protected_norm):
                return False
    return True


def scan_hub_obsolete_revisions(
    hub_dir: Path,
    *,
    workspace_root: Path,
    protected_files: set[Path],
    protected_repo_ids: set[str],
) -> tuple[list[HubObsoleteRevision], bool]:
    """Identify obsolete revisions inside `models/hub/` strictly within exact official managed HF repos."""
    if not hub_dir.is_dir() or has_reparse_point_between(hub_dir, workspace_root=workspace_root):
        return ([], True)
    hub_root = hub_dir.resolve()
    protected_norm = _normalize_protected_set(protected_files)
    protected_repos_low = {str(r).strip().lower() for r in protected_repo_ids if str(r).strip()}

    try:
        from huggingface_hub import scan_cache_dir
        from huggingface_hub.errors import CacheNotFound

        try:
            info = scan_cache_dir(cache_dir=str(hub_root))
        except CacheNotFound:
            return ([], True)
    except Exception as exc:
        logger.warning("扫描 HuggingFace 模型缓存失败，已跳过 Hub 旧模型识别：%s", exc)
        return ([], False)

    items: list[HubObsoleteRevision] = []
    for repo in sorted(info.repos, key=lambda r: r.repo_id.lower()):
        if repo.repo_type != "model":
            continue
        if not is_known_managed_hf_repo(repo.repo_id):
            continue
        repo_path = Path(repo.repo_path)
        if is_reparse_point(repo_path):
            continue
        try:
            repo_root = repo_path.resolve()
            if not repo_root.is_relative_to(hub_root):
                continue
        except OSError:
            continue

        revisions = sorted(repo.revisions, key=lambda r: r.commit_hash)
        rev_has_protected: dict[str, bool] = {}
        for rev in revisions:
            hit = False
            snap_low = str(Path(rev.snapshot_path)).lower()
            if snap_low in protected_norm:
                hit = True
            if not hit:
                for f in rev.files:
                    f_paths = (Path(f.file_path), Path(f.blob_path))
                    for fp in f_paths:
                        if str(fp).lower() in protected_norm:
                            hit = True
                            break
                        try:
                            if str(fp.resolve()).lower() in protected_norm:
                                hit = True
                                break
                        except OSError:
                            pass
                    if hit:
                        break
            rev_has_protected[rev.commit_hash] = hit

        is_protected_repo = repo.repo_id.lower() in protected_repos_low
        any_file_protected = any(rev_has_protected.values())

        for rev in revisions:
            if rev_has_protected.get(rev.commit_hash):
                continue
            # Fail-closed for configured active repos when no specific file was resolved to a revision.
            if is_protected_repo and not any_file_protected:
                continue
            try:
                strategy = info.delete_revisions(rev.commit_hash)
            except Exception:
                continue
            if not _strategy_paths_are_safe(
                strategy,
                hub_root=hub_root,
                repo_root=repo_root,
                protected_norm=protected_norm,
            ):
                continue
            freed = int(getattr(strategy, "expected_freed_size", 0) or 0)
            fcount = len(rev.files)
            if freed <= 0 and fcount <= 0:
                continue
            items.append(
                HubObsoleteRevision(
                    item_id=f"hub:{repo.repo_id}:{rev.commit_hash}",
                    repo_id=repo.repo_id,
                    commit_hash=rev.commit_hash,
                    repo_path=repo_root,
                    label=_format_hf_repo_label(repo.repo_id, rev.commit_hash),
                    size_bytes=freed,
                    file_count=fcount,
                )
            )
    return (items, True)


def delete_hub_obsolete_revisions(
    hub_dir: Path,
    *,
    workspace_root: Path,
    targets: list[tuple[str, str]],
    protected_files: set[Path],
    protected_repo_ids: set[str],
) -> tuple[int, int, int]:
    """Re-verify and delete selected obsolete HF Hub revisions, measuring actual bytes/files removed."""
    if not targets or not hub_dir.is_dir() or has_reparse_point_between(hub_dir, workspace_root=workspace_root):
        return (0, 0, len(targets))
    hub_root = hub_dir.resolve()
    protected_norm = _normalize_protected_set(protected_files)
    valid_items, ok = scan_hub_obsolete_revisions(
        hub_dir,
        workspace_root=workspace_root,
        protected_files=protected_files,
        protected_repo_ids=protected_repo_ids,
    )
    if not ok:
        return (0, 0, len(targets))
    valid_by_key = {(item.repo_id.lower(), item.commit_hash): item for item in valid_items}

    try:
        from huggingface_hub import scan_cache_dir
    except Exception:
        return (0, 0, len(targets))

    freed_total = 0
    deleted_files = 0
    skipped = 0

    selected_by_repo: dict[str, list[HubObsoleteRevision]] = {}
    for repo_id, commit_hash in targets:
        hit = valid_by_key.get((repo_id.lower(), commit_hash))
        if hit is None:
            skipped += 1
            continue
        selected_by_repo.setdefault(hit.repo_id, []).append(hit)

    for _repo_id, rev_items in selected_by_repo.items():
        try:
            info = scan_cache_dir(cache_dir=str(hub_root))
            hashes = [item.commit_hash for item in rev_items]
            strategy = info.delete_revisions(*hashes)
            repo_root = rev_items[0].repo_path
            if not _strategy_paths_are_safe(
                strategy,
                hub_root=hub_root,
                repo_root=repo_root,
                protected_norm=protected_norm,
            ):
                skipped += len(rev_items)
                continue
            before_b, before_c = _scan_dir_lstat_bytes_files(repo_root)
            strategy.execute()
            after_b, after_c = _scan_dir_lstat_bytes_files(repo_root)
            actual_b = max(0, before_b - after_b)
            actual_c = max(0, before_c - after_c)
            if actual_b == 0 and actual_c == 0 and int(getattr(strategy, "expected_freed_size", 0) or 0) > 0:
                skipped += len(rev_items)
            else:
                freed_total += actual_b
                deleted_files += actual_c
        except Exception as exc:
            logger.warning("删除 HF Hub 旧模型缓存失败 (%s): %s", _repo_id, exc)
            skipped += len(rev_items)

    return (freed_total, deleted_files, skipped)


def check_gguf_ready(
    paths: WorkspacePaths,
    repo_id: str,
    filenames: tuple[str, ...],
    explicit_paths: tuple[str, ...] = (),
) -> tuple[bool, list[Path]]:
    found: list[Path] = []
    for idx, fname in enumerate(filenames):
        exp = explicit_paths[idx] if idx < len(explicit_paths) else ""
        try:
            loc = _find_local_gguf(paths, repo_id, fname, exp)
        except AppError:
            return (False, [])
        if loc is None:
            return (False, [])
        found.append(loc)
    return (True, found)


def resolve_gguf_files(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    repo_id: str,
    filenames: tuple[str, ...],
    explicit_paths: tuple[str, ...] = (),
    *,
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> list[Path]:
    ready, existing = check_gguf_ready(paths, repo_id, filenames, explicit_paths)
    if ready:
        return existing

    from huggingface_hub import hf_hub_download

    paths.models_dir.mkdir(parents=True, exist_ok=True)
    hub_cache = paths.models_dir / "hub"
    hub_cache.mkdir(parents=True, exist_ok=True)

    resolved: list[Path] = []
    for idx, fname in enumerate(filenames):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")
        exp = explicit_paths[idx] if idx < len(explicit_paths) else ""
        loc = _find_local_gguf(paths, repo_id, fname, exp)
        if loc is not None:
            resolved.append(loc)
            continue
        if on_status is not None:
            on_status(f"正在下载模型文件 {fname} ...")
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            cache_dir=str(hub_cache),
            endpoint=snapshot.hf_endpoint,
        )
        dpath = Path(downloaded).resolve()
        if not dpath.is_file() or dpath.stat().st_size <= 0:
            raise AppError("MODEL_DOWNLOAD_INCOMPLETE", f"模型文件下载不完整：{fname}")
        resolved.append(dpath)
    return resolved


def _server_exe_in_dir(directory: Path) -> Path | None:
    names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server",)
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _runtime_missing_reason(runtime_dir: Path, *, require_ggml_dlls: bool = True) -> str | None:
    if not runtime_dir.is_dir():
        return "missing_dir"
    if _server_exe_in_dir(runtime_dir) is None:
        return "missing_server"
    meta_file = runtime_dir / "install-meta.json"
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                return "corrupt_meta"
            if meta.get("tag") not in ("", PINNED_LLAMACPP_ABI_TAG):
                return "version_mismatch"
        except (OSError, ValueError):
            return "corrupt_meta"
    if os.name == "nt":
        if require_ggml_dlls and not all((runtime_dir / dll).is_file() for dll in REQUIRED_GGML_DLLS):
            return "missing_ggml_dlls"
        if not (runtime_dir / REQUIRED_CUDA_DLL).is_file():
            return "missing_cudart"
    return None


def check_llama_runtime_ready(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
) -> tuple[bool, str | None]:
    explicit = snapshot.raw("LLAMACPP_SERVER_PATH", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_dir():
            exe = _server_exe_in_dir(p)
            return (exe is not None, None if exe else "missing_explicit_server")
        return (p.is_file(), None if p.is_file() else "missing_explicit_server")
    reason = _runtime_missing_reason(paths.runtime_llama_dir, require_ggml_dlls=True)
    return (reason is None, reason)


def probe_llama_cuda_devices(server_exe: Path) -> list[str]:
    env = dict(os.environ)
    rt_dir = str(server_exe.parent.resolve())
    env["PATH"] = rt_dir + os.pathsep + env.get("PATH", "")
    try:
        res = subprocess.run(
            [str(server_exe), "--list-devices"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            env=env,
            **_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise FatalCudaError(f"无法启动本地 CUDA 推理运行库自检：{exc}") from exc
    combined = f"{res.stdout}\n{res.stderr}"
    devices = [
        line.strip()
        for line in combined.splitlines()
        if "cuda" in line.lower() and ("mib" in line.lower() or "nvidia" in line.lower())
    ]
    return devices


def stream_download_verified(
    url: str,
    dest_path: Path,
    *,
    client: httpx.Client | None = None,
    client_factory: Callable[[], httpx.Client] | None = None,
    expected_sha256: str = "",
    expected_bytes: int = 0,
    attempts: int = 1,
    cancel_event: threading.Event | None = None,
    cancel_message: str = "任务已取消",
    on_progress: Callable[[int, int], None] | None = None,
    on_mismatch: Callable[[str, str], Exception] | None = None,
    on_incomplete: Callable[[int, int], Exception] | None = None,
    on_failed: Callable[[Exception], Exception] | None = None,
    retry_non_app_only: bool = False,
) -> Path:
    """Download `url` atomically via a sibling `.part` file with optional SHA-256 and size checks."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f".{dest.name}.part")
    exp_sha = expected_sha256.strip().lower()
    last_err: Exception | None = None

    for attempt in range(max(1, attempts)):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError(cancel_message)
        part.unlink(missing_ok=True)
        hasher = hashlib.sha256()
        downloaded = 0
        try:
            owned = client is None
            if owned:
                assert client_factory is not None
                active_client = client_factory()
            else:
                active_client = client
            try:
                with active_client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("Content-Length") or 0)
                    with part.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=512 * 1024):
                            if cancel_event is not None and cancel_event.is_set():
                                raise JobCancelledError(cancel_message)
                            fh.write(chunk)
                            hasher.update(chunk)
                            downloaded += len(chunk)
                            if on_progress is not None:
                                on_progress(downloaded, total)
                        fh.flush()
                        os.fsync(fh.fileno())
            finally:
                if owned:
                    active_client.close()

            actual_sha = hasher.hexdigest().lower()
            if exp_sha and actual_sha != exp_sha:
                raise (
                    on_mismatch(exp_sha, actual_sha)
                    if on_mismatch is not None
                    else ValueError(f"SHA-256 校验失败（期望 {exp_sha[:12]}，实际 {actual_sha[:12]}）")
                )
            if expected_bytes > 0 and downloaded != expected_bytes:
                raise (
                    on_incomplete(downloaded, expected_bytes)
                    if on_incomplete is not None
                    else ValueError(f"下载大小异常（{downloaded} / {expected_bytes} 字节）")
                )
            if expected_bytes == 0 and on_incomplete is not None and downloaded <= 0:
                raise on_incomplete(downloaded, expected_bytes)
            replace_atomically(part, dest)
            return dest
        except JobCancelledError:
            part.unlink(missing_ok=True)
            raise
        except AppError as exc:
            part.unlink(missing_ok=True)
            if retry_non_app_only:
                raise
            last_err = exc
        except Exception as exc:
            part.unlink(missing_ok=True)
            if attempts <= 1 and on_failed is None:
                raise
            last_err = exc
        if attempt + 1 < attempts:
            time.sleep(1.5 * (attempt + 1))

    assert last_err is not None
    if on_failed is not None:
        raise on_failed(last_err) from last_err
    raise last_err


def _download_verified_zip(
    client: httpx.Client,
    url: str,
    dest_zip: Path,
    expected_sha256: str,
    *,
    label: str,
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> None:
    last_report = 0.0

    def _progress(downloaded: int, total: int) -> None:
        nonlocal last_report
        now = time.monotonic()
        if on_status is not None and now - last_report >= 0.6:
            last_report = now
            detail = f"{downloaded * 100.0 / total:.0f}%" if total > 0 else f"{downloaded // (1024 * 1024)} MB"
            on_status(f"下载 {label} ({detail})")

    stream_download_verified(
        url,
        dest_zip,
        client=client,
        expected_sha256=expected_sha256,
        attempts=3,
        cancel_event=cancel_event,
        on_progress=_progress,
        on_mismatch=lambda exp, act: AppError(
            "RUNTIME_CHECKSUM_MISMATCH",
            f"{label} SHA-256 校验不匹配（期望 {exp[:12]}...，实际 {act[:12]}...）",
        ),
        on_failed=lambda exc: AppError("RUNTIME_DOWNLOAD_FAILED", f"下载 {label} 失败：{exc}"),
    )


def _extract_zip_flat_or_safe(zip_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        parts_list = [Path(i.filename).parts for i in infos]
        strip_first = (
            bool(parts_list)
            and all(len(p) > 1 for p in parts_list)
            and len({p[0] for p in parts_list}) == 1
        )
        for info in infos:
            rel_parts = Path(info.filename).parts
            if strip_first:
                rel_parts = rel_parts[1:]
            if not rel_parts or any(p in ("..", ".") or ":" in p for p in rel_parts):
                raise AppError("ARCHIVE_UNSAFE_PATH", f"压缩包包含不安全路径：{info.filename}")
            dest = (root_resolved / Path(*rel_parts)).resolve()
            if not dest.is_relative_to(root_resolved):
                raise AppError("ARCHIVE_UNSAFE_PATH", f"压缩包路径越界：{info.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=512 * 1024)


def ensure_llama_runtime(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    *,
    require_ggml_dlls: bool = True,
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    """Return verified directory holding `llama-server` + `ggml*.dll` + `cudart` DLLs."""
    global _RUNTIME_INSTALLING

    explicit = snapshot.raw("LLAMACPP_SERVER_PATH", "").strip()
    if explicit and not require_ggml_dlls:
        exp_path = Path(explicit).expanduser()
        if exp_path.is_file():
            return exp_path.resolve().parent
        if exp_path.is_dir() and _server_exe_in_dir(exp_path) is not None:
            return exp_path.resolve()
        raise AppError("LLAMACPP_PATH_INVALID", f"指定的 LLAMACPP_SERVER_PATH 无效：{explicit}")

    runtime_dir = paths.runtime_llama_dir

    with _RUNTIME_LOCK:
        while _RUNTIME_INSTALLING:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            _RUNTIME_LOCK.wait(timeout=0.25)

        reason = _runtime_missing_reason(runtime_dir, require_ggml_dlls=require_ggml_dlls)
        if reason is None:
            return runtime_dir

        if not snapshot.get("LLAMACPP_AUTO_DOWNLOAD", True):
            raise AppError(
                "RUNTIME_MISSING",
                f"本地 CUDA 推理运行库尚未就绪（{reason}），且已禁用自动下载（LLAMACPP_AUTO_DOWNLOAD=0）。",
            )
        _RUNTIME_INSTALLING = True

    stage_root = paths.models_dir / "runtime" / f".stage-llama-{os.getpid()}-{int(time.time())}"
    backup_dir: Path | None = None
    try:
        stage_extract = stage_root / "extracted"
        stage_extract.mkdir(parents=True, exist_ok=True)

        with build_sync_http_client(snapshot, timeout_s=120.0) as client:
            if reason == "missing_cudart" and runtime_dir.is_dir():
                # In-place repair: copy existing verified runtime and add companion cudart DLLs.
                for item in runtime_dir.iterdir():
                    if item.is_file():
                        shutil.copy2(item, stage_extract / item.name)
            else:
                core_zip = stage_root / PINNED_CUDA13_RUNTIME.archive_name
                _download_verified_zip(
                    client,
                    PINNED_CUDA13_RUNTIME.archive_url,
                    core_zip,
                    PINNED_CUDA13_RUNTIME.archive_sha256,
                    label="CUDA 推理引擎",
                    cancel_event=cancel_event,
                    on_status=on_status,
                )
                _extract_zip_flat_or_safe(core_zip, stage_extract)
                core_zip.unlink(missing_ok=True)

                # Reuse existing CUDA 13 cudart DLLs on version upgrades when available.
                if runtime_dir.is_dir() and (runtime_dir / REQUIRED_CUDA_DLL).is_file():
                    for dll in runtime_dir.glob("cu*.dll"):
                        target_dll = stage_extract / dll.name
                        if not target_dll.exists():
                            shutil.copy2(dll, target_dll)

            if os.name == "nt" and not (stage_extract / REQUIRED_CUDA_DLL).is_file():
                cudart_zip = stage_root / PINNED_CUDA13_RUNTIME.cudart_name
                _download_verified_zip(
                    client,
                    PINNED_CUDA13_RUNTIME.cudart_url,
                    cudart_zip,
                    PINNED_CUDA13_RUNTIME.cudart_sha256,
                    label="CUDA 运行库 (cudart)",
                    cancel_event=cancel_event,
                    on_status=on_status,
                )
                _extract_zip_flat_or_safe(cudart_zip, stage_extract)
                cudart_zip.unlink(missing_ok=True)

        exe = _server_exe_in_dir(stage_extract)
        if exe is None:
            raise AppError("RUNTIME_INVALID", "解压后的运行库缺少 llama-server 可执行文件。")

        devices = probe_llama_cuda_devices(exe)
        if not devices:
            raise FatalCudaError(
                "本地 CUDA 推理运行库未能识别到 NVIDIA GPU，请更新显卡驱动（需支持 CUDA 13）。"
            )

        write_json_atomic(
            stage_extract / "install-meta.json",
            {
                "version": PINNED_CUDA13_RUNTIME.version,
                "tag": PINNED_CUDA13_RUNTIME.tag,
                "cudart_installed": True,
                "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "devices": devices,
            },
        )

        runtime_dir.parent.mkdir(parents=True, exist_ok=True)
        if runtime_dir.exists():
            backup_dir = runtime_dir.parent / f".old-llama-cpp-{int(time.time() * 1000)}"
            os.replace(runtime_dir, backup_dir)
        try:
            os.replace(stage_extract, runtime_dir)
        except BaseException:
            if backup_dir is not None and backup_dir.exists() and not runtime_dir.exists():
                os.replace(backup_dir, runtime_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        return runtime_dir
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
        with _RUNTIME_LOCK:
            _RUNTIME_INSTALLING = False
            _RUNTIME_LOCK.notify_all()


def start_llama_runtime_prefetch(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    event_bus: EventBus | None = None,
) -> None:
    """Trigger non-blocking background download of the shared CUDA runtime if missing."""
    global _PREFETCH_THREAD
    if not snapshot.get("LLAMACPP_AUTO_DOWNLOAD", True):
        return
    ready, _ = check_llama_runtime_ready(paths, snapshot)
    if ready:
        return

    with _PREFETCH_LOCK:
        if _PREFETCH_THREAD is not None and _PREFETCH_THREAD.is_alive():
            return

        def _worker() -> None:
            try:
                def _report(msg: str) -> None:
                    if event_bus is not None:
                        event_bus.publish(AppEvent(kind="log", message=msg, level="info"))

                ensure_llama_runtime(paths, snapshot, on_status=_report)
                if event_bus is not None:
                    event_bus.publish(
                        AppEvent(kind="log", message="本地 CUDA 推理运行库已准备就绪。", level="info")
                    )
            except Exception as exc:
                logger.info("Background llama-cpp runtime prefetch deferred: %s", exc)

        _PREFETCH_THREAD = threading.Thread(
            target=_worker,
            name="llama-runtime-prefetch",
            daemon=True,
        )
        _PREFETCH_THREAD.start()
