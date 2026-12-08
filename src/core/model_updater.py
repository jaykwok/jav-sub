"""Paired MOSS ASR model manifest, SHA-256 verification, and opt-in HF model updater."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from asr.moss_spec import (
    DEFAULT_ASR_MMPROJ_BYTES,
    DEFAULT_ASR_MMPROJ_FILE,
    DEFAULT_ASR_MMPROJ_SHA256,
    DEFAULT_ASR_MODEL_BYTES,
    DEFAULT_ASR_MODEL_FILE,
    DEFAULT_ASR_MODEL_REPO,
    DEFAULT_ASR_MODEL_REVISION,
    DEFAULT_ASR_MODEL_SHA256,
)
from core.errors import AppError, JobCancelledError
from core.events import AppEvent, EventBus
from core.gpu import GpuCoordinator
from core.hub import (
    _find_local_gguf,
    build_sync_http_client,
    ensure_llama_runtime,
    repo_dir_slug,
    resolve_gguf_files,
)
from core.paths import WorkspacePaths, default_paths, replace_atomically, write_json_atomic
from core.settings import ConfigSnapshot, SettingsManager

logger = logging.getLogger(__name__)

ASR_MANIFEST_FILENAME = ".asr_active_manifest.json"
ASR_MANIFEST_SCHEMA = "asr_model_manifest_v1"
ASR_UPDATE_STATE_FILENAME = ".asr_update_state.json"
ASR_UPDATE_STATE_SCHEMA = "asr_model_update_state_v1"
GGUF_SHA256_CACHE_FILENAME = ".gguf_sha256_cache.json"
GGUF_SHA256_CACHE_SCHEMA = "gguf_sha256_cache_v1"

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
_HASH_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class AsrModelTargetSpec:
    repo: str
    revision: str
    model_file: str
    mmproj_file: str
    model_sha256: str
    mmproj_sha256: str
    model_bytes: int
    mmproj_bytes: int
    source: str  # "bundled" | "hf_latest"

    @property
    def pair_key(self) -> str:
        return make_pair_key(self.model_sha256, self.mmproj_sha256)


@dataclass(frozen=True)
class AsrModelPairInfo:
    repo: str
    model_file: str
    mmproj_file: str
    model_path: Path
    mmproj_path: Path
    model_sha256: str
    mmproj_sha256: str
    revision: str = ""
    installed_via: str = "discovered"  # "bundled" | "hf_manual" | "discovered" | "custom"
    superseded_bundled_pair: tuple[str, str] | None = None
    is_custom: bool = False

    @property
    def pair_key(self) -> str:
        return make_pair_key(self.model_sha256, self.mmproj_sha256)


def make_pair_key(model_sha256: str, mmproj_sha256: str) -> str:
    return f"{str(model_sha256 or '').strip().lower()}:{str(mmproj_sha256 or '').strip().lower()}"


def format_byte_size(num_bytes: int) -> str:
    size = max(0, int(num_bytes))
    if size >= 1_000_000_000:
        return f"{size / 1_000_000_000:.2f} GB"
    if size >= 1_000_000:
        return f"{size / 1_000_000:.1f} MB"
    if size >= 1_000:
        return f"{size / 1_000:.1f} KB"
    return f"{size} B"


def get_bundled_asr_spec() -> AsrModelTargetSpec:
    return AsrModelTargetSpec(
        repo=DEFAULT_ASR_MODEL_REPO,
        revision=DEFAULT_ASR_MODEL_REVISION,
        model_file=DEFAULT_ASR_MODEL_FILE,
        mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=DEFAULT_ASR_MODEL_SHA256,
        mmproj_sha256=DEFAULT_ASR_MMPROJ_SHA256,
        model_bytes=DEFAULT_ASR_MODEL_BYTES,
        mmproj_bytes=DEFAULT_ASR_MMPROJ_BYTES,
        source="bundled",
    )


def is_custom_asr_model(snapshot: ConfigSnapshot) -> bool:
    """Return True when the user configured a custom repo, filename, or explicit local path."""
    if snapshot.raw("ASR_GGUF_PATH", "").strip() or snapshot.raw("ASR_MMPROJ_PATH", "").strip():
        return True
    bundled = get_bundled_asr_spec()
    return (
        str(snapshot.get("ASR_MODEL_REPO", "")).strip() != bundled.repo
        or str(snapshot.get("ASR_MODEL_FILE", "")).strip() != bundled.model_file
        or str(snapshot.get("ASR_MMPROJ_FILE", "")).strip() != bundled.mmproj_file
    )


def compute_file_sha256(
    path: Path,
    *,
    cancel_event: threading.Event | None = None,
) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(2 * 1024 * 1024):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def _blob_filename_sha256(path: Path) -> str:
    try:
        resolved = Path(path).resolve()
    except OSError:
        return ""
    if resolved.parent.name.lower() == "blobs" and _HEX64_RE.fullmatch(resolved.name):
        return resolved.name.lower()
    return ""


def _read_sha256_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == GGUF_SHA256_CACHE_SCHEMA:
            entries = data.get("entries")
            if isinstance(entries, dict):
                return {str(k): dict(v) for k, v in entries.items() if isinstance(v, dict)}
    except (OSError, ValueError):
        pass
    return {}


def _write_sha256_cache(cache_path: Path, entries: dict[str, dict[str, Any]]) -> None:
    try:
        write_json_atomic(
            cache_path,
            {"schema": GGUF_SHA256_CACHE_SCHEMA, "entries": entries},
        )
    except OSError:
        pass


def get_cached_file_sha256(
    paths: WorkspacePaths,
    file_path: Path,
    *,
    allow_compute: bool = True,
    max_sync_bytes: int | None = None,
    force_verify: bool = False,
    cancel_event: threading.Event | None = None,
) -> str:
    """Resolve a local GGUF file's SHA-256 quickly via Hub blob name or `(size, mtime_ns)` cache."""
    resolved = Path(file_path).resolve()
    if not resolved.is_file():
        return ""
    if not force_verify:
        blob_sha = _blob_filename_sha256(resolved)
        if blob_sha:
            return blob_sha

    try:
        st = resolved.stat()
    except OSError:
        return ""
    size = int(st.st_size)
    mtime_ns = int(st.st_mtime_ns)
    key = str(resolved).lower()
    cache_path = paths.models_dir / GGUF_SHA256_CACHE_FILENAME

    if not force_verify:
        with _HASH_CACHE_LOCK:
            entries = _read_sha256_cache(cache_path)
            hit = entries.get(key)
            if (
                hit
                and int(hit.get("size", -1)) == size
                and int(hit.get("mtime_ns", -1)) == mtime_ns
                and _HEX64_RE.fullmatch(str(hit.get("sha256") or ""))
            ):
                return str(hit["sha256"]).lower()

    if not allow_compute:
        return ""
    if max_sync_bytes is not None and size > max_sync_bytes:
        return ""

    sha = compute_file_sha256(resolved, cancel_event=cancel_event)
    with _HASH_CACHE_LOCK:
        entries = _read_sha256_cache(cache_path)
        entries[key] = {"size": size, "mtime_ns": mtime_ns, "sha256": sha}
        _write_sha256_cache(cache_path, entries)
    return sha


def _record_verified_sha256(paths: WorkspacePaths, file_path: Path, sha256: str) -> None:
    resolved = Path(file_path).resolve()
    try:
        st = resolved.stat()
    except OSError:
        return
    cache_path = paths.models_dir / GGUF_SHA256_CACHE_FILENAME
    with _HASH_CACHE_LOCK:
        entries = _read_sha256_cache(cache_path)
        entries[str(resolved).lower()] = {
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "sha256": sha256.lower(),
        }
        _write_sha256_cache(cache_path, entries)


def _manifest_path(paths: WorkspacePaths) -> Path:
    return paths.models_dir / ASR_MANIFEST_FILENAME


def _update_state_path(paths: WorkspacePaths) -> Path:
    return paths.models_dir / ASR_UPDATE_STATE_FILENAME


def read_active_asr_manifest(paths: WorkspacePaths) -> dict[str, Any] | None:
    mpath = _manifest_path(paths)
    if not mpath.is_file():
        return None
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == ASR_MANIFEST_SCHEMA:
            return data
    except (OSError, ValueError):
        pass
    return None


def write_active_asr_manifest(
    paths: WorkspacePaths,
    *,
    repo: str,
    revision: str,
    model_file: str,
    mmproj_file: str,
    model_path: Path,
    mmproj_path: Path,
    model_sha256: str,
    mmproj_sha256: str,
    installed_via: str,
    superseded_bundled_pair: tuple[str, str] | None = None,
) -> dict[str, Any]:
    m_res = Path(model_path).resolve()
    p_res = Path(mmproj_path).resolve()
    payload: dict[str, Any] = {
        "schema": ASR_MANIFEST_SCHEMA,
        "repo": repo,
        "revision": revision,
        "model_file": model_file,
        "mmproj_file": mmproj_file,
        "model_path": str(m_res),
        "mmproj_path": str(p_res),
        "model_sha256": model_sha256.lower(),
        "mmproj_sha256": mmproj_sha256.lower(),
        "model_bytes": int(m_res.stat().st_size) if m_res.is_file() else 0,
        "mmproj_bytes": int(p_res.stat().st_size) if p_res.is_file() else 0,
        "installed_via": installed_via,
        "superseded_bundled_pair": list(superseded_bundled_pair) if superseded_bundled_pair else [],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(_manifest_path(paths), payload)
    _record_verified_sha256(paths, m_res, model_sha256)
    _record_verified_sha256(paths, p_res, mmproj_sha256)
    return payload


def read_dismissed_asr_pairs(paths: WorkspacePaths) -> set[str]:
    spath = _update_state_path(paths)
    if not spath.is_file():
        return set()
    try:
        data = json.loads(spath.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == ASR_UPDATE_STATE_SCHEMA:
            raw = data.get("dismissed_pairs")
            if isinstance(raw, list):
                return {str(item).strip().lower() for item in raw if str(item).strip()}
    except (OSError, ValueError):
        pass
    return set()


def save_dismissed_asr_pairs(paths: WorkspacePaths, dismissed: set[str]) -> None:
    write_json_atomic(
        _update_state_path(paths),
        {
            "schema": ASR_UPDATE_STATE_SCHEMA,
            "dismissed_pairs": sorted(dismissed),
        },
    )


def _find_hub_cached_gguf(paths: WorkspacePaths, repo_id: str, filename: str) -> Path | None:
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


def _discover_legacy_default_pair(
    paths: WorkspacePaths,
    repo_id: str,
    model_file: str,
    mmproj_file: str,
) -> tuple[Path, Path] | None:
    """Discover a complete legacy pair from either direct dir OR HF Hub cache (never mixed)."""
    direct_dir = paths.models_dir / repo_dir_slug(repo_id)
    d_model = direct_dir / model_file
    d_mmproj = direct_dir / mmproj_file
    if d_model.is_file() and d_model.stat().st_size > 0 and d_mmproj.is_file() and d_mmproj.stat().st_size > 0:
        return (d_model.resolve(), d_mmproj.resolve())

    h_model = _find_hub_cached_gguf(paths, repo_id, model_file)
    h_mmproj = _find_hub_cached_gguf(paths, repo_id, mmproj_file)
    if h_model is not None and h_mmproj is not None:
        return (h_model, h_mmproj)
    return None


def inspect_local_asr_pair(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    *,
    allow_compute_hash: bool = True,
    max_sync_hash_bytes: int | None = None,
) -> AsrModelPairInfo | None:
    """Inspect currently active local MOSS ASR pair strictly offline (never triggers network/CUDA)."""
    repo = str(snapshot.get("ASR_MODEL_REPO", "")).strip()
    model_file = str(snapshot.get("ASR_MODEL_FILE", "")).strip()
    mmproj_file = str(snapshot.get("ASR_MMPROJ_FILE", "")).strip()

    if is_custom_asr_model(snapshot):
        try:
            m_loc = _find_local_gguf(paths, repo, model_file, snapshot.raw("ASR_GGUF_PATH"))
            p_loc = _find_local_gguf(paths, repo, mmproj_file, snapshot.raw("ASR_MMPROJ_PATH"))
        except AppError:
            return None
        if m_loc is None or p_loc is None:
            return None
        m_sha = get_cached_file_sha256(
            paths, m_loc, allow_compute=allow_compute_hash, max_sync_bytes=max_sync_hash_bytes
        )
        p_sha = get_cached_file_sha256(
            paths, p_loc, allow_compute=allow_compute_hash, max_sync_bytes=max_sync_hash_bytes
        )
        return AsrModelPairInfo(
            repo=repo,
            model_file=model_file,
            mmproj_file=mmproj_file,
            model_path=m_loc,
            mmproj_path=p_loc,
            model_sha256=m_sha,
            mmproj_sha256=p_sha,
            revision="",
            installed_via="custom",
            is_custom=True,
        )

    # 1. Active managed pair manifest takes priority over legacy direct/hub lookup.
    manifest = read_active_asr_manifest(paths)
    if (
        manifest is not None
        and manifest.get("repo") == repo
        and manifest.get("model_file") == model_file
        and manifest.get("mmproj_file") == mmproj_file
    ):
        m_path = Path(str(manifest.get("model_path") or ""))
        p_path = Path(str(manifest.get("mmproj_path") or ""))
        if (
            m_path.is_file()
            and m_path.stat().st_size > 0
            and p_path.is_file()
            and p_path.stat().st_size > 0
        ):
            m_sha = get_cached_file_sha256(
                paths, m_path, allow_compute=allow_compute_hash, max_sync_bytes=max_sync_hash_bytes
            )
            p_sha = get_cached_file_sha256(
                paths, p_path, allow_compute=allow_compute_hash, max_sync_bytes=max_sync_hash_bytes
            )
            if not m_sha and _HEX64_RE.fullmatch(str(manifest.get("model_sha256") or "")):
                m_sha = str(manifest["model_sha256"]).lower()
            if not p_sha and _HEX64_RE.fullmatch(str(manifest.get("mmproj_sha256") or "")):
                p_sha = str(manifest["mmproj_sha256"]).lower()
            raw_sup = manifest.get("superseded_bundled_pair")
            sup_pair: tuple[str, str] | None = None
            if isinstance(raw_sup, list) and len(raw_sup) == 2:
                sup_pair = (str(raw_sup[0]).lower(), str(raw_sup[1]).lower())
            return AsrModelPairInfo(
                repo=repo,
                model_file=model_file,
                mmproj_file=mmproj_file,
                model_path=m_path.resolve(),
                mmproj_path=p_path.resolve(),
                model_sha256=m_sha,
                mmproj_sha256=p_sha,
                revision=str(manifest.get("revision") or ""),
                installed_via=str(manifest.get("installed_via") or "bundled"),
                superseded_bundled_pair=sup_pair,
                is_custom=False,
            )

    # 2. Legacy complete pair discovery (existing v1.1.0 installations without manifest).
    legacy = _discover_legacy_default_pair(paths, repo, model_file, mmproj_file)
    if legacy is None:
        return None
    m_loc, p_loc = legacy
    m_sha = get_cached_file_sha256(
        paths, m_loc, allow_compute=allow_compute_hash, max_sync_bytes=max_sync_hash_bytes
    )
    p_sha = get_cached_file_sha256(
        paths, p_loc, allow_compute=allow_compute_hash, max_sync_bytes=max_sync_hash_bytes
    )
    bundled = get_bundled_asr_spec()
    inferred_rev = bundled.revision if (m_sha == bundled.model_sha256 and p_sha == bundled.mmproj_sha256) else ""
    return AsrModelPairInfo(
        repo=repo,
        model_file=model_file,
        mmproj_file=mmproj_file,
        model_path=m_loc,
        mmproj_path=p_loc,
        model_sha256=m_sha,
        mmproj_sha256=p_sha,
        revision=inferred_rev,
        installed_via="discovered",
        is_custom=False,
    )


def _stream_verified_hf_file(
    snapshot: ConfigSnapshot,
    *,
    repo: str,
    revision: str,
    filename: str,
    dest_path: Path,
    expected_sha256: str,
    expected_bytes: int,
    cancel_event: threading.Event | None = None,
    on_bytes: Callable[[int], None] | None = None,
) -> Path:
    """Download one file from a fixed HF commit revision and verify its content SHA-256."""
    dest = Path(dest_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        actual = compute_file_sha256(dest, cancel_event=cancel_event)
        if actual == expected_sha256.lower():
            if on_bytes is not None:
                on_bytes(int(dest.stat().st_size))
            return dest

    base = snapshot.hf_endpoint.rstrip("/")
    url = f"{base}/{repo}/resolve/{quote(revision, safe='')}/{quote(filename, safe='/')}"
    part = dest.with_name(f".{dest.name}.part")
    last_err: Exception | None = None

    for attempt in range(3):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("模型下载已取消")
        part.unlink(missing_ok=True)
        hasher = hashlib.sha256()
        downloaded = 0
        try:
            with build_sync_http_client(snapshot, timeout_s=180.0, follow_redirects=True) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with part.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=512 * 1024):
                            if cancel_event is not None and cancel_event.is_set():
                                raise JobCancelledError("模型下载已取消")
                            fh.write(chunk)
                            hasher.update(chunk)
                            downloaded += len(chunk)
                            if on_bytes is not None:
                                on_bytes(downloaded)
            actual_sha = hasher.hexdigest().lower()
            if expected_sha256 and actual_sha != expected_sha256.lower():
                part.unlink(missing_ok=True)
                raise AppError(
                    "MODEL_HASH_MISMATCH",
                    f"模型文件 {filename} SHA-256 校验失败（期望 {expected_sha256[:12]}，实际 {actual_sha[:12]}）。",
                )
            if downloaded <= 0 or (expected_bytes > 0 and downloaded != expected_bytes):
                part.unlink(missing_ok=True)
                raise AppError(
                    "MODEL_DOWNLOAD_INCOMPLETE",
                    f"模型文件 {filename} 下载大小异常（{downloaded} / {expected_bytes} 字节）。",
                )
            replace_atomically(part, dest)
            return dest
        except (JobCancelledError, AppError):
            part.unlink(missing_ok=True)
            raise
        except Exception as exc:
            part.unlink(missing_ok=True)
            last_err = exc
            if attempt == 2:
                break
            time.sleep(1.5 * (attempt + 1))

    raise AppError("MODEL_DOWNLOAD_FAILED", f"下载模型文件 {filename} 失败：{last_err}")


def _download_and_stage_pair(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    target: AsrModelTargetSpec,
    *,
    existing_pair: AsrModelPairInfo | None = None,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> tuple[Path, Path]:
    """Ensure both files of `target` exist locally and match their exact content SHA-256."""
    if not _HEX40_RE.fullmatch(target.revision):
        raise AppError("MODEL_INVALID_REVISION", f"非法的模型提交版本标识：{target.revision!r}")
    managed_root = (paths.models_dir / "asr-managed").resolve()
    managed_dir = (managed_root / target.revision.lower()[:12]).resolve()
    if managed_dir.parent != managed_root:
        raise AppError("MODEL_INVALID_REVISION", "受管模型目录越界")
    managed_dir.mkdir(parents=True, exist_ok=True)

    # Decide per-file reuse vs download.
    reuse_model: Path | None = None
    reuse_mmproj: Path | None = None
    if existing_pair is not None:
        if (
            existing_pair.model_sha256 == target.model_sha256
            and existing_pair.model_path.is_file()
        ):
            if compute_file_sha256(existing_pair.model_path, cancel_event=cancel_event) == target.model_sha256:
                reuse_model = existing_pair.model_path.resolve()
        if (
            existing_pair.mmproj_sha256 == target.mmproj_sha256
            and existing_pair.mmproj_path.is_file()
        ):
            if compute_file_sha256(existing_pair.mmproj_path, cancel_event=cancel_event) == target.mmproj_sha256:
                reuse_mmproj = existing_pair.mmproj_path.resolve()

    total_to_download = (0 if reuse_model else target.model_bytes) + (
        0 if reuse_mmproj else target.mmproj_bytes
    )
    completed_bytes = 0
    last_emit_t = 0.0

    def _report(file_label: str, current_file_bytes: int, force: bool = False) -> None:
        nonlocal last_emit_t
        if on_progress is None:
            return
        now = time.monotonic()
        if not force and (now - last_emit_t) < 0.35:
            return
        last_emit_t = now
        done = completed_bytes + current_file_bytes
        pct = min(99.0, (done * 100.0 / total_to_download)) if total_to_download > 0 else 95.0
        on_progress(round(pct, 1), f"正在下载{file_label} ({pct:.0f}%)...")

    if reuse_model is not None:
        final_model = reuse_model
    else:
        _report("主模型", 0, force=True)
        final_model = _stream_verified_hf_file(
            snapshot,
            repo=target.repo,
            revision=target.revision,
            filename=target.model_file,
            dest_path=managed_dir / target.model_file,
            expected_sha256=target.model_sha256,
            expected_bytes=target.model_bytes,
            cancel_event=cancel_event,
            on_bytes=lambda n: _report("主模型", n),
        )
        completed_bytes += int(final_model.stat().st_size)

    if reuse_mmproj is not None:
        final_mmproj = reuse_mmproj
    else:
        _report("音频投影模型", 0, force=True)
        final_mmproj = _stream_verified_hf_file(
            snapshot,
            repo=target.repo,
            revision=target.revision,
            filename=target.mmproj_file,
            dest_path=managed_dir / target.mmproj_file,
            expected_sha256=target.mmproj_sha256,
            expected_bytes=target.mmproj_bytes,
            cancel_event=cancel_event,
            on_bytes=lambda n: _report("音频投影模型", n),
        )
        completed_bytes += int(final_mmproj.stat().st_size)

    return (final_model, final_mmproj)


def ensure_asr_model_pair(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    *,
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> AsrModelPairInfo:
    """Return active local MOSS pair (never forces upgrades on existing weights); download bundled pair if missing."""
    existing = inspect_local_asr_pair(paths, snapshot, allow_compute_hash=True)
    if existing is not None:
        return existing

    repo = str(snapshot.get("ASR_MODEL_REPO", "")).strip()
    model_file = str(snapshot.get("ASR_MODEL_FILE", "")).strip()
    mmproj_file = str(snapshot.get("ASR_MMPROJ_FILE", "")).strip()

    if is_custom_asr_model(snapshot):
        m_path, p_path = resolve_gguf_files(
            paths,
            snapshot,
            repo,
            (model_file, mmproj_file),
            (snapshot.raw("ASR_GGUF_PATH"), snapshot.raw("ASR_MMPROJ_PATH")),
            cancel_event=cancel_event,
            on_status=on_status,
        )
        return AsrModelPairInfo(
            repo=repo,
            model_file=model_file,
            mmproj_file=mmproj_file,
            model_path=m_path,
            mmproj_path=p_path,
            model_sha256=get_cached_file_sha256(paths, m_path, allow_compute=True, cancel_event=cancel_event),
            mmproj_sha256=get_cached_file_sha256(paths, p_path, allow_compute=True, cancel_event=cancel_event),
            revision="",
            installed_via="custom",
            is_custom=True,
        )

    bundled = get_bundled_asr_spec()
    m_path, p_path = _download_and_stage_pair(
        paths,
        snapshot,
        bundled,
        existing_pair=None,
        cancel_event=cancel_event,
        on_progress=(lambda _pct, msg: on_status(msg)) if on_status else None,
    )
    write_active_asr_manifest(
        paths,
        repo=bundled.repo,
        revision=bundled.revision,
        model_file=bundled.model_file,
        mmproj_file=bundled.mmproj_file,
        model_path=m_path,
        mmproj_path=p_path,
        model_sha256=bundled.model_sha256,
        mmproj_sha256=bundled.mmproj_sha256,
        installed_via="bundled",
        superseded_bundled_pair=(bundled.model_sha256, bundled.mmproj_sha256),
    )
    return AsrModelPairInfo(
        repo=bundled.repo,
        model_file=bundled.model_file,
        mmproj_file=bundled.mmproj_file,
        model_path=m_path,
        mmproj_path=p_path,
        model_sha256=bundled.model_sha256,
        mmproj_sha256=bundled.mmproj_sha256,
        revision=bundled.revision,
        installed_via="bundled",
        superseded_bundled_pair=(bundled.model_sha256, bundled.mmproj_sha256),
        is_custom=False,
    )


def _extract_file_meta_from_siblings(
    siblings: list[dict[str, Any]],
    filename: str,
) -> tuple[str, int] | None:
    for item in siblings:
        if not isinstance(item, dict):
            continue
        if str(item.get("rfilename") or item.get("path") or "").strip() != filename:
            continue
        lfs = item.get("lfs")
        sha = ""
        size = 0
        if isinstance(lfs, dict):
            sha = str(lfs.get("oid") or lfs.get("sha256") or "").strip().lower()
            size = int(lfs.get("size") or 0)
        if not sha:
            raw_oid = str(item.get("oid") or "").strip().lower()
            if _HEX64_RE.fullmatch(raw_oid):
                sha = raw_oid
        if size <= 0:
            size = int(item.get("size") or 0)
        if _HEX64_RE.fullmatch(sha) and size > 0:
            return (sha, size)
    return None


def fetch_hf_asr_latest(
    snapshot: ConfigSnapshot,
    *,
    repo_id: str,
    model_file: str,
    mmproj_file: str,
) -> AsrModelTargetSpec:
    """Query HF Hub API once for the latest commit SHA and LFS SHA-256 of both ASR GGUF files."""
    base = snapshot.hf_endpoint.rstrip("/")
    model_api_url = f"{base}/api/models/{repo_id}?blobs=true"
    with build_sync_http_client(snapshot, timeout_s=20.0, follow_redirects=True) as client:
        resp = client.get(model_api_url)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise ValueError("HF 模型元数据格式无效")
        commit = str(data.get("sha") or "").strip().lower()
        if not _HEX40_RE.fullmatch(commit):
            raise ValueError(f"HF 模型元数据 commit sha 无效：{commit!r}")
        siblings = data.get("siblings") if isinstance(data.get("siblings"), list) else []
        m_meta = _extract_file_meta_from_siblings(siblings, model_file)
        p_meta = _extract_file_meta_from_siblings(siblings, mmproj_file)

        # Fallback to `/tree/{commit}` if the endpoint omitted LFS fields in `?blobs=true`.
        if m_meta is None or p_meta is None:
            tree_url = f"{base}/api/models/{repo_id}/tree/{quote(commit, safe='')}"
            tree_resp = client.get(tree_url)
            tree_resp.raise_for_status()
            tree_items = tree_resp.json()
            if isinstance(tree_items, list):
                if m_meta is None:
                    m_meta = _extract_file_meta_from_siblings(tree_items, model_file)
                if p_meta is None:
                    p_meta = _extract_file_meta_from_siblings(tree_items, mmproj_file)

    if m_meta is None or p_meta is None:
        missing = [
            name
            for name, meta in ((model_file, m_meta), (mmproj_file, p_meta))
            if meta is None
        ]
        raise ValueError(f"远端仓库缺少目标权重文件的 LFS SHA-256 信息：{', '.join(missing)}")

    return AsrModelTargetSpec(
        repo=repo_id,
        revision=commit,
        model_file=model_file,
        mmproj_file=mmproj_file,
        model_sha256=m_meta[0],
        mmproj_sha256=p_meta[0],
        model_bytes=m_meta[1],
        mmproj_bytes=p_meta[1],
        source="hf_latest",
    )


def _describe_changed_files(changed: list[str]) -> str:
    if changed == ["model", "mmproj"]:
        return "主模型与音频投影"
    if changed == ["model"]:
        return "仅主模型"
    if changed == ["mmproj"]:
        return "仅音频投影"
    return ""


class AsrModelUpdateManager:
    """Manages offline model version detection, on-demand HF check, and safe paired updates."""

    def __init__(
        self,
        paths: WorkspacePaths | None = None,
        settings: SettingsManager | None = None,
        gpu: GpuCoordinator | None = None,
        event_bus: EventBus | None = None,
        *,
        can_apply: Callable[[], tuple[bool, str]] | None = None,
        evict_asr_worker: Callable[[], bool] | None = None,
        trial_loader: Callable[[Path, Path, Path], None] | None = None,
    ) -> None:
        self.paths = paths or default_paths()
        self.settings = settings or SettingsManager(self.paths)
        self.gpu = gpu or GpuCoordinator()
        self.event_bus = event_bus
        self._can_apply = can_apply or (lambda: (True, ""))
        self._evict_asr_worker = evict_asr_worker
        self._trial_loader = trial_loader or self._default_trial_load
        self._lock = threading.Lock()
        self._cancel_event: threading.Event | None = None
        self._remote_candidate: AsrModelTargetSpec | None = None
        self._remote_candidate_explicit: bool = False
        self._bg_refreshing: bool = False
        self._bg_check_remote: bool = False
        self._state: dict[str, Any] = {
            "state": "idle",  # idle | checking | available | up_to_date | downloading | verifying | error
            "ready": False,
            "is_custom": False,
            "update_available": False,
            "dismissed": False,
            "show_sidebar_notice": False,
            "source": "none",
            "active_revision": "",
            "active_model_sha256": "",
            "active_mmproj_sha256": "",
            "active_installed_via": "",
            "active_matches_bundled": False,
            "target_revision": "",
            "target_model_sha256": "",
            "target_mmproj_sha256": "",
            "changed_files": [],
            "download_bytes": 0,
            "download_size_label": "",
            "progress": 0.0,
            "message": "",
            "active_summary": "",
            "notice_summary": "",
            "can_update": False,
        }

    @staticmethod
    def _default_trial_load(runtime_dir: Path, model_path: Path, mmproj_path: Path) -> None:
        from asr.moss_ggml_engine import MossGgmlEngine

        engine = MossGgmlEngine(
            runtime_dir=runtime_dir,
            model_path=model_path,
            mmproj_path=mmproj_path,
            gpu_device_index=0,
        )
        engine.close()

    def is_updating(self) -> bool:
        with self._lock:
            return self._state["state"] in ("downloading", "verifying")

    def _emit(self) -> None:
        if self.event_bus is not None:
            self.event_bus.publish(AppEvent(kind="model_update", extra={"model_update": self.status()}))

    def status(self, *, refresh: bool = False, allow_compute_hash: bool = False) -> dict[str, Any]:
        if refresh and not self.is_updating():
            self.refresh_local_status(
                allow_compute_hash=True,
                max_sync_hash_bytes=None if allow_compute_hash else (64 * 1024 * 1024),
                emit=False,
            )
        with self._lock:
            return dict(self._state)

    def start_background_refresh(self, *, check_remote: bool = False) -> None:
        with self._lock:
            if check_remote:
                self._bg_check_remote = True
            if self._bg_refreshing:
                return
            self._bg_refreshing = True
        threading.Thread(
            target=self._safe_bg_refresh,
            name="asr-model-status-refresh",
            daemon=True,
        ).start()

    def _safe_bg_refresh(self) -> None:
        try:
            self.refresh_local_status(allow_compute_hash=True, emit=True)
            with self._lock:
                do_remote = self._bg_check_remote
                self._bg_check_remote = False
            if do_remote:
                self.check_hf_latest(background=True)
        except Exception as exc:
            logger.debug("Background ASR model status refresh skipped: %s", exc)
        finally:
            with self._lock:
                self._bg_refreshing = False
                self._bg_check_remote = False

    def _evaluate_against_target(
        self,
        active: AsrModelPairInfo,
        target: AsrModelTargetSpec,
        dismissed_pairs: set[str],
        *,
        explicit_remote: bool,
    ) -> dict[str, Any]:
        bundled = get_bundled_asr_spec()
        matches_bundled = (
            bool(active.model_sha256)
            and active.model_sha256 == bundled.model_sha256
            and active.mmproj_sha256 == bundled.mmproj_sha256
        )

        # Prevent offline bundled recommendation A from prompting to downgrade a manually
        # installed newer HF version B until the app ships a new bundled version C.
        if (
            not explicit_remote
            and target.source == "bundled"
            and active.installed_via == "hf_manual"
            and active.superseded_bundled_pair == (bundled.model_sha256, bundled.mmproj_sha256)
        ):
            rev_short = active.revision[:7] if active.revision else "已安装"
            return {
                "state": "up_to_date",
                "ready": True,
                "is_custom": False,
                "update_available": False,
                "dismissed": False,
                "show_sidebar_notice": False,
                "source": "bundled",
                "active_revision": active.revision,
                "active_model_sha256": active.model_sha256,
                "active_mmproj_sha256": active.mmproj_sha256,
                "active_installed_via": active.installed_via,
                "active_matches_bundled": matches_bundled,
                "target_revision": target.revision,
                "target_model_sha256": target.model_sha256,
                "target_mmproj_sha256": target.mmproj_sha256,
                "changed_files": [],
                "download_bytes": 0,
                "download_size_label": "",
                "progress": 0.0,
                "message": f"当前使用 HF 已安装权重 ({rev_short})",
                "active_summary": f"当前：HF 已安装版本 ({rev_short})",
                "notice_summary": "",
                "can_update": False,
            }

        changed: list[str] = []
        dl_bytes = 0
        if active.model_sha256 != target.model_sha256:
            changed.append("model")
            dl_bytes += target.model_bytes
        if active.mmproj_sha256 != target.mmproj_sha256:
            changed.append("mmproj")
            dl_bytes += target.mmproj_bytes

        if not changed:
            rev_short = (active.revision or target.revision)[:7]
            label = "推荐版本" if matches_bundled else "HF 最新版本"
            return {
                "state": "up_to_date",
                "ready": True,
                "is_custom": False,
                "update_available": False,
                "dismissed": False,
                "show_sidebar_notice": False,
                "source": target.source,
                "active_revision": active.revision or target.revision,
                "active_model_sha256": active.model_sha256,
                "active_mmproj_sha256": active.mmproj_sha256,
                "active_installed_via": active.installed_via,
                "active_matches_bundled": matches_bundled,
                "target_revision": target.revision,
                "target_model_sha256": target.model_sha256,
                "target_mmproj_sha256": target.mmproj_sha256,
                "changed_files": [],
                "download_bytes": 0,
                "download_size_label": "",
                "progress": 0.0,
                "message": f"当前已是{label} ({rev_short})",
                "active_summary": f"当前：{label} ({rev_short})",
                "notice_summary": "",
                "can_update": False,
            }

        size_label = format_byte_size(dl_bytes)
        change_desc = _describe_changed_files(changed)
        dismissed = target.pair_key in dismissed_pairs
        target_rev_short = target.revision[:7]
        if target.source == "hf_latest":
            notice_summary = (
                f"检测到 HF 新版语音识别模型（{change_desc}，约 {size_label}），当前本地版本仍可正常使用。"
            )
            active_summary = f"当前：本地权重（可更新至 HF {target_rev_short}）"
            msg = f"发现 HF 新版本 ({target_rev_short})：{change_desc}，需下载约 {size_label}"
        elif active.installed_via == "discovered" and not active.revision:
            notice_summary = (
                f"本地语音识别模型与本版本推荐权重不一致，可切换到推荐版本（{change_desc}，约 {size_label}），当前版本仍可正常使用。"
            )
            active_summary = f"当前：本地权重（可切换至推荐版 {target_rev_short}）"
            msg = f"可切换到推荐权重 ({target_rev_short})：{change_desc}，约 {size_label}"
        else:
            notice_summary = (
                f"语音识别模型有新版本可用（{change_desc}，约 {size_label}），当前旧版仍可正常使用。"
            )
            active_summary = f"当前：本地权重（可升级至推荐版 {target_rev_short}）"
            msg = f"有可用更新 ({target_rev_short})：{change_desc}，需下载约 {size_label}"

        return {
            "state": "available",
            "ready": True,
            "is_custom": False,
            "update_available": True,
            "dismissed": dismissed,
            "show_sidebar_notice": (not dismissed) or explicit_remote,
            "source": target.source,
            "active_revision": active.revision,
            "active_model_sha256": active.model_sha256,
            "active_mmproj_sha256": active.mmproj_sha256,
            "active_installed_via": active.installed_via,
            "active_matches_bundled": matches_bundled,
            "target_revision": target.revision,
            "target_model_sha256": target.model_sha256,
            "target_mmproj_sha256": target.mmproj_sha256,
            "changed_files": changed,
            "download_bytes": dl_bytes,
            "download_size_label": size_label,
            "progress": 0.0,
            "message": msg,
            "active_summary": active_summary,
            "notice_summary": notice_summary,
            "can_update": True,
        }

    def refresh_local_status(
        self,
        *,
        allow_compute_hash: bool = True,
        max_sync_hash_bytes: int | None = None,
        emit: bool = False,
    ) -> dict[str, Any]:
        """Re-evaluate local active MOSS pair strictly offline without clobbering active downloads."""
        with self._lock:
            if self._state["state"] in ("downloading", "verifying"):
                return dict(self._state)
            remote = self._remote_candidate
            remote_explicit = self._remote_candidate_explicit

        snap = self.settings.current()
        if is_custom_asr_model(snap):
            active = inspect_local_asr_pair(
                self.paths,
                snap,
                allow_compute_hash=allow_compute_hash,
                max_sync_hash_bytes=max_sync_hash_bytes,
            )
            next_state = {
                "state": "idle",
                "ready": active is not None,
                "is_custom": True,
                "update_available": False,
                "dismissed": False,
                "show_sidebar_notice": False,
                "source": "none",
                "active_revision": "",
                "active_model_sha256": active.model_sha256 if active else "",
                "active_mmproj_sha256": active.mmproj_sha256 if active else "",
                "active_installed_via": "custom",
                "active_matches_bundled": False,
                "target_revision": "",
                "target_model_sha256": "",
                "target_mmproj_sha256": "",
                "changed_files": [],
                "download_bytes": 0,
                "download_size_label": "",
                "progress": 0.0,
                "message": "当前使用自定义语音识别模型，已跳过自动版本提示。",
                "active_summary": "当前：自定义本地模型",
                "notice_summary": "",
                "can_update": False,
            }
        else:
            active = inspect_local_asr_pair(
                self.paths,
                snap,
                allow_compute_hash=allow_compute_hash,
                max_sync_hash_bytes=max_sync_hash_bytes,
            )
            bundled = get_bundled_asr_spec()
            if active is None:
                if remote is not None:
                    r_bytes = remote.model_bytes + remote.mmproj_bytes
                    r_size = format_byte_size(r_bytes)
                    next_state = {
                        "state": "available",
                        "ready": False,
                        "is_custom": False,
                        "update_available": True,
                        "dismissed": False,
                        "show_sidebar_notice": False,
                        "source": "hf_latest",
                        "active_revision": "",
                        "active_model_sha256": "",
                        "active_mmproj_sha256": "",
                        "active_installed_via": "",
                        "active_matches_bundled": False,
                        "target_revision": remote.revision,
                        "target_model_sha256": remote.model_sha256,
                        "target_mmproj_sha256": remote.mmproj_sha256,
                        "changed_files": ["model", "mmproj"],
                        "download_bytes": r_bytes,
                        "download_size_label": r_size,
                        "progress": 0.0,
                        "message": f"HF 最新权重 ({remote.revision[:7]})，共约 {r_size}，可直接下载",
                        "active_summary": "当前：尚未下载",
                        "notice_summary": "",
                        "can_update": True,
                    }
                else:
                    next_state = {
                        "state": "idle",
                        "ready": False,
                        "is_custom": False,
                        "update_available": False,
                        "dismissed": False,
                        "show_sidebar_notice": False,
                        "source": "bundled",
                        "active_revision": "",
                        "active_model_sha256": "",
                        "active_mmproj_sha256": "",
                        "active_installed_via": "",
                        "active_matches_bundled": False,
                        "target_revision": bundled.revision,
                        "target_model_sha256": bundled.model_sha256,
                        "target_mmproj_sha256": bundled.mmproj_sha256,
                        "changed_files": ["model", "mmproj"],
                        "download_bytes": bundled.model_bytes + bundled.mmproj_bytes,
                        "download_size_label": format_byte_size(bundled.model_bytes + bundled.mmproj_bytes),
                        "progress": 0.0,
                        "message": "尚未下载语音识别模型，首次任务将自动下载推荐版本。",
                        "active_summary": "当前：尚未下载（首次任务自动获取推荐版）",
                        "notice_summary": "",
                        "can_update": False,
                    }
            elif not active.model_sha256 or not active.mmproj_sha256:
                # Non-blocking fast path when large non-symlink weights haven't been hashed yet:
                # kick off background hash warming and emit SSE once ready.
                self.start_background_refresh()
                next_state = {
                    "state": "idle",
                    "ready": True,
                    "is_custom": False,
                    "update_available": False,
                    "dismissed": False,
                    "show_sidebar_notice": False,
                    "source": "bundled",
                    "active_revision": active.revision,
                    "active_model_sha256": active.model_sha256,
                    "active_mmproj_sha256": active.mmproj_sha256,
                    "active_installed_via": active.installed_via,
                    "active_matches_bundled": False,
                    "target_revision": bundled.revision,
                    "target_model_sha256": bundled.model_sha256,
                    "target_mmproj_sha256": bundled.mmproj_sha256,
                    "changed_files": [],
                    "download_bytes": 0,
                    "download_size_label": "",
                    "progress": 0.0,
                    "message": "正在核验本地模型版本...",
                    "active_summary": "当前：本地权重（已就绪）",
                    "notice_summary": "",
                    "can_update": False,
                }
            else:
                target = remote if remote is not None else bundled
                dismissed_pairs = read_dismissed_asr_pairs(self.paths)
                next_state = self._evaluate_against_target(
                    active,
                    target,
                    dismissed_pairs,
                    explicit_remote=(remote is not None and remote_explicit),
                )

        with self._lock:
            if self._state["state"] in ("downloading", "verifying"):
                return dict(self._state)
            if not next_state["is_custom"] and (
                self._remote_candidate is not remote
                or self._remote_candidate_explicit != remote_explicit
            ):
                return dict(self._state)
            self._state.update(next_state)
            snap_out = dict(self._state)
        if emit:
            self._emit()
        return snap_out

    def check_hf_latest(self, *, background: bool = False) -> dict[str, Any]:
        """Check HuggingFace for the latest default MOSS weights.

        When ``background=True``, runs silently: honors ``JAV_SUB_DISABLE_UPDATE_CHECK``
        and prior dismissals, skips when local default weights are absent or customized,
        keeps bundled status untouched if HF matches it or has no change, and ignores
        network errors without entering ``error`` state.
        """
        with self._lock:
            if self._state["state"] in ("downloading", "verifying"):
                return dict(self._state)

        snap = self.settings.current()
        if background and snap.get("JAV_SUB_DISABLE_UPDATE_CHECK", False):
            return self.status()
        if is_custom_asr_model(snap):
            if background:
                return self.status()
            return self.refresh_local_status(allow_compute_hash=True, emit=True)

        if background:
            if inspect_local_asr_pair(self.paths, snap, allow_compute_hash=True) is None:
                return self.status()
        else:
            with self._lock:
                self._state["state"] = "checking"
                self._state["message"] = "正在检查 HuggingFace 最新模型权重..."
            self._emit()

        try:
            bundled = get_bundled_asr_spec()
            remote = fetch_hf_asr_latest(
                snap,
                repo_id=bundled.repo,
                model_file=bundled.model_file,
                mmproj_file=bundled.mmproj_file,
            )
            if background and remote.pair_key == bundled.pair_key:
                return self.status()

            active = inspect_local_asr_pair(self.paths, snap, allow_compute_hash=True)
            if active is None:
                if background:
                    return self.status()
                size_label = format_byte_size(remote.model_bytes + remote.mmproj_bytes)
                with self._lock:
                    if self._state["state"] in ("downloading", "verifying"):
                        return dict(self._state)
                    self._remote_candidate = remote
                    self._remote_candidate_explicit = True
                    self._state.update(
                        state="available",
                        ready=False,
                        is_custom=False,
                        update_available=True,
                        dismissed=False,
                        show_sidebar_notice=False,
                        source="hf_latest",
                        target_revision=remote.revision,
                        target_model_sha256=remote.model_sha256,
                        target_mmproj_sha256=remote.mmproj_sha256,
                        changed_files=["model", "mmproj"],
                        download_bytes=remote.model_bytes + remote.mmproj_bytes,
                        download_size_label=size_label,
                        progress=0.0,
                        message=f"HF 最新权重 ({remote.revision[:7]})，共约 {size_label}，可直接下载",
                        active_summary="当前：尚未下载",
                        notice_summary="",
                        can_update=True,
                    )
                self._emit()
                return self.status()

            dismissed_pairs = read_dismissed_asr_pairs(self.paths)
            evaluated = self._evaluate_against_target(
                active,
                remote,
                dismissed_pairs,
                explicit_remote=not background,
            )
            if background and not evaluated["update_available"]:
                return self.status()
            with self._lock:
                if self._state["state"] in ("downloading", "verifying"):
                    return dict(self._state)
                if background and self._remote_candidate_explicit:
                    return dict(self._state)
                self._remote_candidate = remote if evaluated["update_available"] else None
                self._remote_candidate_explicit = (not background) and evaluated["update_available"]
                self._state.update(evaluated)
            self._emit()
            return self.status()
        except Exception as exc:
            if background:
                logger.debug("Background HF ASR model update check skipped: %s", exc)
                return self.status()
            with self._lock:
                self._state["state"] = "error"
                self._state["message"] = f"检查模型更新失败：{exc}"
            self._emit()
            return self.status()

    def dismiss_current_update(self) -> dict[str, Any]:
        with self._lock:
            m_sha = str(self._state.get("target_model_sha256") or "").strip().lower()
            p_sha = str(self._state.get("target_mmproj_sha256") or "").strip().lower()
            if not m_sha or not p_sha:
                return dict(self._state)
            self._remote_candidate = None
            self._remote_candidate_explicit = False
        dismissed = read_dismissed_asr_pairs(self.paths)
        dismissed.add(make_pair_key(m_sha, p_sha))
        save_dismissed_asr_pairs(self.paths, dismissed)
        return self.refresh_local_status(allow_compute_hash=False, emit=True)

    def start_update(self) -> dict[str, Any]:
        snap = self.settings.current()
        if is_custom_asr_model(snap):
            raise AppError("MODEL_CUSTOM_CONFIG", "当前使用自定义语音模型路径或仓库，不支持在线覆盖更新。")

        ok, reason = self._can_apply()
        if not ok:
            raise AppError("MODEL_UPDATE_BLOCKED", reason)

        with self._lock:
            if self._state["state"] in ("downloading", "verifying"):
                return dict(self._state)
            target = self._remote_candidate or get_bundled_asr_spec()
            cancel_ev = threading.Event()
            self._cancel_event = cancel_ev
            self._state.update(
                state="downloading",
                progress=0.0,
                message="正在准备下载新版语音识别模型...",
                can_update=False,
            )
        self._emit()

        threading.Thread(
            target=self._run_update_worker,
            args=(target, snap, cancel_ev),
            name="asr-model-updater",
            daemon=True,
        ).start()
        return self.status()

    def cancel_update(self) -> dict[str, Any]:
        with self._lock:
            ev = self._cancel_event
        if ev is not None:
            ev.set()
        return self.status()

    def _run_update_worker(
        self,
        target: AsrModelTargetSpec,
        snap: ConfigSnapshot,
        cancel_ev: threading.Event,
    ) -> None:
        bundled = get_bundled_asr_spec()
        try:
            existing = inspect_local_asr_pair(self.paths, snap, allow_compute_hash=True)

            def _on_prog(pct: float, msg: str) -> None:
                with self._lock:
                    self._state["state"] = "downloading"
                    self._state["progress"] = pct
                    self._state["message"] = msg
                self._emit()

            m_path, p_path = _download_and_stage_pair(
                self.paths,
                snap,
                target,
                existing_pair=existing,
                cancel_event=cancel_ev,
                on_progress=_on_prog,
            )

            if cancel_ev.is_set():
                raise JobCancelledError("模型更新已取消")

            matches_bundled = (
                target.model_sha256 == bundled.model_sha256
                and target.mmproj_sha256 == bundled.mmproj_sha256
            )

            # For non-bundled HF weights discovered via manual check, trial-load on CUDA
            # under the exclusive GPU lease before switching the active manifest.
            if not matches_bundled:
                with self._lock:
                    self._state["state"] = "verifying"
                    self._state["progress"] = 99.0
                    self._state["message"] = "正在校验新权重与本地 CUDA 运行库兼容性..."
                self._emit()

                ok, reason = self._can_apply()
                if not ok:
                    raise AppError("MODEL_UPDATE_BLOCKED", reason)

                runtime_dir = ensure_llama_runtime(
                    self.paths,
                    snap,
                    require_ggml_dlls=True,
                    cancel_event=cancel_ev,
                )
                with self.gpu.lease("asr", cancel_event=cancel_ev, timeout_s=60.0):
                    if self._evict_asr_worker is not None:
                        self._evict_asr_worker()
                    self._trial_loader(runtime_dir, m_path, p_path)

            if cancel_ev.is_set():
                raise JobCancelledError("模型更新已取消")

            installed_via = "bundled" if matches_bundled else "hf_manual"
            write_active_asr_manifest(
                self.paths,
                repo=target.repo,
                revision=target.revision,
                model_file=target.model_file,
                mmproj_file=target.mmproj_file,
                model_path=m_path,
                mmproj_path=p_path,
                model_sha256=target.model_sha256,
                mmproj_sha256=target.mmproj_sha256,
                installed_via=installed_via,
                superseded_bundled_pair=(bundled.model_sha256, bundled.mmproj_sha256),
            )
            with self._lock:
                self._remote_candidate = None
                self._remote_candidate_explicit = False
                self._state["state"] = "idle"
            self.refresh_local_status(allow_compute_hash=False, emit=False)
            with self._lock:
                self._state["message"] = f"语音识别模型已更新至 {target.revision[:7]}，下次任务自动生效"
            self._emit()
            if self.event_bus is not None:
                self.event_bus.publish(
                    AppEvent(
                        kind="log",
                        message=f"语音识别模型已更新至 {target.revision[:7]}（下次任务自动生效）",
                        level="info",
                    )
                )
        except JobCancelledError:
            with self._lock:
                self._state["state"] = "idle"
            self.refresh_local_status(allow_compute_hash=False, emit=False)
            with self._lock:
                self._state["message"] = "已取消模型更新，继续使用本地已有权重"
            self._emit()
        except Exception as exc:
            with self._lock:
                self._state["state"] = "error"
                self._state["progress"] = 0.0
                self._state["message"] = f"模型更新失败（已保留原权重）：{exc}"
                self._state["can_update"] = True
            self._emit()
        finally:
            with self._lock:
                self._cancel_event = None
