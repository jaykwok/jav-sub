"""Paired MOSS ASR model manifest, SHA-256 verification, and opt-in HF model updater."""

from __future__ import annotations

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
    format_network_error,
    repo_dir_slug,
    resolve_gguf_files,
    stream_download_verified,
)
from core.paths import WorkspacePaths, default_paths, sha256_file, write_json_atomic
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
_BUSY_STATES = ("downloading", "verifying")
_CHANGE_LABELS = {
    ("model", "mmproj"): "主模型与音频投影",
    ("model",): "仅主模型",
    ("mmproj",): "仅音频投影",
}


def _is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _read_schema_json(path: Path, schema: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == schema:
            return data
    except (OSError, ValueError):
        pass
    return None


def _make_state(
    *,
    active: AsrModelPairInfo | None = None,
    target: AsrModelTargetSpec | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "state": "idle",
        "ready": active is not None,
        "is_custom": False,
        "update_available": False,
        "dismissed": False,
        "show_sidebar_notice": False,
        "source": target.source if target is not None else "none",
        "active_revision": active.revision if active is not None else "",
        "active_model_sha256": active.model_sha256 if active is not None else "",
        "active_mmproj_sha256": active.mmproj_sha256 if active is not None else "",
        "active_installed_via": active.installed_via if active is not None else "",
        "active_matches_bundled": False,
        "target_revision": target.revision if target is not None else "",
        "target_model_sha256": target.model_sha256 if target is not None else "",
        "target_mmproj_sha256": target.mmproj_sha256 if target is not None else "",
        "changed_files": [],
        "download_bytes": 0,
        "download_size_label": "",
        "progress": 0.0,
        "message": "",
        "error_detail": "",
        "active_summary": "",
        "notice_summary": "",
        "can_update": False,
    }
    state.update(overrides)
    return state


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


def make_pair_key(model_sha256: str, mmproj_sha256: str) -> str:
    return f"{str(model_sha256 or '').strip().lower()}:{str(mmproj_sha256 or '').strip().lower()}"


def format_byte_size(num_bytes: int) -> str:
    size = max(0, int(num_bytes))
    for threshold, suffix, fmt in (
        (1_000_000_000, "GB", ".2f"),
        (1_000_000, "MB", ".1f"),
        (1_000, "KB", ".1f"),
    ):
        if size >= threshold:
            return f"{size / threshold:{fmt}} {suffix}"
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
        str(snapshot.get("ASR_MODEL_REPO", "")).strip(),
        str(snapshot.get("ASR_MODEL_FILE", "")).strip(),
        str(snapshot.get("ASR_MMPROJ_FILE", "")).strip(),
    ) != (bundled.repo, bundled.model_file, bundled.mmproj_file)


def compute_file_sha256(path: Path, *, cancel_event: threading.Event | None = None) -> str:
    return sha256_file(path, chunk_size=2 * 1024 * 1024, cancel_event=cancel_event)


def _read_sha256_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    data = _read_schema_json(cache_path, GGUF_SHA256_CACHE_SCHEMA)
    entries = data.get("entries") if data else None
    if isinstance(entries, dict):
        return {str(k): dict(v) for k, v in entries.items() if isinstance(v, dict)}
    return {}


def _store_sha256_entry(paths: WorkspacePaths, resolved: Path, size: int, mtime_ns: int, sha256: str) -> None:
    cache_path = paths.models_dir / GGUF_SHA256_CACHE_FILENAME
    with _HASH_CACHE_LOCK:
        entries = _read_sha256_cache(cache_path)
        entries[str(resolved).lower()] = {"size": size, "mtime_ns": mtime_ns, "sha256": sha256.lower()}
        try:
            write_json_atomic(cache_path, {"schema": GGUF_SHA256_CACHE_SCHEMA, "entries": entries})
        except OSError:
            pass


def _record_verified_sha256(paths: WorkspacePaths, file_path: Path, sha256: str) -> None:
    resolved = Path(file_path).resolve()
    try:
        st = resolved.stat()
    except OSError:
        return
    _store_sha256_entry(paths, resolved, int(st.st_size), int(st.st_mtime_ns), sha256)


def get_cached_file_sha256(
    paths: WorkspacePaths,
    file_path: Path,
    *,
    allow_compute: bool = True,
    max_sync_bytes: int | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Resolve a local GGUF file's SHA-256 via Hub blob name or `(size, mtime_ns)` cache."""
    try:
        resolved = Path(file_path).resolve()
        if not resolved.is_file():
            return ""
        st = resolved.stat()
    except OSError:
        return ""

    if resolved.parent.name.lower() == "blobs" and _HEX64_RE.fullmatch(resolved.name):
        return resolved.name.lower()

    size, mtime_ns = int(st.st_size), int(st.st_mtime_ns)
    with _HASH_CACHE_LOCK:
        hit = _read_sha256_cache(paths.models_dir / GGUF_SHA256_CACHE_FILENAME).get(str(resolved).lower())
    if (
        hit
        and int(hit.get("size", -1)) == size
        and int(hit.get("mtime_ns", -1)) == mtime_ns
        and _HEX64_RE.fullmatch(str(hit.get("sha256") or ""))
    ):
        return str(hit["sha256"]).lower()

    if not allow_compute or (max_sync_bytes is not None and size > max_sync_bytes):
        return ""
    sha = compute_file_sha256(resolved, cancel_event=cancel_event)
    _store_sha256_entry(paths, resolved, size, mtime_ns, sha)
    return sha


def _serialize_manifest_path(paths: WorkspacePaths, target: Path) -> str:
    models_root = paths.models_dir.resolve()
    resolved = target.resolve()
    try:
        return resolved.relative_to(models_root).as_posix()
    except ValueError:
        return str(resolved)


def _resolve_manifest_path(paths: WorkspacePaths, raw: str) -> Path:
    text = str(raw or "").strip()
    if not text:
        return Path("")
    p = Path(text)
    if p.is_absolute():
        return p
    return (paths.models_dir / p).resolve()


def read_active_asr_manifest(paths: WorkspacePaths) -> dict[str, Any] | None:
    return _read_schema_json(paths.models_dir / ASR_MANIFEST_FILENAME, ASR_MANIFEST_SCHEMA)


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
    m_res, p_res = Path(model_path).resolve(), Path(mmproj_path).resolve()
    payload: dict[str, Any] = {
        "schema": ASR_MANIFEST_SCHEMA,
        "repo": repo,
        "revision": revision,
        "model_file": model_file,
        "mmproj_file": mmproj_file,
        "model_path": _serialize_manifest_path(paths, m_res),
        "mmproj_path": _serialize_manifest_path(paths, p_res),
        "model_sha256": model_sha256.lower(),
        "mmproj_sha256": mmproj_sha256.lower(),
        "model_bytes": int(m_res.stat().st_size) if m_res.is_file() else 0,
        "mmproj_bytes": int(p_res.stat().st_size) if p_res.is_file() else 0,
        "installed_via": installed_via,
        "superseded_bundled_pair": list(superseded_bundled_pair) if superseded_bundled_pair else [],
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(paths.models_dir / ASR_MANIFEST_FILENAME, payload)
    _record_verified_sha256(paths, m_res, model_sha256)
    _record_verified_sha256(paths, p_res, mmproj_sha256)
    return payload


def read_dismissed_asr_pairs(paths: WorkspacePaths) -> set[str]:
    data = _read_schema_json(paths.models_dir / ASR_UPDATE_STATE_FILENAME, ASR_UPDATE_STATE_SCHEMA)
    raw = data.get("dismissed_pairs") if data else None
    if isinstance(raw, list):
        return {str(item).strip().lower() for item in raw if str(item).strip()}
    return set()


def save_dismissed_asr_pairs(paths: WorkspacePaths, dismissed: set[str]) -> None:
    write_json_atomic(
        paths.models_dir / ASR_UPDATE_STATE_FILENAME,
        {"schema": ASR_UPDATE_STATE_SCHEMA, "dismissed_pairs": sorted(dismissed)},
    )


def _find_hub_cached_gguf(paths: WorkspacePaths, repo_id: str, filename: str) -> Path | None:
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            repo_id=repo_id,
            filename=filename,
            cache_dir=str(paths.models_dir / "hub"),
        )
        if isinstance(cached, str) and _is_nonempty_file(Path(cached)):
            return Path(cached).resolve()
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
    direct = paths.models_dir / repo_dir_slug(repo_id)
    d_model, d_mmproj = direct / model_file, direct / mmproj_file
    if _is_nonempty_file(d_model) and _is_nonempty_file(d_mmproj):
        return (d_model.resolve(), d_mmproj.resolve())
    h_model = _find_hub_cached_gguf(paths, repo_id, model_file)
    h_mmproj = _find_hub_cached_gguf(paths, repo_id, mmproj_file)
    return (h_model, h_mmproj) if (h_model is not None and h_mmproj is not None) else None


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

    def _pair_shas(m_path: Path, p_path: Path) -> tuple[str, str]:
        return (
            get_cached_file_sha256(paths, m_path, allow_compute=allow_compute_hash, max_sync_bytes=max_sync_hash_bytes),
            get_cached_file_sha256(paths, p_path, allow_compute=allow_compute_hash, max_sync_bytes=max_sync_hash_bytes),
        )

    if is_custom_asr_model(snapshot):
        try:
            m_loc = _find_local_gguf(paths, repo, model_file, snapshot.raw("ASR_GGUF_PATH"))
            p_loc = _find_local_gguf(paths, repo, mmproj_file, snapshot.raw("ASR_MMPROJ_PATH"))
        except AppError:
            return None
        if m_loc is None or p_loc is None:
            return None
        m_sha, p_sha = _pair_shas(m_loc, p_loc)
        return AsrModelPairInfo(repo, model_file, mmproj_file, m_loc, p_loc, m_sha, p_sha, installed_via="custom", is_custom=True)

    manifest = read_active_asr_manifest(paths)
    if manifest is not None and (manifest.get("repo"), manifest.get("model_file"), manifest.get("mmproj_file")) == (
        repo,
        model_file,
        mmproj_file,
    ):
        m_path = _resolve_manifest_path(paths, str(manifest.get("model_path") or ""))
        p_path = _resolve_manifest_path(paths, str(manifest.get("mmproj_path") or ""))
        if _is_nonempty_file(m_path) and _is_nonempty_file(p_path):
            m_sha, p_sha = _pair_shas(m_path, p_path)
            if not m_sha and _HEX64_RE.fullmatch(str(manifest.get("model_sha256") or "")):
                m_sha = str(manifest["model_sha256"]).lower()
            if not p_sha and _HEX64_RE.fullmatch(str(manifest.get("mmproj_sha256") or "")):
                p_sha = str(manifest["mmproj_sha256"]).lower()
            raw_sup = manifest.get("superseded_bundled_pair")
            sup = (str(raw_sup[0]).lower(), str(raw_sup[1]).lower()) if isinstance(raw_sup, list) and len(raw_sup) == 2 else None
            return AsrModelPairInfo(
                repo,
                model_file,
                mmproj_file,
                m_path.resolve(),
                p_path.resolve(),
                m_sha,
                p_sha,
                revision=str(manifest.get("revision") or ""),
                installed_via=str(manifest.get("installed_via") or "bundled"),
                superseded_bundled_pair=sup,
            )

    legacy = _discover_legacy_default_pair(paths, repo, model_file, mmproj_file)
    if legacy is None:
        return None
    m_loc, p_loc = legacy
    m_sha, p_sha = _pair_shas(m_loc, p_loc)
    bundled = get_bundled_asr_spec()
    inferred_rev = bundled.revision if (m_sha, p_sha) == (bundled.model_sha256, bundled.mmproj_sha256) else ""
    return AsrModelPairInfo(repo, model_file, mmproj_file, m_loc, p_loc, m_sha, p_sha, revision=inferred_rev)


def collect_asr_model_protection(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
) -> dict[str, Any]:
    """Collect read-only active ASR model paths for storage cleanup protection (fail-closed on corruption)."""
    manifest_path = paths.models_dir / ASR_MANIFEST_FILENAME
    if manifest_path.is_file():
        manifest = read_active_asr_manifest(paths)
        if manifest is None:
            return {
                "ok": False,
                "reason": "语音模型清单文件已损坏，已暂禁旧模型清理以防误删。",
                "protected_files": set(),
                "active_in_managed": False,
                "active_pair": None,
            }

    protected_files: set[Path] = set()
    for key in ("ASR_GGUF_PATH", "ASR_MMPROJ_PATH"):
        raw = str(snapshot.raw(key, "") or "").strip()
        if not raw:
            continue
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = paths.root / candidate
        try:
            resolved = candidate.resolve()
        except OSError:
            return {
                "ok": False,
                "reason": "自定义语音模型路径无法解析，已暂禁旧模型清理。",
                "protected_files": set(),
                "active_in_managed": False,
                "active_pair": None,
            }
        if not resolved.is_file():
            return {
                "ok": False,
                "reason": "自定义语音模型文件不存在，已暂禁旧模型清理。",
                "protected_files": set(),
                "active_in_managed": False,
                "active_pair": None,
            }
        protected_files.add(candidate)
        protected_files.add(resolved)

    try:
        active = inspect_local_asr_pair(paths, snapshot, allow_compute_hash=False)
    except Exception:
        return {
            "ok": False,
            "reason": "读取当前语音模型状态失败，已暂禁旧模型清理。",
            "protected_files": set(),
            "active_in_managed": False,
            "active_pair": None,
        }

    if active is None and manifest_path.is_file():
        return {
            "ok": False,
            "reason": "当前语音模型清单指向的文件缺失，已暂禁旧模型清理。",
            "protected_files": set(),
            "active_in_managed": False,
            "active_pair": None,
        }

    active_in_managed = False
    if active is not None:
        managed_root = (paths.models_dir / "asr-managed").resolve()
        for p in (active.model_path, active.mmproj_path):
            protected_files.add(p)
            try:
                protected_files.add(p.resolve())
            except OSError:
                pass
        try:
            active_in_managed = (
                active.model_path.resolve().is_relative_to(managed_root)
                and active.mmproj_path.resolve().is_relative_to(managed_root)
            )
        except OSError:
            active_in_managed = False

    return {
        "ok": True,
        "reason": "",
        "protected_files": protected_files,
        "active_in_managed": active_in_managed,
        "active_pair": active,
    }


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
    if _is_nonempty_file(dest) and compute_file_sha256(dest, cancel_event=cancel_event) == expected_sha256.lower():
        if on_bytes is not None:
            on_bytes(int(dest.stat().st_size))
        return dest

    base = snapshot.hf_endpoint.rstrip("/")
    url = f"{base}/{repo}/resolve/{quote(revision, safe='')}/{quote(filename, safe='/')}"
    return stream_download_verified(
        url,
        dest,
        client_factory=lambda: build_sync_http_client(snapshot, timeout_s=180.0, follow_redirects=True),
        expected_sha256=expected_sha256,
        expected_bytes=expected_bytes,
        attempts=3,
        cancel_event=cancel_event,
        cancel_message="模型下载已取消",
        on_progress=(lambda done, _tot: on_bytes(done)) if on_bytes is not None else None,
        on_mismatch=lambda exp, act: AppError(
            "MODEL_HASH_MISMATCH",
            f"模型文件 {filename} SHA-256 校验失败（期望 {exp[:12]}，实际 {act[:12]}）。",
        ),
        on_incomplete=lambda got, exp: AppError(
            "MODEL_DOWNLOAD_INCOMPLETE",
            f"模型文件 {filename} 下载大小异常（{got} / {exp} 字节）。",
        ),
        on_failed=lambda exc: AppError("MODEL_DOWNLOAD_FAILED", f"下载模型文件 {filename} 失败：{exc}"),
        retry_non_app_only=True,
    )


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

    specs = (
        ("主模型", target.model_file, target.model_sha256, target.model_bytes, existing_pair.model_path if existing_pair else None, existing_pair.model_sha256 if existing_pair else ""),
        ("音频投影模型", target.mmproj_file, target.mmproj_sha256, target.mmproj_bytes, existing_pair.mmproj_path if existing_pair else None, existing_pair.mmproj_sha256 if existing_pair else ""),
    )
    reused: list[Path | None] = []
    for _label, _fname, exp_sha, _exp_bytes, cur_path, cur_sha in specs:
        ok = cur_path is not None and cur_sha == exp_sha and cur_path.is_file() and compute_file_sha256(cur_path, cancel_event=cancel_event) == exp_sha
        reused.append(cur_path.resolve() if ok and cur_path is not None else None)

    total_to_dl = sum(spec[3] for spec, hit in zip(specs, reused) if hit is None)
    completed_bytes = 0
    last_emit_t = 0.0

    def _report(file_label: str, current_bytes: int, force: bool = False) -> None:
        nonlocal last_emit_t
        if on_progress is None:
            return
        now = time.monotonic()
        if not force and (now - last_emit_t) < 0.35:
            return
        last_emit_t = now
        pct = min(99.0, (completed_bytes + current_bytes) * 100.0 / total_to_dl) if total_to_dl > 0 else 95.0
        on_progress(round(pct, 1), f"正在下载{file_label} ({pct:.0f}%)...")

    final_paths: list[Path] = []
    for (label, fname, exp_sha, exp_bytes, _cp, _cs), hit in zip(specs, reused):
        if hit is not None:
            final_paths.append(hit)
            continue
        _report(label, 0, force=True)
        out = _stream_verified_hf_file(
            snapshot,
            repo=target.repo,
            revision=target.revision,
            filename=fname,
            dest_path=managed_dir / fname,
            expected_sha256=exp_sha,
            expected_bytes=exp_bytes,
            cancel_event=cancel_event,
            on_bytes=lambda n, lbl=label: _report(lbl, n),
        )
        completed_bytes += int(out.stat().st_size)
        final_paths.append(out)
    return (final_paths[0], final_paths[1])


def ensure_asr_model_pair(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    *,
    cancel_event: threading.Event | None = None,
    on_status: Callable[[str], None] | None = None,
) -> AsrModelPairInfo:
    """Return active local MOSS pair (never forcing upgrades on existing weights); download bundled pair if missing."""
    existing = inspect_local_asr_pair(paths, snapshot, allow_compute_hash=True)
    if existing is not None:
        return existing

    if is_custom_asr_model(snapshot):
        repo = str(snapshot.get("ASR_MODEL_REPO", "")).strip()
        model_file = str(snapshot.get("ASR_MODEL_FILE", "")).strip()
        mmproj_file = str(snapshot.get("ASR_MMPROJ_FILE", "")).strip()
        m_path, p_path = resolve_gguf_files(
            paths,
            snapshot,
            repo,
            (model_file, mmproj_file),
            (snapshot.raw("ASR_GGUF_PATH"), snapshot.raw("ASR_MMPROJ_PATH")),
            cancel_event=cancel_event,
            on_status=on_status,
        )
        m_sha = get_cached_file_sha256(paths, m_path, allow_compute=True, cancel_event=cancel_event)
        p_sha = get_cached_file_sha256(paths, p_path, allow_compute=True, cancel_event=cancel_event)
        return AsrModelPairInfo(repo, model_file, mmproj_file, m_path, p_path, m_sha, p_sha, installed_via="custom", is_custom=True)

    bundled = get_bundled_asr_spec()
    m_path, p_path = _download_and_stage_pair(
        paths,
        snapshot,
        bundled,
        cancel_event=cancel_event,
        on_progress=(lambda _pct, msg: on_status(msg)) if on_status else None,
    )
    sup = (bundled.model_sha256, bundled.mmproj_sha256)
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
        superseded_bundled_pair=sup,
    )
    return AsrModelPairInfo(
        bundled.repo,
        bundled.model_file,
        bundled.mmproj_file,
        m_path,
        p_path,
        bundled.model_sha256,
        bundled.mmproj_sha256,
        revision=bundled.revision,
        installed_via="bundled",
        superseded_bundled_pair=sup,
    )


def _extract_file_meta_from_siblings(siblings: list[dict[str, Any]], filename: str) -> tuple[str, int] | None:
    for item in siblings:
        if not isinstance(item, dict) or str(item.get("rfilename") or item.get("path") or "").strip() != filename:
            continue
        lfs = item.get("lfs") if isinstance(item.get("lfs"), dict) else {}
        sha = str(lfs.get("oid") or lfs.get("sha256") or "").strip().lower()
        size = int(lfs.get("size") or item.get("size") or 0)
        if not sha:
            raw_oid = str(item.get("oid") or "").strip().lower()
            sha = raw_oid if _HEX64_RE.fullmatch(raw_oid) else ""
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
    """Query HF Hub API for the latest commit SHA and LFS SHA-256 of both ASR GGUF files."""
    base = snapshot.hf_endpoint.rstrip("/")
    with build_sync_http_client(snapshot, timeout_s=20.0, follow_redirects=True) as client:
        resp = client.get(f"{base}/api/models/{repo_id}?blobs=true")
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
        if m_meta is None or p_meta is None:
            tree_resp = client.get(f"{base}/api/models/{repo_id}/tree/{quote(commit, safe='')}")
            tree_resp.raise_for_status()
            tree_items = tree_resp.json()
            if isinstance(tree_items, list):
                m_meta = m_meta or _extract_file_meta_from_siblings(tree_items, model_file)
                p_meta = p_meta or _extract_file_meta_from_siblings(tree_items, mmproj_file)

    if m_meta is None or p_meta is None:
        missing = [n for n, meta in ((model_file, m_meta), (mmproj_file, p_meta)) if meta is None]
        raise ValueError(f"远端仓库缺少目标权重文件的 LFS SHA-256 信息：{', '.join(missing)}")
    return AsrModelTargetSpec(repo_id, commit, model_file, mmproj_file, m_meta[0], p_meta[0], m_meta[1], p_meta[1], "hf_latest")


def _remote_missing_local_state(remote: AsrModelTargetSpec) -> dict[str, Any]:
    total_bytes = remote.model_bytes + remote.mmproj_bytes
    size_label = format_byte_size(total_bytes)
    return _make_state(
        target=remote,
        state="available",
        ready=False,
        update_available=True,
        changed_files=["model", "mmproj"],
        download_bytes=total_bytes,
        download_size_label=size_label,
        message=f"HF 最新权重 ({remote.revision[:7]})，共约 {size_label}，可直接下载",
        active_summary="当前：尚未下载",
        can_update=True,
    )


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
        self._updating = False
        self._check_seq = 0
        self._remote_candidate: AsrModelTargetSpec | None = None
        self._remote_candidate_explicit = False
        self._candidate_gen = 0
        self._bg_refreshing = False
        self._bg_check_remote = False
        self._state = _make_state()

    @staticmethod
    def _default_trial_load(runtime_dir: Path, model_path: Path, mmproj_path: Path) -> None:
        from asr.moss_ggml_engine import MossGgmlEngine

        engine = MossGgmlEngine(runtime_dir=runtime_dir, model_path=model_path, mmproj_path=mmproj_path, gpu_device_index=0)
        engine.close()

    def _set_candidate_locked(self, candidate: AsrModelTargetSpec | None, explicit: bool) -> None:
        if self._remote_candidate is not candidate or self._remote_candidate_explicit != explicit:
            self._remote_candidate = candidate
            self._remote_candidate_explicit = explicit
            self._candidate_gen += 1

    def is_updating(self) -> bool:
        with self._lock:
            return self._updating or self._state["state"] in _BUSY_STATES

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
        threading.Thread(target=self._safe_bg_refresh, name="asr-model-status-refresh", daemon=True).start()

    def _safe_bg_refresh(self) -> None:
        try:
            self.refresh_local_status(allow_compute_hash=True, emit=True)
            with self._lock:
                do_remote, self._bg_check_remote = self._bg_check_remote, False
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
        matches_bundled = bool(active.model_sha256) and (active.model_sha256, active.mmproj_sha256) == (
            bundled.model_sha256,
            bundled.mmproj_sha256,
        )
        # Do not prompt offline downgrade of a manually installed HF pair until bundled weights advance.
        if (
            not explicit_remote
            and target.source == "bundled"
            and active.installed_via == "hf_manual"
            and active.superseded_bundled_pair == (bundled.model_sha256, bundled.mmproj_sha256)
        ):
            rev_short = active.revision[:7] if active.revision else "已安装"
            return _make_state(
                active=active,
                target=target,
                state="up_to_date",
                active_matches_bundled=matches_bundled,
                message=f"当前使用 HF 已安装权重 ({rev_short})",
                active_summary=f"当前：HF 已安装版本 ({rev_short})",
            )

        changed = [
            key
            for key, a_sha, t_sha in (
                ("model", active.model_sha256, target.model_sha256),
                ("mmproj", active.mmproj_sha256, target.mmproj_sha256),
            )
            if a_sha != t_sha
        ]
        if not changed:
            rev = active.revision or target.revision
            label = "推荐版本" if matches_bundled else "HF 最新版本"
            return _make_state(
                active=active,
                target=target,
                state="up_to_date",
                active_revision=rev,
                active_matches_bundled=matches_bundled,
                message=f"当前已是{label} ({rev[:7]})",
                active_summary=f"当前：{label} ({rev[:7]})",
            )

        dl_bytes = (target.model_bytes if "model" in changed else 0) + (target.mmproj_bytes if "mmproj" in changed else 0)
        size_label = format_byte_size(dl_bytes)
        desc = _CHANGE_LABELS.get(tuple(changed), "")
        rev_short = target.revision[:7]
        dismissed = target.pair_key in dismissed_pairs
        if target.source == "hf_latest":
            notice = f"检测到 HF 新版语音识别模型（{desc}，约 {size_label}），当前本地版本仍可正常使用。"
            summary = f"当前：本地权重（可更新至 HF {rev_short}）"
            msg = f"发现 HF 新版本 ({rev_short})：{desc}，需下载约 {size_label}"
        elif active.installed_via == "discovered" and not active.revision:
            notice = f"本地语音识别模型与本版本推荐权重不一致，可切换到推荐版本（{desc}，约 {size_label}），当前版本仍可正常使用。"
            summary = f"当前：本地权重（可切换至推荐版 {rev_short}）"
            msg = f"可切换到推荐权重 ({rev_short})：{desc}，约 {size_label}"
        else:
            notice = f"语音识别模型有新版本可用（{desc}，约 {size_label}），当前旧版仍可正常使用。"
            summary = f"当前：本地权重（可升级至推荐版 {rev_short}）"
            msg = f"有可用更新 ({rev_short})：{desc}，需下载约 {size_label}"

        return _make_state(
            active=active,
            target=target,
            state="available",
            update_available=True,
            dismissed=dismissed,
            show_sidebar_notice=(not dismissed) or explicit_remote,
            active_matches_bundled=matches_bundled,
            changed_files=changed,
            download_bytes=dl_bytes,
            download_size_label=size_label,
            message=msg,
            active_summary=summary,
            notice_summary=notice,
            can_update=True,
        )

    def refresh_local_status(
        self,
        *,
        allow_compute_hash: bool = True,
        max_sync_hash_bytes: int | None = None,
        emit: bool = False,
        _allow_while_updating: bool = False,
    ) -> dict[str, Any]:
        """Re-evaluate local active MOSS pair strictly offline without clobbering active downloads."""
        with self._lock:
            if (not _allow_while_updating and self._updating) or self._state["state"] in _BUSY_STATES:
                return dict(self._state)
            remote, remote_explicit, gen = self._remote_candidate, self._remote_candidate_explicit, self._candidate_gen

        snap = self.settings.current()
        active = inspect_local_asr_pair(
            self.paths, snap, allow_compute_hash=allow_compute_hash, max_sync_hash_bytes=max_sync_hash_bytes
        )
        if is_custom_asr_model(snap):
            next_state = _make_state(
                active=active,
                is_custom=True,
                active_installed_via="custom",
                message="当前使用自定义语音识别模型，已跳过自动版本提示。",
                active_summary="当前：自定义本地模型",
            )
        else:
            bundled = get_bundled_asr_spec()
            if active is None:
                if remote is not None:
                    next_state = _remote_missing_local_state(remote)
                else:
                    tot = bundled.model_bytes + bundled.mmproj_bytes
                    next_state = _make_state(
                        target=bundled,
                        changed_files=["model", "mmproj"],
                        download_bytes=tot,
                        download_size_label=format_byte_size(tot),
                        message="尚未下载语音识别模型，首次任务将自动下载推荐版本。",
                        active_summary="当前：尚未下载（首次任务自动获取推荐版）",
                    )
            elif not active.model_sha256 or not active.mmproj_sha256:
                self.start_background_refresh()
                next_state = _make_state(
                    active=active,
                    target=bundled,
                    message="正在核验本地模型版本...",
                    active_summary="当前：本地权重（已就绪）",
                )
            else:
                next_state = self._evaluate_against_target(
                    active,
                    remote or bundled,
                    read_dismissed_asr_pairs(self.paths),
                    explicit_remote=remote is not None and remote_explicit,
                )

        with self._lock:
            if (
                (not _allow_while_updating and self._updating)
                or self._state["state"] in _BUSY_STATES
                or (not next_state["is_custom"] and self._candidate_gen != gen)
            ):
                return dict(self._state)
            self._state.update(next_state)
            snap_out = dict(self._state)
        if emit:
            self._emit()
        return snap_out

    def check_hf_latest(self, *, background: bool = False) -> dict[str, Any]:
        """Check HuggingFace for the latest default MOSS weights."""
        if self.is_updating():
            return self.status()
        snap = self.settings.current()
        if background and snap.get("JAV_SUB_DISABLE_UPDATE_CHECK", False):
            return self.status()
        if is_custom_asr_model(snap):
            return self.status() if background else self.refresh_local_status(allow_compute_hash=True, emit=True)
        if background and inspect_local_asr_pair(self.paths, snap, allow_compute_hash=True) is None:
            return self.status()
        with self._lock:
            if self._updating or (
                background and (self._state["state"] == "checking" or self._remote_candidate_explicit)
            ):
                return dict(self._state)
            self._check_seq += 1
            check_seq = self._check_seq
            if not background:
                self._state.update(state="checking", message="正在检查 HuggingFace 最新模型权重...", error_detail="")
        if not background:
            self._emit()

        try:
            bundled = get_bundled_asr_spec()
            remote = fetch_hf_asr_latest(snap, repo_id=bundled.repo, model_file=bundled.model_file, mmproj_file=bundled.mmproj_file)
            if background and remote.pair_key == bundled.pair_key:
                return self.status()
            active = inspect_local_asr_pair(self.paths, snap, allow_compute_hash=True)
            if active is None:
                if background:
                    return self.status()
                evaluated = _remote_missing_local_state(remote)
            else:
                evaluated = self._evaluate_against_target(
                    active, remote, read_dismissed_asr_pairs(self.paths), explicit_remote=not background
                )
                if background and not evaluated["update_available"]:
                    return self.status()
            with self._lock:
                if (
                    self._updating
                    or check_seq != self._check_seq
                    or (background and self._remote_candidate_explicit)
                ):
                    return dict(self._state)
                keep = remote if evaluated["update_available"] else None
                self._set_candidate_locked(keep, (not background) and bool(keep))
                self._state.update(evaluated)
            self._emit()
        except Exception as exc:
            if background:
                logger.debug("Background HF ASR model update check skipped: %s", exc)
            else:
                msg, detail = format_network_error(exc, action="检查模型更新")
                with self._lock:
                    if self._updating or check_seq != self._check_seq:
                        return dict(self._state)
                    self._state.update(state="error", message=msg, error_detail=detail)
                self._emit()
        return self.status()

    def dismiss_current_update(self) -> dict[str, Any]:
        with self._lock:
            m_sha = str(self._state.get("target_model_sha256") or "").strip().lower()
            p_sha = str(self._state.get("target_mmproj_sha256") or "").strip().lower()
            if not m_sha or not p_sha:
                return dict(self._state)
            self._check_seq += 1
            self._set_candidate_locked(None, False)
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
            if self._updating:
                return dict(self._state)
            target = self._remote_candidate or get_bundled_asr_spec()
            cancel_ev = threading.Event()
            self._updating = True
            self._check_seq += 1
            self._cancel_event = cancel_ev
            self._state.update(state="downloading", progress=0.0, message="正在准备下载新版语音识别模型...", can_update=False)
        self._emit()
        try:
            threading.Thread(target=self._run_update_worker, args=(target, snap, cancel_ev), name="asr-model-updater", daemon=True).start()
        except BaseException:
            with self._lock:
                self._updating = False
                self._cancel_event = None
            raise
        return self.status()

    def cancel_update(self) -> dict[str, Any]:
        with self._lock:
            ev = self._cancel_event
        if ev is not None:
            ev.set()
        return self.status()

    def _finish_to_refreshed(self, message: str) -> None:
        with self._lock:
            self._state["state"] = "idle"
        self.refresh_local_status(allow_compute_hash=False, emit=False, _allow_while_updating=True)
        with self._lock:
            self._state["message"] = message
        self._emit()

    def _run_update_worker(self, target: AsrModelTargetSpec, snap: ConfigSnapshot, cancel_ev: threading.Event) -> None:
        bundled = get_bundled_asr_spec()
        try:
            existing = inspect_local_asr_pair(self.paths, snap, allow_compute_hash=True)

            def _on_prog(pct: float, msg: str) -> None:
                with self._lock:
                    self._state.update(state="downloading", progress=pct, message=msg)
                self._emit()

            m_path, p_path = _download_and_stage_pair(
                self.paths, snap, target, existing_pair=existing, cancel_event=cancel_ev, on_progress=_on_prog
            )
            if cancel_ev.is_set():
                raise JobCancelledError("模型更新已取消")

            matches_bundled = (target.model_sha256, target.mmproj_sha256) == (bundled.model_sha256, bundled.mmproj_sha256)
            if not matches_bundled:
                with self._lock:
                    self._state.update(state="verifying", progress=99.0, message="正在校验新权重与本地 CUDA 运行库兼容性...")
                self._emit()
                ok, reason = self._can_apply()
                if not ok:
                    raise AppError("MODEL_UPDATE_BLOCKED", reason)
                runtime_dir = ensure_llama_runtime(self.paths, snap, require_ggml_dlls=True, cancel_event=cancel_ev)
                with self.gpu.lease("asr", cancel_event=cancel_ev, timeout_s=60.0):
                    if self._evict_asr_worker is not None:
                        self._evict_asr_worker()
                    self._trial_loader(runtime_dir, m_path, p_path)
                if cancel_ev.is_set():
                    raise JobCancelledError("模型更新已取消")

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
                installed_via="bundled" if matches_bundled else "hf_manual",
                superseded_bundled_pair=(bundled.model_sha256, bundled.mmproj_sha256),
            )
            with self._lock:
                self._check_seq += 1
                self._set_candidate_locked(None, False)
            rev_short = target.revision[:7]
            self._finish_to_refreshed(f"语音识别模型已更新至 {rev_short}，下次任务自动生效")
            if self.event_bus is not None:
                self.event_bus.publish(AppEvent(kind="log", message=f"语音识别模型已更新至 {rev_short}（下次任务自动生效）", level="info"))
        except JobCancelledError:
            self._finish_to_refreshed("已取消模型更新，继续使用本地已有权重")
        except Exception as exc:
            msg, detail = format_network_error(exc, action="模型更新")
            with self._lock:
                self._state.update(
                    state="error",
                    progress=0.0,
                    message=f"{msg}（已保留原权重）",
                    error_detail=detail,
                    can_update=True,
                )
            self._emit()
        finally:
            with self._lock:
                self._updating = False
                self._cancel_event = None
