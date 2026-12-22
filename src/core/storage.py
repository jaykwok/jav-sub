"""Unified storage usage scanner and safe whitelist-based workspace cleaner."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr.cache import ASR_CACHE_DB_NAME, ASR_CACHE_SCHEMA
from core.hub import (
    OFFICIAL_RETIRED_HF_REPOS,
    delete_hub_obsolete_revisions,
    find_local_gguf_safe,
    repo_dir_slug,
    scan_hub_obsolete_revisions,
)
from core.model_updater import collect_asr_model_protection
from core.paths import (
    WorkspacePaths,
    has_reparse_point_between,
    is_reparse_point,
    is_safe_workspace_path,
    no_window_kwargs,
)
from core.settings import ConfigSnapshot
from llm.cache import LLM_CACHE_SCHEMA
from pipeline.publisher import GENERATION_MANIFEST_SCHEMA

logger = logging.getLogger(__name__)

LOG_RETENTION_DAYS = 7
_HEX2_RE = re.compile(r"^[0-9a-f]{2}$")
_HEX12_RE = re.compile(r"^[0-9a-f]{12}$")
_HEX24_RE = re.compile(r"^[0-9a-f]{24}$")
_HEX32_JSON_RE = re.compile(r"^[0-9a-f]{32}\.json$")
_HEX64_JSON_RE = re.compile(r"^[0-9a-f]{64}\.json$")
_GIT_REV_RE = re.compile(r"^[0-9a-f]{7,40}$")
_KNOWN_LOG_FILE_RE = re.compile(r"^.*\.(?:log|log\.\d+)$", re.IGNORECASE)
_RETIRED_CTC_ALIGNER_RE = re.compile(r"^ctc_aligner(?:[._][a-z0-9._-]+)?\.pt$", re.IGNORECASE)

_LEGACY_ASR_SCHEMAS = frozenset({"asr_result_cache_v1", "moss_asr_chunk_v1", "moss_asr_chunk_v2"})
_LEGACY_V1_STAGES = frozenset({"text", "final"})
_LLM_CACHE_SCHEMAS = frozenset({LLM_CACHE_SCHEMA, "llm_cue_cache_v1"})
_OUTPUT_MANIFEST_SCHEMAS = frozenset({GENERATION_MANIFEST_SCHEMA})
_OUTPUT_ARCHIVE_TOP_NAMES = frozenset({"latest.json", "generations"})

_FLAT_MODEL_WEIGHT_EXTS = frozenset({".safetensors", ".gguf", ".bin", ".pt", ".pth"})
_FLAT_MODEL_ALLOWED_EXTS = _FLAT_MODEL_WEIGHT_EXTS | frozenset({".json", ".tiktoken", ".model"})
_FLAT_MODEL_ALLOWED_NAMES = frozenset(
    {
        "readme.md",
        "readme_cn.md",
        "license",
        "license.txt",
        "license.md",
        "vocab.txt",
        "merges.txt",
        "added_tokens.json",
        "special_tokens_map.json",
        ".gitattributes",
        ".gitignore",
    }
)
_FLAT_MODEL_ALLOWED_META_DIRS = frozenset({".cache", ".huggingface"})

# Derived from the single official historical repo list in `core.hub`.
_OFFICIAL_RETIRED_FLAT_DIRS: frozenset[str] = frozenset(
    repo_dir_slug(repo).lower() for repo in OFFICIAL_RETIRED_HF_REPOS
)
_MOSS_FLAT_DIR_NAME = repo_dir_slug("jaykwok/MOSS-Transcribe-Diarize-JA-NSFW-GGUF").lower()


@dataclass(frozen=True)
class StorageCategorySpec:
    id: str
    group: str  # "recommended" | "advanced"
    label: str
    description: str
    default_checked: bool


STORAGE_CATEGORIES: tuple[StorageCategorySpec, ...] = (
    StorageCategorySpec(
        id="legacy_asr_cache",
        group="recommended",
        label="旧版废弃缓存",
        description="v1.0.x 与早期旧格式识别/翻译缓存，当前版本不再读取，可安全清理。",
        default_checked=True,
    ),
    StorageCategorySpec(
        id="temp_and_uv",
        group="recommended",
        label="临时文件与安装缓存",
        description="已完成任务的临时切片、uv 安装缓存及非待应用更新暂存（自动保留运行/暂停/失败任务音频）。",
        default_checked=True,
    ),
    StorageCategorySpec(
        id="old_logs",
        group="recommended",
        label="历史运行日志（7 天前）",
        description="清理 7 天前的任务与进程日志（仅限 .log 文件），保留近 7 天日志用于排错。",
        default_checked=True,
    ),
    StorageCategorySpec(
        id="asr_cache",
        group="advanced",
        label="现役识别缓存",
        description="当前版本的语音识别分块缓存（chunks.db 及旧 JSON）。清理后重跑相同视频需重新识别。",
        default_checked=False,
    ),
    StorageCategorySpec(
        id="llm_cache",
        group="advanced",
        label="翻译缓存",
        description="历史译文缓存。清理后重新翻译相同内容需重新调用模型，使用外部 API 时可能产生额外费用。",
        default_checked=False,
    ),
    StorageCategorySpec(
        id="failed_and_leftovers",
        group="advanced",
        label="失败任务音频与升级备份",
        description="失败任务保留的提取音频及升级移出的旧源码备份。清理后失败任务重试需重新提取音频。",
        default_checked=False,
    ),
    StorageCategorySpec(
        id="outputs",
        group="advanced",
        label="历史任务归档",
        description="仅清理软件内部归档副本（自动保留未完成/导出失败任务与含自定义文件的目录），不影响已导出 .srt。",
        default_checked=False,
    ),
)

VALID_STORAGE_CATEGORY_IDS: frozenset[str] = frozenset(spec.id for spec in STORAGE_CATEGORIES)


@dataclass(frozen=True)
class StorageProtection:
    protected_tmp_ids: frozenset[str] = frozenset()
    failed_tmp_ids: frozenset[str] = frozenset()
    protected_output_dirs: frozenset[str] = frozenset()
    model_protection_ok: bool = True
    model_protection_reason: str = ""
    protected_model_files: frozenset[Path] = frozenset()
    protected_hf_repos: frozenset[str] = frozenset()
    active_asr_in_managed: bool = False
    active_asr_present: bool = False


@dataclass(frozen=True)
class ObsoleteModelItem:
    item_id: str
    kind: str  # "asr_managed" | "hub" | "flat"
    label: str
    size_bytes: int
    file_count: int
    path: Path | None = None
    repo_id: str = ""
    commit_hash: str = ""


def format_storage_size(num_bytes: int) -> str:
    size = max(0, int(num_bytes))
    for threshold, suffix, fmt in (
        (1024**3, "GB", ".2f"),
        (1024**2, "MB", ".1f"),
        (1024, "KB", ".0f"),
    ):
        if size >= threshold:
            return f"{size / threshold:{fmt}} {suffix}"
    return f"{size} B"


def _scan_tree_lstat(root: Path, *, workspace_root: Path) -> tuple[int, int]:
    """Count `(logical_bytes, file_count)` without following symlinks/junctions or escaping workspace."""
    if not root.exists() or has_reparse_point_between(root, workspace_root=workspace_root):
        return (0, 0)
    if root.is_file():
        try:
            return (int(os.lstat(root).st_size), 1)
        except OSError:
            return (0, 0)
    total_bytes = 0
    total_files = 0
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if is_reparse_point(ep):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(ep)
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            total_bytes += int(st.st_size)
                            total_files += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return (total_bytes, total_files)


def _delete_file_safe(
    target: Path,
    *,
    allowed_root: Path,
    workspace_root: Path,
) -> tuple[int, int, int]:
    if not target.exists():
        return (0, 0, 0)
    if not is_safe_workspace_path(target, allowed_root=allowed_root, workspace_root=workspace_root):
        return (0, 0, 1)
    try:
        size = int(os.lstat(target).st_size)
        target.unlink()
        return (size, 1, 0)
    except OSError:
        return (0, 0, 1)


def _delete_tree_safe(
    target: Path,
    *,
    allowed_root: Path,
    workspace_root: Path,
    remove_root: bool,
) -> tuple[int, int, int]:
    """Stream-delete regular files & emptied dirs without loading huge directories into memory."""
    if not target.exists():
        return (0, 0, 0)
    if not is_safe_workspace_path(target, allowed_root=allowed_root, workspace_root=workspace_root):
        return (0, 0, 1)
    if target.is_file():
        return _delete_file_safe(target, allowed_root=allowed_root, workspace_root=workspace_root)

    freed_bytes = 0
    deleted_files = 0
    skipped_files = 0
    dirs_to_prune: list[Path] = []
    stack: list[Path] = [target]

    while stack:
        current = stack.pop()
        if current != target or remove_root:
            dirs_to_prune.append(current)
        try:
            with os.scandir(current) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if is_reparse_point(ep):
                        skipped_files += 1
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(ep)
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            try:
                                ep.unlink()
                                freed_bytes += int(st.st_size)
                                deleted_files += 1
                            except OSError:
                                skipped_files += 1
                    except OSError:
                        skipped_files += 1
        except OSError:
            skipped_files += 1

    for d in reversed(dirs_to_prune):
        try:
            d.rmdir()
        except OSError:
            pass
    return (freed_bytes, deleted_files, skipped_files)


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or is_reparse_point(path):
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _json_schema_in(data: dict[str, Any] | None, allowed: frozenset[str]) -> bool:
    if not isinstance(data, dict):
        return False
    schema = data.get("schema")
    return isinstance(schema, str) and schema in allowed


def _classify_legacy12_signature_json(path: Path) -> str:
    """Return `'valid'` for v1.0.x ASR signature, `'missing'` if absent, `'reject'` for foreign/corrupt files."""
    if not path.exists():
        return "missing"
    data = _read_json_dict(path)
    if data is None:
        return "reject"
    schema = data.get("schema")
    stage = data.get("stage")
    if isinstance(schema, str) and schema == "asr_result_cache_v1" and isinstance(stage, str) and stage in _LEGACY_V1_STAGES:
        return "valid"
    return "reject"


def _sample_asr_dir_schema(sig_dir: Path, *, nested_buckets: bool) -> str | None:
    """Inspect up to 3 hash-named JSON entries in an ASR cache dir to identify its schema string."""
    checked = 0
    try:
        if not nested_buckets:
            with os.scandir(sig_dir) as it:
                for entry in it:
                    if not _HEX64_JSON_RE.fullmatch(entry.name.lower()):
                        continue
                    data = _read_json_dict(Path(entry.path))
                    checked += 1
                    if data and isinstance(data.get("schema"), str):
                        return str(data["schema"])
                    if checked >= 3:
                        break
            return None

        with os.scandir(sig_dir) as it:
            for bucket in it:
                if not _HEX2_RE.fullmatch(bucket.name.lower()):
                    continue
                bp = Path(bucket.path)
                if is_reparse_point(bp) or not bucket.is_dir(follow_symlinks=False):
                    continue
                with os.scandir(bp) as bit:
                    for entry in bit:
                        if not _HEX64_JSON_RE.fullmatch(entry.name.lower()):
                            continue
                        data = _read_json_dict(Path(entry.path))
                        checked += 1
                        if data and isinstance(data.get("schema"), str):
                            return str(data["schema"])
                        if checked >= 3:
                            return None
    except OSError:
        return None
    return None


def _classify_asr_cache_subdirs(
    asr_dir: Path,
    *,
    workspace_root: Path,
) -> tuple[list[tuple[Path, str]], list[Path]]:
    """Classify `cache/asr/` subdirs into `([(legacy_dir, mode)], [active_v11_dir])`, skipping unknown entries."""
    legacy_dirs: list[tuple[Path, str]] = []
    active_json_dirs: list[Path] = []
    if not asr_dir.is_dir() or has_reparse_point_between(asr_dir, workspace_root=workspace_root):
        return (legacy_dirs, active_json_dirs)
    try:
        entries = sorted(os.scandir(asr_dir), key=lambda e: e.name)
    except OSError:
        return (legacy_dirs, active_json_dirs)

    for entry in entries:
        ep = Path(entry.path)
        if is_reparse_point(ep) or not entry.is_dir(follow_symlinks=False):
            continue
        name = entry.name.lower()
        if _HEX12_RE.fullmatch(name):
            sig_state = _classify_legacy12_signature_json(ep / "signature.json")
            if sig_state == "valid":
                legacy_dirs.append((ep, "legacy12_asr"))
                continue
            if sig_state == "reject":
                continue
            sample_schema = _sample_asr_dir_schema(ep, nested_buckets=False)
            if isinstance(sample_schema, str) and sample_schema in _LEGACY_ASR_SCHEMAS:
                legacy_dirs.append((ep, "legacy12_asr"))
            continue

        if _HEX24_RE.fullmatch(name):
            sample_schema = _sample_asr_dir_schema(ep, nested_buckets=True)
            if isinstance(sample_schema, str) and sample_schema in _LEGACY_ASR_SCHEMAS:
                legacy_dirs.append((ep, "bucket_asr"))
            elif isinstance(sample_schema, str) and sample_schema == ASR_CACHE_SCHEMA:
                active_json_dirs.append(ep)
            else:
                # Empty leftover 24-hex dir after lazy SQLite migration removed its JSONs.
                has_any_file = False
                has_unknown_child = False
                try:
                    with os.scandir(ep) as it:
                        for child in it:
                            cp = Path(child.path)
                            if is_reparse_point(cp):
                                has_unknown_child = True
                                break
                            if child.is_dir(follow_symlinks=False) and _HEX2_RE.fullmatch(child.name.lower()):
                                if any(cp.iterdir()):
                                    has_any_file = True
                                    break
                            else:
                                has_unknown_child = True
                                break
                except OSError:
                    has_unknown_child = True
                if not has_any_file and not has_unknown_child:
                    active_json_dirs.append(ep)
    return (legacy_dirs, active_json_dirs)


def _collect_verified_output_archive_files(
    candidate: Path,
    *,
    workspace_root: Path,
) -> tuple[list[Path], list[Path]] | None:
    """Verify `outputs/<dir>` strictly matches v1.1.x archive manifest; return `(files_to_delete, dirs_to_prune)` or None."""
    if not candidate.is_dir() or has_reparse_point_between(candidate, workspace_root=workspace_root):
        return None
    try:
        entries = list(os.scandir(candidate))
    except OSError:
        return None
    if not entries:
        return None

    names: set[str] = set()
    for entry in entries:
        ep = Path(entry.path)
        if is_reparse_point(ep):
            return None
        names.add(entry.name)
    if not names.issubset(_OUTPUT_ARCHIVE_TOP_NAMES):
        return None

    files_to_delete: list[Path] = []
    dirs_to_prune: list[Path] = []
    has_valid_marker = False

    if "latest.json" in names:
        latest_path = candidate / "latest.json"
        latest = _read_json_dict(latest_path)
        if latest is None:
            return None
        manifest_obj = latest.get("manifest")
        if not isinstance(latest.get("generation"), str) or not _json_schema_in(manifest_obj, _OUTPUT_MANIFEST_SCHEMAS):
            return None
        files_to_delete.append(latest_path)
        has_valid_marker = True

    if "generations" in names:
        gen_root = candidate / "generations"
        if not gen_root.is_dir() or is_reparse_point(gen_root):
            return None
        try:
            gen_children = list(os.scandir(gen_root))
        except OSError:
            return None
        for g_entry in gen_children:
            gp = Path(g_entry.path)
            if is_reparse_point(gp) or not g_entry.is_dir(follow_symlinks=False):
                return None
            if not g_entry.name.startswith("gen-"):
                return None
            manifest = _read_json_dict(gp / "manifest.json")
            if not _json_schema_in(manifest, _OUTPUT_MANIFEST_SCHEMAS):
                return None
            raw_files = manifest.get("files") if manifest else None
            if not isinstance(raw_files, dict) or not raw_files:
                return None
            allowed_names: set[str] = {"manifest.json"}
            for fname in raw_files.keys():
                if not isinstance(fname, str) or not fname or "/" in fname or "\\" in fname or fname in (".", ".."):
                    return None
                allowed_names.add(fname)
            try:
                with os.scandir(gp) as git:
                    for f_entry in git:
                        fp = Path(f_entry.path)
                        if is_reparse_point(fp) or not f_entry.is_file(follow_symlinks=False):
                            return None
                        if f_entry.name not in allowed_names:
                            return None
                        files_to_delete.append(fp)
            except OSError:
                return None
            dirs_to_prune.append(gp)
            has_valid_marker = True
        dirs_to_prune.append(gen_root)

    if not has_valid_marker:
        return None
    dirs_to_prune.append(candidate)
    return (files_to_delete, dirs_to_prune)


def _is_cleanable_flat_model_dir(candidate: Path, *, workspace_root: Path) -> bool:
    """Verify a retired flat model directory contains real model assets and zero unknown user files."""
    if not candidate.is_dir() or has_reparse_point_between(candidate, workspace_root=workspace_root):
        return False
    has_weight_asset = False
    stack: list[Path] = [candidate]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if is_reparse_point(ep):
                        return False
                    low = entry.name.lower()
                    if entry.is_dir(follow_symlinks=False):
                        if current == candidate and low in _FLAT_MODEL_ALLOWED_META_DIRS:
                            stack.append(ep)
                            continue
                        if current != candidate:
                            stack.append(ep)
                            continue
                        return False
                    if not entry.is_file(follow_symlinks=False):
                        return False
                    if current != candidate:
                        continue
                    ext = Path(low).suffix
                    if ext in _FLAT_MODEL_WEIGHT_EXTS:
                        has_weight_asset = True
                    elif ext not in _FLAT_MODEL_ALLOWED_EXTS and low not in _FLAT_MODEL_ALLOWED_NAMES:
                        return False
        except OSError:
            return False
    return has_weight_asset


def _normalize_path_set(paths_set: frozenset[Path] | set[Path]) -> set[str]:
    out: set[str] = set()
    for p in paths_set:
        out.add(str(p).lower())
        try:
            out.add(str(p.resolve()).lower())
        except OSError:
            pass
    return out


def build_storage_protection(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    *,
    config_error: str = "",
    protected_tmp_ids: set[str] | frozenset[str] = frozenset(),
    failed_tmp_ids: set[str] | frozenset[str] = frozenset(),
    protected_output_dirs: set[str] | frozenset[str] = frozenset(),
    extra_protected_model_files: set[Path] | frozenset[Path] = frozenset(),
) -> StorageProtection:
    """Build complete fail-closed protection set for storage scanning and cleanup."""
    if str(config_error or "").strip():
        return StorageProtection(
            protected_tmp_ids=frozenset(protected_tmp_ids),
            failed_tmp_ids=frozenset(failed_tmp_ids),
            protected_output_dirs=frozenset(protected_output_dirs),
            model_protection_ok=False,
            model_protection_reason="配置文件读取异常，已暂禁未使用的模型清理以防误删。",
            protected_model_files=frozenset(extra_protected_model_files),
            protected_hf_repos=frozenset(),
            active_asr_in_managed=False,
            active_asr_present=False,
        )

    asr_prot = collect_asr_model_protection(paths, snapshot)
    ok = bool(asr_prot["ok"])
    reason = str(asr_prot.get("reason") or "")
    protected_files: set[Path] = set(asr_prot.get("protected_files") or set())
    protected_files.update(extra_protected_model_files)
    active_in_managed = bool(asr_prot.get("active_in_managed"))
    active_asr = asr_prot.get("active_pair")

    protected_repos: set[str] = set()
    asr_repo = str(snapshot.get("ASR_MODEL_REPO", "") or "").strip()
    if asr_repo and not active_in_managed:
        protected_repos.add(asr_repo.lower())

    llm_repo = str(snapshot.get("LLAMACPP_MODEL_REPO", "") or "").strip()
    llm_file = str(snapshot.get("LLAMACPP_MODEL_FILE", "") or "").strip()
    llm_explicit = str(snapshot.raw("LLAMACPP_GGUF_PATH", "") or "").strip()
    if llm_repo:
        protected_repos.add(llm_repo.lower())
    if llm_explicit:
        cand = Path(llm_explicit).expanduser()
        if not cand.is_absolute():
            cand = paths.root / cand
        try:
            res = cand.resolve()
        except OSError:
            ok = False
            reason = reason or "自定义翻译模型路径无法解析，已暂禁未使用的模型清理。"
        else:
            if not res.is_file():
                ok = False
                reason = reason or "自定义翻译模型文件不存在，已暂禁未使用的模型清理。"
            else:
                protected_files.add(cand)
                protected_files.add(res)

    if ok and llm_repo and llm_file:
        llm_path, llm_ok = find_local_gguf_safe(paths, llm_repo, llm_file, llm_explicit)
        if not llm_ok:
            ok = False
            reason = reason or "无法解析当前翻译模型路径，已暂禁未使用的模型清理。"
        elif llm_path is not None:
            protected_files.add(llm_path)
            try:
                protected_files.add(llm_path.resolve())
            except OSError:
                pass

    return StorageProtection(
        protected_tmp_ids=frozenset(protected_tmp_ids),
        failed_tmp_ids=frozenset(failed_tmp_ids),
        protected_output_dirs=frozenset(protected_output_dirs),
        model_protection_ok=ok,
        model_protection_reason=reason,
        protected_model_files=frozenset(protected_files),
        protected_hf_repos=frozenset(protected_repos),
        active_asr_in_managed=active_in_managed,
        active_asr_present=active_asr is not None,
    )


def _is_managed_weight_filename(name: str) -> bool:
    low = name.lower()
    return low.endswith(".gguf") or low.endswith(".gguf.part") or low.endswith(".part")


def _scan_obsolete_models(
    paths: WorkspacePaths,
    protection: StorageProtection,
) -> tuple[list[ObsoleteModelItem], str]:
    """Enumerate unused managed/retired model weights strictly excluding active & unknown user files."""
    if not protection.model_protection_ok:
        return ([], protection.model_protection_reason)
    if not paths.models_dir.is_dir() or has_reparse_point_between(paths.models_dir, workspace_root=paths.root):
        return ([], "")

    protected_norm = _normalize_path_set(protection.protected_model_files)
    items: list[ObsoleteModelItem] = []

    def _is_protected_file(p: Path) -> bool:
        if str(p).lower() in protected_norm:
            return True
        try:
            return str(p.resolve()).lower() in protected_norm
        except OSError:
            return True

    # 1. `models/asr-managed/`: strictly valid git-rev subdirs and `.gguf`/`.part` files, protected per-file.
    managed_root = paths.models_dir / "asr-managed"
    if managed_root.is_dir() and not has_reparse_point_between(managed_root, workspace_root=paths.root):
        try:
            managed_entries = sorted(os.scandir(managed_root), key=lambda e: e.name)
        except OSError:
            managed_entries = []
        for entry in managed_entries:
            ep = Path(entry.path)
            if is_reparse_point(ep):
                continue
            if entry.is_file(follow_symlinks=False):
                if not entry.name.lower().endswith(".part"):
                    continue
                if _is_protected_file(ep):
                    continue
                sz = int(entry.stat(follow_symlinks=False).st_size)
                items.append(
                    ObsoleteModelItem(
                        item_id=f"asr-managed:{entry.name}",
                        kind="asr_managed",
                        label=f"语音模型未完成下载 ({entry.name})",
                        size_bytes=sz,
                        file_count=1,
                        path=ep,
                    )
                )
                continue

            if not entry.is_dir(follow_symlinks=False):
                continue
            if not _GIT_REV_RE.fullmatch(entry.name.lower()):
                continue

            rev_weight_files: list[Path] = []
            has_protected_or_unknown = False
            try:
                with os.scandir(ep) as it:
                    for sub in it:
                        sp = Path(sub.path)
                        if is_reparse_point(sp) or not sub.is_file(follow_symlinks=False):
                            has_protected_or_unknown = True
                            continue
                        if not _is_managed_weight_filename(sub.name):
                            has_protected_or_unknown = True
                            continue
                        if _is_protected_file(sp):
                            has_protected_or_unknown = True
                        else:
                            rev_weight_files.append(sp)
            except OSError:
                has_protected_or_unknown = True

            if not protection.active_asr_present:
                rev_weight_files = [f for f in rev_weight_files if f.name.lower().endswith(".part")]
                has_protected_or_unknown = True
            if not rev_weight_files:
                continue

            if not has_protected_or_unknown:
                total_sz = sum(int(os.lstat(f).st_size) for f in rev_weight_files if f.exists())
                short_rev = entry.name[:7]
                items.append(
                    ObsoleteModelItem(
                        item_id=f"asr-managed:{entry.name}",
                        kind="asr_managed",
                        label=f"MOSS 历史权重 ({short_rev})",
                        size_bytes=total_sz,
                        file_count=len(rev_weight_files),
                        path=ep,
                    )
                )
            else:
                for unused in sorted(rev_weight_files, key=lambda p: p.name):
                    try:
                        rel = unused.relative_to(managed_root).as_posix()
                        sz = int(os.lstat(unused).st_size)
                    except OSError:
                        continue
                    items.append(
                        ObsoleteModelItem(
                            item_id=f"asr-managed:{rel}",
                            kind="asr_managed",
                            label=f"MOSS 历史权重文件 ({entry.name[:7]}/{unused.name})",
                            size_bytes=sz,
                            file_count=1,
                            path=unused,
                        )
                    )

    # 2. `models/hub/`: strictly exact official managed HF repos via huggingface_hub.scan_cache_dir().
    hub_items, hub_ok = scan_hub_obsolete_revisions(
        paths.models_dir / "hub",
        workspace_root=paths.root,
        protected_files=set(protection.protected_model_files),
        protected_repo_ids=set(protection.protected_hf_repos),
    )
    disabled_reason = ""
    if not hub_ok:
        disabled_reason = "读取 HuggingFace 模型缓存失败，已跳过 Hub 缓存项。"
    else:
        for hitem in hub_items:
            items.append(
                ObsoleteModelItem(
                    item_id=hitem.item_id,
                    kind="hub",
                    label=hitem.label,
                    size_bytes=hitem.size_bytes,
                    file_count=hitem.file_count,
                    path=hitem.repo_path,
                    repo_id=hitem.repo_id,
                    commit_hash=hitem.commit_hash,
                )
            )

    # 3. `models/` root: strictly derived from the exact official historical repo list + known CTC aligner `.pt`.
    try:
        top_entries = sorted(os.scandir(paths.models_dir), key=lambda e: e.name)
    except OSError:
        top_entries = []
    for entry in top_entries:
        ep = Path(entry.path)
        if is_reparse_point(ep):
            continue
        low = entry.name.lower()
        is_retired_flat_dir = entry.is_dir(follow_symlinks=False) and low in _OFFICIAL_RETIRED_FLAT_DIRS
        is_retired_ctc_file = entry.is_file(follow_symlinks=False) and bool(_RETIRED_CTC_ALIGNER_RE.fullmatch(low))
        is_superseded_moss_flat = (
            entry.is_dir(follow_symlinks=False)
            and low == _MOSS_FLAT_DIR_NAME
            and protection.active_asr_in_managed
        )
        if not (is_retired_flat_dir or is_retired_ctc_file or is_superseded_moss_flat):
            continue
        if ep.is_dir() and not _is_cleanable_flat_model_dir(ep, workspace_root=paths.root):
            continue
        if _is_protected_file(ep):
            continue
        try:
            prefix = str(ep.resolve()).lower().rstrip("\\/") + os.sep
            if any(p.startswith(prefix) for p in protected_norm):
                continue
        except OSError:
            continue
        sz, fcount = _scan_tree_lstat(ep, workspace_root=paths.root)
        if sz <= 0 and fcount <= 0:
            continue
        label = (
            f"MOSS 旧平铺目录 ({entry.name})"
            if is_superseded_moss_flat
            else (f"旧版对齐权重 ({entry.name})" if ep.is_file() else f"旧版模型目录 ({entry.name})")
        )
        items.append(
            ObsoleteModelItem(
                item_id=f"flat:{entry.name}",
                kind="flat",
                label=label,
                size_bytes=sz,
                file_count=fcount,
                path=ep,
            )
        )

    items.sort(key=lambda it: (-it.size_bytes, it.label.lower()))
    return (items, disabled_reason)


@dataclass(frozen=True)
class _ScopedRule:
    path: Path
    allowed_root: Path
    mode: str  # "all_keep_root" | "all_rm_root" | "legacy12_asr" | "bucket_asr" | "llm_cache" | "output_archive" | "old_logs" | "uv_cache"


def _is_ceiling_json_file(path: Path) -> bool:
    if not path.is_file() or is_reparse_point(path):
        return False
    try:
        if path.stat().st_size > 256 * 1024:
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and all(
            isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
            for k, v in data.items()
        )
    except (OSError, ValueError):
        return False


@dataclass(frozen=True)
class _CategoryPlan:
    rules: tuple[_ScopedRule, ...] = ()
    extra_files: tuple[tuple[Path, Path], ...] = ()  # (file_path, allowed_root)


def _find_local_uv(paths: WorkspacePaths) -> Path | None:
    """Locate an existing local `uv` executable matching `bootstrap.py` search order without downloading."""
    exe_name = "uv.exe" if os.name == "nt" else "uv"
    for cand in (paths.root / exe_name, paths.bin_dir / exe_name):
        if cand.is_file() and not is_reparse_point(cand):
            return cand
    found = shutil.which("uv")
    return Path(found) if found else None


def _run_scoped_rule(
    rule: _ScopedRule,
    *,
    paths: WorkspacePaths,
    cutoff_ts: float,
    execute: bool,
) -> tuple[int, int, int]:
    """Unified streaming scanner & cleaner for a single scoped rule (returns `(bytes, files, skipped)`)."""
    target = rule.path
    if not target.exists():
        return (0, 0, 0)
    if not is_safe_workspace_path(target, allowed_root=rule.allowed_root, workspace_root=paths.root):
        return (0, 0, 1 if execute else 0)

    mode = rule.mode
    if mode in ("all_keep_root", "all_rm_root"):
        if not execute:
            b, c = _scan_tree_lstat(target, workspace_root=paths.root)
            return (b, c, 0)
        return _delete_tree_safe(
            target,
            allowed_root=rule.allowed_root,
            workspace_root=paths.root,
            remove_root=(mode == "all_rm_root"),
        )

    if mode == "uv_cache":
        def _scan_uv_contents() -> tuple[int, int]:
            b, c = _scan_tree_lstat(target, workspace_root=paths.root)
            lock_file = target / ".lock"
            if lock_file.is_file() and not is_reparse_point(lock_file):
                try:
                    b = max(0, b - int(os.lstat(lock_file).st_size))
                    c = max(0, c - 1)
                except OSError:
                    pass
            return (b, c)

        before_b, before_c = _scan_uv_contents()
        if not execute:
            return (before_b, before_c, 0)
        if before_b == 0 and before_c == 0:
            return (0, 0, 0)
        uv_bin = _find_local_uv(paths)
        if uv_bin is None:
            logger.warning("未找到本地 uv 可执行文件，已跳过 cache/uv 清理。")
            return (0, 0, max(1, before_c))
        try:
            res = subprocess.run(
                [str(uv_bin), "cache", "clean", "--cache-dir", str(target.resolve())],
                cwd=str(paths.root),
                timeout=60,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                **no_window_kwargs(),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("执行 uv cache clean 失败，已跳过 cache/uv：%s", exc)
            return (0, 0, max(1, before_c))
        if res.returncode != 0:
            logger.warning("uv cache clean 返回非零退出码 %s，已跳过 cache/uv。", res.returncode)
            return (0, 0, max(1, before_c))
        after_b, after_c = _scan_uv_contents()
        return (max(0, before_b - after_b), max(0, before_c - after_c), 0)

    if mode == "legacy12_asr":
        total_b = 0
        total_c = 0
        skipped = 0
        try:
            with os.scandir(target) as it:
                for entry in it:
                    ep = Path(entry.path)
                    if is_reparse_point(ep) or not entry.is_file(follow_symlinks=False):
                        continue
                    low = entry.name.lower()
                    if low != "signature.json" and not _HEX64_JSON_RE.fullmatch(low):
                        continue
                    try:
                        sz = int(entry.stat(follow_symlinks=False).st_size)
                    except OSError:
                        if execute:
                            skipped += 1
                        continue
                    if not execute:
                        total_b += sz
                        total_c += 1
                    else:
                        try:
                            ep.unlink()
                            total_b += sz
                            total_c += 1
                        except OSError:
                            skipped += 1
        except OSError:
            if execute:
                skipped += 1
        if execute:
            try:
                target.rmdir()
            except OSError:
                pass
        return (total_b, total_c, skipped)

    if mode == "bucket_asr":
        total_b = 0
        total_c = 0
        skipped = 0
        bucket_dirs: list[Path] = []
        try:
            with os.scandir(target) as it:
                for bucket in it:
                    bp = Path(bucket.path)
                    if is_reparse_point(bp) or not bucket.is_dir(follow_symlinks=False):
                        continue
                    if not _HEX2_RE.fullmatch(bucket.name.lower()):
                        continue
                    bucket_dirs.append(bp)
                    try:
                        with os.scandir(bp) as bit:
                            for entry in bit:
                                ep = Path(entry.path)
                                if is_reparse_point(ep) or not entry.is_file(follow_symlinks=False):
                                    continue
                                if not _HEX64_JSON_RE.fullmatch(entry.name.lower()):
                                    continue
                                try:
                                    sz = int(entry.stat(follow_symlinks=False).st_size)
                                except OSError:
                                    if execute:
                                        skipped += 1
                                    continue
                                if not execute:
                                    total_b += sz
                                    total_c += 1
                                else:
                                    try:
                                        ep.unlink()
                                        total_b += sz
                                        total_c += 1
                                    except OSError:
                                        skipped += 1
                    except OSError:
                        if execute:
                            skipped += 1
        except OSError:
            if execute:
                skipped += 1
        if execute:
            for bp in bucket_dirs:
                try:
                    bp.rmdir()
                except OSError:
                    pass
            try:
                target.rmdir()
            except OSError:
                pass
        return (total_b, total_c, skipped)

    if mode == "llm_cache":
        total_b = 0
        total_c = 0
        skipped = 0
        bucket_dirs = []
        try:
            with os.scandir(target) as it:
                for bucket in it:
                    bp = Path(bucket.path)
                    if is_reparse_point(bp) or not bucket.is_dir(follow_symlinks=False):
                        continue
                    if not _HEX2_RE.fullmatch(bucket.name.lower()):
                        continue
                    bucket_dirs.append(bp)
                    try:
                        with os.scandir(bp) as bit:
                            for entry in bit:
                                ep = Path(entry.path)
                                if is_reparse_point(ep) or not entry.is_file(follow_symlinks=False):
                                    continue
                                if not _HEX32_JSON_RE.fullmatch(entry.name.lower()):
                                    continue
                                data = _read_json_dict(ep)
                                if not _json_schema_in(data, _LLM_CACHE_SCHEMAS):
                                    continue
                                try:
                                    sz = int(entry.stat(follow_symlinks=False).st_size)
                                except OSError:
                                    if execute:
                                        skipped += 1
                                    continue
                                if not execute:
                                    total_b += sz
                                    total_c += 1
                                else:
                                    try:
                                        ep.unlink()
                                        total_b += sz
                                        total_c += 1
                                    except OSError:
                                        skipped += 1
                    except OSError:
                        if execute:
                            skipped += 1
        except OSError:
            if execute:
                skipped += 1
        if execute:
            for bp in bucket_dirs:
                try:
                    bp.rmdir()
                except OSError:
                    pass
        return (total_b, total_c, skipped)

    if mode == "output_archive":
        verified = _collect_verified_output_archive_files(target, workspace_root=paths.root)
        if verified is None:
            return (0, 0, 1 if execute else 0)
        files_to_delete, dirs_to_prune = verified
        total_b = 0
        total_c = 0
        skipped = 0
        for fp in files_to_delete:
            if not execute:
                try:
                    total_b += int(os.lstat(fp).st_size)
                    total_c += 1
                except OSError:
                    pass
            else:
                b, c, s = _delete_file_safe(fp, allowed_root=rule.allowed_root, workspace_root=paths.root)
                total_b += b
                total_c += c
                skipped += s
        if execute:
            for d in dirs_to_prune:
                try:
                    d.rmdir()
                except OSError:
                    pass
        return (total_b, total_c, skipped)

    if mode == "old_logs":
        total_b = 0
        total_c = 0
        skipped = 0
        sub_dirs: list[Path] = []
        stack: list[Path] = [target]
        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as it:
                    for entry in it:
                        ep = Path(entry.path)
                        if is_reparse_point(ep):
                            continue
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(ep)
                                if current != target or entry.name.lower() != "jobs":
                                    sub_dirs.append(ep)
                            elif entry.is_file(follow_symlinks=False):
                                if not _KNOWN_LOG_FILE_RE.fullmatch(entry.name):
                                    continue
                                st = entry.stat(follow_symlinks=False)
                                if st.st_mtime >= cutoff_ts:
                                    continue
                                if not execute:
                                    total_b += int(st.st_size)
                                    total_c += 1
                                else:
                                    try:
                                        ep.unlink()
                                        total_b += int(st.st_size)
                                        total_c += 1
                                    except OSError:
                                        skipped += 1
                        except OSError:
                            if execute:
                                skipped += 1
            except OSError:
                if execute:
                    skipped += 1
        if execute:
            for sd in reversed(sub_dirs):
                try:
                    sd.rmdir()
                except OSError:
                    pass
        return (total_b, total_c, skipped)

    return (0, 0, 0)


def _build_category_plans(
    paths: WorkspacePaths,
    protection: StorageProtection,
) -> dict[str, _CategoryPlan]:
    """Single source of truth mapping each category ID to its exact workspace-safe scoped rules."""
    legacy_asr_dirs, active_asr_json_dirs = _classify_asr_cache_subdirs(
        paths.asr_cache_dir,
        workspace_root=paths.root,
    )

    # 1. legacy_asr_cache (retired v1.0.x/early v1.1.x ASR JSON + retired LLM ceiling files)
    legacy_rules = tuple(_ScopedRule(d, paths.asr_cache_dir, mode) for d, mode in legacy_asr_dirs)
    legacy_extra_files: list[tuple[Path, Path]] = []
    llm_safe = paths.llm_cache_dir.is_dir() and not has_reparse_point_between(
        paths.llm_cache_dir, workspace_root=paths.root
    )
    if llm_safe:
        for legacy_name in ("max_output_tokens.json", "translation_max_tokens.json"):
            cand = paths.llm_cache_dir / legacy_name
            if _is_ceiling_json_file(cand):
                legacy_extra_files.append((cand, paths.llm_cache_dir))

    # 2. temp_and_uv
    temp_rules: list[_ScopedRule] = []
    if paths.chunks_tmp_dir.is_dir() and not has_reparse_point_between(paths.chunks_tmp_dir, workspace_root=paths.root):
        temp_rules.append(_ScopedRule(paths.chunks_tmp_dir, paths.chunks_tmp_dir, "all_keep_root"))
    if paths.jobs_tmp_dir.is_dir() and not has_reparse_point_between(paths.jobs_tmp_dir, workspace_root=paths.root):
        keep_tmp = protection.protected_tmp_ids | protection.failed_tmp_ids
        try:
            for entry in sorted(os.scandir(paths.jobs_tmp_dir), key=lambda e: e.name):
                ep = Path(entry.path)
                if is_reparse_point(ep) or entry.name in keep_tmp:
                    continue
                temp_rules.append(_ScopedRule(ep, paths.jobs_tmp_dir, "all_rm_root"))
        except OSError:
            pass
    pending_update = paths.updates_tmp_dir / "pending-update.json"
    if (
        paths.updates_tmp_dir.is_dir()
        and not has_reparse_point_between(paths.updates_tmp_dir, workspace_root=paths.root)
        and not pending_update.exists()
    ):
        temp_rules.append(_ScopedRule(paths.updates_tmp_dir, paths.updates_tmp_dir, "all_keep_root"))
    if paths.uv_cache_dir.is_dir() and not has_reparse_point_between(paths.uv_cache_dir, workspace_root=paths.root):
        temp_rules.append(_ScopedRule(paths.uv_cache_dir, paths.cache_dir, "uv_cache"))

    # 3. old_logs
    log_rules: list[_ScopedRule] = []
    if paths.logs_dir.is_dir() and not has_reparse_point_between(paths.logs_dir, workspace_root=paths.root):
        log_rules.append(_ScopedRule(paths.logs_dir, paths.logs_dir, "old_logs"))

    # 4. asr_cache (SQLite DB + sidecars + remaining active v1.1.x 24-hex JSON buckets)
    asr_db_files: list[tuple[Path, Path]] = []
    if not has_reparse_point_between(paths.asr_cache_dir, workspace_root=paths.root):
        for suffix in ("", "-wal", "-shm"):
            p = paths.asr_cache_dir / f"{ASR_CACHE_DB_NAME}{suffix}"
            if p.is_file() and not is_reparse_point(p):
                asr_db_files.append((p, paths.asr_cache_dir))
    asr_rules = tuple(_ScopedRule(d, paths.asr_cache_dir, "bucket_asr") for d in active_asr_json_dirs)

    # 5. llm_cache
    llm_rules: list[_ScopedRule] = []
    llm_extra_files: list[tuple[Path, Path]] = []
    if llm_safe:
        llm_rules.append(_ScopedRule(paths.llm_cache_dir, paths.llm_cache_dir, "llm_cache"))
        ceiling_file = paths.llm_cache_dir / "max_tokens.json"
        if _is_ceiling_json_file(ceiling_file):
            llm_extra_files.append((ceiling_file, paths.llm_cache_dir))

    # 6. failed_and_leftovers
    failed_rules: list[_ScopedRule] = []
    if paths.jobs_tmp_dir.is_dir() and not has_reparse_point_between(paths.jobs_tmp_dir, workspace_root=paths.root):
        only_failed = protection.failed_tmp_ids - protection.protected_tmp_ids
        for jid in sorted(only_failed):
            cand = paths.jobs_tmp_dir / jid
            if cand.exists() and not is_reparse_point(cand):
                failed_rules.append(_ScopedRule(cand, paths.jobs_tmp_dir, "all_rm_root"))
    if (
        paths.upgrade_leftovers_dir.is_dir()
        and not has_reparse_point_between(paths.upgrade_leftovers_dir, workspace_root=paths.root)
    ):
        failed_rules.append(_ScopedRule(paths.upgrade_leftovers_dir, paths.upgrade_leftovers_dir, "all_keep_root"))

    # 7. outputs (re-verified manifest-listed files only, never blind recursive delete)
    output_rules: list[_ScopedRule] = []
    if paths.outputs_dir.is_dir() and not has_reparse_point_between(paths.outputs_dir, workspace_root=paths.root):
        try:
            for entry in sorted(os.scandir(paths.outputs_dir), key=lambda e: e.name):
                ep = Path(entry.path)
                if entry.name in protection.protected_output_dirs:
                    continue
                if _collect_verified_output_archive_files(ep, workspace_root=paths.root) is not None:
                    output_rules.append(_ScopedRule(ep, paths.outputs_dir, "output_archive"))
        except OSError:
            pass

    return {
        "legacy_asr_cache": _CategoryPlan(rules=legacy_rules, extra_files=tuple(legacy_extra_files)),
        "temp_and_uv": _CategoryPlan(rules=tuple(temp_rules)),
        "old_logs": _CategoryPlan(rules=tuple(log_rules)),
        "asr_cache": _CategoryPlan(rules=asr_rules, extra_files=tuple(asr_db_files)),
        "llm_cache": _CategoryPlan(rules=tuple(llm_rules), extra_files=tuple(llm_extra_files)),
        "failed_and_leftovers": _CategoryPlan(rules=tuple(failed_rules)),
        "outputs": _CategoryPlan(rules=tuple(output_rules)),
    }


def _evaluate_plan(
    plan: _CategoryPlan,
    *,
    paths: WorkspacePaths,
    cutoff_ts: float,
    execute: bool,
) -> tuple[int, int, int]:
    total_b = 0
    total_c = 0
    total_s = 0
    for rule in plan.rules:
        b, c, s = _run_scoped_rule(rule, paths=paths, cutoff_ts=cutoff_ts, execute=execute)
        total_b += b
        total_c += c
        total_s += s
    for fp, allowed_root in plan.extra_files:
        if not execute:
            if fp.is_file() and is_safe_workspace_path(fp, allowed_root=allowed_root, workspace_root=paths.root):
                try:
                    total_b += int(os.lstat(fp).st_size)
                    total_c += 1
                except OSError:
                    pass
        else:
            b, c, s = _delete_file_safe(fp, allowed_root=allowed_root, workspace_root=paths.root)
            total_b += b
            total_c += c
            total_s += s
    return (total_b, total_c, total_s)


def scan_storage(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    protection: StorageProtection,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Scan workspace storage categories and unused/protected models without following symlinks/junctions."""
    del snapshot  # Protection set already encapsulates snapshot state.
    ts = time.time() if now is None else float(now)
    cutoff_ts = ts - (LOG_RETENTION_DAYS * 86400.0)
    plans = _build_category_plans(paths, protection)

    categories_out: list[dict[str, Any]] = []
    reclaimable_bytes = 0
    reclaimable_files = 0
    recommended_bytes = 0
    recommended_files = 0

    for spec in STORAGE_CATEGORIES:
        b, c, _ = _evaluate_plan(plans[spec.id], paths=paths, cutoff_ts=cutoff_ts, execute=False)
        reclaimable_bytes += b
        reclaimable_files += c
        if spec.default_checked:
            recommended_bytes += b
            recommended_files += c
        categories_out.append(
            {
                "id": spec.id,
                "group": spec.group,
                "label": spec.label,
                "description": spec.description,
                "default_checked": spec.default_checked,
                "bytes": b,
                "size_label": format_storage_size(b),
                "files": c,
            }
        )

    obsolete_models, model_disabled_reason = _scan_obsolete_models(paths, protection)
    obs_bytes = sum(it.size_bytes for it in obsolete_models)
    obs_files = sum(it.file_count for it in obsolete_models)
    reclaimable_bytes += obs_bytes
    reclaimable_files += obs_files

    models_total_bytes, models_total_files = _scan_tree_lstat(paths.models_dir, workspace_root=paths.root)
    protected_bytes = max(0, models_total_bytes - obs_bytes)
    protected_files = max(0, models_total_files - obs_files)

    obsolete_models_out = [
        {
            "id": it.item_id,
            "kind": it.kind,
            "label": it.label,
            "bytes": it.size_bytes,
            "size_label": format_storage_size(it.size_bytes),
            "files": it.file_count,
        }
        for it in obsolete_models
    ]

    total_tracked_bytes = reclaimable_bytes + protected_bytes
    return {
        "categories": categories_out,
        "obsolete_models": obsolete_models_out,
        "obsolete_models_bytes": obs_bytes,
        "obsolete_models_size_label": format_storage_size(obs_bytes),
        "model_cleanup_disabled_reason": model_disabled_reason,
        "protected_models": {
            "bytes": protected_bytes,
            "size_label": format_storage_size(protected_bytes),
            "files": protected_files,
            "path": str(paths.models_dir),
        },
        "recommended_bytes": recommended_bytes,
        "recommended_size_label": format_storage_size(recommended_bytes),
        "recommended_files": recommended_files,
        "total_reclaimable_bytes": reclaimable_bytes,
        "total_reclaimable_size_label": format_storage_size(reclaimable_bytes),
        "total_reclaimable_files": reclaimable_files,
        "total_tracked_bytes": total_tracked_bytes,
        "total_tracked_size_label": format_storage_size(total_tracked_bytes),
        "scanned_at": time.time(),
    }


def validate_cleanup_selection(
    categories: list[str],
    model_item_ids: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Validate and deduplicate requested category IDs and unused model item IDs."""
    dedup_cats: list[str] = []
    seen_cats: set[str] = set()
    for raw in categories or []:
        cid = str(raw or "").strip()
        if cid not in VALID_STORAGE_CATEGORY_IDS:
            raise ValueError(f"未知的存储清理分类：{cid}")
        if cid not in seen_cats:
            seen_cats.add(cid)
            dedup_cats.append(cid)

    dedup_models: list[str] = []
    seen_models: set[str] = set()
    for raw in model_item_ids or []:
        mid = str(raw or "").strip()
        if not mid or ".." in mid or "\\" in mid:
            raise ValueError(f"非法的模型清理标识：{mid}")
        if not (mid.startswith("asr-managed:") or mid.startswith("hub:") or mid.startswith("flat:")):
            raise ValueError(f"未知的模型清理标识：{mid}")
        if mid not in seen_models:
            seen_models.add(mid)
            dedup_models.append(mid)

    if not dedup_cats and not dedup_models:
        raise ValueError("请至少选择一项需要清理的内容。")
    return (dedup_cats, dedup_models)


def clean_storage(
    paths: WorkspacePaths,
    snapshot: ConfigSnapshot,
    protection: StorageProtection,
    *,
    categories: list[str],
    model_item_ids: list[str] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Execute validated cleanup strictly using unified scoped plans and fresh protection sets."""
    del snapshot
    clean_cats, clean_model_ids = validate_cleanup_selection(categories, model_item_ids)
    ts = time.time() if now is None else float(now)
    cutoff_ts = ts - (LOG_RETENTION_DAYS * 86400.0)
    plans = _build_category_plans(paths, protection)

    freed_bytes = 0
    deleted_files = 0
    skipped_files = 0

    for cid in clean_cats:
        b, c, s = _evaluate_plan(plans[cid], paths=paths, cutoff_ts=cutoff_ts, execute=True)
        freed_bytes += b
        deleted_files += c
        skipped_files += s

    if clean_model_ids:
        obsolete_items, _reason = _scan_obsolete_models(paths, protection)
        by_id = {it.item_id: it for it in obsolete_items}
        hub_targets: list[tuple[str, str]] = []
        managed_root = paths.models_dir / "asr-managed"

        for mid in clean_model_ids:
            item = by_id.get(mid)
            if item is None:
                skipped_files += 1
                continue
            if item.kind == "hub":
                hub_targets.append((item.repo_id, item.commit_hash))
                continue
            if item.kind == "asr_managed" and item.path is not None:
                b, c, s = _delete_tree_safe(
                    item.path,
                    allowed_root=managed_root,
                    workspace_root=paths.root,
                    remove_root=True,
                )
                freed_bytes += b
                deleted_files += c
                skipped_files += s
                parent = item.path.parent
                if (
                    parent != managed_root
                    and is_safe_workspace_path(parent, allowed_root=managed_root, workspace_root=paths.root)
                    and parent.is_dir()
                ):
                    try:
                        parent.rmdir()
                    except OSError:
                        pass
                continue
            if item.kind == "flat" and item.path is not None:
                if item.path.is_dir() and not _is_cleanable_flat_model_dir(item.path, workspace_root=paths.root):
                    skipped_files += 1
                    continue
                b, c, s = _delete_tree_safe(
                    item.path,
                    allowed_root=paths.models_dir,
                    workspace_root=paths.root,
                    remove_root=True,
                )
                freed_bytes += b
                deleted_files += c
                skipped_files += s

        if hub_targets:
            hb, hc, hs = delete_hub_obsolete_revisions(
                paths.models_dir / "hub",
                workspace_root=paths.root,
                targets=hub_targets,
                protected_files=set(protection.protected_model_files),
                protected_repo_ids=set(protection.protected_hf_repos),
            )
            freed_bytes += hb
            deleted_files += hc
            skipped_files += hs

    return {
        "categories": clean_cats,
        "model_item_ids": clean_model_ids,
        "freed_bytes": freed_bytes,
        "freed_size_label": format_storage_size(freed_bytes),
        "deleted_files": deleted_files,
        "skipped_files": skipped_files,
        "finished_at": time.time(),
        "error": "",
    }
