"""Atomic durable output generation staging, manifest verification, and SRT export."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.errors import AppError
from core.paths import (
    WorkspacePaths,
    replace_atomically,
    sha256_file as _sha256_file,
    write_bytes_atomic,
    write_json_atomic,
)
from subtitles.srt import build_srt_and_bilingual_records, write_bilingual_sidecar, write_srt_file

GENERATION_MANIFEST_SCHEMA = "output_generation_v2"


@dataclass(frozen=True)
class PublishedOutput:
    generation_dir: Path
    exported_srt_path: Path
    cue_count: int
    export_error: str = ""


def _is_safe_archive_member_name(name: str) -> bool:
    return bool(name) and name not in (".", "..") and "/" not in name and "\\" not in name and Path(name).name == name


def verify_generation_dir(gen_dir: Path) -> dict[str, Any] | None:
    manifest_path = Path(gen_dir) / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get("schema") != GENERATION_MANIFEST_SCHEMA:
        return None
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        return None
    for rel_name, expected_sha in files.items():
        if not isinstance(rel_name, str) or not _is_safe_archive_member_name(rel_name):
            return None
        if not isinstance(expected_sha, str) or not expected_sha:
            return None
        fpath = Path(gen_dir) / rel_name
        if not fpath.is_file() or _sha256_file(fpath) != expected_sha:
            return None
    return manifest


def peek_generation_archive(gen_dir_str: str) -> tuple[bool, bool]:
    """Fast non-hashing check returning `(archive_available, has_translation)` for UI menus."""
    raw = str(gen_dir_str or "").strip()
    if not raw:
        return (False, False)
    gen_dir = Path(raw)
    manifest_path = gen_dir / "manifest.json"
    if not manifest_path.is_file():
        return (False, False)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return (False, False)
    if not isinstance(manifest, dict) or manifest.get("schema") != GENERATION_MANIFEST_SCHEMA:
        return (False, False)
    bilingual_name = str(manifest.get("bilingual_filename") or "")
    if not bilingual_name or not (gen_dir / bilingual_name).is_file():
        return (False, False)
    if "has_translation" in manifest:
        return (True, bool(manifest.get("has_translation")))
    # Backward compatibility for v1.1.6 manifests without explicit `has_translation`.
    if "mode" in manifest:
        return (True, str(manifest.get("mode")) != "ja_only")
    srt_name = str(manifest.get("srt_filename") or "").lower()
    return (True, not srt_name.endswith(".ja.srt"))


def load_verified_bilingual_archive(gen_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify a generation directory's SHA-256 manifest and load its `.bilingual.json` archive."""
    manifest = verify_generation_dir(gen_dir)
    if manifest is None:
        raise AppError(
            "CORRUPT_GENERATION",
            "该任务内部归档已被清理或校验失败，无法重新导出或重新翻译。",
        )
    bilingual_name = str(manifest.get("bilingual_filename") or "")
    files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    bilingual_path = Path(gen_dir) / bilingual_name
    if (
        not _is_safe_archive_member_name(bilingual_name)
        or bilingual_name not in files
        or not bilingual_path.is_file()
    ):
        raise AppError("CORRUPT_GENERATION", "正式产物目录中缺少双语归档文件或校验清单不完整。")
    try:
        archive = json.loads(bilingual_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AppError("CORRUPT_GENERATION", f"读取归档字幕文件失败：{exc}") from exc
    if not isinstance(archive, dict) or not isinstance(archive.get("cues"), list):
        raise AppError("CORRUPT_GENERATION", "归档字幕文件格式损坏。")
    return (manifest, archive)


def extract_source_cues_from_archive(gen_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load verified Japanese source cues and archive metadata from an existing generation."""
    _manifest, archive = load_verified_bilingual_archive(gen_dir)
    raw_cues = archive.get("cues") or []
    cues: list[dict[str, Any]] = []
    for rec in raw_cues:
        if not isinstance(rec, dict):
            continue
        ja_text = str(rec.get("ja") or "").strip()
        if not ja_text:
            continue
        start_s = float(rec.get("start", 0.0))
        end_s = max(start_s + 0.05, float(rec.get("end", start_s + 0.05)))
        cues.append(
            {
                "id": len(cues),
                "start": round(start_s, 4),
                "end": round(end_s, 4),
                "speaker": str(rec.get("speaker") or ""),
                "text": ja_text,
                "continues_from_previous": False,
                "continues_into_next": False,
            }
        )
    if not cues:
        raise AppError("EMPTY_ARCHIVE", "历史归档中没有可重新翻译的日文原文。")
    meta = archive.get("metadata") if isinstance(archive.get("metadata"), dict) else {}
    return (cues, dict(meta))


def _split_numbered_stem(base_path: Path) -> tuple[str, int, str]:
    name = base_path.name
    if name.lower().endswith(".ja.srt") and len(name) > 7:
        stem, ext = name[:-7], name[-7:]
    else:
        stem, ext = base_path.stem, base_path.suffix or ".srt"
    if "." in stem:
        head, tail = stem.rsplit(".", 1)
        if head and tail.isdigit():
            return (head, int(tail), ext)
    return (stem, 0, ext)


def _numbered_sibling(base_path: Path, offset: int) -> Path:
    stem, start_num, ext = _split_numbered_stem(base_path)
    return base_path.with_name(f"{stem}.{start_num + offset}{ext}").resolve()


def _publish_exclusive_from_tmp(tmp_path: Path, dest: Path, raw_bytes: bytes) -> None:
    """Atomically publish `tmp_path` to `dest` ONLY if `dest` does not exist (raises FileExistsError)."""
    try:
        os.link(tmp_path, dest)
        return
    except FileExistsError:
        raise
    except OSError:
        # Fallback for filesystems that do not support hard links (e.g. exFAT / FAT32 / some SMB shares).
        fd = os.open(str(dest), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw_bytes)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def write_srt_with_policy(
    raw_bytes: bytes,
    target_srt_path: Path,
    *,
    on_exists: str = "overwrite",
    run_id: str = "",
    protected_norms: set[str] | None = None,
    reserved_output_norms: set[str] | None = None,
) -> Path:
    """Publish SRT bytes obeying `on_exists` (`overwrite` | `skip` | `rename`), input protection, and active reservations."""
    strategy = str(on_exists or "overwrite").strip().lower()
    if strategy not in ("overwrite", "skip", "rename"):
        strategy = "overwrite"
    protected = {str(p).lower() for p in (protected_norms or set())}
    reserved_outs = {str(p).lower() for p in (reserved_output_norms or set())}
    blocked_for_rename = protected | reserved_outs
    dest = Path(target_srt_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Hard boundary: never overwrite a protected input `.srt` under any strategy.
    dest_protected = str(dest).lower() in protected
    if dest_protected:
        if strategy == "skip":
            raise AppError(
                "TARGET_EXISTS",
                f"目标路径与受保护的输入字幕冲突，已跳过写入并保留内部归档：{dest.name}",
                retryable=True,
            )
        strategy = "rename"

    # Always include a unique random nonce so concurrent exports to the same target never share a temp file.
    unique_nonce = uuid.uuid4().hex[:12]
    tag = f"{run_id}.{unique_nonce}" if run_id else unique_nonce
    tmp_export = dest.with_name(f".{dest.name}.{tag}.tmp")
    write_bytes_atomic(tmp_export, raw_bytes)
    try:
        if strategy == "overwrite":
            replace_atomically(tmp_export, dest)
            return dest

        if strategy == "skip":
            try:
                _publish_exclusive_from_tmp(tmp_export, dest, raw_bytes)
                return dest
            except FileExistsError as exc:
                raise AppError(
                    "TARGET_EXISTS",
                    f"导出时检测到目标字幕已存在，按跳过策略保留原文件（结果已归档至 outputs/）：{dest.name}",
                    retryable=True,
                ) from exc

        # strategy == "rename": try target first (unless protected/reserved), then numbered siblings exclusively.
        if str(dest).lower() not in blocked_for_rename:
            try:
                _publish_exclusive_from_tmp(tmp_export, dest, raw_bytes)
                return dest
            except FileExistsError:
                pass
        idx = 1
        while True:
            cand = _numbered_sibling(dest, idx)
            idx += 1
            if str(cand).lower() in blocked_for_rename:
                continue
            try:
                _publish_exclusive_from_tmp(tmp_export, cand, raw_bytes)
                return cand
            except FileExistsError:
                continue
    finally:
        try:
            tmp_export.unlink(missing_ok=True)
        except OSError:
            pass


def reexport_from_generation(
    gen_dir: Path,
    *,
    mode: str,
    target_srt_path: Path,
    target_lang: str | None = None,
    on_exists: str = "overwrite",
    protected_norms: set[str] | None = None,
    reserved_output_norms: set[str] | None = None,
) -> tuple[Path, int]:
    """Re-format and atomically export a verified generation archive in `zh` / `bilingual` / `ja_only` mode."""
    if mode not in ("zh", "bilingual", "ja_only"):
        raise AppError("INVALID_MODE", f"不支持的导出模式：{mode}")
    _manifest, archive = load_verified_bilingual_archive(gen_dir)
    raw_cues = archive.get("cues") or []
    meta = archive.get("metadata") if isinstance(archive.get("metadata"), dict) else {}

    cues: list[dict[str, Any]] = []
    translations: list[str] = []
    for rec in raw_cues:
        if not isinstance(rec, dict):
            continue
        start_s = float(rec.get("start", 0.0))
        end_s = max(start_s + 0.05, float(rec.get("end", start_s + 0.05)))
        cues.append(
            {
                "start": start_s,
                "end": end_s,
                "speaker": str(rec.get("speaker") or ""),
                "text": str(rec.get("ja") or ""),
            }
        )
        translations.append(str(rec.get("translation") or ""))

    if mode != "ja_only" and not any(t.strip() for t in translations):
        raise AppError(
            "NO_TRANSLATION_IN_ARCHIVE",
            "该任务归档中仅包含日文原文，暂无译文，请先使用「重新翻译」。",
        )

    eff_lang = (target_lang or str(meta.get("target_lang") or "")).strip() or "简体中文"
    srt_content, records = build_srt_and_bilingual_records(
        cues,
        None if mode == "ja_only" else translations,
        mode=mode,
        target_lang=eff_lang,
    )
    exported_cues = sum(1 for r in records if r.get("exported"))
    try:
        actual_dest = write_srt_with_policy(
            srt_content.encode("utf-8"),
            target_srt_path,
            on_exists=on_exists,
            run_id="reexport",
            protected_norms=protected_norms,
            reserved_output_norms=reserved_output_norms,
        )
    except AppError:
        raise
    except OSError as exc:
        raise AppError("EXPORT_FAILED", f"无法写入目标字幕路径 {target_srt_path}：{exc}", retryable=True) from exc
    return (actual_dest, exported_cues)


def export_verified_generation(
    gen_dir: Path,
    target_srt_path: Path,
    *,
    on_exists: str = "overwrite",
    protected_norms: set[str] | None = None,
    reserved_output_norms: set[str] | None = None,
) -> tuple[Path, int]:
    manifest = verify_generation_dir(gen_dir)
    if manifest is None:
        raise AppError("CORRUPT_GENERATION", "已保存的正式产物校验失败或已被删除，无法直接重导出。")
    srt_name = str(manifest.get("srt_filename") or "")
    files = manifest.get("files") if isinstance(manifest.get("files"), dict) else {}
    staged_srt = Path(gen_dir) / srt_name
    if not _is_safe_archive_member_name(srt_name) or srt_name not in files or not staged_srt.is_file():
        raise AppError("CORRUPT_GENERATION", "正式产物目录中缺少字幕文件或校验清单不完整。")
    try:
        actual_dest = write_srt_with_policy(
            staged_srt.read_bytes(),
            target_srt_path,
            on_exists=on_exists,
            run_id="recover",
            protected_norms=protected_norms,
            reserved_output_norms=reserved_output_norms,
        )
    except AppError:
        raise
    except OSError as exc:
        raise AppError("EXPORT_FAILED", f"无法写入目标字幕路径 {target_srt_path}：{exc}", retryable=True) from exc
    return (actual_dest, int(manifest.get("cue_count") or 0))


def publish_job_outputs(
    paths: WorkspacePaths,
    *,
    job_id: str,
    run_id: str,
    video_path: Path,
    target_srt_path: Path,
    mode: str,
    target_lang: str,
    cues: list[dict[str, Any]],
    translations: list[str] | None,
    run_log_path: Path | None,
    metadata: dict[str, Any] | None = None,
    on_exists: str = "overwrite",
    protected_norms: set[str] | None = None,
    reserved_output_norms: set[str] | None = None,
) -> PublishedOutput:
    srt_content, records = build_srt_and_bilingual_records(
        cues,
        translations,
        mode=mode,
        target_lang=target_lang,
    )
    exported_cues = sum(1 for r in records if r.get("exported"))
    degraded_meta = (metadata or {}).get("asr_degraded_ranges")
    if exported_cues == 0 and isinstance(degraded_meta, list) and any(
        isinstance(r, dict) and bool(r.get("empty")) for r in degraded_meta
    ):
        raise AppError(
            "ASR_CHUNK_FAILED",
            "语音识别存在未恢复区间，且最终没有可导出的有效字幕，已中止导出以避免覆盖原有字幕。",
        )

    job_out_root = paths.outputs_dir / job_id
    generations_root = job_out_root / "generations"
    generations_root.mkdir(parents=True, exist_ok=True)

    stage_dir = generations_root / f".staging-{run_id}"
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    default_srt_name = f"{stem}.ja.srt" if mode == "ja_only" else f"{stem}.srt"
    srt_filename = target_srt_path.name if target_srt_path.name.lower().endswith(".srt") else default_srt_name
    bilingual_filename = f"{stem}.bilingual.json"
    log_filename = f"{stem}.run.log"
    has_translation = any(bool(str(r.get("translation") or "").strip()) for r in records)

    try:
        staged_srt = stage_dir / srt_filename
        staged_bilingual = stage_dir / bilingual_filename
        write_srt_file(staged_srt, srt_content)
        write_bilingual_sidecar(
            staged_bilingual,
            records,
            metadata={
                "job_id": job_id,
                "run_id": run_id,
                "mode": mode,
                "target_lang": target_lang,
                "cue_count": exported_cues,
                **(metadata or {}),
            },
        )
        file_hashes: dict[str, str] = {
            srt_filename: _sha256_file(staged_srt),
            bilingual_filename: _sha256_file(staged_bilingual),
        }
        if run_log_path is not None and run_log_path.is_file():
            staged_log = stage_dir / log_filename
            write_bytes_atomic(staged_log, run_log_path.read_bytes())
            file_hashes[log_filename] = _sha256_file(staged_log)

        manifest = {
            "schema": GENERATION_MANIFEST_SCHEMA,
            "job_id": job_id,
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": mode,
            "target_lang": target_lang,
            "has_translation": has_translation,
            "srt_filename": srt_filename,
            "bilingual_filename": bilingual_filename,
            "cue_count": exported_cues,
            "files": file_hashes,
        }
        write_json_atomic(stage_dir / "manifest.json", manifest)

        final_gen_dir = generations_root / f"gen-{run_id}"
        if final_gen_dir.exists():
            shutil.rmtree(final_gen_dir, ignore_errors=True)
        os.replace(stage_dir, final_gen_dir)
        write_json_atomic(
            job_out_root / "latest.json",
            {"generation": final_gen_dir.name, "manifest": manifest},
        )
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    export_err = ""
    actual_exported = target_srt_path
    try:
        actual_exported = write_srt_with_policy(
            (final_gen_dir / srt_filename).read_bytes(),
            target_srt_path,
            on_exists=on_exists,
            run_id=run_id,
            protected_norms=protected_norms,
            reserved_output_norms=reserved_output_norms,
        )
    except AppError as exc:
        export_err = exc.user_message
    except OSError as exc:
        export_err = f"字幕生成已完成并归档至 outputs/，但导出到目标路径失败：{exc}"

    return PublishedOutput(
        generation_dir=final_gen_dir,
        exported_srt_path=actual_exported,
        cue_count=exported_cues,
        export_error=export_err,
    )
