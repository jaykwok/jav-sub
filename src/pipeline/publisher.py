"""Atomic durable output generation staging, manifest verification, and SRT export."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.errors import AppError
from core.paths import WorkspacePaths, replace_atomically, write_bytes_atomic, write_json_atomic
from subtitles.srt import build_srt_and_bilingual_records, write_bilingual_sidecar, write_srt_file

GENERATION_MANIFEST_SCHEMA = "output_generation_v2"


@dataclass(frozen=True)
class PublishedOutput:
    generation_dir: Path
    exported_srt_path: Path
    cue_count: int
    export_error: str = ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(512 * 1024):
            h.update(chunk)
    return h.hexdigest()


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
        fpath = Path(gen_dir) / rel_name
        if not fpath.is_file() or _sha256_file(fpath) != expected_sha:
            return None
    return manifest


def export_verified_generation(gen_dir: Path, target_srt_path: Path) -> int:
    manifest = verify_generation_dir(gen_dir)
    if manifest is None:
        raise AppError("CORRUPT_GENERATION", "已保存的正式产物校验失败或已被删除，无法直接重导出。")
    srt_name = str(manifest.get("srt_filename") or "")
    staged_srt = Path(gen_dir) / srt_name
    if not srt_name or not staged_srt.is_file():
        raise AppError("CORRUPT_GENERATION", "正式产物目录中缺少字幕文件。")
    try:
        write_bytes_atomic(target_srt_path, staged_srt.read_bytes())
    except OSError as exc:
        raise AppError("EXPORT_FAILED", f"无法写入目标字幕路径 {target_srt_path}：{exc}", retryable=True) from exc
    return int(manifest.get("cue_count") or 0)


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
) -> PublishedOutput:
    srt_content, records = build_srt_and_bilingual_records(
        cues,
        translations,
        mode=mode,
        target_lang=target_lang,
    )
    exported_cues = sum(1 for r in records if r.get("exported"))

    job_out_root = paths.outputs_dir / job_id
    generations_root = job_out_root / "generations"
    generations_root.mkdir(parents=True, exist_ok=True)

    stage_dir = generations_root / f".staging-{run_id}"
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    stem = video_path.stem
    srt_filename = f"{stem}.ja.srt" if mode == "ja_only" else f"{stem}.srt"
    bilingual_filename = f"{stem}.bilingual.json"
    log_filename = f"{stem}.run.log"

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
    try:
        target_srt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_export = target_srt_path.with_name(f".{target_srt_path.name}.{run_id}.tmp")
        write_bytes_atomic(tmp_export, (final_gen_dir / srt_filename).read_bytes())
        replace_atomically(tmp_export, target_srt_path)
    except OSError as exc:
        export_err = f"字幕生成已完成并归档至 outputs/，但导出到目标路径失败：{exc}"

    return PublishedOutput(
        generation_dir=final_gen_dir,
        exported_srt_path=target_srt_path,
        cue_count=exported_cues,
        export_error=export_err,
    )
