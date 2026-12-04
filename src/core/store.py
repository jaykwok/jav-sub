"""ACID SQLite WAL job store with monotonic epoch/revision and tombstones."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.errors import OutputConflictError

logger = logging.getLogger(__name__)

ACTIVE_STATUSES = frozenset({"queued", "running", "cancelling"})
TERMINAL_STATUSES = frozenset({"done", "failed", "cancelled", "export_failed"})


def compute_output_srt_path(
    video_path: Path,
    output_dir: str = "",
    *,
    mode: str = "zh",
) -> Path:
    src = Path(video_path).expanduser().resolve()
    target_dir = (
        Path(output_dir).expanduser().resolve()
        if str(output_dir or "").strip()
        else src.parent
    )
    suffix = ".ja.srt" if mode == "ja_only" else ".srt"
    return (target_dir / f"{src.stem}{suffix}").resolve()


def make_job_id(video_path: Path, mode: str, output_srt_path: Path) -> str:
    digest = hashlib.blake2b(
        f"{str(video_path).lower()}|{mode}|{str(output_srt_path).lower()}|{uuid.uuid4().hex}".encode("utf-8"),
        digest_size=8,
    ).hexdigest()
    return digest


@dataclass(frozen=True)
class NewJobRequest:
    video_path: Path
    output_dir: str
    mode: str  # zh | bilingual | ja_only
    target_lang: str
    backend: str
    max_workers: int = 4


class JobStore:
    """SQLite WAL state database replacing custom JSON writer queues and lock dirs."""

    def __init__(self, db_path: Path, *, legacy_json_path: Path | None = None) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._epoch = self._advance_epoch()
        self._recover_interrupted_jobs()
        if legacy_json_path is not None and legacy_json_path.is_file():
            self._import_legacy_json_once(legacy_json_path)

    @property
    def epoch(self) -> int:
        return self._epoch

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    int_val INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    video_name TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    output_srt_path TEXT NOT NULL,
                    output_srt_norm TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    target_lang TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    max_workers INTEGER NOT NULL DEFAULT 4,
                    stage TEXT NOT NULL DEFAULT 'queued',
                    stage_label TEXT NOT NULL DEFAULT '排队等待中',
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    done_units INTEGER NOT NULL DEFAULT 0,
                    total_units INTEGER NOT NULL DEFAULT 0,
                    subtitle_cue_count INTEGER,
                    duration_s REAL,
                    error_code TEXT NOT NULL DEFAULT '',
                    error_message TEXT NOT NULL DEFAULT '',
                    generation_dir TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    revision INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_output_norm
                    ON jobs(output_srt_norm);

                CREATE TABLE IF NOT EXISTS tombstones (
                    job_id TEXT PRIMARY KEY,
                    deleted_revision INTEGER NOT NULL,
                    deleted_at REAL NOT NULL
                );
                """
            )
            cols = {
                str(r["name"])
                for r in self._conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            if "duration_s" not in cols:
                try:
                    self._conn.execute("ALTER TABLE jobs ADD COLUMN duration_s REAL")
                except sqlite3.OperationalError as exc:
                    if "duplicate column" not in str(exc).lower():
                        raise
            row = self._conn.execute(
                "SELECT int_val FROM meta WHERE key = 'revision'"
            ).fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO meta(key, int_val) VALUES ('revision', 0)"
                )

    def _advance_epoch(self) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT int_val FROM meta WHERE key = 'epoch'"
                ).fetchone()
                prev = int(row["int_val"]) if row is not None else 0
                now_ms = int(time.time() * 1000)
                next_epoch = max(now_ms, prev + 1)
                self._conn.execute(
                    "INSERT INTO meta(key, int_val) VALUES ('epoch', ?) "
                    "ON CONFLICT(key) DO UPDATE SET int_val = excluded.int_val",
                    (next_epoch,),
                )
                self._conn.execute("COMMIT;")
                return next_epoch
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    def _bump_revision_in_tx(self) -> int:
        self._conn.execute(
            "UPDATE meta SET int_val = int_val + 1 WHERE key = 'revision'"
        )
        row = self._conn.execute(
            "SELECT int_val FROM meta WHERE key = 'revision'"
        ).fetchone()
        return int(row["int_val"])

    def current_revision(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT int_val FROM meta WHERE key = 'revision'"
            ).fetchone()
            return int(row["int_val"]) if row is not None else 0

    def _recover_interrupted_jobs(self) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = self._conn.execute(
                    "SELECT job_id, status FROM jobs WHERE status IN ('queued', 'running', 'cancelling')"
                ).fetchall()
                if rows:
                    rev = self._bump_revision_in_tx()
                    now = time.time()
                    for r in rows:
                        next_status = (
                            "cancelled" if r["status"] == "cancelling" else "failed"
                        )
                        msg = (
                            "任务已在退出前取消"
                            if next_status == "cancelled"
                            else "上次运行因程序退出而中断，点击重试可自动复用已完成缓存继续"
                        )
                        self._conn.execute(
                            """
                            UPDATE jobs
                               SET status = ?, stage = ?, stage_label = ?,
                                   error_code = ?, error_message = ?,
                                   updated_at = ?, revision = ?
                             WHERE job_id = ?
                            """,
                            (
                                next_status,
                                next_status,
                                "已取消" if next_status == "cancelled" else "中断待重试",
                                "INTERRUPTED" if next_status == "failed" else "CANCELLED",
                                msg,
                                now,
                                rev,
                                r["job_id"],
                            ),
                        )
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    def _import_legacy_json_once(self, json_path: Path) -> None:
        with self._lock:
            already = self._conn.execute(
                "SELECT int_val FROM meta WHERE key = 'legacy_imported'"
            ).fetchone()
            if already is not None:
                return
            try:
                raw = json.loads(json_path.read_text(encoding="utf-8"))
                records = raw.get("jobs") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            except (OSError, ValueError):
                records = []
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                rev = self._bump_revision_in_tx()
                now = time.time()
                for item in records:
                    if not isinstance(item, dict):
                        continue
                    jid = str(item.get("id") or item.get("job_id") or "").strip()
                    status = str(item.get("status") or "")
                    vpath = str(item.get("video_path") or "").strip()
                    if not jid or not vpath or status not in ("done", "export_failed"):
                        continue
                    srt_path = str(item.get("output_path") or item.get("output_srt_path") or "")
                    if not srt_path:
                        srt_path = str(compute_output_srt_path(Path(vpath)))
                    self._conn.execute(
                        """
                        INSERT OR IGNORE INTO jobs(
                            job_id, run_id, status, video_path, video_name,
                            output_dir, output_srt_path, output_srt_norm, mode,
                            target_lang, backend, max_workers, stage, stage_label,
                            progress_pct, subtitle_cue_count, generation_dir,
                            created_at, updated_at, revision
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 4, 'done', '已完成', 100.0, ?, ?, ?, ?, ?)
                        """,
                        (
                            jid,
                            str(item.get("run_id") or uuid.uuid4().hex[:12]),
                            status,
                            vpath,
                            Path(vpath).name,
                            str(item.get("output_dir") or ""),
                            srt_path,
                            srt_path.lower(),
                            str(item.get("mode") or "zh"),
                            str(item.get("target_lang") or "简体中文"),
                            str(item.get("backend") or "llamacpp"),
                            item.get("subtitle_cue_count"),
                            str(item.get("generation_dir") or ""),
                            float(item.get("created_at") or now),
                            now,
                            rev,
                        ),
                    )
                self._conn.execute(
                    "INSERT INTO meta(key, int_val) VALUES ('legacy_imported', 1)"
                )
                self._conn.execute("COMMIT;")
            except BaseException:
                self._conn.execute("ROLLBACK;")

    def submit_batch(
        self, requests: list[NewJobRequest]
    ) -> tuple[list[str], list[str], int]:
        """Atomically submit a batch of video jobs.

        Returns ``(all_job_ids_in_order, newly_queued_job_ids, revision)``.
        Raises ``OutputConflictError`` (HTTP 409) if two distinct inputs target the
        same subtitle file or collide with an active job's output path.
        """
        if not requests:
            return ([], [], self.current_revision())

        planned: list[tuple[NewJobRequest, Path, Path, str]] = []
        seen_batch_outputs: dict[str, tuple[str, str, str]] = {}
        for req in requests:
            vpath = Path(req.video_path).expanduser().resolve()
            srt_path = compute_output_srt_path(vpath, req.output_dir, mode=req.mode)
            srt_norm = str(srt_path).lower()
            ident = (str(vpath).lower(), req.mode, req.target_lang)
            prev_ident = seen_batch_outputs.get(srt_norm)
            if prev_ident is not None and prev_ident != ident:
                raise OutputConflictError(str(srt_path), existing_job_id=None)
            seen_batch_outputs[srt_norm] = ident
            planned.append((req, vpath, srt_path, srt_norm))

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                # 1. Check active conflicts against DB first (all-or-nothing batch)
                reusable_by_norm: dict[str, str] = {}
                for req, vpath, srt_path, srt_norm in planned:
                    active_row = self._conn.execute(
                        """
                        SELECT job_id, video_path, mode, target_lang, status
                          FROM jobs
                         WHERE output_srt_norm = ?
                           AND status IN ('queued', 'running', 'cancelling')
                         LIMIT 1
                        """,
                        (srt_norm,),
                    ).fetchone()
                    if active_row is not None:
                        same_spec = (
                            str(active_row["video_path"]).lower() == str(vpath).lower()
                            and active_row["mode"] == req.mode
                            and active_row["target_lang"] == req.target_lang
                            and active_row["status"] != "cancelling"
                        )
                        if same_spec:
                            reusable_by_norm[srt_norm] = str(active_row["job_id"])
                        else:
                            raise OutputConflictError(
                                str(srt_path),
                                existing_job_id=str(active_row["job_id"]),
                            )

                rev = self._bump_revision_in_tx()
                now = time.time()
                result_ids: list[str] = []
                newly_created: list[str] = []

                for req, vpath, srt_path, srt_norm in planned:
                    existing_id = reusable_by_norm.get(srt_norm)
                    if existing_id is not None:
                        result_ids.append(existing_id)
                        continue
                    jid = make_job_id(vpath, req.mode, srt_path)
                    run_id = uuid.uuid4().hex[:12]
                    reusable_by_norm[srt_norm] = jid
                    self._conn.execute(
                        "DELETE FROM tombstones WHERE job_id = ?", (jid,)
                    )
                    self._conn.execute(
                        """
                        INSERT INTO jobs(
                            job_id, run_id, status, video_path, video_name,
                            output_dir, output_srt_path, output_srt_norm,
                            mode, target_lang, backend, max_workers,
                            stage, stage_label, progress_pct, done_units, total_units,
                            subtitle_cue_count, error_code, error_message, generation_dir,
                            created_at, updated_at, revision
                        ) VALUES (
                            ?, ?, 'queued', ?, ?,
                            ?, ?, ?,
                            ?, ?, ?, ?,
                            'queued', '排队等待中', 0.0, 0, 0,
                            NULL, '', '', '',
                            ?, ?, ?
                        )
                        """,
                        (
                            jid,
                            run_id,
                            str(vpath),
                            vpath.name,
                            str(req.output_dir or "").strip(),
                            str(srt_path),
                            srt_norm,
                            req.mode,
                            req.target_lang,
                            req.backend,
                            max(1, int(req.max_workers)),
                            now,
                            now,
                            rev,
                        ),
                    )
                    result_ids.append(jid)
                    newly_created.append(jid)

                self._conn.execute("COMMIT;")
                return (result_ids, newly_created, rev)
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    def list_jobs(self) -> tuple[list[dict[str, Any]], int, int]:
        with self._lock:
            rev = self.current_revision()
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
            return ([self._row_to_dict(r) for r in rows], self._epoch, rev)

    def get_job(self, job_id: str) -> tuple[dict[str, Any] | None, bool, int, int]:
        with self._lock:
            rev = self.current_revision()
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is not None:
                return (self._row_to_dict(row), False, self._epoch, rev)
            tomb = self._conn.execute(
                "SELECT deleted_revision FROM tombstones WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return (None, tomb is not None, self._epoch, rev)

    def has_active_jobs(self) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM jobs WHERE status IN ('queued', 'running', 'cancelling') LIMIT 1"
            ).fetchone()
            return row is not None

    def failed_job_ids(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE status IN ('failed', 'export_failed')"
            ).fetchall()
            return {str(r["job_id"]) for r in rows}

    def start_run(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if row is None or row["status"] != "queued":
                    self._conn.execute("COMMIT;")
                    return None
                rev = self._bump_revision_in_tx()
                now = time.time()
                self._conn.execute(
                    """
                    UPDATE jobs
                       SET status = 'running', stage = 'probing', stage_label = '读取媒体信息',
                           progress_pct = 1.0, error_code = '', error_message = '',
                           updated_at = ?, revision = ?
                     WHERE job_id = ?
                    """,
                    (now, rev, job_id),
                )
                updated = self._conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                self._conn.execute("COMMIT;")
                return self._row_to_dict(updated) if updated is not None else None
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    def update_progress(
        self,
        job_id: str,
        run_id: str,
        *,
        stage: str,
        stage_label: str,
        percent: float,
        done_units: int = 0,
        total_units: int = 0,
    ) -> int | None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT run_id, status, progress_pct FROM jobs WHERE job_id = ?",
                    (job_id,),
                ).fetchone()
                if row is None or row["run_id"] != run_id:
                    self._conn.execute("COMMIT;")
                    return None
                if row["status"] in TERMINAL_STATUSES:
                    self._conn.execute("COMMIT;")
                    return None
                rev = self._bump_revision_in_tx()
                now = time.time()
                clamped_pct = max(float(row["progress_pct"]), min(99.5, float(percent)))
                if row["status"] == "cancelling":
                    # Preserve 'cancelling' status and '停止中' label while updating counters.
                    self._conn.execute(
                        """
                        UPDATE jobs
                           SET done_units = ?, total_units = ?, updated_at = ?, revision = ?
                         WHERE job_id = ? AND run_id = ?
                        """,
                        (int(done_units), int(total_units), now, rev, job_id, run_id),
                    )
                else:
                    self._conn.execute(
                        """
                        UPDATE jobs
                           SET stage = ?, stage_label = ?, progress_pct = ?,
                               done_units = ?, total_units = ?, updated_at = ?, revision = ?
                         WHERE job_id = ? AND run_id = ?
                        """,
                        (
                            stage,
                            stage_label,
                            clamped_pct,
                            int(done_units),
                            int(total_units),
                            now,
                            rev,
                            job_id,
                            run_id,
                        ),
                    )
                self._conn.execute("COMMIT;")
                return rev
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    def request_cancel(self, job_id: str) -> tuple[str, dict[str, Any] | None]:
        """Mark queued job cancelled immediately or active running job as cancelling."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT;")
                    return ("missing", None)
                status = str(row["status"])
                if status in TERMINAL_STATUSES:
                    self._conn.execute("COMMIT;")
                    return ("terminal", self._row_to_dict(row))
                rev = self._bump_revision_in_tx()
                now = time.time()
                if status == "queued":
                    self._conn.execute(
                        """
                        UPDATE jobs
                           SET status = 'cancelled', stage = 'cancelled', stage_label = '已取消',
                               error_code = 'CANCELLED', error_message = '任务已取消',
                               updated_at = ?, revision = ?
                         WHERE job_id = ?
                        """,
                        (now, rev, job_id),
                    )
                    action = "cancelled"
                else:
                    self._conn.execute(
                        """
                        UPDATE jobs
                           SET status = 'cancelling', stage_label = '停止中...',
                               updated_at = ?, revision = ?
                         WHERE job_id = ?
                        """,
                        (now, rev, job_id),
                    )
                    action = "cancelling"
                updated = self._conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                self._conn.execute("COMMIT;")
                return (action, self._row_to_dict(updated) if updated else None)
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    def finish_run(
        self,
        job_id: str,
        run_id: str,
        *,
        status: str,
        subtitle_cue_count: int | None = None,
        duration_s: float | None = None,
        generation_dir: str = "",
        error_code: str = "",
        error_message: str = "",
    ) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if row is None or row["run_id"] != run_id:
                    self._conn.execute("COMMIT;")
                    return None
                rev = self._bump_revision_in_tx()
                now = time.time()
                pct = 100.0 if status == "done" else float(row["progress_pct"])
                label_map = {
                    "done": "已完成",
                    "cancelled": "已取消",
                    "export_failed": "字幕导出失败",
                    "failed": "失败",
                }
                self._conn.execute(
                    """
                    UPDATE jobs
                       SET status = ?, stage = ?, stage_label = ?, progress_pct = ?,
                           subtitle_cue_count = COALESCE(?, subtitle_cue_count),
                           duration_s = COALESCE(?, duration_s),
                           generation_dir = CASE WHEN ? != '' THEN ? ELSE generation_dir END,
                           error_code = ?, error_message = ?,
                           updated_at = ?, revision = ?
                     WHERE job_id = ? AND run_id = ?
                    """,
                    (
                        status,
                        status,
                        label_map.get(status, status),
                        pct,
                        subtitle_cue_count,
                        round(float(duration_s), 2) if duration_s is not None else None,
                        generation_dir,
                        generation_dir,
                        error_code,
                        error_message,
                        now,
                        rev,
                        job_id,
                        run_id,
                    ),
                )
                updated = self._conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                self._conn.execute("COMMIT;")
                return self._row_to_dict(updated) if updated else None
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    def prepare_retry(
        self,
        job_id: str,
        *,
        backend: str,
        target_lang: str,
        max_workers: int,
    ) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT;")
                    return None
                if row["status"] in ACTIVE_STATUSES:
                    raise ValueError("任务仍在运行中，无需重试")

                conflict = self._conn.execute(
                    """
                    SELECT job_id FROM jobs
                     WHERE output_srt_norm = ?
                       AND job_id != ?
                       AND status IN ('queued', 'running', 'cancelling')
                     LIMIT 1
                    """,
                    (row["output_srt_norm"], job_id),
                ).fetchone()
                if conflict is not None:
                    raise OutputConflictError(
                        str(row["output_srt_path"]),
                        existing_job_id=str(conflict["job_id"]),
                    )

                rev = self._bump_revision_in_tx()
                now = time.time()
                new_run_id = uuid.uuid4().hex[:12]
                new_srt = compute_output_srt_path(
                    Path(row["video_path"]),
                    str(row["output_dir"]),
                    mode=str(row["mode"]),
                )
                self._conn.execute(
                    """
                    UPDATE jobs
                       SET run_id = ?, status = 'queued', stage = 'queued',
                           stage_label = '排队等待中',
                           progress_pct = CASE WHEN status = 'export_failed' THEN 96.0 ELSE 0.0 END,
                           done_units = 0, total_units = 0,
                           duration_s = NULL,
                           backend = ?, target_lang = ?, max_workers = ?,
                           output_srt_path = ?, output_srt_norm = ?,
                           error_code = '', error_message = '',
                           updated_at = ?, revision = ?
                     WHERE job_id = ?
                    """,
                    (
                        new_run_id,
                        backend,
                        target_lang,
                        max(1, int(max_workers)),
                        str(new_srt),
                        str(new_srt).lower(),
                        now,
                        rev,
                        job_id,
                    ),
                )
                updated = self._conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                self._conn.execute("COMMIT;")
                return self._row_to_dict(updated) if updated else None
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    def delete_job(self, job_id: str) -> tuple[bool, int]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT status FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT;")
                    return (False, self.current_revision())
                if row["status"] in ACTIVE_STATUSES:
                    raise ValueError("任务正在运行或停止中，请等待停止完成后再删除")
                rev = self._bump_revision_in_tx()
                now = time.time()
                self._conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
                self._conn.execute(
                    """
                    INSERT INTO tombstones(job_id, deleted_revision, deleted_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        deleted_revision = excluded.deleted_revision,
                        deleted_at = excluded.deleted_at
                    """,
                    (job_id, rev, now),
                )
                self._conn.execute("COMMIT;")
                return (True, rev)
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    def clear_finished_jobs(self) -> tuple[list[str], int]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                rows = self._conn.execute(
                    "SELECT job_id FROM jobs WHERE status IN ('done', 'failed', 'cancelled', 'export_failed')"
                ).fetchall()
                if not rows:
                    self._conn.execute("COMMIT;")
                    return ([], self.current_revision())
                rev = self._bump_revision_in_tx()
                now = time.time()
                removed = [str(r["job_id"]) for r in rows]
                self._conn.executemany(
                    "DELETE FROM jobs WHERE job_id = ?", [(jid,) for jid in removed]
                )
                self._conn.executemany(
                    """
                    INSERT INTO tombstones(job_id, deleted_revision, deleted_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        deleted_revision = excluded.deleted_revision,
                        deleted_at = excluded.deleted_at
                    """,
                    [(jid, rev, now) for jid in removed],
                )
                self._conn.execute("COMMIT;")
                return (removed, rev)
            except BaseException:
                self._conn.execute("ROLLBACK;")
                raise

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(row["job_id"]),
            "job_id": str(row["job_id"]),
            "run_id": str(row["run_id"]),
            "status": str(row["status"]),
            "video_path": str(row["video_path"]),
            "video_name": str(row["video_name"]),
            "output_dir": str(row["output_dir"]),
            "output_path": str(row["output_srt_path"]),
            "mode": str(row["mode"]),
            "target_lang": str(row["target_lang"]),
            "backend": str(row["backend"]),
            "max_workers": int(row["max_workers"]),
            "stage": str(row["stage"]),
            "stage_label": str(row["stage_label"]),
            "progress": round(float(row["progress_pct"]), 1),
            "done_units": int(row["done_units"]),
            "total_units": int(row["total_units"]),
            "subtitle_cue_count": row["subtitle_cue_count"],
            "duration_s": (
                round(float(row["duration_s"]), 2)
                if row["duration_s"] is not None
                else None
            ),
            "error_code": str(row["error_code"]),
            "error": str(row["error_message"]),
            "generation_dir": str(row["generation_dir"]),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
            "revision": int(row["revision"]),
        }
