"""ACID SQLite WAL job store with monotonic epoch/revision and tombstones."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.errors import OutputConflictError

ACTIVE_STATUSES = frozenset({"queued", "running", "cancelling", "paused"})
INFLIGHT_STATUSES = frozenset({"queued", "running", "cancelling"})
REORDERABLE_STATUSES = frozenset({"queued", "paused"})
TERMINAL_STATUSES = frozenset({"done", "failed", "cancelled", "export_failed"})
_ACTIVE_SQL = "('queued', 'running', 'cancelling', 'paused')"
_INFLIGHT_SQL = "('queued', 'running', 'cancelling')"
_REORDERABLE_SQL = "('queued', 'paused')"
_TERMINAL_LABELS = {
    "done": "已完成",
    "paused": "已暂停",
    "cancelled": "已取消",
    "export_failed": "字幕导出失败",
    "failed": "失败",
}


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
    return hashlib.blake2b(
        f"{str(video_path).lower()}|{mode}|{str(output_srt_path).lower()}|{uuid.uuid4().hex}".encode("utf-8"),
        digest_size=8,
    ).hexdigest()


@dataclass(frozen=True)
class NewJobRequest:
    video_path: Path
    output_dir: str
    mode: str  # zh | bilingual | ja_only
    target_lang: str
    backend: str
    max_workers: int = 4


class JobStore:
    """SQLite WAL job queue with monotonic epoch/revision and delete tombstones."""

    def __init__(self, db_path: Path, *, recover_interrupted: bool = True) -> None:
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
        if recover_interrupted:
            self._recover_interrupted_jobs()

    @property
    def epoch(self) -> int:
        return self._epoch

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                yield
                self._conn.execute("COMMIT;")
            except BaseException:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK;")
                raise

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
                    queue_order INTEGER NOT NULL DEFAULT 0,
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
                INSERT OR IGNORE INTO meta(key, int_val) VALUES ('revision', 0);
                """
            )
            with self._tx():
                cols = {str(r["name"]) for r in self._conn.execute("PRAGMA table_info(jobs)")}
                if "duration_s" not in cols:
                    self._conn.execute("ALTER TABLE jobs ADD COLUMN duration_s REAL")
                if "queue_order" not in cols:
                    self._conn.execute("ALTER TABLE jobs ADD COLUMN queue_order INTEGER NOT NULL DEFAULT 0")
                    existing = self._conn.execute(
                        "SELECT job_id FROM jobs ORDER BY created_at ASC, rowid ASC"
                    ).fetchall()
                    self._conn.executemany(
                        "UPDATE jobs SET queue_order = ? WHERE job_id = ?",
                        [(idx, str(r["job_id"])) for idx, r in enumerate(existing, start=1)],
                    )

    def _advance_epoch(self) -> int:
        with self._tx():
            row = self._conn.execute("SELECT int_val FROM meta WHERE key = 'epoch'").fetchone()
            prev = int(row["int_val"]) if row is not None else 0
            next_epoch = max(int(time.time() * 1000), prev + 1)
            self._conn.execute(
                "INSERT INTO meta(key, int_val) VALUES ('epoch', ?) "
                "ON CONFLICT(key) DO UPDATE SET int_val = excluded.int_val",
                (next_epoch,),
            )
            return next_epoch

    def _bump_revision_in_tx(self) -> int:
        self._conn.execute("UPDATE meta SET int_val = int_val + 1 WHERE key = 'revision'")
        row = self._conn.execute("SELECT int_val FROM meta WHERE key = 'revision'").fetchone()
        return int(row["int_val"])

    def _fetch_job_dict(self, job_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def _tombstone_ids(self, job_ids: list[str], rev: int, now: float) -> None:
        self._conn.executemany("DELETE FROM jobs WHERE job_id = ?", [(jid,) for jid in job_ids])
        self._conn.executemany(
            "INSERT INTO tombstones(job_id, deleted_revision, deleted_at) VALUES (?, ?, ?) "
            "ON CONFLICT(job_id) DO UPDATE SET "
            "deleted_revision = excluded.deleted_revision, deleted_at = excluded.deleted_at",
            [(jid, rev, now) for jid in job_ids],
        )

    def current_revision(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT int_val FROM meta WHERE key = 'revision'").fetchone()
            return int(row["int_val"]) if row is not None else 0

    def _next_queue_order_in_tx(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(queue_order), 0) AS m FROM jobs").fetchone()
        return int(row["m"]) + 1 if row is not None else 1

    def _is_queue_paused_in_tx(self) -> bool:
        has_paused = (
            self._conn.execute("SELECT 1 FROM jobs WHERE status = 'paused' LIMIT 1").fetchone()
            is not None
        )
        if not has_paused:
            return False
        has_live = (
            self._conn.execute("SELECT 1 FROM jobs WHERE status IN ('queued', 'running') LIMIT 1").fetchone()
            is not None
        )
        return not has_live

    def is_queue_paused(self) -> bool:
        with self._lock:
            return self._is_queue_paused_in_tx()

    def _recover_interrupted_jobs(self) -> None:
        with self._tx():
            rows = self._conn.execute(
                f"SELECT job_id, status FROM jobs WHERE status IN {_INFLIGHT_SQL}"
            ).fetchall()
            if not rows:
                return
            rev = self._bump_revision_in_tx()
            now = time.time()
            for r in rows:
                is_cancel = r["status"] == "cancelling"
                status = "cancelled" if is_cancel else "failed"
                self._conn.execute(
                    "UPDATE jobs SET status = ?, stage = ?, stage_label = ?, "
                    "error_code = ?, error_message = ?, updated_at = ?, revision = ? "
                    "WHERE job_id = ?",
                    (
                        status,
                        status,
                        "已取消" if is_cancel else "中断待重试",
                        "CANCELLED" if is_cancel else "INTERRUPTED",
                        "任务已在退出前取消"
                        if is_cancel
                        else "上次运行因程序退出而中断，点击重试可自动复用已完成缓存继续",
                        now,
                        rev,
                        r["job_id"],
                    ),
                )

    def submit_batch(
        self,
        requests: list[NewJobRequest],
        *,
        paused: bool | None = False,
    ) -> tuple[list[str], list[str], int]:
        """Atomically submit video jobs; raises ``OutputConflictError`` on conflicting output SRT."""
        if not requests:
            return ([], [], self.current_revision())

        planned: list[tuple[NewJobRequest, Path, Path, str]] = []
        seen_batch: dict[str, tuple[str, str, str]] = {}
        for req in requests:
            vpath = Path(req.video_path).expanduser().resolve()
            srt_path = compute_output_srt_path(vpath, req.output_dir, mode=req.mode)
            srt_norm = str(srt_path).lower()
            ident = (str(vpath).lower(), req.mode, req.target_lang)
            if srt_norm in seen_batch and seen_batch[srt_norm] != ident:
                raise OutputConflictError(str(srt_path), existing_job_id=None)
            seen_batch[srt_norm] = ident
            planned.append((req, vpath, srt_path, srt_norm))

        with self._tx():
            reusable: dict[str, str] = {}
            for req, vpath, srt_path, srt_norm in planned:
                active = self._conn.execute(
                    "SELECT job_id, video_path, mode, target_lang, status FROM jobs "
                    f"WHERE output_srt_norm = ? AND status IN {_ACTIVE_SQL} LIMIT 1",
                    (srt_norm,),
                ).fetchone()
                if active is not None:
                    same_spec = (
                        str(active["video_path"]).lower() == str(vpath).lower()
                        and active["mode"] == req.mode
                        and active["target_lang"] == req.target_lang
                        and active["status"] != "cancelling"
                    )
                    if not same_spec:
                        raise OutputConflictError(str(srt_path), existing_job_id=str(active["job_id"]))
                    reusable[srt_norm] = str(active["job_id"])

            start_paused = self._is_queue_paused_in_tx() if paused is None else bool(paused)
            init_status = "paused" if start_paused else "queued"
            init_label = "已暂停" if start_paused else "排队等待中"
            next_order = self._next_queue_order_in_tx()
            rev = self._bump_revision_in_tx()
            now = time.time()
            result_ids: list[str] = []
            newly_created: list[str] = []
            for req, vpath, srt_path, srt_norm in planned:
                if srt_norm in reusable:
                    result_ids.append(reusable[srt_norm])
                    continue
                jid = make_job_id(vpath, req.mode, srt_path)
                reusable[srt_norm] = jid
                self._conn.execute("DELETE FROM tombstones WHERE job_id = ?", (jid,))
                self._conn.execute(
                    "INSERT INTO jobs("
                    "job_id, run_id, status, video_path, video_name, output_dir, output_srt_path, output_srt_norm, "
                    "mode, target_lang, backend, max_workers, stage, stage_label, progress_pct, done_units, total_units, "
                    "subtitle_cue_count, error_code, error_message, generation_dir, queue_order, created_at, updated_at, revision"
                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, 0, 0, NULL, '', '', '', ?, ?, ?, ?)",
                    (
                        jid,
                        uuid.uuid4().hex[:12],
                        init_status,
                        str(vpath),
                        vpath.name,
                        str(req.output_dir or "").strip(),
                        str(srt_path),
                        srt_norm,
                        req.mode,
                        req.target_lang,
                        req.backend,
                        max(1, int(req.max_workers)),
                        init_status,
                        init_label,
                        next_order,
                        now,
                        now,
                        rev,
                    ),
                )
                next_order += 1
                result_ids.append(jid)
                newly_created.append(jid)
            return (result_ids, newly_created, rev)

    def list_jobs(self) -> tuple[list[dict[str, Any]], int, int]:
        with self._lock:
            rev = self.current_revision()
            rows = self._conn.execute(
                "SELECT * FROM jobs ORDER BY "
                "CASE WHEN status IN ('running', 'cancelling') THEN 0 "
                f"WHEN status IN {_REORDERABLE_SQL} THEN 1 ELSE 2 END ASC, "
                f"CASE WHEN status IN {_REORDERABLE_SQL} THEN queue_order ELSE 0 END ASC, "
                f"CASE WHEN status IN {_REORDERABLE_SQL} THEN rowid ELSE 0 END ASC, "
                "updated_at DESC, rowid DESC"
            ).fetchall()
            return ([self._row_to_dict(r) for r in rows], self._epoch, rev)

    def get_job(self, job_id: str) -> tuple[dict[str, Any] | None, bool, int, int]:
        with self._lock:
            rev = self.current_revision()
            job = self._fetch_job_dict(job_id)
            if job is not None:
                return (job, False, self._epoch, rev)
            tomb = self._conn.execute(
                "SELECT 1 FROM tombstones WHERE job_id = ?", (job_id,)
            ).fetchone()
            return (None, tomb is not None, self._epoch, rev)

    def has_active_jobs(self) -> bool:
        with self._lock:
            return (
                self._conn.execute(
                    f"SELECT 1 FROM jobs WHERE status IN {_ACTIVE_SQL} LIMIT 1"
                ).fetchone()
                is not None
            )

    def has_inflight_jobs(self) -> bool:
        with self._lock:
            return (
                self._conn.execute(
                    f"SELECT 1 FROM jobs WHERE status IN {_INFLIGHT_SQL} LIMIT 1"
                ).fetchone()
                is not None
            )

    def has_paused_jobs(self) -> bool:
        with self._lock:
            return (
                self._conn.execute(
                    "SELECT 1 FROM jobs WHERE status = 'paused' LIMIT 1"
                ).fetchone()
                is not None
            )

    def failed_job_ids(self) -> set[str]:
        """Return job IDs whose extracted audio under `tmp/jobs/` should be retained on exit."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE status IN ('failed', 'export_failed', 'paused')"
            ).fetchall()
            return {str(r["job_id"]) for r in rows}

    def protected_tmp_job_ids(self) -> set[str]:
        """Job IDs whose `tmp/jobs/<id>/` must never be removed by storage cleanup."""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT job_id FROM jobs WHERE status IN {_ACTIVE_SQL}"
            ).fetchall()
            return {str(r["job_id"]) for r in rows}

    def failed_tmp_job_ids(self) -> set[str]:
        """Failed / export_failed job IDs whose `tmp/jobs/<id>/` audio is kept for retry unless user opts to clear."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE status IN ('failed', 'export_failed')"
            ).fetchall()
            return {str(r["job_id"]) for r in rows}

    def protected_output_dir_names(self, outputs_root: Path) -> set[str]:
        """Top-level `outputs/<name>` dirs referenced by non-terminal or `export_failed` jobs (incl. paused retries)."""
        root_resolved = Path(outputs_root).resolve()
        protected: set[str] = set()
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id, generation_dir FROM jobs "
                "WHERE status IN ('queued', 'running', 'cancelling', 'paused', 'export_failed')"
            ).fetchall()
        for row in rows:
            jid = str(row["job_id"] or "").strip()
            if jid:
                protected.add(jid)
            raw_gen = str(row["generation_dir"] or "").strip()
            if not raw_gen:
                continue
            try:
                gen_path = Path(raw_gen).resolve()
                if gen_path.is_relative_to(root_resolved):
                    rel_parts = gen_path.relative_to(root_resolved).parts
                    if rel_parts:
                        protected.add(rel_parts[0])
            except (OSError, ValueError):
                continue
        return protected

    def submit_and_start(self, req: NewJobRequest) -> dict[str, Any]:
        """Atomically insert a single job directly in `running` state (used by CLI so Web dispatch cannot steal it)."""
        vpath = Path(req.video_path).expanduser().resolve()
        srt_path = compute_output_srt_path(vpath, req.output_dir, mode=req.mode)
        srt_norm = str(srt_path).lower()
        with self._tx():
            active = self._conn.execute(
                f"SELECT job_id FROM jobs WHERE output_srt_norm = ? AND status IN {_ACTIVE_SQL} LIMIT 1",
                (srt_norm,),
            ).fetchone()
            if active is not None:
                raise OutputConflictError(str(srt_path), existing_job_id=str(active["job_id"]))
            jid = make_job_id(vpath, req.mode, srt_path)
            rev = self._bump_revision_in_tx()
            now = time.time()
            next_order = self._next_queue_order_in_tx()
            self._conn.execute("DELETE FROM tombstones WHERE job_id = ?", (jid,))
            self._conn.execute(
                "INSERT INTO jobs("
                "job_id, run_id, status, video_path, video_name, output_dir, output_srt_path, output_srt_norm, "
                "mode, target_lang, backend, max_workers, stage, stage_label, progress_pct, done_units, total_units, "
                "subtitle_cue_count, error_code, error_message, generation_dir, queue_order, created_at, updated_at, revision"
                ") VALUES (?, ?, 'running', ?, ?, ?, ?, ?, ?, ?, ?, ?, 'probing', '读取媒体信息', 1.0, 0, 0, NULL, '', '', '', ?, ?, ?, ?)",
                (
                    jid,
                    uuid.uuid4().hex[:12],
                    str(vpath),
                    vpath.name,
                    str(req.output_dir or "").strip(),
                    str(srt_path),
                    srt_norm,
                    req.mode,
                    req.target_lang,
                    req.backend,
                    max(1, int(req.max_workers)),
                    next_order,
                    now,
                    now,
                    rev,
                ),
            )
            row = self._fetch_job_dict(jid)
            assert row is not None
            return row

    def claim_next_queued_job(self) -> dict[str, Any] | None:
        """Atomically claim the earliest queued job ordered by `queue_order` and transition it to `running`."""
        with self._tx():
            row = self._conn.execute(
                "SELECT job_id FROM jobs WHERE status = 'queued' ORDER BY queue_order ASC, rowid ASC LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            job_id = str(row["job_id"])
            rev = self._bump_revision_in_tx()
            self._conn.execute(
                "UPDATE jobs SET status = 'running', stage = 'probing', stage_label = '读取媒体信息', "
                "progress_pct = MAX(progress_pct, 1.0), error_code = '', error_message = '', updated_at = ?, revision = ? "
                "WHERE job_id = ? AND status = 'queued'",
                (time.time(), rev, job_id),
            )
            return self._fetch_job_dict(job_id)

    def pause_all(self) -> tuple[list[str], int, int]:
        """Transition all queued jobs to `paused` and return currently running job IDs for cooperative stop."""
        with self._tx():
            running_rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE status = 'running'"
            ).fetchall()
            running_ids = [str(r["job_id"]) for r in running_rows]
            queued_cnt = int(
                self._conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'queued'").fetchone()[0]
            )
            if queued_cnt == 0:
                return (running_ids, 0, self.current_revision())
            rev = self._bump_revision_in_tx()
            self._conn.execute(
                "UPDATE jobs SET status = 'paused', stage = 'paused', stage_label = '已暂停', "
                "error_code = '', error_message = '', updated_at = ?, revision = ? "
                "WHERE status = 'queued'",
                (time.time(), rev),
            )
            return (running_ids, queued_cnt, rev)

    def resume_all(self) -> tuple[int, int]:
        """Transition all `paused` jobs back to `queued` while preserving their `queue_order`."""
        with self._tx():
            paused_cnt = int(
                self._conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'paused'").fetchone()[0]
            )
            if paused_cnt == 0:
                return (0, self.current_revision())
            rev = self._bump_revision_in_tx()
            self._conn.execute(
                "UPDATE jobs SET status = 'queued', stage = 'queued', stage_label = '排队等待中', "
                "error_code = '', error_message = '', updated_at = ?, revision = ? "
                "WHERE status = 'paused'",
                (time.time(), rev),
            )
            return (paused_cnt, rev)

    def move_job_next(self, job_id: str) -> dict[str, Any] | None:
        """Promote a queued or paused job to the front of the pending execution order."""
        with self._tx():
            row = self._conn.execute(
                "SELECT status, queue_order FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None:
                return None
            if str(row["status"]) not in REORDERABLE_STATUSES:
                raise ValueError("仅排队中或已暂停的任务可设为下一个处理")
            rows = self._conn.execute(
                f"SELECT job_id FROM jobs WHERE status IN {_REORDERABLE_SQL} ORDER BY queue_order ASC, rowid ASC"
            ).fetchall()
            ids = [str(r["job_id"]) for r in rows]
            ordered = [job_id] + [jid for jid in ids if jid != job_id]
            if ordered == ids and int(row["queue_order"]) == 1:
                return self._fetch_job_dict(job_id)
            rev = self._bump_revision_in_tx()
            self._conn.executemany(
                "UPDATE jobs SET queue_order = ?, revision = ? WHERE job_id = ?",
                [(idx, rev, jid) for idx, jid in enumerate(ordered, start=1)],
            )
            return self._fetch_job_dict(job_id)

    def start_run(self, job_id: str) -> dict[str, Any] | None:
        with self._tx():
            row = self._conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None or row["status"] != "queued":
                return None
            rev = self._bump_revision_in_tx()
            self._conn.execute(
                "UPDATE jobs SET status = 'running', stage = 'probing', stage_label = '读取媒体信息', "
                "progress_pct = 1.0, error_code = '', error_message = '', updated_at = ?, revision = ? "
                "WHERE job_id = ?",
                (time.time(), rev, job_id),
            )
            return self._fetch_job_dict(job_id)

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
        with self._tx():
            row = self._conn.execute(
                "SELECT run_id, status, progress_pct FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None or row["run_id"] != run_id or row["status"] in TERMINAL_STATUSES or row["status"] == "paused":
                return None
            rev = self._bump_revision_in_tx()
            now = time.time()
            if row["status"] == "cancelling":
                self._conn.execute(
                    "UPDATE jobs SET done_units = ?, total_units = ?, updated_at = ?, revision = ? "
                    "WHERE job_id = ? AND run_id = ?",
                    (int(done_units), int(total_units), now, rev, job_id, run_id),
                )
            else:
                clamped_pct = max(float(row["progress_pct"]), min(99.5, float(percent)))
                self._conn.execute(
                    "UPDATE jobs SET stage = ?, stage_label = ?, progress_pct = ?, "
                    "done_units = ?, total_units = ?, updated_at = ?, revision = ? "
                    "WHERE job_id = ? AND run_id = ?",
                    (stage, stage_label, clamped_pct, int(done_units), int(total_units), now, rev, job_id, run_id),
                )
            return rev

    def request_cancel(self, job_id: str) -> tuple[str, dict[str, Any] | None]:
        """Mark queued job cancelled immediately or active running job as cancelling."""
        with self._tx():
            row = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return ("missing", None)
            status = str(row["status"])
            if status in TERMINAL_STATUSES:
                return ("terminal", self._row_to_dict(row))
            rev = self._bump_revision_in_tx()
            now = time.time()
            if status in REORDERABLE_STATUSES:
                self._conn.execute(
                    "UPDATE jobs SET status = 'cancelled', stage = 'cancelled', stage_label = '已取消', "
                    "error_code = 'CANCELLED', error_message = '任务已取消', updated_at = ?, revision = ? "
                    "WHERE job_id = ?",
                    (now, rev, job_id),
                )
                return ("cancelled", self._fetch_job_dict(job_id))
            self._conn.execute(
                "UPDATE jobs SET status = 'cancelling', stage_label = '停止中...', updated_at = ?, revision = ? "
                "WHERE job_id = ?",
                (now, rev, job_id),
            )
            return ("cancelling", self._fetch_job_dict(job_id))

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
        with self._tx():
            row = self._conn.execute(
                "SELECT run_id, status, progress_pct, queue_order FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None or row["run_id"] != run_id:
                return None
            # Single-job cancel always wins over an in-flight pause stop.
            if status == "paused" and str(row["status"]) == "cancelling":
                status = "cancelled"
                error_code = "CANCELLED"
                error_message = "任务已取消"
            rev = self._bump_revision_in_tx()
            pct = 100.0 if status == "done" else float(row["progress_pct"])
            next_order = int(row["queue_order"])
            if status == "paused":
                min_row = self._conn.execute(
                    f"SELECT MIN(queue_order) AS m FROM jobs WHERE status IN {_REORDERABLE_SQL} AND job_id != ?",
                    (job_id,),
                ).fetchone()
                if min_row is not None and min_row["m"] is not None:
                    next_order = min(next_order, int(min_row["m"]) - 1)
            self._conn.execute(
                "UPDATE jobs SET status = ?, stage = ?, stage_label = ?, progress_pct = ?, "
                "queue_order = ?, "
                "subtitle_cue_count = COALESCE(?, subtitle_cue_count), "
                "duration_s = COALESCE(?, duration_s), "
                "generation_dir = CASE WHEN ? != '' THEN ? ELSE generation_dir END, "
                "error_code = ?, error_message = ?, updated_at = ?, revision = ? "
                "WHERE job_id = ? AND run_id = ?",
                (
                    status,
                    status,
                    _TERMINAL_LABELS.get(status, status),
                    pct,
                    next_order,
                    subtitle_cue_count,
                    round(float(duration_s), 2) if duration_s is not None else None,
                    generation_dir,
                    generation_dir,
                    error_code,
                    error_message,
                    time.time(),
                    rev,
                    job_id,
                    run_id,
                ),
            )
            return self._fetch_job_dict(job_id)

    def prepare_retry(
        self,
        job_id: str,
        *,
        backend: str,
        target_lang: str,
        max_workers: int,
        paused: bool | None = False,
    ) -> dict[str, Any] | None:
        with self._tx():
            row = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            if row["status"] in ACTIVE_STATUSES:
                raise ValueError("任务尚未结束，无需重试")
            conflict = self._conn.execute(
                "SELECT job_id FROM jobs WHERE output_srt_norm = ? AND job_id != ? "
                f"AND status IN {_ACTIVE_SQL} LIMIT 1",
                (row["output_srt_norm"], job_id),
            ).fetchone()
            if conflict is not None:
                raise OutputConflictError(str(row["output_srt_path"]), existing_job_id=str(conflict["job_id"]))

            start_paused = self._is_queue_paused_in_tx() if paused is None else bool(paused)
            init_status = "paused" if start_paused else "queued"
            init_label = "已暂停" if start_paused else "排队等待中"
            next_order = self._next_queue_order_in_tx()
            rev = self._bump_revision_in_tx()
            new_srt = compute_output_srt_path(Path(row["video_path"]), str(row["output_dir"]), mode=str(row["mode"]))
            is_export_retry = row["status"] == "export_failed"
            self._conn.execute(
                "UPDATE jobs SET run_id = ?, status = ?, stage = ?, stage_label = ?, "
                "progress_pct = ?, done_units = 0, total_units = 0, duration_s = NULL, "
                "backend = ?, target_lang = ?, max_workers = ?, generation_dir = ?, queue_order = ?, "
                "output_srt_path = ?, output_srt_norm = ?, error_code = '', error_message = '', "
                "updated_at = ?, revision = ? WHERE job_id = ?",
                (
                    uuid.uuid4().hex[:12],
                    init_status,
                    init_status,
                    init_label,
                    96.0 if is_export_retry else 0.0,
                    str(row["backend"]) if is_export_retry else backend,
                    str(row["target_lang"]) if is_export_retry else target_lang,
                    max(1, int(row["max_workers"] if is_export_retry else max_workers)),
                    str(row["generation_dir"] or "") if is_export_retry else "",
                    next_order,
                    str(new_srt),
                    str(new_srt).lower(),
                    time.time(),
                    rev,
                    job_id,
                ),
            )
            return self._fetch_job_dict(job_id)

    def delete_job(self, job_id: str) -> tuple[bool, int]:
        with self._tx():
            row = self._conn.execute("SELECT status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                return (False, self.current_revision())
            if row["status"] in ACTIVE_STATUSES:
                raise ValueError("任务正在运行或停止中，请等待停止完成后再删除")
            rev = self._bump_revision_in_tx()
            self._tombstone_ids([job_id], rev, time.time())
            return (True, rev)

    def clear_finished_jobs(self) -> tuple[list[str], int]:
        with self._tx():
            rows = self._conn.execute(
                "SELECT job_id FROM jobs WHERE status IN ('done', 'failed', 'cancelled', 'export_failed')"
            ).fetchall()
            if not rows:
                return ([], self.current_revision())
            rev = self._bump_revision_in_tx()
            removed = [str(r["job_id"]) for r in rows]
            self._tombstone_ids(removed, rev, time.time())
            return (removed, rev)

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
            "duration_s": round(float(row["duration_s"]), 2) if row["duration_s"] is not None else None,
            "error_code": str(row["error_code"]),
            "error": str(row["error_message"]),
            "generation_dir": str(row["generation_dir"]),
            "queue_order": int(row["queue_order"]),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
            "revision": int(row["revision"]),
        }
