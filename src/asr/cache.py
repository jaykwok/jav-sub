"""SQLite-backed content-addressed ASR chunk cache with LRU eviction and legacy migration."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from core.paths import is_reparse_point, is_safe_workspace_path
from core.settings import ConfigSnapshot

logger = logging.getLogger(__name__)

ASR_CACHE_SCHEMA = "moss_asr_chunk_v3"
ASR_CACHE_SCHEMA_VER = 3
ASR_CACHE_DB_NAME = "chunks.db"

DEFAULT_MAX_CACHE_ENTRIES = 50_000
DEFAULT_MAX_CACHE_BYTES = 512 * 1024 * 1024  # 512 MiB logical payload cap
PRUNE_TARGET_RATIO = 0.80
_TOUCH_UPDATE_THRESHOLD_S = 3600
_PRUNE_BATCH_SIZE = 2000
_INCREMENTAL_VACUUM_PAGES = 400


def compute_asr_signature(
    snapshot: ConfigSnapshot,
    *,
    model_sha256: str = "",
    mmproj_sha256: str = "",
) -> str:
    payload = {
        "schema": ASR_CACHE_SCHEMA,
        "repo": snapshot.get("ASR_MODEL_REPO"),
        "model_file": snapshot.get("ASR_MODEL_FILE"),
        "mmproj_file": snapshot.get("ASR_MMPROJ_FILE"),
        "model_sha256": str(model_sha256 or "").strip().lower(),
        "mmproj_sha256": str(mmproj_sha256 or "").strip().lower(),
        "gguf_path": snapshot.raw("ASR_GGUF_PATH"),
        "mmproj_path": snapshot.raw("ASR_MMPROJ_PATH"),
        "prompt": snapshot.raw("ASR_MOSS_PROMPT"),
        "hotwords": snapshot.raw("ASR_MOSS_HOTWORDS"),
        "max_new_tokens": snapshot.raw("ASR_MAX_NEW_TOKENS"),
        "tok_per_s": snapshot.get("ASR_MOSS_DECODE_TOKENS_PER_SECOND"),
        "rep_pen": snapshot.get("ASR_MOSS_REPETITION_PENALTY"),
        "rec_win": snapshot.get("ASR_MOSS_RECENT_REPEAT_WINDOW"),
        "rec_min": snapshot.get("ASR_MOSS_RECENT_REPEAT_MIN_COUNT"),
        "rec_pen": snapshot.get("ASR_MOSS_RECENT_REPEAT_PENALTY"),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.blake2b(encoded, digest_size=12).hexdigest()


def _is_corruption_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("malformed", "not a database", "corrupt", "file is encrypted", "disk image")
    )


def _validate_segments(raw: Any) -> list[dict[str, Any]] | None:
    """Strictly validate cached ASR segments; returns None on any malformed entry while keeping `[]` silence."""
    if not isinstance(raw, list):
        return None
    if not raw:
        return []
    validated: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        start = item.get("start")
        end = item.get("end")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
        ):
            return None
        try:
            start_f = float(start)
            end_f = float(end)
        except (TypeError, ValueError, OverflowError):
            return None
        if not (math.isfinite(start_f) and math.isfinite(end_f)) or end_f < start_f:
            return None
        text = item.get("text")
        if not isinstance(text, str):
            return None
        speaker = item.get("speaker", "")
        if speaker is not None and not isinstance(speaker, str):
            return None
        validated.append(
            {
                "start": start_f,
                "end": end_f,
                "speaker": speaker or "",
                "text": text,
            }
        )
    return validated


class AsrChunkCache:
    """Stores verified MOSS segment outputs in `cache/asr/chunks.db` keyed by `(signature, pcm_sha256)`."""

    def __init__(
        self,
        cache_root: Path,
        *,
        enabled: bool = True,
        max_entries: int = DEFAULT_MAX_CACHE_ENTRIES,
        max_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        workspace_root: Path | None = None,
    ) -> None:
        # Preserve original lexical path before resolve() so ancestor junction checks remain intact.
        self.cache_root = Path(os.path.normpath(os.path.abspath(str(cache_root))))
        if workspace_root is not None:
            self._workspace_root = Path(os.path.normpath(os.path.abspath(str(workspace_root))))
        elif self.cache_root.name.lower() == "asr" and self.cache_root.parent.name.lower() == "cache":
            self._workspace_root = self.cache_root.parent.parent
        else:
            self._workspace_root = self.cache_root.parent
        self.db_path = self.cache_root / ASR_CACHE_DB_NAME
        self.enabled = bool(enabled)
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1, int(max_bytes))
        self._conn: sqlite3.Connection | None = None
        self._disabled_due_to_error = False
        self._pending_touches: set[tuple[str, str]] = set()
        self._wrote_count = 0

    def __enter__(self) -> AsrChunkCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _legacy_entry_path(self, signature: str, pcm_sha256: str) -> Path:
        return self.cache_root / signature / pcm_sha256[:2] / f"{pcm_sha256}.json"

    def _ensure_conn(self, *, create: bool) -> sqlite3.Connection | None:
        if not self.enabled or self._disabled_due_to_error:
            return None
        if self._conn is not None:
            return self._conn
        if not create and not self.db_path.is_file():
            return None
        try:
            self.cache_root.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=5.0)
            # PRAGMA auto_vacuum MUST be set before any table creation on a fresh DB.
            conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS asr_chunks (
                    signature        TEXT NOT NULL,
                    pcm_sha256       TEXT NOT NULL,
                    schema_ver       INTEGER NOT NULL,
                    segments_json    BLOB NOT NULL,
                    payload_bytes    INTEGER NOT NULL,
                    created_at       INTEGER NOT NULL,
                    last_accessed_at INTEGER NOT NULL,
                    PRIMARY KEY (signature, pcm_sha256)
                ) WITHOUT ROWID
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_asr_chunks_lru "
                "ON asr_chunks(last_accessed_at)"
            )
            conn.commit()
            self._conn = conn
            return conn
        except (sqlite3.Error, OSError) as exc:
            self._handle_db_error("open/init", exc)
            return None

    def _handle_db_error(self, op: str, exc: BaseException) -> None:
        if _is_corruption_error(exc):
            self._disabled_due_to_error = True
            logger.warning(
                "ASR 缓存数据库已损坏，本轮已停用缓存（可在存储管理中清理重建）：%s (%s)",
                self.db_path,
                exc,
            )
            self._close_conn_quietly()
        else:
            logger.warning("ASR 缓存 %s 失败，已跳过：%s", op, exc)

    def _close_conn_quietly(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def _try_remove_legacy_json(self, path: Path) -> None:
        # Refuse lazy-migration deletion across any symlink/junction ancestor (including relocated cache dirs).
        if not is_safe_workspace_path(
            path,
            allowed_root=self.cache_root,
            workspace_root=self._workspace_root,
        ):
            logger.debug("跳过跨重解析点路径的旧 ASR JSON 回收：%s", path)
            return
        try:
            path.unlink(missing_ok=True)
            bucket_dir = path.parent
            sig_dir = bucket_dir.parent
            if (
                bucket_dir != self.cache_root
                and is_safe_workspace_path(
                    bucket_dir,
                    allowed_root=self.cache_root,
                    workspace_root=self._workspace_root,
                )
                and bucket_dir.is_dir()
            ):
                try:
                    bucket_dir.rmdir()
                except OSError:
                    return
            if (
                sig_dir != self.cache_root
                and is_safe_workspace_path(
                    sig_dir,
                    allowed_root=self.cache_root,
                    workspace_root=self._workspace_root,
                )
                and sig_dir.is_dir()
            ):
                try:
                    sig_dir.rmdir()
                except OSError:
                    return
        except OSError:
            pass

    def _read_legacy_json(self, signature: str, pcm_sha256: str) -> list[dict[str, Any]] | None:
        if len(signature) != 24 or len(pcm_sha256) < 2:
            return None
        path = self._legacy_entry_path(signature, pcm_sha256)
        if not path.is_file() or is_reparse_point(path):
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("schema") != ASR_CACHE_SCHEMA:
            return None
        segments = _validate_segments(data.get("segments"))
        if segments is None:
            logger.warning("旧 ASR JSON 缓存内容损坏，按未命中处理：%s/%s", signature, pcm_sha256[:8])
            return None
        # Migrate lazily into SQLite; delete legacy JSON only after DB commit succeeds and path is safe.
        if self.put(signature, pcm_sha256, segments):
            self._try_remove_legacy_json(path)
        return segments

    def get(self, signature: str, pcm_sha256: str) -> list[dict[str, Any]] | None:
        if not self.enabled or not signature or not pcm_sha256:
            return None
        conn = self._ensure_conn(create=False)
        if conn is not None:
            try:
                row = conn.execute(
                    "SELECT segments_json, last_accessed_at FROM asr_chunks "
                    "WHERE signature = ? AND pcm_sha256 = ? AND schema_ver = ?",
                    (signature, pcm_sha256, ASR_CACHE_SCHEMA_VER),
                ).fetchone()
                if row is not None:
                    raw_blob, last_accessed = row[0], int(row[1] or 0)
                    raw_text = raw_blob.decode("utf-8") if isinstance(raw_blob, (bytes, bytearray)) else str(raw_blob)
                    parsed = json.loads(raw_text)
                    segments = _validate_segments(parsed)
                    if segments is not None:
                        now = int(time.time())
                        if now - last_accessed >= _TOUCH_UPDATE_THRESHOLD_S:
                            self._pending_touches.add((signature, pcm_sha256))
                        return segments
                    logger.warning("ASR 缓存条目内容损坏，按未命中处理：%s/%s", signature, pcm_sha256[:8])
                    return None
            except (UnicodeDecodeError, ValueError):
                logger.warning("ASR 缓存条目 JSON 损坏，按未命中处理：%s/%s", signature, pcm_sha256[:8])
                return None
            except sqlite3.Error as exc:
                self._handle_db_error("read", exc)

        return self._read_legacy_json(signature, pcm_sha256)

    def put(
        self,
        signature: str,
        pcm_sha256: str,
        segments: list[dict[str, Any]],
        *,
        raw_text: str = "",
        duration_s: float = 0.0,
    ) -> bool:
        del raw_text, duration_s  # Kept for signature compatibility; unused by cache reads.
        if not self.enabled or not signature or not pcm_sha256:
            return False
        validated = _validate_segments(segments)
        if validated is None:
            logger.warning("拒绝写入格式异常的 ASR 缓存条目：%s/%s", signature, pcm_sha256[:8])
            return False
        conn = self._ensure_conn(create=True)
        if conn is None:
            return False
        blob = json.dumps(validated, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        now = int(time.time())
        try:
            conn.execute(
                """
                INSERT INTO asr_chunks (
                    signature, pcm_sha256, schema_ver, segments_json,
                    payload_bytes, created_at, last_accessed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(signature, pcm_sha256) DO UPDATE SET
                    schema_ver = excluded.schema_ver,
                    segments_json = excluded.segments_json,
                    payload_bytes = excluded.payload_bytes,
                    last_accessed_at = excluded.last_accessed_at
                """,
                (
                    signature,
                    pcm_sha256,
                    ASR_CACHE_SCHEMA_VER,
                    sqlite3.Binary(blob),
                    len(blob),
                    now,
                    now,
                ),
            )
            conn.commit()
            self._pending_touches.discard((signature, pcm_sha256))
            self._wrote_count += 1
            return True
        except (sqlite3.Error, OSError) as exc:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            self._handle_db_error("write", exc)
            return False

    def flush_touches(self) -> None:
        if not self._pending_touches or self._conn is None or self._disabled_due_to_error:
            self._pending_touches.clear()
            return
        now = int(time.time())
        items = [(now, sig, sha) for sig, sha in self._pending_touches]
        self._pending_touches.clear()
        try:
            self._conn.executemany(
                "UPDATE asr_chunks SET last_accessed_at = ? WHERE signature = ? AND pcm_sha256 = ?",
                items,
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            try:
                self._conn.rollback()
            except sqlite3.Error:
                pass
            self._handle_db_error("touch-flush", exc)

    def prune_if_needed(self, *, force: bool = False) -> int:
        if not force and self._wrote_count <= 0:
            return 0
        if self._disabled_due_to_error:
            return 0
        conn = self._ensure_conn(create=False)
        if conn is None:
            return 0
        try:
            row = conn.execute("SELECT COUNT(*), COALESCE(SUM(payload_bytes), 0) FROM asr_chunks").fetchone()
            if row is None:
                return 0
            total_count = int(row[0] or 0)
            total_bytes = int(row[1] or 0)
            if total_count <= self.max_entries and total_bytes <= self.max_bytes:
                return 0

            target_entries = max(0, int(self.max_entries * PRUNE_TARGET_RATIO))
            target_bytes = max(0, int(self.max_bytes * PRUNE_TARGET_RATIO))
            deleted_total = 0

            while total_count > target_entries or total_bytes > target_bytes:
                batch = conn.execute(
                    "SELECT signature, pcm_sha256, payload_bytes FROM asr_chunks "
                    "ORDER BY last_accessed_at ASC, created_at ASC LIMIT ?",
                    (_PRUNE_BATCH_SIZE,),
                ).fetchall()
                if not batch:
                    break
                to_delete: list[tuple[str, str]] = []
                for sig, sha, pbytes in batch:
                    if total_count <= target_entries and total_bytes <= target_bytes:
                        break
                    to_delete.append((str(sig), str(sha)))
                    total_count -= 1
                    total_bytes -= int(pbytes or 0)
                if not to_delete:
                    break
                conn.executemany(
                    "DELETE FROM asr_chunks WHERE signature = ? AND pcm_sha256 = ?",
                    to_delete,
                )
                conn.commit()
                deleted_total += len(to_delete)

            if deleted_total > 0:
                try:
                    # Must drain incremental_vacuum cursor with fetchall() so SQLite actually frees pages.
                    for _ in range(4):
                        before = int(conn.execute("PRAGMA freelist_count").fetchone()[0] or 0)
                        if before <= 0:
                            break
                        conn.execute(f"PRAGMA incremental_vacuum({_INCREMENTAL_VACUUM_PAGES})").fetchall()
                        after = int(conn.execute("PRAGMA freelist_count").fetchone()[0] or 0)
                        if after >= before:
                            break
                    conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
                except sqlite3.Error as exc:
                    logger.warning("ASR 缓存页面回收失败（不影响已淘汰记录）：%s", exc)
            return deleted_total
        except (sqlite3.Error, OSError) as exc:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            self._handle_db_error("prune", exc)
            return 0

    def close(self) -> None:
        if self._conn is None:
            self._pending_touches.clear()
            return
        try:
            self.flush_touches()
            if self._wrote_count > 0:
                self.prune_if_needed()
                self._wrote_count = 0
        finally:
            self._close_conn_quietly()
