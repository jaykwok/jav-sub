"""Unit tests for declarative SettingsManager, WorkspaceInstanceLock, and SQLite JobStore."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.errors import OutputConflictError
from core.paths import WorkspaceInstanceLock, WorkspacePaths
from core.settings import (
    SettingsManager,
    build_proxy_url,
    mask_secret,
    parse_proxy_url,
    validate_proxy_host,
    validate_proxy_port,
)
from core.store import JobStore, NewJobRequest


def test_settings_precedence_and_bounds_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "app")
    ws.ensure_runtime_dirs()
    ws.config_file.write_text(
        json.dumps(
            {
                "TRANSLATION_BACKEND": "openai",
                "SUBTITLE_LINGER_S": "-2.0",
                "ASR_MOSS_DECODE_TOKENS_PER_SECOND": "-5.0",
                "LLAMACPP_CTX_SIZE": "8192",
                "API_KEY": "sk-1234567890abcdef",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("TARGET_LANG", "English")

    mgr = SettingsManager(ws)
    snap = mgr.current()
    assert snap.translation_backend == "openai"
    assert snap.target_lang == "English"
    # Cap-like setting clamps to minimum 0.0; rate setting falls back to default 22.0.
    assert snap.get("SUBTITLE_LINGER_S") == 0.0
    assert snap.get("ASR_MOSS_DECODE_TOKENS_PER_SECOND") == 22.0
    assert snap.get("LLAMACPP_CTX_SIZE") == 8192
    assert mask_secret(snap.raw("API_KEY")) == "sk-1...cdef"
    assert len(snap.issues) == 2


def test_corrupt_config_json_is_never_clobbered_on_save(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "corrupt_app")
    ws.ensure_runtime_dirs()
    ws.config_file.write_text("{not-valid-json", encoding="utf-8")

    mgr = SettingsManager(ws)
    assert mgr.file_error
    with pytest.raises(ValueError, match="格式损坏"):
        mgr.save({"TARGET_LANG": "繁體中文"})
    assert ws.config_file.read_text(encoding="utf-8") == "{not-valid-json"


def test_settings_save_prunes_obsolete_keys_and_validates_style_bounds(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "prune_app")
    ws.ensure_runtime_dirs()
    ws.config_file.write_text(
        json.dumps(
            {
                "TARGET_LANG": "简体中文",
                "TRANSLATION_GLOSSARY": "ちんぽ-肉棒",
                "LEGACY_UNUSED_KEY": "stale",
                "TRANSLATION_STYLE": "风" * 450,
                "TRANSLATION_TERM_MALE": "词" * 24,
            }
        ),
        encoding="utf-8",
    )

    mgr = SettingsManager(ws)
    snap = mgr.current()
    assert snap.glossary == ""
    assert snap.term_female == "小穴"
    assert len(snap.translation_style) == 400
    assert len(snap.term_male) == 16
    assert {i.key for i in snap.issues} == {"TRANSLATION_STYLE", "TRANSLATION_TERM_MALE"}

    with pytest.raises(ValueError, match="未知配置项"):
        mgr.save({"UNKNOWN_SETTING_KEY": "1"})

    # Clearing a default body term persists as empty string and prunes obsolete keys.
    saved = mgr.save({"TRANSLATION_TERM_MALE": "", "TRANSLATION_STYLE": "自然口语"})
    assert saved.term_male == ""
    assert saved.term_female == "小穴"
    assert saved.translation_style == "自然口语"
    on_disk = json.loads(ws.config_file.read_text(encoding="utf-8"))
    assert "TRANSLATION_GLOSSARY" not in on_disk
    assert "LEGACY_UNUSED_KEY" not in on_disk
    assert on_disk["TRANSLATION_TERM_MALE"] == ""


def test_proxy_validation_and_url_roundtrip() -> None:
    assert validate_proxy_host("127.0.0.1") == "127.0.0.1"
    assert validate_proxy_host("::1") == "::1"
    with pytest.raises(ValueError):
        validate_proxy_host("http://127.0.0.1:7890")
    with pytest.raises(ValueError):
        validate_proxy_port("99999")

    url = build_proxy_url("socks5", "127.0.0.1", "1080")
    assert url == "socks5://127.0.0.1:1080"
    assert parse_proxy_url(url) == ("socks5", "127.0.0.1", "1080")


def test_workspace_instance_lock_preserves_failed_job_audio(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "lock_ws")
    ws.ensure_runtime_dirs()
    failed_audio = ws.jobs_tmp_dir / "job_failed" / "audio" / "clip.wav"
    failed_audio.parent.mkdir(parents=True)
    failed_audio.write_bytes(b"wav")
    stale_dir = ws.jobs_tmp_dir / "job_done"
    stale_dir.mkdir(parents=True)
    (stale_dir / "temp.txt").write_text("x", encoding="utf-8")

    lock = WorkspaceInstanceLock(ws)
    lock.acquire()
    assert lock.active_peer_count() == 0
    lock.release(preserve_job_ids={"job_failed"})

    assert failed_audio.is_file()
    assert not stale_dir.exists()


def test_sqlite_job_store_lifecycle_conflicts_and_tombstones(tmp_path: Path) -> None:
    v1 = tmp_path / "sample-a.mp4"
    v2 = tmp_path / "sample-b.mp4"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")

    store = JobStore(tmp_path / "state.db")
    try:
        req1 = NewJobRequest(
            video_path=v1,
            output_dir="",
            mode="zh",
            target_lang="简体中文",
            backend="llamacpp",
        )
        ids1, new1, rev1 = store.submit_batch([req1])
        assert len(ids1) == 1 and ids1 == new1

        # Re-submitting identical active request reuses existing job ID.
        ids_dup, new_dup, _ = store.submit_batch([req1])
        assert ids_dup == ids1
        assert new_dup == []

        # Conflicting mode writing to the exact same sample-a.srt raises 409 OutputConflictError.
        conflict_req = NewJobRequest(
            video_path=v1,
            output_dir="",
            mode="bilingual",
            target_lang="简体中文",
            backend="llamacpp",
        )
        with pytest.raises(OutputConflictError) as excinfo:
            store.submit_batch([conflict_req])
        assert excinfo.value.existing_job_id == ids1[0]

        jid = ids1[0]
        started = store.start_run(jid)
        assert started is not None and started["status"] == "running"
        run_id = started["run_id"]

        # Requesting cancel enters `cancelling`; subsequent progress cannot overwrite `cancelling`.
        action, cancelling_rec = store.request_cancel(jid)
        assert action == "cancelling" and cancelling_rec is not None
        store.update_progress(
            jid,
            run_id,
            stage="translating",
            stage_label="字幕翻译 2/4",
            percent=65.0,
            done_units=2,
            total_units=4,
        )
        mid, _, _, _ = store.get_job(jid)
        assert mid is not None
        assert mid["status"] == "cancelling"
        assert mid["done_units"] == 2

        done_rec = store.finish_run(jid, run_id, status="cancelled", error_code="CANCELLED", error_message="任务已取消")
        assert done_rec is not None and done_rec["status"] == "cancelled"

        deleted, del_rev = store.delete_job(jid)
        assert deleted and del_rev > rev1
        found, is_tomb, _, _ = store.get_job(jid)
        assert found is None and is_tomb is True
    finally:
        store.close()

    # Re-opening advances epoch strictly monotonically.
    store2 = JobStore(tmp_path / "state.db")
    try:
        assert store2.epoch > store.epoch
    finally:
        store2.close()


def test_store_prepare_retry_and_skip_recovery_when_peer_active(tmp_path: Path) -> None:
    db_path = tmp_path / "retry_state.db"
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"v")
    store = JobStore(db_path)
    try:
        ids, _, _ = store.submit_batch(
            [
                NewJobRequest(
                    video_path=video,
                    output_dir=str(tmp_path),
                    mode="zh",
                    target_lang="English",
                    backend="openai",
                    max_workers=2,
                )
            ]
        )
        jid = ids[0]
        run1 = store.start_run(jid)
        assert run1 is not None

        # Another instance opening the DB with recover_interrupted=False leaves the running job untouched.
        peer = JobStore(db_path, recover_interrupted=False)
        try:
            seen, _, _, _ = peer.get_job(jid)
            assert seen is not None and seen["status"] == "running"
        finally:
            peer.close()

        # export_failed retry keeps the archived generation and its original backend/language metadata.
        store.finish_run(
            jid,
            run1["run_id"],
            status="export_failed",
            generation_dir=str(tmp_path / "gen_en"),
            error_code="EXPORT_FAILED",
            error_message="disk full",
        )
        retried_export = store.prepare_retry(jid, backend="llamacpp", target_lang="简体中文", max_workers=6)
        assert retried_export is not None
        assert retried_export["backend"] == "openai"
        assert retried_export["target_lang"] == "English"
        assert retried_export["max_workers"] == 2
        assert retried_export["generation_dir"] == str(tmp_path / "gen_en")

        # Regular failed retry adopts updated settings and drops any stale generation directory.
        run2 = store.start_run(jid)
        assert run2 is not None
        store.finish_run(
            jid,
            run2["run_id"],
            status="failed",
            generation_dir=str(tmp_path / "gen_en"),
            error_code="ERROR",
            error_message="boom",
        )
        retried_full = store.prepare_retry(jid, backend="llamacpp", target_lang="简体中文", max_workers=6)
        assert retried_full is not None
        assert retried_full["backend"] == "llamacpp"
        assert retried_full["target_lang"] == "简体中文"
        assert retried_full["max_workers"] == 6
        assert retried_full["generation_dir"] == ""
    finally:
        store.close()


def test_store_rolls_back_and_recovers_after_commit_failure(tmp_path: Path) -> None:
    import sqlite3
    from typing import Any

    class _FailOnceCommitConn(sqlite3.Connection):
        fail_next_commit = False

        def execute(self, sql: str, parameters: Any = ()) -> sqlite3.Cursor:
            if self.fail_next_commit and sql.strip().upper().startswith("COMMIT"):
                self.fail_next_commit = False
                raise sqlite3.OperationalError("injected commit failure")
            return super().execute(sql, parameters)

    db_path = tmp_path / "commit_fail.db"
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"v")
    store = JobStore(db_path)
    orig_conn = store._conn
    faulty = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False, isolation_level=None, factory=_FailOnceCommitConn)
    faulty.row_factory = sqlite3.Row
    store._conn = faulty
    orig_conn.close()
    try:
        req = NewJobRequest(video_path=video, output_dir=str(tmp_path), mode="zh", target_lang="简体中文", backend="openai")
        faulty.fail_next_commit = True
        with pytest.raises(sqlite3.OperationalError, match="injected commit failure"):
            store.submit_batch([req])
        assert faulty.in_transaction is False
        ids, _, _ = store.submit_batch([req])
        assert len(ids) == 1
    finally:
        store.close()
