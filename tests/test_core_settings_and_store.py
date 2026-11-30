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
                "SUBTITLE_READING_CPS": "-5.0",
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
    # Cap-like setting clamps to minimum 0.0; rate setting falls back to default 7.0.
    assert snap.get("SUBTITLE_LINGER_S") == 0.0
    assert snap.get("SUBTITLE_READING_CPS") == 7.0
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
