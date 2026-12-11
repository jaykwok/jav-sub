"""In-memory ASGI tests for FastAPI routes, loopback security, and player launch commands."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.paths import WorkspacePaths
from web.app import create_app
from web.security import build_player_launch_command, scan_video_folder, validate_local_request


def test_loopback_security_guard_rules() -> None:
    assert validate_local_request("GET", "/api/jobs", [(b"host", b"127.0.0.1:2233")]) is None
    assert validate_local_request("GET", "/api/jobs", [(b"host", b"evil.example.com")]) is not None
    assert (
        validate_local_request(
            "POST",
            "/api/settings",
            [(b"host", b"127.0.0.1:2233"), (b"origin", b"null")],
        )
        is not None
    )
    assert (
        validate_local_request(
            "POST",
            "/api/settings",
            [(b"host", b"127.0.0.1:2233"), (b"origin", b"https://attacker.test")],
        )
        is not None
    )
    assert (
        validate_local_request(
            "POST",
            "/api/settings",
            [(b"host", b"127.0.0.1:2233"), (b"sec-fetch-site", b"cross-site")],
        )
        is not None
    )


@pytest.mark.parametrize(
    ("player", "expected_arg"),
    [
        (r"C:\Program Files\DAUM\PotPlayer\PotPlayerMini64.exe", r"/sub=D:\v\sample-a.srt"),
        (r"C:\Tools\mpv\mpv.exe", r"--sub-file=D:\v\sample-a.srt"),
        (r"C:\Program Files\VideoLAN\VLC\vlc.exe", r"--sub-file=D:\v\sample-a.srt"),
        (r"C:\Program Files\MPC-HC\mpc-hc64.exe", "/sub"),
        (r"C:\Program Files\MPC-BE\mpc-be64.exe", "/sub"),
        (r"C:\Program Files\SMPlayer\smplayer.exe", "-sub"),
    ],
)
def test_player_subtitle_launch_commands(player: str, expected_arg: str) -> None:
    cmd = build_player_launch_command(player, r"D:\v\sample-a.mp4", r"D:\v\sample-a.srt")
    assert cmd is not None
    assert expected_arg in cmd


def test_scan_video_folder_skips_bdmv_metadata_dirs(tmp_path: Path) -> None:
    (tmp_path / "sample-a.mp4").write_bytes(b"1")
    (tmp_path / "BACKUP").mkdir()
    (tmp_path / "BACKUP" / "ignored.m2ts").write_bytes(b"2")
    found = scan_video_folder(tmp_path)
    assert len(found) == 1 and found[0].endswith("sample-a.mp4")


@pytest.mark.e2e
def test_web_api_settings_readiness_and_job_routes_over_asgi(tmp_path: Path) -> None:
    ws = WorkspacePaths(tmp_path / "web_ws")
    app = create_app(paths=ws, start_background_probes=False)

    # Prevent real background worker execution so we can test queue/cancel/410 deterministically.
    app.state.runtime._closed = True

    v1 = tmp_path / "sample-a.mp4"
    v1.write_bytes(b"video")

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            bad_origin = await client.post(
                "/api/settings",
                headers={"Origin": "https://evil.example"},
                json={"TARGET_LANG": "English"},
            )
            assert bad_origin.status_code == 403

            r_cfg = await client.get("/api/config")
            assert r_cfg.status_code == 200
            assert "version" in r_cfg.json()

            # Model readiness checks runtime + MOSS + Hy-MT3 when llamacpp is default.
            r_req = await client.get("/api/model-requirements?probe_cuda=false")
            assert r_req.status_code == 200
            req_ids = [it["id"] for it in r_req.json()["items"]]
            assert req_ids == ["llama_cpp_runtime", "moss_asr", "hymt3_llm"]

            # Switch to OpenAI backend and save settings.
            r_save = await client.post(
                "/api/settings",
                json={
                    "TRANSLATION_BACKEND": "openai",
                    "API_KEY": "sk-abcdefgh12345678",
                    "LLM_MODEL_NAME": "deepseek/deepseek-v4-flash",
                    "TARGET_LANG": "繁體中文",
                },
            )
            assert r_save.status_code == 200
            saved = r_save.json()
            assert saved["translation_backend"] == "openai"
            assert saved["has_api_key"] is True
            assert saved["api_key_preview"] == "sk-a...5678"
            assert saved["filter_vocalisations"] is False
            assert saved["translation_style"] == ""
            assert saved["term_male"] == "肉棒"
            assert saved["term_female"] == "小穴"
            assert saved["custom_glossary"] == ""

            # Inject a legacy key on disk: unknown-key payload is rejected (422) without clobbering disk,
            # empty payload is a no-op, and a valid save enforces bounds and prunes the obsolete key.
            disk_cfg = json.loads(ws.config_file.read_text(encoding="utf-8"))
            disk_cfg["TRANSLATION_GLOSSARY"] = "ちんぽ-肉棒"
            ws.config_file.write_text(json.dumps(disk_cfg), encoding="utf-8")

            legacy_req = await client.post("/api/settings", json={"TRANSLATION_GLOSSARY": "田中-Tanaka"})
            assert legacy_req.status_code == 422
            assert json.loads(ws.config_file.read_text(encoding="utf-8"))["TRANSLATION_GLOSSARY"] == "ちんぽ-肉棒"

            noop_req = await client.post("/api/settings", json={})
            assert noop_req.status_code == 200
            assert json.loads(ws.config_file.read_text(encoding="utf-8"))["TRANSLATION_GLOSSARY"] == "ちんぽ-肉棒"

            bad_style = await client.post("/api/settings", json={"TRANSLATION_STYLE": "x" * 401})
            assert bad_style.status_code == 400
            bad_term = await client.post("/api/settings", json={"TRANSLATION_TERM_MALE": "y" * 17})
            assert bad_term.status_code == 400

            r_style = await client.post(
                "/api/settings",
                json={
                    "TRANSLATION_STYLE": "自然口语",
                    "TRANSLATION_TERM_MALE": "",
                    "TRANSLATION_TERM_FEMALE": "蜜穴",
                    "TRANSLATION_CUSTOM_GLOSSARY": "田中/タナカ-Tanaka",
                },
            )
            assert r_style.status_code == 200
            st_data = r_style.json()
            assert st_data["translation_style"] == "自然口语"
            assert st_data["term_male"] == ""
            assert st_data["term_female"] == "蜜穴"
            assert st_data["custom_glossary"] == "田中/タナカ-Tanaka"
            assert "TRANSLATION_GLOSSARY" not in json.loads(ws.config_file.read_text(encoding="utf-8"))

            # Toggle vocalisation filter ON then OFF via /api/settings.
            r_voc_on = await client.post(
                "/api/settings",
                json={"SUBTITLE_FILTER_VOCALISATIONS": True},
            )
            assert r_voc_on.status_code == 200
            assert r_voc_on.json()["filter_vocalisations"] is True
            r_voc_off = await client.post(
                "/api/settings",
                json={"SUBTITLE_FILTER_VOCALISATIONS": False},
            )
            assert r_voc_off.status_code == 200
            assert r_voc_off.json()["filter_vocalisations"] is False

            # In OpenAI mode, local Hy-MT3 model is no longer required.
            r_req2 = await client.get("/api/model-requirements?probe_cuda=false")
            assert [it["id"] for it in r_req2.json()["items"]] == ["llama_cpp_runtime", "moss_asr"]

            # Submit job, check headers, cancel queued job, then delete -> 410 Gone.
            app.state.runtime._closed = False
            r_post = await client.post(
                "/api/jobs",
                json={"video_paths": [str(v1)], "mode": "zh", "output_dir": "", "max_workers": 4},
            )
            assert r_post.status_code == 200
            assert "X-Jobs-Epoch" in r_post.headers
            assert "X-Jobs-Revision" in r_post.headers
            jid = r_post.json()["ids"][0]

            # Conflicting submission on same output path returns 409.
            r_conf = await client.post(
                "/api/jobs",
                json={"video_paths": [str(v1)], "mode": "bilingual", "output_dir": ""},
            )
            assert r_conf.status_code == 409

            r_cancel = await client.delete(f"/api/jobs/{jid}")
            assert r_cancel.status_code == 200

            # Force terminal if worker raced, then delete to verify 410 tombstone.
            job_now, _, _, _ = app.state.runtime.store.get_job(jid)
            if job_now and job_now["status"] == "cancelling":
                app.state.runtime.store.finish_run(jid, job_now["run_id"], status="cancelled")
            r_del = await client.delete(f"/api/jobs/{jid}")
            assert r_del.status_code == 200

            r_gone = await client.get(f"/api/jobs/{jid}")
            assert r_gone.status_code == 410

            r_missing = await client.get("/api/jobs/nonexistent_id_000")
            assert r_missing.status_code == 404

    try:
        asyncio.run(_scenario())
    finally:
        app.state.runtime.shutdown()


def test_web_api_pause_resume_move_next_and_update_block(tmp_path: Path, monkeypatch: Any) -> None:
    import threading
    import time

    from core.errors import JobCancelledError
    from pipeline.runner import JobRunResult

    ws = WorkspacePaths(tmp_path / "queue_ws")
    ws.ensure_runtime_dirs()
    videos = []
    for name in ("sample-a.mp4", "sample-b.mp4", "sample-c.mp4"):
        p = tmp_path / name
        p.write_bytes(b"fake")
        videos.append(p)

    app = create_app(paths=ws, start_background_probes=False)
    rt = app.state.runtime
    started_first = threading.Event()
    executed: list[str] = []

    def _stub_execute(
        job_id: str,
        *,
        cancel_event: threading.Event | None = None,
        claimed_job: dict[str, Any] | None = None,
        is_pause_requested: Any = None,
    ) -> JobRunResult | None:
        rec = claimed_job if claimed_job is not None else rt.store.start_run(job_id)
        assert rec is not None
        executed.append(job_id)
        if len(executed) == 1:
            audio = ws.jobs_tmp_dir / job_id / "audio" / "keep.wav"
            audio.parent.mkdir(parents=True, exist_ok=True)
            audio.write_bytes(b"RIFF")
            started_first.set()
            assert cancel_event is not None and cancel_event.wait(timeout=5.0)
            paused = bool(is_pause_requested and is_pause_requested())
            fin = rt.store.finish_run(job_id, rec["run_id"], status="paused" if paused else "cancelled")
            rt.runner._emit_terminal(fin)
            return JobRunResult(job_id=job_id, run_id=str(rec["run_id"]), status=str(fin["status"]) if fin else "paused", srt_path="", cue_count=0, duration_s=0.1)
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("stop")
            fin = rt.store.finish_run(job_id, rec["run_id"], status="done", subtitle_cue_count=1)
            rt.runner._emit_terminal(fin)
            return JobRunResult(job_id=job_id, run_id=str(rec["run_id"]), status="done", srt_path="", cue_count=1, duration_s=0.1)
        except JobCancelledError:
            fin = rt.store.finish_run(job_id, rec["run_id"], status="cancelled")
            return JobRunResult(job_id=job_id, run_id=str(rec["run_id"]), status="cancelled", srt_path="", cue_count=0, duration_s=0.1)

    monkeypatch.setattr(rt.runner, "execute_job", _stub_execute)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            r_sub = await client.post(
                "/api/jobs",
                json={"video_paths": [str(videos[0]), str(videos[1]), str(videos[2])], "mode": "ja_only"},
            )
            assert r_sub.status_code == 200
            j1, j2, j3 = r_sub.json()["ids"]
            assert await asyncio.to_thread(started_first.wait, 5.0)

            r_pause = await client.post("/api/jobs/pause-all")
            assert r_pause.status_code == 200 and r_pause.json()["paused_queued"] == 2

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap = (await client.get("/api/jobs")).json()
                statuses = {j["id"]: j["status"] for j in snap["jobs"]}
                if statuses == {j1: "paused", j2: "paused", j3: "paused"} and not snap["pausing"]:
                    break
                await asyncio.sleep(0.03)
            assert statuses == {j1: "paused", j2: "paused", j3: "paused"}
            assert (ws.jobs_tmp_dir / j1 / "audio" / "keep.wav").is_file()

            # Update remains blocked with the shared message while jobs are paused.
            ok_upd, reason = rt._can_start_update()
            assert ok_upd is False and "未结束的任务" in reason

            # Promote j3 ahead of j1 and j2, then resume all -> execution follows [j3, j1, j2].
            r_move = await client.post(f"/api/jobs/{j3}/move-next")
            assert r_move.status_code == 200
            snap_moved = (await client.get("/api/jobs")).json()
            assert [j["id"] for j in snap_moved["jobs"]] == [j3, j1, j2]

            r_res = await client.post("/api/jobs/resume-all")
            assert r_res.status_code == 200 and r_res.json()["resumed"] == 3
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                snap_end = (await client.get("/api/jobs")).json()
                if all(j["status"] == "done" for j in snap_end["jobs"]):
                    break
                await asyncio.sleep(0.03)
            assert all(j["status"] == "done" for j in snap_end["jobs"])
            assert executed == [j1, j3, j1, j2]

            # A running job owned by another instance reports remote_running with a user-facing hint instead of pausing silently.
            from core.store import NewJobRequest

            with rt._queue_cv:
                rt._closed = True
                rt._queue_cv.notify_all()
            rt._worker_thread.join(timeout=2.0)
            rem_ids, _, _ = rt.store.submit_batch(
                [NewJobRequest(video_path=videos[0], output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
            )
            assert rt.store.start_run(rem_ids[0]) is not None
            r_remote = await client.post("/api/jobs/pause-all")
            assert r_remote.status_code == 200
            body_rem = r_remote.json()
            assert body_rem["pausing"] is False
            assert body_rem["remote_running"] is True
            assert "另一个窗口" in body_rem["message"]

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()


def test_runtime_shutdown_preserves_paused_ids_and_dispatcher_survives_lock_error(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import sqlite3
    import threading
    import time

    from core.store import NewJobRequest
    from pipeline.runner import JobRunResult
    from web.runtime import WebRuntime

    ws = WorkspacePaths(tmp_path / "rt_guard_ws")
    ws.ensure_runtime_dirs()
    v1, v2 = tmp_path / "sample-a.mp4", tmp_path / "sample-b.mp4"
    v1.write_bytes(b"a")
    v2.write_bytes(b"b")

    rt = WebRuntime(paths=ws)
    orig_claim = rt.store.claim_next_queued_job
    claim_calls = {"n": 0}
    done_ev = threading.Event()

    def _flaky_claim() -> dict[str, Any] | None:
        claim_calls["n"] += 1
        if claim_calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return orig_claim()

    def _done_exec(job_id: str, *, claimed_job: dict[str, Any] | None = None, **_kw: Any) -> JobRunResult:
        rec = claimed_job or rt.store.start_run(job_id)
        assert rec is not None
        rt.store.finish_run(job_id, str(rec["run_id"]), status="done", subtitle_cue_count=1)
        done_ev.set()
        return JobRunResult(job_id=job_id, run_id=str(rec["run_id"]), status="done", srt_path="", cue_count=1, duration_s=0.1)

    monkeypatch.setattr(rt.store, "claim_next_queued_job", _flaky_claim)
    monkeypatch.setattr(rt.runner, "execute_job", _done_exec)

    ids, _ = rt.submit_jobs(
        [NewJobRequest(video_path=v1, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    assert done_ev.wait(timeout=5.0)
    assert claim_calls["n"] >= 2

    # Seed a paused job and verify shutdown snapshots its ID before closing SQLite.
    p_ids, _, _ = rt.store.submit_batch(
        [NewJobRequest(video_path=v2, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
        paused=True,
    )
    rt.shutdown()
    assert rt.preserved_job_ids is not None and p_ids[0] in rt.preserved_job_ids
    deadline = time.monotonic() + 1.0
    assert rt._worker_thread.is_alive() is False or time.monotonic() >= deadline
