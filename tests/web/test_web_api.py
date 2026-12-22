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
    assert validate_local_request("GET", "/api/jobs", [(b"host", b"evil.com@127.0.0.1:2233")]) is not None
    assert validate_local_request("GET", "/api/jobs", [(b"host", b"[invalid")]) is not None
    assert (
        validate_local_request(
            "POST",
            "/api/settings",
            [(b"host", b"127.0.0.1:2233"), (b"origin", b"http://[invalid")],
        )
        is not None
    )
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
            assert "reasoning_effort" not in saved

            retired_effort = await client.post("/api/settings", json={"LLM_REASONING_EFFORT": "high"})
            assert retired_effort.status_code == 422

            # PROXY_PROTOCOL-only update persists instead of being silently dropped.
            r_proto = await client.post("/api/settings", json={"PROXY_PROTOCOL": "socks5"})
            assert r_proto.status_code == 200
            assert r_proto.json()["proxy_protocol"] == "socks5"

            # Failed proxy test must NOT persist or enable the broken proxy.
            r_bad_proxy = await client.post(
                "/api/proxy/test",
                json={"protocol": "http", "host": "127.0.0.1", "port": "1"},
            )
            assert r_bad_proxy.status_code == 200
            assert r_bad_proxy.json()["ok"] is False
            after_bad = (await client.get("/api/settings")).json()
            assert after_bad["proxy_enabled"] is False
            assert after_bad["proxy_host"] == ""

            # GPU coordinator state change emits a real-time `gpu` event on EventBus.
            seen_gpu: list[dict[str, Any]] = []
            unsub_gpu = app.state.runtime.event_bus.subscribe_sync(
                lambda ev: seen_gpu.append(ev.to_dict()) if ev.kind == "gpu" else None
            )
            try:
                app.state.runtime.gpu.set_llm_draining(True)
                app.state.runtime.gpu.set_llm_draining(False)
            finally:
                unsub_gpu()
            assert len(seen_gpu) == 2 and seen_gpu[0]["gpu"]["draining"] is True and seen_gpu[1]["gpu"]["draining"] is False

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


def test_storage_api_cleanup_paused_protection_and_mutual_exclusion(tmp_path: Path) -> None:
    import asyncio
    import time

    from core.store import NewJobRequest

    ws = WorkspacePaths(tmp_path / "storage_api_ws")
    ws.ensure_runtime_dirs()
    v_paused = tmp_path / "sample-a.mp4"
    v_done = tmp_path / "sample-b.mp4"
    v_paused.write_bytes(b"a")
    v_done.write_bytes(b"b")

    app = create_app(paths=ws, start_background_probes=False)
    rt = app.state.runtime

    # Seed legacy ASR cache + uv cache + orphaned tmp/jobs + paused job with retry generation_dir.
    legacy = ws.asr_cache_dir / "4a4dcc17177d"
    legacy.mkdir(parents=True)
    (legacy / "signature.json").write_text('{"schema":"asr_result_cache_v1","stage":"text"}', encoding="utf-8")
    (legacy / ("f" * 64 + ".json")).write_text('{"schema":"asr_result_cache_v1"}', encoding="utf-8")
    (ws.uv_cache_dir / "archive-v0").mkdir(parents=True)
    (ws.uv_cache_dir / "archive-v0" / "wheel.whl").write_bytes(b"w" * 2048)

    p_ids, _, _ = rt.store.submit_batch(
        [NewJobRequest(video_path=v_paused, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
        paused=True,
    )
    paused_id = p_ids[0]
    paused_tmp = ws.jobs_tmp_dir / paused_id
    paused_tmp.mkdir(parents=True)
    (paused_tmp / "audio.wav").write_bytes(b"p" * 1024)

    # Simulate an export_failed job retried while paused, preserving its generation_dir under outputs/.
    from pipeline.publisher import GENERATION_MANIFEST_SCHEMA

    paused_gen_dir = ws.outputs_dir / "export_retry_archive" / "generations" / "gen-1"
    paused_gen_dir.mkdir(parents=True)
    paused_manifest = {
        "schema": GENERATION_MANIFEST_SCHEMA,
        "job_id": paused_id,
        "run_id": "1",
        "files": {"sample-a.srt": "0" * 64},
    }
    (paused_gen_dir / "sample-a.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\na\n", encoding="utf-8")
    (paused_gen_dir / "manifest.json").write_text(json.dumps(paused_manifest), encoding="utf-8")
    (ws.outputs_dir / "export_retry_archive" / "latest.json").write_text(
        json.dumps({"generation": "gen-1", "manifest": paused_manifest}),
        encoding="utf-8",
    )
    with rt.store._tx():
        rt.store._conn.execute(
            "UPDATE jobs SET generation_dir = ? WHERE job_id = ?",
            (str(paused_gen_dir), paused_id),
        )

    # Also seed a completed job archive that CAN be cleaned.
    done_archive = ws.outputs_dir / "completed_old_job"
    done_gen = done_archive / "generations" / "gen-9"
    done_gen.mkdir(parents=True)
    done_manifest = {
        "schema": GENERATION_MANIFEST_SCHEMA,
        "job_id": "completed_old_job",
        "run_id": "9",
        "files": {"sample-b.srt": "1" * 64},
    }
    (done_gen / "sample-b.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nb\n", encoding="utf-8")
    (done_gen / "manifest.json").write_text(json.dumps(done_manifest), encoding="utf-8")
    (done_archive / "latest.json").write_text(
        json.dumps({"generation": "gen-9", "manifest": done_manifest}),
        encoding="utf-8",
    )

    # Seed a retired flat model dir to verify config_error fail-closed via API.
    retired_flat = ws.models_dir / "jaykwok-Qwen3-ASR-1.7B-JA-Anime-Galgame-hf"
    retired_flat.mkdir(parents=True)
    (retired_flat / "w.bin").write_bytes(b"q" * 1024)

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            # Validation errors: unknown category (400), empty selection (400), extra field (422).
            assert (await client.post("/api/storage/clean", json={"categories": ["bogus"]})).status_code == 400
            assert (await client.post("/api/storage/clean", json={"categories": []})).status_code == 400
            assert (
                await client.post("/api/storage/clean", json={"categories": ["temp_and_uv"], "extra": 1})
            ).status_code == 422

            # Corrupt config file_error disables unused model cleanup while keeping other categories usable.
            rt.settings._file_error = "invalid json"
            r_err_sum = await client.get("/api/storage/summary")
            assert r_err_sum.status_code == 200
            assert r_err_sum.json()["obsolete_models"] == []
            assert "配置文件" in r_err_sum.json()["model_cleanup_disabled_reason"]
            rt.settings._file_error = ""

            # Summary allows cleanup while all remaining jobs are paused and reports has_paused_jobs=True.
            r_sum = await client.get("/api/storage/summary")
            assert r_sum.status_code == 200
            data = r_sum.json()
            assert data["can_clean"] is True
            assert data["has_paused_jobs"] is True
            assert len(data["obsolete_models"]) == 1
            cats = {c["id"]: c for c in data["categories"]}
            assert cats["legacy_asr_cache"]["files"] == 2
            assert cats["outputs"]["files"] == 3  # Only completed_old_job; export_retry_archive is protected!

            # Run real async cleanup across legacy + temp_and_uv + outputs while paused job exists.
            r_clean = await client.post(
                "/api/storage/clean",
                json={"categories": ["legacy_asr_cache", "temp_and_uv", "outputs"]},
            )
            assert r_clean.status_code == 200
            assert r_clean.json()["seq"] == 1
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                st = (await client.get("/api/storage/summary")).json()
                if not st["cleaning"] and st["last_result"]:
                    break
                await asyncio.sleep(0.05)
            final_sum = (await client.get("/api/storage/summary")).json()
            assert final_sum["cleaning"] is False
            assert final_sum["seq"] == 1
            assert final_sum["last_result"]["seq"] == 1
            assert final_sum["last_result"]["error"] == ""
            assert not legacy.exists()
            assert not (ws.uv_cache_dir / "archive-v0" / "wheel.whl").exists()
            assert not done_archive.exists()
            assert (paused_tmp / "audio.wav").is_file()
            assert (paused_gen_dir / "manifest.json").is_file()

            # Mutual exclusion while _storage_cleaning is active: block submit, resume, updates, and concurrent clean.
            with rt._queue_cv:
                rt._storage_cleaning = True
            try:
                assert (
                    await client.post("/api/jobs", json={"video_paths": [str(v_done)], "mode": "ja_only"})
                ).status_code == 409
                assert (await client.post("/api/jobs/resume-all")).status_code == 409
                assert (await client.post("/api/update/start")).status_code == 409
                assert (await client.post("/api/model-update/start")).status_code == 409
                assert (
                    await client.post("/api/storage/clean", json={"categories": ["temp_and_uv"]})
                ).status_code == 409
            finally:
                with rt._queue_cv:
                    rt._storage_cleaning = False
                    rt._queue_cv.notify_all()

            # Inflight (queued) job blocks cleanup with HTTP 409.
            with rt._queue_cv:
                rt._closed = True
                rt._queue_cv.notify_all()
            rt._worker_thread.join(timeout=2.0)
            rt.store.submit_batch(
                [NewJobRequest(video_path=v_done, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")],
                paused=False,
            )
            r_blocked = await client.post("/api/storage/clean", json={"categories": ["temp_and_uv"]})
            assert r_blocked.status_code == 409
            assert "暂停" in r_blocked.json()["detail"]

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()


@pytest.mark.e2e
def test_web_api_preflight_conflict_strategies_reexport_retranslate_and_srt_import(tmp_path: Path) -> None:
    from pipeline.publisher import publish_job_outputs
    from web.security import resolve_dropped_video_paths

    ws = WorkspacePaths(tmp_path / "v117_api_ws")
    ws.ensure_runtime_dirs()
    app = create_app(paths=ws, start_background_probes=False)
    rt = app.state.runtime
    with rt._queue_cv:
        rt._closed = True
        rt._queue_cv.notify_all()
    rt._worker_thread.join(timeout=2.0)

    v1 = tmp_path / "sample-a.mp4"
    v2 = tmp_path / "sample-b.mp4"
    s_in = tmp_path / "sample-c.srt"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")
    s_in.write_text("1\n00:00:00,500 --> 00:00:02,000\nおはよう。\n", encoding="utf-8")
    existing_srt = tmp_path / "sample-a.srt"
    existing_srt.write_text("1\n00:00:00,000 --> 00:00:01,000\n手工字幕\n", encoding="utf-8")

    # Dropping a folder ignores sidecar `.srt`, while directly dropping `.srt` includes it.
    assert str(s_in.resolve()) not in scan_video_folder(tmp_path)
    assert str(s_in.resolve()) in resolve_dropped_video_paths([str(s_in)])

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            # 1. Preflight detects existing `sample-a.srt` while `sample-b.mp4` is new.
            r_pre = await client.post(
                "/api/jobs/preflight",
                json={"video_paths": [str(v1), str(v2)], "mode": "zh", "output_dir": ""},
            )
            assert r_pre.status_code == 200
            pre = r_pre.json()
            assert pre["total"] == 2 and pre["existing_count"] == 1 and pre["new_count"] == 1
            assert pre["existing"][0]["input_name"] == "sample-a.mp4"

            # 2. Submit with `on_exists=skip` skips `sample-a.mp4` and only queues `sample-b.mp4`.
            r_skip = await client.post(
                "/api/jobs",
                json={"video_paths": [str(v1), str(v2)], "mode": "zh", "output_dir": "", "on_exists": "skip"},
            )
            assert r_skip.status_code == 200
            assert r_skip.json()["skipped_count"] == 1
            assert len(r_skip.json()["ids"]) == 1

            # 3. Submit `sample-a.mp4` with `on_exists=rename` creates `sample-a.1.srt`.
            r_ren = await client.post(
                "/api/jobs",
                json={"video_paths": [str(v1)], "mode": "zh", "output_dir": "", "on_exists": "rename"},
            )
            assert r_ren.status_code == 200
            ren_id = r_ren.json()["ids"][0]
            ren_job = (await client.get(f"/api/jobs/{ren_id}")).json()
            assert Path(ren_job["output_path"]).name == "sample-a.1.srt"

            # 4. Importing `.srt` rejects `ja_only` (400), accepts `zh`, and blocks `/api/open-video` (400).
            r_bad_srt = await client.post(
                "/api/jobs",
                json={"video_paths": [str(s_in)], "mode": "ja_only", "output_dir": ""},
            )
            assert r_bad_srt.status_code == 400
            r_srt = await client.post(
                "/api/jobs",
                json={"video_paths": [str(s_in)], "mode": "zh", "output_dir": ""},
            )
            assert r_srt.status_code == 200
            srt_jid = r_srt.json()["ids"][0]
            srt_job = (await client.get(f"/api/jobs/{srt_jid}")).json()
            assert srt_job["job_kind"] == "srt"
            assert Path(srt_job["output_path"]).name == "sample-c.zh.srt"
            assert (await client.post("/api/open-video", json={"job_id": srt_jid})).status_code == 400

            # 5. Seed a completed job with verified archive -> test re-export & retranslate + protection.
            done_vid = tmp_path / "sample-d.mp4"
            done_vid.write_bytes(b"v4")
            r_done = await client.post("/api/jobs", json={"video_paths": [str(done_vid)], "mode": "zh", "output_dir": ""})
            done_id = r_done.json()["ids"][0]
            claimed = rt.store.start_run(done_id)
            assert claimed is not None
            pub = publish_job_outputs(
                ws,
                job_id=done_id,
                run_id=str(claimed["run_id"]),
                video_path=done_vid,
                target_srt_path=tmp_path / "sample-d.srt",
                mode="zh",
                target_lang="简体中文",
                cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "ありがとう。"}],
                translations=["谢谢。"],
                run_log_path=None,
            )
            rt.store.finish_run(done_id, str(claimed["run_id"]), status="done", subtitle_cue_count=1, generation_dir=str(pub.generation_dir))

            j_done = (await client.get(f"/api/jobs/{done_id}")).json()
            assert j_done["archive_available"] is True and j_done["archive_has_translation"] is True

            # Re-export as bilingual in-place & ja_only to custom dir.
            r_bi = await client.post(f"/api/jobs/{done_id}/reexport", json={"mode": "bilingual", "output_dir": ""})
            assert r_bi.status_code == 200
            assert "ありがとう\n谢谢" in (tmp_path / "sample-d.srt").read_text(encoding="utf-8")

            copy_dir = tmp_path / "saved_copy"
            r_ja = await client.post(f"/api/jobs/{done_id}/reexport", json={"mode": "ja_only", "output_dir": str(copy_dir)})
            assert r_ja.status_code == 200
            assert (copy_dir / "sample-d.ja.srt").is_file()

            # Retranslate creates queued job and protects original job's `outputs/<done_id>` from cleanup!
            r_rt = await client.post(f"/api/jobs/{done_id}/retranslate", json={"mode": "bilingual"})
            assert r_rt.status_code == 200
            rt_job = r_rt.json()["job"]
            assert rt_job["job_kind"] == "retranslate"
            assert done_id in rt.store.protected_output_dir_names(ws.outputs_dir)

            # 6. Audit P0-1: Batch `sample-x.ja.srt` + `sample-x.srt` never targets input `sample-x.srt`,
            # and two same-name videos from different dirs targeting one empty dir surface in preflight & work under rename.
            p_ja = tmp_path / "sample-x.ja.srt"
            p_raw = tmp_path / "sample-x.srt"
            p_ja.write_text("1\n00:00:00,500 --> 00:00:02,000\nA\n", encoding="utf-8")
            p_raw.write_text("1\n00:00:00,500 --> 00:00:02,000\nB\n", encoding="utf-8")
            r_pre_srt = await client.post(
                "/api/jobs/preflight",
                json={"video_paths": [str(p_ja), str(p_raw)], "mode": "zh", "output_dir": ""},
            )
            assert r_pre_srt.status_code == 200
            assert r_pre_srt.json()["existing_count"] == 1
            assert r_pre_srt.json()["existing"][0]["reason"] == "batch"
            # Even with overwrite, batch conflict returns 409 and never schedules writing to `sample-x.srt`.
            r_ov_srt = await client.post(
                "/api/jobs",
                json={"video_paths": [str(p_ja), str(p_raw)], "mode": "zh", "output_dir": "", "on_exists": "overwrite"},
            )
            assert r_ov_srt.status_code == 409
            r_ren_srt = await client.post(
                "/api/jobs",
                json={"video_paths": [str(p_ja), str(p_raw)], "mode": "zh", "output_dir": "", "on_exists": "rename"},
            )
            assert r_ren_srt.status_code == 200
            out_names = sorted(
                [
                    Path((await client.get(f"/api/jobs/{jid}")).json()["output_path"]).name
                    for jid in r_ren_srt.json()["ids"]
                ]
            )
            assert out_names == ["sample-x.zh.1.srt", "sample-x.zh.srt"]

            d1, d2, empty_out = tmp_path / "d1", tmp_path / "d2", tmp_path / "empty_out"
            d1.mkdir()
            d2.mkdir()
            empty_out.mkdir()
            mv1, mv2 = d1 / "dup.mp4", d2 / "dup.mp4"
            mv1.write_bytes(b"1")
            mv2.write_bytes(b"2")
            r_pre_dup = await client.post(
                "/api/jobs/preflight",
                json={"video_paths": [str(mv1), str(mv2)], "mode": "zh", "output_dir": str(empty_out)},
            )
            assert r_pre_dup.status_code == 200
            assert r_pre_dup.json()["existing_count"] == 1
            r_ren_dup = await client.post(
                "/api/jobs",
                json={"video_paths": [str(mv1), str(mv2)], "mode": "zh", "output_dir": str(empty_out), "on_exists": "rename"},
            )
            assert r_ren_dup.status_code == 200
            dup_outs = sorted(
                [
                    Path((await client.get(f"/api/jobs/{jid}")).json()["output_path"]).name
                    for jid in r_ren_dup.json()["ids"]
                ]
            )
            assert dup_outs == ["dup.1.srt", "dup.srt"]

            # 7. Audit P0-3: Renamed SRT job keeps `sample-y.zh.1.srt` on same-mode re-export & retranslate,
            # save-as avoids clobbering existing files, and active storage cleanup blocks reexport (409).
            y_in = tmp_path / "sample-y.srt"
            y_in.write_text("1\n00:00:00,500 --> 00:00:02,000\n元の原文\n", encoding="utf-8")
            y_existing = tmp_path / "sample-y.zh.srt"
            y_existing.write_text("必须保留的手工字幕\n", encoding="utf-8")
            r_y = await client.post(
                "/api/jobs",
                json={"video_paths": [str(y_in)], "mode": "zh", "output_dir": "", "on_exists": "rename"},
            )
            y_id = r_y.json()["ids"][0]
            y_claimed = rt.store.start_run(y_id)
            assert y_claimed is not None and Path(y_claimed["output_path"]).name == "sample-y.zh.1.srt"
            y_pub = publish_job_outputs(
                ws,
                job_id=y_id,
                run_id=str(y_claimed["run_id"]),
                video_path=y_in,
                target_srt_path=Path(y_claimed["output_path"]),
                mode="zh",
                target_lang="简体中文",
                cues=[{"start": 0.5, "end": 2.0, "speaker": "", "text": "元の原文"}],
                translations=["初版译文"],
                run_log_path=None,
                on_exists="rename",
            )
            rt.store.finish_run(y_id, str(y_claimed["run_id"]), status="done", subtitle_cue_count=1, generation_dir=str(y_pub.generation_dir))

            r_y_reexp = await client.post(f"/api/jobs/{y_id}/reexport", json={"mode": "zh", "output_dir": ""})
            assert r_y_reexp.status_code == 200
            assert r_y_reexp.json()["output_name"] == "sample-y.zh.1.srt"
            assert y_existing.read_text(encoding="utf-8") == "必须保留的手工字幕\n"

            # Save-as into a directory that already contains `sample-y.srt` auto-numbers without overwriting.
            save_conflict_dir = tmp_path / "save_conflict"
            save_conflict_dir.mkdir()
            (save_conflict_dir / "sample-y.srt").write_text("已有外部字幕\n", encoding="utf-8")
            r_y_saveas = await client.post(
                f"/api/jobs/{y_id}/reexport",
                json={"mode": "bilingual", "output_dir": str(save_conflict_dir)},
            )
            assert r_y_saveas.status_code == 200
            assert r_y_saveas.json()["output_name"] == "sample-y.1.srt"
            assert (save_conflict_dir / "sample-y.srt").read_text(encoding="utf-8") == "已有外部字幕\n"

            # Retranslate preserves `sample-y.zh.1.srt` and never targets `sample-y.zh.srt`.
            r_y_rt = await client.post(f"/api/jobs/{y_id}/retranslate", json={"mode": ""})
            assert r_y_rt.status_code == 200
            assert Path(r_y_rt.json()["job"]["output_path"]).name == "sample-y.zh.1.srt"

            # Storage cleanup mutual exclusion blocks reexport with 409.
            with rt._queue_cv:
                rt._storage_cleaning = True
            try:
                assert (
                    await client.post(f"/api/jobs/{y_id}/reexport", json={"mode": "zh", "output_dir": ""})
                ).status_code == 409
            finally:
                with rt._queue_cv:
                    rt._storage_cleaning = False
                    rt._queue_cv.notify_all()

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()


@pytest.mark.e2e
def test_web_api_job_subtitles_and_generation_id_contract(tmp_path: Path) -> None:
    import shutil

    from pipeline.publisher import publish_job_outputs

    ws = WorkspacePaths(tmp_path / "subtitles_api_ws")
    ws.ensure_runtime_dirs()
    app = create_app(paths=ws, start_background_probes=False)
    rt = app.state.runtime
    with rt._queue_cv:
        rt._closed = True
        rt._queue_cv.notify_all()
    rt._worker_thread.join(timeout=2.0)

    v1 = tmp_path / "sample-a.mp4"
    v2 = tmp_path / "sample-b.mp4"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")

    async def _scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:2233") as client:
            # 1. Unknown job returns 404.
            r_404 = await client.get("/api/jobs/nonexistent_sub_job/subtitles")
            assert r_404.status_code == 404

            # 2. Queued job has empty generation_id and returns 409 JOB_NOT_DONE.
            r_sub = await client.post("/api/jobs", json={"video_paths": [str(v1)], "mode": "zh", "output_dir": ""})
            assert r_sub.status_code == 200
            jid = r_sub.json()["ids"][0]
            j_queued = (await client.get(f"/api/jobs/{jid}")).json()
            assert j_queued["generation_id"] == ""
            r_not_done = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_not_done.status_code == 409
            assert r_not_done.json()["code"] == "JOB_NOT_DONE"

            # 3. Completed job with mixed exported/unexported cues returns schema_version=1 payload.
            claimed = rt.store.start_run(jid)
            assert claimed is not None
            orig_run_id = str(claimed["run_id"])
            pub = publish_job_outputs(
                ws,
                job_id=jid,
                run_id=orig_run_id,
                video_path=v1,
                target_srt_path=tmp_path / "sample-a.srt",
                mode="zh",
                target_lang="简体中文",
                cues=[
                    {"start": 1.25, "end": 3.68, "speaker": "S01", "text": "傘を持っていってください。"},
                    {"start": 4.0, "end": 5.5, "speaker": "", "text": "んっ"},
                ],
                translations=["请带上雨伞。", ""],
                run_log_path=None,
            )
            orig_gen_id = pub.generation_dir.name
            rt.store.finish_run(
                jid,
                orig_run_id,
                status="export_failed",
                subtitle_cue_count=1,
                generation_dir=str(pub.generation_dir),
                error_code="EXPORT_FAILED",
                error_message="disk full",
            )

            # While export_failed, generation_id is already visible on job, but /subtitles still blocks (409).
            j_exp_fail = (await client.get(f"/api/jobs/{jid}")).json()
            assert j_exp_fail["generation_id"] == orig_gen_id
            assert j_exp_fail["archive_available"] is False
            r_exp_fail = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_exp_fail.status_code == 409
            assert r_exp_fail.json()["code"] == "JOB_NOT_DONE"

            # Simulate export retry: new run_id reuses the exact same generation_dir -> generation_id stays identical.
            retried = rt.store.prepare_retry(jid, backend="llamacpp", target_lang="简体中文", max_workers=4)
            assert retried is not None
            started_retry = rt.store.start_run(jid)
            assert started_retry is not None
            new_run_id = str(started_retry["run_id"])
            assert new_run_id != orig_run_id
            rt.store.finish_run(
                jid,
                new_run_id,
                status="done",
                subtitle_cue_count=1,
                generation_dir=str(pub.generation_dir),
            )

            j_done = (await client.get(f"/api/jobs/{jid}")).json()
            assert j_done["run_id"] == new_run_id
            assert j_done["generation_id"] == orig_gen_id
            assert j_done["archive_available"] is True

            list_jobs = (await client.get("/api/jobs")).json()["jobs"]
            assert any(item["job_id"] == jid and item["generation_id"] == orig_gen_id for item in list_jobs)

            r_ok = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_ok.status_code == 200
            assert "X-Jobs-Epoch" in r_ok.headers
            assert "X-Jobs-Revision" in r_ok.headers
            assert r_ok.headers.get("cache-control") == "no-store"
            body = r_ok.json()
            assert body["schema_version"] == 1
            assert body["job_id"] == jid
            assert body["run_id"] == new_run_id
            assert body["generation_id"] == orig_gen_id
            assert body["job_kind"] == "video"
            assert body["video_path"] == str(v1.resolve())
            assert body["output_path"] == str((tmp_path / "sample-a.srt").resolve())
            assert body["mode"] == "zh"
            assert body["target_lang"] == "简体中文"
            assert body["has_translation"] is True
            assert body["asr_degraded"] is False
            assert body["asr_degraded_ranges"] == []
            assert body["cue_count"] == 2
            assert body["exported_cue_count"] == 1
            assert body["cues"] == [
                {
                    "id": 0,
                    "start": 1.25,
                    "end": 3.68,
                    "speaker": "S01",
                    "ja": "傘を持っていってください。",
                    "translation": "请带上雨伞。",
                    "exported": True,
                },
                {
                    "id": 1,
                    "start": 4.0,
                    "end": 5.5,
                    "speaker": "",
                    "ja": "んっ",
                    "translation": "",
                    "exported": False,
                },
            ]

            # 4. SSE init snapshot exposes generation_id for reconciliation/dedup.
            init_chunks: list[bytes] = []
            got_init = asyncio.Event()

            async def _sse_receive() -> dict[str, Any]:
                await got_init.wait()
                return {"type": "http.disconnect"}

            async def _sse_send(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.body":
                    chunk = bytes(message.get("body") or b"")
                    if chunk:
                        init_chunks.append(chunk)
                        got_init.set()

            await app(
                {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": "GET",
                    "scheme": "http",
                    "path": "/api/events",
                    "raw_path": b"/api/events",
                    "query_string": b"",
                    "headers": [(b"host", b"127.0.0.1:2233")],
                    "client": ("127.0.0.1", 50000),
                    "server": ("127.0.0.1", 2233),
                },
                _sse_receive,
                _sse_send,
            )
            init_line = next(
                ln for ln in b"".join(init_chunks).decode("utf-8").splitlines() if ln.startswith("data:")
            )
            init_event = json.loads(init_line[5:].strip())
            assert init_event["kind"] == "init"
            assert any(item["job_id"] == jid and item["generation_id"] == orig_gen_id for item in init_event["jobs"])

            # 5. Storage cleanup mutual exclusion works in both directions.
            with rt._queue_cv:
                rt._storage_cleaning = True
            try:
                r_clean_busy = await client.get(f"/api/jobs/{jid}/subtitles")
                assert r_clean_busy.status_code == 409
                assert r_clean_busy.json()["code"] == "STORAGE_CLEANUP_IN_PROGRESS"
            finally:
                with rt._queue_cv:
                    rt._storage_cleaning = False
                    rt._queue_cv.notify_all()

            with rt._queue_cv:
                rt._archive_reads_inflight = 1
            try:
                can_clean, reason = rt._can_start_storage_cleanup_locked()
                assert can_clean is False and "归档" in reason
            finally:
                with rt._queue_cv:
                    rt._archive_reads_inflight = 0

            # 6. Integrity & structural checks on tampered/malformed archives all return 409 CORRUPT_GENERATION.
            from core.paths import sha256_file as _sha256_file

            manifest_path = pub.generation_dir / "manifest.json"
            bi_file = next(pub.generation_dir.glob("*.bilingual.json"))
            orig_manifest_bytes = manifest_path.read_bytes()
            orig_bi_bytes = bi_file.read_bytes()

            def _rewrite_verified_bilingual(payload_obj: dict[str, Any]) -> None:
                bi_file.write_text(json.dumps(payload_obj, ensure_ascii=False), encoding="utf-8")
                man_obj = json.loads(orig_manifest_bytes.decode("utf-8"))
                man_obj["files"][bi_file.name] = _sha256_file(bi_file)
                manifest_path.write_text(json.dumps(man_obj, ensure_ascii=False), encoding="utf-8")

            # 6a. Manifest missing bilingual_filename hash entry -> 409 CORRUPT_GENERATION.
            man_no_bi = json.loads(orig_manifest_bytes.decode("utf-8"))
            man_no_bi["files"].pop(bi_file.name, None)
            manifest_path.write_text(json.dumps(man_no_bi, ensure_ascii=False), encoding="utf-8")
            r_no_bi_hash = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_no_bi_hash.status_code == 409 and r_no_bi_hash.json()["code"] == "CORRUPT_GENERATION"

            # 6b. Valid hash but cue has null timestamp -> 409 CORRUPT_GENERATION (never 500).
            _rewrite_verified_bilingual(
                {"schema": "bilingual_subtitles_v2", "metadata": {}, "cues": [{"id": 0, "start": None, "end": 1.0, "ja": "あ"}]}
            )
            r_null_ts = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_null_ts.status_code == 409 and r_null_ts.json()["code"] == "CORRUPT_GENERATION"

            # 6c. Valid hash but cues list contains null record, float id, or huge int -> 409 CORRUPT_GENERATION.
            _rewrite_verified_bilingual({"schema": "bilingual_subtitles_v2", "metadata": {}, "cues": [None]})
            r_null_rec = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_null_rec.status_code == 409 and r_null_rec.json()["code"] == "CORRUPT_GENERATION"

            _rewrite_verified_bilingual(
                {"schema": "bilingual_subtitles_v2", "metadata": {}, "cues": [{"id": 0.8, "start": 0.0, "end": 1.0, "ja": "あ"}]}
            )
            r_float_id = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_float_id.status_code == 409 and r_float_id.json()["code"] == "CORRUPT_GENERATION"

            _rewrite_verified_bilingual(
                {"schema": "bilingual_subtitles_v2", "metadata": {}, "cues": [{"id": 0, "start": 10**400, "end": 1.0, "ja": "あ"}]}
            )
            r_overflow_ts = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_overflow_ts.status_code == 409 and r_overflow_ts.json()["code"] == "CORRUPT_GENERATION"

            # Malformed asr_degraded_ranges metadata (string empty, inverted timestamps, unknown reason) -> 409.
            for bad_deg in (
                [{"start": 0.0, "end": 4.0, "reason": "loop_detected", "empty": "false"}],
                [{"start": 5.0, "end": 1.0, "reason": "loop_detected", "empty": True}],
                [{"start": 0.0, "end": 4.0, "reason": "other", "empty": True}],
            ):
                _rewrite_verified_bilingual(
                    {"schema": "bilingual_subtitles_v2", "metadata": {"asr_degraded_ranges": bad_deg}, "cues": []}
                )
                r_bad_deg = await client.get(f"/api/jobs/{jid}/subtitles")
                assert r_bad_deg.status_code == 409 and r_bad_deg.json()["code"] == "CORRUPT_GENERATION"

            # 6d. Content mismatch against manifest SHA-256 -> 409 CORRUPT_GENERATION.
            manifest_path.write_bytes(orig_manifest_bytes)
            bi_file.write_text('{"schema":"bilingual_subtitles_v2","cues":[]}', encoding="utf-8")
            r_tampered = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_tampered.status_code == 409
            assert r_tampered.json()["code"] == "CORRUPT_GENERATION"
            bi_file.write_bytes(orig_bi_bytes)

            # 7. ja_only job returns empty translations and has_translation=False, then deleting job returns 410.
            r_ja_sub = await client.post("/api/jobs", json={"video_paths": [str(v2)], "mode": "ja_only", "output_dir": ""})
            ja_jid = r_ja_sub.json()["ids"][0]
            ja_claimed = rt.store.start_run(ja_jid)
            assert ja_claimed is not None
            ja_pub = publish_job_outputs(
                ws,
                job_id=ja_jid,
                run_id=str(ja_claimed["run_id"]),
                video_path=v2,
                target_srt_path=tmp_path / "sample-b.ja.srt",
                mode="ja_only",
                target_lang="简体中文",
                cues=[{"start": 0.5, "end": 2.0, "speaker": "", "text": "おはよう。"}],
                translations=None,
                run_log_path=None,
                metadata={
                    "asr_degraded_ranges": [
                        {"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}
                    ]
                },
            )
            rt.store.finish_run(
                ja_jid,
                str(ja_claimed["run_id"]),
                status="done",
                subtitle_cue_count=1,
                generation_dir=str(ja_pub.generation_dir),
            )
            r_ja_ok = await client.get(f"/api/jobs/{ja_jid}/subtitles")
            assert r_ja_ok.status_code == 200
            ja_body = r_ja_ok.json()
            assert ja_body["has_translation"] is False
            assert ja_body["asr_degraded"] is True
            assert ja_body["asr_degraded_ranges"] == [
                {"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}
            ]
            assert ja_body["cues"][0]["translation"] == ""
            assert ja_body["cues"][0]["exported"] is True

            # Deleting job card returns 410 even while outputs/<ja_jid> remains on disk.
            assert (await client.delete(f"/api/jobs/{ja_jid}")).status_code == 200
            assert ja_pub.generation_dir.is_dir()
            r_gone = await client.get(f"/api/jobs/{ja_jid}/subtitles")
            assert r_gone.status_code == 410

            # Removed archive on surviving done job returns 409 CORRUPT_GENERATION.
            shutil.rmtree(pub.generation_dir)
            r_missing_arch = await client.get(f"/api/jobs/{jid}/subtitles")
            assert r_missing_arch.status_code == 409
            assert r_missing_arch.json()["code"] == "CORRUPT_GENERATION"

    try:
        asyncio.run(_scenario())
    finally:
        rt.shutdown()
