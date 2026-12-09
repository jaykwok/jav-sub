"""In-memory ASGI tests for FastAPI routes, loopback security, and player launch commands."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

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
