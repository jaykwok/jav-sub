"""Real Microsoft Edge / Chromium CDP end-to-end interactive UI regression test."""

from __future__ import annotations

import asyncio
import hashlib
import http.server
import io
import json
import socket
import subprocess
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from core.paths import WorkspacePaths
from core.updater import (
    RELEASE_INDEX_NAME,
    RELEASE_INDEX_SCHEMA,
    RELEASE_MANIFEST_SCHEMA,
    UPDATE_ARCHIVE_NAME,
    UPDATE_MANIFEST_NAME,
    UPDATE_SHA256_NAME,
)
from web.app import create_app


def _find_chromium() -> Path | None:
    for candidate in (
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ):
        if candidate.is_file():
            return candidate
    return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_mock_github_release_server(version: str = "1.9.0") -> tuple[http.server.ThreadingHTTPServer, str]:
    files = {
        "jav-sub.exe": b"exe-bytes",
        "launcher.py": b"# launcher\n",
        "pyproject.toml": f'[project]\nname = "jav-sub"\nversion = "{version}"\n'.encode("utf-8"),
        "uv.lock": b"version = 1\n",
        "src/core/paths.py": b"# paths\n",
    }
    files[RELEASE_INDEX_NAME] = json.dumps(
        {"schema": RELEASE_INDEX_SCHEMA, "files": sorted([*files.keys(), RELEASE_INDEX_NAME])}
    ).encode("utf-8")

    manifest_bytes = json.dumps(
        {
            "schema": RELEASE_MANIFEST_SCHEMA,
            "git": {"commit": "1234567890abcdef", "dirty": False},
            "dist_root": "jav-sub",
            "files": [
                {
                    "path": rel,
                    "root": "dist",
                    "category": "payload",
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
                for rel, raw in sorted(files.items())
            ],
        }
    ).encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, raw in sorted(files.items()):
            zf.writestr(f"jav-sub/{rel}", raw)
    zip_bytes = buf.getvalue()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    rel_json = json.dumps(
        {
            "tag_name": f"v{version}",
            "draft": False,
            "prerelease": False,
            "html_url": f"{base}/release",
            "body": f"## v{version}\n- Faster MOSS GGML runtime",
            "assets": [
                {
                    "name": UPDATE_ARCHIVE_NAME,
                    "browser_download_url": f"{base}/{UPDATE_ARCHIVE_NAME}",
                    "digest": f"sha256:{zip_sha}",
                },
                {
                    "name": UPDATE_SHA256_NAME,
                    "browser_download_url": f"{base}/{UPDATE_SHA256_NAME}",
                },
                {
                    "name": UPDATE_MANIFEST_NAME,
                    "browser_download_url": f"{base}/{UPDATE_MANIFEST_NAME}",
                },
            ],
        }
    ).encode("utf-8")

    routes = {
        "/latest": ("application/json", rel_json),
        f"/{UPDATE_ARCHIVE_NAME}": ("application/zip", zip_bytes),
        f"/{UPDATE_SHA256_NAME}": ("text/plain", f"{zip_sha}  {UPDATE_ARCHIVE_NAME}\n".encode("ascii")),
        f"/{UPDATE_MANIFEST_NAME}": ("application/json", manifest_bytes),
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            hit = routes.get(self.path)
            if not hit:
                self.send_response(404)
                self.end_headers()
                return
            ctype, body = hit
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_a: Any) -> None:
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return (srv, f"{base}/latest")


@pytest.mark.e2e
def test_browser_e2e_interactive_clicks_sse_and_updater(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    browser_exe = _find_chromium()
    if browser_exe is None:
        pytest.skip("No Edge/Chrome binary available")

    import websockets

    rel_srv, rel_api_url = _start_mock_github_release_server("1.9.0")
    monkeypatch.setenv("JAV_SUB_RELEASE_API_URL", rel_api_url)

    # Seed mock HF server + legacy local MOSS weights so we also verify the opt-in model update UI.
    from asr.moss_spec import DEFAULT_ASR_MMPROJ_FILE, DEFAULT_ASR_MODEL_FILE, DEFAULT_ASR_MODEL_REPO
    from core import model_updater as mu_mod
    from core.hub import repo_dir_slug

    old_m_bytes = b"e2e-old-moss-model"
    old_p_bytes = b"e2e-old-moss-mmproj"
    new_m_bytes = b"e2e-new-moss-model"
    new_p_bytes = b"e2e-new-moss-mmproj"
    rev_new = "e" * 40
    new_m_sha = hashlib.sha256(new_m_bytes).hexdigest()
    new_p_sha = hashlib.sha256(new_p_bytes).hexdigest()

    hf_routes = {
        f"/api/models/{DEFAULT_ASR_MODEL_REPO}?blobs=true": (
            "application/json",
            json.dumps(
                {
                    "sha": rev_new,
                    "siblings": [
                        {"rfilename": DEFAULT_ASR_MODEL_FILE, "size": len(new_m_bytes), "lfs": {"oid": new_m_sha, "size": len(new_m_bytes)}},
                        {"rfilename": DEFAULT_ASR_MMPROJ_FILE, "size": len(new_p_bytes), "lfs": {"oid": new_p_sha, "size": len(new_p_bytes)}},
                    ],
                }
            ).encode("utf-8"),
        ),
        f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_new}/{DEFAULT_ASR_MODEL_FILE}": ("application/octet-stream", new_m_bytes),
        f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_new}/{DEFAULT_ASR_MMPROJ_FILE}": ("application/octet-stream", new_p_bytes),
    }

    class _MockHfHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            hit = hf_routes.get(self.path)
            if not hit:
                self.send_response(404)
                self.end_headers()
                return
            ctype, body = hit
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_a: Any) -> None:
            return

    hf_port = _free_port()
    hf_srv = http.server.ThreadingHTTPServer(("127.0.0.1", hf_port), _MockHfHandler)
    threading.Thread(target=hf_srv.serve_forever, daemon=True).start()

    monkeypatch.setattr(
        mu_mod,
        "get_bundled_asr_spec",
        lambda: mu_mod.AsrModelTargetSpec(
            repo=DEFAULT_ASR_MODEL_REPO,
            revision=rev_new,
            model_file=DEFAULT_ASR_MODEL_FILE,
            mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
            model_sha256=new_m_sha,
            mmproj_sha256=new_p_sha,
            model_bytes=len(new_m_bytes),
            mmproj_bytes=len(new_p_bytes),
            source="bundled",
        ),
    )

    ws = WorkspacePaths(tmp_path / "e2e_install")
    ws.ensure_runtime_dirs()
    (ws.root / "pyproject.toml").write_text('[project]\nname = "jav-sub"\nversion = "1.1.0"\n', encoding="utf-8")
    (ws.config_file).write_text(
        json.dumps({"HF_ENDPOINT": f"http://127.0.0.1:{hf_port}"}),
        encoding="utf-8",
    )
    legacy_dir = ws.models_dir / repo_dir_slug(DEFAULT_ASR_MODEL_REPO)
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / DEFAULT_ASR_MODEL_FILE).write_bytes(old_m_bytes)
    (legacy_dir / DEFAULT_ASR_MMPROJ_FILE).write_bytes(old_p_bytes)
    # Copy static icon assets so `/assets/images/icon.png` returns HTTP 200 without 404 console errors.
    repo_assets = Path(__file__).resolve().parents[2] / "src" / "assets" / "images"
    dst_assets = ws.root / "src" / "assets" / "images"
    dst_assets.mkdir(parents=True, exist_ok=True)
    for img in repo_assets.glob("*"):
        (dst_assets / img.name).write_bytes(img.read_bytes())

    sample_video = tmp_path / "sample-a.mp4"
    sample_video.write_bytes(b"fake-video-content")
    import web.app as web_app_mod

    monkeypatch.setattr(web_app_mod, "pick_native_videos", lambda: [str(sample_video)])
    monkeypatch.setattr(
        web_app_mod,
        "fetch_available_models",
        lambda *_a, **_kw: ["deepseek/deepseek-v4-flash", "openai/gpt-5.2-mini"],
    )

    restarted = threading.Event()
    app = create_app(
        paths=ws,
        on_restart_for_update=restarted.set,
        start_background_probes=False,
    )
    # Stub job execution so submitted job completes cleanly with a real verified archive in E2E.
    from pipeline.publisher import publish_job_outputs

    def _fast_done(
        job_id: str,
        cancel_event: Any = None,
        claimed_job: Any = None,
        is_pause_requested: Any = None,
    ) -> Any:
        del cancel_event, is_pause_requested
        rec = claimed_job if claimed_job is not None else app.state.runtime.store.start_run(job_id)
        if rec:
            pub = publish_job_outputs(
                ws,
                job_id=job_id,
                run_id=str(rec["run_id"]),
                video_path=Path(rec["video_path"]),
                target_srt_path=Path(rec["output_path"]),
                mode=str(rec["mode"]),
                target_lang=str(rec["target_lang"]),
                cues=[{"start": 0.5, "end": 2.5, "speaker": "S01", "text": "おはよう。"}],
                translations=None if rec["mode"] == "ja_only" else ["早安。"],
                run_log_path=None,
            )
            done_rec = app.state.runtime.store.finish_run(
                job_id,
                rec["run_id"],
                status="done",
                subtitle_cue_count=12,
                generation_dir=str(pub.generation_dir),
            )
            app.state.runtime.runner._emit_terminal(done_rec)

    monkeypatch.setattr(app.state.runtime.runner, "execute_job", _fast_done)

    app_port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=app_port, log_level="error"))
    srv_thread = threading.Thread(target=srv.run, daemon=True)
    srv_thread.start()
    deadline = time.monotonic() + 10.0
    while not srv.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert srv.started

    cdp_port = _free_port()
    user_data = tmp_path / "edge_profile"
    proc = subprocess.Popen(
        [
            str(browser_exe),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            "--disable-background-networking",
            f"--user-data-dir={user_data}",
            f"--remote-debugging-port={cdp_port}",
            "--window-size=1280,820",
            f"http://127.0.0.1:{app_port}/",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        ws_url = ""
        for _ in range(120):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cdp_port}/json/list", timeout=1) as resp:
                    pages = json.loads(resp.read().decode("utf-8"))
                    for p in pages:
                        if (
                            p.get("type") == "page"
                            and str(p.get("url") or "").startswith(f"http://127.0.0.1:{app_port}")
                            and p.get("webSocketDebuggerUrl")
                        ):
                            ws_url = p["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                time.sleep(0.1)
        assert ws_url, "CDP page websocket did not become ready"

        async def _drive_browser() -> None:
            exceptions: list[str] = []
            console_errors: list[str] = []
            http_errors: list[tuple[int, str]] = []
            msg_id = 0

            async with websockets.connect(ws_url, max_size=16 * 1024 * 1024) as conn:
                pending: dict[int, asyncio.Future[dict[str, Any]]] = {}

                async def _reader() -> None:
                    async for raw in conn:
                        data = json.loads(raw)
                        if "id" in data:
                            fut = pending.pop(data["id"], None)
                            if fut and not fut.done():
                                fut.set_result(data.get("result") or {})
                            continue
                        method = data.get("method", "")
                        params = data.get("params") or {}
                        if method == "Runtime.exceptionThrown":
                            exceptions.append(str(params))
                        elif method == "Runtime.consoleAPICalled" and params.get("type") == "error":
                            console_errors.append(str(params.get("args")))
                        elif method == "Network.responseReceived":
                            resp_info = params.get("response") or {}
                            status = int(resp_info.get("status") or 0)
                            url = str(resp_info.get("url") or "")
                            if status >= 400 and not url.endswith("/favicon.ico"):
                                http_errors.append((status, url))

                reader_task = asyncio.create_task(_reader())
                try:
                    async def _send(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
                        nonlocal msg_id
                        msg_id += 1
                        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
                        pending[msg_id] = fut
                        await conn.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
                        return await asyncio.wait_for(fut, timeout=10.0)

                    async def _eval(expr: str) -> Any:
                        res = await _send(
                            "Runtime.evaluate",
                            {"expression": expr, "returnByValue": True, "awaitPromise": True},
                        )
                        return (res.get("result") or {}).get("value")

                    await _send("Runtime.enable")
                    await _send("Network.enable")
                    await _send("Page.enable")

                    # Wait for SSE green dot (`conn-indicator connected`).
                    for _ in range(40):
                        connected = await _eval("document.getElementById('conn-dot')?.classList.contains('connected') || false")
                        if connected:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.getElementById('conn-dot').classList.contains('connected')") is True

                    # Expand translation settings, change target language, save.
                    await _eval("document.querySelector('#panel-translation > summary').click()")
                    await _eval(
                        "const s = document.getElementById('api-target-lang');"
                        "s.value = '繁體中文'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "document.getElementById('btn-save-translation').click();"
                    )
                    await asyncio.sleep(0.3)
                    zh_label = await _eval("document.querySelector('#r-mode option[value=\"zh\"]').textContent")
                    assert zh_label == "繁體中文"
                    seg_zh_label = await _eval("document.querySelector('#mode-segmented [data-mode=\"zh\"]').textContent")
                    assert seg_zh_label == "繁體中文"
                    assert await _eval("document.getElementById('translation-summary-tag').textContent") == "本地 · 繁中"

                    # Verify Apple 3-way segmented control, theme toggle, 4-item context menu, and collapsible log drawer.
                    await _eval("document.querySelector('#mode-segmented [data-mode=\"ja_only\"]').click()")
                    assert await _eval("document.getElementById('translation-summary-tag').textContent") == "仅日文 · 已跳过"
                    await _eval("document.querySelector('#mode-segmented [data-mode=\"bilingual\"]').click()")
                    assert await _eval("document.getElementById('r-mode').value") == "bilingual"
                    await _eval("document.querySelector('#mode-segmented [data-mode=\"zh\"]').click()")
                    assert await _eval("document.getElementById('r-mode').value") == "zh"

                    # Verify vocalisation filter switch is first in #panel-translation, defaults OFF,
                    # persists immediately, and updates #translation-summary-tag in zh and ja_only modes.
                    assert await _eval("Boolean(document.querySelector('#panel-translation .collapsible-body > :first-child #filter-vocalisations'))") is True
                    assert await _eval("document.getElementById('filter-vocalisations').checked") is False
                    assert await _eval("document.getElementById('translation-summary-tag').textContent") == "本地 · 繁中"
                    await _eval("document.getElementById('filter-vocalisations').click()")
                    for _ in range(40):
                        if await _eval("(async () => (await (await fetch('/api/settings')).json()).filter_vocalisations)()") is True:
                            break
                        await asyncio.sleep(0.05)
                    assert await _eval("(async () => (await (await fetch('/api/settings')).json()).filter_vocalisations)()") is True
                    assert await _eval("document.getElementById('filter-vocalisations').checked") is True
                    assert await _eval("document.getElementById('translation-summary-tag').textContent") == "本地 · 繁中 · 过滤"
                    await _eval("document.querySelector('#mode-segmented [data-mode=\"ja_only\"]').click()")
                    assert await _eval("document.getElementById('translation-summary-tag').textContent") == "仅日文 · 过滤"
                    assert await _eval("document.getElementById('translation-summary-tag').dataset.on") == "on"
                    await _eval("document.querySelector('#mode-segmented [data-mode=\"zh\"]').click()")
                    await _eval("document.getElementById('filter-vocalisations').click()")
                    for _ in range(40):
                        if await _eval("(async () => (await (await fetch('/api/settings')).json()).filter_vocalisations)()") is False:
                            break
                        await asyncio.sleep(0.05)
                    assert await _eval("(async () => (await (await fetch('/api/settings')).json()).filter_vocalisations)()") is False
                    assert await _eval("document.getElementById('filter-vocalisations').checked") is False
                    assert await _eval("document.getElementById('translation-summary-tag').textContent") == "本地 · 繁中"

                    t0 = await _eval("document.documentElement.dataset.theme || 'light'")
                    await _eval("document.getElementById('btn-theme-toggle').click()")
                    t1 = await _eval("document.documentElement.dataset.theme || 'light'")
                    assert t1 != t0
                    sun_disp = await _eval("getComputedStyle(document.getElementById('icon-theme-sun')).display")
                    moon_disp = await _eval("getComputedStyle(document.getElementById('icon-theme-moon')).display")
                    if t1 == "dark":
                        assert sun_disp != "none" and moon_disp == "none"
                    else:
                        assert sun_disp == "none" and moon_disp != "none"
                    await _eval("document.getElementById('btn-theme-toggle').click()")
                    t2 = await _eval("document.documentElement.dataset.theme || 'light'")
                    assert t2 == t0

                    # Verify selecting a model from combobox marks translation settings dirty.
                    await _eval(
                        "(() => {"
                        "  const b = document.getElementById('translation-backend');"
                        "  b.value = 'openai'; b.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  const k = document.getElementById('api-key');"
                        "  k.value = 'sk-e2e-test'; k.dispatchEvent(new Event('input', {bubbles:true}));"
                        "})()"
                    )
                    await _eval("document.getElementById('btn-fetch-models').click()")
                    for _ in range(40):
                        fetched = await _eval(
                            "!document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')"
                            " && document.querySelectorAll('#api-model-list li').length > 0"
                        )
                        if fetched:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is False
                    await _eval(
                        "(() => {"
                        "  const li = Array.from(document.querySelectorAll('#api-model-list li')).find(x => x.textContent === 'openai/gpt-5.2-mini');"
                        "  li.dispatchEvent(new MouseEvent('mousedown', {bubbles:true, cancelable:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('api-model').value") == "openai/gpt-5.2-mini"
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is True
                    # Switch back to local llamacpp and save cleanly for subsequent assertions.
                    await _eval(
                        "(() => {"
                        "  const b = document.getElementById('translation-backend');"
                        "  b.value = 'llamacpp'; b.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  document.getElementById('btn-save-translation').click();"
                        "})()"
                    )
                    for _ in range(40):
                        if not await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')"):
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is False

                    # Verify collapsible translation style preset, tune panel, Chinese term visibility, and reset.
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is True
                    assert await _eval("document.getElementById('api-style-preset').value") == "default"
                    await _eval(
                        "(() => {"
                        "  const s = document.getElementById('api-style-preset');"
                        "  s.value = 'spicy'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is True
                    assert await _eval("document.getElementById('api-translation-style').value.includes('色气')") is True
                    # Selecting 'custom' while collapsed auto-expands the tune panel; switching back auto-collapses it
                    # even after style textarea blurs without typing (e.g. clicking back into the preset <select>).
                    await _eval(
                        "(() => {"
                        "  const s = document.getElementById('api-style-preset');"
                        "  s.value = 'custom'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  document.getElementById('api-translation-style').blur();"
                        "})()"
                    )
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is False
                    assert await _eval("document.getElementById('api-style-preset').value") == "custom"
                    await _eval(
                        "(() => {"
                        "  const s = document.getElementById('api-style-preset');"
                        "  s.value = 'spicy'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is True
                    # Same auto-collapse when switching from 'custom' back to 'default'.
                    await _eval(
                        "(() => {"
                        "  const s = document.getElementById('api-style-preset');"
                        "  s.value = 'custom'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  s.value = 'default'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is True
                    # Manually opening via '微调' stays open when switching presets.
                    await _eval("document.getElementById('btn-toggle-style-tune').click()")
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is False
                    await _eval(
                        "(() => {"
                        "  const s = document.getElementById('api-style-preset');"
                        "  s.value = 'custom'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  s.value = 'spicy'; s.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('translation-tune-panel').hidden") is False
                    assert await _eval("document.getElementById('translation-terms-field').hidden") is False
                    # Switching target language to English hides Chinese body-term inputs, then restore.
                    await _eval(
                        "(() => {"
                        "  const lang = document.getElementById('api-target-lang');"
                        "  lang.value = 'English'; lang.dispatchEvent(new Event('change', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('translation-terms-field').hidden") is True
                    await _eval(
                        "(() => {"
                        "  const lang = document.getElementById('api-target-lang');"
                        "  lang.value = '繁體中文'; lang.dispatchEvent(new Event('change', {bubbles:true}));"
                        "  const m = document.getElementById('api-term-male');"
                        "  m.value = ''; m.dispatchEvent(new Event('input', {bubbles:true}));"
                        "  const g = document.getElementById('api-glossary');"
                        "  g.value = '田中-Tanaka'; g.dispatchEvent(new Event('input', {bubbles:true}));"
                        "})()"
                    )
                    assert await _eval("document.getElementById('style-tune-dot').hidden") is False
                    # Reset restores style and default body terms without clearing custom glossary.
                    await _eval("document.getElementById('btn-reset-style').click()")
                    assert await _eval("document.getElementById('api-style-preset').value") == "default"
                    assert await _eval("document.getElementById('api-term-male').value") == "肉棒"
                    assert await _eval("document.getElementById('api-glossary').value") == "田中-Tanaka"
                    await _eval("document.getElementById('btn-save-translation').click()")
                    for _ in range(40):
                        if not await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')"):
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is False

                    # Verify 4-item input context menu (Cut/Copy/Paste/Select All).
                    ctx_labels = await _eval(
                        "(() => {"
                        "  const el = document.getElementById('api-glossary');"
                        "  el.dispatchEvent(new MouseEvent('contextmenu', {bubbles:true, cancelable:true, clientX:20, clientY:20}));"
                        "  const btns = Array.from(document.querySelectorAll('.ctx-paste-menu button')).map(b => b.textContent);"
                        "  document.body.click();"
                        "  return btns;"
                        "})()"
                    )
                    assert ctx_labels == ["剪切", "复制", "粘贴", "全选"]

                    await _eval("document.getElementById('btn-log-toggle').click()")
                    assert await _eval("document.getElementById('log-pane').classList.contains('is-collapsed')") is True
                    await _eval("document.getElementById('btn-log-toggle').click()")
                    assert await _eval("document.getElementById('log-pane').classList.contains('is-collapsed')") is False

                    # Click drop-zone -> remove single pending item -> re-add -> submit with dirty glossary auto-flush.
                    await _eval("document.getElementById('drop-zone').click()")
                    await asyncio.sleep(0.25)
                    assert await _eval("document.querySelectorAll('.pending-remove-btn').length") == 1
                    await _eval("document.querySelector('.pending-remove-btn').click()")
                    assert await _eval("document.getElementById('btn-submit').disabled") is True
                    await _eval("document.getElementById('drop-zone').click()")
                    await asyncio.sleep(0.25)
                    assert await _eval("document.getElementById('btn-submit').disabled") is False
                    await _eval(
                        "const g = document.getElementById('api-glossary');"
                        "g.value = 'テスト-测试'; g.dispatchEvent(new Event('input', {bubbles:true}));"
                    )
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is True
                    await _eval("document.getElementById('btn-submit').click()")

                    for _ in range(40):
                        done_cards = await _eval("document.querySelectorAll('.status-pill.done').length")
                        if done_cards == 1:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.querySelectorAll('.status-pill.done').length") == 1
                    assert await _eval("document.getElementById('btn-save-translation').classList.contains('btn-save-dirty')") is False
                    assert "本地" in str(await _eval("document.querySelector('.job-meta-tag').textContent"))
                    assert "耗时 --" in str(await _eval("document.querySelector('.job-detail').textContent"))

                    # Verify completed card `···` archive menu: quick re-export bilingual, save-as modal, and retranslate.
                    await _eval("document.querySelector('.job-more-btn').click()")
                    await asyncio.sleep(0.15)
                    assert await _eval("Boolean(document.querySelector('.job-more-menu'))") is True
                    await _eval("document.querySelector('[data-menu-action=\"export-bilingual\"]').click()")
                    for _ in range(40):
                        if (tmp_path / "sample-a.srt").is_file() and "おはよう\n早安" in (tmp_path / "sample-a.srt").read_text(encoding="utf-8"):
                            break
                        await asyncio.sleep(0.05)
                    assert "おはよう\n早安" in (tmp_path / "sample-a.srt").read_text(encoding="utf-8")

                    save_as_dir = tmp_path / "e2e_save_as"
                    await _eval("document.querySelector('.job-more-btn').click()")
                    await asyncio.sleep(0.1)
                    await _eval("document.querySelector('[data-menu-action=\"export-save-as\"]').click()")
                    assert await _eval("!document.getElementById('reexport-modal').hidden") is True
                    await _eval(
                        f"document.querySelector('#reexport-mode-segmented [data-mode=\"ja_only\"]').click();"
                        f"document.getElementById('reexport-output-dir').value = {json.dumps(str(save_as_dir))};"
                        "document.getElementById('btn-reexport-confirm').click();"
                    )
                    for _ in range(40):
                        if await _eval("document.getElementById('reexport-modal').hidden") and (save_as_dir / "sample-a.ja.srt").is_file():
                            break
                        await asyncio.sleep(0.05)
                    assert (save_as_dir / "sample-a.ja.srt").is_file()

                    await _eval("document.querySelector('.job-more-btn').click()")
                    await asyncio.sleep(0.1)
                    await _eval("document.querySelector('[data-menu-action=\"retranslate\"]').click()")
                    for _ in range(40):
                        if await _eval("document.querySelectorAll('.status-pill.done').length") == 2:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.querySelectorAll('.status-pill.done').length") == 2

                    # Re-submit sample-a.mp4 while sample-a.srt exists -> conflict modal opens -> pick rename -> completes cleanly.
                    await _eval("document.getElementById('drop-zone').click()")
                    await asyncio.sleep(0.2)
                    await _eval("document.getElementById('btn-submit').click()")
                    for _ in range(40):
                        if await _eval("!document.getElementById('conflict-modal').hidden"):
                            break
                        await asyncio.sleep(0.05)
                    assert await _eval("!document.getElementById('conflict-modal').hidden") is True
                    assert await _eval("document.getElementById('btn-conflict-confirm').disabled") is True
                    await _eval("document.getElementById('conflict-opt-rename').click()")
                    assert await _eval("document.getElementById('btn-conflict-confirm').disabled") is False
                    await _eval("document.getElementById('btn-conflict-confirm').click()")
                    for _ in range(40):
                        if await _eval("document.querySelectorAll('.status-pill.done').length") == 3 and (tmp_path / "sample-a.1.srt").is_file():
                            break
                        await asyncio.sleep(0.1)
                    assert (tmp_path / "sample-a.1.srt").is_file()

                    # Verify opt-in ASR model update notice appears in sidebar & version pill, then dismisses cleanly.
                    for _ in range(40):
                        visible = await _eval("!document.getElementById('sidebar-model-update').hidden")
                        if visible:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("!document.getElementById('sidebar-model-update').hidden") is True
                    assert "模型可更新" in str(await _eval("document.getElementById('btn-update-trigger').textContent"))
                    await _eval("document.getElementById('btn-sidebar-model-dismiss').click()")
                    for _ in range(40):
                        if await _eval("document.getElementById('sidebar-model-update').hidden"):
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("document.getElementById('sidebar-model-update').hidden") is True

                    # Open online update modal, check & apply ASR model update, then check & apply app update.
                    await _eval("document.getElementById('btn-update-trigger').click()")
                    await asyncio.sleep(0.2)
                    await _eval("document.getElementById('btn-model-check').click()")
                    for _ in range(40):
                        if await _eval("!document.getElementById('btn-model-start').hidden"):
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("!document.getElementById('btn-model-start').hidden") is True
                    await _eval("document.getElementById('btn-model-start').click()")
                    for _ in range(40):
                        txt = str(await _eval("document.getElementById('model-update-active-info').textContent"))
                        if "推荐版本" in txt:
                            break
                        await asyncio.sleep(0.1)
                    assert "推荐版本" in str(await _eval("document.getElementById('model-update-active-info').textContent"))
                    await _eval("document.getElementById('btn-update-close').click()")
                    await asyncio.sleep(0.15)

                    # Seed legacy ASR cache + uv cache, open Storage modal, verify inline two-step confirm & cleanup.
                    legacy_dir = ws.asr_cache_dir / "4a4dcc17177d"
                    legacy_dir.mkdir(parents=True, exist_ok=True)
                    (legacy_dir / "signature.json").write_text(
                        '{"schema":"asr_result_cache_v1","stage":"text"}', encoding="utf-8"
                    )
                    (legacy_dir / ("e" * 64 + ".json")).write_text(
                        '{"schema":"asr_result_cache_v1"}', encoding="utf-8"
                    )
                    (ws.uv_cache_dir / "archive-v0").mkdir(parents=True, exist_ok=True)
                    (ws.uv_cache_dir / "archive-v0" / "sample.whl").write_bytes(b"z" * 4096)

                    await _eval("document.getElementById('btn-storage-trigger').click()")
                    for _ in range(40):
                        ready = await _eval("!document.getElementById('storage-content').hidden")
                        if ready:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("!document.getElementById('storage-modal').hidden") is True
                    assert await _eval("document.getElementById('btn-storage-clean').disabled") is False

                    # Verify re-opening modal immediately clears old checkboxes & disables clean while loading (delayed fetch),
                    # and that a late POST /api/storage/clean response arriving after SSE finished never re-locks the modal.
                    await _eval("document.getElementById('btn-storage-close').click()")
                    await _eval(
                        "window.__origFetch = window.fetch.bind(window);"
                        "window.fetch = async (url, opts) => {"
                        "  const res = await window.__origFetch(url, opts);"
                        "  if (String(url).includes('/api/storage/summary') && !window.__summaryDelayedOnce) {"
                        "    window.__summaryDelayedOnce = true;"
                        "    await new Promise((r) => setTimeout(r, 250));"
                        "  } else if (String(url).includes('/api/storage/clean')) {"
                        "    await new Promise((r) => setTimeout(r, 350));"
                        "  }"
                        "  return res;"
                        "};"
                    )
                    try:
                        await _eval("document.getElementById('btn-storage-trigger').click()")
                        # Immediately during loading: old DOM cleared and clean/confirm disabled.
                        assert await _eval("document.getElementById('btn-storage-clean').disabled") is True
                        assert await _eval("document.querySelectorAll('input[data-storage-cat]').length") == 0
                        for _ in range(40):
                            if await _eval("!document.getElementById('storage-content').hidden"):
                                break
                            await asyncio.sleep(0.05)
                        assert await _eval("document.getElementById('btn-storage-clean').disabled") is False

                        await _eval("document.getElementById('btn-storage-clean').click()")
                        assert await _eval("!document.getElementById('btn-storage-confirm-run').hidden") is True
                        await _eval("document.getElementById('btn-storage-confirm-run').click()")
                        for _ in range(60):
                            if not legacy_dir.exists() and not (ws.uv_cache_dir / "archive-v0" / "sample.whl").exists():
                                badge_hidden = await _eval("document.getElementById('storage-cleaning-badge').hidden")
                                close_ok = await _eval("!document.getElementById('btn-storage-close').disabled")
                                if badge_hidden and close_ok:
                                    break
                            await asyncio.sleep(0.1)
                        # Wait past the 350ms delayed POST response and verify late cleaning=true did NOT re-lock UI.
                        await asyncio.sleep(0.45)
                        assert await _eval("document.getElementById('storage-cleaning-badge').hidden") is True
                        assert await _eval("document.getElementById('btn-storage-close').disabled") is False
                    finally:
                        await _eval("if (window.__origFetch) { window.fetch = window.__origFetch; delete window.__origFetch; }")
                    assert not legacy_dir.exists()
                    assert not (ws.uv_cache_dir / "archive-v0" / "sample.whl").exists()
                    assert "共删除" in str(await _eval("document.getElementById('storage-last-result').textContent"))
                    await _eval("document.getElementById('btn-storage-close').click()")
                    await asyncio.sleep(0.15)
                    assert await _eval("document.getElementById('storage-modal').hidden") is True

                    await _eval("document.getElementById('btn-update-trigger').click()")
                    await asyncio.sleep(0.2)
                    await _eval("document.getElementById('btn-update-check').click()")
                    for _ in range(40):
                        can_start = await _eval("!document.getElementById('btn-update-start').hidden")
                        if can_start:
                            break
                        await asyncio.sleep(0.1)
                    assert await _eval("!document.getElementById('btn-update-start').hidden") is True
                    await _eval("document.getElementById('btn-update-start').click()")

                    for _ in range(50):
                        if restarted.is_set():
                            break
                        await asyncio.sleep(0.1)
                    assert restarted.is_set()
                    assert (ws.updates_tmp_dir / "pending-update.json").is_file()
                    assert (ws.updates_tmp_dir / "release-manifest.json").is_file()

                    assert not exceptions, f"Uncaught JS exceptions: {exceptions}"
                    assert not console_errors, f"Console errors: {console_errors}"
                    assert not http_errors, f"HTTP >= 400 responses: {http_errors}"
                finally:
                    reader_task.cancel()

        asyncio.run(_drive_browser())
    finally:
        proc.kill()
        srv.should_exit = True
        srv_thread.join(timeout=4.0)
        rel_srv.shutdown()
        hf_srv.shutdown()
        app.state.runtime.shutdown()
