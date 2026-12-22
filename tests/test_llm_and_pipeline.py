"""Unit tests for LLM prompt/repair, GGUF VRAM sizing, PipelineRunner, and headless CLI."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cli import run_cli
from core.paths import WorkspacePaths
from core.settings import SettingsManager
from core.store import JobStore, NewJobRequest
from llm import translator as translator_mod
from llm.cache import build_film_cache_key
from llm.prompt import (
    LOCAL_BATCH_DELIMITER,
    NO_KANA_PLAIN_GBNF,
    SourceContext,
    build_batch_messages,
    build_bounded_schema,
    build_local_delimiter_messages,
    build_local_single_messages,
    check_cue_issues,
    map_hymt_target_lang,
    parse_glossary,
    parse_local_delimiter_reply,
    parse_local_single_reply,
    parse_translation_json,
    resolve_glossary_entries,
)
from llm.translator import SubtitleTranslator
from llm.vram import DEFAULT_HYMT3_GEOMETRY, estimate_vram_mib, plan_llama_vram
from pipeline.runner import PipelineRunner


def test_prompt_v41_focus_schema_and_response_parser() -> None:
    cues = [
        {"id": 0, "text": "昨日は雨だったけど、", "continues_from_previous": False, "continues_into_next": True},
        {"id": 1, "text": "今日は晴れてよかったね。", "continues_from_previous": True, "continues_into_next": False},
        {"id": 2, "text": "ちんぽが気持ちいい。", "continues_from_previous": False, "continues_into_next": False},
    ]
    ctx = SourceContext(cues)
    msgs = build_batch_messages(ctx, [1], target_lang="简体中文", glossary="ちんぽ-肉棒")
    assert len(msgs) == 2
    assert "semantic_units" in msgs[1]["content"]
    assert '"role":"context_only"' in msgs[1]["content"]

    schema = build_bounded_schema([1, 2])
    items_schema = schema["properties"]["translations"]
    assert items_schema["items"]["properties"]["id"]["enum"] == [1, 2]
    assert "minItems" not in items_schema and "maxItems" not in items_schema
    assert "maxLength" not in items_schema["items"]["properties"]["text"]
    assert "pattern" not in items_schema["items"]["properties"]["text"]

    parsed = parse_translation_json(
        '<think>reasoning...</think>{"translations":[{"id":1,"text":"“男：今天放晴真好呢”"},{"id":2,"text":"肉棒好舒服"}]}',
        [1, 2],
    )
    assert parsed[1] == "今天放晴真好呢"
    assert parsed[2] == "肉棒好舒服"

    glossary = parse_glossary("ちんぽ-肉棒")
    assert check_cue_issues("ちんぽ", "阴茎", target_lang="简体中文", glossary_entries=glossary) == ["glossary"]
    assert check_cue_issues("ありがとう", "ありがとう", target_lang="简体中文", glossary_entries=glossary) == ["echo", "kana"]


def test_prompt_style_dynamic_terms_slash_glossary_and_cache_key() -> None:
    cues = [{"id": 0, "text": "おちんちんとマンコが気持ちいい。"}]
    ctx = SourceContext(cues)

    # Slash shorthand expands multiple Japanese sources to one target term.
    multi = parse_glossary("田中/タナカ-Tanaka\nちんぽ／チンポ -> 大雕")
    assert [(e.source, e.target) for e in multi] == [
        ("田中", "Tanaka"),
        ("タナカ", "Tanaka"),
        ("ちんぽ", "大雕"),
        ("チンポ", "大雕"),
    ]

    # Auto body-term roots expand only for Chinese targets, and explicit overrides mask shorter roots.
    zh_entries = resolve_glossary_entries(
        "おちんちん-小鸡鸡",
        target_lang="简体中文",
        term_male="肉棒",
        term_female="小穴",
    )
    assert any(e.source == "マンコ" and e.target == "小穴" and e.is_auto for e in zh_entries)
    assert check_cue_issues(
        "おちんちんが気持ちいい", "小鸡鸡好舒服", target_lang="简体中文", glossary_entries=zh_entries
    ) == []
    assert check_cue_issues(
        "おちんちんとマンコ", "小鸡鸡和阴道", target_lang="简体中文", glossary_entries=zh_entries
    ) == ["glossary"]
    assert check_cue_issues(
        "おちんちんとマンコ", "小鸡鸡和小穴", target_lang="简体中文", glossary_entries=zh_entries
    ) == []

    en_entries = resolve_glossary_entries(
        "田中-Tanaka", target_lang="English", term_male="肉棒", term_female="小穴"
    )
    assert [(e.source, e.target) for e in en_entries] == [("田中", "Tanaka")]

    # Empty body terms omit the hardcoded Chinese wording note entirely.
    msgs_bare = build_batch_messages(
        ctx, [0], target_lang="简体中文", term_male="", term_female=""
    )
    assert "性器官" not in msgs_bare[0]["content"]
    assert "如实表达" in msgs_bare[0]["content"]

    # Non-empty style relaxes tone lock in system prompt and appends gentle user instruction.
    msgs_styled = build_batch_messages(
        ctx,
        [0],
        target_lang="简体中文",
        style="亲密对白直白撩人",
        term_male="肉棒",
        term_female="",
    )
    assert "如实表达" not in msgs_styled[0]["content"]
    assert "中文默认用词为「肉棒」" in msgs_styled[0]["content"]
    assert "小穴" not in msgs_styled[0]["content"]
    assert "注意翻译的风格符合【亲密对白直白撩人】，日常普通对白保持自然通顺。" in msgs_styled[1]["content"]

    # Cache keys isolate style & Chinese body terms, while ignoring hidden Chinese terms for English.
    base_kw = dict(backend="llamacpp", model_id="m", glossary="")
    k_zh_a = build_film_cache_key(cues, target_lang="简体中文", style="", term_male="肉棒", term_female="小穴", **base_kw)
    k_zh_b = build_film_cache_key(cues, target_lang="简体中文", style="色气", term_male="肉棒", term_female="小穴", **base_kw)
    k_zh_c = build_film_cache_key(cues, target_lang="简体中文", style="", term_male="", term_female="小穴", **base_kw)
    assert len({k_zh_a, k_zh_b, k_zh_c}) == 3

    k_en_a = build_film_cache_key(cues, target_lang="English", style="", term_male="肉棒", term_female="小穴", **base_kw)
    k_en_b = build_film_cache_key(cues, target_lang="English", style="", term_male="别的", term_female="", **base_kw)
    assert k_en_a == k_en_b


def test_translator_narrows_truncated_batches_and_repairs_kana(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = WorkspacePaths(tmp_path / "llm_ws")
    ws.ensure_runtime_dirs()
    mgr = SettingsManager(ws)
    snap = mgr.save(
        {
            "TRANSLATION_BACKEND": "openai",
            "API_KEY": "sk-test-key",
            "LLM_MODEL_NAME": "deepseek/deepseek-v4-flash",
        }
    )

    cues = [{"id": i, "text": f"台詞テスト{i}です。"} for i in range(4)]
    calls: list[list[int]] = []

    def _fake_openai(messages: list[dict[str, str]], *, schema: dict[str, Any], **_kw: Any) -> str:
        ids = schema["properties"]["translations"]["items"]["properties"]["id"]["enum"]
        calls.append(list(ids))
        if len(ids) > 2:
            raise translator_mod.ResponseTruncatedError("truncated")
        items = []
        for idx in ids:
            # Inject residual kana on cue 1 during first pass; fix it on repair pass.
            if idx == 1 and len([c for c in calls if 1 in c]) == 1:
                items.append({"id": idx, "text": "これは残留かな"})
            else:
                items.append({"id": idx, "text": f"测试台词 {idx}"})
        return json.dumps({"translations": items}, ensure_ascii=False)

    monkeypatch.setattr(translator_mod, "call_openai_chat", _fake_openai)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    out = translator.translate_cues(cues, snap)
    assert out == ["测试台词 0", "测试台词 1", "测试台词 2", "测试台词 3"]
    assert calls[0] == [0, 1, 2, 3]

    # HTTPStatusError (e.g., 401 auth failure) must propagate immediately without bisecting into TRANSLATION_FAILED.
    import httpx
    from core.errors import classify_job_error

    auth_calls = 0

    def _fail_401(*_a: Any, **_kw: Any) -> str:
        nonlocal auth_calls
        auth_calls += 1
        req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        resp = httpx.Response(401, request=req, text="invalid key")
        raise httpx.HTTPStatusError("401", request=req, response=resp)

    monkeypatch.setattr(translator_mod, "call_openai_chat", _fail_401)
    fresh_cues = [{"id": i, "text": f"新しい台詞{i}"} for i in range(4)]
    with pytest.raises(httpx.HTTPStatusError) as exc_401:
        translator.translate_cues(fresh_cues, snap)
    assert auth_calls == 1
    assert classify_job_error(exc_401.value)[0] == "API_AUTH_ERROR"

    # Stage 1 repair TRANSLATION_FAILED on 1 suspect cue must soft-skip to Stage 2 instead of aborting.
    def _stage1_fails_stage2_recovers(messages: list[dict[str, str]], *, schema: dict[str, Any], **_kw: Any) -> str:
        ids = schema["properties"]["translations"]["items"]["properties"]["id"]["enum"]
        user_msg = messages[1]["content"]
        if "严禁输出任何日文" in user_msg:
            return json.dumps({"translations": [{"id": i, "text": "修复成功"} for i in ids]}, ensure_ascii=False)
        if "复译要求" in user_msg:
            return '{"translations":[]}'
        return json.dumps(
            {"translations": [{"id": i, "text": "これは残留かな" if i == 0 else "正常译文"} for i in ids]},
            ensure_ascii=False,
        )

    monkeypatch.setattr(translator_mod, "call_openai_chat", _stage1_fails_stage2_recovers)
    repair_cues = [{"id": 0, "text": "修復テスト0"}, {"id": 1, "text": "修復テスト1"}]
    repaired_out = translator.translate_cues(repair_cues, snap)
    assert repaired_out == ["修复成功", "正常译文"]


def test_openai_chat_transport_endpoints_payload_and_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import httpx
    from core.errors import AppError
    import llm.transport as transport_mod

    assert (
        transport_mod._resolve_openai_endpoint("https://openrouter.ai/api/v1", "chat/completions")
        == "https://openrouter.ai/api/v1/chat/completions"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://api.deepseek.com", "chat/completions")
        == "https://api.deepseek.com/v1/chat/completions"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://ark.cn-beijing.volces.com/api/v3", "chat/completions")
        == "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://open.bigmodel.cn/api/paas/v4", "models")
        == "https://open.bigmodel.cn/api/paas/v4/models"
    )
    assert (
        transport_mod._resolve_openai_endpoint("https://proxy.example/v1/chat/completions", "chat/completions")
        == "https://proxy.example/v1/chat/completions"
    )

    with pytest.raises(transport_mod.ResponseTruncatedError):
        transport_mod._extract_chat_completion_text(
            {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]}
        )
    with pytest.raises(AppError) as refusal_exc:
        transport_mod._extract_chat_completion_text(
            {"choices": [{"finish_reason": "stop", "message": {"refusal": "policy blocked"}}]}
        )
    assert refusal_exc.value.code == "CONTENT_POLICY_BLOCKED"
    with pytest.raises(AppError) as filter_exc:
        transport_mod._extract_chat_completion_text(
            {"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}
        )
    assert filter_exc.value.code == "CONTENT_POLICY_BLOCKED"
    with pytest.raises(httpx.RemoteProtocolError):
        transport_mod._extract_chat_completion_text({"error": {"code": 502, "message": "upstream bad gateway"}})
    with pytest.raises(AppError) as embedded_policy_exc:
        transport_mod._extract_chat_completion_text({"error": {"code": 400, "message": "blocked by content_policy"}})
    assert embedded_policy_exc.value.code == "CONTENT_POLICY_BLOCKED"
    m_ds = transport_mod._MAX_TOKENS_REJECT_RE.search("valid range of max_tokens is [1, 8192]")
    assert m_ds is not None and m_ds.group(1) == "8192"

    ws = WorkspacePaths(tmp_path / "chat_transport_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save(
        {
            "TRANSLATION_BACKEND": "openai",
            "API_KEY": "sk-test-key",
            "OPENAI_COMPATIBILITY_BASE_URL": "https://openrouter.ai/api/v1",
            "LLM_MODEL_NAME": "gpt-4.1-mini",
        }
    )
    store = transport_mod.MaxTokensCeilingStore(ws.llm_cache_dir / "max_tokens.json")
    seen_reqs: list[tuple[str, dict[str, Any]]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_reqs.append((str(req.url), body))
        if body["max_tokens"] > 4096:
            return httpx.Response(400, text="max_tokens must be at most 4096")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"translations":[{"id":0,"text":"你好"}]}'},
                    }
                ]
            },
        )

    monkeypatch.setattr(
        transport_mod,
        "build_async_http_client",
        lambda *_a, **_kw: httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    out = transport_mod.call_openai_chat(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        schema={"type": "object", "properties": {}},
        token_budget=8192,
        snapshot=snap,
        ceiling_store=store,
    )
    assert out == '{"translations":[{"id":0,"text":"你好"}]}'
    assert len(seen_reqs) == 2
    url, first_body = seen_reqs[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions"
    assert first_body["response_format"]["type"] == "json_schema"
    assert first_body["max_tokens"] == 8192
    assert seen_reqs[1][1]["max_tokens"] == 4096
    for forbidden_key in ("reasoning", "reasoning_effort", "thinking", "max_output_tokens"):
        assert forbidden_key not in first_body
    assert store.clamp("https://openrouter.ai/api/v1", "gpt-4.1-mini", 8192) == 4096


def test_vram_planner_adapts_slots_to_8gb_and_16gb_cards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.gpu import GpuDeviceInfo
    import llm.vram as vram_mod

    ws = WorkspacePaths(tmp_path / "vram_ws")
    mgr = SettingsManager(ws)
    snap = mgr.current()
    est_4_slot = estimate_vram_mib(DEFAULT_HYMT3_GEOMETRY, 4, 2048)
    assert 5600 < est_4_slot < 6000

    monkeypatch.setattr(
        vram_mod,
        "probe_nvidia_gpus",
        lambda: [GpuDeviceInfo(index=0, name="RTX 4060 Ti", total_mb=8188, free_mb=7600, used_mb=588)],
    )
    plan_8g = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_8g.ctx_per_slot == 2048 and 4 <= plan_8g.parallel <= 6

    # Pure single-cue mode (batch_size=1) uses 1024 ctx/slot and fits up to 8 slots on 8 GB.
    snap_single = snap.with_overrides(LLAMACPP_TRANSLATION_BATCH_SIZE=1)
    plan_8g_single = plan_llama_vram(tmp_path / "missing.gguf", snap_single)
    assert plan_8g_single.ctx_per_slot == 1024 and plan_8g_single.parallel == 8

    # Tight free VRAM smoothly scales down to fewer slots without OOM.
    monkeypatch.setattr(
        vram_mod,
        "probe_nvidia_gpus",
        lambda: [GpuDeviceInfo(index=0, name="RTX 4060 Ti", total_mb=8188, free_mb=6200, used_mb=1988)],
    )
    plan_8g_tight = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_8g_tight.ctx_per_slot == 2048 and 1 <= plan_8g_tight.parallel < plan_8g.parallel

    monkeypatch.setattr(
        vram_mod,
        "probe_nvidia_gpus",
        lambda: [GpuDeviceInfo(index=0, name="RTX 4080", total_mb=16376, free_mb=15200, used_mb=1176)],
    )
    plan_16g = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_16g.parallel == 8 and plan_16g.ctx_per_slot == 2048


def test_pipeline_runner_end_to_end_and_failed_audio_retention(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ws = WorkspacePaths(tmp_path / "pipe_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"fake-mp4-data")

    def _fake_extract(_v: Path, out_wav: Path, **_kw: Any) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
        return out_wav

    import pipeline.runner as runner_mod

    from core.media import MediaProbeInfo

    monkeypatch.setattr(runner_mod, "probe_media_info", lambda *_a, **_kw: MediaProbeInfo(duration_s=3.0))
    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract)

    # 1. Simulate ASR failure: extracted WAV must remain in tmp/jobs/<id>/audio/
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
    )
    ids, _, _ = store.submit_batch(
        [NewJobRequest(video_path=video, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
    )
    jid = ids[0]
    res_fail = runner.execute_job(jid)
    assert res_fail is not None and res_fail.status == "failed"
    assert res_fail.error_code == "OUT_OF_MEMORY"
    assert any((ws.jobs_tmp_dir / jid / "audio").glob("*.wav"))

    # 2. Retry with mocked ASR + translation: succeeds, writes SRT & outputs/, cleans tmp/jobs/<id>/
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: [{"start": 0.2, "end": 2.2, "speaker": "S01", "text": "こんにちは。"}],
    )
    monkeypatch.setattr(
        runner.translator,
        "translate_cues",
        lambda *_a, **_kw: ["你好。"],
    )
    store.prepare_retry(jid, backend="llamacpp", target_lang="简体中文", max_workers=2)
    res_ok = runner.execute_job(jid)
    assert res_ok is not None and res_ok.status == "done" and res_ok.cue_count == 1
    rec_after, _, _, _ = store.get_job(jid)
    assert rec_after is not None and isinstance(rec_after["duration_s"], float) and rec_after["duration_s"] >= 0.0
    assert (tmp_path / "sample-a.srt").is_file()
    assert "你好" in (tmp_path / "sample-a.srt").read_text(encoding="utf-8")
    assert not (ws.jobs_tmp_dir / jid).exists()
    assert (ws.outputs_dir / jid / "latest.json").is_file()
    store.close()


def test_headless_cli_config_and_doctor_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    import io
    import sys

    from core.events import AppEvent
    from pipeline.runner import JobRunResult, PipelineRunner

    ws = WorkspacePaths(tmp_path / "cli_ws")
    rc_set = run_cli(["config", "set", "TARGET_LANG=繁體中文", "--json"], paths=ws)
    assert rc_set == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["settings"]["TARGET_LANG"] == "繁體中文"

    run_cli(["doctor", "--json"], paths=ws)
    doc = json.loads(capsys.readouterr().out)
    assert "ffmpeg" in doc and "cuda" in doc and "models" in doc

    # Verify `run --json` flushes stdout on every streamed JSONL event (no `write() or flush()` short-circuit).
    sample_vid = tmp_path / "sample-flush.mp4"
    sample_vid.write_bytes(b"fake")

    class _TrackingStdout(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.flush_count = 0

        def flush(self) -> None:
            self.flush_count += 1
            super().flush()

    def _fake_exec(self: PipelineRunner, job_id: str, **_kw: Any) -> JobRunResult:
        self.event_bus.publish(AppEvent(kind="log", job_id=job_id, message="progress 1"))
        self.event_bus.publish(AppEvent(kind="job", job_id=job_id, stage="done", percent=100.0))
        return JobRunResult(
            job_id=job_id,
            run_id="r1",
            status="done",
            srt_path=str(tmp_path / "sample-flush.srt"),
            cue_count=1,
            duration_s=0.1,
        )

    tracker = _TrackingStdout()
    monkeypatch.setattr(PipelineRunner, "execute_job", _fake_exec)
    monkeypatch.setattr(sys, "stdout", tracker)
    rc_run = run_cli(["run", str(sample_vid), "--mode", "ja_only", "--json"], paths=ws)
    assert rc_run == 0
    lines = [json.loads(ln) for ln in tracker.getvalue().splitlines() if ln.strip()]
    assert [ev["kind"] for ev in lines] == ["log", "job", "summary"]
    assert tracker.flush_count >= 3


def test_local_translator_adapts_sampling_and_budget_on_single_cue_truncation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.local_server import LocalServerEndpoint
    from llm.vram import LlamaVramPlan

    ws = WorkspacePaths(tmp_path / "local_retry_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save({"TRANSLATION_BACKEND": "llamacpp"})

    cues = [{"id": 0, "text": "とても長いテスト台詞です。" * 4}]
    seen_calls: list[dict[str, Any]] = []

    def _fake_llama(
        _base_url: str,
        messages: list[dict[str, str]],
        *,
        grammar: str = "",
        max_tokens: int,
        temperature: float = 0.7,
        repeat_penalty: float = 1.05,
        **_kw: Any,
    ) -> str:
        assert len(messages) == 1 and messages[0]["role"] == "user"
        seen_calls.append(
            {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "repeat_penalty": repeat_penalty,
                "grammar": grammar,
                "user_len": len(messages[0]["content"]),
            }
        )
        if len(seen_calls) == 1:
            raise translator_mod.ResponseTruncatedError("本地 llama-server 输出达到长度上限被截断")
        return "这是一句很长的测试台词。"

    fake_plan = LlamaVramPlan(
        ctx_per_slot=2048,
        parallel=1,
        total_ctx=2048,
        estimated_vram_mib=5500.0,
    )
    fake_ep = LocalServerEndpoint(
        base_url="http://127.0.0.1:19999",
        model_path=tmp_path / "fake.gguf",
        plan=fake_plan,
    )

    monkeypatch.setattr(translator_mod, "call_llamacpp_chat", _fake_llama)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    shutdown_calls: list[bool] = []
    monkeypatch.setattr(translator.local_server, "ensure_running", lambda *_a, **_kw: fake_ep)
    monkeypatch.setattr(translator.local_server, "shutdown", lambda: shutdown_calls.append(True) or True)

    out = translator.translate_cues(cues, snap)
    assert out == ["这是一句很长的测试台词。"]
    assert len(shutdown_calls) == 1
    assert len(seen_calls) == 2
    assert seen_calls[0]["temperature"] == pytest.approx(0.7)
    assert seen_calls[0]["repeat_penalty"] == pytest.approx(1.05)
    assert seen_calls[1]["temperature"] < seen_calls[0]["temperature"]
    assert seen_calls[1]["repeat_penalty"] > seen_calls[0]["repeat_penalty"]
    assert seen_calls[1]["max_tokens"] > seen_calls[0]["max_tokens"]
    assert seen_calls[1]["max_tokens"] <= 2048 - 256


def test_local_native_delimiters_fallback_and_stage2_plain_gbnf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.local_server import LocalServerEndpoint
    from llm.vram import LlamaVramPlan

    assert map_hymt_target_lang("简体中文") == ("中文", True)
    assert map_hymt_target_lang("繁體中文") == ("繁体中文", True)
    assert map_hymt_target_lang("English") == ("English", False)

    cues = [
        {"id": 0, "start": 0.0, "end": 2.0, "text": "先輩、おはようございます。"},
        {"id": 1, "start": 2.1, "end": 4.0, "text": "こんにちは。"},
        {"id": 2, "start": 4.2, "end": 6.0, "text": "— 行こう！\n— 待って！"},
    ]
    gloss = resolve_glossary_entries("先輩-学长\n部長-部长", target_lang="简体中文")
    delim_msgs = build_local_delimiter_messages(
        cues, [0, 1, 2], target_lang="简体中文", glossary_entries=gloss, style="轻松自然"
    )
    assert len(delim_msgs) == 1 and delim_msgs[0]["role"] == "user"
    assert "先輩 翻译成 学长" in delim_msgs[0]["content"]
    assert "部長 翻译成 部长" not in delim_msgs[0]["content"]  # Per-batch filtered
    assert "严格符合【轻松自然】" in delim_msgs[0]["content"]
    assert "两行 `— `" in delim_msgs[0]["content"]
    assert parse_local_delimiter_reply(
        f"学长，早上好。\n{LOCAL_BATCH_DELIMITER}\n你好。\n{LOCAL_BATCH_DELIMITER}\n— 走吧！\n— 等等！",
        [0, 1, 2],
    ) == {0: "学长，早上好。", 1: "你好。", 2: "— 走吧！\n— 等等！"}

    single_msgs = build_local_single_messages(cues, 1, target_lang="简体中文", glossary_entries=gloss)
    assert len(single_msgs) == 1 and "【上下文对白】" in single_msgs[0]["content"]
    assert parse_local_single_reply("<think>x</think>【待翻译台词】\n你好。") == "你好。"

    # End-to-end local native flow: delimiter count mismatch falls back to single-cue,
    # and residual kana triggers Stage 1 -> Stage 2 plain-text no-kana GBNF.
    ws = WorkspacePaths(tmp_path / "local_delim_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save({"TRANSLATION_BACKEND": "llamacpp", "TRANSLATION_CUSTOM_GLOSSARY": "先輩-学长"})

    fake_ep = LocalServerEndpoint(
        base_url="http://127.0.0.1:19997",
        model_path=tmp_path / "fake.gguf",
        plan=LlamaVramPlan(2048, 2, 4096, 5600.0),
    )
    seen_grammars: list[str] = []

    def _fake_llama(
        _base_url: str,
        messages: list[dict[str, str]],
        *,
        grammar: str = "",
        **_kw: Any,
    ) -> str:
        seen_grammars.append(grammar)
        content = messages[0]["content"]
        # First call is Delimiters batch: simulate a 2-segment mismatch instead of 3.
        if LOCAL_BATCH_DELIMITER in content:
            return f"学长，早上好。\n{LOCAL_BATCH_DELIMITER}\n你好。"
        if "【待翻译台词】\n先輩、おはようございます。" in content:
            return "学长，早上好。"
        if "【待翻译台词】\nこんにちは。" in content:
            # Stage 2 GBNF fixes the stubborn kana echo.
            return "你好。" if grammar == NO_KANA_PLAIN_GBNF else "こんにちは。"
        return "— 走吧！\n— 等等！"

    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    monkeypatch.setattr(translator_mod, "call_llamacpp_chat", _fake_llama)
    monkeypatch.setattr(translator.local_server, "ensure_running", lambda *_a, **_kw: fake_ep)
    monkeypatch.setattr(translator.local_server, "shutdown", lambda: True)

    out = translator.translate_cues(cues, snap)
    assert out == ["学长，早上好。", "你好。", "— 走吧！\n— 等等！"]
    assert NO_KANA_PLAIN_GBNF in seen_grammars

    # Local and OpenAI cache keys stay isolated by their respective prompt versions.
    k_local = build_film_cache_key(cues, backend="llamacpp", model_id="m", target_lang="简体中文", glossary="")
    k_api = build_film_cache_key(cues, backend="openai", model_id="m", target_lang="简体中文", glossary="")
    assert k_local != k_api

    # Scene-gap batching splits across long pauses (e.g. >15s) while keeping API batches unsplit.
    gap_cues = [
        {"id": 0, "start": 0.0, "end": 2.0, "text": "scene1-a"},
        {"id": 1, "start": 3.0, "end": 5.0, "text": "scene1-b"},
        {"id": 2, "start": 65.0, "end": 67.0, "text": "scene2-a"},
        {"id": 3, "start": 68.0, "end": 70.0, "text": "scene2-b"},
    ]
    assert translator_mod.plan_translation_batches(
        gap_cues, [0, 1, 2, 3], max_items=12, max_source_chars=1200, max_gap_s=15.0
    ) == [[0, 1], [2, 3]]
    assert translator_mod.plan_translation_batches(
        gap_cues, [0, 1, 2, 3], max_items=12, max_source_chars=1200
    ) == [[0, 1, 2, 3]]


def test_local_translator_unloads_llama_server_even_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from llm.local_server import LocalServerEndpoint
    from llm.vram import LlamaVramPlan

    ws = WorkspacePaths(tmp_path / "local_unload_err_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save({"TRANSLATION_BACKEND": "llamacpp"})
    cues = [{"id": 0, "text": "テストです。"}]

    fake_ep = LocalServerEndpoint(
        base_url="http://127.0.0.1:19998",
        model_path=tmp_path / "fake.gguf",
        plan=LlamaVramPlan(4096, 1, 4096, 5500.0),
    )
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    shutdown_calls: list[bool] = []
    monkeypatch.setattr(translator.local_server, "ensure_running", lambda *_a, **_kw: fake_ep)
    monkeypatch.setattr(translator.local_server, "shutdown", lambda: shutdown_calls.append(True) or True)
    monkeypatch.setattr(
        translator_mod,
        "call_llamacpp_chat",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        translator.translate_cues(cues, snap)
    assert len(shutdown_calls) == 1


def test_empty_translation_reply_terminates_without_unbounded_recursion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.errors import AppError

    ws = WorkspacePaths(tmp_path / "empty_reply_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).save(
        {
            "TRANSLATION_BACKEND": "openai",
            "API_KEY": "sk-test-key",
            "LLM_MODEL_NAME": "deepseek/deepseek-v4-flash",
        }
    )
    cues = [{"id": 0, "text": "こんにちは"}, {"id": 1, "text": "ありがとう"}]
    call_count = 0

    def _always_empty(*_a: Any, **_kw: Any) -> str:
        nonlocal call_count
        call_count += 1
        assert call_count <= 20, "unbounded empty translation retry loop"
        return '{"translations":[]}'

    monkeypatch.setattr(translator_mod, "call_openai_chat", _always_empty)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    with pytest.raises(AppError) as exc_info:
        translator.translate_cues(cues, snap)
    assert exc_info.value.code == "TRANSLATION_FAILED"
    assert call_count <= 10


def test_cache_model_identity_and_continuation_digest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.hub import repo_dir_slug

    ws = WorkspacePaths(tmp_path / "id_ws")
    ws.ensure_runtime_dirs()
    mgr = SettingsManager(ws)

    gguf_a = tmp_path / "model-a.gguf"
    gguf_b = tmp_path / "model-b.gguf"
    gguf_a.write_bytes(b"aaa")
    gguf_b.write_bytes(b"bbbbbb")
    snap_a = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LLAMACPP_GGUF_PATH": str(gguf_a)})
    snap_b = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LLAMACPP_GGUF_PATH": str(gguf_b)})
    assert translator_mod._cache_model_identity(ws, "llamacpp", snap_a) != translator_mod._cache_model_identity(ws, "llamacpp", snap_b)

    # Default-location GGUF replacement (even identical byte length) invalidates cache identity.
    snap_def = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LLAMACPP_GGUF_PATH": ""})
    def_dir = ws.models_dir / repo_dir_slug(str(snap_def.get("LLAMACPP_MODEL_REPO")))
    def_dir.mkdir(parents=True, exist_ok=True)
    def_file = def_dir / str(snap_def.get("LLAMACPP_MODEL_FILE"))
    def_file.write_bytes(b"weights-v1")
    id_def1 = translator_mod._cache_model_identity(ws, "llamacpp", snap_def)
    def_file.write_bytes(b"weights-v2")
    id_def2 = translator_mod._cache_model_identity(ws, "llamacpp", snap_def)
    assert id_def1 != id_def2

    # Relative explicit path resolves against workspace root regardless of current working directory.
    rel_file = ws.root / "custom.gguf"
    rel_file.write_bytes(b"rel-v1")
    snap_rel = mgr.save({"TRANSLATION_BACKEND": "llamacpp", "LLAMACPP_GGUF_PATH": "custom.gguf"})
    id_rel_root = translator_mod._cache_model_identity(ws, "llamacpp", snap_rel)
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    assert translator_mod._cache_model_identity(ws, "llamacpp", snap_rel) == id_rel_root
    rel_file.write_bytes(b"rel-v2")
    assert translator_mod._cache_model_identity(ws, "llamacpp", snap_rel) != id_rel_root

    snap_api1 = mgr.save(
        {
            "TRANSLATION_BACKEND": "openai",
            "OPENAI_COMPATIBILITY_BASE_URL": "https://user:secret@a.example/v1?token=xyz",
            "LLM_MODEL_NAME": "same-model",
        }
    )
    snap_api2 = mgr.save(
        {
            "TRANSLATION_BACKEND": "openai",
            "OPENAI_COMPATIBILITY_BASE_URL": "https://b.example/v1",
            "LLM_MODEL_NAME": "same-model",
        }
    )
    id_api1 = translator_mod._cache_model_identity(ws, "openai", snap_api1)
    id_api2 = translator_mod._cache_model_identity(ws, "openai", snap_api2)
    assert id_api1 != id_api2
    assert "secret" not in id_api1 and "xyz" not in id_api1

    base_kw = dict(backend="llamacpp", model_id="m", target_lang="简体中文", glossary="")
    k1 = build_film_cache_key([{"text": "今日は"}], **base_kw)
    k2 = build_film_cache_key([{"text": "今日は", "continues_into_next": True}], **base_kw)
    assert k1 != k2


def test_runner_marks_job_failed_when_log_init_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from pipeline import runner as runner_mod

    ws = WorkspacePaths(tmp_path / "log_err_ws")
    ws.ensure_runtime_dirs()
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"v")
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    try:
        ids, _, _ = store.submit_batch(
            [NewJobRequest(video_path=video, output_dir=str(tmp_path), mode="ja_only", target_lang="简体中文", backend="llamacpp")]
        )
        monkeypatch.setattr(
            runner_mod,
            "_create_job_logger",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("cannot open log")),
        )
        runner = PipelineRunner(ws, settings, store)
        res = runner.execute_job(ids[0])
        assert res is not None and res.status == "failed"
        rec, _, _, _ = store.get_job(ids[0])
        assert rec is not None and rec["status"] == "failed"
    finally:
        store.close()


def test_asr_worker_retries_failed_chunk_once_then_aborts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec
    from core.errors import AppError

    ws = WorkspacePaths(tmp_path / "asr_retry_ws")
    ws.ensure_runtime_dirs()
    wav0 = tmp_path / "c0.wav"
    wav1 = tmp_path / "c1.wav"
    wav0.write_bytes(b"RIFF0")
    wav1.write_bytes(b"RIFF1")
    chunks = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="sha0"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="sha1"),
    ]
    snap = SettingsManager(ws).current()
    mgr = worker_mod.AsrWorkerManager(ws, gpu=translator_mod.GpuCoordinator())
    from types import SimpleNamespace

    monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: None)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(
        worker_mod,
        "ensure_asr_model_pair",
        lambda *_a, **_kw: SimpleNamespace(
            model_path=wav0, mmproj_path=wav1, model_sha256="msha", mmproj_sha256="psha"
        ),
    )
    monkeypatch.setattr(mgr, "_ensure_worker_loaded", lambda *_a, **_kw: object())
    monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)

    attempts: dict[str, int] = {}

    def _fake_send(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        wp = payload["wav_path"]
        attempts[wp] = attempts.get(wp, 0) + 1
        if wp == str(wav0) and attempts[wp] == 1:
            return {"ok": False, "error": "transient decode err"}
        if wp == str(wav0):
            return {"ok": True, "segments": [{"start": 1.0, "end": 2.0, "text": "テスト", "speaker": "S01"}]}
        return {"ok": False, "error": "persistent decode err"}

    monkeypatch.setattr(mgr, "_send_command", _fake_send)
    with pytest.raises(AppError) as exc_info:
        mgr.transcribe_chunks(chunks, snap)
    assert exc_info.value.code == "ASR_CHUNK_FAILED"
    assert attempts[str(wav0)] == 2
    assert attempts[str(wav1)] == 2


def test_asr_worker_rejects_truncated_empty_chunk_and_skips_degraded_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec
    from core.errors import AppError

    ws = WorkspacePaths(tmp_path / "asr_trunc_ws")
    ws.ensure_runtime_dirs()
    wav_silent = tmp_path / "silent.wav"
    wav_trunc = tmp_path / "trunc.wav"
    wav_partial = tmp_path / "partial.wav"
    for p in (wav_silent, wav_trunc, wav_partial):
        p.write_bytes(b"RIFF")

    snap = SettingsManager(ws).current()
    mgr = worker_mod.AsrWorkerManager(ws, gpu=translator_mod.GpuCoordinator())
    monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: None)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    pair = SimpleNamespace(model_path=wav_silent, mmproj_path=wav_trunc, model_sha256="msha", mmproj_sha256="psha")
    monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(worker_mod, "ensure_asr_model_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(mgr, "_ensure_worker_loaded", lambda *_a, **_kw: object())
    monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)

    calls: dict[str, int] = {}

    def _fake_send(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        wp = payload["wav_path"]
        calls[wp] = calls.get(wp, 0) + 1
        if wp == str(wav_silent):
            return {"ok": True, "segments": [], "truncated_at_cap": False, "loop_detected": False}
        if wp == str(wav_partial):
            return {
                "ok": True,
                "segments": [{"start": 0.5, "end": 1.5, "text": "部分", "speaker": "S01"}],
                "truncated_at_cap": False,
                "loop_detected": True,
            }
        return {"ok": True, "segments": [], "truncated_at_cap": True, "loop_detected": False}

    monkeypatch.setattr(mgr, "_send_command", _fake_send)
    c_silent = AudioChunkSpec(index=0, start_s=0.0, end_s=5.0, duration_s=5.0, wav_path=wav_silent, pcm_sha256="sil")
    c_trunc = AudioChunkSpec(index=1, start_s=5.0, end_s=10.0, duration_s=5.0, wav_path=wav_trunc, pcm_sha256="trn")
    c_partial = AudioChunkSpec(index=0, start_s=0.0, end_s=5.0, duration_s=5.0, wav_path=wav_partial, pcm_sha256="prt")

    with pytest.raises(AppError) as exc_info:
        mgr.transcribe_chunks([c_silent, c_trunc], snap)
    assert exc_info.value.code == "ASR_CHUNK_FAILED"
    assert calls[str(wav_silent)] == 1
    assert calls[str(wav_trunc)] == 1

    # Clean silence stays cached (no second RPC), while the truncated empty chunk is not cached and runs again.
    with pytest.raises(AppError):
        mgr.transcribe_chunks([c_silent, c_trunc], snap)
    assert calls[str(wav_silent)] == 1
    assert calls[str(wav_trunc)] == 2

    # Degraded non-empty output returns segments once without persisting to cache.
    assert len(mgr.transcribe_chunks([c_partial], snap)) == 1
    assert len(mgr.transcribe_chunks([c_partial], snap)) == 1
    assert calls[str(wav_partial)] == 2


def test_asr_worker_bounded_degradation_limits_cuda_fatal_seam_and_retranslate_inheritance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec
    from core.errors import AppError, FatalCudaError, classify_job_error
    from pipeline.publisher import load_verified_bilingual_archive

    ws = WorkspacePaths(tmp_path / "asr_deg_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()
    wav_base = tmp_path / "base.wav"
    wav_base.write_bytes(b"RIFF")
    pair = SimpleNamespace(model_path=wav_base, mmproj_path=wav_base, model_sha256="msha", mmproj_sha256="psha")

    def _make_mgr() -> worker_mod.AsrWorkerManager:
        mgr = worker_mod.AsrWorkerManager(ws, gpu=translator_mod.GpuCoordinator())
        monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: None)
        monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
        monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: pair)
        monkeypatch.setattr(worker_mod, "ensure_asr_model_pair", lambda *_a, **_kw: pair)
        monkeypatch.setattr(mgr, "_ensure_worker_loaded", lambda *_a, **_kw: object())
        monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)
        return mgr

    # 1. Issue #13 scenario: 44s empty looping chunk #1 + 19 normal chunks (total 3011.5s, 1.46% <= 5% and <= 60s).
    # Degrades with clear warning, preserves 19 chunks, skips caching chunk #1, caches remaining 19.
    mgr1 = _make_mgr()
    chunks_20: list[AudioChunkSpec] = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=44.0, duration_s=44.0, wav_path=wav_base, pcm_sha256="ch_bad_0")
    ]
    t_cur = 44.0
    for idx in range(1, 20):
        dur = 156.18 if idx < 19 else 3011.5 - t_cur
        chunks_20.append(
            AudioChunkSpec(
                index=idx,
                start_s=round(t_cur, 2),
                end_s=round(t_cur + dur, 2),
                duration_s=round(dur, 2),
                wav_path=wav_base,
                pcm_sha256=f"ch_ok_{idx}",
            )
        )
        t_cur += dur

    rpc_counts = {"bad": 0, "ok": 0}

    def _send_issue13(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if abs(float(payload["duration_s"]) - 44.0) < 0.2:
            rpc_counts["bad"] += 1
            return {
                "ok": True,
                "segments": [],
                "truncated_at_cap": False,
                "loop_detected": True,
                "degraded_ranges": [{"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": True,
            }
        rpc_counts["ok"] += 1
        return {
            "ok": True,
            "segments": [{"start": 1.0, "end": 3.0, "text": "正常台詞。", "speaker": "S01"}],
            "truncated_at_cap": False,
            "loop_detected": False,
            "degraded_ranges": [],
            "used_enhanced_retry": False,
        }

    monkeypatch.setattr(mgr1, "_send_command", _send_issue13)
    warns: list[str] = []
    degraded_out: list[dict[str, Any]] = []
    segs_20 = mgr1.transcribe_chunks(
        chunks_20,
        snap,
        on_warning=warns.append,
        out_degraded_ranges=degraded_out,
    )
    assert len(segs_20) == 19
    assert rpc_counts == {"bad": 1, "ok": 19}
    assert any("00:00:00–00:00:44" in w for w in warns)
    assert degraded_out == [{"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}]

    # Re-running hits cache for all 19 good chunks (0 RPCs) and only retries uncached chunk #1.
    segs_20_again = mgr1.transcribe_chunks(chunks_20, snap)
    assert len(segs_20_again) == 19
    assert rpc_counts == {"bad": 2, "ok": 19}

    # 2. Enhanced-retry clean recovery succeeds without degraded flag, and does NOT write to normal-params cache.
    enh_calls = 0

    def _send_enh(_proc: Any, _payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        nonlocal enh_calls
        enh_calls += 1
        return {
            "ok": True,
            "segments": [{"start": 1.0, "end": 3.0, "text": "強化回復。", "speaker": "S01"}],
            "truncated_at_cap": False,
            "loop_detected": False,
            "degraded_ranges": [],
            "used_enhanced_retry": True,
        }

    monkeypatch.setattr(mgr1, "_send_command", _send_enh)
    c_enh = AudioChunkSpec(index=0, start_s=0.0, end_s=44.0, duration_s=44.0, wav_path=wav_base, pcm_sha256="enh_only")
    enh_deg: list[dict[str, Any]] = []
    assert len(mgr1.transcribe_chunks([c_enh], snap, out_degraded_ranges=enh_deg)) == 1
    assert enh_deg == []
    assert len(mgr1.transcribe_chunks([c_enh], snap)) == 1
    assert enh_calls == 2  # Not cached under normal signature.

    # 3. Normal pure silent video (no loop/cap) succeeds and writes empty cache normally.
    sil_calls = 0

    def _send_silent(_proc: Any, _payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        nonlocal sil_calls
        sil_calls += 1
        return {
            "ok": True,
            "segments": [],
            "truncated_at_cap": False,
            "loop_detected": False,
            "degraded_ranges": [],
            "used_enhanced_retry": False,
        }

    monkeypatch.setattr(mgr1, "_send_command", _send_silent)
    c_sil = AudioChunkSpec(index=0, start_s=0.0, end_s=60.0, duration_s=60.0, wav_path=wav_base, pcm_sha256="pure_sil")
    assert mgr1.transcribe_chunks([c_sil], snap) == []
    assert mgr1.transcribe_chunks([c_sil], snap) == []
    assert sil_calls == 1

    # 4. Empty degraded duration > 5% (10s / 120s = 8.3%) -> raises ASR_CHUNK_FAILED.
    def _send_over_ratio(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if abs(float(payload["duration_s"]) - 10.0) < 0.2:
            return {
                "ok": True,
                "segments": [],
                "loop_detected": True,
                "truncated_at_cap": False,
                "degraded_ranges": [{"start": 0.0, "end": 10.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": True,
            }
        return {"ok": True, "segments": [{"start": 1.0, "end": 2.0, "text": "台詞", "speaker": "S01"}]}

    monkeypatch.setattr(mgr1, "_send_command", _send_over_ratio)
    with pytest.raises(AppError) as e_ratio:
        mgr1.transcribe_chunks(
            [
                AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav_base, pcm_sha256="r0"),
                AudioChunkSpec(index=1, start_s=10.0, end_s=120.0, duration_s=110.0, wav_path=wav_base, pcm_sha256="r1"),
            ],
            snap,
        )
    assert e_ratio.value.code == "ASR_CHUNK_FAILED"

    # 5. Empty degraded duration > 60s (65s / 3600s = 1.8% <= 5% but > 60s) -> raises ASR_CHUNK_FAILED.
    def _send_over_60(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if abs(float(payload["duration_s"]) - 65.0) < 0.2:
            return {
                "ok": True,
                "segments": [],
                "loop_detected": True,
                "truncated_at_cap": False,
                "degraded_ranges": [{"start": 0.0, "end": 65.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": True,
            }
        return {"ok": True, "segments": [{"start": 1.0, "end": 2.0, "text": "台詞", "speaker": "S01"}]}

    monkeypatch.setattr(mgr1, "_send_command", _send_over_60)
    with pytest.raises(AppError) as e_cap:
        mgr1.transcribe_chunks(
            [
                AudioChunkSpec(index=0, start_s=0.0, end_s=65.0, duration_s=65.0, wav_path=wav_base, pcm_sha256="c65"),
                AudioChunkSpec(index=1, start_s=65.0, end_s=3600.0, duration_s=3535.0, wav_path=wav_base, pcm_sha256="c3535"),
            ],
            snap,
        )
    assert e_cap.value.code == "ASR_CHUNK_FAILED"

    # 6. Empty degraded range within 5%/60s, but entire video has 0 valid segments -> raises ASR_CHUNK_FAILED.
    def _send_all_empty_with_deg(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if abs(float(payload["duration_s"]) - 10.0) < 0.2:
            return {
                "ok": True,
                "segments": [],
                "loop_detected": True,
                "truncated_at_cap": False,
                "degraded_ranges": [{"start": 0.0, "end": 10.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": True,
            }
        return {"ok": True, "segments": [], "loop_detected": False, "truncated_at_cap": False}

    monkeypatch.setattr(mgr1, "_send_command", _send_all_empty_with_deg)
    with pytest.raises(AppError) as e_zero:
        mgr1.transcribe_chunks(
            [
                AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav_base, pcm_sha256="z0"),
                AudioChunkSpec(index=1, start_s=10.0, end_s=1000.0, duration_s=990.0, wav_path=wav_base, pcm_sha256="z1"),
            ],
            snap,
        )
    assert e_zero.value.code == "ASR_CHUNK_FAILED"

    # 7. Fatal CUDA error stays FatalCudaError -> CUDA_FATAL (never downgraded to ASR_CHUNK_FAILED or skipped).
    monkeypatch.setattr(
        mgr1,
        "_send_command",
        lambda *_a, **_kw: {"ok": False, "fatal_cuda": True, "error": "CUDA error: illegal memory access"},
    )
    with pytest.raises(FatalCudaError) as e_cuda:
        mgr1.transcribe_chunks(
            [AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav_base, pcm_sha256="cuda0")],
            snap,
        )
    assert classify_job_error(e_cuda.value)[0] == "CUDA_FATAL"

    # 8. Seam repair using enhanced retry applies cleanly without caching, and seam failure never pollutes degraded_ranges.
    wav_s0, wav_s1 = tmp_path / "seam_a.wav", tmp_path / "seam_b.wav"
    wav_s0.write_bytes(b"RIFF0")
    wav_s1.write_bytes(b"RIFF1")
    monkeypatch.setattr(worker_mod, "has_boundary_speech", lambda *_a, **_kw: True)
    monkeypatch.setattr(
        worker_mod,
        "slice_seam_window_wav",
        lambda _l, _r, out, **_kw: (out.write_bytes(b"S"), (2.0, 2.0, "seam_enh_sha"))[1],
    )
    seam_enh_calls = 0

    def _send_seam_enh(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        nonlocal seam_enh_calls
        wp = payload["wav_path"]
        if wp == str(wav_s0):
            return {"ok": True, "segments": [{"start": 8.5, "end": 10.0, "text": "前半", "speaker": "S01"}]}
        if wp == str(wav_s1):
            return {"ok": True, "segments": [{"start": 0.0, "end": 1.5, "text": "后半", "speaker": "S01"}]}
        seam_enh_calls += 1
        return {
            "ok": True,
            "segments": [{"start": 0.8, "end": 3.2, "text": "结合句", "speaker": "S01"}],
            "truncated_at_cap": False,
            "loop_detected": False,
            "degraded_ranges": [],
            "used_enhanced_retry": True,
        }

    monkeypatch.setattr(mgr1, "_send_command", _send_seam_enh)
    seam_chunks = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav_s0, pcm_sha256="se0", cut_kind="valley"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav_s1, pcm_sha256="se1", cut_kind="end"),
    ]
    seam_deg: list[dict[str, Any]] = []
    assert [s["text"] for s in mgr1.transcribe_chunks(seam_chunks, snap, out_degraded_ranges=seam_deg)] == ["结合句"]
    assert [s["text"] for s in mgr1.transcribe_chunks(seam_chunks, snap, out_degraded_ranges=seam_deg)] == ["结合句"]
    assert seam_enh_calls == 2  # Enhanced-retry seam result was NOT written to normal-signature cache.
    assert seam_deg == []

    # 9. End-to-end PipelineRunner writes asr_degraded_ranges + run.log warning, and retranslate inherits it.
    import wave

    import numpy as np

    import pipeline.runner as runner_mod

    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, SettingsManager(ws), store)
    vid = tmp_path / "sample-deg.mp4"
    vid.write_bytes(b"fake-video")

    def _fake_extract(_video: Path, out_wav: Path, **_kw: Any) -> Path:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
        return out_wav

    from core.media import MediaProbeInfo

    monkeypatch.setattr(runner_mod, "probe_media_info", lambda *_a, **_kw: MediaProbeInfo(duration_s=3.0))
    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract)

    def _fake_transcribe_with_deg(
        _chunks: Any,
        _snap: Any,
        *,
        on_warning: Any = None,
        out_degraded_ranges: Any = None,
        **_kw: Any,
    ) -> list[dict[str, Any]]:
        if on_warning is not None:
            on_warning("语音识别存在未恢复区间：00:00:00–00:00:44 已跳过。")
        if out_degraded_ranges is not None:
            out_degraded_ranges.append(
                {"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}
            )
        return [{"start": 45.0, "end": 47.0, "speaker": "S01", "text": "おはよう。"}]

    monkeypatch.setattr(runner.asr_worker, "transcribe_chunks", _fake_transcribe_with_deg)
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_orig, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid, output_dir="", mode="zh", target_lang="简体中文", backend="llamacpp")]
    )
    res_orig = runner.execute_job(ids_orig[0])
    assert res_orig is not None and res_orig.status == "done"
    rec_orig, _, _, _ = store.get_job(ids_orig[0])
    assert rec_orig is not None
    _man1, arch1 = load_verified_bilingual_archive(Path(rec_orig["generation_dir"]))
    assert arch1["metadata"]["asr_degraded_ranges"] == [
        {"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}
    ]
    run_log_txt = (ws.job_logs_dir / ids_orig[0] / "sample-deg.run.log").read_text(encoding="utf-8")
    assert "00:00:00–00:00:44" in run_log_txt

    # Retranslate inherits `asr_degraded_ranges` into the new generation archive.
    ids_rt, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=vid,
                output_dir="",
                mode="bilingual",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="retranslate",
                source_generation_dir=str(rec_orig["generation_dir"]),
            )
        ]
    )
    res_rt = runner.execute_job(ids_rt[0])
    assert res_rt is not None and res_rt.status == "done"
    rec_rt, _, _, _ = store.get_job(ids_rt[0])
    assert rec_rt is not None
    _man2, arch2 = load_verified_bilingual_archive(Path(rec_rt["generation_dir"]))
    assert arch2["metadata"]["asr_degraded_ranges"] == [
        {"start": 0.0, "end": 44.0, "reason": "loop_detected", "empty": True}
    ]

    # 10. Degraded job whose remaining cues filter/export down to 0 aborts BEFORE overwriting existing SRT.
    vid_zero = tmp_path / "sample-deg-zero.mp4"
    vid_zero.write_bytes(b"fake-video-zero")
    existing_zero_srt = tmp_path / "sample-deg-zero.ja.srt"
    existing_zero_srt.write_text("1\n00:00:00,000 --> 00:00:02,000\n既存の手動字幕\n", encoding="utf-8")

    def _fake_transcribe_only_vocalisations(
        _chunks: Any,
        _snap: Any,
        *,
        out_degraded_ranges: Any = None,
        **_kw: Any,
    ) -> list[dict[str, Any]]:
        if out_degraded_ranges is not None:
            out_degraded_ranges.append(
                {"start": 0.0, "end": 4.0, "reason": "loop_detected", "empty": True}
            )
        return [
            {"start": 10.0, "end": 11.0, "speaker": "S01", "text": "あっ"},
            {"start": 11.2, "end": 12.2, "speaker": "S01", "text": "あっ"},
            {"start": 12.4, "end": 13.4, "speaker": "S01", "text": "んっ"},
            {"start": 13.6, "end": 14.6, "speaker": "S01", "text": "ふっ"},
        ]

    runner.settings.save({"SUBTITLE_FILTER_VOCALISATIONS": "1"})
    monkeypatch.setattr(runner.asr_worker, "transcribe_chunks", _fake_transcribe_only_vocalisations)
    ids_zero, _, _ = store.submit_batch(
        [NewJobRequest(video_path=vid_zero, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    res_zero = runner.execute_job(ids_zero[0])
    assert res_zero is not None and res_zero.status == "failed" and res_zero.error_code == "ASR_CHUNK_FAILED"
    assert existing_zero_srt.read_text(encoding="utf-8") == "1\n00:00:00,000 --> 00:00:02,000\n既存の手動字幕\n"
    store.close()


def test_cli_run_holds_workspace_instance_lock_during_execution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from core.paths import WorkspaceInstanceLock

    ws = WorkspacePaths(tmp_path / "cli_lock_ws")
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"v")
    observed_peers: list[int] = []

    def _fake_execute(self: PipelineRunner, jid: str, **_kw: Any) -> Any:
        observed_peers.append(WorkspaceInstanceLock(ws).active_peer_count())
        return SimpleNamespace(job_id=jid, status="done")

    monkeypatch.setattr(PipelineRunner, "execute_job", _fake_execute)
    rc = run_cli(["run", str(video), "--json"], paths=ws)
    assert rc == 0
    assert observed_peers == [1]
    assert WorkspaceInstanceLock(ws).active_peer_count() == 0

    # When failed_job_ids cannot be read (e.g., locked DB), CLI releases its slot without sweeping tmp/jobs/.
    retained = ws.jobs_tmp_dir / "failed-job" / "audio" / "keep.wav"
    retained.parent.mkdir(parents=True, exist_ok=True)
    retained.write_bytes(b"keep")
    monkeypatch.setattr(JobStore, "failed_job_ids", lambda self: (_ for _ in ()).throw(OSError("db locked")))
    assert run_cli(["run", str(video), "--json"], paths=ws) == 0
    assert retained.is_file()
    assert WorkspaceInstanceLock(ws).active_peer_count() == 0


def test_asr_worker_skips_truncated_seam_repair_without_caching(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from types import SimpleNamespace

    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec

    ws = WorkspacePaths(tmp_path / "asr_seam_ws")
    ws.ensure_runtime_dirs()
    wav0, wav1 = tmp_path / "s0.wav", tmp_path / "s1.wav"
    wav0.write_bytes(b"RIFF0")
    wav1.write_bytes(b"RIFF1")
    pair = SimpleNamespace(model_path=wav0, mmproj_path=wav1, model_sha256="msha", mmproj_sha256="psha")
    mgr = worker_mod.AsrWorkerManager(ws, gpu=translator_mod.GpuCoordinator())
    monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: None)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(worker_mod, "ensure_asr_model_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(worker_mod, "has_boundary_speech", lambda *_a, **_kw: True)
    monkeypatch.setattr(worker_mod, "slice_seam_window_wav", lambda _l, _r, out, **_kw: (out.write_bytes(b"S"), (2.0, 2.0, "seamsha"))[1])
    monkeypatch.setattr(mgr, "_ensure_worker_loaded", lambda *_a, **_kw: object())
    monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)

    seam_calls = 0

    def _fake_send(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        nonlocal seam_calls
        wp = payload["wav_path"]
        if wp == str(wav0):
            return {"ok": True, "segments": [{"start": 8.5, "end": 10.0, "text": "前半", "speaker": "S01"}]}
        if wp == str(wav1):
            return {"ok": True, "segments": [{"start": 0.0, "end": 1.5, "text": "后半", "speaker": "S01"}]}
        seam_calls += 1
        return {
            "ok": True,
            "segments": [{"start": 0.5, "end": 3.5, "text": "截断错句", "speaker": "S01"}],
            "truncated_at_cap": True,
            "loop_detected": False,
        }

    monkeypatch.setattr(mgr, "_send_command", _fake_send)
    chunks = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="c0", cut_kind="valley"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="c1", cut_kind="end"),
    ]
    snap = SettingsManager(ws).current()
    texts1 = [seg["text"] for seg in mgr.transcribe_chunks(chunks, snap)]
    texts2 = [seg["text"] for seg in mgr.transcribe_chunks(chunks, snap)]
    assert texts1 == ["前半", "后半"]
    assert texts2 == ["前半", "后半"]
    assert seam_calls == 2


def test_reexport_retranslate_srt_import_and_cli_on_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.errors import AppError
    from pipeline.publisher import publish_job_outputs, reexport_from_generation

    ws = WorkspacePaths(tmp_path / "reuse_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    # 1. Publish a `ja_only` generation and verify re-export rules + retranslate skipping ASR.
    video = tmp_path / "sample-a.mp4"
    video.write_bytes(b"fake-mp4")
    ja_pub = publish_job_outputs(
        ws,
        job_id="orig-ja",
        run_id="r1",
        video_path=video,
        target_srt_path=tmp_path / "sample-a.ja.srt",
        mode="ja_only",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.5, "speaker": "S01", "text": "おはよう。"}],
        translations=None,
        run_log_path=None,
    )
    with pytest.raises(AppError) as ei:
        reexport_from_generation(ja_pub.generation_dir, mode="zh", target_srt_path=tmp_path / "sample-a.srt")
    assert ei.value.code == "NO_TRANSLATION_IN_ARCHIVE"

    # Retranslate skips ASR completely (assert ASR fails if touched!) and produces a new generation.
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ASR must not run for retranslate/srt")),
    )
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_rt, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=video,
                output_dir="",
                mode="bilingual",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="retranslate",
                source_generation_dir=str(ja_pub.generation_dir),
            )
        ]
    )
    res_rt = runner.execute_job(ids_rt[0])
    assert res_rt is not None and res_rt.status == "done" and res_rt.cue_count == 1
    out_bi = (tmp_path / "sample-a.srt").read_text(encoding="utf-8")
    assert "おはよう\n译:おはよう" in out_bi
    # Original ja_only generation remains untouched on disk.
    assert (ja_pub.generation_dir / "manifest.json").is_file()

    # Re-export from the new bilingual generation to zh-only in another folder without GPU.
    rec_rt, _, _, _ = store.get_job(ids_rt[0])
    assert rec_rt is not None and rec_rt["archive_available"] is True and rec_rt["archive_has_translation"] is True
    alt_zh = tmp_path / "other" / "sample-a.srt"
    exported_p, cnt = reexport_from_generation(Path(rec_rt["generation_dir"]), mode="zh", target_srt_path=alt_zh)
    assert exported_p == alt_zh.resolve() and cnt == 1
    alt_txt = alt_zh.read_text(encoding="utf-8")
    assert "译:おはよう" in alt_txt and "おはよう\n译:" not in alt_txt

    # 2. Import standalone Japanese SRT -> skips ASR, writes safe `sample-c.zh.srt` without overwriting source.
    src_srt = tmp_path / "sample-c.srt"
    src_srt_raw = "1\n00:00:01,000 --> 00:00:03,000\nただいま。\n"
    src_srt.write_text(src_srt_raw, encoding="utf-8")
    ids_srt, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=src_srt,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
            )
        ]
    )
    res_srt = runner.execute_job(ids_srt[0])
    assert res_srt is not None and res_srt.status == "done" and res_srt.cue_count == 1
    assert Path(res_srt.srt_path).name == "sample-c.zh.srt"
    assert src_srt.read_text(encoding="utf-8") == src_srt_raw
    assert "译:ただいま" in Path(res_srt.srt_path).read_text(encoding="utf-8")
    store.close()

    # 3. CLI `run --on-exists skip` and `--on-exists rename` with SRT input.
    cli_ws = WorkspacePaths(tmp_path / "cli_on_exists_ws")
    monkeypatch.setattr(
        PipelineRunner,
        "execute_job",
        lambda self, jid, **_kw: self.store.finish_run(
            jid,
            self.store.get_job(jid)[0]["run_id"],
            status="done",
            subtitle_cue_count=1,
        )
        and None,
    )
    # `sample-c.zh.srt` already exists -> `--on-exists skip` skips cleanly.
    assert run_cli(["run", str(src_srt), "--mode", "zh", "--on-exists", "skip"], paths=cli_ws) == 0
    # `--on-exists rename` submits with numbered output `sample-c.zh.1.srt`.
    assert run_cli(["run", str(src_srt), "--mode", "zh", "--on-exists", "rename"], paths=cli_ws) == 0
    st_cli = JobStore(cli_ws.web_db_path)
    try:
        jobs_cli, _, _ = st_cli.list_jobs()
        assert len(jobs_cli) == 1
        assert Path(jobs_cli[0]["output_path"]).name == "sample-c.zh.1.srt"
        assert jobs_cli[0]["job_kind"] == "srt"
    finally:
        st_cli.close()


def test_publish_policy_protects_mid_queue_files_and_multitrack_a0_wav(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pipeline.runner as runner_mod
    from core.media import AudioStreamInfo, MediaProbeInfo

    ws = WorkspacePaths(tmp_path / "policy_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    # 1. Mid-queue file creation with `on_exists=skip` preserves disk file + archive and marks export_failed.
    src_a = tmp_path / "sample-a.srt"
    src_a.write_text("1\n00:00:00,500 --> 00:00:02,000\nおはよう。\n", encoding="utf-8")
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_skip, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=src_a,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                on_exists="skip",
            )
        ]
    )
    # User creates `sample-a.zh.srt` AFTER submission while job is still queued.
    user_mid = tmp_path / "sample-a.zh.srt"
    user_mid.write_text("用户手工修改版\n", encoding="utf-8")
    res_skip = runner.execute_job(ids_skip[0])
    assert res_skip is not None and res_skip.status == "export_failed"
    assert user_mid.read_text(encoding="utf-8") == "用户手工修改版\n"
    rec_skip, _, _, _ = store.get_job(ids_skip[0])
    assert rec_skip is not None and Path(rec_skip["generation_dir"]).is_dir()

    # 2. Mid-queue file creation with `on_exists=rename` bumps `.1.srt` -> `.2.srt` and updates DB output_path.
    ids_ren, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=src_a,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                explicit_output_srt=str(tmp_path / "sample-a.zh.1.srt"),
                on_exists="rename",
            )
        ]
    )
    user_mid_1 = tmp_path / "sample-a.zh.1.srt"
    user_mid_1.write_text("排队期间新增1\n", encoding="utf-8")
    res_ren = runner.execute_job(ids_ren[0])
    assert res_ren is not None and res_ren.status == "done"
    assert user_mid_1.read_text(encoding="utf-8") == "排队期间新增1\n"
    assert Path(res_ren.srt_path).name == "sample-a.zh.2.srt"
    assert (tmp_path / "sample-a.zh.2.srt").is_file()
    rec_ren, _, _, _ = store.get_job(ids_ren[0])
    assert rec_ren is not None and Path(rec_ren["output_path"]).name == "sample-a.zh.2.srt"

    # 3. Multi-track video selecting ordinal 0 uses `.a0.wav`, never reusing legacy `{media_fp}.wav`.
    video = tmp_path / "sample-multi.mkv"
    video.write_bytes(b"fake-multitrack")
    extracted_wavs: list[Path] = []

    s0 = AudioStreamInfo(stream_index=1, audio_ordinal=0, language="jpn", is_default=False)
    s1 = AudioStreamInfo(stream_index=2, audio_ordinal=1, language="eng", is_default=True)
    monkeypatch.setattr(runner_mod, "probe_media_info", lambda *_a, **_kw: MediaProbeInfo(3.0, (s0, s1), s0))

    def _fake_extract_multi(_v: Path, out_wav: Path, **kw: Any) -> Path:
        extracted_wavs.append(out_wav)
        assert kw.get("audio_stream_ordinal") == 0
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(np.zeros(16000 * 3, dtype=np.int16).tobytes())
        return out_wav

    monkeypatch.setattr(runner_mod, "extract_audio_16k_wav", _fake_extract_multi)
    monkeypatch.setattr(
        runner.asr_worker,
        "transcribe_chunks",
        lambda *_a, **_kw: [{"start": 0.2, "end": 2.0, "speaker": "S01", "text": "テスト"}],
    )
    ids_m, _, _ = store.submit_batch(
        [NewJobRequest(video_path=video, output_dir="", mode="ja_only", target_lang="简体中文", backend="llamacpp")]
    )
    # Pre-seed legacy un-indexed WAV in job audio dir to prove it is NOT reused for multitrack ordinal 0.
    legacy_wav = ws.jobs_tmp_dir / ids_m[0] / "audio" / f"{runner_mod.compute_media_fingerprint(video)}.wav"
    legacy_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(legacy_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.ones(16000 * 3, dtype=np.int16).tobytes())
    res_m = runner.execute_job(ids_m[0])
    assert res_m is not None and res_m.status == "done"
    assert len(extracted_wavs) == 1 and extracted_wavs[0].name.endswith(".a0.wav")
    store.close()

    # 4. CLI batch input protection: `sample-x.ja.srt` + `sample-x.srt` never overwrites `sample-x.srt`.
    cli_ws = WorkspacePaths(tmp_path / "cli_protect_ws")
    ja_in = tmp_path / "sample-x.ja.srt"
    plain_in = tmp_path / "sample-x.srt"
    ja_in.write_text("1\n00:00:00,500 --> 00:00:02,000\n一番。\n", encoding="utf-8")
    plain_in.write_text("1\n00:00:00,500 --> 00:00:02,000\n二番。\n", encoding="utf-8")
    # Under overwrite, batch output collision (both resolve to sample-x.zh.srt) aborts cleanly without touching sample-x.srt.
    assert run_cli(["run", str(ja_in), str(plain_in), "--mode", "zh", "--on-exists", "overwrite"], paths=cli_ws) == 2
    assert plain_in.read_text(encoding="utf-8").endswith("二番。\n")


def test_audit_round2_reserved_rename_retry_conflict_concurrent_reexport_and_sticky_export_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import concurrent.futures

    from core.errors import OutputConflictError
    from pipeline.publisher import publish_job_outputs, reexport_from_generation

    ws = WorkspacePaths(tmp_path / "audit2_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    store = JobStore(ws.web_db_path)
    runner = PipelineRunner(ws, settings, store)

    # P0-1: Mid-queue rename skips another active job's reserved output path (`sample-r.zh.1.srt` -> `.2.srt`).
    srt_a = tmp_path / "sample-r.srt"
    srt_a.write_text("1\n00:00:00,500 --> 00:00:02,000\n原文A\n", encoding="utf-8")
    srt_b = tmp_path / "sample-r2.srt"
    srt_b.write_text("1\n00:00:00,500 --> 00:00:02,000\n原文B\n", encoding="utf-8")
    monkeypatch.setattr(runner.translator, "translate_cues", lambda cues, *_a, **_kw: [f"译:{c['text']}" for c in cues])

    ids_ab, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_a,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                on_exists="rename",
            ),
            NewJobRequest(
                video_path=srt_b,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                explicit_output_srt=str(tmp_path / "sample-r.zh.1.srt"),
                on_exists="overwrite",
            ),
        ]
    )
    # User creates `sample-r.zh.srt` mid-queue before task A runs.
    (tmp_path / "sample-r.zh.srt").write_text("用户新增\n", encoding="utf-8")
    res_a = runner.execute_job(ids_ab[0])
    assert res_a is not None and res_a.status == "done"
    assert Path(res_a.srt_path).name == "sample-r.zh.2.srt"
    res_b = runner.execute_job(ids_ab[1])
    assert res_b is not None and res_b.status == "done"
    assert Path(res_b.srt_path).name == "sample-r.zh.1.srt"
    assert "译:原文A" in (tmp_path / "sample-r.zh.2.srt").read_text(encoding="utf-8")
    assert "译:原文B" in (tmp_path / "sample-r.zh.1.srt").read_text(encoding="utf-8")

    # P0-2: prepare_retry validates the newly computed output path after target_lang changes.
    srt_lang = tmp_path / "sample-lang.srt"
    srt_lang.write_text("1\n00:00:00,500 --> 00:00:02,000\nテスト\n", encoding="utf-8")
    ids_l1, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_lang,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
            )
        ]
    )
    started_l1 = store.start_run(ids_l1[0])
    assert started_l1 is not None
    store.finish_run(ids_l1[0], str(started_l1["run_id"]), status="failed", error_code="ERR", error_message="fail")
    # Active job B reserves `sample-lang.en.srt`.
    store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_b,
                output_dir="",
                mode="zh",
                target_lang="English",
                backend="llamacpp",
                job_kind="srt",
                explicit_output_srt=str(tmp_path / "sample-lang.en.srt"),
            )
        ]
    )
    with pytest.raises(OutputConflictError):
        store.prepare_retry(ids_l1[0], backend="llamacpp", target_lang="English", max_workers=2)

    # P1-1: Repeated export recovery failures keep `export_failed`, archive protection, and zero duplicate translation.
    translate_calls = 0

    def _counting_translate(cues: list[dict[str, Any]], *_a: Any, **_kw: Any) -> list[str]:
        nonlocal translate_calls
        translate_calls += 1
        return [f"译:{c['text']}" for c in cues]

    monkeypatch.setattr(runner.translator, "translate_cues", _counting_translate)
    srt_stick = tmp_path / "sample-stick.srt"
    srt_stick.write_text("1\n00:00:00,500 --> 00:00:02,000\nこんにちは\n", encoding="utf-8")
    ids_st, _, _ = store.submit_batch(
        [
            NewJobRequest(
                video_path=srt_stick,
                output_dir="",
                mode="zh",
                target_lang="简体中文",
                backend="llamacpp",
                job_kind="srt",
                on_exists="skip",
            )
        ]
    )
    blocker = tmp_path / "sample-stick.zh.srt"
    blocker.write_text("阻塞文件\n", encoding="utf-8")
    r1 = runner.execute_job(ids_st[0])
    assert r1 is not None and r1.status == "export_failed" and translate_calls == 1
    assert ids_st[0] in store.protected_output_dir_names(ws.outputs_dir)

    # Retry #1 while blocker still exists -> stays `export_failed`, preserves archive, does NOT re-translate.
    store.prepare_retry(ids_st[0], backend="llamacpp", target_lang="简体中文", max_workers=2)
    r2 = runner.execute_job(ids_st[0])
    assert r2 is not None and r2.status == "export_failed" and translate_calls == 1
    assert ids_st[0] in store.protected_output_dir_names(ws.outputs_dir)

    # Remove blocker and retry #2 -> recovers cleanly from archive, still 1 total translation call!
    blocker.unlink()
    store.prepare_retry(ids_st[0], backend="llamacpp", target_lang="简体中文", max_workers=2)
    r3 = runner.execute_job(ids_st[0])
    assert r3 is not None and r3.status == "done" and translate_calls == 1
    assert "译:こんにちは" in blocker.read_text(encoding="utf-8")

    # P0-3: Concurrent re-exports to the same target filename use unique temp files and never cross-write.
    pub1 = publish_job_outputs(
        ws,
        job_id="conc-a",
        run_id="r1",
        video_path=tmp_path / "shared.mp4",
        target_srt_path=tmp_path / "unused-a.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "A"}],
        translations=["字幕内容ALPHA"],
        run_log_path=None,
    )
    pub2 = publish_job_outputs(
        ws,
        job_id="conc-b",
        run_id="r2",
        video_path=tmp_path / "shared.mp4",
        target_srt_path=tmp_path / "unused-b.srt",
        mode="zh",
        target_lang="简体中文",
        cues=[{"start": 0.5, "end": 2.0, "speaker": "S01", "text": "B"}],
        translations=["字幕内容BETA"],
        run_log_path=None,
    )
    conc_dir = tmp_path / "conc_out"
    conc_dir.mkdir()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(reexport_from_generation, pub1.generation_dir, mode="zh", target_srt_path=conc_dir / "shared.srt", on_exists="rename")
        f2 = pool.submit(reexport_from_generation, pub2.generation_dir, mode="zh", target_srt_path=conc_dir / "shared.srt", on_exists="rename")
        p_out1, _ = f1.result()
        p_out2, _ = f2.result()
    assert p_out1 != p_out2
    contents = {p_out1.read_text(encoding="utf-8").strip().splitlines()[-1], p_out2.read_text(encoding="utf-8").strip().splitlines()[-1]}
    assert contents == {"字幕内容ALPHA", "字幕内容BETA"}
    store.close()
