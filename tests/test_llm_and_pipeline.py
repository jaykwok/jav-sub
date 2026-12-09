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
    SourceContext,
    build_batch_messages,
    build_bounded_schema,
    check_cue_issues,
    parse_glossary,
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
    msgs = build_batch_messages(ctx, [1], target_lang="简体中文", glossary="ちんぽ-肉棒", compact=True)
    assert len(msgs) == 2
    assert "semantic_units" in msgs[1]["content"]
    assert '"role":"context_only"' in msgs[1]["content"]

    schema = build_bounded_schema(cues, [1, 2], forbid_kana=True)
    items_schema = schema["properties"]["translations"]
    assert items_schema["minItems"] == 2 and items_schema["maxItems"] == 2
    assert "pattern" in items_schema["items"]["properties"]["text"]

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
        ctx, [0], target_lang="简体中文", term_male="", term_female="", compact=True
    )
    assert "性器官" not in msgs_bare[0]["content"]
    assert "不加戏" in msgs_bare[0]["content"]

    # Non-empty style relaxes tone lock in system prompt and appends gentle user instruction.
    msgs_styled = build_batch_messages(
        ctx,
        [0],
        target_lang="简体中文",
        style="亲密对白直白撩人",
        term_male="肉棒",
        term_female="",
        compact=True,
    )
    assert "不加戏" not in msgs_styled[0]["content"]
    assert "中文默认用词为「肉棒」" in msgs_styled[0]["content"]
    assert "小穴" not in msgs_styled[0]["content"]
    assert "注意翻译的风格符合【亲密对白直白撩人】，日常普通对白保持自然通顺。" in msgs_styled[1]["content"]

    # Cache keys isolate style & Chinese body terms, while ignoring hidden Chinese terms for English.
    base_kw = dict(backend="llamacpp", model_id="m", glossary="", reasoning_effort="none")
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
    calls: list[tuple[list[int], bool]] = []

    def _fake_openai(messages: list[dict[str, str]], *, schema: dict[str, Any], **_kw: Any) -> str:
        ids = schema["properties"]["translations"]["items"]["properties"]["id"]["enum"]
        forbid = "pattern" in schema["properties"]["translations"]["items"]["properties"]["text"]
        calls.append((list(ids), forbid))
        if len(ids) > 2:
            raise translator_mod.ResponseTruncatedError("truncated")
        items = []
        for idx in ids:
            # Inject residual kana on cue 1 during first pass; fix it on repair pass.
            if idx == 1 and len([c for c in calls if 1 in c[0]]) == 1:
                items.append({"id": idx, "text": "これは残留かな"})
            else:
                items.append({"id": idx, "text": f"测试台词 {idx}"})
        return json.dumps({"translations": items}, ensure_ascii=False)

    monkeypatch.setattr(translator_mod, "call_openai_responses", _fake_openai)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    out = translator.translate_cues(cues, snap)
    assert out == ["测试台词 0", "测试台词 1", "测试台词 2", "测试台词 3"]
    assert calls[0][0] == [0, 1, 2, 3]


def test_vram_planner_adapts_slots_to_8gb_and_16gb_cards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from core.gpu import GpuDeviceInfo
    import llm.vram as vram_mod

    ws = WorkspacePaths(tmp_path / "vram_ws")
    snap = SettingsManager(ws).current()
    est_2_slot = estimate_vram_mib(DEFAULT_HYMT3_GEOMETRY, 2, 4096)
    assert 5400 < est_2_slot < 6000

    monkeypatch.setattr(
        vram_mod,
        "probe_nvidia_gpus",
        lambda: [GpuDeviceInfo(index=0, name="RTX 4060 Ti", total_mb=8188, free_mb=7600, used_mb=588)],
    )
    plan_8g = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_8g.parallel == 2 and plan_8g.ctx_per_slot == 4096

    monkeypatch.setattr(
        vram_mod,
        "probe_nvidia_gpus",
        lambda: [GpuDeviceInfo(index=0, name="RTX 4080", total_mb=16376, free_mb=15200, used_mb=1176)],
    )
    plan_16g = plan_llama_vram(tmp_path / "missing.gguf", snap)
    assert plan_16g.parallel == 4 and plan_16g.ctx_per_slot == 8192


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

    monkeypatch.setattr(runner_mod, "probe_media_duration", lambda *_a, **_kw: 3.0)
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
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    ws = WorkspacePaths(tmp_path / "cli_ws")
    rc_set = run_cli(["config", "set", "TARGET_LANG=繁體中文", "--json"], paths=ws)
    assert rc_set == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["settings"]["TARGET_LANG"] == "繁體中文"

    run_cli(["doctor", "--json"], paths=ws)
    doc = json.loads(capsys.readouterr().out)
    assert "ffmpeg" in doc and "cuda" in doc and "models" in doc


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
        schema: dict[str, Any],
        max_tokens: int,
        temperature: float = 0.7,
        repeat_penalty: float = 1.05,
        **_kw: Any,
    ) -> str:
        seen_calls.append(
            {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "repeat_penalty": repeat_penalty,
                "user_len": len(messages[1]["content"]),
            }
        )
        if len(seen_calls) == 1:
            raise translator_mod.ResponseTruncatedError("本地 llama-server 输出达到长度上限被截断")
        return json.dumps({"translations": [{"id": 0, "text": "这是一句很长的测试台词。"}]}, ensure_ascii=False)

    fake_plan = LlamaVramPlan(
        ctx_per_slot=4096,
        parallel=1,
        total_ctx=4096,
        focus_radius=4,
        focus_context_chars=2400,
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
    assert seen_calls[1]["max_tokens"] <= 4096 - 256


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
        plan=LlamaVramPlan(4096, 1, 4096, 4, 2400, 5500.0),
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

    monkeypatch.setattr(translator_mod, "call_openai_responses", _always_empty)
    translator = SubtitleTranslator(ws, gpu=translator_mod.GpuCoordinator())
    with pytest.raises(AppError) as exc_info:
        translator.translate_cues(cues, snap)
    assert exc_info.value.code == "TRANSLATION_FAILED"
    assert call_count <= 10


def test_cache_model_identity_continuation_digest_and_prune_preserves_user_dirs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import bootstrap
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

    base_kw = dict(backend="llamacpp", model_id="m", target_lang="简体中文", glossary="", reasoning_effort="none")
    k1 = build_film_cache_key([{"text": "今日は"}], **base_kw)
    k2 = build_film_cache_key([{"text": "今日は", "continues_into_next": True}], **base_kw)
    assert k1 != k2

    # Retired artifact pruning only removes `.venv` packages, never `models/` or `cache/torch`.
    user_model = tmp_path / "models" / "my-qwen3-asr.gguf"
    torch_cache = tmp_path / "cache" / "torch" / "keep.bin"
    old_pkg = tmp_path / ".venv" / "Lib" / "site-packages" / "torch"
    user_model.parent.mkdir(parents=True)
    torch_cache.parent.mkdir(parents=True)
    old_pkg.mkdir(parents=True)
    user_model.write_bytes(b"keep")
    torch_cache.write_bytes(b"keep")
    bootstrap.prune_retired_v1_artifacts_once(tmp_path)
    assert user_model.is_file()
    assert torch_cache.is_file()
    assert not old_pkg.exists()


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
    assert calls[str(wav_trunc)] == 2

    # Clean silence stays cached (no second RPC), while the truncated empty chunk is re-attempted.
    with pytest.raises(AppError):
        mgr.transcribe_chunks([c_silent, c_trunc], snap)
    assert calls[str(wav_silent)] == 1
    assert calls[str(wav_trunc)] == 4

    # Degraded non-empty output returns segments once without persisting to cache.
    assert len(mgr.transcribe_chunks([c_partial], snap)) == 1
    assert len(mgr.transcribe_chunks([c_partial], snap)) == 1
    assert calls[str(wav_partial)] == 2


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
