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
from llm.prompt import (
    SourceContext,
    build_batch_messages,
    build_bounded_schema,
    check_cue_issues,
    parse_glossary,
    parse_translation_json,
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
