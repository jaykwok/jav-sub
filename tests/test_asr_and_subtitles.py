"""Unit tests for MOSS ASR mel/spec/engine helpers, WAV chunking, and subtitle planning."""

from __future__ import annotations

import ctypes
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from asr.cache import AsrChunkCache, compute_asr_signature
from asr.chunking import find_energy_pause_runs, plan_chunk_cuts, slice_wav_chunks
from asr.moss_ggml_engine import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    LlamaContextParams,
    LlamaModelParams,
    _decode_raw_tensor_f32,
)
from asr.moss_mel import compute_audio_token_length, extract_moss_mel_chunks, whisper_mel_filters
from asr.moss_spec import normalize_japanese_text, parse_moss_transcript
from core.paths import WorkspacePaths
from core.settings import SettingsManager
from subtitles.ja_style import format_ja_cue
from subtitles.planner import plan_source_cues
from subtitles.srt import build_srt_and_bilingual_records
from subtitles.zh_style import format_target_cue


def test_moss_abi_struct_sizes_and_mel_frontend() -> None:
    assert ctypes.sizeof(LlamaModelParams) == 80
    assert ctypes.sizeof(LlamaContextParams) == 176
    fb = whisper_mel_filters()
    assert fb.shape == (80, 201)
    assert compute_audio_token_length(16000 * 30) == 375

    tone = np.sin(np.linspace(0, 50 * math.pi, 16000 * 4, dtype=np.float32)) * 0.2
    mels, lengths = extract_moss_mel_chunks(tone)
    assert mels.shape == (1, 80, 3000)
    assert lengths == [50]


def test_digit_embd_decoder_supports_f32_f16_and_bf16() -> None:
    ref = np.arange(20, dtype=np.float32).reshape(2, 10)
    out_f32 = _decode_raw_tensor_f32(ref.tobytes(), GGML_TYPE_F32, (2, 10))
    np.testing.assert_allclose(out_f32, ref)

    f16_bytes = ref.astype(np.float16).tobytes()
    out_f16 = _decode_raw_tensor_f32(f16_bytes, GGML_TYPE_F16, (2, 10))
    np.testing.assert_allclose(out_f16, ref, rtol=1e-3, atol=1e-3)

    bf16_u16 = (ref.view(np.uint32) >> 16).astype(np.uint16)
    out_bf16 = _decode_raw_tensor_f32(bf16_u16.tobytes(), GGML_TYPE_BF16, (2, 10))
    np.testing.assert_allclose(out_bf16, ref, rtol=1e-2, atol=1e-2)


def test_moss_transcript_parser_ignores_acoustic_tags_and_preserves_ellipsis() -> None:
    raw = (
        "[0.20][S01]本当ですか…？（笑）[1.80][laughter]"
        "[2.10][S02]はい[laughter]大丈夫です！[4.00]"
        "[4.20][music][6.00]"
    )
    segs = parse_moss_transcript(raw, duration_s=7.0)
    assert len(segs) == 2
    assert segs[0]["speaker"] == "S01"
    assert segs[0]["end"] == pytest.approx(1.80)
    assert "…" in segs[0]["text"] and "（笑）" in segs[0]["text"]
    assert "laughter" not in segs[0]["text"].lower()
    assert segs[1]["speaker"] == "S02"
    assert segs[1]["text"] == "はい大丈夫です!" or segs[1]["text"] == "はい大丈夫です！"

    assert normalize_japanese_text("あ…[music]（テスト）") == "あ…（テスト）"


def test_streaming_pause_finder_and_wav_chunk_slicing(tmp_path: Path) -> None:
    wav_file = tmp_path / "long.wav"
    sr = 16000
    tone = (np.sin(np.linspace(0, 400 * math.pi, sr * 20)) * 8000).astype(np.int16)
    silence = np.zeros(sr * 2, dtype=np.int16)
    pcm = np.concatenate([tone, silence, tone, silence, tone])
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    pauses, dur = find_energy_pause_runs(wav_file, min_pause_s=0.6)
    assert dur == pytest.approx(64.0, abs=0.1)
    assert len(pauses) == 2

    spans = plan_chunk_cuts(pauses, dur, max_s=30.0, min_s=10.0)
    assert len(spans) == 3
    chunks = slice_wav_chunks(wav_file, spans, tmp_path / "chunks")
    assert len(chunks) == 3

    exact_tone_chunks = slice_wav_chunks(wav_file, [(0.0, 20.0), (44.0, 64.0)], tmp_path / "exact_chunks")
    assert exact_tone_chunks[0].pcm_sha256 == exact_tone_chunks[1].pcm_sha256

    ws = WorkspacePaths(tmp_path / "ws")
    snap = SettingsManager(ws).current()
    sig = compute_asr_signature(snap)
    cache = AsrChunkCache(ws.asr_cache_dir)
    cache.put(sig, chunks[0].pcm_sha256, [{"start": 0.0, "end": 1.2, "speaker": "S01", "text": "テスト"}])
    assert cache.get(sig, chunks[0].pcm_sha256) == [{"start": 0.0, "end": 1.2, "speaker": "S01", "text": "テスト"}]


def test_moss_segment_sentence_and_clause_planner_splits_long_turns_and_dual_speakers() -> None:
    raw_segments = [
        {
            "start": 1.0,
            "end": 11.0,
            "speaker": "S01",
            "text": "今日はわざわざ遠くから来てくれてありがとう。明日の朝から一緒に新しい企画の準備を始めたいんだけど、時間は大丈夫かな？",
        },
        # Simultaneous dual speakers starting at 12.0s
        {"start": 12.0, "end": 14.2, "speaker": "S01", "text": "本当にいいの？"},
        {"start": 12.05, "end": 14.0, "speaker": "S02", "text": "もちろん大丈夫だよ。"},
        # Decoration-only noise
        {"start": 15.0, "end": 16.0, "speaker": "S01", "text": "…♪"},
    ]
    cues = plan_source_cues(raw_segments, max_source_chars=26, max_display_s=6.0)
    # First long turn splits into 1 sentence + 2 connected clauses; simultaneous pair merges into 1 dual-speaker cue.
    assert len(cues) == 4
    assert cues[1]["continues_into_next"] is True
    assert cues[2]["continues_from_previous"] is True
    assert cues[3]["text"].startswith("— ")
    assert "\n— " in cues[3]["text"]
    for idx in range(len(cues) - 1):
        assert cues[idx]["end"] < cues[idx + 1]["start"]
        assert cues[idx]["end"] - cues[idx]["start"] >= 0.12


def test_netflix_ja_and_zh_formatting_and_srt_export() -> None:
    ja_out = format_ja_cue("ちょっと待って...本当に、行くの?!")
    assert "…" in ja_out
    assert "。" not in ja_out and "、" not in ja_out and "?!" not in ja_out

    zh_simp = format_target_cue("真的沒問題嗎, 我們走吧!", target_lang="简体中文")
    assert "吗" in zh_simp and "，" not in zh_simp and "！" in zh_simp

    zh_trad = format_target_cue("这个软件真方便。", target_lang="繁體中文")
    assert "軟體" in zh_trad or "這個" in zh_trad

    srt_text, records = build_srt_and_bilingual_records(
        [{"start": 0.5, "end": 2.5, "speaker": "S01", "text": "おはよう。"}],
        ["早上好。"],
        mode="bilingual",
        target_lang="简体中文",
    )
    assert "00:00:00,500 --> 00:00:02,500" in srt_text
    assert "おはよう\n早上好" in srt_text
    assert len(records) == 1 and records[0]["exported"] is True
