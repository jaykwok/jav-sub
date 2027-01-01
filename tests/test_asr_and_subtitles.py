"""Unit tests for MOSS ASR mel/spec/engine helpers, WAV chunking, and subtitle planning."""

from __future__ import annotations

import ctypes
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from asr.cache import AsrChunkCache, compute_asr_signature
from asr.chunking import (
    analyze_wav_energy,
    plan_chunk_cuts_detailed,
    plan_wav_chunk_specs,
    slice_seam_window_wav,
)
from asr.moss_ggml_engine import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    LlamaContextParams,
    LlamaModelParams,
    _decode_raw_tensor_f32,
)
from asr.moss_mel import compute_audio_token_length, extract_moss_mel_chunks, whisper_mel_filters
from asr.moss_spec import (
    detect_moss_repetition_loop,
    detect_token_cycle,
    has_moss_structural_markers,
    normalize_japanese_text,
    parse_moss_transcript,
)
from asr.worker import has_boundary_speech, reconcile_seam_segments, transcribe_audio_with_bisect
from core.gpu import GpuCoordinator
from core.paths import WorkspacePaths
from core.settings import SettingsManager
from core.store import JobStore, NewJobRequest
from pipeline.runner import PipelineRunner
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

    profile = analyze_wav_energy(wav_file, min_pause_s=0.6)
    assert profile.duration_s == pytest.approx(64.0, abs=0.1)
    assert len(profile.pause_runs) == 2

    detailed = plan_chunk_cuts_detailed(profile.pause_runs, profile.duration_s, max_s=30.0, min_s=10.0)
    spans = [(p.start_s, p.end_s) for p in detailed]
    assert len(spans) == 3
    chunks = plan_wav_chunk_specs(wav_file, spans)
    assert len(chunks) == 3

    exact_tone_chunks = plan_wav_chunk_specs(wav_file, [(0.0, 20.0), (44.0, 64.0)])
    assert exact_tone_chunks[0].pcm_sha256 == exact_tone_chunks[1].pcm_sha256

    ws = WorkspacePaths(tmp_path / "ws")
    snap = SettingsManager(ws).current()
    sig = compute_asr_signature(snap)
    cache = AsrChunkCache(ws.asr_cache_dir)
    cache.put(sig, chunks[0].pcm_sha256, [{"start": 0.0, "end": 1.2, "speaker": "S01", "text": "テスト"}])
    assert cache.get(sig, chunks[0].pcm_sha256) == [{"start": 0.0, "end": 1.2, "speaker": "S01", "text": "テスト"}]

    # Overlapping split turns stay strictly chronological and break interrupted continuation links.
    interleaved = plan_source_cues(
        [
            {"start": 10.0, "end": 20.0, "speaker": "S01", "text": "最初の長いセリフだよ。後半のセリフも続くよ。"},
            {"start": 12.0, "end": 13.5, "speaker": "S02", "text": "うん、そうだね。"},
        ]
    )
    assert [c["speaker"] for c in interleaved] == ["S01", "S02", "S01"]
    assert all(interleaved[i]["end"] < interleaved[i + 1]["start"] for i in range(len(interleaved) - 1))
    assert interleaved[1]["start"] == pytest.approx(12.0, abs=0.5)
    assert interleaved[2]["end"] - interleaved[2]["start"] > 1.0

    # Lowercase Traditional Chinese targets stay Traditional instead of falling back to Simplified.
    from subtitles.zh_style import convert_chinese_variant

    assert convert_chinese_variant("简体软件", "zh-tw") == "簡體軟體"
    assert convert_chinese_variant("简体软件", "traditional chinese") == "簡體軟體"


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


def test_moss_parser_drops_multilingual_event_loops_and_detects_loops() -> None:
    music_loop = "".join(
        f"[{111.98 + i * 0.06:.2f}][音楽][{112.04 + i * 0.06:.2f}]"
        for i in range(12)
    ) + "[112.7"
    assert parse_moss_transcript(music_loop, duration_s=180.0) == []
    assert has_moss_structural_markers(music_loop) is True
    assert detect_moss_repetition_loop(music_loop) is True

    laugh_tail = "[0.38][S01]おばあちゃん[1.22]" + "".join(
        f"[{1.54 + i * 0.84:.2f}][笑い][{2.38 + i * 0.84:.2f}]"
        for i in range(10)
    )
    segs = parse_moss_transcript(laugh_tail, duration_s=174.7)
    assert len(segs) == 1
    assert segs[0] == {"start": 0.38, "end": 1.22, "speaker": "S01", "text": "おばあちゃん"}
    assert detect_moss_repetition_loop(laugh_tail) is True

    thai_events = "[0.40][S01]こんにちは[1.16][1.58][เสียงหัวเราะ][3.30][3.90][เสียงร้องไห้][7.18]"
    thai_segs = parse_moss_transcript(thai_events, duration_s=30.0)
    assert thai_segs == [{"start": 0.4, "end": 1.16, "speaker": "S01", "text": "こんにちは"}]

    # Inline timestamp with leading space must NOT be mistaken for an event header and drop text.
    spaced_inline_ts = "[0][S01]前半[1.22][ 2.00]後半[3.00]"
    assert parse_moss_transcript(spaced_inline_ts, duration_s=10.0) == [
        {"start": 0.0, "end": 3.0, "speaker": "S01", "text": "前半後半"}
    ]

    # Truncated trailing timestamp after a valid end timestamp must keep the valid end timestamp.
    trunc_tail = "[0.5][S01]台詞[1.22][1.5"
    assert parse_moss_transcript(trunc_tail, duration_s=10.0) == [
        {"start": 0.5, "end": 1.22, "speaker": "S01", "text": "台詞"}
    ]

    # Same-chunk foreign event tag appearing inline without a timestamp is cleaned, while
    # isolated unknown bracket text like `[OK]` is preserved verbatim.
    inline_same_chunk = (
        "[0.20][S01]はい[เสียงหัวเราะ]大丈夫[1.50]"
        "[2.00][เสียงหัวเราะ][3.00]"
        "[3.50][S02]はい[OK]大丈夫[5.00]"
    )
    assert parse_moss_transcript(inline_same_chunk, duration_s=10.0) == [
        {"start": 0.2, "end": 1.5, "speaker": "S01", "text": "はい大丈夫"},
        {"start": 3.5, "end": 5.0, "speaker": "S02", "text": "はい[OK]大丈夫"},
    ]

    # Legitimate repeated vocalizations with real gaps must NOT trip loop detection.
    healthy_moans = "".join(
        f"[{i * 2.0:.2f}][S01]ああ[{i * 2.0 + 0.4:.2f}]"
        for i in range(18)
    )
    assert detect_moss_repetition_loop(healthy_moans) is False

    # Pure token-ID cycle detector
    assert detect_token_cycle([10, 20, 30] * 40) is True
    assert detect_token_cycle(list(range(150))) is False


def test_worker_bisects_looping_chunk_and_blocks_structural_raw_fallback() -> None:
    from types import SimpleNamespace

    sr = 16000
    # 120s audio with a quiet window near 60s
    audio = np.full(sr * 120, 0.1, dtype=np.float32)
    audio[sr * 59 : sr * 61] = 0.0

    calls: list[float] = []

    class _FakeEngine:
        def transcribe(self, arr: np.ndarray, prompt: str, **_kw: object) -> SimpleNamespace:
            dur = len(arr) / float(sr)
            calls.append(round(dur, 1))
            if dur > 80.0:
                loop_txt = "".join(f"[{10 + i * 0.1:.2f}][音楽][{10.1 + i * 0.1:.2f}]" for i in range(10))
                return SimpleNamespace(
                    text=loop_txt,
                    truncated_at_cap=True,
                    loop_detected=True,
                    generated_tokens=200,
                )
            if len(calls) == 2:
                # Left half: only music events, no speech -> must stay empty (no raw fallback).
                return SimpleNamespace(
                    text="[12.00][音楽][15.00]",
                    truncated_at_cap=False,
                    loop_detected=False,
                    generated_tokens=20,
                )
            # Right half: recovered real dialogue!
            return SimpleNamespace(
                text="[5.00][S01]ここは秘密の場所だよ。[8.20]",
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=30,
            )

    res = transcribe_audio_with_bisect(
        _FakeEngine(),
        audio,
        duration_s=120.0,
        prompt="test",
        max_new_tokens=2640,
    )
    assert res["bisected"] is True
    assert len(calls) == 3
    assert len(res["segments"]) == 1
    seg = res["segments"][0]
    assert seg["text"] == "ここは秘密の場所だよ。"
    assert 63.0 <= seg["start"] <= 67.0
    assert 66.0 <= seg["end"] <= 71.0
    assert res["degraded_ranges"] == []
    assert res["used_enhanced_retry"] is False


def test_bisect_leaf_enhanced_retry_degraded_ranges_and_guardrails() -> None:
    from types import SimpleNamespace

    sr = 16000

    # 1. 44s audio bisects down to <=20s leaves (depth 2); empty looping leaf retries with enhanced penalty and recovers.
    audio_44 = np.full(sr * 44, 0.1, dtype=np.float32)
    seen_penalties: list[tuple[float, float, float]] = []

    class _RecoverOnEnhancedEngine:
        def transcribe(
            self,
            arr: np.ndarray,
            prompt: str,
            *,
            repetition_penalty: float = 1.10,
            recent_repeat_penalty: float = 0.60,
            **_kw: object,
        ) -> SimpleNamespace:
            dur = len(arr) / float(sr)
            seen_penalties.append((round(dur, 1), round(repetition_penalty, 2), round(recent_repeat_penalty, 2)))
            if repetition_penalty >= 1.25 and recent_repeat_penalty >= 1.0:
                return SimpleNamespace(
                    text="[1.00][S01]復調した台詞。[3.00]",
                    truncated_at_cap=False,
                    loop_detected=False,
                    generated_tokens=20,
                )
            loop_txt = "".join(f"[{i * 0.5:.2f}][音楽][{i * 0.5 + 0.4:.2f}]" for i in range(8))
            return SimpleNamespace(
                text=loop_txt,
                truncated_at_cap=False,
                loop_detected=True,
                generated_tokens=80,
            )

    res_rec = transcribe_audio_with_bisect(
        _RecoverOnEnhancedEngine(),
        audio_44,
        duration_s=44.0,
        prompt="test",
        max_new_tokens=968,
    )
    assert res_rec["bisected"] is True
    assert res_rec["used_enhanced_retry"] is True
    assert res_rec["degraded_ranges"] == []
    assert res_rec["loop_detected"] is False
    assert len(res_rec["segments"]) >= 2
    assert any(rep >= 1.25 and rec >= 1.0 for _dur, rep, rec in seen_penalties)

    # 2. Non-empty looping leaf keeps existing segments without running enhanced retry.
    audio_15 = np.full(sr * 15, 0.1, dtype=np.float32)
    non_empty_calls = 0

    class _NonEmptyLoopEngine:
        def transcribe(self, arr: np.ndarray, prompt: str, **_kw: object) -> SimpleNamespace:
            nonlocal non_empty_calls
            non_empty_calls += 1
            return SimpleNamespace(
                text="[1.00][S01]残すべき台詞。[3.00]" + "".join(f"[{4 + i * 0.2:.2f}][音楽]" for i in range(8)),
                truncated_at_cap=False,
                loop_detected=True,
                generated_tokens=90,
            )

    res_keep = transcribe_audio_with_bisect(
        _NonEmptyLoopEngine(),
        audio_15,
        duration_s=15.0,
        prompt="test",
        max_new_tokens=330,
    )
    assert non_empty_calls == 1
    assert len(res_keep["segments"]) == 1 and res_keep["segments"][0]["text"] == "残すべき台詞。"
    assert res_keep["used_enhanced_retry"] is False
    assert res_keep["degraded_ranges"] == [
        {"start": 0.0, "end": 15.0, "reason": "loop_detected", "empty": False}
    ]

    # 3. User-configured penalties >= enhanced values skip redundant leaf retry; pure truncated_at_cap skips too.
    high_pen_calls = 0

    class _AlwaysLoopEmptyEngine:
        def transcribe(self, arr: np.ndarray, prompt: str, **_kw: object) -> SimpleNamespace:
            nonlocal high_pen_calls
            high_pen_calls += 1
            return SimpleNamespace(text="", truncated_at_cap=False, loop_detected=True, generated_tokens=50)

    res_high = transcribe_audio_with_bisect(
        _AlwaysLoopEmptyEngine(),
        audio_15,
        duration_s=15.0,
        prompt="test",
        max_new_tokens=330,
        repetition_penalty=1.30,
        recent_repeat_penalty=1.10,
    )
    assert high_pen_calls == 1
    assert res_high["used_enhanced_retry"] is False
    assert res_high["degraded_ranges"] == [
        {"start": 0.0, "end": 15.0, "reason": "loop_detected", "empty": True}
    ]

    trunc_calls = 0

    class _PureTruncEngine:
        def transcribe(self, arr: np.ndarray, prompt: str, **_kw: object) -> SimpleNamespace:
            nonlocal trunc_calls
            trunc_calls += 1
            return SimpleNamespace(text="", truncated_at_cap=True, loop_detected=False, generated_tokens=330)

    res_trunc = transcribe_audio_with_bisect(
        _PureTruncEngine(),
        audio_15,
        duration_s=15.0,
        prompt="test",
        max_new_tokens=330,
    )
    assert trunc_calls == 1
    assert res_trunc["used_enhanced_retry"] is False
    assert res_trunc["degraded_ranges"] == [
        {"start": 0.0, "end": 15.0, "reason": "truncated_at_cap", "empty": True}
    ]

    # 4. Multi-level bisection (180s -> 90 -> 45 -> ~22.5s): rightmost leaf degrades -> accurate global timestamps.
    audio_180 = np.full(sr * 180, 0.1, dtype=np.float32)
    # Mark rightmost ~15s with high amplitude so fake engine identifies only the rightmost branch.
    audio_180[sr * 165 :] = 0.9

    class _RightmostLeafBadEngine:
        def transcribe(self, arr: np.ndarray, prompt: str, **_kw: object) -> SimpleNamespace:
            has_bad = bool(np.max(arr) > 0.5)
            if has_bad:
                return SimpleNamespace(text="", truncated_at_cap=False, loop_detected=True, generated_tokens=60)
            return SimpleNamespace(
                text="[1.00][S01]正常区間。[2.50]",
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=15,
            )

    res_180 = transcribe_audio_with_bisect(
        _RightmostLeafBadEngine(),
        audio_180,
        duration_s=180.0,
        prompt="test",
        max_new_tokens=3960,
    )
    assert res_180["bisected"] is True
    assert len(res_180["segments"]) >= 3
    assert len(res_180["degraded_ranges"]) == 1
    deg = res_180["degraded_ranges"][0]
    assert deg["empty"] is True and deg["reason"] == "loop_detected"
    assert 150.0 <= deg["start"] <= 170.0
    assert abs(deg["end"] - 180.0) <= 0.1


def test_planner_handles_unmatched_brackets_stray_markers_and_extreme_runs() -> None:
    # 1. Unmatched opening bracket must not block sentence splitting.
    cues = plan_source_cues(
        [{"start": 0.0, "end": 6.0, "speaker": "S01", "text": "「今日はいい天気だね。明日も晴れるといいな。"}]
    )
    assert len(cues) == 2

    # 2. Stray MOSS event markers are stripped rather than turned into subtitle cues.
    noisy = plan_source_cues(
        [{"start": 0.0, "end": 180.0, "speaker": "", "text": "[111.98][音楽][112.07][112.07][音楽][112.15]"}]
    )
    assert noisy == []
    spaced_ts_cue = plan_source_cues(
        [{"start": 0.0, "end": 4.0, "speaker": "S01", "text": "前半[1.22][ 2.00]後半"}]
    )
    assert len(spaced_ts_cue) == 1 and spaced_ts_cue[0]["text"] == "前半後半"

    # 3. Normal 38-char sentence without commas stays intact, while an extreme 360-char run is bounded.
    normal_38 = "さあ、お前たちが何の目的でここにやってきたのかゆっくり話を聞こうじゃないの?"
    cues_norm = plan_source_cues([{"start": 0.0, "end": 4.0, "speaker": "S01", "text": normal_38}])
    assert len(cues_norm) == 1 and cues_norm[0]["text"] == normal_38

    extreme = "あ" * 360
    cues_ext = plan_source_cues([{"start": 0.0, "end": 30.0, "speaker": "S01", "text": extreme}])
    assert len(cues_ext) >= 3
    assert all(len(c["text"]) <= 128 for c in cues_ext)
    assert "".join(c["text"] for c in cues_ext) == extreme


def test_local_energy_valley_cutting_prefers_late_deep_dip_and_marks_flat_hard_cut(
    tmp_path: Path,
) -> None:
    # 1. Synthetic RMS envelope (50 fps, 240s) with continuous loud BGM (0.20) so global
    #    pause_runs is empty, plus two 0.8s local valleys inside [150s, 180s]:
    #    at 158s (0.06) and 172s (0.065, within 15% of deepest -> should pick the later 172s!).
    frame_s = 0.02
    n_frames = int(240.0 / frame_s)
    rms = np.full(n_frames, 0.20, dtype=np.float32)
    rms[int(157.6 / frame_s) : int(158.4 / frame_s)] = 0.060
    rms[int(171.6 / frame_s) : int(172.4 / frame_s)] = 0.065

    planned = plan_chunk_cuts_detailed([], 240.0, max_s=180.0, min_s=30.0, rms=rms, frame_s=frame_s)
    assert len(planned) == 2
    assert planned[0].cut_kind == "valley"
    assert 171.5 <= planned[0].end_s <= 172.5
    assert planned[1].cut_kind == "end"

    # 2. Completely flat RMS envelope -> keeps 180.0s hard cut and labels it `hard`.
    flat_rms = np.full(n_frames, 0.20, dtype=np.float32)
    flat_planned = plan_chunk_cuts_detailed(
        [], 240.0, max_s=180.0, min_s=30.0, rms=flat_rms, frame_s=frame_s
    )
    assert len(flat_planned) == 2
    assert flat_planned[0].cut_kind == "hard"
    assert flat_planned[0].end_s == pytest.approx(180.0)

    # 3. `slice_seam_window_wav` stitches tail of left WAV + head of right WAV accurately.
    sr = 16000
    w_left = tmp_path / "l.wav"
    w_right = tmp_path / "r.wav"
    w_seam = tmp_path / "seam.wav"
    for p, sec in ((w_left, 10), (w_right, 10)):
        with wave.open(str(p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(np.zeros(sr * sec, dtype=np.int16).tobytes())
    sliced = slice_seam_window_wav(w_left, w_right, w_seam, left_tail_s=4.0, right_head_s=4.0)
    assert sliced is not None
    assert sliced[0] == pytest.approx(4.0) and sliced[1] == pytest.approx(4.0)
    assert w_seam.is_file()


def test_reconcile_seam_segments_repairs_sliced_speech_and_guards_ambiguous_cases() -> None:
    cut = 180.0
    win_lo, win_hi = 172.0, 188.0

    # 1. Real single-side drop + corrupted right fragment (matches observed 12->13 seam).
    left1 = [{"start": 170.0, "end": 172.0, "speaker": "S01", "text": "前の台詞"}]
    right1 = [
        {"start": 180.12, "end": 181.00, "speaker": "S01", "text": "他もできないですよ"},
        {"start": 182.26, "end": 183.04, "speaker": "S01", "text": "次の台詞"},
    ]
    assert has_boundary_speech(left1, right1, cut_s=cut) is True
    seam1 = [
        {"start": 178.34, "end": 181.08, "speaker": "S01", "text": "もう我慢できないですよ"},
        {"start": 182.26, "end": 183.04, "speaker": "S01", "text": "次の台詞"},
    ]
    nl, nr, ok = reconcile_seam_segments(
        left1, right1, seam1, cut_s=cut, window_start_s=win_lo, window_end_s=win_hi
    )
    assert ok is True
    assert [s["text"] for s in nl] == ["前の台詞", "もう我慢できないですよ"]
    assert [s["text"] for s in nr] == ["次の台詞"]

    # 2. Classic two-sided split ("ちょっと待っ" + "てください") -> merged into one complete cue.
    left2 = [{"start": 178.8, "end": 180.0, "speaker": "S01", "text": "ちょっと待っ"}]
    right2 = [{"start": 180.0, "end": 181.1, "speaker": "S02", "text": "てください"}]
    seam2 = [{"start": 178.7, "end": 181.2, "speaker": "S01", "text": "ちょっと待ってください"}]
    nl2, nr2, ok2 = reconcile_seam_segments(
        left2, right2, seam2, cut_s=cut, window_start_s=win_lo, window_end_s=win_hi
    )
    assert ok2 is True
    assert [s["text"] for s in nl2] == ["ちょっと待ってください"]
    assert nr2 == []

    # 3. Simultaneous multi-speaker crosstalk across cut -> conservative abort.
    seam_multi = [
        {"start": 179.0, "end": 181.0, "speaker": "S01", "text": "待って"},
        {"start": 179.2, "end": 180.8, "speaker": "S02", "text": "だめ"},
    ]
    nl3, nr3, ok3 = reconcile_seam_segments(
        left2, right2, seam_multi, cut_s=cut, window_start_s=win_lo, window_end_s=win_hi
    )
    assert ok3 is False and nl3 == left2 and nr3 == right2

    # 4. Duplicate short utterances on the same side ("はい" x 2) -> conservative abort.
    right_dup = [
        {"start": 180.05, "end": 180.4, "speaker": "S01", "text": "はい"},
        {"start": 180.5, "end": 180.9, "speaker": "S01", "text": "はい"},
    ]
    seam_dup = [{"start": 179.5, "end": 181.0, "speaker": "S01", "text": "はいはい"}]
    _, _, ok4 = reconcile_seam_segments(
        [], right_dup, seam_dup, cut_s=cut, window_start_s=win_lo, window_end_s=win_hi
    )
    assert ok4 is False

    # 5. Two intact sentences clearly separated across cut -> Guard 4 prevents merging.
    left_sep = [{"start": 177.5, "end": 179.2, "speaker": "S01", "text": "前の文"}]
    right_sep = [{"start": 180.8, "end": 182.0, "speaker": "S01", "text": "次の文"}]
    seam_merged = [{"start": 177.5, "end": 182.0, "speaker": "S01", "text": "前の文 次の文"}]
    _, _, ok5 = reconcile_seam_segments(
        left_sep, right_sep, seam_merged, cut_s=cut, window_start_s=win_lo, window_end_s=win_hi
    )
    assert ok5 is False


def test_load_wav_16k_float32_stdlib_mono_stereo_and_resample(tmp_path: Path) -> None:
    from core.media import load_wav_16k_float32

    # 1. 16 kHz mono PCM16
    mono_p = tmp_path / "mono16k.wav"
    mono_samples = np.array([0, 16384, -16384, 32767, -32768], dtype="<i2")
    with wave.open(str(mono_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(mono_samples.tobytes())
    arr = load_wav_16k_float32(mono_p)
    assert arr.dtype == np.float32 and arr.shape == (5,)
    assert arr[1] == pytest.approx(0.5, abs=1e-4)
    assert arr[2] == pytest.approx(-0.5, abs=1e-4)
    assert arr[4] == pytest.approx(-1.0, abs=1e-4)

    # 2. 16 kHz stereo PCM16 downmix
    stereo_p = tmp_path / "stereo16k.wav"
    stereo_samples = np.array([16384, 0, -16384, 16384], dtype="<i2")
    with wave.open(str(stereo_p), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(stereo_samples.tobytes())
    arr_st = load_wav_16k_float32(stereo_p)
    assert arr_st.shape == (2,)
    assert arr_st[0] == pytest.approx(0.25, abs=1e-4)
    assert arr_st[1] == pytest.approx(0.0, abs=1e-4)

    # 3. 8 kHz mono resample fallback to 16 kHz
    r8_p = tmp_path / "mono8k.wav"
    t = np.linspace(0.0, 0.5, 4000, endpoint=False)
    sig = (np.sin(2.0 * math.pi * 440.0 * t) * 16000.0).astype("<i2")
    with wave.open(str(r8_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(sig.tobytes())
    arr_rs = load_wav_16k_float32(r8_p)
    assert arr_rs.dtype == np.float32 and arr_rs.shape == (8000,)
    assert float(np.max(np.abs(arr_rs))) <= 1.0

    # 4. Empty WAV
    empty_p = tmp_path / "empty.wav"
    with wave.open(str(empty_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"")
    assert load_wav_16k_float32(empty_p).shape == (0,)


def test_vocalisation_classifier_allowlist_and_exclusions() -> None:
    from subtitles.vocalisation import classify_vocalisation_text

    # Explicit moan core (single, elongated, wave-dash, glottal, reduplicated, compound, exclamatory)
    for txt in (
        "あ", "あー", "あぁ～", "あぁっ!", "アァッ", "うぅ", "んっ",
        "は", "はぁ", "は〜", "は～", "はっ", "ふ", "ふぅ", "ふっ", "ひぃっ",
        "あん", "あーん", "あ〜ん", "あ~ん", "アーン", "あっあー", "はぁはぁ", "ふぅふぅ", "おほっ",
    ):
        label, count = classify_vocalisation_text(txt)
        assert label == "moan_core" and count == 1, f"{txt!r} -> {(label, count)}"

    assert classify_vocalisation_text("あー、あー、あー。") == ("moan_core", 3)
    assert classify_vocalisation_text("あ.あ.あ") == ("moan_core", 3)
    assert classify_vocalisation_text("あ、うん") == ("moan_core", 2)

    # Run-only soft exclamations / gasps (`お`, `や`, single bare `い`)
    for txt in ("お", "おー", "おお", "おっ", "や", "やっ!", "やぁ", "やー", "い", "イ", "ひょっ"):
        assert classify_vocalisation_text(txt) == ("moan_o", 1)

    # Backchannels / nasal humming (`うん`, `おん`, `え`)
    for txt in ("うん", "うん。", "おん", "うぅん"):
        assert classify_vocalisation_text(txt) == ("un", 1)
    assert classify_vocalisation_text("うん、うん") == ("un", 2)
    for txt in ("え", "えー", "えぇ"):
        assert classify_vocalisation_text(txt) == ("e", 1)

    # Questions must ALWAYS be preserved.
    for txt in ("え?", "え？", "うん?", "ん？", "あ?", "は？", "ふ？", "や？", "い？", "いい?"):
        assert classify_vocalisation_text(txt)[0] == "question"

    # Real dialogue words, hesitation `うーん`, climax stem `イッ/いっ`, laughter, and cross-vowel `あう` must stay "other".
    for txt in (
        "はい",
        "いい",
        "いー",
        "あーいい",
        "あ、はい",
        "おい",
        "おう",
        "へー",
        "うーん",
        "ううん",
        "ウウン",
        "やあ",
        "ヤア",
        "う〜ん",
        "う～ん",
        "う~ん",
        "ウ~ン",
        "おーん",
        "お〜ん",
        "お~ん",
        "いや",
        "やだ",
        "やめて",
        "やばい",
        "いえいえ",
        "イエーイ!",
        "イッ",
        "いっ",
        "あう",
        "ひ",
        "はは",
        "ははは",
        "ふふ",
        "あはは",
        "えへへ",
        "うふふ",
        "気持ちいい",
        "あー、気持ちいい",
        "あ" * 30,
    ):
        assert classify_vocalisation_text(txt)[0] == "other", f"Unexpected match for {txt!r}"


def test_plan_source_cues_vocalisation_filter_default_off_and_runs_dense_rules() -> None:
    # Default MUST remain OFF so raw transcripts stay untouched.
    moan_chain = [
        {"start": 10.0, "end": 10.2, "speaker": "S01", "text": "あー"},
        {"start": 11.5, "end": 11.7, "speaker": "S02", "text": "うん"},
        {"start": 13.0, "end": 13.2, "speaker": "S01", "text": "おん"},
        {"start": 14.5, "end": 14.7, "speaker": "S02", "text": "あぁ"},
    ]
    raw_default = plan_source_cues(moan_chain)
    assert len(raw_default) == 4
    assert plan_source_cues(moan_chain, filter_vocalisations=True) == []

    # Gap > 8.0s breaks a run so isolated utterances stay intact in sparse dialogue.
    sparse_dialogue = [
        {"start": 0.0, "end": 1.0, "speaker": "S01", "text": "これどう思う?"},
        {"start": 1.5, "end": 1.8, "speaker": "S02", "text": "あー"},
        {"start": 20.0, "end": 20.3, "speaker": "S02", "text": "おー"},
        {"start": 40.0, "end": 40.3, "speaker": "S02", "text": "あー"},
    ]
    kept_sparse = plan_source_cues(sparse_dialogue, filter_vocalisations=True)
    assert [c["text"] for c in kept_sparse] == ["これどう思う?", "あー", "おー", "あー"]

    # Question-answer guard: `うん` within <=3.5s after `？` is preserved even right before a moan chain.
    qa_before_moans = [
        {"start": 0.0, "end": 1.2, "speaker": "S02", "text": "いいですか?"},
        {"start": 1.8, "end": 2.0, "speaker": "S01", "text": "うん"},
        {"start": 3.0, "end": 3.2, "speaker": "S01", "text": "あぁ"},
        {"start": 4.2, "end": 4.4, "speaker": "S01", "text": "うん"},
        {"start": 5.5, "end": 5.7, "speaker": "S01", "text": "あぁ"},
    ]
    qa_out = plan_source_cues(qa_before_moans, filter_vocalisations=True)
    assert [c["text"] for c in qa_out] == ["いいですか?", "うん"]

    # Pure `うん`/`え` runs require >=4 AND same speaker.
    pure_un_3 = [
        {"start": i * 1.5, "end": i * 1.5 + 0.2, "speaker": "S01", "text": "うん"}
        for i in range(3)
    ]
    assert len(plan_source_cues(pure_un_3, filter_vocalisations=True)) == 3

    pure_un_4_diff_spk = [
        {"start": i * 1.5, "end": i * 1.5 + 0.2, "speaker": f"S0{(i % 2) + 1}", "text": "うん"}
        for i in range(4)
    ]
    assert len(plan_source_cues(pure_un_4_diff_spk, filter_vocalisations=True)) == 4

    pure_un_4_same = [
        {"start": i * 1.5, "end": i * 1.5 + 0.2, "speaker": "S01", "text": "おん"}
        for i in range(4)
    ]
    assert plan_source_cues(pure_un_4_same, filter_vocalisations=True) == []

    pure_e_4_same = [
        {"start": i * 1.5, "end": i * 1.5 + 0.2, "speaker": "S01", "text": "え"}
        for i in range(4)
    ]
    assert plan_source_cues(pure_e_4_same, filter_vocalisations=True) == []

    # Single-cue >=3 repeated tokens (including ASCII-dot separated) and 2-cue >=4 tokens drop; isolated 2-token stays.
    assert plan_source_cues(
        [{"start": 1.0, "end": 2.5, "speaker": "S01", "text": "あー、あー、あー。"}],
        filter_vocalisations=True,
    ) == []
    assert plan_source_cues(
        [{"start": 1.0, "end": 2.5, "speaker": "S01", "text": "あ.あ.あ"}],
        filter_vocalisations=True,
    ) == []
    assert plan_source_cues(
        [
            {"start": 1.0, "end": 2.0, "speaker": "S01", "text": "あー、あー"},
            {"start": 3.0, "end": 4.0, "speaker": "S01", "text": "あー、あー"},
        ],
        filter_vocalisations=True,
    ) == []
    assert len(
        plan_source_cues(
            [{"start": 1.0, "end": 1.8, "speaker": "S01", "text": "あ、うん"}],
            filter_vocalisations=True,
        )
    ) == 1

    # High-density ±30s window drops isolated `moan_core` near a dropped run,
    # while keeping isolated `おー`, laughter, climax `イッ`, and real lines.
    dense_scene = [
        {"start": 100.0, "end": 100.2, "speaker": "S01", "text": "あー"},
        {"start": 101.0, "end": 101.2, "speaker": "S01", "text": "あー"},
        {"start": 102.0, "end": 102.2, "speaker": "S01", "text": "あー"},
        {"start": 106.0, "end": 107.0, "speaker": "S01", "text": "気持ちいい"},
        {"start": 107.1, "end": 107.3, "speaker": "S01", "text": "あ"},      # isolated moan_core -> dropped!
        {"start": 108.5, "end": 109.2, "speaker": "S02", "text": "おー"},    # isolated moan_o -> kept!
        {"start": 109.5, "end": 109.9, "speaker": "S01", "text": "やめろ"},  # dialogue breaks run
        {"start": 110.1, "end": 110.3, "speaker": "S01", "text": "は"},      # isolated bare は in dense scene -> dropped!
        {"start": 110.5, "end": 110.9, "speaker": "S01", "text": "やっ!"},   # isolated moan_o protest -> kept!
        {"start": 111.2, "end": 111.6, "speaker": "S01", "text": "イッ"},    # climax stem -> kept!
        {"start": 112.0, "end": 112.5, "speaker": "S01", "text": "ふふ"},    # laugh -> kept!
    ]
    dense_out = plan_source_cues(dense_scene, filter_vocalisations=True, linger_s=0.35)
    assert [c["text"] for c in dense_out] == ["気持ちいい", "おー", "やめろ", "やっ!", "イッ", "ふふ"]
    # Because filtering runs BEFORE linger clamping, "気持ちいい" keeps its full +0.35s linger
    # instead of being truncated by the removed 107.1s "あ".
    assert dense_out[0]["end"] == pytest.approx(107.35, abs=0.01)

    # Bare `は` panting runs, `あーん` chains, and `や`/`い`/`ひょっ` multi-cue runs drop,
    # while isolated sparse uses and real words (`ううん`, `やあ`, `ひょっとして`) survive.
    for chain_texts in (
        ["は", "は", "は", "は", "は"],
        ["あーん", "あーん", "あー", "あーん"],
        ["や", "や", "や"],
        ["はぁ", "い", "い", "あ"],
        ["あー", "ひょっ", "うん", "は"],
    ):
        chain = [
            {"start": 200.0 + i * 1.2, "end": 200.5 + i * 1.2, "speaker": "S01", "text": t}
            for i, t in enumerate(chain_texts)
        ]
        assert plan_source_cues(chain, filter_vocalisations=True) == []

    sparse_new_tokens = [
        {"start": 0.0, "end": 1.0, "speaker": "S01", "text": "どうぞ"},
        {"start": 1.4, "end": 1.8, "speaker": "S02", "text": "ア〜ン"},
        {"start": 20.0, "end": 20.5, "speaker": "S01", "text": "やあ"},
        {"start": 40.0, "end": 40.4, "speaker": "S02", "text": "は"},
        {"start": 60.0, "end": 60.4, "speaker": "S01", "text": "ひょっ"},
        {"start": 61.0, "end": 61.4, "speaker": "S01", "text": "ううん"},
        {"start": 61.6, "end": 61.9, "speaker": "S01", "text": "う~ん"},
        {"start": 62.0, "end": 62.6, "speaker": "S01", "text": "ひょっとして"},
    ]
    # Normalization is matching-only: surviving cues retain their original Japanese text verbatim.
    assert [c["text"] for c in plan_source_cues(sparse_new_tokens, filter_vocalisations=True)] == [
        "どうぞ",
        "ア〜ン",
        "やあ",
        "は",
        "ひょっ",
        "ううん",
        "う~ん",
        "ひょっとして",
    ]

    # Sentence-split clause fragments and non-monotonic overlaps are handled safely.
    from subtitles.vocalisation import filter_vocalisation_cues

    non_mono = [
        {"start": 50.0, "end": 50.2, "speaker": "S01", "text": "あー", "continues_from_previous": True, "continues_into_next": False},
        {"start": 52.0, "end": 52.2, "speaker": "S01", "text": "あー"},
        {"start": 51.0, "end": 51.2, "speaker": "S01", "text": "あー"},
        {"start": 53.0, "end": 53.2, "speaker": "S01", "text": "あー"},
    ]
    nm_out = filter_vocalisation_cues(non_mono)
    assert len(nm_out) == 1 and nm_out[0]["continues_from_previous"] is True

    # Out-of-order overlapping split cues far apart (>8s) must NOT merge via negative gap.
    far_non_mono = [
        {"start": 0.0, "end": 1.0, "speaker": "S01", "text": "長い前置き。"},
        {"start": 21.8, "end": 22.0, "speaker": "S01", "text": "あ。"},
        {"start": 2.0, "end": 2.2, "speaker": "S02", "text": "うん"},
        {"start": 4.0, "end": 4.2, "speaker": "S02", "text": "え"},
    ]
    assert len(filter_vocalisation_cues(far_non_mono)) == 4

    # Unknown speakers ("" or "UNK") must NOT be treated as the same speaker.
    for unk_spk in ("", "UNK", "unk"):
        unk_un = [
            {"start": i * 1.5, "end": i * 1.5 + 0.2, "speaker": unk_spk, "text": "うん"}
            for i in range(4)
        ]
        assert len(plan_source_cues(unk_un, filter_vocalisations=True)) == 4

    # Question-answer guard survives a brief intervening sound within <=3.5s, and drops the rest.
    qa_interleaved = [
        {"start": 0.0, "end": 1.0, "speaker": "S02", "text": "いいですか？"},
        {"start": 1.5, "end": 1.7, "speaker": "S01", "text": "あ"},
        {"start": 2.4, "end": 2.6, "speaker": "S01", "text": "うん"},
        {"start": 3.5, "end": 3.7, "speaker": "S01", "text": "あ"},
        {"start": 4.5, "end": 4.7, "speaker": "S01", "text": "あ"},
        {"start": 5.5, "end": 5.7, "speaker": "S01", "text": "あ"},
    ]
    assert [c["text"] for c in plan_source_cues(qa_interleaved, filter_vocalisations=True)] == [
        "いいですか？",
        "うん",
    ]


def test_frame_ranged_chunk_specs_match_sliced_hashes_and_skip_disk_writes(tmp_path: Path) -> None:
    import hashlib
    from asr.chunking import plan_seam_window_spec
    from core.media import load_wav_16k_float32

    wav_file = tmp_path / "full.wav"
    sr = 16000
    t = np.linspace(0.0, 24.0, sr * 24, endpoint=False)
    pcm = (np.sin(2.0 * math.pi * 220.0 * t) * 12000).astype(np.int16)
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    spans = [(0.0, 12.0), (12.0, 24.0)]
    planned = plan_wav_chunk_specs(wav_file, spans, cut_kinds=["valley", "end"])
    assert len(planned) == 2

    # Write reference sliced WAVs inline to verify exact PCM hash & audio parity.
    ref_wavs: list[Path] = []
    for idx, (s, e) in enumerate(spans):
        ref_pcm = pcm[int(s * sr) : int(e * sr)]
        ref_p = tmp_path / f"ref_{idx}.wav"
        with wave.open(str(ref_p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(ref_pcm.tobytes())
        ref_wavs.append(ref_p)
        assert planned[idx].wav_path == wav_file
        assert planned[idx].pcm_sha256 == hashlib.sha256(ref_pcm.tobytes()).hexdigest()
        assert planned[idx].duration_s == pytest.approx(e - s)
        arr_from_range = load_wav_16k_float32(
            planned[idx].wav_path, start_frame=planned[idx].start_frame, end_frame=planned[idx].end_frame
        )
        arr_from_slice = load_wav_16k_float32(ref_p)
        np.testing.assert_allclose(arr_from_range, arr_from_slice, atol=1e-6)

    # Seam window on shared full WAV needs zero temporary disk WAV and matches sliced seam hash.
    seam_fallback = tmp_path / "never_written_seam.wav"
    seam_ref = tmp_path / "ref_seam.wav"
    seam_planned = plan_seam_window_spec(planned[0], planned[1], seam_fallback, left_tail_s=4.0, right_head_s=4.0)
    seam_sliced = slice_seam_window_wav(ref_wavs[0], ref_wavs[1], seam_ref, left_tail_s=4.0, right_head_s=4.0)
    assert seam_planned is not None and seam_sliced is not None
    assert seam_planned["ephemeral_wav"] is False
    assert not seam_fallback.exists()
    assert seam_planned["pcm_sha256"] == seam_sliced[2]
    seam_arr_range = load_wav_16k_float32(
        seam_planned["wav_path"],
        start_frame=seam_planned["start_frame"],
        end_frame=seam_planned["end_frame"],
    )
    seam_arr_ref = load_wav_16k_float32(seam_ref)
    np.testing.assert_allclose(seam_arr_range, seam_arr_ref, atol=1e-6)

    # BOM-less UTF-16 LE and BE SRT files decode cleanly without hitting UTF-8 NUL garbage.
    from subtitles.srt import load_srt_file

    srt_text = "1\n00:00:01,000 --> 00:00:02,500\nおはよう\n"
    for enc in ("utf-16-le", "utf-16-be"):
        p = tmp_path / f"nobom_{enc}.srt"
        p.write_bytes(srt_text.encode(enc))
        cues = load_srt_file(p)
        assert len(cues) == 1 and cues[0]["text"] == "おはよう"


def test_srt_parser_handles_bom_cp932_tags_and_rejects_empty(tmp_path: Path) -> None:
    from core.errors import AppError
    from subtitles.srt import load_srt_file, parse_srt_text

    sample = (
        "\ufeff1\r\n"
        "00:00:01,250 --> 00:00:03,500\r\n"
        "<i>おはようございます。</i>\r\n"
        "{\\an8}今日もよろしく。\r\n\r\n"
        "2\r\n"
        "00:01:02.000 --> 00:01:02.010\r\n"
        "短い台詞\r\n"
    )
    cues = parse_srt_text(sample)
    assert len(cues) == 2
    assert cues[0]["start"] == pytest.approx(1.25)
    assert cues[0]["end"] == pytest.approx(3.5)
    assert cues[0]["text"] == "おはようございます。\n今日もよろしく。"
    assert cues[1]["end"] >= cues[1]["start"] + 0.05

    cp932_srt = tmp_path / "sample-c.ja.srt"
    cp932_srt.write_bytes("1\n00:00:00,500 --> 00:00:02,000\nありがとう。\n".encode("cp932"))
    loaded = load_srt_file(cp932_srt)
    assert len(loaded) == 1 and loaded[0]["text"] == "ありがとう。"

    # Even-byte-length BOM-less CP932 file must NOT be mis-decoded as UTF-16 garbage.
    cp932_even = tmp_path / "sample-c-even.ja.srt"
    even_raw = "1\n00:00:00,500 --> 00:00:02,000\nありがとう!\n".encode("cp932")
    if len(even_raw) % 2 != 0:
        even_raw = "1\n00:00:00,500 --> 00:00:02,000\nありがとう!!\n".encode("cp932")
    assert len(even_raw) % 2 == 0
    cp932_even.write_bytes(even_raw)
    loaded_even = load_srt_file(cp932_even)
    assert len(loaded_even) == 1 and loaded_even[0]["text"].startswith("ありがとう")

    # UTF-16 with BOM still decodes cleanly.
    utf16_srt = tmp_path / "sample-u16.ja.srt"
    utf16_srt.write_bytes("1\n00:00:00,500 --> 00:00:02,000\nおはよう。\n".encode("utf-16"))
    assert load_srt_file(utf16_srt)[0]["text"] == "おはよう。"

    # Blank lines containing spaces or tabs must cleanly separate SRT blocks.
    ws_blank_srt = (
        "1\n00:00:00,500 --> 00:00:02,000\n最初。\n   \n"
        "2\n00:00:03,000 --> 00:00:05,000\n次。\n\t\n"
        "3\n00:00:06,000 --> 00:00:08,000\n最後。\n"
    )
    ws_cues = parse_srt_text(ws_blank_srt)
    assert [c["text"] for c in ws_cues] == ["最初。", "次。", "最後。"]

    # Fused block missing blank separator (second timestamp in body) or reversed timestamps fail loudly.
    fused = "1\n00:00:00,500 --> 00:00:02,000\n最初。\n2\n00:00:03,000 --> 00:00:05,000\n次。\n"
    with pytest.raises(AppError) as ei_fused:
        parse_srt_text(fused)
    assert ei_fused.value.code == "INVALID_SRT"

    reversed_ts = "1\n00:00:05,000 --> 00:00:02,000\n逆転。\n"
    with pytest.raises(AppError) as ei_rev:
        parse_srt_text(reversed_ts)
    assert ei_rev.value.code == "INVALID_SRT"

    # Malformed middle cue (single dash `->`) fails loudly instead of silently dropping cue 2,
    # while a harmless WEBVTT header block is still tolerated.
    broken_mid = (
        "1\n00:00:00,500 --> 00:00:02,000\n一行目。\n\n"
        "2\n00:00:03,000 -> 00:00:05,000\n壊れた行。\n\n"
        "3\n00:00:06,000 --> 00:00:08,000\n三行目。\n"
    )
    with pytest.raises(AppError) as ei_mid:
        parse_srt_text(broken_mid)
    assert ei_mid.value.code == "INVALID_SRT" and "2" in ei_mid.value.user_message

    vtt_header = "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\nこんにちは。\n"
    assert [c["text"] for c in parse_srt_text(vtt_header)] == ["こんにちは。"]

    bad_srt = tmp_path / "bad.srt"
    bad_srt.write_text("not an srt file", encoding="utf-8")
    with pytest.raises(AppError) as ei:
        load_srt_file(bad_srt)
    assert ei.value.code == "INVALID_SRT"


def test_strip_subtitle_punctuation_and_bilingual_archive_preservation() -> None:
    from subtitles.ja_style import format_ja_cue, strip_subtitle_punctuation
    from subtitles.srt import build_srt_and_bilingual_records
    from subtitles.zh_style import format_target_cue

    # Chinese punctuation, ellipsis, long dashes (--- / ——), brackets/quotes replaced with single spaces.
    assert strip_subtitle_punctuation("——等等---不要啊？！「真的吗…」") == "等等 不要啊 真的吗"
    # Preserve decimals, timestamps, percentages, and English contractions.
    assert strip_subtitle_punctuation("大约 3.5 小时，10:30 开始，完成 50%。") == "大约 3.5 小时 10:30 开始 完成 50%"
    assert strip_subtitle_punctuation("Don't stop, please! --- Really?") == "Don't stop please Really"
    # Preserve Japanese single chōonpu `ー` after kana while stripping repeated/standalone `ーーー`.
    assert strip_subtitle_punctuation("「先輩、ラーメン食べる？ーーー」") == "先輩 ラーメン食べる"
    # Preserve 2-speaker newline while stripping leading dashes.
    assert format_ja_cue("— 行こう！\n— 待って！", strip_punctuation=True) == "行こう\n待って"
    assert format_target_cue("— 走吧！\n— 等等！", target_lang="简体中文", strip_punctuation=True) == "走吧\n等等"
    assert format_target_cue("Hello, world! --- Don't go.", target_lang="English", strip_punctuation=True) == "Hello world Don't go"

    cues = [
        {"id": 0, "start": 0.5, "end": 2.0, "speaker": "S01", "text": "「先輩、ラーメン食べる？」"},
        {"id": 1, "start": 2.5, "end": 3.5, "speaker": "S01", "text": "……"},
    ]
    translations = ["——学长，吃拉面吗？---", "……"]
    srt_off, _ = build_srt_and_bilingual_records(cues, translations, mode="bilingual", strip_punctuation=False)
    assert "？" in srt_off and "---" in srt_off

    srt_on, recs_on = build_srt_and_bilingual_records(cues, translations, mode="bilingual", strip_punctuation=True)
    assert "先輩 ラーメン食べる" in srt_on
    assert "学长 吃拉面吗" in srt_on
    assert "---" not in srt_on and "？" not in srt_on and "……" not in srt_on
    # Pure-punctuation cue is cleanly skipped from SRT, while raw archive text stays intact.
    assert recs_on[0]["ja"] == "「先輩、ラーメン食べる？」"
    assert recs_on[0]["translation"] == "——学长，吃拉面吗？---"
    assert recs_on[0]["exported"] is True
    assert recs_on[1]["exported"] is False


def test_sparse_slot_sampler_matches_dense_reference_bit_for_bit() -> None:
    from asr.moss_ggml_engine import SparseSlotSampler

    rng = np.random.default_rng(42)
    n_vocab = 2048
    exempt = np.zeros(n_vocab, dtype=bool)
    exempt[[0, 1, 2, 10, 11, 12]] = True
    prompt_seen = [3, 5, 10, 42, 100, 999]
    rep_pen = 1.10
    win = 12
    min_cnt = 3
    rec_pen = 0.60

    sampler = SparseSlotSampler(
        prompt_seen,
        exempt,
        rep_pen=rep_pen,
        win=win,
        min_cnt=min_cnt,
        rec_pen=rec_pen,
    )

    seen_mask = np.zeros(n_vocab, dtype=bool)
    seen_mask[prompt_seen] = True
    generated: list[int] = []

    for step in range(80):
        # Mix positive and negative logits, with clustered high-probability tokens to trigger repeat penalties & eviction.
        raw = rng.normal(loc=0.0, scale=2.0, size=n_vocab).astype(np.float32)
        for hot in (10, 11, 20, 21, 22, 42):
            raw[hot] += np.float32(3.5 + (step % 3) * 0.25)

        ref = raw.copy()
        seen_vals = ref[seen_mask]
        ref[seen_mask] = np.where(seen_vals < 0.0, seen_vals * rep_pen, seen_vals / rep_pen)
        if len(generated) >= min_cnt:
            tail = generated[-win:]
            counts = np.bincount(tail, minlength=n_vocab)
            excess = counts - (min_cnt - 1)
            penalized = (excess > 0) & (~exempt)
            if np.any(penalized):
                ref[penalized] -= excess[penalized].astype(np.float32) * rec_pen
        ref_tok = int(np.argmax(ref))

        sparse_tok = sampler.sample_next(raw)
        assert sparse_tok == ref_tok, f"Mismatch at step {step}: {sparse_tok} != {ref_tok}"
        sampler.record(sparse_tok)
        generated.append(sparse_tok)
        seen_mask[sparse_tok] = True


def test_plan_asr_concurrency_and_settings_bounds(tmp_path: Path) -> None:
    from asr.moss_ggml_engine import compute_moss_pool_ctx, plan_asr_concurrency
    from core.gpu import GpuDeviceInfo

    ws = WorkspacePaths(tmp_path / "asr_par_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()
    assert snap.get("ASR_PARALLEL") == "auto"
    assert snap.with_overrides(ASR_PARALLEL=4).get("ASR_PARALLEL") == 4
    assert snap.with_overrides(ASR_PARALLEL=99).get("ASR_PARALLEL") == 8
    assert snap.with_overrides(ASR_PARALLEL=0).get("ASR_PARALLEL") == 1

    # Unknown/missing device stays conservative K=1.
    p_none = plan_asr_concurrency(None, "auto")
    assert (p_none.parallel, p_none.n_ctx, p_none.kv_unified, p_none.auto) == (1, 8192, False, True)

    # 8 GB CUDA (RTX 4060 Ti class) selects 4 slots / 24576 unified pool; drops cleanly when free VRAM is lower.
    gpu_8g_cuda = GpuDeviceInfo(0, "RTX 4060 Ti", total_mb=8188, free_mb=7250, used_mb=938, backend="cuda", vendor="nvidia")
    p_8g = plan_asr_concurrency(gpu_8g_cuda, "auto")
    assert (p_8g.parallel, p_8g.n_ctx, p_8g.kv_unified, p_8g.auto) == (4, 24576, True, True)

    gpu_8g_busy = GpuDeviceInfo(0, "RTX 4060 Ti", total_mb=8188, free_mb=5800, used_mb=2388, backend="cuda", vendor="nvidia")
    p_8g_busy = plan_asr_concurrency(gpu_8g_busy, "auto")
    assert p_8g_busy.parallel == 3 and p_8g_busy.n_ctx == 18432 and p_8g_busy.kv_unified is True

    # 8 GB Vulkan uses extra WDDM margin -> 3 slots; 16 GB Vulkan -> 6 slots; 24 GB+ -> 8 slots.
    gpu_8g_vk = GpuDeviceInfo(0, "RX 6600", total_mb=8192, free_mb=7200, used_mb=992, backend="vulkan", vendor="amd")
    assert plan_asr_concurrency(gpu_8g_vk, "auto").parallel == 3

    gpu_16g_vk = GpuDeviceInfo(0, "Arc A770", total_mb=16384, free_mb=15000, used_mb=1384, backend="vulkan", vendor="intel")
    p_16g = plan_asr_concurrency(gpu_16g_vk, "auto")
    assert (p_16g.parallel, p_16g.n_ctx, p_16g.kv_unified) == (6, 40960, True)

    gpu_24g = GpuDeviceInfo(0, "RTX 4090", total_mb=24576, free_mb=23000, used_mb=1576, backend="cuda", vendor="nvidia")
    p_24g = plan_asr_concurrency(gpu_24g, "auto")
    assert (p_24g.parallel, p_24g.n_ctx, p_24g.kv_unified) == (8, 53248, True)

    # Manual overrides honor exact slot count (1 disables unified KV; 6 enables unified KV).
    p_man1 = plan_asr_concurrency(gpu_24g, 1)
    assert (p_man1.parallel, p_man1.n_ctx, p_man1.kv_unified, p_man1.auto) == (1, 8192, False, False)
    p_man6 = plan_asr_concurrency(gpu_8g_cuda, 6)
    assert (p_man6.parallel, p_man6.n_ctx, p_man6.kv_unified, p_man6.auto) == (6, compute_moss_pool_ctx(6), True, False)


def test_moss_engine_batch_refill_admission_oversized_and_oom_fallback() -> None:
    from asr.moss_ggml_engine import MossBatchItem, MossDecodeOutput, MossGgmlEngine

    # Build a lightweight MossGgmlEngine instance without loading real DLLs.
    engine = MossGgmlEngine.__new__(MossGgmlEngine)
    engine.n_vocab = 32
    engine.n_embd = 4
    engine.n_batch = 64
    engine.max_n_ctx = 4096
    engine.base_n_seq_max = 2
    engine.base_kv_unified = True
    engine.base_n_ctx = 2048
    engine.n_seq_max = 2
    engine.kv_unified = True
    engine.n_ctx = 2048
    engine.ctx = ctypes.c_void_p(1)
    engine.batch_ext = ctypes.c_void_p(2)
    engine.model = ctypes.c_void_p(3)
    engine.vocab = ctypes.c_void_p(4)
    engine.digit_token_ids = {str(d): d + 1 for d in range(10)}
    engine.exempt_mask = np.zeros(engine.n_vocab, dtype=bool)
    engine.exempt_mask[0] = True  # EOG token = 0

    # 1. Verify OOM auto-fallback steps down K=4 -> 3 -> 2 while manual fails loudly.
    attempted_seqs: list[int] = []

    def _fake_init_ctx(n_ctx: int, *, n_seq_max: int = 1, kv_unified: bool = False) -> None:
        attempted_seqs.append(n_seq_max)
        if n_seq_max >= 3:
            raise RuntimeError(f"GPU out of memory (n_seq_max={n_seq_max})")
        engine.n_ctx = n_ctx
        engine.n_seq_max = n_seq_max
        engine.kv_unified = kv_unified

    engine._init_context = _fake_init_ctx  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="out of memory"):
        engine._init_context_with_fallback(24576, n_seq_max=4, kv_unified=True, auto_fallback=False)
    attempted_seqs.clear()
    engine._init_context_with_fallback(24576, n_seq_max=4, kv_unified=True, auto_fallback=True)
    assert attempted_seqs == [4, 3, 2]
    assert (engine.base_n_seq_max, engine.base_n_ctx, engine.base_kv_unified) == (2, 14336, True)

    # 2. Verify dynamic continuous batching, seq_rm isolation, admission control, EOG-on-tok0, and oversized deferral.
    engine.base_n_seq_max = 2
    engine.base_n_ctx = 2048
    engine.base_kv_unified = True
    engine.n_seq_max = 2
    engine.n_ctx = 2048
    engine.kv_unified = True

    # Scripted sequences per audio signature value (first sample encodes item_id).
    scripted_tokens: dict[int, list[int]] = {
        0: [11, 12, 13, 14, 0],  # 4 tokens + EOG (slow)
        1: [21, 0],              # 1 token + EOG (fast -> frees slot 1 early)
        2: [22, 23, 0],          # refills slot 1 while slot 0 is still active
        3: [0],                  # immediate EOG on token 0
        4: [24, 0],              # large item -> waits via dynamic admission or runs oversized serially
    }

    class _FakeEncoder:
        digit_embd = None

        def encode_audio(self, audio: np.ndarray, cancel_check: object = None) -> np.ndarray:
            tag = int(round(float(audio[0])))
            # Audio length 20 frames -> 20 embd rows (keeps prompt tiny).
            arr = np.full((20, 4), float(tag), dtype=np.float32)
            return arr

    seq_rm_calls: list[int] = []
    clear_calls: int = 0
    max_concurrent_active = 0
    # Track per-seq scripted stream
    slot_tag: dict[int, int] = {}
    slot_step: dict[int, int] = {}
    batch_entries: list[tuple[int, int]] = []
    batch_outputs: list[bool] = []
    logits_buffers: list[np.ndarray] = []

    class _FakeLlama:
        def llama_get_memory(self, _ctx: object) -> object:
            return ctypes.c_void_p(99)

        def llama_memory_clear(self, _mem: object, _data: bool) -> None:
            nonlocal clear_calls
            clear_calls += 1
            slot_tag.clear()
            slot_step.clear()

        def llama_memory_seq_rm(self, _mem: object, seq_id: int, _p0: int, _p1: int) -> bool:
            seq_rm_calls.append(int(seq_id))
            slot_tag.pop(int(seq_id), None)
            slot_step.pop(int(seq_id), None)
            return True

        def llama_batch_ext_clear(self, _b: object) -> None:
            batch_entries.clear()
            batch_outputs.clear()

        def llama_batch_ext_add_token(self, _b: object, seq_id: int, tok: int) -> int:
            idx = len(batch_entries)
            batch_entries.append((int(seq_id), int(tok)))
            batch_outputs.append(False)
            return idx

        def llama_batch_ext_add_embd(self, _b: object, seq_id: int, embd: object) -> int:
            idx = len(batch_entries)
            # Recover item tag from embedding row[0]
            tag = int(round(float(embd.data[0])))
            slot_tag[int(seq_id)] = tag
            slot_step[int(seq_id)] = 0
            batch_entries.append((int(seq_id), -1))
            batch_outputs.append(False)
            return idx

        def llama_batch_ext_set_pos(self, _b: object, _idx: int, _p: object) -> bool:
            return True

        def llama_batch_ext_set_output_logits(self, _b: object, idx: int, out: bool) -> bool:
            batch_outputs[int(idx)] = bool(out)
            return True

        def llama_process(self, _ctx: object, _ptype: int, _b: object) -> int:
            nonlocal max_concurrent_active
            distinct_seqs = {s for s, _ in batch_entries}
            if len(distinct_seqs) > max_concurrent_active:
                max_concurrent_active = len(distinct_seqs)
            logits_buffers.clear()
            for (seq_id, _tok), want_out in zip(batch_entries, batch_outputs):
                buf = np.full(engine.n_vocab, -10.0, dtype=np.float32)
                if want_out and seq_id in slot_tag:
                    tag = slot_tag[seq_id]
                    step = slot_step.get(seq_id, 0)
                    seq_list = scripted_tokens[tag]
                    next_t = seq_list[min(step, len(seq_list) - 1)]
                    slot_step[seq_id] = step + 1
                    buf[next_t] = 10.0
                logits_buffers.append(buf)
            return 0

        def llama_get_logits_ith(self, _ctx: object, ith: int) -> object:
            buf = logits_buffers[ith]
            return buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        def llama_vocab_is_eog(self, _vocab: object, tok: int) -> bool:
            return int(tok) == 0

    engine.encoder = _FakeEncoder()  # type: ignore[assignment]
    engine.l = _FakeLlama()  # type: ignore[assignment]
    engine.tokenize = lambda text, parse_special=True: [1, 2] if text else []  # type: ignore[method-assign]
    engine.detokenize = lambda toks, skip_special=True: ",".join(str(t) for t in toks)  # type: ignore[method-assign]

    serial_fallback_ids: list[int] = []

    def _fake_serial_transcribe(audio: np.ndarray, prompt: str, **_kw: object) -> MossDecodeOutput:
        tag = int(round(float(audio[0])))
        serial_fallback_ids.append(tag)
        return MossDecodeOutput(
            text=f"serial:{tag}",
            token_ids=[24],
            prompt_tokens=24,
            generated_tokens=1,
            truncated_at_cap=False,
            encode_s=0.01,
            prefill_s=0.01,
            decode_s=0.01,
            loop_detected=False,
        )

    engine.transcribe = _fake_serial_transcribe  # type: ignore[method-assign]

    done_order: list[int] = []
    items = [
        MossBatchItem(item_id=0, prompt="p", max_new_tokens=900, audio_16k=np.full(100, 0.0, dtype=np.float32)),
        MossBatchItem(item_id=1, prompt="p", max_new_tokens=900, audio_16k=np.full(100, 1.0, dtype=np.float32)),
        MossBatchItem(item_id=2, prompt="p", max_new_tokens=900, audio_16k=np.full(100, 2.0, dtype=np.float32)),
        MossBatchItem(item_id=3, prompt="p", max_new_tokens=900, audio_16k=np.full(100, 3.0, dtype=np.float32)),
        # Oversized item (max_new_tokens=2200 > pool 2048, <= max_n_ctx 4096) -> deferred to serial transcribe!
        MossBatchItem(item_id=4, prompt="p", max_new_tokens=2200, audio_16k=np.full(100, 4.0, dtype=np.float32)),
    ]

    out_map = engine.transcribe_batch(items, on_item_done=lambda iid, _o: done_order.append(iid))
    assert max_concurrent_active == 2
    assert clear_calls == 2  # Once at batch entry, once in finally (never mid-batch!).
    assert len(seq_rm_calls) >= 4
    # Item 1 (1 token) finishes before Item 0 (4 tokens); Item 4 runs serially at end.
    assert done_order.index(1) < done_order.index(0)
    assert done_order[-1] == 4
    assert serial_fallback_ids == [4]
    assert out_map[0].token_ids == [11, 12, 13, 14]
    assert out_map[1].token_ids == [21]
    assert out_map[2].token_ids == [22, 23]
    assert out_map[3].token_ids == []
    assert out_map[4].text == "serial:4"

    # 3. Verify dynamic KV admission holds back item B when active A + B > pool_usable (2048).
    max_concurrent_active = 0
    tight_items = [
        MossBatchItem(item_id=0, prompt="p", max_new_tokens=1400, audio_16k=np.full(100, 0.0, dtype=np.float32)),
        MossBatchItem(item_id=1, prompt="p", max_new_tokens=1400, audio_16k=np.full(100, 1.0, dtype=np.float32)),
    ]
    tight_out = engine.transcribe_batch(tight_items)
    assert max_concurrent_active == 1  # Admission prevented 1488 + 1488 > 2048 overflow!
    assert tight_out[0].token_ids == [11, 12, 13, 14]
    assert tight_out[1].token_ids == [21]


def test_worker_streaming_batch_bisect_fallback_cancel_and_stdio_protocol(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import io
    import json
    import threading
    from types import SimpleNamespace

    from asr import moss_ggml_engine as engine_mod
    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec
    from core.errors import FatalCudaError, JobCancelledError
    from core.gpu import GpuCoordinator, GpuDeviceInfo

    # 1. transcribe_audio_with_bisect with `initial_out` skips redundant root transcribe call.
    sr = 16000
    audio_60 = np.full(sr * 60, 0.1, dtype=np.float32)
    bisect_calls: list[float] = []

    class _InitialOutEngine:
        def transcribe(self, arr: np.ndarray, prompt: str, **_kw: object) -> SimpleNamespace:
            bisect_calls.append(round(len(arr) / float(sr), 1))
            return SimpleNamespace(
                text="[1.00][S01]恢复台词。[3.00]",
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=15,
            )

    initial_loop = SimpleNamespace(
        text="".join(f"[{i * 0.2:.2f}][音楽][{i * 0.2 + 0.1:.2f}]" for i in range(10)),
        truncated_at_cap=True,
        loop_detected=True,
        generated_tokens=200,
    )
    bis_res = transcribe_audio_with_bisect(
        _InitialOutEngine(),
        audio_60,
        duration_s=60.0,
        prompt="p",
        max_new_tokens=1320,
        initial_out=initial_loop,
    )
    assert bis_res["bisected"] is True
    assert len(bisect_calls) == 2  # Directly bisected left + right; root was NOT re-decoded!
    assert len(bis_res["segments"]) == 2

    # 2. AsrWorkerManager streaming batch: out-of-order chunks cache immediately, preserve timeline order,
    #    recover unfinished chunks serially after non-fatal batch interruption, and abort immediately on fatal CUDA.
    ws = WorkspacePaths(tmp_path / "batch_mgr_ws")
    ws.ensure_runtime_dirs()
    wav0, wav1, wav2 = tmp_path / "b0.wav", tmp_path / "b1.wav", tmp_path / "b2.wav"
    for p in (wav0, wav1, wav2):
        p.write_bytes(b"RIFF")
    pair = SimpleNamespace(model_path=wav0, mmproj_path=wav1, model_sha256="msha", mmproj_sha256="psha")
    gpu_8g = GpuDeviceInfo(0, "RTX 4060 Ti", total_mb=8188, free_mb=7250, used_mb=938, backend="cuda", vendor="nvidia")
    snap = SettingsManager(ws).current()

    chunks = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="bsha0"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="bsha1"),
        AudioChunkSpec(index=2, start_s=20.0, end_s=30.0, duration_s=10.0, wav_path=wav2, pcm_sha256="bsha2"),
    ]

    mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
    monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: gpu_8g)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(worker_mod, "ensure_asr_model_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)

    def _fake_load(*_a: object, **_kw: object) -> object:
        mgr._loaded_parallel = 4
        return object()

    monkeypatch.setattr(mgr, "_ensure_worker_loaded", _fake_load)

    # 2a. Out-of-order streaming + partial non-fatal interruption -> chunk 2 already cached, 0 & 1 recover serially.
    serial_recovered: list[str] = []
    stages: list[tuple[str, int, int]] = []

    def _fake_batch_partial(_proc: object, payload: dict[str, object], *, on_chunk_done: object, **_kw: object) -> dict[str, object]:
        assert payload["op"] == "transcribe_batch"
        # Chunk 2 finishes cleanly before transient batch timeout/error.
        on_chunk_done(
            {
                "event": "chunk_done",
                "ok": True,
                "item_id": 2,
                "segments": [{"start": 1.0, "end": 3.0, "text": "第三段", "speaker": "S01"}],
                "truncated_at_cap": False,
                "loop_detected": False,
                "degraded_ranges": [],
                "used_enhanced_retry": False,
            }
        )
        return {"event": "batch_error", "ok": False, "fatal_cuda": False, "error": "transient batch hiccup"}

    def _fake_serial_recover(_proc: object, payload: dict[str, object], **_kw: object) -> dict[str, object]:
        wp = str(payload["wav_path"])
        serial_recovered.append(Path(wp).name)
        txt = "第一段" if wp.endswith("b0.wav") else "第二段"
        return {"ok": True, "segments": [{"start": 1.0, "end": 3.0, "text": txt, "speaker": "S01"}]}

    monkeypatch.setattr(mgr, "_send_batch_command", _fake_batch_partial)
    monkeypatch.setattr(mgr, "_send_command", _fake_serial_recover)
    segs = mgr.transcribe_chunks(chunks, snap, on_stage=lambda s, d, t: stages.append((s, d, t)))
    assert [s["text"] for s in segs] == ["第一段", "第二段", "第三段"]
    assert serial_recovered == ["b0.wav", "b1.wav"]  # Chunk 2 was NOT re-run!
    assert ("asr_transcribing", 1, 3) in stages and ("asr_transcribing", 3, 3) in stages

    # 2b. Fatal CUDA batch_error immediately raises FatalCudaError without serial fallback.
    chunks_fatal = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="fsha0"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="fsha1"),
    ]
    monkeypatch.setattr(
        mgr,
        "_send_batch_command",
        lambda *_a, **_kw: {"event": "batch_error", "ok": False, "fatal_cuda": True, "error": "CUDA error: OOM"},
    )
    with pytest.raises(FatalCudaError):
        mgr.transcribe_chunks(chunks_fatal, snap)

    # 2c. Real `_send_batch_command` cancellation check stops reader and raises JobCancelledError.
    mgr_cancel = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
    cancel_ev = threading.Event()
    cancel_ev.set()

    class _BlockedProc:
        stdin = io.StringIO()
        stdout = io.StringIO("")
        def poll(self) -> None:
            return None

    with pytest.raises(JobCancelledError):
        mgr_cancel._send_batch_command(
            _BlockedProc(),  # type: ignore[arg-type]
            {"op": "transcribe_batch", "items": []},
            activity_timeout_s=10.0,
            cancel_event=cancel_ev,
            on_chunk_done=lambda _m: None,
        )

    # 3. Child `run_worker_stdio_loop` real JSONL protocol test: load -> transcribe_batch (1 clean + 1 looping bisect) -> shutdown.
    fake_wav = tmp_path / "stdio_chunk.wav"
    with wave.open(str(fake_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000 * 40, dtype=np.int16).tobytes())

    class _FakeChildEngine:
        def __init__(self, **kw: object) -> None:
            self.base_n_seq_max = int(kw.get("n_seq_max", 1))
            self.base_n_ctx = int(kw.get("n_ctx", 8192))
            self.base_kv_unified = bool(kw.get("kv_unified", False))

        def transcribe_batch(self, items: list[object], *, on_item_done: object = None, **_kw: object) -> dict[int, object]:
            out0 = SimpleNamespace(text="[1.00][S01]正常。[2.00]", truncated_at_cap=False, loop_detected=False, generated_tokens=10)
            out1 = SimpleNamespace(
                text="".join(f"[{i * 0.2:.2f}][音楽][{i * 0.2 + 0.1:.2f}]" for i in range(10)),
                truncated_at_cap=True,
                loop_detected=True,
                generated_tokens=100,
            )
            assert on_item_done is not None
            on_item_done(0, out0)
            on_item_done(1, out1)
            return {0: out0, 1: out1}

        def transcribe(self, arr: np.ndarray, prompt: str, **_kw: object) -> SimpleNamespace:
            return SimpleNamespace(text="[1.00][S01]二分恢复。[2.50]", truncated_at_cap=False, loop_detected=False, generated_tokens=12)

        def close(self) -> None:
            return None

    stdin_lines = "\n".join(
        [
            json.dumps(
                {
                    "op": "load",
                    "runtime_dir": str(tmp_path),
                    "model_path": str(fake_wav),
                    "mmproj_path": str(fake_wav),
                    "n_seq_max": 4,
                    "n_ctx": 24576,
                    "kv_unified": True,
                    "auto_fallback_parallel": True,
                }
            ),
            json.dumps(
                {
                    "op": "transcribe_batch",
                    "prompt": "test",
                    "items": [
                        {"item_id": 0, "wav_path": str(fake_wav), "duration_s": 40.0, "max_new_tokens": 880},
                        {"item_id": 1, "wav_path": str(fake_wav), "duration_s": 40.0, "max_new_tokens": 880},
                    ],
                }
            ),
            json.dumps({"op": "shutdown"}),
        ]
    ) + "\n"
    out_buf = io.StringIO()
    monkeypatch.setattr(engine_mod, "MossGgmlEngine", _FakeChildEngine)
    monkeypatch.setattr(worker_mod.sys, "stdin", io.StringIO(stdin_lines))
    monkeypatch.setattr(worker_mod.sys, "stdout", out_buf)
    rc = worker_mod.run_worker_stdio_loop()
    assert rc == 0
    events = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
    assert events[0] == {"ok": True, "n_seq_max": 4, "n_ctx": 24576, "kv_unified": True}
    assert events[1]["event"] == "chunk_done" and events[1]["item_id"] == 0 and events[1]["bisected"] is False
    assert events[2] == {"event": "chunk_progress", "item_id": 1}
    assert events[3]["event"] == "chunk_done" and events[3]["item_id"] == 1 and events[3]["bisected"] is True
    assert len(events[3]["segments"]) == 2
    assert events[4] == {"event": "batch_done", "ok": True}
    assert events[5] == {"ok": True}


def test_asr_concurrency_review_regressions_warm_reuse_oom_cache_cancel_and_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import io
    import json
    import time
    from types import SimpleNamespace

    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec
    from asr.moss_ggml_engine import MossGgmlEngine
    from core.gpu import GpuCoordinator, GpuDeviceInfo

    # 1. Non-OOM fatal GPU error is never downgraded by `_init_context_with_fallback`.
    eng = MossGgmlEngine.__new__(MossGgmlEngine)
    eng.n_ctx = 8192
    eng.n_seq_max = 1
    eng.kv_unified = False
    fatal_attempts: list[int] = []

    def _fatal_init_ctx(_n_ctx: int, *, n_seq_max: int = 1, kv_unified: bool = False) -> None:
        fatal_attempts.append(n_seq_max)
        raise RuntimeError("CUDA error: illegal memory access")

    eng._init_context = _fatal_init_ctx  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="illegal memory access"):
        eng._init_context_with_fallback(24576, n_seq_max=4, kv_unified=True, auto_fallback=True)
    assert fatal_attempts == [4]  # Did NOT step down to 3!

    # 2. Cache signature isolates explicit `ASR_PARALLEL=1` while keeping `auto` and `4` identical.
    ws = WorkspacePaths(tmp_path / "rev_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current()
    sig_auto = compute_asr_signature(snap.with_overrides(ASR_PARALLEL="auto"))
    sig_par4 = compute_asr_signature(snap.with_overrides(ASR_PARALLEL=4))
    sig_ser1 = compute_asr_signature(snap.with_overrides(ASR_PARALLEL=1))
    assert sig_auto == sig_par4
    assert sig_ser1 != sig_auto

    # 3. Continuous jobs reuse warm 4-slot auto worker (4 -> 4 -> 4 despite worker VRAM footprint),
    #    cold-start 1-chunk uses K=1 then upgrades to K=4 on multi-chunk job, and OOM 4->2 fallback
    #    does NOT fool manual ASR_PARALLEL=4.
    wav0, wav1 = tmp_path / "r0.wav", tmp_path / "r1.wav"
    wav0.write_bytes(b"RIFF0")
    wav1.write_bytes(b"RIFF1")
    pair = SimpleNamespace(model_path=wav0, mmproj_path=wav1, model_sha256="msha", mmproj_sha256="psha")

    mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(worker_mod, "ensure_asr_model_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)
    monkeypatch.setattr(worker_mod, "terminate_process_tree", lambda _p, **_kw: True)

    live_procs: list[object] = []
    load_requests: list[tuple[int, int, bool, bool]] = []
    fake_load_actual_override: dict[str, int] = {}

    class _AliveProc:
        def __init__(self) -> None:
            self.alive = True
            self.stdin = io.StringIO()
            self.stdout = io.StringIO()
            self.waited = False

        def poll(self) -> int | None:
            return None if self.alive else 0

        def wait(self, timeout: float = 0.0) -> int:
            self.waited = True
            self.alive = False
            return 0

    def _fake_popen(*_a: object, **_kw: object) -> _AliveProc:
        p = _AliveProc()
        live_procs.append(p)
        return p

    def _fake_send(proc: object, payload: dict[str, object], **_kw: object) -> dict[str, object]:
        if payload.get("op") == "load":
            req_k = int(payload["n_seq_max"])
            req_ctx = int(payload["n_ctx"])
            req_u = bool(payload["kv_unified"])
            req_auto = bool(payload["auto_fallback_parallel"])
            load_requests.append((req_k, req_ctx, req_u, req_auto))
            act_k = fake_load_actual_override.pop("k", req_k)
            return {"ok": True, "n_seq_max": act_k, "n_ctx": req_ctx, "kv_unified": act_k > 1}
        return {"ok": True, "segments": [{"start": 0.5, "end": 1.5, "text": "单块", "speaker": "S01"}]}

    def _fake_batch(_proc: object, payload: dict[str, object], *, on_chunk_done: object, **_kw: object) -> dict[str, object]:
        for item in payload["items"]:  # type: ignore[index]
            on_chunk_done(
                {
                    "event": "chunk_done",
                    "ok": True,
                    "item_id": item["item_id"],
                    "segments": [{"start": 0.5, "end": 1.5, "text": f"块{item['item_id']}", "speaker": "S01"}],
                    "truncated_at_cap": False,
                    "loop_detected": False,
                    "degraded_ranges": [],
                    "used_enhanced_retry": False,
                }
            )
        return {"event": "batch_done", "ok": True}

    def _dynamic_gpu(**_kw: object) -> GpuDeviceInfo:
        # Simulate real GPU: when our warm worker is alive, free VRAM drops from 7250 MiB to 1700 MiB!
        busy = mgr._proc is not None and mgr._proc.poll() is None
        free_mb = 1700 if busy else 7250
        return GpuDeviceInfo(0, "RTX 4060 Ti", total_mb=8188, free_mb=free_mb, used_mb=8188 - free_mb, backend="cuda", vendor="nvidia")

    monkeypatch.setattr(worker_mod, "require_cuda_gpu", _dynamic_gpu)
    monkeypatch.setattr(worker_mod, "allow_all_vulkan_discrete_devices", lambda _s: False)
    monkeypatch.setattr(worker_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(mgr, "_send_command", _fake_send)
    monkeypatch.setattr(mgr, "_send_batch_command", _fake_batch)

    # 3a. Cold-start 1-chunk job loads K=1 (not 4-slot KV pool).
    c_single = [AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="s_one")]
    mgr.transcribe_chunks(c_single, snap)
    assert load_requests[-1][0] == 1 and mgr._loaded_cold_single is True

    # 3b. Multi-chunk Job 1 shuts down cold-single K=1 BEFORE probing VRAM -> sees 7250 MiB -> loads K=4.
    job1 = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="j1_0"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="j1_1"),
    ]
    mgr.transcribe_chunks(job1, snap)
    assert load_requests[-1][0] == 4 and mgr._loaded_parallel == 4

    # 3c. Continuous Job 2 & Job 3 reuse warm 4-slot worker directly (NO reload, stays 4 -> 4 -> 4!).
    loads_before_cont = len(load_requests)
    job2 = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="j2_0"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="j2_1"),
    ]
    job3 = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="j3_0"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="j3_1"),
    ]
    mgr.transcribe_chunks(job2, snap)
    mgr.transcribe_chunks(job3, snap)
    assert len(load_requests) == loads_before_cont and mgr._loaded_parallel == 4

    # 3d. Auto OOM downgrade (requested 4 -> actual 2), then manual ASR_PARALLEL=4 triggers fresh reload!
    mgr.shutdown()
    fake_load_actual_override["k"] = 2
    job4 = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="j4_0"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="j4_1"),
    ]
    mgr.transcribe_chunks(job4, snap)
    assert mgr._loaded_parallel == 2

    loads_before_man4 = len(load_requests)
    job5 = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="j5_0"),
        AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="j5_1"),
    ]
    mgr.transcribe_chunks(job5, snap.with_overrides(ASR_PARALLEL=4))
    assert len(load_requests) == loads_before_man4 + 1
    assert load_requests[-1][0] == 4 and load_requests[-1][3] is False and mgr._loaded_parallel == 4

    # 4. Forced shutdown skips the 4s graceful wait and terminates immediately.
    slow_proc = _AliveProc()

    def _slow_wait(timeout: float = 4.0) -> int:
        time.sleep(timeout)
        return 0

    slow_proc.wait = _slow_wait  # type: ignore[method-assign]
    mgr._proc = slow_proc  # type: ignore[assignment]
    t0 = time.monotonic()
    mgr.shutdown(force=True)
    assert (time.monotonic() - t0) < 0.5

    # 5. Deprecated local-translation `LLAMACPP_*` keys auto-prune cleanly while shared keys persist.
    ws_cfg = WorkspacePaths(tmp_path / "cfg_prune")
    ws_cfg.ensure_runtime_dirs()
    ws_cfg.config_file.write_text(
        json.dumps(
            {
                "LLAMACPP_PARALLEL": "8",
                "LLAMACPP_CTX_SIZE": "4096",
                "LLAMACPP_AUTO_DOWNLOAD": "1",
                "LOCAL_TRANSLATION_PARALLEL": "12",
            }
        ),
        encoding="utf-8",
    )
    snap_pruned = SettingsManager(ws_cfg).current()
    assert snap_pruned.get("LOCAL_TRANSLATION_PARALLEL") == 12
    assert snap_pruned.get("LLAMACPP_AUTO_DOWNLOAD") is True
    disk_cfg = json.loads(ws_cfg.config_file.read_text(encoding="utf-8"))
    assert "LLAMACPP_PARALLEL" not in disk_cfg and "LLAMACPP_CTX_SIZE" not in disk_cfg
    assert disk_cfg["LOCAL_TRANSLATION_PARALLEL"] == "12"
    assert disk_cfg["LLAMACPP_AUTO_DOWNLOAD"] == "1"

    # 6. Three-tier native llama.cpp error classification:
    #    fatal/device-lost/non-OOM abort immediately at K=4; CUDA/Vulkan/ggml OOM & empty log downgrade 4 -> 3 -> 2.
    from asr.moss_ggml_engine import _llama_log_callback
    from core.errors import AppError, FatalCudaError

    def _run_native_case(native_msg: bytes | None, succeed_at: int = 2) -> tuple[list[int], str | None]:
        eng_nat = MossGgmlEngine.__new__(MossGgmlEngine)
        eng_nat.batch_ext = None
        eng_nat.ctx = None
        eng_nat.model = ctypes.c_void_p(1)
        eng_nat.n_batch = 1024
        eng_nat.n_ctx = 8192
        eng_nat.n_seq_max = 1
        eng_nat.kv_unified = False
        calls: list[int] = []

        class _NativeCaseLlama:
            def llama_context_default_params(self) -> LlamaContextParams:
                return LlamaContextParams()

            def llama_init_from_model(self, _m: object, cp: LlamaContextParams) -> object:
                calls.append(int(cp.n_seq_max))
                if int(cp.n_seq_max) > succeed_at:
                    if native_msg is not None:
                        _llama_log_callback(4, native_msg, None)
                    return None
                return ctypes.c_void_p(123)

            def llama_batch_ext_init(self, _ctx: object) -> object:
                return ctypes.c_void_p(456)

        eng_nat.l = _NativeCaseLlama()  # type: ignore[assignment]
        try:
            eng_nat._init_context_with_fallback(24576, n_seq_max=4, kv_unified=True, auto_fallback=True)
            return calls, None
        except RuntimeError as exc:
            return calls, str(exc)

    for abort_msg in (
        b"ggml_cuda: CUDA error: illegal memory access",
        b"ggml_vulkan: vk::DeviceLostError",
        b"ggml_vulkan: VK_ERROR_DEVICE_LOST",
        b"llama_context: invalid argument",
    ):
        c_abort, err_abort = _run_native_case(abort_msg)
        assert c_abort == [4] and err_abort is not None, f"Expected immediate abort for {abort_msg!r}, got {c_abort}"

    for oom_msg in (
        b"CUDA error: out of memory",
        b"CUDA compute capability 8.9: failed to allocate memory: out of memory",
        b"failed to allocate memory: out of memory",
        b"ggml_vulkan: VK_ERROR_OUT_OF_DEVICE_MEMORY",
        None,
    ):
        c_oom, err_oom = _run_native_case(oom_msg, succeed_at=2)
        assert c_oom == [4, 3, 2] and err_oom is None, f"Expected OOM downgrade for {oom_msg!r}, got {c_oom} / {err_oom}"

    # Fatal native error followed by >8 OOM log lines must still abort immediately (never evicted by deque maxlen=8).
    eng_flood = MossGgmlEngine.__new__(MossGgmlEngine)
    eng_flood.batch_ext = None
    eng_flood.ctx = None
    eng_flood.model = ctypes.c_void_p(1)
    eng_flood.n_batch = 1024
    eng_flood.n_ctx = 8192
    eng_flood.n_seq_max = 1
    eng_flood.kv_unified = False
    flood_calls: list[int] = []

    class _FloodFatalLlama:
        def llama_context_default_params(self) -> LlamaContextParams:
            return LlamaContextParams()

        def llama_init_from_model(self, _m: object, cp: LlamaContextParams) -> None:
            flood_calls.append(int(cp.n_seq_max))
            _llama_log_callback(4, b"ggml_cuda: illegal memory access", None)
            for i in range(10):
                _llama_log_callback(4, f"failed to allocate buffer {i}: out of memory".encode(), None)
            return None

    eng_flood.l = _FloodFatalLlama()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="illegal memory access"):
        eng_flood._init_context_with_fallback(24576, n_seq_max=4, kv_unified=True, auto_fallback=True)
    assert flood_calls == [4]

    # 7. Stuck old worker failing `shutdown()` raises GPU_CLEANUP_PENDING without spawning a new worker.
    stuck_proc = _AliveProc()
    mgr._proc = stuck_proc  # type: ignore[assignment]
    mgr._loaded_base_key = ("stale",)
    mgr._loaded_parallel = 1
    mgr._loaded_cold_single = True
    monkeypatch.setattr(mgr, "shutdown", lambda **_kw: False)
    spawns_before = len(live_procs)
    with pytest.raises(AppError) as stuck_exc:
        mgr.transcribe_chunks(
            [
                AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="st0"),
                AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="st1"),
            ],
            snap,
        )
    assert stuck_exc.value.code == "GPU_CLEANUP_PENDING"
    assert len(live_procs) == spawns_before

    # 7b. Single-chunk timeout & batch timeout with stuck process immediately raise GPU_CLEANUP_PENDING (no 2nd worker).
    class _HungStdout:
        def __init__(self, release: object) -> None:
            self._release = release

        def readline(self) -> str:
            self._release.wait(timeout=3.0)  # type: ignore[attr-defined]
            return ""

    import threading

    for is_batch_timeout in (False, True):
        release_ev = threading.Event()
        gpu_to = GpuCoordinator()
        mgr_to = worker_mod.AsrWorkerManager(ws, gpu=gpu_to)
        monkeypatch.setattr(worker_mod, "terminate_process_tree", lambda _p, **_kw: False)

        class _StuckTimeoutProc:
            pid = 99999
            stdin = io.StringIO()
            stdout = _HungStdout(release_ev)

            def poll(self) -> None:
                return None

        stuck_to_proc = _StuckTimeoutProc()
        mgr_to._proc = stuck_to_proc  # type: ignore[assignment]
        try:
            with pytest.raises(AppError) as exc_to:
                if is_batch_timeout:
                    mgr_to._send_batch_command(
                        stuck_to_proc,  # type: ignore[arg-type]
                        {"op": "transcribe_batch", "items": []},
                        activity_timeout_s=0.05,
                        cancel_event=None,
                        on_chunk_done=lambda _m: None,
                    )
                else:
                    mgr_to._send_command(
                        stuck_to_proc,  # type: ignore[arg-type]
                        {"op": "transcribe"},
                        timeout_s=0.05,
                        cancel_event=None,
                    )
            assert exc_to.value.code == "GPU_CLEANUP_PENDING"
            assert gpu_to.status_snapshot()["stuck"] is True
        finally:
            release_ev.set()

    # 8. Fatal GPU error in batch OR serial path force-shuts down and clears worker state (no reuse!).
    monkeypatch.undo()
    mgr2 = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(worker_mod, "ensure_asr_model_pair", lambda *_a, **_kw: pair)
    monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: GpuDeviceInfo(0, "RTX 4060 Ti", total_mb=8188, free_mb=7250, used_mb=938, backend="cuda", vendor="nvidia"))
    monkeypatch.setattr(worker_mod, "allow_all_vulkan_discrete_devices", lambda _s: False)
    monkeypatch.setattr(worker_mod, "terminate_process_tree", lambda _p, **_kw: True)
    monkeypatch.setattr(worker_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(mgr2, "_schedule_idle_shutdown", lambda *_a, **_kw: None)
    monkeypatch.setattr(mgr2, "_send_command", _fake_send)
    monkeypatch.setattr(
        mgr2,
        "_send_batch_command",
        lambda *_a, **_kw: {"event": "batch_error", "ok": False, "fatal_cuda": True, "error": "CUDA error: illegal memory access"},
    )
    with pytest.raises(FatalCudaError):
        mgr2.transcribe_chunks(
            [
                AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="fb0"),
                AudioChunkSpec(index=1, start_s=10.0, end_s=20.0, duration_s=10.0, wav_path=wav1, pcm_sha256="fb1"),
            ],
            snap,
        )
    assert mgr2._proc is None and mgr2._loaded_base_key is None

    # Serial fatal_cuda also evicts worker state cleanly.
    def _send_serial_fatal(_p: object, payload: dict[str, object], **_kw: object) -> dict[str, object]:
        if payload.get("op") == "load":
            return {"ok": True, "n_seq_max": 1, "n_ctx": 8192, "kv_unified": False}
        return {"ok": False, "fatal_cuda": True, "error": "CUDA error: device-side assert"}

    monkeypatch.setattr(mgr2, "_send_command", _send_serial_fatal)
    with pytest.raises(FatalCudaError):
        mgr2.transcribe_chunks(
            [AudioChunkSpec(index=0, start_s=0.0, end_s=10.0, duration_s=10.0, wav_path=wav0, pcm_sha256="fs0")],
            snap.with_overrides(ASR_PARALLEL=1),
        )
    assert mgr2._proc is None and mgr2._loaded_base_key is None


def test_chunking_rms_envelope_rejects_truncated_and_overflow_wav(tmp_path: Path) -> None:
    import struct

    from asr.chunking import compute_wav_rms_envelope
    from core.errors import AppError

    wav_ok = tmp_path / "sample.wav"
    with wave.open(str(wav_ok), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000, dtype=np.int16).tobytes())

    raw_ok = wav_ok.read_bytes()

    # Odd-byte truncation (-1 byte) raises AUDIO_CORRUPT instead of raw NumPy ValueError.
    wav_odd = tmp_path / "trunc_odd.wav"
    wav_odd.write_bytes(raw_ok[:-1])
    with pytest.raises(AppError) as exc_odd:
        compute_wav_rms_envelope(wav_odd)
    assert exc_odd.value.code == "AUDIO_CORRUPT"

    # Even-byte truncation (-2 bytes) is also caught cleanly instead of silently dropping audio.
    wav_even = tmp_path / "trunc_even.wav"
    wav_even.write_bytes(raw_ok[:-2])
    with pytest.raises(AppError) as exc_even:
        compute_wav_rms_envelope(wav_even)
    assert exc_even.value.code == "AUDIO_CORRUPT"

    # Unfinalized 0xFFFFFFFF data header mismatch raises AUDIO_CORRUPT.
    wav_ffff = tmp_path / "ffff_header.wav"
    buf = bytearray(raw_ok)
    data_idx = buf.index(b"data")
    struct.pack_into("<I", buf, 4, 0xFFFFFFFF)
    struct.pack_into("<I", buf, data_idx + 4, 0xFFFFFFFF)
    wav_ffff.write_bytes(bytes(buf))
    with pytest.raises(AppError) as exc_ffff:
        compute_wav_rms_envelope(wav_ffff)
    assert exc_ffff.value.code == "AUDIO_CORRUPT"

    # Headerless `.pcm` produces identical RMS & chunk specs as `.wav`, and rejects odd-byte truncation.
    from asr.chunking import plan_seam_window_spec

    tone = (np.sin(np.linspace(0, 400 * math.pi, 16000 * 4)) * 8000).astype("<i2")
    wav_4s = tmp_path / "four.wav"
    pcm_4s = tmp_path / "four.pcm"
    with wave.open(str(wav_4s), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(tone.tobytes())
    pcm_4s.write_bytes(tone.tobytes())

    rms_w, fs_w, dur_w = compute_wav_rms_envelope(wav_4s)
    rms_p, fs_p, dur_p = compute_wav_rms_envelope(pcm_4s)
    np.testing.assert_allclose(rms_p, rms_w)
    assert fs_p == fs_w and dur_p == pytest.approx(dur_w)

    specs_w = plan_wav_chunk_specs(wav_4s, [(0.0, 2.0), (2.0, 4.0)], cut_kinds=["hard", "end"])
    specs_p = plan_wav_chunk_specs(pcm_4s, [(0.0, 2.0), (2.0, 4.0)], cut_kinds=["hard", "end"])
    assert [s.pcm_sha256 for s in specs_p] == [s.pcm_sha256 for s in specs_w]
    seam_w = plan_seam_window_spec(specs_w[0], specs_w[1], tmp_path / "sw.wav", left_tail_s=1.0, right_head_s=1.0)
    seam_p = plan_seam_window_spec(specs_p[0], specs_p[1], tmp_path / "sp.wav", left_tail_s=1.0, right_head_s=1.0)
    assert seam_w is not None and seam_p is not None
    assert seam_p["pcm_sha256"] == seam_w["pcm_sha256"]
    assert seam_p["ephemeral_wav"] is False

    odd_pcm = tmp_path / "odd.pcm"
    odd_pcm.write_bytes(tone.tobytes()[:-1])
    with pytest.raises(AppError) as exc_odd_pcm:
        compute_wav_rms_envelope(odd_pcm)
    assert exc_odd_pcm.value.code == "AUDIO_CORRUPT"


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
    mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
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
    mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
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
        mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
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

    # 5. Empty degraded duration within 5% and <= 300s (120s / 7200s = 1.7%) degrades cleanly with warning,
    #    while > 300s (305s / 7200s = 4.2% <= 5% but > 300s) raises ASR_CHUNK_FAILED.
    def _send_120_ok(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if abs(float(payload["duration_s"]) - 120.0) < 0.2:
            return {
                "ok": True,
                "segments": [],
                "loop_detected": True,
                "truncated_at_cap": False,
                "degraded_ranges": [{"start": 0.0, "end": 120.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": True,
            }
        return {"ok": True, "segments": [{"start": 1.0, "end": 2.0, "text": "台詞", "speaker": "S01"}]}

    monkeypatch.setattr(mgr1, "_send_command", _send_120_ok)
    deg_120: list[dict[str, Any]] = []
    segs_120 = mgr1.transcribe_chunks(
        [
            AudioChunkSpec(index=0, start_s=0.0, end_s=120.0, duration_s=120.0, wav_path=wav_base, pcm_sha256="c120"),
            AudioChunkSpec(index=1, start_s=120.0, end_s=7200.0, duration_s=7080.0, wav_path=wav_base, pcm_sha256="c7080"),
        ],
        snap,
        out_degraded_ranges=deg_120,
    )
    assert len(segs_120) == 1 and len(deg_120) == 1 and deg_120[0]["empty"] is True

    def _send_over_300(_proc: Any, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        if abs(float(payload["duration_s"]) - 305.0) < 0.2:
            return {
                "ok": True,
                "segments": [],
                "loop_detected": True,
                "truncated_at_cap": False,
                "degraded_ranges": [{"start": 0.0, "end": 305.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": True,
            }
        return {"ok": True, "segments": [{"start": 1.0, "end": 2.0, "text": "台詞", "speaker": "S01"}]}

    monkeypatch.setattr(mgr1, "_send_command", _send_over_300)
    with pytest.raises(AppError) as e_cap:
        mgr1.transcribe_chunks(
            [
                AudioChunkSpec(index=0, start_s=0.0, end_s=305.0, duration_s=305.0, wav_path=wav_base, pcm_sha256="c305"),
                AudioChunkSpec(index=1, start_s=305.0, end_s=7200.0, duration_s=6895.0, wav_path=wav_base, pcm_sha256="c6895"),
            ],
            snap,
        )
    assert e_cap.value.code == "ASR_CHUNK_FAILED"
    assert "300s" in e_cap.value.user_message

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
    mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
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


def test_audit_p0_p1_moss_spec_no_env_hijack_planner_and_zh_style(monkeypatch: pytest.MonkeyPatch) -> None:
    from asr.moss_spec import build_moss_prompt, compute_moss_max_new_tokens
    from subtitles.planner import split_long_japanese_sentence

    # 1. `moss_spec` ignores ambient os.environ when explicit args are None/empty (bisect budget safety).
    monkeypatch.setenv("ASR_MAX_NEW_TOKENS", "4096")
    monkeypatch.setenv("ASR_PROMPT", "hijacked-env-prompt")
    monkeypatch.setenv("ASR_HOTWORDS", "hijacked-hotword")
    assert compute_moss_max_new_tokens(15.0, explicit_cap=None) < 600
    prompt = build_moss_prompt("", "")
    assert "hijacked-env-prompt" not in prompt
    assert "hijacked-hotword" not in prompt

    # 2. `split_long_japanese_sentence` uses math.ceil (exact multiple 12.0s / 6.0s -> 2 chunks, not 3).
    parts = split_long_japanese_sentence(
        "今日はとても天気がいいので、みんなで公園へ出かけましょう。",
        12.0,
        max_chars=40,
        max_duration_s=6.0,
    )
    assert len(parts) == 2

    # 3. Tight/equal-onset short cue next to a long cue is capped by desired_end instead of stretching to 4.5s.
    cues = plan_source_cues(
        [
            {"start": 10.0, "end": 10.3, "speaker": "S01", "text": "うん"},
            {"start": 10.0, "end": 19.0, "speaker": "S01", "text": "今日は本当にありがとう。"},
        ]
    )
    assert len(cues) == 2
    assert cues[0]["end"] <= 11.5
    assert cues[1]["start"] >= cues[0]["end"]

    # 4. zh_style maps zh-hk to s2hk (not Taiwan s2twp) and strips markup tags for non-Chinese targets.
    assert format_target_cue("我们一起去公园。", target_lang="English") == "我们一起去公园。"
    assert format_target_cue("{\\an8}<i>Hello</i> world", target_lang="English") == "Hello world"
    hk_text = format_target_cue("软件和信息", target_lang="zh-hk")
    assert hk_text == "軟件和信息"


def test_asr_worker_shutdown_does_not_block_on_reader_thread_when_kill_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import subprocess as sp_mod
    import sys
    import threading
    import time

    from asr import worker as worker_mod

    ws = WorkspacePaths(tmp_path / "stuck_pipe_ws")
    ws.ensure_runtime_dirs()
    mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
    proc = sp_mod.Popen(
        [sys.executable, "-c", "import time; time.sleep(3)"],
        stdin=sp_mod.PIPE,
        stdout=sp_mod.PIPE,
        stderr=sp_mod.DEVNULL,
        text=True,
        encoding="utf-8",
    )
    reader_started = threading.Event()

    def _reader() -> None:
        reader_started.set()
        assert proc.stdout is not None
        proc.stdout.readline()

    reader_t = threading.Thread(target=_reader, daemon=True)
    reader_t.start()
    assert reader_started.wait(timeout=2.0)
    time.sleep(0.05)

    try:
        mgr._proc = proc
        monkeypatch.setattr(worker_mod, "terminate_process_tree", lambda _p, **_kw: False)
        t0 = time.monotonic()
        ok = mgr.shutdown(force=True)
        elapsed = time.monotonic() - t0
        assert ok is False
        assert elapsed < 1.0, f"shutdown blocked on stdout reader lock ({elapsed:.2f}s)"
        assert mgr.gpu.status_snapshot()["stuck"] is True
    finally:
        proc.kill()
        proc.wait(timeout=3.0)
        reader_t.join(timeout=2.0)
        if proc.stdout and not proc.stdout.closed:
            proc.stdout.close()
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()


def test_empty_bracket_collapse_defense_bisect_cache_and_duration_fallback(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from asr.moss_ggml_engine import is_moss_structural_token_text
    from subtitles.planner import split_long_japanese_sentence

    # 1. Structural exemption mask keeps real timestamp/speaker tokens exempt but penalizes `[]`.
    for valid_tok in ("[", "]", "][", "[S", "0", ".", ":", "<|im_end|>"):
        assert is_moss_structural_token_text(valid_tok) is True
    for collapsed_tok in ("[]", " []", "[\u0120]", "[ ]", ""):
        assert is_moss_structural_token_text(collapsed_tok) is False

    # 2. Loop/collapse detector catches `[]` bursts and speakerless `[]` while ignoring benign cases.
    collapsed_turn = (
        "[1.44][S01]短い台詞[2.40]"
        "[5.54][S01]あっ[]もうこんな時間だ[]録画頼んだよ[]はい[]行ってらっしゃい[]"
    )
    assert detect_moss_repetition_loop(collapsed_turn) is True
    assert detect_moss_repetition_loop("[0.56][]電話の会話[]") is True
    assert detect_moss_repetition_loop("[0.1][S01][]") is True
    assert detect_moss_repetition_loop("[0.50][S01]配列は[]です[2.00]") is False
    assert detect_moss_repetition_loop("") is False
    assert detect_moss_repetition_loop("[1.20][音楽][3.40]") is False

    # 3. Parser strips bare `[]`, preserves valid closing `[end]` before stray `[]`, and caps missing `[end]`.
    parsed_collapsed = parse_moss_transcript(collapsed_turn, duration_s=162.0)
    assert len(parsed_collapsed) == 2
    assert parsed_collapsed[0] == {"start": 1.44, "end": 2.4, "speaker": "S01", "text": "短い台詞"}
    assert "[]" not in parsed_collapsed[1]["text"]
    assert "あっ もうこんな時間だ 録画頼んだよ" in parsed_collapsed[1]["text"]
    assert parsed_collapsed[1]["start"] == pytest.approx(5.54)
    assert parsed_collapsed[1]["end"] < 30.0  # bounded instead of stretching to 162.0s

    stray_after_end = parse_moss_transcript("[1.44][S01]台詞[2.40][]", duration_s=30.0)
    assert stray_after_end == [{"start": 1.44, "end": 2.4, "speaker": "S01", "text": "台詞"}]

    missing_mid_end = parse_moss_transcript(
        "[5.00][S01]おはよう[120.00][S02]こんにちは[122.00]", duration_s=150.0
    )
    assert len(missing_mid_end) == 2
    assert missing_mid_end[0]["end"] <= 15.0  # bounded instead of stretching to 120.0s
    assert missing_mid_end[1] == {"start": 120.0, "end": 122.0, "speaker": "S02", "text": "こんにちは"}

    # 4. `transcribe_audio_with_bisect` recovers cleanly when initial pass hits `[]` collapse.
    sr = 16000
    audio_60 = np.full(sr * 60, 0.05, dtype=np.float32)

    class _RecoverFromEmptyBracketEngine:
        def transcribe(self, arr: np.ndarray, prompt: str, **_kw: object) -> SimpleNamespace:
            return SimpleNamespace(
                text="[1.00][S01]正常に復旧した台詞[3.50]",
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=20,
            )

    bad_initial = SimpleNamespace(
        text=collapsed_turn,
        truncated_at_cap=False,
        loop_detected=False,
        generated_tokens=60,
    )
    bisected_res = transcribe_audio_with_bisect(
        _RecoverFromEmptyBracketEngine(),
        audio_60,
        duration_s=60.0,
        prompt="test",
        max_new_tokens=1320,
        initial_out=bad_initial,
    )
    assert bisected_res["bisected"] is True
    assert bisected_res["loop_detected"] is False
    assert bisected_res["degraded_ranges"] == []
    assert len(bisected_res["segments"]) == 2
    assert all("[]" not in seg["text"] for seg in bisected_res["segments"])

    # 5. Cache validator rejects new poisoned writes AND treats pre-existing legacy SQLite poisoned rows as misses.
    import json
    import sqlite3

    from asr.cache import ASR_CACHE_SCHEMA_VER

    ws = WorkspacePaths(tmp_path / "cache_heal_ws")
    cache = AsrChunkCache(ws.asr_cache_dir)
    try:
        assert (
            cache.put(
                "sig1",
                "poisoned_put_hash",
                [{"start": 1.0, "end": 90.0, "speaker": "S01", "text": "あ[]い[]う[]"}],
            )
            is False
        )
        assert cache.put("sig1", "clean_hash", [{"start": 1.0, "end": 3.0, "speaker": "S01", "text": "正常な台詞"}]) is True
        assert cache.put("sig1", "silent_hash", []) is True

        # Insert a legacy pre-fix poisoned row directly into SQLite to verify the `get()` read path.
        legacy_blob = json.dumps(
            [{"start": 5.54, "end": 162.0, "speaker": "S01", "text": "あっ[]もうこんな時間だ[]録画頼んだよ[]"}],
            ensure_ascii=False,
        ).encode("utf-8")
        conn = sqlite3.connect(str(cache.db_path))
        try:
            conn.execute(
                "INSERT INTO asr_chunks "
                "(signature, pcm_sha256, schema_ver, segments_json, payload_bytes, created_at, last_accessed_at) "
                "VALUES (?, ?, ?, ?, ?, 1, 1)",
                ("sig1", "legacy_poisoned_hash", ASR_CACHE_SCHEMA_VER, sqlite3.Binary(legacy_blob), len(legacy_blob)),
            )
            conn.commit()
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM asr_chunks WHERE signature = ? AND pcm_sha256 = ?",
                    ("sig1", "legacy_poisoned_hash"),
                ).fetchone()[0]
                == 1
            )
        finally:
            conn.close()

        assert cache.get("sig1", "legacy_poisoned_hash") is None
        assert cache.get("sig1", "clean_hash") == [{"start": 1.0, "end": 3.0, "speaker": "S01", "text": "正常な台詞"}]
        assert cache.get("sig1", "silent_hash") == []
    finally:
        cache.close()

    # 6. Planner splits extreme-duration unpunctuated runs (~100 chars, >21s) without chopping normal/short cues.
    unpunct_100 = (
        "あもうこんな時間だ今日民放保存だよ録画頼んだよはいいってらっしゃいうん行ってくるわよし気をつけてねおうホームラン叩いてくるよ笑顔で夫見送った最後の日だ"
    )
    assert 65 < len(unpunct_100) < 128
    split_parts = split_long_japanese_sentence(unpunct_100, 45.0, max_chars=32, max_duration_s=7.0)
    assert len(split_parts) >= 2
    assert all(len(p) <= 64 for p in split_parts)
    assert "".join(split_parts) == unpunct_100

    # Short slow cue and normal-duration unpunctuated cue remain intact.
    assert split_long_japanese_sentence("静かな夜が続いているよ", 30.0, max_chars=32, max_duration_s=7.0) == [
        "静かな夜が続いているよ"
    ]
    normal_unpunct_45 = "今日はわざわざ遠くまで足を運んでくれて本当に嬉しいよありがとうね"
    assert split_long_japanese_sentence(normal_unpunct_45, 6.0, max_chars=32, max_duration_s=7.0) == [
        normal_unpunct_45
    ]


def test_concurrent_batch_empty_recheck_cap_and_diagnostic_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    import io
    import json
    import logging
    from types import SimpleNamespace

    from asr import moss_ggml_engine as engine_mod
    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec
    from core.gpu import GpuDeviceInfo

    fake_wav = tmp_path / "recheck_chunk.wav"
    with wave.open(str(fake_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000 * 30, dtype=np.int16).tobytes())

    # 1. Concurrent batch (n_seq_max=4): 8 empty chunks completing in scrambled order
    #    [1,2,3,4,5,6,0,7] (1..6 are `[音楽]` event tags, 0 & 7 are direct EOG `""`) + 1 `[0.1][S01][]` chunk.
    #    Direct EOG chunks (0, 7) must take priority over event-tag chunks regardless of callback order,
    #    then lowest item_ids among event-tag chunks (1..4) fill the remaining 4 slots (total 6); 5..6 skip.
    serial_recheck_calls = 0

    class _FakeBatchRecheckEngine:
        def __init__(self, **kw: object) -> None:
            self.base_n_seq_max = int(kw.get("n_seq_max", 1))
            self.base_n_ctx = int(kw.get("n_ctx", 8192))
            self.base_kv_unified = bool(kw.get("kv_unified", False))

        def transcribe_batch(
            self, items: list[Any], *, on_item_done: object = None, **_kw: object
        ) -> dict[int, object]:
            assert on_item_done is not None
            by_id = {int(item.item_id): item for item in items}
            order = [1, 2, 3, 4, 5, 6, 0, 7, 8] if 8 in by_id else list(by_id)
            out_map: dict[int, object] = {}
            for iid in order:
                if iid == 8:
                    out = SimpleNamespace(
                        text="[0.1][S01][]",
                        truncated_at_cap=False,
                        loop_detected=False,
                        generated_tokens=7,
                    )
                elif iid in (0, 7):
                    out = SimpleNamespace(
                        text="",
                        truncated_at_cap=False,
                        loop_detected=False,
                        generated_tokens=0,
                    )
                else:
                    out = SimpleNamespace(
                        text="[1.00][音楽][5.00]",
                        truncated_at_cap=False,
                        loop_detected=False,
                        generated_tokens=9,
                    )
                out_map[iid] = out
                on_item_done(iid, out)
            return out_map

        def transcribe(self, arr: np.ndarray, prompt: str, **_kw: object) -> SimpleNamespace:
            nonlocal serial_recheck_calls
            serial_recheck_calls += 1
            dur = len(arr) / 16000.0
            if dur < 20.0:
                # Bisect sub-chunks for item 8 (`[0.1][S01][]`)
                return SimpleNamespace(
                    text="[1.00][S01]二分復旧[2.50]",
                    truncated_at_cap=False,
                    loop_detected=False,
                    generated_tokens=11,
                )
            if serial_recheck_calls == 3:
                # First empty-recheck call (after 2 bisect leaves for item 8) must be item 0 (priority 0, lowest id)!
                return SimpleNamespace(
                    text="[0.60][S01]単路復核で救出[2.40]",
                    truncated_at_cap=False,
                    loop_detected=False,
                    generated_tokens=14,
                )
            return SimpleNamespace(
                text="",
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=0,
            )

        def close(self) -> None:
            return None

    batch_items_json = [
        {"item_id": i, "wav_path": str(fake_wav), "duration_s": 30.0, "max_new_tokens": 660}
        for i in range(9)
    ]
    stdin_lines = "\n".join(
        [
            json.dumps(
                {
                    "op": "load",
                    "runtime_dir": str(tmp_path),
                    "model_path": str(fake_wav),
                    "mmproj_path": str(fake_wav),
                    "n_seq_max": 4,
                    "n_ctx": 24576,
                    "kv_unified": True,
                    "auto_fallback_parallel": True,
                }
            ),
            json.dumps({"op": "transcribe_batch", "prompt": "test", "items": batch_items_json}),
            json.dumps({"op": "shutdown"}),
        ]
    ) + "\n"
    out_buf = io.StringIO()
    monkeypatch.setattr(engine_mod, "MossGgmlEngine", _FakeBatchRecheckEngine)
    monkeypatch.setattr(worker_mod.sys, "stdin", io.StringIO(stdin_lines))
    monkeypatch.setattr(worker_mod.sys, "stdout", out_buf)
    assert worker_mod.run_worker_stdio_loop() == 0

    events = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
    progress_ids = [ev["item_id"] for ev in events if ev.get("event") == "chunk_progress"]
    assert progress_ids == [1, 2, 3, 4, 5, 6, 0, 7, 8]
    done_by_id = {ev["item_id"]: ev for ev in events if ev.get("event") == "chunk_done"}
    assert len(done_by_id) == 9
    # Item 8 (`[0.1][S01][]`) routed to bisection (2 calls); prioritized empty items [0, 7, 1, 2, 3, 4] ran recheck (6 calls).
    assert serial_recheck_calls == 2 + worker_mod._BATCH_EMPTY_RECHECK_MAX_CHUNKS
    assert done_by_id[8]["bisected"] is True and len(done_by_id[8]["segments"]) == 2
    assert done_by_id[8]["initial_generated_tokens"] == 7
    assert done_by_id[0]["serial_empty_rechecked"] is True
    assert done_by_id[0]["initial_generated_tokens"] == 0
    assert done_by_id[0]["segments"] == [{"start": 0.6, "end": 2.4, "speaker": "S01", "text": "単路復核で救出"}]
    assert done_by_id[7]["serial_empty_rechecked"] is True and done_by_id[7]["initial_generated_tokens"] == 0
    for i in (1, 2, 3, 4):
        assert done_by_id[i]["serial_empty_rechecked"] is True and done_by_id[i]["segments"] == []
    for i in (5, 6):
        assert not done_by_id[i].get("serial_empty_rechecked") and done_by_id[i]["segments"] == []

    # 2. Single-slot worker (n_seq_max=1) must NOT redundantly recheck empty chunks.
    serial_recheck_calls = 0
    stdin_single = "\n".join(
        [
            json.dumps(
                {
                    "op": "load",
                    "runtime_dir": str(tmp_path),
                    "model_path": str(fake_wav),
                    "mmproj_path": str(fake_wav),
                    "n_seq_max": 1,
                    "n_ctx": 8192,
                    "kv_unified": False,
                }
            ),
            json.dumps({"op": "transcribe_batch", "prompt": "test", "items": batch_items_json[:2]}),
            json.dumps({"op": "shutdown"}),
        ]
    ) + "\n"
    out_single = io.StringIO()
    monkeypatch.setattr(worker_mod.sys, "stdin", io.StringIO(stdin_single))
    monkeypatch.setattr(worker_mod.sys, "stdout", out_single)
    assert worker_mod.run_worker_stdio_loop() == 0
    assert serial_recheck_calls == 0

    # 3. Fault injection: speech-bearing `[]` collapse bisects into two direct-EOG empty halves ->
    #    must preserve degraded/empty status (never falsely marked recovered or cached), while a pure
    #    `[音楽]` loop bisecting to empty stays clean.
    audio_40 = np.full(16000 * 40, 0.05, dtype=np.float32)

    class _AllEmptySubchunkEngine:
        def transcribe(self, arr: np.ndarray, prompt: str, **_kw: object) -> SimpleNamespace:
            return SimpleNamespace(text="", truncated_at_cap=False, loop_detected=False, generated_tokens=0)

    speech_collapsed_initial = SimpleNamespace(
        text="[1.44][S01]短い台詞[2.40][5.54][S01]あっ[]もうこんな時間だ[]録画頼んだよ[]",
        truncated_at_cap=False,
        loop_detected=False,
        generated_tokens=50,
    )
    lost_res = transcribe_audio_with_bisect(
        _AllEmptySubchunkEngine(),
        audio_40,
        duration_s=40.0,
        prompt="test",
        max_new_tokens=880,
        initial_out=speech_collapsed_initial,
    )
    assert lost_res["bisected"] is True
    assert lost_res["segments"] == []
    assert lost_res["loop_detected"] is True
    assert lost_res["degraded_ranges"] == [
        {"start": 0.0, "end": 40.0, "reason": "loop_detected", "empty": True}
    ]

    speakerless_collapsed_initial = SimpleNamespace(
        text="[0.56][]電話の会話[]",
        truncated_at_cap=False,
        loop_detected=False,
        generated_tokens=16,
    )
    speakerless_lost_res = transcribe_audio_with_bisect(
        _AllEmptySubchunkEngine(),
        audio_40,
        duration_s=40.0,
        prompt="test",
        max_new_tokens=880,
        initial_out=speakerless_collapsed_initial,
    )
    assert speakerless_lost_res["bisected"] is True
    assert speakerless_lost_res["segments"] == []
    assert speakerless_lost_res["loop_detected"] is True
    assert speakerless_lost_res["degraded_ranges"] == [
        {"start": 0.0, "end": 40.0, "reason": "loop_detected", "empty": True}
    ]

    tag_only_collapsed_initial = SimpleNamespace(
        text="[0.1][S01][]",
        truncated_at_cap=False,
        loop_detected=False,
        generated_tokens=7,
    )
    tag_only_res = transcribe_audio_with_bisect(
        _AllEmptySubchunkEngine(),
        audio_40,
        duration_s=40.0,
        prompt="test",
        max_new_tokens=880,
        initial_out=tag_only_collapsed_initial,
    )
    # Empty-bracket `[]` collapse bisecting to empty must stay degraded (never exempted as silence/non-speech).
    assert tag_only_res["bisected"] is True
    assert tag_only_res["segments"] == []
    assert tag_only_res["loop_detected"] is True
    from asr.moss_spec import has_moss_speech_text

    assert tag_only_res["degraded_ranges"] == [
        {"start": 0.0, "end": 40.0, "reason": "loop_detected", "empty": True}
    ]
    assert has_moss_speech_text("[0.00][音楽][0.40][") is False

    bgm_loop_initial = SimpleNamespace(
        text="".join(f"[{i * 0.5:.2f}][音楽][{i * 0.5 + 0.4:.2f}]" for i in range(10)),
        truncated_at_cap=False,
        loop_detected=True,
        generated_tokens=80,
    )
    bgm_res = transcribe_audio_with_bisect(
        _AllEmptySubchunkEngine(),
        audio_40,
        duration_s=40.0,
        prompt="test",
        max_new_tokens=880,
        initial_out=bgm_loop_initial,
    )
    assert bgm_res["bisected"] is True
    assert bgm_res["segments"] == []
    assert bgm_res["loop_detected"] is False
    assert bgm_res["degraded_ranges"] == []

    # Issue #42 tightened vocalisation check:
    # - High-confidence repeated explicit moans (>=3 turns) bisecting to empty are exempted;
    # - Questions, backchannels (`うん`), mixed dialogue+moan, or single isolated moans are NOT exempted!
    pure_moan_loop = SimpleNamespace(
        text="".join(f"[{i * 0.5:.2f}][S01]あっ[{i * 0.5 + 0.4:.2f}]" for i in range(10)),
        truncated_at_cap=False,
        loop_detected=True,
        generated_tokens=90,
    )
    moan_res = transcribe_audio_with_bisect(
        _AllEmptySubchunkEngine(),
        audio_40,
        duration_s=40.0,
        prompt="test",
        max_new_tokens=880,
        initial_out=pure_moan_loop,
    )
    assert moan_res["bisected"] is True and moan_res["segments"] == [] and moan_res["degraded_ranges"] == []

    for non_exempt_raw in (
        "[0.50][S01]うん？[1.00][1.10][S01]あっ[1.50][1.60][S01]あっ[2.00]",
        "".join(f"[{i * 0.5:.2f}][S01]うん[{i * 0.5 + 0.4:.2f}]" for i in range(6)),
        "[0.50][S01]あっ[1.00][1.10][S01]ちょっと待って[2.00][2.10][S01]あっ[2.50]",
        "[0.50][S01]あっ[1.00]",
    ):
        non_exempt_res = transcribe_audio_with_bisect(
            _AllEmptySubchunkEngine(),
            audio_40,
            duration_s=40.0,
            prompt="test",
            max_new_tokens=880,
            initial_out=SimpleNamespace(
                text=non_exempt_raw,
                truncated_at_cap=False,
                loop_detected=True,
                generated_tokens=60,
            ),
        )
        assert non_exempt_res["degraded_ranges"] == [
            {"start": 0.0, "end": 40.0, "reason": "loop_detected", "empty": True}
        ], non_exempt_raw

    # 4. Parent `_handle_chunk_result` logs diagnostics to both logger and job `on_status`/`.run.log`,
    #    and skips SQLite cache write when speech-bearing bisection ends empty/degraded.
    ws = WorkspacePaths(tmp_path / "diag_log_ws")
    ws.ensure_runtime_dirs()
    snap = SettingsManager(ws).current().with_overrides(ASR_PARALLEL=4, ASR_RESULT_CACHE_ENABLED=1)
    mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
    fake_pair = SimpleNamespace(
        model_path=fake_wav,
        mmproj_path=fake_wav,
        model_sha256="a" * 64,
        mmproj_sha256="b" * 64,
    )
    monkeypatch.setattr(worker_mod, "inspect_local_asr_pair", lambda *_a, **_kw: fake_pair)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(
        worker_mod,
        "require_cuda_gpu",
        lambda *_a, **_kw: GpuDeviceInfo(
            index=0, name="Test Vulkan GPU", total_mb=16384, free_mb=14000, used_mb=2384, backend="vulkan"
        ),
    )

    def _fake_ensure_loaded(*_a: object, **_kw: object) -> object:
        mgr._loaded_parallel = 4
        mgr._loaded_ctx = 24576
        return SimpleNamespace(poll=lambda: None)

    def _fake_send_batch(_proc: object, _payload: dict[str, object], *, on_chunk_done: object, **_kw: object) -> dict[str, object]:
        assert callable(on_chunk_done)
        on_chunk_done(
            {
                "event": "chunk_done",
                "ok": True,
                "item_id": 0,
                "raw_text": "[0.60][S01]救出[2.40]",
                "segments": [{"start": 0.6, "end": 2.4, "speaker": "S01", "text": "救出"}],
                "truncated_at_cap": False,
                "loop_detected": False,
                "generated_tokens": 14,
                "initial_generated_tokens": 0,
                "bisected": False,
                "serial_empty_rechecked": True,
                "degraded_ranges": [],
                "used_enhanced_retry": False,
            }
        )
        on_chunk_done(
            {
                "event": "chunk_done",
                "ok": True,
                "item_id": 1,
                "raw_text": "[1.00][S01]二分[2.00]",
                "segments": [{"start": 1.0, "end": 2.0, "speaker": "S01", "text": "二分"}],
                "truncated_at_cap": False,
                "loop_detected": False,
                "generated_tokens": 22,
                "initial_generated_tokens": 60,
                "bisected": True,
                "degraded_ranges": [],
                "used_enhanced_retry": False,
            }
        )
        on_chunk_done(
            {
                "event": "chunk_done",
                "ok": True,
                "item_id": 2,
                "raw_text": "",
                "segments": [],
                "truncated_at_cap": False,
                "loop_detected": True,
                "generated_tokens": 0,
                "initial_generated_tokens": 50,
                "bisected": True,
                "degraded_ranges": [{"start": 0.0, "end": 30.0, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": False,
            }
        )
        on_chunk_done(
            {
                "event": "chunk_done",
                "ok": True,
                "item_id": 3,
                "raw_text": "",
                "segments": [],
                "truncated_at_cap": False,
                "loop_detected": False,
                "generated_tokens": 0,
                "initial_generated_tokens": 80,
                "bisected": True,
                "degraded_ranges": [],
                "used_enhanced_retry": False,
            }
        )
        return {"event": "batch_done", "ok": True}

    monkeypatch.setattr(mgr, "_ensure_worker_loaded", _fake_ensure_loaded)
    monkeypatch.setattr(mgr, "_send_batch_command", _fake_send_batch)
    monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)

    chunks = [
        AudioChunkSpec(index=0, start_s=0.0, end_s=500.0, wav_path=fake_wav, pcm_sha256="h0", duration_s=500.0),
        AudioChunkSpec(index=1, start_s=500.0, end_s=1000.0, wav_path=fake_wav, pcm_sha256="h1", duration_s=500.0),
        AudioChunkSpec(index=2, start_s=1000.0, end_s=1030.0, wav_path=fake_wav, pcm_sha256="h2", duration_s=30.0),
        AudioChunkSpec(index=3, start_s=1030.0, end_s=1060.0, wav_path=fake_wav, pcm_sha256="h3", duration_s=30.0),
    ]
    status_msgs: list[str] = []
    warn_msgs: list[str] = []
    degraded_out: list[dict[str, Any]] = []
    with caplog.at_level(logging.WARNING, logger="asr.worker"):
        merged = mgr.transcribe_chunks(
            chunks,
            snap,
            on_status=status_msgs.append,
            on_warning=warn_msgs.append,
            out_degraded_ranges=degraded_out,
        )
    assert [s["text"] for s in merged] == ["救出", "二分"]
    assert degraded_out == [{"start": 1000.0, "end": 1030.0, "reason": "loop_detected", "empty": True}]
    assert any("并发空输出已单路复核救回 1 段（vulkan / 4路 / ctx=24576 / tokens=0->14）" in m for m in status_msgs)
    assert any("已通过自动二分恢复 1 段（vulkan / 4路 / ctx=24576 / tokens=60->22）" in m for m in status_msgs)
    assert any("未恢复区间" in m and "vulkan / 4路 / ctx=24576 / tokens=50->0" in m for m in warn_msgs)
    warn_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "recovered via serial recheck (backend=vulkan, parallel=4, n_ctx=24576, initial_tokens=0, gen_tokens=14, segments=1)" in warn_text
    assert "recovered via automatic sub-chunk bisection (backend=vulkan, parallel=4, n_ctx=24576, initial_tokens=60, gen_tokens=22, segments=1)" in warn_text
    # Chunk 2 (degraded/empty) AND Chunk 3 (suspicious empty bisection) must NOT be written into SQLite cache.
    sig = compute_asr_signature(snap, model_sha256="a" * 64, mmproj_sha256="b" * 64)
    with AsrChunkCache(ws.asr_cache_dir) as verify_cache:
        assert verify_cache.get(sig, "h0") == [{"start": 0.6, "end": 2.4, "speaker": "S01", "text": "救出"}]
        assert verify_cache.get(sig, "h1") == [{"start": 1.0, "end": 2.0, "speaker": "S01", "text": "二分"}]
        assert verify_cache.get(sig, "h2") is None
        assert verify_cache.get(sig, "h3") is None

    # 5. Real `_send_batch_command` refreshes activity timeout on `chunk_progress` without counting as `chunk_done`.
    import time as _time

    class _ProgressKeepaliveStdout:
        def __init__(self) -> None:
            self._lines = [
                json.dumps({"event": "chunk_progress", "item_id": i}) + "\n"
                for i in range(5)
            ] + [
                json.dumps({"event": "chunk_done", "ok": True, "item_id": 0, "segments": []}) + "\n",
                json.dumps({"event": "batch_done", "ok": True}) + "\n",
            ]
            self._idx = 0

        def readline(self) -> str:
            if self._idx >= len(self._lines):
                return ""
            if self._idx < 5:
                _time.sleep(0.25)
            line = self._lines[self._idx]
            self._idx += 1
            return line

    fake_proc = SimpleNamespace(
        stdin=io.StringIO(),
        stdout=_ProgressKeepaliveStdout(),
        poll=lambda: None,
    )
    done_events: list[dict[str, Any]] = []
    keepalive_mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
    resp = keepalive_mgr._send_batch_command(
        fake_proc,  # type: ignore[arg-type]
        {"op": "transcribe_batch", "items": []},
        activity_timeout_s=1.0,
        cancel_event=None,
        on_chunk_done=done_events.append,
    )
    assert resp == {"event": "batch_done", "ok": True}
    assert len(done_events) == 1 and done_events[0]["item_id"] == 0


def test_issue42_high_confidence_vocalisation_loop_and_speaker_corrupted_mixed_text() -> None:
    """Issue #42 integrity guard: pure >=3 moan loops exempt; speaker-corrupted/backchannel/question mixed never exempt."""
    from types import SimpleNamespace

    from asr.worker import (
        _initial_output_has_substantive_speech,
        is_high_confidence_vocalisation_loop,
        transcribe_audio_with_bisect,
    )

    # Pure >=3 explicit moan loop -> exempt.
    pure_moans = "[0.10][S01]あん[0.40][S01]あん[0.70][S01]あん[1.00]"
    assert is_high_confidence_vocalisation_loop(pure_moans) is True
    assert _initial_output_has_substantive_speech(pure_moans, duration_s=30.0) is False

    # 3 valid parsed moans PLUS speaker-tag-corrupted real dialogue -> MUST NOT be exempted!
    mixed_corrupted = "[0.10][S01]あん[0.40][S01]あん[0.70][S01]あん[1.20][]助けて[]もうだめ[]"
    assert is_high_confidence_vocalisation_loop(mixed_corrupted) is False
    assert _initial_output_has_substantive_speech(mixed_corrupted, duration_s=30.0) is True

    # Moan mixed with backchannel `うん` inside same cue -> MUST NOT promote `うん` to moan!
    mixed_backchannel = "[0.10][S01]あ、うん、うん[0.50]"
    assert is_high_confidence_vocalisation_loop(mixed_backchannel) is False
    assert _initial_output_has_substantive_speech(mixed_backchannel, duration_s=30.0) is True

    # Question mark or fewer than 3 explicit moans -> MUST NOT be exempted.
    assert is_high_confidence_vocalisation_loop("[0.10][S01]あ？[0.40][S01]あ[0.70][S01]あ") is False
    assert is_high_confidence_vocalisation_loop("[0.10][S01]あん[0.40][S01]あん") is False

    # Fault injection: speaker-corrupted moan+dialogue collapse bisecting to empty MUST record degraded range.
    audio_40 = np.full(16000 * 40, 0.05, dtype=np.float32)

    class _EmptyEngine:
        def transcribe(self, _arr: np.ndarray, _prompt: str, **_kw: object) -> SimpleNamespace:
            return SimpleNamespace(text="", truncated_at_cap=False, loop_detected=False, generated_tokens=0)

    res_mixed = transcribe_audio_with_bisect(
        _EmptyEngine(),
        audio_40,
        duration_s=40.0,
        prompt="test",
        max_new_tokens=880,
        initial_out=SimpleNamespace(
            text=mixed_corrupted,
            truncated_at_cap=False,
            loop_detected=True,
            generated_tokens=40,
        ),
    )
    assert res_mixed["bisected"] is True and res_mixed["segments"] == []
    assert res_mixed["degraded_ranges"] == [
        {"start": 0.0, "end": 40.0, "reason": "loop_detected", "empty": True}
    ]

    res_pure = transcribe_audio_with_bisect(
        _EmptyEngine(),
        audio_40,
        duration_s=40.0,
        prompt="test",
        max_new_tokens=880,
        initial_out=SimpleNamespace(
            text=pure_moans,
            truncated_at_cap=False,
            loop_detected=True,
            generated_tokens=40,
        ),
    )
    assert res_pure["bisected"] is True and res_pure["segments"] == []
    assert res_pure["degraded_ranges"] == []


def test_issue43_unified_non_speech_loop_and_degraded_tolerance_modes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Issue #43: unified parent+leaf non-speech loop check & `ASR_DEGRADED_TOLERANCE` (strict/auto/relaxed)."""
    from types import SimpleNamespace

    from asr import worker as worker_mod
    from asr.chunking import AudioChunkSpec
    from asr.worker import (
        is_high_confidence_non_speech_loop,
        transcribe_audio_with_bisect,
    )
    from core.errors import AppError
    from core.gpu import GpuCoordinator, GpuDeviceInfo
    from core.paths import WorkspacePaths
    from core.settings import SettingsManager

    # 1. Truth table for `is_high_confidence_non_speech_loop` across parent & leaf.
    music_loop = "".join(f"[{i * 1.0:.2f}][音楽][{i * 1.0 + 0.5:.2f}]" for i in range(1, 10))
    moan_loop = "[0.10][S01]あん[0.40][S01]あん[0.70][S01]あん[1.00]"
    moan_no_spk = "[0.10]あん[0.40]あん[0.70]あん"
    unknown_tag_loop = "".join(f"[{i * 1.0:.2f}][weird_tag][{i * 1.0 + 0.5:.2f}]" for i in range(1, 10))
    inaudible_loop = "".join(f"[{i * 1.0:.2f}][inaudible][{i * 1.0 + 0.5:.2f}]" for i in range(1, 10))
    empty_bracket_loop = "".join(f"[{i * 1.0:.2f}][S01][]" for i in range(1, 10))
    mixed_dialogue = "[0.10][S01][音楽][0.50][S01]おはよう[1.20]"

    assert is_high_confidence_non_speech_loop(music_loop) is True
    assert is_high_confidence_non_speech_loop(moan_loop) is True
    assert is_high_confidence_non_speech_loop(moan_no_spk) is True
    assert is_high_confidence_non_speech_loop(unknown_tag_loop) is False
    assert is_high_confidence_non_speech_loop(inaudible_loop) is False
    assert is_high_confidence_non_speech_loop(empty_bracket_loop) is False
    assert is_high_confidence_non_speech_loop(mixed_dialogue) is False
    assert is_high_confidence_non_speech_loop("") is False

    # Leaf sub-chunk (`duration_s=20.0 <= min_split_duration_s`): looping pure `[音楽]` or speakerless
    # pure moans must be exempted from `degraded_ranges` while keeping `loop_detected=True` (no caching),
    # whereas `[inaudible]`, unknown tags, `[]`, and pure `truncated_at_cap` stay degraded!
    audio_20 = np.full(16000 * 20, 0.04, dtype=np.float32)

    class _ConstantEngine:
        def __init__(self, text: str, *, loop: bool = True, trunc: bool = False) -> None:
            self._out = SimpleNamespace(
                text=text, truncated_at_cap=trunc, loop_detected=loop, generated_tokens=80
            )

        def transcribe(self, *_a: object, **_kw: object) -> SimpleNamespace:
            return self._out

    for exempt_txt in (music_loop, moan_no_spk):
        leaf_res = transcribe_audio_with_bisect(
            _ConstantEngine(exempt_txt, loop=True, trunc=False),
            audio_20,
            duration_s=20.0,
            prompt="test",
            max_new_tokens=440,
        )
        assert leaf_res["segments"] == []
        assert leaf_res["loop_detected"] is True
        assert leaf_res["degraded_ranges"] == []

    for non_exempt_txt, l_flag, t_flag in (
        (inaudible_loop, True, False),
        (unknown_tag_loop, True, False),
        (empty_bracket_loop, True, False),
        (music_loop, False, True),  # Pure token-cap truncation without loop_hit stays degraded!
    ):
        leaf_res = transcribe_audio_with_bisect(
            _ConstantEngine(non_exempt_txt, loop=l_flag, trunc=t_flag),
            audio_20,
            duration_s=20.0,
            prompt="test",
            max_new_tokens=440,
        )
        assert len(leaf_res["degraded_ranges"]) == 1
        assert leaf_res["degraded_ranges"][0]["empty"] is True

    # Parent bisect-to-empty: `[inaudible]`, unknown tags, and `[]` must NOT be exempted!
    audio_40 = np.full(16000 * 40, 0.04, dtype=np.float32)
    empty_sub_eng = _ConstantEngine("", loop=False, trunc=False)
    for bad_parent_txt in (inaudible_loop, unknown_tag_loop, empty_bracket_loop):
        parent_res = transcribe_audio_with_bisect(
            empty_sub_eng,
            audio_40,
            duration_s=40.0,
            prompt="test",
            max_new_tokens=880,
            initial_out=SimpleNamespace(
                text=bad_parent_txt, truncated_at_cap=False, loop_detected=True, generated_tokens=60
            ),
        )
        assert parent_res["bisected"] is True and parent_res["segments"] == []
        assert len(parent_res["degraded_ranges"]) == 1 and parent_res["degraded_ranges"][0]["empty"] is True

    # 2. `ASR_DEGRADED_TOLERANCE` modes: strict (0%/0s), auto (5%/300s), relaxed (20%/360s).
    ws = WorkspacePaths(tmp_path / "tol_ws")
    ws.ensure_runtime_dirs()
    base_snap = SettingsManager(ws).current()
    assert base_snap.asr_degraded_tolerance == "auto"

    fake_wav = tmp_path / "tol.wav"
    fake_wav.write_bytes(b"RIFF" + b"\x00" * 64)
    fake_gpu = GpuDeviceInfo(
        index=0, name="RTX 4090", total_mb=24576, free_mb=22000, used_mb=2576, backend="cuda", compute_cap="8.9"
    )
    monkeypatch.setattr(worker_mod, "require_cuda_gpu", lambda **_kw: fake_gpu)
    monkeypatch.setattr(worker_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path)
    monkeypatch.setattr(
        worker_mod,
        "ensure_asr_model_pair",
        lambda *_a, **_kw: SimpleNamespace(
            model_path=fake_wav, mmproj_path=fake_wav, model_sha256="a" * 64, mmproj_sha256="b" * 64
        ),
    )

    def _run_with_tolerance(tol: str, total_s: float, degraded_empty_s: float) -> list[dict[str, Any]]:
        snap = base_snap.with_overrides(ASR_DEGRADED_TOLERANCE=tol, ASR_RESULT_CACHE_ENABLED="0", ASR_PARALLEL="1")
        mgr = worker_mod.AsrWorkerManager(ws, gpu=GpuCoordinator())
        monkeypatch.setattr(mgr, "_ensure_worker_loaded", lambda *_a, **_kw: SimpleNamespace(poll=lambda: None))
        monkeypatch.setattr(mgr, "_schedule_idle_shutdown", lambda *_a, **_kw: None)

        call_n = [0]

        def _fake_send(_proc: Any, _payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            idx = call_n[0]
            call_n[0] += 1
            if idx == 0:
                return {
                    "ok": True,
                    "segments": [{"start": 1.0, "end": 3.0, "speaker": "S01", "text": "正常対話"}],
                    "truncated_at_cap": False,
                    "loop_detected": False,
                    "generated_tokens": 12,
                    "bisected": False,
                    "degraded_ranges": [],
                    "used_enhanced_retry": False,
                }
            return {
                "ok": True,
                "segments": [],
                "truncated_at_cap": False,
                "loop_detected": True,
                "generated_tokens": 40,
                "bisected": True,
                "degraded_ranges": [{"start": 0.0, "end": degraded_empty_s, "reason": "loop_detected", "empty": True}],
                "used_enhanced_retry": False,
            }

        monkeypatch.setattr(mgr, "_send_command", _fake_send)
        ok_dur = max(10.0, total_s - degraded_empty_s)
        chunks = [
            AudioChunkSpec(index=0, start_s=0.0, end_s=ok_dur, wav_path=fake_wav, pcm_sha256="c0", duration_s=ok_dur),
            AudioChunkSpec(index=1, start_s=ok_dur, end_s=ok_dur + degraded_empty_s, wav_path=fake_wav, pcm_sha256="c1", duration_s=degraded_empty_s),
        ]
        return mgr.transcribe_chunks(chunks, snap)

    # `strict` fails even on 10s degraded empty and suggests `relaxed`.
    with pytest.raises(AppError) as exc_strict:
        _run_with_tolerance("strict", 3600.0, 10.0)
    assert exc_strict.value.code == "ASR_CHUNK_FAILED"
    assert "ASR_DEGRADED_TOLERANCE" in exc_strict.value.user_message and "relaxed" in exc_strict.value.user_message

    # `auto` passes 60s on 20min, fails 90s on 20min (suggesting `relaxed`), passes 300s on 2h, fails 301s on 2h.
    assert len(_run_with_tolerance("auto", 1200.0, 60.0)) == 1
    with pytest.raises(AppError) as exc_auto_20m:
        _run_with_tolerance("auto", 1200.0, 90.0)
    assert "ASR_DEGRADED_TOLERANCE" in exc_auto_20m.value.user_message
    assert len(_run_with_tolerance("auto", 7200.0, 300.0)) == 1
    with pytest.raises(AppError):
        _run_with_tolerance("auto", 7200.0, 301.0)

    # `relaxed` passes 240s on 20min and 360s on 2h, fails 361s on 2h.
    assert len(_run_with_tolerance("relaxed", 1200.0, 240.0)) == 1
    assert len(_run_with_tolerance("relaxed", 7200.0, 360.0)) == 1
    with pytest.raises(AppError):
        _run_with_tolerance("relaxed", 7200.0, 361.0)

    # 3. P1-1: Leaf enhanced retry returning empty EOG or pure `[音楽]` loop must NEVER erase
    #    initial non-exempt speech/collapse evidence!
    class _SequenceEngine:
        def __init__(self, outs: list[SimpleNamespace]) -> None:
            self._outs = list(outs)

        def transcribe(self, *_a: object, **_kw: object) -> SimpleNamespace:
            return self._outs.pop(0)

    corrupt_initial = SimpleNamespace(
        text="[0.56][]電話の会話[]", truncated_at_cap=False, loop_detected=True, generated_tokens=30
    )
    for retry_out in (
        SimpleNamespace(text="", truncated_at_cap=False, loop_detected=False, generated_tokens=0),
        SimpleNamespace(text=music_loop, truncated_at_cap=False, loop_detected=True, generated_tokens=50),
    ):
        res_leaf_loss = transcribe_audio_with_bisect(
            _SequenceEngine([corrupt_initial, retry_out]),
            audio_20,
            duration_s=20.0,
            prompt="test",
            max_new_tokens=440,
        )
        assert res_leaf_loss["used_enhanced_retry"] is True
        assert res_leaf_loss["segments"] == []
        assert res_leaf_loss["loop_detected"] is True
        assert len(res_leaf_loss["degraded_ranges"]) == 1
        assert res_leaf_loss["degraded_ranges"][0]["empty"] is True

    # 4. P2-3: `ASR_DEGRADED_TOLERANCE` case-insensitive normalization & CLI invalid-value rejection.
    import cli as cli_mod

    assert base_snap.with_overrides(ASR_DEGRADED_TOLERANCE="Strict").asr_degraded_tolerance == "strict"
    assert base_snap.with_overrides(ASR_DEGRADED_TOLERANCE="Relaxed").asr_degraded_tolerance == "relaxed"
    assert cli_mod._parse_set_pairs(["ASR_DEGRADED_TOLERANCE=Strict"]) == {"ASR_DEGRADED_TOLERANCE": "strict"}
    assert cli_mod._parse_set_pairs(["ASR_DEGRADED_TOLERANCE=Relaxed"]) == {"ASR_DEGRADED_TOLERANCE": "relaxed"}
    with pytest.raises(cli_mod._CliUsageError) as bad_tol:
        cli_mod._parse_set_pairs(["ASR_DEGRADED_TOLERANCE=strcit"])
    assert bad_tol.value.code == "INVALID_ARGS" and bad_tol.value.exit_code == 2


def test_asr_worker_crash_diagnostics_ptx_oom_and_exit_code(tmp_path: Path) -> None:
    import io

    from asr.worker import AsrWorkerManager
    from core.errors import AppError, FatalCudaError
    from core.gpu import GpuCoordinator
    from core.paths import WorkspacePaths

    ws = WorkspacePaths(tmp_path / "worker_crash_diag_ws")
    ws.ensure_runtime_dirs()
    mgr = AsrWorkerManager(ws, GpuCoordinator())
    log_path = ws.logs_dir / "asr-worker-test.log"
    mgr._worker_log_path = log_path

    class _FakeCrashedProc:
        def __init__(self, final_code: int | None) -> None:
            self.stdin = io.StringIO()
            self.stdout = io.StringIO("")  # Immediate EOF simulating native ggml_abort()
            self._final_code = final_code
            self._polled = False

        def poll(self) -> int | None:
            # First poll returns None (Windows pipe-close race before process exit finishes).
            return self._final_code if self._polled else None

        def wait(self, timeout: float | None = None) -> int | None:
            del timeout
            self._polled = True
            return self._final_code

    # 1. CUDA PTX unsupported toolchain in worker log -> actionable NVIDIA driver update error.
    log_path.write_text(
        "[llama.cpp] ggml_cuda_compute_forward: IM2COL failed\n"
        "[llama.cpp] CUDA error: the provided PTX was compiled with an unsupported toolchain.\n",
        encoding="utf-8",
    )
    err_ptx = mgr._build_worker_crash_error(_FakeCrashedProc(3))  # type: ignore[arg-type]
    assert isinstance(err_ptx, FatalCudaError)
    assert err_ptx.code == "CUDA_FATAL"
    assert "NVIDIA 显卡驱动版本过旧" in err_ptx.user_message
    assert "vulkan" in err_ptx.user_message

    # 2. OOM in worker log -> structured OUT_OF_MEMORY instead of generic CUDA_FATAL.
    log_path.write_text("[llama.cpp] CUDA error: out of memory\n", encoding="utf-8")
    err_oom = mgr._build_worker_crash_error(_FakeCrashedProc(3))  # type: ignore[arg-type]
    assert isinstance(err_oom, AppError)
    assert err_oom.code == "OUT_OF_MEMORY"

    # 3. Generic native crash with initial poll()==None waits briefly and reports real NTSTATUS exit code.
    log_path.write_text("[llama.cpp] unexpected native abort\n", encoding="utf-8")
    err_gen = mgr._build_worker_crash_error(_FakeCrashedProc(-1073741819))  # type: ignore[arg-type]
    assert isinstance(err_gen, FatalCudaError)
    assert "STATUS_ACCESS_VIOLATION" in err_gen.user_message
    assert "running" not in err_gen.user_message

    # 4. P1: Historical recovered OOM in worker log MUST NOT mask a subsequent fatal NTSTATUS
    #    (or any crash outside the current command's newly appended log bytes).
    log_path.write_text("[llama.cpp] CUDA error: out of memory (recovered via fallback)\n", encoding="utf-8")
    old_offset = mgr._current_worker_log_offset()
    # 4a. Fatal NTSTATUS (0xC0000005) overrides even an OOM within the same log slice -> stays CUDA_FATAL.
    err_nt_with_oom = mgr._build_worker_crash_error(_FakeCrashedProc(-1073741819), log_offset=0)  # type: ignore[arg-type]
    assert isinstance(err_nt_with_oom, FatalCudaError)
    assert err_nt_with_oom.code == "CUDA_FATAL"
    assert "STATUS_ACCESS_VIOLATION" in err_nt_with_oom.user_message
    # 4b. Non-NTSTATUS crash after old_offset ignores historical OOM before old_offset.
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("[llama.cpp] later non-oom abort\n")
    err_scoped = mgr._build_worker_crash_error(_FakeCrashedProc(3), log_offset=old_offset)  # type: ignore[arg-type]
    assert isinstance(err_scoped, FatalCudaError)
    assert err_scoped.code == "CUDA_FATAL"

    # 5. P2: When wait() still cannot retrieve an exit code (None), never show misleading `退出状态：running`.
    err_unknown = mgr._build_worker_crash_error(_FakeCrashedProc(None), log_offset=mgr._current_worker_log_offset())  # type: ignore[arg-type]
    assert isinstance(err_unknown, FatalCudaError)
    assert "暂未获取退出码" in err_unknown.user_message
    assert "running" not in err_unknown.user_message


def test_moss_engine_transcribe_batch_dynamic_enqueue() -> None:
    """`MossGgmlEngine.transcribe_batch` refills freed KV slots with follow-up items returned by `on_item_done`."""
    import ctypes

    from asr.moss_ggml_engine import MossBatchItem, MossDecodeOutput, MossGgmlEngine

    assert MossGgmlEngine.supports_dynamic_enqueue is True

    # 1. Concurrent pool path (`base_n_seq_max=2`, `kv_unified=True`) + oversized tail follow-up.
    eog_tok = 99
    logits_buf = (ctypes.c_float * 128)()

    class _FakeLlama:
        def __init__(self) -> None:
            self.seq_steps: dict[int, int] = {}
            self.batch_seq_ids: list[int] = []
            self.decode_active_batches: list[list[int]] = []

        def llama_get_memory(self, _ctx: object) -> object:
            return object()

        def llama_memory_clear(self, _mem: object, _data: bool) -> None:
            self.seq_steps.clear()

        def llama_memory_seq_rm(self, _mem: object, seq_id: int, _p0: int, _p1: int) -> bool:
            self.seq_steps.pop(int(seq_id), None)
            return True

        def llama_batch_ext_clear(self, _batch: object) -> None:
            self.batch_seq_ids.clear()

        def llama_batch_ext_add_token(self, _batch: object, seq_id: int, _tok: int) -> int:
            idx = len(self.batch_seq_ids)
            self.batch_seq_ids.append(int(seq_id))
            return idx

        def llama_batch_ext_set_pos(self, _batch: object, _idx: int, _pos: object) -> None:
            return None

        def llama_batch_ext_set_output_logits(self, _batch: object, _idx: int, _flag: bool) -> None:
            return None

        def llama_process(self, _ctx: object, _ptype: int, _batch: object) -> int:
            self.decode_active_batches.append(list(self.batch_seq_ids))
            return 0

        def llama_get_logits_ith(self, _ctx: object, idx: int) -> object:
            seq_id = self.batch_seq_ids[idx]
            step = self.seq_steps.get(seq_id, 0) + 1
            self.seq_steps[seq_id] = step
            arr = np.ctypeslib.as_array(logits_buf, shape=(128,))
            arr.fill(-5.0)
            # Slot finishing on step 1 vs step 2 forces staggered completion across slots.
            arr[eog_tok if step >= 2 else (10 + seq_id)] = 5.0
            return ctypes.cast(logits_buf, ctypes.POINTER(ctypes.c_float))

        def llama_vocab_is_eog(self, _vocab: object, tok: int) -> bool:
            return int(tok) == eog_tok

    class _FakeEncoder:
        def encode_audio(self, audio: np.ndarray) -> np.ndarray:
            n_frames = max(1, int(len(audio) // 1600))
            return np.zeros((n_frames, 4), dtype=np.float32)

    engine = MossGgmlEngine.__new__(MossGgmlEngine)
    fake_l = _FakeLlama()
    engine.l = fake_l  # type: ignore[assignment]
    engine.ctx = object()
    engine.vocab = object()
    engine.batch_ext = object()
    engine.encoder = _FakeEncoder()  # type: ignore[assignment]
    engine.n_vocab = 128
    engine.base_n_seq_max = 2
    engine.n_seq_max = 2
    engine.base_n_ctx = 4096
    engine.n_ctx = 4096
    engine.max_n_ctx = 16384
    engine.base_kv_unified = True
    engine.kv_unified = True
    engine.exempt_mask = np.zeros(128, dtype=bool)
    engine._tokenize_prompt_wrapper = lambda _p: ([1, 2], [3])  # type: ignore[method-assign]
    engine._interleave_audio_and_markers = lambda emb: (emb, [])  # type: ignore[method-assign]
    engine._collect_prompt_seen = lambda _b, _a, _n: []  # type: ignore[method-assign]
    engine.detokenize = lambda ids, skip_special=True: f"toks:{len(ids)}"  # type: ignore[method-assign]

    prefilled_items: list[tuple[int, int]] = []
    prefill_counter = {"n": 0}

    def _fake_prefill(
        seq_id: int,
        before_ids: list[int],
        after_ids: list[int],
        merged_audio: np.ndarray | None,
        _fallback: list[tuple[str, object]],
        *,
        clear_all: bool = False,
    ) -> tuple[np.ndarray, int]:
        del clear_all
        prefill_counter["n"] += 1
        n_tok = len(before_ids) + (int(merged_audio.shape[0]) if merged_audio is not None else 0) + len(after_ids)
        prefilled_items.append((int(seq_id), n_tok))
        # Make seq_id 0 finish 1 step earlier on first prefill so slot 0 refills while slot 1 is still active.
        fake_l.seq_steps[int(seq_id)] = 1 if prefill_counter["n"] == 1 else 0
        arr = np.full(128, -5.0, dtype=np.float32)
        arr[20 + int(seq_id)] = 5.0
        return arr, n_tok

    engine._prefill_prepared_seq = _fake_prefill  # type: ignore[method-assign]

    serial_oversized_calls: list[int] = []

    def _fake_transcribe(audio: np.ndarray, prompt: str, **kw: object) -> MossDecodeOutput:
        del prompt, kw
        serial_oversized_calls.append(int(len(audio)))
        return MossDecodeOutput(
            text=f"serial:{len(audio)}",
            token_ids=[1],
            prompt_tokens=10,
            generated_tokens=1,
            truncated_at_cap=False,
            encode_s=0.0,
            prefill_s=0.0,
            decode_s=0.0,
            loop_detected=False,
        )

    engine.transcribe = _fake_transcribe  # type: ignore[method-assign]

    done_order: list[int] = []
    short_wav = np.zeros(1600 * 4, dtype=np.float32)
    oversized_wav = np.zeros(16000 * 400, dtype=np.float32)

    def _on_done(item_id: int, _out: MossDecodeOutput) -> list[MossBatchItem]:
        done_order.append(item_id)
        if item_id == 0:
            # First active slot finishes while item 1 is still decoding -> push two follow-up halves.
            return [
                MossBatchItem(item_id=10, prompt="p", max_new_tokens=8, audio_16k=short_wav),
                MossBatchItem(item_id=11, prompt="p", max_new_tokens=8, audio_16k=short_wav),
            ]
        if item_id == 11:
            # Final active slot finishes -> push one more follow-up to prove `while active:` keeps running.
            return [
                MossBatchItem(item_id=12, prompt="p", max_new_tokens=8, audio_16k=short_wav),
            ]
        if item_id == 2:
            # Oversized item decoded serially at the tail -> push follow-up into `oversized_q`.
            return [
                MossBatchItem(item_id=20, prompt="p", max_new_tokens=8, audio_16k=short_wav),
            ]
        return []

    results = engine.transcribe_batch(
        [
            MossBatchItem(item_id=0, prompt="p", max_new_tokens=8, audio_16k=short_wav),
            MossBatchItem(item_id=1, prompt="p", max_new_tokens=8, audio_16k=short_wav),
            MossBatchItem(item_id=2, prompt="p", max_new_tokens=8, audio_16k=oversized_wav),
        ],
        on_item_done=_on_done,
    )
    assert set(results.keys()) == {0, 1, 2, 10, 11, 12, 20}
    # Item 10 must start while item 1 is still active (two concurrent slots decoded together >= 2 steps).
    assert sum(1 for batch in fake_l.decode_active_batches if len(batch) == 2) >= 2
    # Item 20 (follow-up from oversized item 2) executed serially right after item 2.
    assert serial_oversized_calls == [len(oversized_wav), len(short_wav)]
    assert done_order[-2:] == [2, 20]

    # 2. Serial branch (`base_n_seq_max=1`) also executes prepended follow-ups depth-first.
    engine.base_n_seq_max = 1
    serial_done: list[int] = []

    def _on_serial_done(item_id: int, _out: MossDecodeOutput) -> list[MossBatchItem]:
        serial_done.append(item_id)
        if item_id == 0:
            return [
                MossBatchItem(item_id=100, prompt="p", max_new_tokens=8, audio_16k=short_wav),
                MossBatchItem(item_id=101, prompt="p", max_new_tokens=8, audio_16k=short_wav),
            ]
        return []

    serial_res = engine.transcribe_batch(
        [MossBatchItem(item_id=0, prompt="p", max_new_tokens=8, audio_16k=short_wav)],
        on_item_done=_on_serial_done,
    )
    assert serial_done == [0, 100, 101]
    assert set(serial_res.keys()) == {0, 100, 101}


def test_worker_stdio_concurrent_bisect_and_longest_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`run_worker_stdio_loop` sorts longest-first, bisects concurrently inside `transcribe_batch`, and matches serial bisect."""
    import io
    import json
    from collections import deque
    from collections.abc import Callable
    from types import SimpleNamespace

    from asr import moss_ggml_engine as engine_mod
    from asr import worker as worker_mod
    from asr.moss_ggml_engine import MossBatchItem
    from asr.worker import _ConcurrentBisectCoordinator, transcribe_audio_with_bisect
    from core import media as media_mod

    wav_by_dur: dict[str, np.ndarray] = {}
    for dur in (15, 30, 60, 120):
        p = tmp_path / f"chunk_{dur}s.wav"
        p.write_bytes(b"RIFF")
        # Plant low-energy quiet windows near 50% and 75% so level-1 & level-2 split points are deterministic.
        arr = np.full(16000 * dur, 0.05, dtype=np.float32)
        for frac in (0.5, 0.75):
            center = int(len(arr) * frac)
            arr[max(0, center - 2400) : min(len(arr), center + 2400)] = 0.0001
        wav_by_dur[str(p)] = arr

    monkeypatch.setattr(
        media_mod,
        "load_wav_16k_float32",
        lambda path, **_kw: wav_by_dur[str(path)].copy(),
    )

    submitted_initial_ids: list[int] = []
    batch_decoded_ids: list[int] = []
    serial_transcribe_calls: list[dict[str, object]] = []

    class _FakeDynamicBatchEngine:
        supports_dynamic_enqueue: bool = True

        def __init__(self, **kw: object) -> None:
            self.base_n_seq_max = int(kw.get("n_seq_max", 4))  # type: ignore[arg-type]
            self.base_n_ctx = int(kw.get("n_ctx", 24576))  # type: ignore[arg-type]
            self.base_kv_unified = bool(kw.get("kv_unified", True))

        def transcribe_batch(
            self,
            items: list[MossBatchItem],
            *,
            on_item_done: object = None,
        ) -> dict[int, SimpleNamespace]:
            assert callable(on_item_done)
            submitted_initial_ids.extend(it.item_id for it in items)
            pending: deque[MossBatchItem] = deque(items)
            out_map: dict[int, SimpleNamespace] = {}

            while pending:
                it = pending.popleft()
                batch_decoded_ids.append(it.item_id)
                audio = it.audio_16k if it.audio_16k is not None else it.audio_loader()  # type: ignore[misc]
                dur = len(audio) / 16000.0
                if it.item_id == 0:
                    out = SimpleNamespace(
                        text="[1.00][S01]通常台詞[3.00]",
                        truncated_at_cap=False,
                        loop_detected=False,
                        generated_tokens=12,
                    )
                elif it.item_id == 1:
                    # 120s root hits loop -> bisects into two ~60s halves inside the live pool.
                    out = SimpleNamespace(
                        text="[0.10][S01][]",
                        truncated_at_cap=False,
                        loop_detected=True,
                        generated_tokens=95,
                    )
                elif it.item_id == 2:
                    # 60s clean empty output -> must still go through single-slot serial empty recheck!
                    out = SimpleNamespace(
                        text="",
                        truncated_at_cap=False,
                        loop_detected=False,
                        generated_tokens=0,
                    )
                elif it.item_id == 3:
                    # 15s root (<= 20s) hits empty loop -> concurrent enhanced leaf retry inside pool.
                    out = SimpleNamespace(
                        text="[0.10][S01][]",
                        truncated_at_cap=False,
                        loop_detected=True,
                        generated_tokens=40,
                    )
                elif it.repetition_penalty >= worker_mod._LEAF_RETRY_MIN_REPETITION_PENALTY:
                    assert it.recent_repeat_penalty >= worker_mod._LEAF_RETRY_MIN_RECENT_REPEAT_PENALTY
                    out = SimpleNamespace(
                        text="[0.50][S01]強化リトライ成功[2.00]",
                        truncated_at_cap=False,
                        loop_detected=False,
                        generated_tokens=15,
                    )
                elif dur > 45.0:
                    # First ~60s half succeeds; second ~60s half hits token cap and bisects again!
                    if it.item_id == 4:
                        out = SimpleNamespace(
                            text="[2.00][S01]前半復旧[5.00]",
                            truncated_at_cap=False,
                            loop_detected=False,
                            generated_tokens=18,
                        )
                    else:
                        out = SimpleNamespace(
                            text="[1.00][S01]後半途中[4.00]",
                            truncated_at_cap=True,
                            loop_detected=False,
                            generated_tokens=30,
                        )
                else:
                    out = SimpleNamespace(
                        text=f"[1.00][S01]細分化{it.item_id}[2.50]",
                        truncated_at_cap=False,
                        loop_detected=False,
                        generated_tokens=10,
                    )
                out_map[it.item_id] = out
                extra = on_item_done(it.item_id, out)
                if extra:
                    # Deliberately deliver right child before left child on first split to verify order-independence.
                    follow_ups = list(extra)
                    if it.item_id == 1 and len(follow_ups) == 2:
                        follow_ups = [follow_ups[1], follow_ups[0]]
                    for nxt in reversed(follow_ups):
                        pending.appendleft(nxt)
            return out_map

        def transcribe(self, arr: np.ndarray, prompt: str, **kw: object) -> SimpleNamespace:
            serial_transcribe_calls.append({"len": len(arr), "prompt": prompt, **kw})
            return SimpleNamespace(
                text="[0.80][S01]単路空復核で救出[2.20]",
                truncated_at_cap=False,
                loop_detected=False,
                generated_tokens=14,
            )

        def close(self) -> None:
            return None

    items_json = [
        {"item_id": 0, "wav_path": str(tmp_path / "chunk_30s.wav"), "duration_s": 30.0, "max_new_tokens": 660},
        {"item_id": 1, "wav_path": str(tmp_path / "chunk_120s.wav"), "duration_s": 120.0, "max_new_tokens": 2640},
        {"item_id": 2, "wav_path": str(tmp_path / "chunk_60s.wav"), "duration_s": 60.0, "max_new_tokens": 1320},
        {"item_id": 3, "wav_path": str(tmp_path / "chunk_15s.wav"), "duration_s": 15.0, "max_new_tokens": 330},
    ]
    stdin_lines = "\n".join(
        [
            json.dumps(
                {
                    "op": "load",
                    "runtime_dir": str(tmp_path),
                    "model_path": str(tmp_path / "chunk_30s.wav"),
                    "mmproj_path": str(tmp_path / "chunk_30s.wav"),
                    "n_seq_max": 4,
                    "n_ctx": 24576,
                    "kv_unified": True,
                }
            ),
            json.dumps({"op": "transcribe_batch", "prompt": "test", "items": items_json}),
            json.dumps({"op": "shutdown"}),
        ]
    ) + "\n"
    out_buf = io.StringIO()
    monkeypatch.setattr(engine_mod, "MossGgmlEngine", _FakeDynamicBatchEngine)
    monkeypatch.setattr(worker_mod.sys, "stdin", io.StringIO(stdin_lines))
    monkeypatch.setattr(worker_mod.sys, "stdout", out_buf)
    assert worker_mod.run_worker_stdio_loop() == 0

    # 1. Longest-duration-first initial dispatch: 120s (1) -> 60s (2) -> 30s (0) -> 15s (3).
    assert submitted_initial_ids == [1, 2, 0, 3]
    # 2. Only the clean empty chunk (item 2) hit serial `transcribe`; bisection & leaf retry ran inside `transcribe_batch`.
    assert len(serial_transcribe_calls) == 1
    assert serial_transcribe_calls[0]["len"] == 16000 * 60
    assert any(iid >= 4 for iid in batch_decoded_ids)

    events = [json.loads(ln) for ln in out_buf.getvalue().splitlines() if ln.strip()]
    done_by_id = {ev["item_id"]: ev for ev in events if ev.get("event") == "chunk_done"}
    assert set(done_by_id.keys()) == {0, 1, 2, 3}

    assert done_by_id[0]["bisected"] is False
    assert [s["text"] for s in done_by_id[0]["segments"]] == ["通常台詞"]

    # Item 1: 120s -> left ~60s (1 seg) + right ~60s -> two ~30s leaves (2 segs), merged in chronological order!
    assert done_by_id[1]["bisected"] is True
    assert done_by_id[1]["initial_generated_tokens"] == 95
    assert done_by_id[1]["generated_tokens"] == 18 + 10 + 10
    assert done_by_id[1]["degraded_ranges"] == []
    assert [s["text"] for s in done_by_id[1]["segments"]] == ["前半復旧", "細分化6", "細分化7"]
    assert done_by_id[1]["segments"][0]["start"] == pytest.approx(2.0, abs=0.01)
    assert done_by_id[1]["segments"][1]["start"] == pytest.approx(61.0, abs=0.5)
    assert done_by_id[1]["segments"][2]["start"] == pytest.approx(91.0, abs=0.5)

    # Item 2: preserved single-slot serial empty recheck.
    assert done_by_id[2]["serial_empty_rechecked"] is True
    assert done_by_id[2]["initial_generated_tokens"] == 0
    assert [s["text"] for s in done_by_id[2]["segments"]] == ["単路空復核で救出"]

    # Item 3: 15s looping root ran concurrent enhanced leaf retry cleanly.
    assert done_by_id[3]["bisected"] is False
    assert done_by_id[3]["used_enhanced_retry"] is True
    assert done_by_id[3]["initial_generated_tokens"] == 40
    assert done_by_id[3]["generated_tokens"] == 40 + 15
    assert done_by_id[3]["degraded_ranges"] == []
    assert [s["text"] for s in done_by_id[3]["segments"]] == ["強化リトライ成功"]

    # 3. Bit-exact parity between `_ConcurrentBisectCoordinator` and `transcribe_audio_with_bisect`
    #    across speech-collapse loss, exempt non-speech loops, and failing enhanced leaf retries.
    audio_40 = wav_by_dur[str(tmp_path / "chunk_60s.wav")][: 16000 * 40].copy()
    audio_15 = wav_by_dur[str(tmp_path / "chunk_15s.wav")].copy()
    music_loop = "".join(f"[{i * 0.5:.2f}][音楽][{i * 0.5 + 0.4:.2f}]" for i in range(10))

    parity_cases = [
        (
            "speech_collapse_to_empty",
            audio_40,
            40.0,
            SimpleNamespace(text="[0.56][S01]録画頼んだよ[]", truncated_at_cap=False, loop_detected=True, generated_tokens=42),
            lambda _arr, _rep: SimpleNamespace(text="", truncated_at_cap=False, loop_detected=False, generated_tokens=0),
        ),
        (
            "exempt_music_loop_to_empty",
            audio_40,
            40.0,
            SimpleNamespace(text=music_loop, truncated_at_cap=False, loop_detected=True, generated_tokens=80),
            lambda _arr, _rep: SimpleNamespace(text="", truncated_at_cap=False, loop_detected=False, generated_tokens=0),
        ),
        (
            "leaf_retry_fails_preserves_initial_loss",
            audio_15,
            15.0,
            SimpleNamespace(text="[0.10][S01]録画[]", truncated_at_cap=False, loop_detected=True, generated_tokens=25),
            lambda _arr, rep: SimpleNamespace(
                text="" if rep >= 1.25 else "[0.10][S01]録画[]",
                truncated_at_cap=False,
                loop_detected=False if rep >= 1.25 else True,
                generated_tokens=0 if rep >= 1.25 else 25,
            ),
        ),
    ]

    class _SerialParityEngine:
        def __init__(self, fn: Callable[[np.ndarray, float], SimpleNamespace]) -> None:
            self._fn = fn

        def transcribe(self, sub_arr: np.ndarray, _prompt: str, **kw: object) -> SimpleNamespace:
            return self._fn(sub_arr, float(kw["repetition_penalty"]))  # type: ignore[arg-type]

    for case_name, arr, dur_s, initial_out, responder in parity_cases:
        expected = transcribe_audio_with_bisect(
            _SerialParityEngine(responder),
            arr,
            duration_s=dur_s,
            prompt="test",
            max_new_tokens=int(dur_s * 22),
            initial_out=initial_out,
        )
        expected["initial_generated_tokens"] = int(initial_out.generated_tokens)

        captured: dict[int, dict[str, object]] = {}
        empty_cands: list[tuple[dict[str, object], object]] = []
        meta = {0: {"item_id": 0, "wav_path": "mem", "duration_s": dur_s, "max_new_tokens": int(dur_s * 22)}}
        coord = _ConcurrentBisectCoordinator(
            meta_by_id=meta,
            prompt="test",
            tokens_per_second=22.0,
            repetition_penalty=1.10,
            recent_repeat_window=160,
            recent_repeat_min_count=5,
            recent_repeat_penalty=0.60,
            load_audio=lambda _e, _a=arr: _a,
            emit_chunk_progress=lambda _id: None,
            emit_chunk_done=lambda iid, res, _cap=captured: _cap.__setitem__(iid, res),
            empty_candidates=empty_cands,  # type: ignore[arg-type]
            batch_item_cls=MossBatchItem,
        )
        q: deque[MossBatchItem] = deque(coord.on_item_done(0, initial_out))
        while q:
            sub_it = q.popleft()
            sub_out = responder(sub_it.audio_16k, float(sub_it.repetition_penalty))
            for nxt in reversed(list(coord.on_item_done(sub_it.item_id, sub_out))):
                q.appendleft(nxt)
        assert not coord.has_pending(), case_name
        assert captured[0] == expected, case_name
