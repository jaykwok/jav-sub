"""Unit tests for MOSS ASR mel/spec/engine helpers, WAV chunking, and subtitle planning."""

from __future__ import annotations

import ctypes
import math
import wave
from pathlib import Path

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
    for txt in ("あ", "あー", "あぁ～", "あぁっ!", "うぅ", "んっ", "はぁ", "は〜", "は～", "はっ", "ふぅ", "ふっ", "ひぃっ", "あん", "あっあー", "はぁはぁ", "ふぅふぅ", "おほっ"):
        label, count = classify_vocalisation_text(txt)
        assert label == "moan_core" and count == 1, f"{txt!r} -> {(label, count)}"

    assert classify_vocalisation_text("あー、あー、あー。") == ("moan_core", 3)
    assert classify_vocalisation_text("あ、うん") == ("moan_core", 2)

    # Separate soft exclamation `お / おー / おお`
    for txt in ("お", "おー", "おお", "おっ"):
        assert classify_vocalisation_text(txt) == ("moan_o", 1)

    # Backchannels / nasal humming (`うん`, `おん`, `え`)
    for txt in ("うん", "うん。", "おん", "うぅん"):
        assert classify_vocalisation_text(txt) == ("un", 1)
    assert classify_vocalisation_text("うん、うん") == ("un", 2)
    for txt in ("え", "えー", "えぇ"):
        assert classify_vocalisation_text(txt) == ("e", 1)

    # Questions must ALWAYS be preserved.
    for txt in ("え?", "え？", "うん?", "ん？", "あ?", "いい?"):
        assert classify_vocalisation_text(txt)[0] == "question"

    # Real dialogue words, hesitation `うーん`, climax stem `イッ/いっ`, laughter, and cross-vowel `あう` must stay "other".
    for txt in (
        "はい",
        "いい",
        "あーいい",
        "あ、はい",
        "おい",
        "おう",
        "へー",
        "うーん",
        "う〜ん",
        "う～ん",
        "おーん",
        "お〜ん",
        "いえいえ",
        "イエーイ!",
        "イッ",
        "いっ",
        "あう",
        "は",
        "ふ",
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

    # Single-cue >=3 repeated tokens and 2-cue >=4 tokens drop; isolated 2-token stays.
    assert plan_source_cues(
        [{"start": 1.0, "end": 2.5, "speaker": "S01", "text": "あー、あー、あー。"}],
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
        {"start": 110.0, "end": 110.4, "speaker": "S01", "text": "イッ"},    # climax stem -> kept!
        {"start": 111.0, "end": 111.5, "speaker": "S01", "text": "ふふ"},    # laugh -> kept!
    ]
    dense_out = plan_source_cues(dense_scene, filter_vocalisations=True, linger_s=0.35)
    assert [c["text"] for c in dense_out] == ["気持ちいい", "おー", "イッ", "ふふ"]
    # Because filtering runs BEFORE linger clamping, "気持ちいい" keeps its full +0.35s linger
    # instead of being truncated by the removed 107.1s "あ".
    assert dense_out[0]["end"] == pytest.approx(107.35, abs=0.01)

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
