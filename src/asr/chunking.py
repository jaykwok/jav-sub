"""Streaming low-energy pause detection and 16 kHz WAV chunk slicing."""

from __future__ import annotations

import hashlib
import threading
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.errors import JobCancelledError


@dataclass(frozen=True)
class AudioChunkSpec:
    index: int
    start_s: float
    end_s: float
    wav_path: Path
    pcm_sha256: str
    duration_s: float


def find_energy_pause_runs(
    wav_path: Path | str,
    *,
    min_pause_s: float = 0.6,
    frame_ms: float = 20.0,
) -> tuple[list[tuple[float, float]], float]:
    """Stream 16-bit PCM in 60s blocks to find quiet spans without large RAM spikes."""
    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()
        if rate <= 0 or total_frames <= 0 or sampwidth != 2:
            return ([], 0.0)

        duration_s = float(total_frames) / float(rate)
        frame_samples = max(1, int(round(rate * (float(frame_ms) / 1000.0))))
        block_frames = frame_samples * 3000  # ~60s per block

        rms_parts: list[np.ndarray] = []
        remaining = total_frames
        while remaining > 0:
            to_read = min(remaining, block_frames)
            raw = wf.readframes(to_read)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype=np.int16)
            if n_channels > 1:
                samples = samples.reshape(-1, n_channels)[:, 0]
            n_full = samples.shape[0] // frame_samples
            if n_full > 0:
                framed = samples[: n_full * frame_samples].reshape(n_full, frame_samples).astype(np.float32) / 32768.0
                rms_parts.append(np.sqrt(np.mean(framed * framed, axis=1, dtype=np.float32)))
            remaining -= to_read

    if not rms_parts:
        return ([], duration_s)

    rms = np.concatenate(rms_parts, axis=0)
    floor = float(np.percentile(rms, 15))
    threshold = max(1e-4, min(0.02, floor * 2.5))
    quiet = rms <= threshold

    frame_s = float(frame_samples) / float(rate)
    min_frames = max(1, int(round(max(0.0, float(min_pause_s)) / frame_s)))
    runs: list[tuple[float, float]] = []
    run_start: int | None = None
    for idx, is_quiet in enumerate(quiet.tolist()):
        if is_quiet:
            if run_start is None:
                run_start = idx
        elif run_start is not None:
            if idx - run_start >= min_frames:
                runs.append((run_start * frame_s, idx * frame_s))
            run_start = None
    if run_start is not None and len(quiet) - run_start >= min_frames:
        runs.append((run_start * frame_s, min(duration_s, len(quiet) * frame_s)))
    return (runs, duration_s)


def plan_chunk_cuts(
    pause_runs: list[tuple[float, float]],
    duration_s: float,
    *,
    max_s: float = 180.0,
    min_s: float = 30.0,
) -> list[tuple[float, float]]:
    """Split `[0, duration_s]` into chunks `<= max_s`, preferring pause midpoints."""
    total = max(0.0, float(duration_s))
    if total <= 0.0:
        return []
    eff_max = max(5.0, float(max_s))
    eff_min = max(1.0, min(eff_max * 0.8, float(min_s)))
    if total <= eff_max:
        return [(0.0, total)]

    midpoints = sorted(
        (max(0.0, s) + min(total, e)) * 0.5
        for s, e in pause_runs
        if e > s and 0.0 < (s + e) * 0.5 < total
    )

    spans: list[tuple[float, float]] = []
    cursor = 0.0
    while total - cursor > eff_max:
        lo = cursor + eff_min
        hi = cursor + eff_max
        candidates = [m for m in midpoints if lo <= m <= hi]
        cut = candidates[-1] if candidates else hi
        if total - cut < eff_min * 0.5 and (total - cursor) <= eff_max * 1.15:
            break
        spans.append((round(cursor, 4), round(cut, 4)))
        cursor = cut
    if total > cursor:
        spans.append((round(cursor, 4), round(total, 4)))
    return spans


def slice_wav_chunks(
    wav_path: Path,
    spans: list[tuple[float, float]],
    out_dir: Path,
    *,
    cancel_event: threading.Event | None = None,
) -> list[AudioChunkSpec]:
    """Slice a 16 kHz PCM16 WAV into chunk files while computing PCM SHA-256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs: list[AudioChunkSpec] = []
    with wave.open(str(wav_path), "rb") as src:
        rate = src.getframerate()
        channels = src.getnchannels()
        sampwidth = src.getsampwidth()
        total_frames = src.getnframes()

        for idx, (start_s, end_s) in enumerate(spans):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            start_frame = max(0, min(total_frames, int(round(start_s * rate))))
            end_frame = max(start_frame, min(total_frames, int(round(end_s * rate))))
            count = end_frame - start_frame
            if count <= 0:
                continue

            src.setpos(start_frame)
            pcm_bytes = src.readframes(count)
            if not pcm_bytes:
                continue
            pcm_sha = hashlib.sha256(pcm_bytes).hexdigest()
            chunk_file = out_dir / f"chunk_{idx:04d}.wav"
            with wave.open(str(chunk_file), "wb") as dst:
                dst.setnchannels(channels)
                dst.setsampwidth(sampwidth)
                dst.setframerate(rate)
                dst.writeframes(pcm_bytes)

            actual_frames = len(pcm_bytes) // max(1, channels * sampwidth)
            specs.append(
                AudioChunkSpec(
                    index=idx,
                    start_s=start_frame / float(rate),
                    end_s=(start_frame + actual_frames) / float(rate),
                    wav_path=chunk_file,
                    pcm_sha256=pcm_sha,
                    duration_s=actual_frames / float(rate),
                )
            )
    return specs
