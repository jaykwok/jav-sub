"""Resident CUDA MOSS ASR worker subprocess and parent IPC client."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from asr.cache import AsrChunkCache, compute_asr_signature
from asr.chunking import AudioChunkSpec, plan_seam_window_spec, slice_seam_window_wav
from asr.moss_spec import (
    DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND,
    build_moss_prompt,
    compute_moss_max_new_tokens,
    detect_moss_repetition_loop,
    has_moss_structural_markers,
    normalize_japanese_text,
    parse_moss_transcript,
)
from core.errors import (
    AppError,
    FatalCudaError,
    JobCancelledError,
    format_exit_code,
    is_fatal_cuda_error,
)
from core.gpu import GpuCoordinator, require_cuda_gpu, terminate_process_tree
from core.hub import ensure_llama_runtime
from core.model_updater import ensure_asr_model_pair, inspect_local_asr_pair
from core.paths import WorkspacePaths, is_frozen, no_window_kwargs as _no_window_kwargs
from core.settings import ConfigSnapshot

logger = logging.getLogger(__name__)


class AsrWorkerManager:
    """Manages a single warm `asr.worker` child process coordinated by `GpuCoordinator`."""

    def __init__(self, paths: WorkspacePaths, gpu: GpuCoordinator) -> None:
        self.paths = paths
        self.gpu = gpu
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._loaded_key: tuple[str, str, str, str, str] | None = None
        self._idle_timer: threading.Timer | None = None
        self.gpu.register_evict_hook("asr", self.shutdown)

    def shutdown(self) -> bool:
        with self._lock:
            self._cancel_idle_timer_unlocked()
            proc = self._proc
            self._proc = None
            self._loaded_key = None
        if proc is None:
            return True
        if proc.poll() is not None:
            return True
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
            proc.wait(timeout=4.0)
            return True
        except Exception:
            pass
        stopped = terminate_process_tree(proc, timeout_s=5.0)
        if not stopped and proc.poll() is None:
            self.gpu.record_stuck_process("asr", proc)
            return False
        return True

    def _cancel_idle_timer_unlocked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_shutdown(self, max_idle_s: float) -> None:
        with self._lock:
            self._cancel_idle_timer_unlocked()
            if max_idle_s <= 0 or self._proc is None:
                return
            timer = threading.Timer(max_idle_s, self.shutdown)
            timer.daemon = True
            timer.start()
            self._idle_timer = timer

    def _spawn_worker_command(self) -> list[str]:
        if is_frozen():
            return [sys.executable, "--asr-worker"]
        return [sys.executable, "-m", "asr.worker"]

    def _ensure_worker_loaded(
        self,
        runtime_dir: Path,
        model_path: Path,
        mmproj_path: Path,
        *,
        model_sha256: str = "",
        mmproj_sha256: str = "",
        cancel_event: threading.Event | None,
    ) -> subprocess.Popen[str]:
        desired_key = (
            str(runtime_dir),
            str(model_path),
            str(mmproj_path),
            str(model_sha256 or "").lower(),
            str(mmproj_sha256 or "").lower(),
        )
        with self._lock:
            self._cancel_idle_timer_unlocked()
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._loaded_key == desired_key
            ):
                return self._proc

        self.shutdown()

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")

        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        src_dir = str((self.paths.root / "src").resolve())
        env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONIOENCODING"] = "utf-8"

        log_path = self.paths.logs_dir / f"asr-worker-{int(time.time())}.log"
        log_handle = log_path.open("a", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                self._spawn_worker_command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log_handle,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
                **_no_window_kwargs(),
            )
        finally:
            log_handle.close()

        resp = self._send_command(
            proc,
            {
                "op": "load",
                "runtime_dir": str(runtime_dir),
                "model_path": str(model_path),
                "mmproj_path": str(mmproj_path),
                "gpu_index": 0,
            },
            timeout_s=180.0,
            cancel_event=cancel_event,
        )
        if not resp.get("ok"):
            terminate_process_tree(proc, timeout_s=4.0)
            err = str(resp.get("error") or "ASR worker 模型加载失败")
            if resp.get("fatal_cuda") or is_fatal_cuda_error(RuntimeError(err)):
                raise FatalCudaError(err)
            raise AppError("ASR_LOAD_FAILED", err)

        with self._lock:
            self._proc = proc
            self._loaded_key = desired_key
        return proc

    def _send_command(
        self,
        proc: subprocess.Popen[str],
        payload: dict[str, Any],
        *,
        timeout_s: float,
        cancel_event: threading.Event | None,
    ) -> dict[str, Any]:
        result_box: dict[str, Any] = {}
        err_box: list[BaseException] = []

        def _io() -> None:
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    code_str = format_exit_code(proc.poll())
                    raise FatalCudaError(
                        f"ASR GPU 子进程异常中断（退出状态：{code_str}），请查看 logs/asr-worker-*.log。"
                    )
                result_box.update(json.loads(line))
            except BaseException as exc:
                err_box.append(exc)

        worker_thread = threading.Thread(target=_io, daemon=True)
        worker_thread.start()
        deadline = time.monotonic() + max(1.0, float(timeout_s))

        while worker_thread.is_alive():
            if cancel_event is not None and cancel_event.is_set():
                self.shutdown()
                raise JobCancelledError("任务已取消")
            if time.monotonic() >= deadline:
                self.shutdown()
                return {"ok": False, "timeout": True, "error": f"单块转写超时 (>{timeout_s:.0f}s)"}
            worker_thread.join(timeout=0.1)

        if err_box:
            self.shutdown()
            raise err_box[0]
        return result_box

    def transcribe_chunks(
        self,
        chunks: list[AudioChunkSpec],
        snapshot: ConfigSnapshot,
        *,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str, int, int], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        out_degraded_ranges: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Transcribe audio chunks on CUDA with content-addressed caching."""
        if not chunks:
            return []
        with AsrChunkCache(
            self.paths.asr_cache_dir,
            enabled=bool(snapshot.get("ASR_RESULT_CACHE_ENABLED", True)),
            workspace_root=self.paths.root,
        ) as cache:
            return self._transcribe_chunks_with_cache(
                chunks,
                snapshot,
                cache,
                cancel_event=cancel_event,
                on_stage=on_stage,
                on_warning=on_warning,
                out_degraded_ranges=out_degraded_ranges,
            )

    def _transcribe_chunks_with_cache(
        self,
        chunks: list[AudioChunkSpec],
        snapshot: ConfigSnapshot,
        cache: AsrChunkCache,
        *,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str, int, int], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        out_degraded_ranges: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        # Inspect local active model identity strictly offline before touching CUDA or Hub.
        local_pair = inspect_local_asr_pair(self.paths, snapshot, allow_compute_hash=True)
        sig = (
            compute_asr_signature(
                snapshot,
                model_sha256=local_pair.model_sha256,
                mmproj_sha256=local_pair.mmproj_sha256,
            )
            if local_pair is not None
            else ""
        )
        total = len(chunks)

        by_index: dict[int, list[dict[str, Any]]] = {}
        uncached: list[AudioChunkSpec] = []
        if sig:
            for ch in chunks:
                cached = cache.get(sig, ch.pcm_sha256)
                if cached is not None:
                    by_index[ch.index] = cached
                else:
                    uncached.append(ch)
        else:
            uncached = list(chunks)

        done_count = len(by_index)

        # Prepare per-chunk global-coordinate segments for any already-cached chunks
        # so we can see whether all chunks AND suspect seams are already cached.
        def _to_global_map() -> dict[int, list[dict[str, Any]]]:
            out_map: dict[int, list[dict[str, Any]]] = {}
            for ch in chunks:
                offset = ch.start_s
                items: list[dict[str, Any]] = []
                for seg in by_index.get(ch.index, ()):
                    text = str(seg.get("text") or "").strip()
                    if not text:
                        continue
                    s = round(max(ch.start_s, min(ch.end_s, offset + float(seg.get("start", 0.0)))), 4)
                    e = round(max(s, min(ch.end_s, offset + float(seg.get("end", 0.0)))), 4)
                    items.append(
                        {
                            "start": s,
                            "end": e,
                            "speaker": str(seg.get("speaker") or ""),
                            "text": text,
                        }
                    )
                items.sort(key=lambda item: (item["start"], item["end"]))
                out_map[ch.index] = items
            return out_map

        def _prepare_suspect_seams(
            global_map: dict[int, list[dict[str, Any]]],
        ) -> list[dict[str, Any]]:
            prepared: list[dict[str, Any]] = []
            for pos in range(len(chunks) - 1):
                left = chunks[pos]
                right = chunks[pos + 1]
                if left.cut_kind not in ("valley", "hard"):
                    continue
                if abs(right.start_s - left.end_s) > 0.05:
                    continue
                cut_s = left.end_s
                if not has_boundary_speech(
                    global_map.get(left.index, ()),
                    global_map.get(right.index, ()),
                    cut_s=cut_s,
                ):
                    continue
                seam_wav = left.wav_path.parent / f"seam_{left.index:04d}.wav"
                seam_spec = plan_seam_window_spec(
                    left,
                    right,
                    seam_wav,
                    left_tail_s=_SEAM_HALF_WINDOW_S,
                    right_head_s=_SEAM_HALF_WINDOW_S,
                    slice_fn=slice_seam_window_wav,
                )
                if seam_spec is None:
                    continue
                actual_l = float(seam_spec["actual_left_s"])
                actual_r = float(seam_spec["actual_right_s"])
                seam_sha = str(seam_spec["pcm_sha256"])
                win_start = round(cut_s - actual_l, 4)
                win_end = round(cut_s + actual_r, 4)
                prepared.append(
                    {
                        "left": left,
                        "right": right,
                        "cut_s": cut_s,
                        "wav_path": seam_spec["wav_path"],
                        "start_frame": seam_spec["start_frame"],
                        "end_frame": seam_spec["end_frame"],
                        "ephemeral_wav": bool(seam_spec["ephemeral_wav"]),
                        "duration_s": actual_l + actual_r,
                        "win_start": win_start,
                        "win_end": win_end,
                        "pcm_sha256": seam_sha,
                        "cached_segs": cache.get(sig, seam_sha),
                    }
                )
            return prepared

        def _apply_seam_repairs(
            global_map: dict[int, list[dict[str, Any]]],
            seams: list[dict[str, Any]],
        ) -> None:
            for item in seams:
                raw_seam = item.get("cached_segs")
                if not raw_seam:
                    continue
                win_start = float(item["win_start"])
                win_end = float(item["win_end"])
                seam_global: list[dict[str, Any]] = []
                for seg in raw_seam:
                    text = str(seg.get("text") or "").strip()
                    if not text:
                        continue
                    s = round(max(win_start, min(win_end, win_start + float(seg.get("start", 0.0)))), 4)
                    e = round(max(s, min(win_end, win_start + float(seg.get("end", 0.0)))), 4)
                    seam_global.append(
                        {
                            "start": s,
                            "end": e,
                            "speaker": str(seg.get("speaker") or ""),
                            "text": text,
                        }
                    )
                left_idx = item["left"].index
                right_idx = item["right"].index
                new_l, new_r, replaced = reconcile_seam_segments(
                    global_map.get(left_idx, []),
                    global_map.get(right_idx, []),
                    seam_global,
                    cut_s=float(item["cut_s"]),
                    window_start_s=win_start,
                    window_end_s=win_end,
                )
                if replaced:
                    global_map[left_idx] = new_l
                    global_map[right_idx] = new_r
                    logger.info(
                        "Repaired sliced utterance across seam %s->%s at %.2fs",
                        left_idx,
                        right_idx,
                        float(item["cut_s"]),
                    )

        def _cleanup_seam_wavs(seams: list[dict[str, Any]]) -> None:
            for item in seams:
                if not item.get("ephemeral_wav", True):
                    continue
                try:
                    Path(item["wav_path"]).unlink(missing_ok=True)
                except OSError:
                    pass

        pre_seams: list[dict[str, Any]] = []
        if not uncached:
            global_map = _to_global_map()
            pre_seams = _prepare_suspect_seams(global_map)
            if not any(item["cached_segs"] is None for item in pre_seams):
                try:
                    _apply_seam_repairs(global_map, pre_seams)
                finally:
                    _cleanup_seam_wavs(pre_seams)
                if on_stage is not None:
                    on_stage("asr_transcribing", total, total)
                return self._flatten_global_segments(chunks, global_map)

        min_vram = int(snapshot.get("ASR_MIN_PHYSICAL_VRAM_MB", 4096))
        require_cuda_gpu(gpu_index=0, min_physical_vram_mb=min_vram)

        if on_stage is not None:
            on_stage("asr_loading", 0, 1)

        runtime_dir = ensure_llama_runtime(
            self.paths,
            snapshot,
            require_ggml_dlls=True,
            cancel_event=cancel_event,
        )
        active_pair = (
            local_pair
            if local_pair is not None
            else ensure_asr_model_pair(
                self.paths,
                snapshot,
                cancel_event=cancel_event,
            )
        )
        model_path = active_pair.model_path
        mmproj_path = active_pair.mmproj_path
        model_sha256 = active_pair.model_sha256
        mmproj_sha256 = active_pair.mmproj_sha256
        if not sig:
            sig = compute_asr_signature(
                snapshot,
                model_sha256=model_sha256,
                mmproj_sha256=mmproj_sha256,
            )

        prompt = build_moss_prompt(
            snapshot.raw("ASR_MOSS_PROMPT"),
            snapshot.raw("ASR_MOSS_HOTWORDS"),
        )
        timeout_s = float(snapshot.get("ASR_MOSS_TRANSCRIPTION_TIMEOUT_S", 600.0))
        tok_per_s = float(snapshot.get("ASR_MOSS_DECODE_TOKENS_PER_SECOND", 22.0))
        explicit_cap = snapshot.get("ASR_MAX_NEW_TOKENS")
        rep_pen = float(snapshot.get("ASR_MOSS_REPETITION_PENALTY", 1.10))
        rec_win = int(snapshot.get("ASR_MOSS_RECENT_REPEAT_WINDOW", 160))
        rec_min = int(snapshot.get("ASR_MOSS_RECENT_REPEAT_MIN_COUNT", 5))
        rec_pen = float(snapshot.get("ASR_MOSS_RECENT_REPEAT_PENALTY", 0.60))

        seams: list[dict[str, Any]] = pre_seams
        global_map = {}

        with self.gpu.lease(
            "asr",
            cancel_event=cancel_event,
            timeout_s=float(snapshot.get("LOCAL_BACKEND_WAIT_TIMEOUT_S", 600.0)),
        ):
            proc = self._ensure_worker_loaded(
                runtime_dir,
                model_path,
                mmproj_path,
                model_sha256=model_sha256,
                mmproj_sha256=mmproj_sha256,
                cancel_event=cancel_event,
            )
            if on_stage is not None:
                on_stage("asr_transcribing", done_count, total)

            def _transcribe_with_restart(
                wav_path: Path,
                duration_s: float,
                max_new_tokens: int,
                *,
                cmd_timeout_s: float,
                attempts: int,
                label: str,
                start_frame: int | None = None,
                end_frame: int | None = None,
            ) -> tuple[dict[str, Any] | None, str]:
                nonlocal proc
                err_msg = ""
                for attempt in range(attempts):
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError("任务已取消")
                    cmd_payload: dict[str, Any] = {
                        "op": "transcribe",
                        "wav_path": str(wav_path),
                        "duration_s": duration_s,
                        "prompt": prompt,
                        "max_new_tokens": max_new_tokens,
                        "tokens_per_second": tok_per_s,
                        "repetition_penalty": rep_pen,
                        "recent_repeat_window": rec_win,
                        "recent_repeat_min_count": rec_min,
                        "recent_repeat_penalty": rec_pen,
                    }
                    if start_frame is not None:
                        cmd_payload["start_frame"] = int(start_frame)
                    if end_frame is not None:
                        cmd_payload["end_frame"] = int(end_frame)
                    resp = self._send_command(
                        proc,
                        cmd_payload,
                        timeout_s=cmd_timeout_s,
                        cancel_event=cancel_event,
                    )
                    if resp.get("ok"):
                        return (resp, "")
                    err_msg = str(resp.get("error") or "未知转写异常")
                    if resp.get("fatal_cuda") or is_fatal_cuda_error(RuntimeError(err_msg)):
                        raise FatalCudaError(err_msg)
                    if resp.get("timeout"):
                        proc = self._ensure_worker_loaded(
                            runtime_dir,
                            model_path,
                            mmproj_path,
                            model_sha256=model_sha256,
                            mmproj_sha256=mmproj_sha256,
                            cancel_event=cancel_event,
                        )
                    if attempt + 1 < attempts:
                        logger.warning("%s failed on attempt %d, retrying: %s", label, attempt + 1, err_msg)
                return (None, err_msg)

            def _emit_warning(msg: str) -> None:
                logger.warning("%s", msg)
                if on_warning is not None:
                    on_warning(msg)

            total_audio_duration_s = sum(max(0.0, float(c.duration_s)) for c in chunks)
            max_allowed_empty_s = min(
                _DEGRADED_EMPTY_MAX_SECONDS,
                total_audio_duration_s * _DEGRADED_EMPTY_MAX_RATIO,
            )
            global_degraded_ranges: list[dict[str, Any]] = []
            degraded_empty_duration_s = 0.0

            try:
                for ch in uncached:
                    max_tokens = compute_moss_max_new_tokens(
                        ch.duration_s,
                        explicit_cap=explicit_cap,
                        tokens_per_second=tok_per_s,
                    )
                    resp, err_msg = _transcribe_with_restart(
                        ch.wav_path,
                        ch.duration_s,
                        max_tokens,
                        cmd_timeout_s=timeout_s,
                        attempts=2,
                        label=f"ASR chunk {ch.index} ({ch.start_s:.1f}s-{ch.end_s:.1f}s)",
                        start_frame=ch.start_frame,
                        end_frame=ch.end_frame,
                    )
                    if resp is None:
                        raise AppError(
                            "ASR_CHUNK_FAILED",
                            f"语音分块 #{ch.index + 1}（{ch.start_s:.1f}s–{ch.end_s:.1f}s）重试后仍转写失败：{err_msg}。"
                            "其余已完成分块已缓存，排查异常后可点击重试复用。",
                        )

                    segs = list(resp.get("segments") or [])
                    raw_text = str(resp.get("raw_text") or "")
                    trunc_flag = bool(resp.get("truncated_at_cap"))
                    loop_flag = bool(resp.get("loop_detected"))
                    used_enhanced_retry = bool(resp.get("used_enhanced_retry", False))

                    chunk_degraded_global: list[dict[str, Any]] = []
                    raw_ranges = resp.get("degraded_ranges")
                    if isinstance(raw_ranges, list):
                        for rng in raw_ranges:
                            if not isinstance(rng, dict):
                                continue
                            rs = round(
                                max(ch.start_s, min(ch.end_s, ch.start_s + float(rng.get("start", 0.0)))),
                                4,
                            )
                            re_ = round(
                                max(rs, min(ch.end_s, ch.start_s + float(rng.get("end", ch.duration_s)))),
                                4,
                            )
                            reason = str(
                                rng.get("reason") or ("loop_detected" if loop_flag else "truncated_at_cap")
                            )
                            if reason not in ("loop_detected", "truncated_at_cap"):
                                reason = "loop_detected" if loop_flag else "truncated_at_cap"
                            chunk_degraded_global.append(
                                {
                                    "start": rs,
                                    "end": re_,
                                    "reason": reason,
                                    "empty": bool(rng.get("empty", len(segs) == 0)),
                                }
                            )
                    elif trunc_flag or loop_flag:
                        chunk_degraded_global.append(
                            {
                                "start": round(ch.start_s, 4),
                                "end": round(ch.end_s, 4),
                                "reason": "loop_detected" if loop_flag else "truncated_at_cap",
                                "empty": len(segs) == 0,
                            }
                        )

                    chunk_empty_ranges = [r for r in chunk_degraded_global if r["empty"]]
                    chunk_empty_dur = sum(
                        max(0.0, float(r["end"]) - float(r["start"])) for r in chunk_empty_ranges
                    )
                    degraded_empty_duration_s += chunk_empty_dur
                    global_degraded_ranges.extend(chunk_degraded_global)

                    if chunk_empty_ranges and degraded_empty_duration_s > max_allowed_empty_s + 1e-6:
                        span_desc = "、".join(
                            f"{_format_hms(r['start'])}–{_format_hms(r['end'])}"
                            for r in chunk_empty_ranges
                        )
                        raise AppError(
                            "ASR_CHUNK_FAILED",
                            f"语音识别在 {span_desc} 持续截断或重复循环且未产出有效字幕，"
                            f"累计异常空段 {degraded_empty_duration_s:.1f}s 已超过安全降级上限"
                            "（全片 5% 且不超过 60s）。该异常分块未写入缓存，请检查音频或重试。",
                        )

                    if resp.get("bisected") and not chunk_degraded_global:
                        logger.warning(
                            "ASR chunk %s (%.1fs) hit loop/cap and was recovered via automatic sub-chunk bisection (%d segments).",
                            ch.index,
                            ch.duration_s,
                            len(segs),
                        )

                    if chunk_empty_ranges:
                        span_desc = "、".join(
                            f"{_format_hms(r['start'])}–{_format_hms(r['end'])}"
                            for r in chunk_empty_ranges
                        )
                        _emit_warning(
                            f"语音识别存在未恢复区间：{span_desc} 经细分与重试后仍未能正常解码，"
                            "已跳过该区间并继续处理（未写入缓存），其余字幕正常保留，建议检查对应时间段。"
                        )
                    elif chunk_degraded_global:
                        span_desc = "、".join(
                            f"{_format_hms(r['start'])}–{_format_hms(r['end'])}"
                            for r in chunk_degraded_global
                        )
                        _emit_warning(
                            f"语音识别区间 {span_desc} 存在局部截断或循环，已保留有效片段（未写入缓存），建议复核该段字幕。"
                        )

                    by_index[ch.index] = segs
                    if trunc_flag or loop_flag or chunk_degraded_global or used_enhanced_retry:
                        logger.warning(
                            "ASR chunk %s (%.1fs) ended with degraded/enhanced flag; skipping cache write (%d segments).",
                            ch.index,
                            ch.duration_s,
                            len(segs),
                        )
                    else:
                        cache.put(
                            sig,
                            ch.pcm_sha256,
                            segs,
                            raw_text=raw_text,
                            duration_s=ch.duration_s,
                        )

                    done_count += 1
                    if on_stage is not None:
                        on_stage("asr_transcribing", done_count, total)

                has_empty_degraded = any(r["empty"] for r in global_degraded_ranges)
                has_any_valid_segment = any(
                    str(seg.get("text") or "").strip()
                    for seg_list in by_index.values()
                    for seg in seg_list
                )
                if has_empty_degraded and not has_any_valid_segment:
                    raise AppError(
                        "ASR_CHUNK_FAILED",
                        "语音识别存在未恢复的解码循环或截断区间，且全片未产出任何有效字幕，任务已中止。该异常分块未写入缓存，请检查音频内容。",
                    )

                global_map = _to_global_map()
                if not seams:
                    seams = _prepare_suspect_seams(global_map)

                for item in seams:
                    if item["cached_segs"] is not None:
                        continue
                    seam_dur = float(item["duration_s"])
                    seam_max_tokens = compute_moss_max_new_tokens(
                        seam_dur,
                        explicit_cap=explicit_cap,
                        tokens_per_second=tok_per_s,
                    )
                    resp, err_msg = _transcribe_with_restart(
                        Path(item["wav_path"]),
                        seam_dur,
                        seam_max_tokens,
                        cmd_timeout_s=min(timeout_s, 120.0),
                        attempts=1,
                        label=f"ASR seam {item['left'].index}->{item['right'].index}",
                        start_frame=item.get("start_frame"),
                        end_frame=item.get("end_frame"),
                    )
                    if (
                        resp is None
                        or resp.get("truncated_at_cap")
                        or resp.get("loop_detected")
                        or resp.get("degraded_ranges")
                    ):
                        logger.warning(
                            "Skipping failed seam repair %s->%s: %s",
                            item["left"].index,
                            item["right"].index,
                            err_msg or "接缝复听触发截断或重复循环",
                        )
                        continue
                    seam_segs = list(resp.get("segments") or [])
                    item["cached_segs"] = seam_segs
                    if not resp.get("used_enhanced_retry"):
                        cache.put(
                            sig,
                            str(item["pcm_sha256"]),
                            seam_segs,
                            raw_text=str(resp.get("raw_text") or ""),
                            duration_s=seam_dur,
                        )
            finally:
                _cleanup_seam_wavs(seams)
                max_idle = float(snapshot.get("ASR_STAGE_WORKER_MAX_IDLE_S", 300.0))
                self._schedule_idle_shutdown(max_idle)

        if out_degraded_ranges is not None and global_degraded_ranges:
            global_degraded_ranges.sort(key=lambda item: (item["start"], item["end"]))
            out_degraded_ranges.extend(global_degraded_ranges)

        _apply_seam_repairs(global_map, seams)
        return self._flatten_global_segments(chunks, global_map)

    @staticmethod
    def _flatten_global_segments(
        chunks: list[AudioChunkSpec],
        global_by_index: dict[int, list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        for ch in chunks:
            for seg in global_by_index.get(ch.index, ()):
                text = str(seg.get("text") or "").strip()
                if not text:
                    continue
                merged.append(
                    {
                        "start": round(float(seg["start"]), 4),
                        "end": round(float(seg["end"]), 4),
                        "speaker": str(seg.get("speaker") or ""),
                        "text": text,
                    }
                )
        merged.sort(key=lambda item: (item["start"], item["end"]))
        return merged


_SEAM_PROXIMITY_S = 1.0
_SEAM_HALF_WINDOW_S = 8.0
_SEAM_OUTER_MARGIN_S = 0.6


def has_boundary_speech(
    left_global_segs: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    right_global_segs: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    cut_s: float,
    proximity_s: float = _SEAM_PROXIMITY_S,
) -> bool:
    """Return True if either side has speech within `proximity_s` of `cut_s`."""
    if any(float(seg.get("end", 0.0)) >= cut_s - proximity_s for seg in left_global_segs):
        return True
    if any(float(seg.get("start", 0.0)) <= cut_s + proximity_s for seg in right_global_segs):
        return True
    return False


def reconcile_seam_segments(
    left_segs: list[dict[str, Any]],
    right_segs: list[dict[str, Any]],
    seam_segs: list[dict[str, Any]],
    *,
    cut_s: float,
    window_start_s: float,
    window_end_s: float,
    margin_s: float = _SEAM_OUTER_MARGIN_S,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Conservatively replace a sliced boundary utterance with a cross-seam short-window decode.

    All segment timestamps must be in global audio coordinates. Returns
    `(new_left, new_right, replaced)`. Leaves inputs untouched whenever the seam
    shows no single straddling utterance, multi-speaker crosstalk, or ambiguous boundaries.
    """
    straddling = [
        seg
        for seg in seam_segs
        if str(seg.get("text") or "").strip()
        and float(seg["start"]) < cut_s - 0.05
        and float(seg["end"]) > cut_s + 0.05
        and float(seg["start"]) >= window_start_s + margin_s
        and float(seg["end"]) <= window_end_s - margin_s
    ]
    if len(straddling) != 1:
        return (left_segs, right_segs, False)

    bridge = {
        "start": round(float(straddling[0]["start"]), 4),
        "end": round(float(straddling[0]["end"]), 4),
        "speaker": str(straddling[0].get("speaker") or ""),
        "text": str(straddling[0]["text"]).strip(),
    }
    b_start = bridge["start"]
    b_end = bridge["end"]

    def _overlaps_bridge(seg: dict[str, Any], side: str) -> bool:
        s = float(seg["start"])
        e = float(seg["end"])
        dur = max(0.05, e - s)
        ov = min(e, b_end + 0.25) - max(s, b_start - 0.25)
        if ov <= 0.0:
            return False
        if (ov / dur) >= 0.5:
            return True
        if side == "left" and e >= cut_s - 0.35 and s >= b_start - 0.5:
            return True
        if side == "right" and s <= cut_s + 0.35 and e <= b_end + 0.5:
            return True
        return False

    rep_left = [idx for idx, seg in enumerate(left_segs) if _overlaps_bridge(seg, "left")]
    rep_right = [idx for idx, seg in enumerate(right_segs) if _overlaps_bridge(seg, "right")]

    # Guard 1: require at least one boundary fragment to replace, and at most one per side.
    if (len(rep_left) + len(rep_right)) == 0 or len(rep_left) > 1 or len(rep_right) > 1:
        return (left_segs, right_segs, False)

    # Guard 2: only replace the outermost boundary segment on each side.
    if rep_left and rep_left[0] != len(left_segs) - 1:
        return (left_segs, right_segs, False)
    if rep_right and rep_right[0] != 0:
        return (left_segs, right_segs, False)

    # Guard 3: abort if a replaced segment extends far beyond the bridge's span.
    for idx in rep_left:
        if float(left_segs[idx]["start"]) < b_start - 1.0:
            return (left_segs, right_segs, False)
    for idx in rep_right:
        if float(right_segs[idx]["end"]) > b_end + 1.0:
            return (left_segs, right_segs, False)

    # Guard 4: at least one replaced fragment must hug the actual cut point (<= 0.5s),
    # so two intact sentences separated by a clear pause across `cut_s` are never merged.
    hugs_cut = any(float(left_segs[idx]["end"]) >= cut_s - 0.50 for idx in rep_left) or any(
        float(right_segs[idx]["start"]) <= cut_s + 0.50 for idx in rep_right
    )
    if not hugs_cut:
        return (left_segs, right_segs, False)

    new_left = [dict(seg) for idx, seg in enumerate(left_segs) if idx not in rep_left]
    new_right = [dict(seg) for idx, seg in enumerate(right_segs) if idx not in rep_right]
    new_left.append(bridge)
    new_left.sort(key=lambda item: (item["start"], item["end"]))
    return (new_left, new_right, True)


_BISECT_MIN_DURATION_S = 20.0
_BISECT_MAX_DEPTH = 3
_BISECT_SAMPLE_RATE = 16000
_LEAF_RETRY_MIN_REPETITION_PENALTY = 1.25
_LEAF_RETRY_MIN_RECENT_REPEAT_PENALTY = 1.00
_DEGRADED_EMPTY_MAX_RATIO = 0.05
_DEGRADED_EMPTY_MAX_SECONDS = 60.0


def _format_hms(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    hours, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d}"


def _pick_low_energy_split_index(audio: Any, *, sr: int = _BISECT_SAMPLE_RATE) -> int:
    """Pick the quietest 200 ms window center inside the middle [35%, 65%] span."""
    import numpy as np

    arr = np.asarray(audio, dtype=np.float32)
    n = int(arr.shape[0])
    lo = int(n * 0.35)
    hi = int(n * 0.65)
    win = max(1, int(sr * 0.2))
    if hi - lo <= win:
        return n // 2
    sub = arr[lo:hi]
    sq = np.empty(sub.shape[0] + 1, dtype=np.float64)
    sq[0] = 0.0
    np.cumsum(sub.astype(np.float64) ** 2, out=sq[1:])
    energies = sq[win:] - sq[:-win]
    best_rel = int(np.argmin(energies))
    return lo + best_rel + (win // 2)


def _strip_trailing_tight_repeats(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trim a degenerate tail of >=4 back-to-back identical lines left on a leaf loop."""
    if len(segments) < 4:
        return segments
    end_idx = len(segments) - 1
    tail_text = segments[end_idx]["text"]
    run_start = end_idx
    while run_start > 0:
        prev = segments[run_start - 1]
        curr = segments[run_start]
        if (
            prev["text"] == tail_text
            and abs(float(curr["start"]) - float(prev["end"])) <= 0.15
        ):
            run_start -= 1
        else:
            break
    if (end_idx - run_start + 1) >= 4:
        return segments[: run_start + 1]
    return segments


def _extract_segments_from_decode(
    out: Any,
    duration_s: float,
    *,
    loop_detected: bool,
) -> list[dict[str, Any]]:
    segments = parse_moss_transcript(out.text, duration_s=duration_s)
    if (
        not segments
        and out.text.strip()
        and not has_moss_structural_markers(out.text)
        and not loop_detected
        and not bool(out.truncated_at_cap)
    ):
        cleaned = normalize_japanese_text(out.text)
        if cleaned:
            segments = [
                {
                    "start": 0.0,
                    "end": round(max(0.1, duration_s), 4),
                    "speaker": "",
                    "text": cleaned,
                }
            ]
    if loop_detected and segments:
        segments = _strip_trailing_tight_repeats(segments)
    return segments


def transcribe_audio_with_bisect(
    engine: Any,
    audio: Any,
    *,
    duration_s: float,
    prompt: str,
    max_new_tokens: int,
    tokens_per_second: float = DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND,
    repetition_penalty: float = 1.10,
    recent_repeat_window: int = 160,
    recent_repeat_min_count: int = 5,
    recent_repeat_penalty: float = 0.60,
    sample_rate: int = _BISECT_SAMPLE_RATE,
    min_split_duration_s: float = _BISECT_MIN_DURATION_S,
    max_depth: int = _BISECT_MAX_DEPTH,
    _depth: int = 0,
) -> dict[str, Any]:
    """Transcribe an audio array, automatically bisecting chunks that loop or hit token cap."""
    out = engine.transcribe(
        audio,
        prompt,
        max_new_tokens=int(max_new_tokens),
        repetition_penalty=float(repetition_penalty),
        recent_repeat_window=int(recent_repeat_window),
        recent_repeat_min_count=int(recent_repeat_min_count),
        recent_repeat_penalty=float(recent_repeat_penalty),
    )
    loop_hit = bool(getattr(out, "loop_detected", False)) or detect_moss_repetition_loop(out.text)
    degraded = bool(out.truncated_at_cap) or loop_hit

    if degraded and _depth < max_depth and duration_s > min_split_duration_s and len(audio) >= sample_rate * 4:
        split_idx = _pick_low_energy_split_index(audio, sr=sample_rate)
        left_audio = audio[:split_idx]
        right_audio = audio[split_idx:]
        split_offset = split_idx / float(sample_rate)
        left_dur = len(left_audio) / float(sample_rate)
        right_dur = len(right_audio) / float(sample_rate)

        def _sub_budget(sub_dur: float) -> int:
            scaled = max(256, int(round(max_new_tokens * (sub_dur / max(1.0, duration_s)))))
            derived = compute_moss_max_new_tokens(sub_dur, tokens_per_second=tokens_per_second)
            return min(scaled, derived)

        left_res = transcribe_audio_with_bisect(
            engine,
            left_audio,
            duration_s=left_dur,
            prompt=prompt,
            max_new_tokens=_sub_budget(left_dur),
            tokens_per_second=tokens_per_second,
            repetition_penalty=repetition_penalty,
            recent_repeat_window=recent_repeat_window,
            recent_repeat_min_count=recent_repeat_min_count,
            recent_repeat_penalty=recent_repeat_penalty,
            sample_rate=sample_rate,
            min_split_duration_s=min_split_duration_s,
            max_depth=max_depth,
            _depth=_depth + 1,
        )
        right_res = transcribe_audio_with_bisect(
            engine,
            right_audio,
            duration_s=right_dur,
            prompt=prompt,
            max_new_tokens=_sub_budget(right_dur),
            tokens_per_second=tokens_per_second,
            repetition_penalty=repetition_penalty,
            recent_repeat_window=recent_repeat_window,
            recent_repeat_min_count=recent_repeat_min_count,
            recent_repeat_penalty=recent_repeat_penalty,
            sample_rate=sample_rate,
            min_split_duration_s=min_split_duration_s,
            max_depth=max_depth,
            _depth=_depth + 1,
        )

        merged: list[dict[str, Any]] = []
        for seg in left_res["segments"]:
            merged.append(dict(seg))
        for seg in right_res["segments"]:
            s = round(max(0.0, min(duration_s, split_offset + float(seg["start"]))), 4)
            e = round(max(s, min(duration_s, split_offset + float(seg["end"]))), 4)
            merged.append(
                {
                    "start": s,
                    "end": e,
                    "speaker": str(seg.get("speaker") or ""),
                    "text": str(seg.get("text") or ""),
                }
            )
        merged.sort(key=lambda item: (item["start"], item["end"]))
        merged_degraded: list[dict[str, Any]] = [dict(r) for r in left_res.get("degraded_ranges") or ()]
        for rng in right_res.get("degraded_ranges") or ():
            s = round(max(0.0, min(duration_s, split_offset + float(rng["start"]))), 4)
            e = round(max(s, min(duration_s, split_offset + float(rng["end"]))), 4)
            merged_degraded.append(
                {
                    "start": s,
                    "end": e,
                    "reason": str(rng["reason"]),
                    "empty": bool(rng.get("empty", False)),
                }
            )
        merged_degraded.sort(key=lambda item: (item["start"], item["end"]))
        return {
            "raw_text": "\n".join(p for p in (left_res["raw_text"], right_res["raw_text"]) if p),
            "segments": merged,
            "truncated_at_cap": bool(left_res["truncated_at_cap"] or right_res["truncated_at_cap"]),
            "loop_detected": bool(left_res["loop_detected"] or right_res["loop_detected"]),
            "generated_tokens": int(left_res["generated_tokens"]) + int(right_res["generated_tokens"]),
            "bisected": True,
            "degraded_ranges": merged_degraded,
            "used_enhanced_retry": bool(
                left_res.get("used_enhanced_retry") or right_res.get("used_enhanced_retry")
            ),
        }

    segments = _extract_segments_from_decode(out, duration_s, loop_detected=loop_hit)
    trunc_hit = bool(out.truncated_at_cap)
    raw_text = out.text
    gen_tokens = int(out.generated_tokens)
    used_enhanced_retry = False

    # Retry ONLY empty looping leaves with tightened penalties (skip if caller already set >= enhanced values).
    if loop_hit and not segments:
        enh_rep = max(float(repetition_penalty), _LEAF_RETRY_MIN_REPETITION_PENALTY)
        enh_rec = max(float(recent_repeat_penalty), _LEAF_RETRY_MIN_RECENT_REPEAT_PENALTY)
        if enh_rep > float(repetition_penalty) or enh_rec > float(recent_repeat_penalty):
            used_enhanced_retry = True
            retry_out = engine.transcribe(
                audio,
                prompt,
                max_new_tokens=int(max_new_tokens),
                repetition_penalty=enh_rep,
                recent_repeat_window=int(recent_repeat_window),
                recent_repeat_min_count=int(recent_repeat_min_count),
                recent_repeat_penalty=enh_rec,
            )
            retry_loop = bool(getattr(retry_out, "loop_detected", False)) or detect_moss_repetition_loop(
                retry_out.text
            )
            retry_trunc = bool(retry_out.truncated_at_cap)
            retry_segs = _extract_segments_from_decode(retry_out, duration_s, loop_detected=retry_loop)
            gen_tokens += int(retry_out.generated_tokens)
            raw_text = retry_out.text
            segments = retry_segs
            loop_hit = retry_loop
            trunc_hit = retry_trunc

    degraded_ranges: list[dict[str, Any]] = []
    if loop_hit or trunc_hit:
        degraded_ranges.append(
            {
                "start": 0.0,
                "end": round(max(0.0, float(duration_s)), 4),
                "reason": "loop_detected" if loop_hit else "truncated_at_cap",
                "empty": len(segments) == 0,
            }
        )

    return {
        "raw_text": raw_text,
        "segments": segments,
        "truncated_at_cap": trunc_hit,
        "loop_detected": loop_hit,
        "generated_tokens": gen_tokens,
        "bisected": False,
        "degraded_ranges": degraded_ranges,
        "used_enhanced_retry": used_enhanced_retry,
    }


def run_worker_stdio_loop() -> int:
    """Child process entrypoint executing `MossGgmlEngine` over JSON lines."""
    from asr.moss_ggml_engine import MossGgmlEngine
    from core.media import load_wav_16k_float32

    engine: MossGgmlEngine | None = None
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                op = req.get("op")
                if op == "shutdown":
                    if engine is not None:
                        engine.close()
                        engine = None
                    sys.stdout.write(json.dumps({"ok": True}) + "\n")
                    sys.stdout.flush()
                    return 0

                if op == "load":
                    if engine is not None:
                        engine.close()
                        engine = None
                    engine = MossGgmlEngine(
                        runtime_dir=Path(req["runtime_dir"]),
                        model_path=Path(req["model_path"]),
                        mmproj_path=Path(req["mmproj_path"]),
                        gpu_device_index=int(req.get("gpu_index", 0)),
                    )
                    sys.stdout.write(json.dumps({"ok": True}) + "\n")
                    sys.stdout.flush()
                    continue

                if op == "transcribe":
                    if engine is None:
                        raise RuntimeError("MOSS engine is not loaded")
                    audio = load_wav_16k_float32(
                        req["wav_path"],
                        start_frame=req.get("start_frame"),
                        end_frame=req.get("end_frame"),
                    )
                    duration_s = float(req.get("duration_s") or (len(audio) / 16000.0))
                    res = transcribe_audio_with_bisect(
                        engine,
                        audio,
                        duration_s=duration_s,
                        prompt=str(req["prompt"]),
                        max_new_tokens=int(req["max_new_tokens"]),
                        tokens_per_second=float(
                            req.get("tokens_per_second", DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND)
                        ),
                        repetition_penalty=float(req.get("repetition_penalty", 1.10)),
                        recent_repeat_window=int(req.get("recent_repeat_window", 160)),
                        recent_repeat_min_count=int(req.get("recent_repeat_min_count", 5)),
                        recent_repeat_penalty=float(req.get("recent_repeat_penalty", 0.60)),
                    )
                    sys.stdout.write(
                        json.dumps(
                            {
                                "ok": True,
                                "raw_text": res["raw_text"],
                                "segments": res["segments"],
                                "truncated_at_cap": res["truncated_at_cap"],
                                "loop_detected": res["loop_detected"],
                                "generated_tokens": res["generated_tokens"],
                                "bisected": res["bisected"],
                                "degraded_ranges": res["degraded_ranges"],
                                "used_enhanced_retry": res["used_enhanced_retry"],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    sys.stdout.flush()
                    continue

                sys.stdout.write(
                    json.dumps({"ok": False, "error": f"Unknown op: {op!r}"}) + "\n"
                )
                sys.stdout.flush()
            except Exception as exc:
                fatal = is_fatal_cuda_error(exc)
                sys.stdout.write(
                    json.dumps(
                        {
                            "ok": False,
                            "fatal_cuda": fatal,
                            "error": f"{type(exc).__name__}: {exc}",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                sys.stdout.flush()
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(run_worker_stdio_loop())
