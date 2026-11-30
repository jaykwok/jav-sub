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
from asr.chunking import AudioChunkSpec
from asr.moss_spec import (
    build_moss_prompt,
    compute_moss_max_new_tokens,
    has_moss_segment_headers,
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
from core.hub import ensure_llama_runtime, resolve_gguf_files
from core.paths import WorkspacePaths, is_frozen
from core.settings import ConfigSnapshot

logger = logging.getLogger(__name__)


def _no_window_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


class AsrWorkerManager:
    """Manages a single warm `asr.worker` child process coordinated by `GpuCoordinator`."""

    def __init__(self, paths: WorkspacePaths, gpu: GpuCoordinator) -> None:
        self.paths = paths
        self.gpu = gpu
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._loaded_key: tuple[str, str, str] | None = None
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
        cancel_event: threading.Event | None,
    ) -> subprocess.Popen[str]:
        desired_key = (str(runtime_dir), str(model_path), str(mmproj_path))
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
    ) -> list[dict[str, Any]]:
        """Transcribe audio chunks on CUDA with content-addressed caching."""
        if not chunks:
            return []

        cache = AsrChunkCache(
            self.paths.asr_cache_dir,
            enabled=bool(snapshot.get("ASR_RESULT_CACHE_ENABLED", True)),
        )
        sig = compute_asr_signature(snapshot)
        total = len(chunks)

        by_index: dict[int, list[dict[str, Any]]] = {}
        uncached: list[AudioChunkSpec] = []
        for ch in chunks:
            cached = cache.get(sig, ch.pcm_sha256)
            if cached is not None:
                by_index[ch.index] = cached
            else:
                uncached.append(ch)

        if not uncached:
            if on_stage is not None:
                on_stage("asr_transcribing", total, total)
            return self._stitch_chunk_segments(chunks, by_index)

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
        model_path, mmproj_path = resolve_gguf_files(
            self.paths,
            snapshot,
            str(snapshot.get("ASR_MODEL_REPO")),
            (str(snapshot.get("ASR_MODEL_FILE")), str(snapshot.get("ASR_MMPROJ_FILE"))),
            (snapshot.raw("ASR_GGUF_PATH"), snapshot.raw("ASR_MMPROJ_PATH")),
            cancel_event=cancel_event,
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

        done_count = len(by_index)
        failed_chunks = 0

        with self.gpu.lease(
            "asr",
            cancel_event=cancel_event,
            timeout_s=float(snapshot.get("LOCAL_BACKEND_WAIT_TIMEOUT_S", 600.0)),
        ):
            proc = self._ensure_worker_loaded(
                runtime_dir,
                model_path,
                mmproj_path,
                cancel_event=cancel_event,
            )
            if on_stage is not None:
                on_stage("asr_transcribing", done_count, total)

            try:
                for ch in uncached:
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError("任务已取消")

                    max_tokens = compute_moss_max_new_tokens(
                        ch.duration_s,
                        explicit_cap=explicit_cap,
                        tokens_per_second=tok_per_s,
                    )
                    resp = self._send_command(
                        proc,
                        {
                            "op": "transcribe",
                            "wav_path": str(ch.wav_path),
                            "duration_s": ch.duration_s,
                            "prompt": prompt,
                            "max_new_tokens": max_tokens,
                            "repetition_penalty": rep_pen,
                            "recent_repeat_window": rec_win,
                            "recent_repeat_min_count": rec_min,
                            "recent_repeat_penalty": rec_pen,
                        },
                        timeout_s=timeout_s,
                        cancel_event=cancel_event,
                    )
                    if not resp.get("ok"):
                        err_msg = str(resp.get("error") or "未知转写异常")
                        if resp.get("fatal_cuda") or is_fatal_cuda_error(RuntimeError(err_msg)):
                            raise FatalCudaError(err_msg)
                        failed_chunks += 1
                        logger.warning("Skipping failed ASR chunk %s: %s", ch.index, err_msg)
                        by_index[ch.index] = []
                        # Re-ensure worker if previous chunk timed out and killed the process.
                        if resp.get("timeout"):
                            proc = self._ensure_worker_loaded(
                                runtime_dir,
                                model_path,
                                mmproj_path,
                                cancel_event=cancel_event,
                            )
                    else:
                        segs = list(resp.get("segments") or [])
                        raw_text = str(resp.get("raw_text") or "")
                        by_index[ch.index] = segs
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
            finally:
                max_idle = float(snapshot.get("ASR_STAGE_WORKER_MAX_IDLE_S", 300.0))
                self._schedule_idle_shutdown(max_idle)

        if failed_chunks > 0 and failed_chunks == len(uncached) and not any(by_index.values()):
            raise AppError(
                "ASR_ALL_CHUNKS_FAILED",
                f"全部 {failed_chunks} 个语音分块均转写超时或失败，任务已中止以防生成空字幕。",
            )

        return self._stitch_chunk_segments(chunks, by_index)

    @staticmethod
    def _stitch_chunk_segments(
        chunks: list[AudioChunkSpec],
        by_index: dict[int, list[dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        for ch in chunks:
            offset = ch.start_s
            for seg in by_index.get(ch.index, ()):
                text = str(seg.get("text") or "").strip()
                if not text:
                    continue
                s = round(max(ch.start_s, min(ch.end_s, offset + float(seg.get("start", 0.0)))), 4)
                e = round(max(s, min(ch.end_s, offset + float(seg.get("end", 0.0)))), 4)
                merged.append(
                    {
                        "start": s,
                        "end": e,
                        "speaker": str(seg.get("speaker") or ""),
                        "text": text,
                    }
                )
        merged.sort(key=lambda item: (item["start"], item["end"]))
        return merged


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
                    audio = load_wav_16k_float32(req["wav_path"])
                    duration_s = float(req.get("duration_s") or (len(audio) / 16000.0))
                    out = engine.transcribe(
                        audio,
                        str(req["prompt"]),
                        max_new_tokens=int(req["max_new_tokens"]),
                        repetition_penalty=float(req.get("repetition_penalty", 1.10)),
                        recent_repeat_window=int(req.get("recent_repeat_window", 160)),
                        recent_repeat_min_count=int(req.get("recent_repeat_min_count", 5)),
                        recent_repeat_penalty=float(req.get("recent_repeat_penalty", 0.60)),
                    )
                    segments = parse_moss_transcript(out.text, duration_s=duration_s)
                    if not segments and out.text.strip() and not has_moss_segment_headers(out.text):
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
                    sys.stdout.write(
                        json.dumps(
                            {
                                "ok": True,
                                "raw_text": out.text,
                                "segments": segments,
                                "truncated_at_cap": out.truncated_at_cap,
                                "generated_tokens": out.generated_tokens,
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
