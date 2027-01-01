"""Resident GPU (CUDA / Vulkan) MOSS ASR worker subprocess and parent IPC client."""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from asr.cache import AsrChunkCache, compute_asr_signature
from asr.chunking import AudioChunkSpec, plan_seam_window_spec, slice_seam_window_wav
from asr.moss_ggml_engine import (
    DEFAULT_ASR_MAX_MANUAL_PARALLEL,
    DEFAULT_BASE_N_CTX,
    AsrConcurrencyPlan,
    compute_moss_pool_ctx,
    estimate_moss_vram_mib,
    plan_asr_concurrency,
)
from asr.moss_spec import (
    DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND,
    build_moss_prompt,
    compute_moss_max_new_tokens,
    detect_moss_repetition_loop,
    has_moss_structural_markers,
    inspect_moss_raw_structure,
    is_allowlisted_non_speech_event,
    normalize_japanese_text,
    parse_moss_transcript,
)
from subtitles.vocalisation import classify_vocalisation_tokens
from core.errors import (
    AppError,
    FatalCudaError,
    JobCancelledError,
    format_exit_code,
    is_fatal_cuda_error,
    is_fatal_ntstatus_exit_code,
    is_oom_error_text,
)
from core.gpu import (
    DEFAULT_MIN_PHYSICAL_VRAM_MB,
    GpuCoordinator,
    GpuTarget,
    SlotFileLockGuard,
    allow_all_vulkan_discrete_devices,
    require_cuda_gpu,
    terminate_process_tree,
)
from core.hub import ensure_llama_runtime
from core.model_updater import ensure_asr_model_pair, inspect_local_asr_pair
from core.paths import WorkspacePaths, no_window_kwargs as _no_window_kwargs
from core.settings import ConfigSnapshot

logger = logging.getLogger(__name__)


class AsrWorkerManager:
    """Manages a single warm `asr.worker` child process coordinated by `GpuCoordinator`."""

    def __init__(
        self,
        paths: WorkspacePaths,
        gpu: GpuCoordinator,
        *,
        gpu_index: int = 0,
        gpu_target: GpuTarget | None = None,
        slot_lock: SlotFileLockGuard | None = None,
        has_peers_fn: Callable[[], bool] | None = None,
        idle_poll_interval_s: float = 0.5,
    ) -> None:
        self.paths = paths
        self.gpu = gpu
        self.gpu_target = gpu_target
        self.gpu_index = (
            max(0, int(gpu_target.probe_index)) if gpu_target is not None else max(0, int(gpu_index))
        )
        self._slot_lock = slot_lock
        self._has_peers_fn = has_peers_fn
        self._idle_poll_interval_s = max(0.05, float(idle_poll_interval_s))
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._loaded_base_key: tuple[Any, ...] | None = None
        self._loaded_parallel: int = 1
        self._loaded_ctx: int = DEFAULT_BASE_N_CTX
        self._loaded_unified: bool = False
        self._loaded_auto: bool = False
        self._loaded_cold_single: bool = False
        self._worker_log_path: Path | None = None
        self._idle_timer: threading.Timer | None = None
        self.gpu.register_evict_hook("asr", self.shutdown)

    def shutdown(self, *, force: bool = False) -> bool:
        with self._lock:
            self._cancel_idle_timer_unlocked()
            proc = self._proc
            self._proc = None
            self._loaded_base_key = None
            self._loaded_parallel = 1
            self._loaded_ctx = DEFAULT_BASE_N_CTX
            self._loaded_unified = False
            self._loaded_auto = False
            self._loaded_cold_single = False
        if proc is None:
            if self._slot_lock is not None:
                self._slot_lock.mark_asr_resident(False)
            return True

        def _close_pipes(*, close_stdout: bool = True) -> None:
            pipes = (getattr(proc, "stdin", None), getattr(proc, "stdout", None)) if close_stdout else (getattr(proc, "stdin", None),)
            for pipe in pipes:
                if pipe is not None and not getattr(pipe, "closed", False):
                    try:
                        pipe.close()
                    except Exception:
                        pass

        if proc.poll() is not None:
            _close_pipes()
            if self._slot_lock is not None:
                self._slot_lock.mark_asr_resident(False)
            return True
        if not force:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                proc.wait(timeout=4.0)
                _close_pipes()
                if self._slot_lock is not None:
                    self._slot_lock.mark_asr_resident(False)
                return True
            except Exception:
                pass
        else:
            _close_pipes(close_stdout=False)
        stopped = terminate_process_tree(proc, timeout_s=5.0)
        if not stopped and proc.poll() is None:
            # Child is still alive and another thread may hold stdout's BufferedReader lock in readline();
            # skip closing stdout so cancellation/cleanup never deadlocks.
            _close_pipes(close_stdout=False)
            self.gpu.record_stuck_process("asr", proc)
            return False
        _close_pipes()
        if self._slot_lock is not None:
            self._slot_lock.mark_asr_resident(False)
        return True

    def _ensure_worker_stopped(self, *, force: bool = False) -> None:
        if not self.shutdown(force=force) or self.gpu.status_snapshot().get("stuck"):
            raise AppError(
                "GPU_CLEANUP_PENDING",
                "旧的语音识别进程尚未退出，请点击顶部「重试清理」后再试。",
            )

    def _cancel_idle_timer_unlocked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_tick_unlocked(self, deadline: float, *, force_poll: bool = False) -> None:
        if force_poll:
            delay = self._idle_poll_interval_s
        else:
            remaining = max(0.0, deadline - time.monotonic())
            delay = (
                min(self._idle_poll_interval_s, remaining)
                if self._has_peers_fn is not None
                else remaining
            )
            delay = max(0.01, delay)
        timer = threading.Timer(delay, self._on_idle_tick, args=(deadline,))
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _reap_dead_proc_or_schedule(
        self,
        deadline: float,
        *,
        clear_timer: bool = False,
        schedule: bool = False,
        force_poll: bool = False,
    ) -> bool:
        """Reap an exited idle child process (releasing its slot lock) or optionally schedule the next tick.

        Returns True iff a live child process remains attached.
        """
        dead_proc: subprocess.Popen[str] | None = None
        with self._lock:
            if clear_timer:
                self._idle_timer = None
            if self._proc is None:
                return False
            if self._proc.poll() is not None:
                dead_proc = self._proc
                self._proc = None
                self._loaded_base_key = None
                self._loaded_parallel = 1
                self._loaded_ctx = DEFAULT_BASE_N_CTX
                self._loaded_unified = False
                self._loaded_auto = False
                self._loaded_cold_single = False
            elif schedule and self._idle_timer is None:
                self._schedule_idle_tick_unlocked(deadline, force_poll=force_poll)
                return True
            else:
                return True
        for pipe in (getattr(dead_proc, "stdin", None), getattr(dead_proc, "stdout", None)):
            if pipe is not None and not getattr(pipe, "closed", False):
                try:
                    pipe.close()
                except Exception:
                    pass
        with self._lock:
            still_empty = self._proc is None
        if still_empty and self._slot_lock is not None:
            self._slot_lock.mark_asr_resident(False)
        return False

    def _on_idle_tick(self, deadline: float) -> None:
        if not self._reap_dead_proc_or_schedule(deadline, clear_timer=True, schedule=False):
            return
        if self._slot_lock is not None and self._slot_lock.is_job_held():
            # Job still holds GPU (e.g. online API translation after ASR): preserve original deadline
            # and keep polling at normal interval so idle shutdown never gets dropped or tight-spins.
            self._reap_dead_proc_or_schedule(deadline, schedule=True, force_poll=True)
            return
        peer_present = False
        if self._has_peers_fn is not None:
            try:
                peer_present = bool(self._has_peers_fn())
            except Exception:
                peer_present = False
        if peer_present or time.monotonic() >= deadline:
            if self._slot_lock is not None and self._slot_lock.is_job_held():
                self._reap_dead_proc_or_schedule(deadline, schedule=True, force_poll=True)
                return
            if peer_present:
                logger.info("Evicting idle ASR worker to yield GPU to another workspace instance.")
            self.shutdown()
            return
        self._reap_dead_proc_or_schedule(deadline, schedule=True, force_poll=False)

    def _schedule_idle_shutdown(self, max_idle_s: float) -> None:
        if max_idle_s <= 0:
            self.shutdown()
            return
        if self._has_peers_fn is not None:
            try:
                if self._has_peers_fn():
                    self.shutdown()
                    return
            except Exception:
                pass
        with self._lock:
            self._cancel_idle_timer_unlocked()
            if self._proc is None:
                return
            deadline = time.monotonic() + float(max_idle_s)
            self._schedule_idle_tick_unlocked(deadline)

    def _spawn_worker_command(self) -> list[str]:
        return [sys.executable, "-m", "asr.worker"]

    def _try_reuse_warm_worker(
        self,
        base_key: tuple[Any, ...],
        *,
        raw_parallel: Any,
        uncached_count: int,
    ) -> tuple[subprocess.Popen[str], AsrConcurrencyPlan] | None:
        with self._lock:
            if (
                self._proc is None
                or self._proc.poll() is not None
                or self._loaded_base_key != base_key
            ):
                return None

            is_manual = isinstance(raw_parallel, int) and not isinstance(raw_parallel, bool)
            if is_manual:
                req_k = max(1, min(DEFAULT_ASR_MAX_MANUAL_PARALLEL, int(raw_parallel)))
                req_ctx = compute_moss_pool_ctx(req_k)
                req_unified = req_k > 1
                if (
                    self._loaded_parallel != req_k
                    or self._loaded_ctx != req_ctx
                    or self._loaded_unified != req_unified
                ):
                    return None
            else:
                if uncached_count > 1 and (not self._loaded_auto or self._loaded_cold_single):
                    return None

            self._cancel_idle_timer_unlocked()
            plan = AsrConcurrencyPlan(
                parallel=self._loaded_parallel,
                n_ctx=self._loaded_ctx,
                kv_unified=self._loaded_unified,
                estimated_vram_mib=estimate_moss_vram_mib(self._loaded_parallel, self._loaded_ctx),
                auto=self._loaded_auto,
            )
            return (self._proc, plan)

    def _ensure_worker_loaded(
        self,
        runtime_dir: Path,
        model_path: Path,
        mmproj_path: Path,
        *,
        model_sha256: str = "",
        mmproj_sha256: str = "",
        gpu_index: int = 0,
        gpu_device_name: str = "",
        expected_gpu_name: str = "",
        expected_gpu_total_mb: int = 0,
        backend: str = "",
        allow_non_amd_vulkan: bool = False,
        n_seq_max: int = 1,
        n_ctx: int = DEFAULT_BASE_N_CTX,
        kv_unified: bool = False,
        auto_fallback_parallel: bool = False,
        cold_single: bool = False,
        cancel_event: threading.Event | None,
        on_status: Callable[[str], None] | None = None,
    ) -> subprocess.Popen[str]:
        req_seq_max = max(1, int(n_seq_max))
        req_ctx = int(n_ctx)
        req_unified = bool(kv_unified) if req_seq_max > 1 else False
        req_auto = bool(auto_fallback_parallel)
        eff_backend = str(backend or "").strip().lower()
        eff_dev_name = str(gpu_device_name or "").strip()
        eff_exp_name = str(expected_gpu_name or "").strip()
        eff_exp_vram = max(0, int(expected_gpu_total_mb or 0))
        base_key = (
            str(runtime_dir),
            str(model_path),
            str(mmproj_path),
            str(model_sha256 or "").lower(),
            str(mmproj_sha256 or "").lower(),
            int(gpu_index),
            eff_dev_name,
            eff_exp_name,
            eff_exp_vram,
            eff_backend,
            bool(allow_non_amd_vulkan),
        )
        with self._lock:
            self._cancel_idle_timer_unlocked()
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._loaded_base_key == base_key
            ):
                exact_match = (
                    self._loaded_parallel == req_seq_max
                    and self._loaded_ctx == req_ctx
                    and self._loaded_unified == req_unified
                )
                auto_match = (
                    req_auto
                    and self._loaded_auto
                    and not self._loaded_cold_single
                    and not cold_single
                )
                if exact_match or auto_match:
                    return self._proc

        self._ensure_worker_stopped()

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")

        if on_status is not None:
            on_status("正在加载语音识别模型，请稍候...")

        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        src_dir = str((self.paths.root / "src").resolve())
        env["PYTHONPATH"] = src_dir + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONIOENCODING"] = "utf-8"
        if eff_backend != "vulkan":
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

        log_suffix = f"-gpu{self.gpu_index}" if self.gpu_index > 0 else ""
        log_path = self.paths.logs_dir / f"asr-worker{log_suffix}-{int(time.time())}.log"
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

        with self._lock:
            self._proc = proc
            self._worker_log_path = log_path
            self._loaded_base_key = None
            self._loaded_parallel = 1
            self._loaded_ctx = DEFAULT_BASE_N_CTX
            self._loaded_unified = False
            self._loaded_auto = False
            self._loaded_cold_single = False
        if self._slot_lock is not None:
            self._slot_lock.mark_asr_resident(True)

        resp = self._send_command(
            proc,
            {
                "op": "load",
                "runtime_dir": str(runtime_dir),
                "model_path": str(model_path),
                "mmproj_path": str(mmproj_path),
                "gpu_index": int(gpu_index),
                "gpu_device_name": eff_dev_name,
                "expected_gpu_name": eff_exp_name,
                "expected_gpu_total_mb": eff_exp_vram,
                "backend": eff_backend,
                "allow_non_amd_vulkan": bool(allow_non_amd_vulkan),
                "n_seq_max": req_seq_max,
                "n_ctx": req_ctx,
                "kv_unified": req_unified,
                "auto_fallback_parallel": req_auto,
            },
            timeout_s=180.0,
            cancel_event=cancel_event,
        )
        if not resp.get("ok"):
            self.shutdown(force=True)
            err = str(resp.get("error") or "ASR worker 模型加载失败")
            if is_oom_error_text(err):
                raise AppError("OUT_OF_MEMORY", err)
            if resp.get("fatal_cuda") or is_fatal_cuda_error(RuntimeError(err)):
                raise FatalCudaError(err)
            raise AppError("ASR_LOAD_FAILED", err)

        actual_parallel = max(1, int(resp.get("n_seq_max") or req_seq_max))
        actual_ctx = int(resp.get("n_ctx") or req_ctx)
        actual_unified = bool(
            resp.get("kv_unified") if "kv_unified" in resp else (actual_parallel > 1 and req_unified)
        )
        with self._lock:
            self._loaded_base_key = base_key
            self._loaded_parallel = actual_parallel
            self._loaded_ctx = actual_ctx
            self._loaded_unified = actual_unified
            self._loaded_auto = req_auto
            self._loaded_cold_single = bool(cold_single)
        if on_status is not None:
            if actual_parallel > 1:
                on_status(f"语音识别引擎已就绪（{actual_parallel} 路并发）")
            else:
                on_status("语音识别引擎已就绪")
        return proc

    def _current_worker_log_offset(self) -> int:
        with self._lock:
            log_path = self._worker_log_path
        if log_path is None:
            return 0
        try:
            return max(0, int(log_path.stat().st_size))
        except OSError:
            return 0

    def _build_worker_crash_error(
        self,
        proc: subprocess.Popen[str],
        exit_code: int | None = None,
        *,
        log_offset: int = 0,
    ) -> AppError:
        code = exit_code if exit_code is not None else proc.poll()
        if code is None:
            try:
                code = proc.wait(timeout=1.0)
            except Exception:
                code = proc.poll()
        with self._lock:
            log_path = self._worker_log_path
        tail_lower = ""
        if log_path is not None and log_path.is_file():
            try:
                with log_path.open("rb") as fh:
                    fh.seek(0, os.SEEK_END)
                    size = fh.tell()
                    eff_offset = int(log_offset) if 0 <= int(log_offset) <= size else 0
                    start = max(eff_offset, size - 4096)
                    if start < size:
                        fh.seek(start)
                        tail_lower = fh.read(size - start).decode("utf-8", errors="replace").lower()
            except OSError:
                tail_lower = ""
        if (
            "provided ptx was compiled with an unsupported toolchain" in tail_lower
            or "driver version is insufficient" in tail_lower
        ):
            return FatalCudaError(
                "NVIDIA 显卡驱动版本过旧，不支持当前 CUDA 13 推理运行库。"
                "请更新至最新官方 NVIDIA 驱动并重启电脑（或在 config/config.json 中将 GPU_BACKEND 设为 vulkan）。"
            )
        if not is_fatal_ntstatus_exit_code(code) and (
            "out of memory" in tail_lower
            or "outofdevicememory" in tail_lower
            or "out_of_device_memory" in tail_lower
        ):
            return AppError(
                "OUT_OF_MEMORY",
                "显卡显存不足，请关闭其他占用显存的程序后重试（需 ≥ 8 GB 显存）。",
            )
        if code is None:
            return FatalCudaError(
                "ASR GPU 子进程通信意外中断（暂未获取退出码），请查看 logs/asr-worker-*.log。"
            )
        code_str = format_exit_code(code)
        return FatalCudaError(
            f"ASR GPU 子进程异常中断（退出状态：{code_str}），请查看 logs/asr-worker-*.log。"
        )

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
        log_offset = self._current_worker_log_offset()

        def _io() -> None:
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line:
                    raise self._build_worker_crash_error(proc, log_offset=log_offset)
                result_box.update(json.loads(line))
            except BaseException as exc:
                err_box.append(exc)

        worker_thread = threading.Thread(target=_io, daemon=True)
        worker_thread.start()
        deadline = time.monotonic() + max(1.0, float(timeout_s))

        while worker_thread.is_alive():
            if cancel_event is not None and cancel_event.is_set():
                self.shutdown(force=True)
                raise JobCancelledError("任务已取消")
            if time.monotonic() >= deadline:
                self._ensure_worker_stopped(force=True)
                action_label = "模型加载超时" if payload.get("op") == "load" else "单块转写超时"
                return {"ok": False, "timeout": True, "error": f"{action_label} (>{timeout_s:.0f}s)"}
            worker_thread.join(timeout=0.1)

        if err_box:
            self.shutdown(force=True)
            raise err_box[0]
        return result_box

    def _send_batch_command(
        self,
        proc: subprocess.Popen[str],
        payload: dict[str, Any],
        *,
        activity_timeout_s: float,
        cancel_event: threading.Event | None,
        on_chunk_done: Callable[[dict[str, Any]], None],
    ) -> dict[str, Any]:
        line_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        log_offset = self._current_worker_log_offset()

        def _io() -> None:
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                proc.stdin.flush()
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        line_queue.put(("eof", proc.poll()))
                        return
                    msg = json.loads(line)
                    line_queue.put(("msg", msg))
                    event = msg.get("event")
                    if event in ("batch_done", "batch_error") or (
                        event is None and "ok" in msg
                    ):
                        return
            except BaseException as exc:
                line_queue.put(("err", exc))

        reader = threading.Thread(target=_io, daemon=True)
        reader.start()
        last_activity = time.monotonic()
        timeout_limit = max(1.0, float(activity_timeout_s))

        while True:
            if cancel_event is not None and cancel_event.is_set():
                self.shutdown(force=True)
                raise JobCancelledError("任务已取消")
            if (time.monotonic() - last_activity) >= timeout_limit:
                self._ensure_worker_stopped(force=True)
                return {
                    "ok": False,
                    "timeout": True,
                    "error": f"批量转写超时无响应 (>{timeout_limit:.0f}s)",
                }
            try:
                kind, value = line_queue.get(timeout=0.1)
            except queue.Empty:
                if not reader.is_alive():
                    crash_err = self._build_worker_crash_error(proc, log_offset=log_offset)
                    self.shutdown(force=True)
                    raise crash_err from None
                continue

            if kind == "err":
                self.shutdown(force=True)
                raise value
            if kind == "eof":
                crash_err = self._build_worker_crash_error(
                    proc,
                    exit_code=value,
                    log_offset=log_offset,
                )
                self.shutdown(force=True)
                raise crash_err

            msg = value
            event = msg.get("event")
            if event == "chunk_progress":
                last_activity = time.monotonic()
                continue
            if event == "chunk_done":
                last_activity = time.monotonic()
                try:
                    on_chunk_done(msg)
                except BaseException:
                    self.shutdown(force=True)
                    raise
                continue
            return msg

    def transcribe_chunks(
        self,
        chunks: list[AudioChunkSpec],
        snapshot: ConfigSnapshot,
        *,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str, int, int], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        out_degraded_ranges: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Transcribe audio chunks on GPU (CUDA / Vulkan) with content-addressed caching."""
        if not chunks:
            return []
        with AsrChunkCache(
            self.paths.asr_cache_dir,
            enabled=bool(snapshot.get("ASR_RESULT_CACHE_ENABLED", True)),
        ) as cache:
            return self._transcribe_chunks_with_cache(
                chunks,
                snapshot,
                cache,
                cancel_event=cancel_event,
                on_stage=on_stage,
                on_status=on_status,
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
        on_status: Callable[[str], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
        out_degraded_ranges: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        # Inspect local active model identity strictly offline before touching GPU or Hub.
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

        def _resolve_gpu_binding(dev: Any) -> tuple[str, int, str, str, int]:
            b_name = str(getattr(dev, "backend", "") or "").strip().lower()
            idx_val = (
                int(dev.index)
                if dev is not None
                else (
                    int(self.gpu_target.device_index)
                    if self.gpu_target is not None
                    else int(self.gpu_index)
                )
            )
            shifted = (
                dev is not None
                and self.gpu_target is not None
                and int(dev.index) != int(self.gpu_target.device_index)
            )
            if b_name == "cuda":
                rt_name = (
                    str(getattr(dev, "runtime_name", "") or "").strip()
                    or f"CUDA{idx_val}"
                )
            else:
                rt_name = str(getattr(dev, "runtime_name", "") or "").strip() or (
                    ""
                    if shifted
                    else (str(self.gpu_target.runtime_name).strip() if self.gpu_target is not None else "")
                )
            vk_name = (
                (str(self.gpu_target.name).strip() if self.gpu_target is not None else "")
                or str(getattr(dev, "name", "") or "").strip()
                if b_name == "vulkan"
                else ""
            )
            vk_vram = (
                (int(self.gpu_target.total_mb) if self.gpu_target is not None else 0)
                or int(getattr(dev, "total_mb", 0) or 0)
                if b_name == "vulkan"
                else 0
            )
            return (b_name, idx_val, rt_name, vk_name, vk_vram)

        min_vram = int(snapshot.get("GPU_MIN_PHYSICAL_VRAM_MB", DEFAULT_MIN_PHYSICAL_VRAM_MB))
        selected_gpu = require_cuda_gpu(
            gpu_index=self.gpu_index,
            gpu_target=self.gpu_target,
            min_physical_vram_mb=min_vram,
            snapshot=snapshot,
        )
        (
            worker_backend,
            worker_gpu_index,
            worker_gpu_name,
            expected_vk_name,
            expected_vk_vram,
        ) = _resolve_gpu_binding(selected_gpu)

        if on_stage is not None:
            on_stage("asr_loading", 0, 1)

        runtime_dir = ensure_llama_runtime(
            self.paths,
            snapshot,
            require_ggml_dlls=True,
            cancel_event=cancel_event,
            on_status=on_status,
        )
        active_pair = (
            local_pair
            if local_pair is not None
            else ensure_asr_model_pair(
                self.paths,
                snapshot,
                cancel_event=cancel_event,
                on_status=on_status,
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
            snapshot.raw("ASR_PROMPT"),
            snapshot.raw("ASR_HOTWORDS"),
            source_lang=snapshot.asr_source_lang,
        )
        timeout_s = float(snapshot.get("ASR_TRANSCRIPTION_TIMEOUT_S", 600.0))
        tok_per_s = float(snapshot.get("ASR_DECODE_TOKENS_PER_SECOND", 22.0))
        explicit_cap = snapshot.get("ASR_MAX_NEW_TOKENS")
        rep_pen = float(snapshot.get("ASR_REPETITION_PENALTY", 1.10))
        rec_win = int(snapshot.get("ASR_RECENT_REPEAT_WINDOW", 160))
        rec_min = int(snapshot.get("ASR_RECENT_REPEAT_MIN_COUNT", 5))
        rec_pen = float(snapshot.get("ASR_RECENT_REPEAT_PENALTY", 0.60))

        seams: list[dict[str, Any]] = pre_seams
        global_map = {}

        allow_non_amd_vk = allow_all_vulkan_discrete_devices(snapshot)
        raw_asr_parallel = snapshot.get("ASR_PARALLEL", "auto")
        base_key = (
            str(runtime_dir),
            str(model_path),
            str(mmproj_path),
            str(model_sha256 or "").lower(),
            str(mmproj_sha256 or "").lower(),
            int(worker_gpu_index),
            worker_gpu_name,
            expected_vk_name,
            expected_vk_vram,
            worker_backend,
            bool(allow_non_amd_vk),
        )

        with self.gpu.lease(
            "asr",
            cancel_event=cancel_event,
            timeout_s=float(snapshot.get("LOCAL_BACKEND_WAIT_TIMEOUT_S", 600.0)),
        ):
            reused = self._try_reuse_warm_worker(
                base_key,
                raw_parallel=raw_asr_parallel,
                uncached_count=len(uncached),
            )
            if reused is not None:
                proc, asr_plan = reused
            else:
                # Evict any incompatible or cold-single warm ASR worker BEFORE probing VRAM
                # so its memory is freed and not double-counted against the new concurrency plan.
                with self._lock:
                    had_old_worker = self._proc is not None and self._proc.poll() is None
                if had_old_worker:
                    self._ensure_worker_stopped()
                plan_gpu = selected_gpu
                if selected_gpu is not None and (had_old_worker or raw_asr_parallel == "auto"):
                    refreshed = require_cuda_gpu(
                        gpu_index=self.gpu_index,
                        gpu_target=self.gpu_target,
                        min_physical_vram_mb=min_vram,
                        snapshot=snapshot,
                    )
                    if refreshed is not None:
                        plan_gpu = refreshed
                        (
                            worker_backend,
                            worker_gpu_index,
                            worker_gpu_name,
                            expected_vk_name,
                            expected_vk_vram,
                        ) = _resolve_gpu_binding(refreshed)
                asr_plan = plan_asr_concurrency(
                    plan_gpu,
                    raw_asr_parallel,
                    model_path=model_path,
                    mmproj_path=mmproj_path,
                )
                is_cold_single = False
                if asr_plan.auto and asr_plan.parallel > 1 and len(uncached) <= 1:
                    asr_plan = AsrConcurrencyPlan(
                        parallel=1,
                        n_ctx=DEFAULT_BASE_N_CTX,
                        kv_unified=False,
                        estimated_vram_mib=estimate_moss_vram_mib(
                            1,
                            DEFAULT_BASE_N_CTX,
                            backend=str(getattr(plan_gpu, "backend", "cuda") or "cuda"),
                        ),
                        auto=True,
                    )
                    is_cold_single = True
                proc = self._ensure_worker_loaded(
                    runtime_dir,
                    model_path,
                    mmproj_path,
                    model_sha256=model_sha256,
                    mmproj_sha256=mmproj_sha256,
                    gpu_index=worker_gpu_index,
                    gpu_device_name=worker_gpu_name,
                    expected_gpu_name=expected_vk_name,
                    expected_gpu_total_mb=expected_vk_vram,
                    backend=worker_backend,
                    allow_non_amd_vulkan=allow_non_amd_vk,
                    n_seq_max=asr_plan.parallel,
                    n_ctx=asr_plan.n_ctx,
                    kv_unified=asr_plan.kv_unified,
                    auto_fallback_parallel=asr_plan.auto,
                    cold_single=is_cold_single,
                    cancel_event=cancel_event,
                    on_status=on_status,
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
                    if proc is None or (hasattr(proc, "poll") and proc.poll() is not None):
                        proc = self._ensure_worker_loaded(
                            runtime_dir,
                            model_path,
                            mmproj_path,
                            model_sha256=model_sha256,
                            mmproj_sha256=mmproj_sha256,
                            gpu_index=worker_gpu_index,
                            gpu_device_name=worker_gpu_name,
                            expected_gpu_name=expected_vk_name,
                            expected_gpu_total_mb=expected_vk_vram,
                            backend=worker_backend,
                            allow_non_amd_vulkan=allow_non_amd_vk,
                            n_seq_max=1,
                            n_ctx=DEFAULT_BASE_N_CTX,
                            kv_unified=False,
                            auto_fallback_parallel=False,
                            cold_single=True,
                            cancel_event=cancel_event,
                        )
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
                    if is_oom_error_text(err_msg):
                        self.shutdown(force=True)
                        raise AppError("OUT_OF_MEMORY", err_msg)
                    if resp.get("fatal_cuda") or is_fatal_cuda_error(RuntimeError(err_msg)):
                        self.shutdown(force=True)
                        raise FatalCudaError(err_msg)
                    if resp.get("timeout"):
                        proc = None
                    if attempt + 1 < attempts:
                        logger.warning("%s failed on attempt %d, retrying: %s", label, attempt + 1, err_msg)
                return (None, err_msg)

            def _emit_warning(msg: str) -> None:
                logger.warning("%s", msg)
                if on_warning is not None:
                    on_warning(msg)

            total_audio_duration_s = sum(max(0.0, float(c.duration_s)) for c in chunks)
            tol_mode, tol_ratio, tol_max_s = _resolve_degraded_tolerance(snapshot)
            max_allowed_empty_s = min(
                tol_max_s,
                total_audio_duration_s * tol_ratio,
            )
            global_degraded_ranges: list[dict[str, Any]] = []
            degraded_empty_duration_s = 0.0

            def _handle_chunk_result(ch: AudioChunkSpec, resp: dict[str, Any]) -> None:
                nonlocal done_count, degraded_empty_duration_s
                segs = list(resp.get("segments") or [])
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
                        if re_ <= rs:
                            continue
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
                    relaxed_hint = (
                        "若确认该区间主要为非对白内容，可将 ASR_DEGRADED_TOLERANCE 设为 relaxed 后重试。"
                        if tol_mode != "relaxed"
                        else "请检查音频或重试。"
                    )
                    raise AppError(
                        "ASR_CHUNK_FAILED",
                        f"语音识别在 {span_desc} 持续截断或重复循环且未产出有效字幕，"
                        f"累计异常空段 {degraded_empty_duration_s:.1f}s 已超过当前容错上限"
                        f"（{max_allowed_empty_s:.0f}s，模式：{tol_mode}）。该异常分块未写入缓存，{relaxed_hint}",
                    )

                init_tok = resp.get("initial_generated_tokens")
                gen_tok = resp.get("generated_tokens")
                tok_note = f"{init_tok}->{gen_tok}" if init_tok is not None else f"{gen_tok}"
                diag_tail = (
                    f"{worker_backend or 'auto'} / {self._loaded_parallel}路 / "
                    f"ctx={self._loaded_ctx} / tokens={tok_note}"
                )

                if resp.get("serial_empty_rechecked") and segs and not chunk_degraded_global:
                    logger.warning(
                        "ASR chunk %s (%.1fs) returned empty in concurrent batch and was recovered via serial recheck "
                        "(backend=%s, parallel=%d, n_ctx=%d, initial_tokens=%s, gen_tokens=%s, segments=%d).",
                        ch.index,
                        ch.duration_s,
                        worker_backend or "auto",
                        self._loaded_parallel,
                        self._loaded_ctx,
                        init_tok,
                        gen_tok,
                        len(segs),
                    )
                    if on_status is not None:
                        on_status(
                            f"语音识别分块 #{ch.index + 1}（{ch.duration_s:.1f}s）并发空输出已单路复核救回 {len(segs)} 段（{diag_tail}）"
                        )
                elif resp.get("bisected") and segs and not chunk_degraded_global:
                    logger.warning(
                        "ASR chunk %s (%.1fs) hit loop/cap and was recovered via automatic sub-chunk bisection "
                        "(backend=%s, parallel=%d, n_ctx=%d, initial_tokens=%s, gen_tokens=%s, segments=%d).",
                        ch.index,
                        ch.duration_s,
                        worker_backend or "auto",
                        self._loaded_parallel,
                        self._loaded_ctx,
                        init_tok,
                        gen_tok,
                        len(segs),
                    )
                    if on_status is not None:
                        on_status(
                            f"语音识别分块 #{ch.index + 1}（{ch.duration_s:.1f}s）已通过自动二分恢复 {len(segs)} 段（{diag_tail}）"
                        )

                if chunk_empty_ranges:
                    span_desc = "、".join(
                        f"{_format_hms(r['start'])}–{_format_hms(r['end'])}"
                        for r in chunk_empty_ranges
                    )
                    _emit_warning(
                        f"语音识别存在未恢复区间：{span_desc} 经细分与重试后仍未能正常解码，"
                        f"已跳过该区间并继续处理（未写入缓存，{diag_tail}），其余字幕正常保留，建议检查对应时间段。"
                    )
                elif chunk_degraded_global:
                    span_desc = "、".join(
                        f"{_format_hms(r['start'])}–{_format_hms(r['end'])}"
                        for r in chunk_degraded_global
                    )
                    _emit_warning(
                        f"语音识别区间 {span_desc} 存在局部截断或循环，已保留有效片段（未写入缓存，{diag_tail}），建议复核该段字幕。"
                    )

                by_index[ch.index] = segs
                suspicious_empty_bisect = bool(resp.get("bisected")) and not segs
                if (
                    trunc_flag
                    or loop_flag
                    or chunk_degraded_global
                    or used_enhanced_retry
                    or suspicious_empty_bisect
                ):
                    logger.warning(
                        "ASR chunk %s (%.1fs) ended with degraded/enhanced/empty-bisect flag; skipping cache write "
                        "(backend=%s, parallel=%d, n_ctx=%d, gen_tokens=%s, segments=%d).",
                        ch.index,
                        ch.duration_s,
                        worker_backend or "auto",
                        self._loaded_parallel,
                        self._loaded_ctx,
                        gen_tok,
                        len(segs),
                    )
                else:
                    cache.put(sig, ch.pcm_sha256, segs)

                done_count += 1
                if on_stage is not None:
                    on_stage("asr_transcribing", done_count, total)

            try:
                serial_queue: list[AudioChunkSpec] = list(uncached)
                use_batch = (
                    asr_plan.parallel > 1
                    and self._loaded_parallel > 1
                    and len(uncached) > 1
                )
                if use_batch:
                    remaining_by_id: dict[int, AudioChunkSpec] = {ch.index: ch for ch in uncached}
                    batch_items_payload: list[dict[str, Any]] = []
                    for ch in uncached:
                        item_entry: dict[str, Any] = {
                            "item_id": int(ch.index),
                            "wav_path": str(ch.wav_path),
                            "duration_s": float(ch.duration_s),
                            "max_new_tokens": int(
                                compute_moss_max_new_tokens(
                                    ch.duration_s,
                                    explicit_cap=explicit_cap,
                                    tokens_per_second=tok_per_s,
                                )
                            ),
                        }
                        if ch.start_frame is not None:
                            item_entry["start_frame"] = int(ch.start_frame)
                        if ch.end_frame is not None:
                            item_entry["end_frame"] = int(ch.end_frame)
                        batch_items_payload.append(item_entry)

                    def _on_batch_chunk(msg: dict[str, Any]) -> None:
                        item_id = int(msg["item_id"])
                        ch_done = remaining_by_id.pop(item_id, None)
                        if ch_done is not None:
                            _handle_chunk_result(ch_done, msg)

                    batch_resp = self._send_batch_command(
                        proc,
                        {
                            "op": "transcribe_batch",
                            "items": batch_items_payload,
                            "prompt": prompt,
                            "tokens_per_second": tok_per_s,
                            "repetition_penalty": rep_pen,
                            "recent_repeat_window": rec_win,
                            "recent_repeat_min_count": rec_min,
                            "recent_repeat_penalty": rec_pen,
                        },
                        activity_timeout_s=timeout_s,
                        cancel_event=cancel_event,
                        on_chunk_done=_on_batch_chunk,
                    )
                    if not batch_resp.get("ok"):
                        err_msg = str(batch_resp.get("error") or "批量转写异常")
                        if is_oom_error_text(err_msg):
                            self.shutdown(force=True)
                            raise AppError("OUT_OF_MEMORY", err_msg)
                        if batch_resp.get("fatal_cuda") or is_fatal_cuda_error(RuntimeError(err_msg)):
                            self.shutdown(force=True)
                            raise FatalCudaError(err_msg)
                        logger.warning(
                            "ASR concurrent batch interrupted with %d remaining chunks, falling back to serial recovery: %s",
                            len(remaining_by_id),
                            err_msg,
                        )
                        self._ensure_worker_stopped()
                        proc = None
                    serial_queue = [ch for ch in uncached if ch.index in remaining_by_id]

                for ch in serial_queue:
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
                    _handle_chunk_result(ch, resp)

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
                        cache.put(sig, str(item["pcm_sha256"]), seam_segs)
            finally:
                _cleanup_seam_wavs(seams)
                max_idle = float(snapshot.get("ASR_WORKER_MAX_IDLE_S", 300.0))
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
_BATCH_EMPTY_RECHECK_MAX_CHUNKS = 6
_LEAF_RETRY_MIN_REPETITION_PENALTY = 1.25
_LEAF_RETRY_MIN_RECENT_REPEAT_PENALTY = 1.00
_DEGRADED_EMPTY_MAX_RATIO = 0.05
_DEGRADED_EMPTY_MAX_SECONDS = 300.0
_DEGRADED_TOLERANCE_LIMITS: dict[str, tuple[float, float]] = {
    "strict": (0.0, 0.0),
    "auto": (_DEGRADED_EMPTY_MAX_RATIO, _DEGRADED_EMPTY_MAX_SECONDS),
    "relaxed": (0.20, 360.0),
}


def _resolve_degraded_tolerance(snapshot: ConfigSnapshot) -> tuple[str, float, float]:
    raw = str(snapshot.get("ASR_DEGRADED_TOLERANCE", "auto") or "auto").strip().lower()
    mode = raw if raw in _DEGRADED_TOLERANCE_LIMITS else "auto"
    ratio, max_s = _DEGRADED_TOLERANCE_LIMITS[mode]
    return (mode, ratio, max_s)


def is_high_confidence_vocalisation_loop(raw_text: str) -> bool:
    """Return True iff ALL raw non-structural text consists strictly of >=3 explicit moan tokens.

    Unlike subtitle filtering (`classify_vocalisation_text`), this ASR integrity check inspects
    every raw text chunk token-by-token without promotion: any question, backchannel (`うん`/`え`),
    real dialogue, or speakerless mixed speech immediately disqualifies exemption.
    """
    plain_chunks, _event_tags, has_empty_brackets = inspect_moss_raw_structure(raw_text)
    if has_empty_brackets or not plain_chunks:
        return False
    explicit_moan_tokens = 0
    for chunk in plain_chunks:
        token_classes, has_question = classify_vocalisation_tokens(chunk)
        if has_question:
            return False
        if not token_classes:
            continue
        for cls in token_classes:
            if cls not in ("moan_core", "moan_o"):
                return False
            explicit_moan_tokens += 1
    return explicit_moan_tokens >= 3


def is_high_confidence_non_speech_loop(raw_text: str) -> bool:
    """Unified parent+leaf check: True iff raw loop output is exclusively allowlisted non-speech.

    Allows ONLY:
    - Repeated allowlisted non-speech event tags (e.g. `[音楽]`, `[breath]`, `[laughter]`,
      explicitly excluding `[inaudible]` and any unknown tags), and/or
    - High-confidence explicit moan loops (`>= 3` explicit moan tokens, zero mixed dialogue/backchannels).
    Never exempts empty-bracket collapses (`[]`), `[inaudible]`, unknown tags, or empty text.
    """
    plain_chunks, event_tags, has_empty_brackets = inspect_moss_raw_structure(raw_text)
    if has_empty_brackets:
        return False
    if any(not is_allowlisted_non_speech_event(tag) for tag in event_tags):
        return False
    if plain_chunks:
        return is_high_confidence_vocalisation_loop(raw_text)
    return bool(event_tags)


def _initial_output_has_substantive_speech(raw_text: str, *, duration_s: float) -> bool:
    """Return True unless raw output is confirmed high-confidence non-speech."""
    del duration_s
    return not is_high_confidence_non_speech_loop(raw_text)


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


def _compute_bisect_sub_budget(
    parent_max_new_tokens: int,
    parent_duration_s: float,
    sub_duration_s: float,
    *,
    tokens_per_second: float,
) -> int:
    scaled = max(
        256,
        int(round(parent_max_new_tokens * (sub_duration_s / max(1.0, parent_duration_s)))),
    )
    derived = compute_moss_max_new_tokens(sub_duration_s, tokens_per_second=tokens_per_second)
    return min(scaled, derived)


def _enhanced_leaf_retry_penalties(
    repetition_penalty: float,
    recent_repeat_penalty: float,
) -> tuple[float, float] | None:
    enh_rep = max(float(repetition_penalty), _LEAF_RETRY_MIN_REPETITION_PENALTY)
    enh_rec = max(float(recent_repeat_penalty), _LEAF_RETRY_MIN_RECENT_REPEAT_PENALTY)
    if enh_rep > float(repetition_penalty) or enh_rec > float(recent_repeat_penalty):
        return (enh_rep, enh_rec)
    return None


def _merge_bisect_results(
    left_res: dict[str, Any],
    right_res: dict[str, Any],
    *,
    duration_s: float,
    split_offset: float,
    initial_loop_hit: bool,
    initial_truncated_at_cap: bool,
    initial_exempt_non_speech: bool,
) -> dict[str, Any]:
    merged: list[dict[str, Any]] = [dict(seg) for seg in left_res["segments"]]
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

    merged_degraded: list[dict[str, Any]] = [
        dict(r) for r in left_res.get("degraded_ranges") or ()
    ]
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

    unrecovered_speech_loss = (
        not merged and not merged_degraded and not initial_exempt_non_speech
    )
    if unrecovered_speech_loss:
        merged_degraded.append(
            {
                "start": 0.0,
                "end": round(max(0.0, float(duration_s)), 4),
                "reason": "loop_detected" if initial_loop_hit else "truncated_at_cap",
                "empty": True,
            }
        )
    return {
        "raw_text": "\n".join(p for p in (left_res["raw_text"], right_res["raw_text"]) if p),
        "segments": merged,
        "truncated_at_cap": bool(
            left_res["truncated_at_cap"]
            or right_res["truncated_at_cap"]
            or (
                unrecovered_speech_loss
                and bool(initial_truncated_at_cap)
                and not initial_loop_hit
            )
        ),
        "loop_detected": bool(
            left_res["loop_detected"]
            or right_res["loop_detected"]
            or (unrecovered_speech_loss and initial_loop_hit)
        ),
        "generated_tokens": int(left_res["generated_tokens"]) + int(right_res["generated_tokens"]),
        "bisected": True,
        "degraded_ranges": merged_degraded,
        "used_enhanced_retry": bool(
            left_res.get("used_enhanced_retry") or right_res.get("used_enhanced_retry")
        ),
    }


def _finalize_bisect_leaf(
    initial_out: Any,
    duration_s: float,
    *,
    initial_loop_hit: bool,
    initial_trunc_hit: bool,
    initial_exempt_non_speech: bool,
    retry_out: Any | None = None,
) -> dict[str, Any]:
    if retry_out is not None:
        used_enhanced_retry = True
        loop_hit = bool(getattr(retry_out, "loop_detected", False)) or detect_moss_repetition_loop(
            retry_out.text
        )
        trunc_hit = bool(retry_out.truncated_at_cap)
        segments = _extract_segments_from_decode(retry_out, duration_s, loop_detected=loop_hit)
        gen_tokens = int(initial_out.generated_tokens) + int(retry_out.generated_tokens)
        raw_text = retry_out.text
    else:
        used_enhanced_retry = False
        loop_hit = bool(initial_loop_hit)
        trunc_hit = bool(initial_trunc_hit)
        segments = _extract_segments_from_decode(initial_out, duration_s, loop_detected=loop_hit)
        gen_tokens = int(initial_out.generated_tokens)
        raw_text = initial_out.text

    # If enhanced retry recovered 0 cues, never let retry output (e.g. empty EOG or music loop)
    # erase non-exempt speech/collapse evidence from the initial pass.
    preserved_initial_loss = (
        used_enhanced_retry and len(segments) == 0 and not initial_exempt_non_speech
    )
    if preserved_initial_loss:
        loop_hit = loop_hit or initial_loop_hit
        trunc_hit = trunc_hit or (initial_trunc_hit and not loop_hit)
        exempt_non_speech_leaf = False
    else:
        exempt_non_speech_leaf = (
            bool(loop_hit)
            and not bool(trunc_hit)
            and len(segments) == 0
            and is_high_confidence_non_speech_loop(raw_text)
        )
    degraded_ranges: list[dict[str, Any]] = []
    if (loop_hit or trunc_hit) and not exempt_non_speech_leaf:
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
    initial_out: Any | None = None,
) -> dict[str, Any]:
    """Transcribe an audio array, automatically bisecting chunks that loop or hit token cap."""
    out = (
        initial_out
        if initial_out is not None
        else engine.transcribe(
            audio,
            prompt,
            max_new_tokens=int(max_new_tokens),
            repetition_penalty=float(repetition_penalty),
            recent_repeat_window=int(recent_repeat_window),
            recent_repeat_min_count=int(recent_repeat_min_count),
            recent_repeat_penalty=float(recent_repeat_penalty),
        )
    )
    loop_hit = bool(getattr(out, "loop_detected", False)) or detect_moss_repetition_loop(out.text)
    degraded = bool(out.truncated_at_cap) or loop_hit

    if degraded and _depth < max_depth and duration_s > min_split_duration_s and len(audio) >= sample_rate * 4:
        initial_exempt_non_speech = bool(loop_hit) and is_high_confidence_non_speech_loop(out.text)
        split_idx = _pick_low_energy_split_index(audio, sr=sample_rate)
        left_audio = audio[:split_idx]
        right_audio = audio[split_idx:]
        split_offset = split_idx / float(sample_rate)
        left_dur = len(left_audio) / float(sample_rate)
        right_dur = len(right_audio) / float(sample_rate)

        left_res = transcribe_audio_with_bisect(
            engine,
            left_audio,
            duration_s=left_dur,
            prompt=prompt,
            max_new_tokens=_compute_bisect_sub_budget(
                max_new_tokens,
                duration_s,
                left_dur,
                tokens_per_second=tokens_per_second,
            ),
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
            max_new_tokens=_compute_bisect_sub_budget(
                max_new_tokens,
                duration_s,
                right_dur,
                tokens_per_second=tokens_per_second,
            ),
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

        return _merge_bisect_results(
            left_res,
            right_res,
            duration_s=duration_s,
            split_offset=split_offset,
            initial_loop_hit=bool(loop_hit),
            initial_truncated_at_cap=bool(out.truncated_at_cap),
            initial_exempt_non_speech=initial_exempt_non_speech,
        )

    segments = _extract_segments_from_decode(out, duration_s, loop_detected=loop_hit)
    initial_loop_hit = bool(loop_hit)
    initial_trunc_hit = bool(out.truncated_at_cap)
    initial_exempt_non_speech = (
        initial_loop_hit
        and not initial_trunc_hit
        and is_high_confidence_non_speech_loop(out.text)
    )
    retry_out: Any | None = None

    # Retry ONLY empty looping leaves with tightened penalties (skip if caller already set >= enhanced values).
    if loop_hit and not segments:
        enh = _enhanced_leaf_retry_penalties(repetition_penalty, recent_repeat_penalty)
        if enh is not None:
            enh_rep, enh_rec = enh
            retry_out = engine.transcribe(
                audio,
                prompt,
                max_new_tokens=int(max_new_tokens),
                repetition_penalty=enh_rep,
                recent_repeat_window=int(recent_repeat_window),
                recent_repeat_min_count=int(recent_repeat_min_count),
                recent_repeat_penalty=enh_rec,
            )

    return _finalize_bisect_leaf(
        out,
        duration_s,
        initial_loop_hit=initial_loop_hit,
        initial_trunc_hit=initial_trunc_hit,
        initial_exempt_non_speech=initial_exempt_non_speech,
        retry_out=retry_out,
    )


@dataclass
class _BisectNode:
    root_id: int
    depth: int
    duration_s: float
    max_new_tokens: int
    audio: Any | None
    parent: _BisectNode | None = None
    side: str | None = None
    root_initial_generated_tokens: int | None = None
    split_offset: float = 0.0
    initial_loop_hit: bool = False
    initial_truncated_at_cap: bool = False
    initial_exempt_non_speech: bool = False
    left_result: dict[str, Any] | None = None
    right_result: dict[str, Any] | None = None
    retry_initial_out: Any | None = None
    retry_initial_loop_hit: bool = False
    retry_initial_truncated_at_cap: bool = False
    retry_initial_exempt_non_speech: bool = False


class _ConcurrentBisectCoordinator:
    """Schedules degraded-chunk bisections & enhanced leaf retries directly into a live `transcribe_batch` pool."""

    def __init__(
        self,
        *,
        meta_by_id: dict[int, dict[str, Any]],
        prompt: str,
        tokens_per_second: float,
        repetition_penalty: float,
        recent_repeat_window: int,
        recent_repeat_min_count: int,
        recent_repeat_penalty: float,
        load_audio: Callable[[dict[str, Any]], Any],
        emit_chunk_progress: Callable[[int], None],
        emit_chunk_done: Callable[[int, dict[str, Any]], None],
        empty_candidates: list[tuple[dict[str, Any], Any]],
        batch_item_cls: type[Any],
        sample_rate: int = _BISECT_SAMPLE_RATE,
        min_split_duration_s: float = _BISECT_MIN_DURATION_S,
        max_depth: int = _BISECT_MAX_DEPTH,
    ) -> None:
        self._meta_by_id = meta_by_id
        self._prompt = prompt
        self._tokens_per_second = float(tokens_per_second)
        self._repetition_penalty = float(repetition_penalty)
        self._recent_repeat_window = int(recent_repeat_window)
        self._recent_repeat_min_count = int(recent_repeat_min_count)
        self._recent_repeat_penalty = float(recent_repeat_penalty)
        self._load_audio = load_audio
        self._emit_chunk_progress = emit_chunk_progress
        self._emit_chunk_done = emit_chunk_done
        self._empty_candidates = empty_candidates
        self._batch_item_cls = batch_item_cls
        self._sample_rate = int(sample_rate)
        self._min_split_duration_s = float(min_split_duration_s)
        self._max_depth = int(max_depth)
        self._next_item_id = max(meta_by_id, default=-1) + 1
        self._pending_nodes: dict[int, _BisectNode] = {}

    @property
    def pending_count(self) -> int:
        return len(self._pending_nodes)

    def has_pending(self) -> bool:
        return bool(self._pending_nodes)

    def _alloc_item_id(self) -> int:
        item_id = self._next_item_id
        self._next_item_id += 1
        return item_id

    def on_item_done(self, item_id: int, out: Any) -> list[Any]:
        node = self._pending_nodes.pop(item_id, None)
        if node is not None:
            if node.retry_initial_out is not None:
                retry_initial_out = node.retry_initial_out
                node.retry_initial_out = None
                node.audio = None
                res = _finalize_bisect_leaf(
                    retry_initial_out,
                    node.duration_s,
                    initial_loop_hit=node.retry_initial_loop_hit,
                    initial_trunc_hit=node.retry_initial_truncated_at_cap,
                    initial_exempt_non_speech=node.retry_initial_exempt_non_speech,
                    retry_out=out,
                )
                self._resolve_node(node, res)
                return []
            return self._process_node_output(node, out)

        entry_ref = self._meta_by_id[item_id]
        dur_s = float(entry_ref.get("duration_s") or 0.0)
        loop_hit = bool(getattr(out, "loop_detected", False)) or detect_moss_repetition_loop(
            out.text
        )
        if bool(out.truncated_at_cap) or loop_hit:
            self._emit_chunk_progress(item_id)
            audio = self._load_audio(entry_ref)
            resolved_dur_s = float(
                entry_ref.get("duration_s") or (len(audio) / float(self._sample_rate))
            )
            root_node = _BisectNode(
                root_id=item_id,
                depth=0,
                duration_s=resolved_dur_s,
                max_new_tokens=int(entry_ref["max_new_tokens"]),
                audio=audio,
                root_initial_generated_tokens=int(out.generated_tokens),
            )
            return self._process_node_output(root_node, out)

        segments = _extract_segments_from_decode(out, dur_s, loop_detected=False)
        if not segments:
            self._empty_candidates.append((entry_ref, out))
            self._emit_chunk_progress(item_id)
            return []

        self._emit_chunk_done(
            item_id,
            {
                "raw_text": out.text,
                "segments": segments,
                "truncated_at_cap": False,
                "loop_detected": False,
                "generated_tokens": int(out.generated_tokens),
                "bisected": False,
                "degraded_ranges": [],
                "used_enhanced_retry": False,
            },
        )
        return []

    def _process_node_output(self, node: _BisectNode, out: Any) -> list[Any]:
        loop_hit = bool(getattr(out, "loop_detected", False)) or detect_moss_repetition_loop(
            out.text
        )
        degraded = bool(out.truncated_at_cap) or loop_hit
        audio = node.audio

        if (
            degraded
            and node.depth < self._max_depth
            and node.duration_s > self._min_split_duration_s
            and audio is not None
            and len(audio) >= self._sample_rate * 4
        ):
            node.initial_loop_hit = bool(loop_hit)
            node.initial_truncated_at_cap = bool(out.truncated_at_cap)
            node.initial_exempt_non_speech = bool(loop_hit) and is_high_confidence_non_speech_loop(
                out.text
            )
            split_idx = _pick_low_energy_split_index(audio, sr=self._sample_rate)
            left_audio = audio[:split_idx]
            right_audio = audio[split_idx:]
            node.audio = None
            node.split_offset = split_idx / float(self._sample_rate)
            left_dur = len(left_audio) / float(self._sample_rate)
            right_dur = len(right_audio) / float(self._sample_rate)
            left_budget = _compute_bisect_sub_budget(
                node.max_new_tokens,
                node.duration_s,
                left_dur,
                tokens_per_second=self._tokens_per_second,
            )
            right_budget = _compute_bisect_sub_budget(
                node.max_new_tokens,
                node.duration_s,
                right_dur,
                tokens_per_second=self._tokens_per_second,
            )
            left_id = self._alloc_item_id()
            right_id = self._alloc_item_id()
            self._pending_nodes[left_id] = _BisectNode(
                root_id=node.root_id,
                depth=node.depth + 1,
                duration_s=left_dur,
                max_new_tokens=left_budget,
                audio=left_audio,
                parent=node,
                side="left",
            )
            self._pending_nodes[right_id] = _BisectNode(
                root_id=node.root_id,
                depth=node.depth + 1,
                duration_s=right_dur,
                max_new_tokens=right_budget,
                audio=right_audio,
                parent=node,
                side="right",
            )
            if node.parent is not None:
                self._emit_chunk_progress(node.root_id)
            return [
                self._batch_item_cls(
                    item_id=left_id,
                    prompt=self._prompt,
                    max_new_tokens=left_budget,
                    audio_16k=left_audio,
                    repetition_penalty=self._repetition_penalty,
                    recent_repeat_window=self._recent_repeat_window,
                    recent_repeat_min_count=self._recent_repeat_min_count,
                    recent_repeat_penalty=self._recent_repeat_penalty,
                ),
                self._batch_item_cls(
                    item_id=right_id,
                    prompt=self._prompt,
                    max_new_tokens=right_budget,
                    audio_16k=right_audio,
                    repetition_penalty=self._repetition_penalty,
                    recent_repeat_window=self._recent_repeat_window,
                    recent_repeat_min_count=self._recent_repeat_min_count,
                    recent_repeat_penalty=self._recent_repeat_penalty,
                ),
            ]

        segments = _extract_segments_from_decode(out, node.duration_s, loop_detected=loop_hit)
        initial_loop_hit = bool(loop_hit)
        initial_trunc_hit = bool(out.truncated_at_cap)
        initial_exempt_non_speech = (
            initial_loop_hit
            and not initial_trunc_hit
            and is_high_confidence_non_speech_loop(out.text)
        )
        if loop_hit and not segments and audio is not None:
            enh = _enhanced_leaf_retry_penalties(
                self._repetition_penalty, self._recent_repeat_penalty
            )
            if enh is not None:
                enh_rep, enh_rec = enh
                retry_id = self._alloc_item_id()
                node.retry_initial_out = out
                node.retry_initial_loop_hit = initial_loop_hit
                node.retry_initial_truncated_at_cap = initial_trunc_hit
                node.retry_initial_exempt_non_speech = initial_exempt_non_speech
                node.audio = None
                self._pending_nodes[retry_id] = node
                if node.parent is not None:
                    self._emit_chunk_progress(node.root_id)
                return [
                    self._batch_item_cls(
                        item_id=retry_id,
                        prompt=self._prompt,
                        max_new_tokens=int(node.max_new_tokens),
                        audio_16k=audio,
                        repetition_penalty=enh_rep,
                        recent_repeat_window=self._recent_repeat_window,
                        recent_repeat_min_count=self._recent_repeat_min_count,
                        recent_repeat_penalty=enh_rec,
                    )
                ]

        node.audio = None
        res = _finalize_bisect_leaf(
            out,
            node.duration_s,
            initial_loop_hit=initial_loop_hit,
            initial_trunc_hit=initial_trunc_hit,
            initial_exempt_non_speech=initial_exempt_non_speech,
            retry_out=None,
        )
        self._resolve_node(node, res)
        return []

    def _resolve_node(self, node: _BisectNode, res: dict[str, Any]) -> None:
        while node.parent is not None:
            parent = node.parent
            if node.side == "left":
                parent.left_result = res
            else:
                parent.right_result = res
            if parent.left_result is None or parent.right_result is None:
                self._emit_chunk_progress(node.root_id)
                return
            res = _merge_bisect_results(
                parent.left_result,
                parent.right_result,
                duration_s=parent.duration_s,
                split_offset=parent.split_offset,
                initial_loop_hit=parent.initial_loop_hit,
                initial_truncated_at_cap=parent.initial_truncated_at_cap,
                initial_exempt_non_speech=parent.initial_exempt_non_speech,
            )
            parent.left_result = None
            parent.right_result = None
            node = parent

        if node.root_initial_generated_tokens is not None:
            res["initial_generated_tokens"] = int(node.root_initial_generated_tokens)
        self._emit_chunk_done(node.root_id, res)


def run_worker_stdio_loop() -> int:
    """Child process entrypoint executing `MossGgmlEngine` over JSON lines."""
    from asr.moss_ggml_engine import MossBatchItem, MossGgmlEngine
    from core.media import load_wav_16k_float32

    engine: MossGgmlEngine | None = None
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            op: Any = None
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
                        n_ctx=int(req.get("n_ctx", DEFAULT_BASE_N_CTX)),
                        n_seq_max=int(req.get("n_seq_max", 1)),
                        kv_unified=bool(req.get("kv_unified", False)),
                        auto_fallback_parallel=bool(req.get("auto_fallback_parallel", False)),
                        gpu_device_index=int(req.get("gpu_index", 0)),
                        gpu_device_name=str(req.get("gpu_device_name", "")),
                        expected_gpu_name=str(req.get("expected_gpu_name", "")),
                        expected_gpu_total_mb=int(req.get("expected_gpu_total_mb", 0) or 0),
                        backend=str(req.get("backend", "")),
                        allow_non_amd_vulkan=bool(req.get("allow_non_amd_vulkan", False)),
                    )
                    sys.stdout.write(
                        json.dumps(
                            {
                                "ok": True,
                                "n_seq_max": int(engine.base_n_seq_max),
                                "n_ctx": int(engine.base_n_ctx),
                                "kv_unified": bool(engine.base_kv_unified),
                            }
                        )
                        + "\n"
                    )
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

                if op == "transcribe_batch":
                    if engine is None:
                        raise RuntimeError("MOSS engine is not loaded")
                    raw_items = list(req.get("items") or [])
                    prompt_str = str(req["prompt"])
                    tok_per_s = float(
                        req.get("tokens_per_second", DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND)
                    )
                    rep_pen = float(req.get("repetition_penalty", 1.10))
                    rec_win = int(req.get("recent_repeat_window", 160))
                    rec_min = int(req.get("recent_repeat_min_count", 5))
                    rec_pen = float(req.get("recent_repeat_penalty", 0.60))

                    meta_by_id: dict[int, dict[str, Any]] = {}
                    batch_items: list[MossBatchItem] = []

                    def _make_loader(entry_ref: dict[str, Any]) -> Callable[[], Any]:
                        return lambda: load_wav_16k_float32(
                            entry_ref["wav_path"],
                            start_frame=entry_ref.get("start_frame"),
                            end_frame=entry_ref.get("end_frame"),
                        )

                    for entry in raw_items:
                        item_id = int(entry["item_id"])
                        meta_by_id[item_id] = entry
                        batch_items.append(
                            MossBatchItem(
                                item_id=item_id,
                                prompt=prompt_str,
                                max_new_tokens=int(entry["max_new_tokens"]),
                                audio_loader=_make_loader(entry),
                                repetition_penalty=rep_pen,
                                recent_repeat_window=rec_win,
                                recent_repeat_min_count=rec_min,
                                recent_repeat_penalty=rec_pen,
                            )
                        )

                    needs_bisect: list[tuple[dict[str, Any], Any]] = []
                    empty_candidates: list[tuple[dict[str, Any], Any]] = []
                    is_concurrent_batch = (
                        int(getattr(engine, "base_n_seq_max", 1)) > 1
                        and len(batch_items) > 1
                    )
                    use_dynamic_bisect = (
                        is_concurrent_batch
                        and bool(getattr(engine, "supports_dynamic_enqueue", False))
                    )

                    def _emit_chunk_progress(item_id: int) -> None:
                        sys.stdout.write(
                            json.dumps(
                                {"event": "chunk_progress", "item_id": int(item_id)},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        sys.stdout.flush()

                    def _emit_chunk_done(item_id: int, res_dict: dict[str, Any]) -> None:
                        payload: dict[str, Any] = {
                            "event": "chunk_done",
                            "ok": True,
                            "item_id": item_id,
                            "raw_text": res_dict["raw_text"],
                            "segments": res_dict["segments"],
                            "truncated_at_cap": res_dict["truncated_at_cap"],
                            "loop_detected": res_dict["loop_detected"],
                            "generated_tokens": res_dict["generated_tokens"],
                            "bisected": res_dict["bisected"],
                            "degraded_ranges": res_dict["degraded_ranges"],
                            "used_enhanced_retry": res_dict["used_enhanced_retry"],
                        }
                        if res_dict.get("serial_empty_rechecked"):
                            payload["serial_empty_rechecked"] = True
                        if res_dict.get("initial_generated_tokens") is not None:
                            payload["initial_generated_tokens"] = int(
                                res_dict["initial_generated_tokens"]
                            )
                        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
                        sys.stdout.flush()

                    if use_dynamic_bisect:
                        # Longest-duration-first (LPT) scheduling: long chunks start immediately
                        # and short chunks backfill tail slots while bisected sub-chunks are
                        # pushed back into the live KV pool without draining first-pass slots.
                        batch_items.sort(
                            key=lambda bi: (
                                -float(meta_by_id[bi.item_id].get("duration_s") or 0.0),
                                -int(bi.max_new_tokens),
                                int(bi.item_id),
                            )
                        )
                        coordinator = _ConcurrentBisectCoordinator(
                            meta_by_id=meta_by_id,
                            prompt=prompt_str,
                            tokens_per_second=tok_per_s,
                            repetition_penalty=rep_pen,
                            recent_repeat_window=rec_win,
                            recent_repeat_min_count=rec_min,
                            recent_repeat_penalty=rec_pen,
                            load_audio=lambda entry_ref: load_wav_16k_float32(
                                entry_ref["wav_path"],
                                start_frame=entry_ref.get("start_frame"),
                                end_frame=entry_ref.get("end_frame"),
                            ),
                            emit_chunk_progress=_emit_chunk_progress,
                            emit_chunk_done=_emit_chunk_done,
                            empty_candidates=empty_candidates,
                            batch_item_cls=MossBatchItem,
                        )
                        engine.transcribe_batch(
                            batch_items,
                            on_item_done=coordinator.on_item_done,
                        )
                        if coordinator.has_pending():
                            raise RuntimeError(
                                f"Concurrent bisect batch finished with {coordinator.pending_count} unresolved sub-items"
                            )
                    else:
                        def _on_first_pass_done(
                            item_id: int,
                            out: Any,
                            *,
                            _meta: dict[int, dict[str, Any]] = meta_by_id,
                            _bisect: list[tuple[dict[str, Any], Any]] = needs_bisect,
                            _empty_candidates: list[tuple[dict[str, Any], Any]] = empty_candidates,
                            _concurrent: bool = is_concurrent_batch,
                        ) -> None:
                            entry_ref = _meta[item_id]
                            dur_s = float(entry_ref.get("duration_s") or 0.0)
                            loop_hit = bool(
                                getattr(out, "loop_detected", False)
                            ) or detect_moss_repetition_loop(out.text)
                            if bool(out.truncated_at_cap) or loop_hit:
                                _bisect.append((entry_ref, out))
                                _emit_chunk_progress(item_id)
                                return
                            segments = _extract_segments_from_decode(
                                out, dur_s, loop_detected=False
                            )
                            if not segments and _concurrent:
                                _empty_candidates.append((entry_ref, out))
                                _emit_chunk_progress(item_id)
                                return
                            _emit_chunk_done(
                                item_id,
                                {
                                    "raw_text": out.text,
                                    "segments": segments,
                                    "truncated_at_cap": False,
                                    "loop_detected": False,
                                    "generated_tokens": int(out.generated_tokens),
                                    "bisected": False,
                                    "degraded_ranges": [],
                                    "used_enhanced_retry": False,
                                },
                            )

                        engine.transcribe_batch(batch_items, on_item_done=_on_first_pass_done)

                        for entry_ref, initial_out in needs_bisect:
                            audio = load_wav_16k_float32(
                                entry_ref["wav_path"],
                                start_frame=entry_ref.get("start_frame"),
                                end_frame=entry_ref.get("end_frame"),
                            )
                            dur_s = float(entry_ref.get("duration_s") or (len(audio) / 16000.0))
                            res = transcribe_audio_with_bisect(
                                engine,
                                audio,
                                duration_s=dur_s,
                                prompt=prompt_str,
                                max_new_tokens=int(entry_ref["max_new_tokens"]),
                                tokens_per_second=tok_per_s,
                                repetition_penalty=rep_pen,
                                recent_repeat_window=rec_win,
                                recent_repeat_min_count=rec_min,
                                recent_repeat_penalty=rec_pen,
                                initial_out=initial_out,
                            )
                            res["initial_generated_tokens"] = int(initial_out.generated_tokens)
                            _emit_chunk_done(int(entry_ref["item_id"]), res)

                    if empty_candidates:
                        empty_candidates.sort(
                            key=lambda pair: (
                                0 if not str(pair[1].text or "").strip() else 1,
                                int(pair[0]["item_id"]),
                            )
                        )
                        recheck_targets = empty_candidates[:_BATCH_EMPTY_RECHECK_MAX_CHUNKS]
                        passthrough_empty = empty_candidates[_BATCH_EMPTY_RECHECK_MAX_CHUNKS:]

                        for entry_ref, initial_out in recheck_targets:
                            audio = load_wav_16k_float32(
                                entry_ref["wav_path"],
                                start_frame=entry_ref.get("start_frame"),
                                end_frame=entry_ref.get("end_frame"),
                            )
                            dur_s = float(entry_ref.get("duration_s") or (len(audio) / 16000.0))
                            res = transcribe_audio_with_bisect(
                                engine,
                                audio,
                                duration_s=dur_s,
                                prompt=prompt_str,
                                max_new_tokens=int(entry_ref["max_new_tokens"]),
                                tokens_per_second=tok_per_s,
                                repetition_penalty=rep_pen,
                                recent_repeat_window=rec_win,
                                recent_repeat_min_count=rec_min,
                                recent_repeat_penalty=rec_pen,
                            )
                            res["serial_empty_rechecked"] = True
                            res["initial_generated_tokens"] = int(initial_out.generated_tokens)
                            _emit_chunk_done(int(entry_ref["item_id"]), res)

                        for entry_ref, initial_out in passthrough_empty:
                            _emit_chunk_done(
                                int(entry_ref["item_id"]),
                                {
                                    "raw_text": initial_out.text,
                                    "segments": [],
                                    "truncated_at_cap": False,
                                    "loop_detected": False,
                                    "generated_tokens": int(initial_out.generated_tokens),
                                    "bisected": False,
                                    "degraded_ranges": [],
                                    "used_enhanced_retry": False,
                                },
                            )

                    sys.stdout.write(json.dumps({"event": "batch_done", "ok": True}) + "\n")
                    sys.stdout.flush()
                    continue

                sys.stdout.write(
                    json.dumps({"ok": False, "error": f"Unknown op: {op!r}"}) + "\n"
                )
                sys.stdout.flush()
            except Exception as exc:
                fatal = is_fatal_cuda_error(exc)
                err_envelope: dict[str, Any] = {
                    "ok": False,
                    "fatal_cuda": fatal,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                if op == "transcribe_batch":
                    err_envelope["event"] = "batch_error"
                sys.stdout.write(json.dumps(err_envelope, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass
    return 0


def run_device_probe_cli(runtime_dir: Path) -> int:
    """Short-lived CLI probe returning discrete `GGML_BACKEND_DEVICE_TYPE_GPU` devices as JSON."""
    from asr.moss_ggml_engine import enumerate_ggml_gpu_devices
    from core.hub import GGML_PROBE_JSON_PREFIX

    try:
        devices = enumerate_ggml_gpu_devices(runtime_dir)
        payload = {"ok": True, "devices": devices}
        sys.stdout.write(f"{GGML_PROBE_JSON_PREFIX}{json.dumps(payload, ensure_ascii=False)}\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(f"{GGML_PROBE_JSON_PREFIX}{json.dumps(payload, ensure_ascii=False)}\n")
        sys.stdout.flush()
        return 1


def run_trial_load_cli(
    runtime_dir: Path,
    model_path: Path,
    mmproj_path: Path,
    *,
    gpu_index: int = 0,
    gpu_device_name: str = "",
    expected_gpu_name: str = "",
    expected_gpu_total_mb: int = 0,
    backend: str = "",
    allow_non_amd_vulkan: bool = False,
) -> int:
    """Short-lived CLI entrypoint verifying GGUF + mmproj compatibility in an isolated subprocess."""
    from asr.moss_ggml_engine import MossGgmlEngine

    engine: MossGgmlEngine | None = None
    try:
        engine = MossGgmlEngine(
            runtime_dir=runtime_dir,
            model_path=model_path,
            mmproj_path=mmproj_path,
            gpu_device_index=int(gpu_index),
            gpu_device_name=str(gpu_device_name or ""),
            expected_gpu_name=str(expected_gpu_name or ""),
            expected_gpu_total_mb=max(0, int(expected_gpu_total_mb or 0)),
            backend=backend,
            allow_non_amd_vulkan=allow_non_amd_vulkan,
        )
        return 0
    except Exception as exc:
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        sys.stderr.flush()
        return 1
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass


def _parse_trial_load_flags(extra_args: list[str]) -> tuple[int, str, bool]:
    gpu_index = 0
    backend = ""
    allow_non_amd = False
    i = 0
    while i < len(extra_args):
        arg = extra_args[i]
        if arg == "--allow-non-amd-vulkan":
            allow_non_amd = True
            i += 1
        elif arg == "--gpu-index" and i + 1 < len(extra_args):
            try:
                gpu_index = max(0, int(extra_args[i + 1]))
            except ValueError:
                gpu_index = 0
            i += 2
        elif arg in ("--gpu-device-name", "--expected-gpu-name", "--expected-gpu-vram-mb") and i + 1 < len(extra_args):
            i += 2
        elif arg == "--backend" and i + 1 < len(extra_args):
            backend = str(extra_args[i + 1]).strip().lower()
            i += 2
        else:
            i += 1
    return (gpu_index, backend, allow_non_amd)


def _parse_trial_load_device_identity(extra_args: list[str]) -> tuple[str, str, int]:
    gpu_device_name = ""
    expected_name = ""
    expected_vram = 0
    i = 0
    while i < len(extra_args):
        arg = extra_args[i]
        if arg == "--gpu-device-name" and i + 1 < len(extra_args):
            gpu_device_name = str(extra_args[i + 1]).strip()
            i += 2
        elif arg == "--expected-gpu-name" and i + 1 < len(extra_args):
            expected_name = str(extra_args[i + 1]).strip()
            i += 2
        elif arg == "--expected-gpu-vram-mb" and i + 1 < len(extra_args):
            try:
                expected_vram = max(0, int(extra_args[i + 1]))
            except ValueError:
                expected_vram = 0
            i += 2
        else:
            i += 1
    return (gpu_device_name, expected_name, expected_vram)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe-devices":
        raise SystemExit(run_device_probe_cli(Path(sys.argv[2])))
    if len(sys.argv) >= 5 and sys.argv[1] == "--trial-load":
        _gpu_idx, _backend, _allow_non_amd = _parse_trial_load_flags(sys.argv[5:])
        _gpu_dev_name, _exp_name, _exp_vram = _parse_trial_load_device_identity(sys.argv[5:])
        raise SystemExit(
            run_trial_load_cli(
                Path(sys.argv[2]),
                Path(sys.argv[3]),
                Path(sys.argv[4]),
                gpu_index=_gpu_idx,
                gpu_device_name=_gpu_dev_name,
                expected_gpu_name=_exp_name,
                expected_gpu_total_mb=_exp_vram,
                backend=_backend,
                allow_non_amd_vulkan=_allow_non_amd,
            )
        )
    raise SystemExit(run_worker_stdio_loop())
