"""NVIDIA GPU discovery, VRAM admission, and exclusive ASR/LLM device arbitration."""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from core.errors import AppError, FatalCudaError, JobCancelledError
from core.paths import no_window_kwargs as _no_window_kwargs

logger = logging.getLogger(__name__)

_NVSMI_FALLBACK_WIN = Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")


@dataclass(frozen=True)
class GpuDeviceInfo:
    index: int
    name: str
    total_mb: int
    free_mb: int
    used_mb: int
    driver_version: str = ""


def find_nvidia_smi() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt" and _NVSMI_FALLBACK_WIN.is_file():
        return str(_NVSMI_FALLBACK_WIN)
    return None


def probe_nvidia_gpus() -> list[GpuDeviceInfo]:
    visible_raw = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible_raw is not None and visible_raw.strip() in ("", "-1", "none"):
        return []

    exe = find_nvidia_smi()
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            **_no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []

    all_gpus: list[GpuDeviceInfo] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            hw_idx = int(parts[0])
            name = parts[1]
            total = int(float(parts[2]))
            free = int(float(parts[3]))
            used = int(float(parts[4]))
            driver = parts[5] if len(parts) > 5 else ""
        except ValueError:
            continue
        all_gpus.append(
            GpuDeviceInfo(
                index=hw_idx,
                name=name,
                total_mb=total,
                free_mb=free,
                used_mb=used,
                driver_version=driver,
            )
        )

    if visible_raw is not None and visible_raw.strip():
        allowed: list[GpuDeviceInfo] = []
        tokens = [t.strip() for t in visible_raw.split(",") if t.strip()]
        by_hw = {gpu.index: gpu for gpu in all_gpus}
        for logical_idx, tok in enumerate(tokens):
            if tok.isdigit() and int(tok) in by_hw:
                src = by_hw[int(tok)]
                allowed.append(
                    GpuDeviceInfo(
                        index=logical_idx,
                        name=src.name,
                        total_mb=src.total_mb,
                        free_mb=src.free_mb,
                        used_mb=src.used_mb,
                        driver_version=src.driver_version,
                    )
                )
        return allowed
    return all_gpus


def require_cuda_gpu(*, gpu_index: int = 0, min_physical_vram_mb: int = 4096) -> GpuDeviceInfo:
    gpus = probe_nvidia_gpus()
    if not gpus:
        raise FatalCudaError(
            "未检测到可用的 NVIDIA CUDA 显卡（已禁用 CPU 回退），请检查显卡与 NVIDIA 驱动。"
        )
    if gpu_index < 0 or gpu_index >= len(gpus):
        raise FatalCudaError(
            f"请求的 CUDA 设备编号 cuda:{gpu_index} 超出可用显卡数量（共 {len(gpus)} 张）。"
        )
    dev = gpus[gpu_index]
    if dev.total_mb < min_physical_vram_mb:
        raise FatalCudaError(
            f"显卡 {dev.name} 物理显存为 {dev.total_mb} MB，低于最低要求 {min_physical_vram_mb} MB。"
        )
    return dev


def terminate_process_tree(proc: subprocess.Popen[Any] | None, *, timeout_s: float = 5.0) -> bool:
    if proc is None:
        return True
    if proc.poll() is not None:
        return True
    pid = proc.pid
    if os.name == "nt" and pid > 0:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=max(2.0, timeout_s),
                **_no_window_kwargs(),
            )
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=max(0.5, timeout_s))
    except subprocess.TimeoutExpired:
        return proc.poll() is not None
    return True


@dataclass
class StuckProcessRecord:
    resource_id: str
    kind: str
    pid: int
    proc: subprocess.Popen[Any]
    stop_fn: Callable[[], bool] | None = None


class GpuCoordinator:
    """Single mutex/condition coordinator arbitrating ASR worker vs llama-server VRAM."""

    def __init__(self, *, on_change: Callable[[dict[str, Any]], None] | None = None) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._active_kind: str | None = None  # "asr" | "llm" | None
        self._active_leases: int = 0
        self._evict_hooks: dict[str, Callable[[], bool]] = {}
        self._stuck: dict[str, StuckProcessRecord] = {}
        self._draining_llm: bool = False
        self._on_change = on_change

    def _emit_change(self) -> None:
        cb = self._on_change
        if cb is not None:
            try:
                cb(self.status_snapshot())
            except Exception:
                pass

    def register_evict_hook(self, kind: str, hook: Callable[[], bool]) -> None:
        with self._cond:
            self._evict_hooks[kind] = hook

    def set_llm_draining(self, draining: bool) -> None:
        changed = False
        with self._cond:
            next_val = bool(draining)
            if self._draining_llm != next_val:
                self._draining_llm = next_val
                changed = True
            self._cond.notify_all()
        if changed:
            self._emit_change()

    def record_stuck_process(
        self,
        kind: str,
        proc: subprocess.Popen[Any],
        *,
        stop_fn: Callable[[], bool] | None = None,
    ) -> None:
        with self._cond:
            rid = f"{kind}-{proc.pid}"
            self._stuck[rid] = StuckProcessRecord(
                resource_id=rid,
                kind=kind,
                pid=proc.pid,
                proc=proc,
                stop_fn=stop_fn,
            )
            self._cond.notify_all()
        self._emit_change()

    def status_snapshot(self) -> dict[str, Any]:
        with self._cond:
            # Sweep any previously stuck processes that have since exited on their own.
            for rid, rec in list(self._stuck.items()):
                if rec.proc.poll() is not None:
                    del self._stuck[rid]
            stuck_list = [
                {"id": rec.resource_id, "kind": rec.kind, "pid": rec.pid}
                for rec in self._stuck.values()
            ]
            has_stuck = bool(stuck_list)
            msg = ""
            if has_stuck:
                pids = ", ".join(str(item["pid"]) for item in stuck_list)
                msg = f"GPU 子进程尚未确认退出（PID: {pids}），新任务已暂停派发。"
            elif self._draining_llm:
                msg = "已取消的本地翻译实例正在后台收尾释放显存。"
            return {
                "busy": self._active_leases > 0,
                "owner": self._active_kind or "",
                "active_leases": self._active_leases,
                "stuck": has_stuck,
                "cleanup_failed": has_stuck,
                "stuck_processes": stuck_list,
                "draining": self._draining_llm,
                "message": msg,
            }

    def retry_cleanup(self) -> dict[str, Any]:
        with self._cond:
            records = list(self._stuck.values())
        for rec in records:
            stopped = False
            if rec.stop_fn is not None:
                try:
                    stopped = bool(rec.stop_fn())
                except Exception:
                    stopped = False
            if not stopped:
                stopped = terminate_process_tree(rec.proc, timeout_s=4.0)
            if stopped or rec.proc.poll() is not None:
                with self._cond:
                    self._stuck.pop(rec.resource_id, None)
                    self._cond.notify_all()
        snap = self.status_snapshot()
        self._emit_change()
        return snap

    @contextlib.contextmanager
    def lease(
        self,
        kind: str,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float = 600.0,
    ) -> Iterator[None]:
        if kind not in ("asr", "llm"):
            raise ValueError(f"Unknown GPU lease kind: {kind!r}")
        other_kind = "llm" if kind == "asr" else "asr"
        deadline = time.monotonic() + max(1.0, float(timeout_s))

        while True:
            evict_hook: Callable[[], bool] | None = None
            with self._cond:
                for rid, rec in list(self._stuck.items()):
                    if rec.proc.poll() is not None:
                        del self._stuck[rid]

                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("任务已取消")

                if self._stuck:
                    pids = ", ".join(str(r.pid) for r in self._stuck.values())
                    raise AppError(
                        "GPU_CLEANUP_PENDING",
                        f"上一个 GPU 进程（PID: {pids}）尚未释放显存，请点击页面顶部「重试清理」或关闭残留进程后重试。",
                    )

                # ASR is strictly single-stream; LLM allows concurrent batch leases on same server.
                can_share = kind == "llm" and self._active_kind == "llm" and not self._draining_llm
                if self._active_leases == 0 or can_share:
                    if self._active_leases == 0 and other_kind in self._evict_hooks:
                        evict_hook = self._evict_hooks[other_kind]
                        # Hold a transitional reservation so nobody else enters while evicting.
                        self._active_kind = kind
                        self._active_leases = 1
                    else:
                        self._active_kind = kind
                        self._active_leases += 1
                        break
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise AppError(
                            "GPU_WAIT_TIMEOUT",
                            f"等待 GPU 资源超时（{timeout_s:.0f}s），请稍后重试。",
                        )
                    self._cond.wait(timeout=min(0.25, remaining))
                    continue

            if evict_hook is not None:
                ok = False
                try:
                    ok = bool(evict_hook())
                except Exception:
                    logger.warning("Failed evicting idle %s GPU owner", other_kind, exc_info=True)
                if not ok:
                    with self._cond:
                        self._active_leases -= 1
                        if self._active_leases <= 0:
                            self._active_leases = 0
                            self._active_kind = None
                        self._cond.notify_all()
                    raise AppError(
                        "GPU_CLEANUP_PENDING",
                        f"切换 GPU 阶段时未能关闭旧的 {other_kind} 进程，请点击「重试清理」后重试。",
                    )
                break

        try:
            yield
        finally:
            with self._cond:
                self._active_leases = max(0, self._active_leases - 1)
                if self._active_leases == 0:
                    self._active_kind = None
                self._cond.notify_all()
