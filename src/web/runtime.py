"""Dependency-injected Web runtime coordinating SQLite store, worker queue, GPU, and updater."""

from __future__ import annotations

import logging
import queue
import shutil
import threading
from typing import Any, Callable

from core.errors import AppError

logger = logging.getLogger(__name__)
from core.events import AppEvent, EventBus
from core.gpu import GpuCoordinator, probe_nvidia_gpus
from core.hub import (
    check_gguf_ready,
    check_llama_runtime_ready,
    start_llama_runtime_prefetch,
)
from core.model_updater import AsrModelUpdateManager
from core.paths import WorkspaceInstanceLock, WorkspacePaths, default_paths
from core.settings import SettingsManager
from core.store import JobStore, NewJobRequest
from core.updater import UpdateManager
from pipeline.runner import PipelineRunner


class WebRuntime:
    """Single cohesive runtime owned by `app.state.runtime` (no module-global state)."""

    def __init__(
        self,
        paths: WorkspacePaths | None = None,
        settings: SettingsManager | None = None,
        instance_lock: WorkspaceInstanceLock | None = None,
        on_restart_for_update: Callable[[], None] | None = None,
    ) -> None:
        self.paths = paths or default_paths()
        self.paths.ensure_runtime_dirs()
        self.settings = settings or SettingsManager(self.paths)
        self.instance_lock = instance_lock
        self.event_bus = EventBus()
        self.gpu = GpuCoordinator()
        peer_probe = instance_lock if instance_lock is not None else WorkspaceInstanceLock(self.paths)
        self.store = JobStore(
            self.paths.web_db_path,
            recover_interrupted=peer_probe.active_peer_count() == 0,
        )
        self.runner = PipelineRunner(
            self.paths,
            self.settings,
            self.store,
            gpu=self.gpu,
            event_bus=self.event_bus,
        )

        self._mutation_lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._closed = False
        self._shutdown_done = False

        self.updater = UpdateManager(
            self.paths,
            self.settings,
            self.event_bus,
            can_apply=self._can_start_update,
            on_ready_to_restart=on_restart_for_update,
        )
        self.model_updater = AsrModelUpdateManager(
            self.paths,
            self.settings,
            self.gpu,
            self.event_bus,
            can_apply=self._can_start_update,
            evict_asr_worker=self.runner.asr_worker.shutdown,
        )

        self._worker_thread = threading.Thread(
            target=self._dispatch_loop,
            name="job-dispatcher",
            daemon=True,
        )
        self._worker_thread.start()

    def start_background_tasks(self) -> None:
        snap = self.settings.current()
        for iss in snap.issues:
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    message=f"[WARN] 配置项 {iss.key}={iss.raw_value!r}：{iss.message}",
                    level="warn",
                )
            )
        if self.settings.file_error:
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    message=f"[ERROR] 读取 config/config.json 失败：{self.settings.file_error}",
                    level="stage-error",
                )
            )
        if snap.translation_backend == "llamacpp":
            start_llama_runtime_prefetch(self.paths, snap, self.event_bus)
        self.model_updater.start_background_refresh(check_remote=True)
        self.updater.start_background_check_if_enabled()

    def shutdown(self) -> None:
        with self._mutation_lock:
            if self._shutdown_done:
                return
            self._shutdown_done = True
            self._closed = True
            for ev in self._cancel_events.values():
                ev.set()
        self._queue.put(None)
        self._worker_thread.join(timeout=4.0)
        self.runner.shutdown()
        self.store.close()

    def _can_start_update(self) -> tuple[bool, str]:
        if self.store.has_active_jobs():
            return (False, "当前仍有排队或运行中的任务，请等待完成后再升级。")
        if self.instance_lock is not None and self.instance_lock.active_peer_count() > 0:
            return (False, "同目录下还有其他正在运行的 jav-sub 窗口，请先关闭后再升级。")
        return (True, "")

    def _dispatch_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            with self._mutation_lock:
                if self._closed:
                    return
                cancel_ev = self._cancel_events.get(job_id)
                if cancel_ev is None:
                    cancel_ev = threading.Event()
                    self._cancel_events[job_id] = cancel_ev
            try:
                if not cancel_ev.is_set():
                    self.runner.execute_job(job_id, cancel_event=cancel_ev)
            except Exception:
                logger.exception("Unhandled error dispatching job %s", job_id)
            finally:
                with self._mutation_lock:
                    self._cancel_events.pop(job_id, None)

    def submit_jobs(self, requests: list[NewJobRequest]) -> tuple[list[str], int]:
        with self._mutation_lock:
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法提交新任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再提交任务。")
            all_ids, new_ids, rev = self.store.submit_batch(requests)
            for jid in new_ids:
                self._cancel_events[jid] = threading.Event()
                self._queue.put(jid)
        for jid in new_ids:
            job, _, epoch, _ = self.store.get_job(jid)
            if job is not None:
                self.event_bus.publish(
                    AppEvent(
                        kind="job",
                        job_id=jid,
                        run_id=str(job["run_id"]),
                        stage="queued",
                        label="排队等待中",
                        revision=rev,
                        epoch=epoch,
                        extra={"job": job},
                    )
                )
        return (all_ids, rev)

    def retry_job(self, job_id: str) -> dict[str, Any]:
        snap = self.settings.current()
        with self._mutation_lock:
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法重试任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再重试任务。")
            updated = self.store.prepare_retry(
                job_id,
                backend=snap.translation_backend,
                target_lang=snap.target_lang,
                max_workers=int(snap.get("TRANSLATION_MAX_WORKERS", 4)),
            )
            if updated is None:
                raise KeyError(job_id)
            self._cancel_events[job_id] = threading.Event()
            self._queue.put(job_id)
        self.event_bus.publish(
            AppEvent(
                kind="job",
                job_id=job_id,
                run_id=str(updated["run_id"]),
                stage="queued",
                label="排队等待中",
                revision=int(updated["revision"]),
                epoch=self.store.epoch,
                extra={"job": updated},
            )
        )
        return updated

    def cancel_or_delete_job(self, job_id: str) -> dict[str, Any]:
        job, is_tomb, epoch, rev = self.store.get_job(job_id)
        if job is None:
            return {"action": "gone" if is_tomb else "missing", "epoch": epoch, "revision": rev}

        status = str(job["status"])
        if status in ("queued", "running", "cancelling"):
            with self._mutation_lock:
                ev = self._cancel_events.get(job_id)
                if ev is not None:
                    ev.set()
            action, updated = self.store.request_cancel(job_id)
            if updated is not None:
                self.event_bus.publish(
                    AppEvent(
                        kind="job",
                        job_id=job_id,
                        run_id=str(updated["run_id"]),
                        stage=str(updated["stage"]),
                        label=str(updated["stage_label"]),
                        percent=float(updated["progress"]),
                        revision=int(updated["revision"]),
                        epoch=self.store.epoch,
                        extra={"job": updated},
                    )
                )
            return {
                "action": action,
                "job": updated,
                "epoch": self.store.epoch,
                "revision": int(updated["revision"]) if updated else rev,
            }

        deleted, new_rev = self.store.delete_job(job_id)
        if deleted:
            shutil.rmtree(self.paths.jobs_tmp_dir / job_id, ignore_errors=True)
            self.event_bus.publish(
                AppEvent(
                    kind="job",
                    job_id=job_id,
                    stage="deleted",
                    revision=new_rev,
                    epoch=self.store.epoch,
                    extra={"deleted": True},
                )
            )
        return {"action": "deleted", "epoch": self.store.epoch, "revision": new_rev}

    def clear_finished(self) -> tuple[list[str], int]:
        removed, rev = self.store.clear_finished_jobs()
        for jid in removed:
            shutil.rmtree(self.paths.jobs_tmp_dir / jid, ignore_errors=True)
        if removed:
            self.event_bus.publish(
                AppEvent(
                    kind="job",
                    stage="cleared_finished",
                    revision=rev,
                    epoch=self.store.epoch,
                    extra={"deleted_ids": removed},
                )
            )
        return (removed, rev)

    def model_readiness(self, *, include_cuda_probe: bool = True) -> dict[str, Any]:
        snap = self.settings.current()
        use_local_llm = snap.translation_backend == "llamacpp"

        rt_ready, _ = check_llama_runtime_ready(self.paths, snap)
        model_update_state = self.model_updater.status(refresh=True)
        asr_ready = bool(model_update_state.get("ready"))
        llm_ready, _ = check_gguf_ready(
            self.paths,
            str(snap.get("LLAMACPP_MODEL_REPO")),
            (str(snap.get("LLAMACPP_MODEL_FILE")),),
            (snap.raw("LLAMACPP_GGUF_PATH"),),
        )

        items: list[dict[str, Any]] = [
            {
                "id": "llama_cpp_runtime",
                "label": "CUDA 推理运行库 (llama.cpp v1.1.0)",
                "size_hint": "~650 MB",
                "ready": rt_ready,
            },
            {
                "id": "moss_asr",
                "label": "语音识别模型 (MOSS-Transcribe-Diarize BF16)",
                "size_hint": "~1.83 GB",
                "ready": asr_ready,
            },
        ]
        if use_local_llm:
            items.append(
                {
                    "id": "hymt3_llm",
                    "label": "本地翻译模型 (Hy-MT3-7B Q4)",
                    "size_hint": "~4.8 GB",
                    "ready": llm_ready,
                }
            )

        cuda_info: dict[str, Any] = {"checked": False, "ok": True, "warning": ""}
        if include_cuda_probe:
            gpus = probe_nvidia_gpus()
            min_asr = int(snap.get("ASR_MIN_PHYSICAL_VRAM_MB", 4096))
            if not gpus:
                cuda_info = {
                    "checked": True,
                    "ok": False,
                    "warning": "未检测到 NVIDIA CUDA 显卡（程序不支持 CPU 回退），请检查驱动。",
                }
            else:
                g0 = gpus[0]
                if g0.total_mb < min_asr:
                    cuda_info = {
                        "checked": True,
                        "ok": False,
                        "device": g0.name,
                        "total_mb": g0.total_mb,
                        "warning": f"显卡 {g0.name} ({g0.total_mb} MB) 低于语音识别最低要求 ({min_asr} MB)。",
                    }
                elif use_local_llm and g0.total_mb < 7800:
                    cuda_info = {
                        "checked": True,
                        "ok": True,
                        "device": g0.name,
                        "total_mb": g0.total_mb,
                        "warning": f"当前显卡 {g0.name} ({g0.total_mb} MB) 小于 8 GB，本地 7B 翻译可能显存不足，建议改用 API 翻译或仅日文模式。",
                    }
                else:
                    cuda_info = {
                        "checked": True,
                        "ok": True,
                        "device": g0.name,
                        "total_mb": g0.total_mb,
                        "warning": "",
                    }

        missing = [it for it in items if not it["ready"]]
        return {
            "pipeline_ready": len(missing) == 0 and cuda_info["ok"] and not cuda_info["warning"],
            "auto_download": bool(snap.get("LLAMACPP_AUTO_DOWNLOAD", True)),
            "items": items,
            "missing_count": len(missing),
            "cuda": cuda_info,
            "asr_model_update": model_update_state,
        }
