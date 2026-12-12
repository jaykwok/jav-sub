"""Dependency-injected Web runtime coordinating SQLite store, worker queue, GPU, and updater."""

from __future__ import annotations

import logging
import shutil
import threading
import time
from typing import Any, Callable

from core.errors import AppError

logger = logging.getLogger(__name__)
from core.events import AppEvent, EventBus
from core.gpu import GpuCoordinator, probe_nvidia_gpus
from core.hub import (
    PINNED_LLAMACPP_VERSION,
    check_gguf_ready,
    check_llama_runtime_ready,
    start_llama_runtime_prefetch,
)
from core.model_updater import AsrModelUpdateManager
from core.paths import WorkspaceInstanceLock, WorkspacePaths, default_paths
from core.settings import SettingsManager
from core.storage import (
    build_storage_protection,
    clean_storage,
    scan_storage,
    validate_cleanup_selection,
)
from core.store import ACTIVE_STATUSES, JobStore, NewJobRequest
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

        self._mutation_lock = threading.RLock()
        self._queue_cv = threading.Condition(self._mutation_lock)
        self._cancel_events: dict[str, threading.Event] = {}
        self._pausing_job_ids: set[str] = set()
        self._active_job_id: str | None = None
        self._resume_after_pause = False
        self._storage_cleaning = False
        self._storage_seq = 0
        self._storage_last_result: dict[str, Any] | None = None
        self._storage_thread: threading.Thread | None = None
        self.preserved_job_ids: set[str] | None = None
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
        with self._queue_cv:
            if self._shutdown_done:
                return
            self._shutdown_done = True
            self._closed = True
            for ev in self._cancel_events.values():
                ev.set()
            self._queue_cv.notify_all()
        self._worker_thread.join(timeout=4.0)
        storage_t = self._storage_thread
        if storage_t is not None and storage_t.is_alive():
            storage_t.join(timeout=4.0)
        self.runner.shutdown()
        try:
            self.preserved_job_ids = self.store.failed_job_ids()
        except Exception:
            logger.warning("Failed to snapshot preserved job IDs before store close", exc_info=True)
        self.store.close()

    def is_pausing(self) -> bool:
        with self._mutation_lock:
            return bool(self._pausing_job_ids) and not self._resume_after_pause

    def _publish_queue_resync(self, rev: int, *, stage: str) -> None:
        self.event_bus.publish(
            AppEvent(
                kind="job",
                stage=stage,
                revision=rev,
                epoch=self.store.epoch,
            )
        )

    def _can_start_update(self) -> tuple[bool, str]:
        if self._storage_cleaning:
            return (False, "正在清理存储空间，请等待完成后再更新。")
        if self.store.has_active_jobs():
            return (False, "队列中仍有未结束的任务，请完成或取消后再更新。")
        if self.instance_lock is not None and self.instance_lock.active_peer_count() > 0:
            return (False, "同目录下还有其他正在运行的 jav-sub 窗口，请先关闭后再升级。")
        return (True, "")

    def start_software_update(self) -> dict[str, Any]:
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再更新。")
            return self.updater.start_upgrade()

    def start_model_update(self) -> dict[str, Any]:
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再更新。")
            return self.model_updater.start_update()

    def _dispatch_loop(self) -> None:
        while True:
            with self._queue_cv:
                if self._closed:
                    return
                if self._pausing_job_ids or self._storage_cleaning:
                    self._queue_cv.wait(timeout=0.5)
                    continue
                try:
                    claimed = self.store.claim_next_queued_job()
                except Exception:
                    logger.warning("Failed to claim next queued job; retrying shortly", exc_info=True)
                    self._queue_cv.wait(timeout=1.0)
                    continue
                if claimed is None:
                    self._queue_cv.wait(timeout=1.0)
                    continue
                job_id = str(claimed["job_id"])
                cancel_ev = threading.Event()
                self._cancel_events[job_id] = cancel_ev
                self._active_job_id = job_id

            def _is_pause_req(jid: str = job_id) -> bool:
                with self._mutation_lock:
                    return jid in self._pausing_job_ids

            res = None
            try:
                res = self.runner.execute_job(
                    job_id,
                    cancel_event=cancel_ev,
                    claimed_job=claimed,
                    is_pause_requested=_is_pause_req,
                )
            except Exception:
                logger.exception("Unhandled error dispatching job %s", job_id)
            finally:
                resumed_count = 0
                resumed_rev = 0
                should_resume = False
                was_paused = res is not None and res.status == "paused"
                with self._queue_cv:
                    self._cancel_events.pop(job_id, None)
                    self._pausing_job_ids.discard(job_id)
                    if self._active_job_id == job_id:
                        self._active_job_id = None
                    if self._resume_after_pause and not self._pausing_job_ids:
                        self._resume_after_pause = False
                        should_resume = True
                        try:
                            resumed_count, resumed_rev = self.store.resume_all()
                        except Exception:
                            logger.warning("Failed to execute deferred resume_all", exc_info=True)
                        self._queue_cv.notify_all()
                if was_paused and not should_resume:
                    try:
                        self.runner.asr_worker.shutdown()
                    except Exception:
                        logger.debug("ASR worker shutdown during pause ignored", exc_info=True)
                if resumed_count > 0:
                    self._publish_queue_resync(resumed_rev, stage="resumed_all")

    def submit_jobs(self, requests: list[NewJobRequest]) -> tuple[list[str], int]:
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再提交任务。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法提交新任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再提交任务。")
            force_paused: bool | None = True if (self._pausing_job_ids and not self._resume_after_pause) else None
            all_ids, new_ids, rev = self.store.submit_batch(requests, paused=force_paused)
            if new_ids:
                self._queue_cv.notify_all()
        for jid in new_ids:
            job, _, epoch, _ = self.store.get_job(jid)
            if job is not None:
                self.event_bus.publish(
                    AppEvent(
                        kind="job",
                        job_id=jid,
                        run_id=str(job["run_id"]),
                        stage=str(job["stage"]),
                        label=str(job["stage_label"]),
                        revision=rev,
                        epoch=epoch,
                        extra={"job": job},
                    )
                )
        return (all_ids, rev)

    def retry_job(self, job_id: str) -> dict[str, Any]:
        snap = self.settings.current()
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再重试任务。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法重试任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再重试任务。")
            force_paused: bool | None = True if (self._pausing_job_ids and not self._resume_after_pause) else None
            updated = self.store.prepare_retry(
                job_id,
                backend=snap.translation_backend,
                target_lang=snap.target_lang,
                max_workers=int(snap.get("TRANSLATION_MAX_WORKERS", 4)),
                paused=force_paused,
            )
            if updated is None:
                raise KeyError(job_id)
            self._queue_cv.notify_all()
        self.event_bus.publish(
            AppEvent(
                kind="job",
                job_id=job_id,
                run_id=str(updated["run_id"]),
                stage=str(updated["stage"]),
                label=str(updated["stage_label"]),
                revision=int(updated["revision"]),
                epoch=self.store.epoch,
                extra={"job": updated},
            )
        )
        return updated

    def pause_all_jobs(self) -> dict[str, Any]:
        with self._queue_cv:
            self._resume_after_pause = False
            running_ids, queued_cnt, rev = self.store.pause_all()
            if self._active_job_id is not None and self._active_job_id in running_ids:
                self._pausing_job_ids.add(self._active_job_id)
                ev = self._cancel_events.get(self._active_job_id)
                if ev is not None:
                    ev.set()
            pausing_now = bool(self._pausing_job_ids)
            remote_running = any(rid != self._active_job_id for rid in running_ids)
        if queued_cnt > 0 or pausing_now:
            self._publish_queue_resync(rev, stage="paused_all")
        msg = ""
        if remote_running:
            prefix = "已暂停其余排队任务；" if queued_cnt > 0 else ""
            msg = f"{prefix}当前运行中的任务位于另一个窗口，请在对应窗口暂停或关闭多余窗口。"
        return {
            "paused_queued": queued_cnt,
            "pausing": pausing_now,
            "remote_running": remote_running,
            "message": msg,
            "epoch": self.store.epoch,
            "revision": rev,
        }

    def resume_all_jobs(self) -> dict[str, Any]:
        with self._queue_cv:
            if self._storage_cleaning:
                raise AppError("STORAGE_CLEANUP_IN_PROGRESS", "正在清理存储空间，请等待完成后再恢复任务。")
            if self.updater.is_updating():
                raise AppError("UPDATE_IN_PROGRESS", "正在下载或准备版本升级，暂时无法恢复任务。")
            if self.model_updater.is_updating():
                raise AppError("MODEL_UPDATE_IN_PROGRESS", "正在更新语音识别模型，请等待完成后再恢复任务。")
            resumed, rev = self.store.resume_all()
            if self._pausing_job_ids:
                self._resume_after_pause = True
            self._queue_cv.notify_all()
            pausing_now = bool(self._pausing_job_ids) and not self._resume_after_pause
        if resumed > 0:
            self._publish_queue_resync(rev, stage="resumed_all")
        return {
            "resumed": resumed,
            "pausing": pausing_now,
            "epoch": self.store.epoch,
            "revision": rev,
        }

    def move_job_next(self, job_id: str) -> dict[str, Any]:
        with self._queue_cv:
            updated = self.store.move_job_next(job_id)
            if updated is None:
                raise KeyError(job_id)
        rev = int(updated["revision"])
        self._publish_queue_resync(rev, stage="reordered")
        return updated

    def cancel_or_delete_job(self, job_id: str) -> dict[str, Any]:
        with self._queue_cv:
            job, is_tomb, epoch, rev = self.store.get_job(job_id)
            if job is None:
                return {"action": "gone" if is_tomb else "missing", "epoch": epoch, "revision": rev}
            status = str(job["status"])
            if status in ACTIVE_STATUSES:
                # Single-job cancel always overrides any pending pause intent.
                self._pausing_job_ids.discard(job_id)
                ev = self._cancel_events.get(job_id)
                if ev is not None:
                    ev.set()
                action, updated = self.store.request_cancel(job_id)
                is_active_branch = True
            else:
                action, updated = ("delete", None)
                deleted, new_rev = self.store.delete_job(job_id)
                is_active_branch = False

        if is_active_branch:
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

    def storage_status(self) -> dict[str, Any]:
        with self._mutation_lock:
            return {
                "seq": int(self._storage_seq),
                "cleaning": bool(self._storage_cleaning),
                "last_result": dict(self._storage_last_result) if self._storage_last_result is not None else None,
            }

    def _can_start_storage_cleanup_locked(self) -> tuple[bool, str]:
        if self._storage_cleaning:
            return (False, "正在清理存储空间，请等待当前清理完成。")
        if self._active_job_id is not None or self._pausing_job_ids or self.store.has_inflight_jobs():
            return (False, "队列中仍有运行中或排队中的任务，请等待完成或先点击「全部暂停」后再清理。")
        if self.updater.is_updating():
            return (False, "正在执行软件版本更新，请等待完成后再清理。")
        if self.model_updater.is_updating():
            return (False, "正在更新语音识别模型，请等待完成后再清理。")
        peer_lock = self.instance_lock if self.instance_lock is not None else WorkspaceInstanceLock(self.paths)
        if peer_lock.active_peer_count() > 0:
            return (False, "同目录下还有其他正在运行的 jav-sub 窗口，请先关闭后再清理。")
        return (True, "")

    def _build_storage_protection(self, snap: Any) -> Any:
        return build_storage_protection(
            self.paths,
            snap,
            config_error=self.settings.file_error,
            protected_tmp_ids=self.store.protected_tmp_job_ids(),
            failed_tmp_ids=self.store.failed_tmp_job_ids(),
            protected_output_dirs=self.store.protected_output_dir_names(self.paths.outputs_dir),
        )

    def storage_summary(self) -> dict[str, Any]:
        snap = self.settings.current()
        prot = self._build_storage_protection(snap)
        summary = scan_storage(self.paths, snap, prot)
        with self._queue_cv:
            can_clean, blocked_reason = self._can_start_storage_cleanup_locked()
            cleaning = bool(self._storage_cleaning)
            seq = int(self._storage_seq)
            last_result = dict(self._storage_last_result) if self._storage_last_result is not None else None
        summary.update(
            {
                "seq": seq,
                "can_clean": can_clean,
                "blocked_reason": blocked_reason,
                "has_paused_jobs": self.store.has_paused_jobs(),
                "cleaning": cleaning,
                "last_result": last_result,
            }
        )
        return summary

    def start_storage_cleanup(
        self,
        categories: list[str],
        model_item_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        clean_cats, clean_models = validate_cleanup_selection(categories, model_item_ids)
        with self._queue_cv:
            ok, reason = self._can_start_storage_cleanup_locked()
            if not ok:
                raise AppError("STORAGE_CLEANUP_BLOCKED", reason)
            self._storage_cleaning = True
            self._storage_seq += 1
            cleanup_seq = self._storage_seq
            worker = threading.Thread(
                target=self._run_storage_cleanup,
                args=(clean_cats, clean_models, cleanup_seq),
                name="storage-cleaner",
                daemon=True,
            )
            self._storage_thread = worker
            status = self.storage_status()
        self.event_bus.publish(AppEvent(kind="storage", stage="started", extra={"storage": status}))
        try:
            worker.start()
        except BaseException:
            with self._queue_cv:
                self._storage_cleaning = False
                self._queue_cv.notify_all()
            raise
        return status

    def _run_storage_cleanup(self, categories: list[str], model_item_ids: list[str], cleanup_seq: int) -> None:
        result: dict[str, Any]
        maint_lock = self.instance_lock if self.instance_lock is not None else WorkspaceInstanceLock(self.paths)
        try:
            with maint_lock.exclusive_maintenance(timeout_s=1.0):
                if "asr_cache" in categories or model_item_ids:
                    try:
                        self.runner.asr_worker.shutdown()
                    except Exception:
                        logger.debug("Evicting idle ASR worker before storage cleanup failed", exc_info=True)
                snap = self.settings.current()
                prot = self._build_storage_protection(snap)
                result = clean_storage(
                    self.paths,
                    snap,
                    prot,
                    categories=categories,
                    model_item_ids=model_item_ids,
                )
        except Exception as exc:
            logger.warning("Storage cleanup failed: %s", exc)
            result = {
                "categories": list(categories),
                "model_item_ids": list(model_item_ids),
                "freed_bytes": 0,
                "freed_size_label": "0 B",
                "deleted_files": 0,
                "skipped_files": 0,
                "finished_at": time.time(),
                "error": str(exc),
            }
        finally:
            result["seq"] = cleanup_seq
            with self._queue_cv:
                self._storage_cleaning = False
                self._storage_last_result = result
                status = self.storage_status()
                self._queue_cv.notify_all()
            self.event_bus.publish(AppEvent(kind="storage", stage="finished", extra={"storage": status}))
            if model_item_ids and not result.get("error"):
                try:
                    self.model_updater.refresh_local_status(allow_compute_hash=False, emit=True)
                except Exception:
                    logger.debug("Refresh model status after storage cleanup skipped", exc_info=True)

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
                "label": f"CUDA 推理运行库 (llama.cpp {PINNED_LLAMACPP_VERSION})",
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
