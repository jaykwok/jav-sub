"""Unified subtitle pipeline runner shared identically by Web console and CLI."""

from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr.chunking import (
    analyze_wav_energy,
    plan_chunk_cuts_detailed,
    slice_wav_chunks,
)
from asr.worker import AsrWorkerManager
from core.errors import AppError, JobCancelledError, classify_job_error
from core.events import (
     STAGE_LABELS,
    AppEvent,
    EventBus,
    StageId,
    compute_overall_percent,
)
from core.gpu import GpuCoordinator
from core.media import (
    compute_media_fingerprint,
    extract_audio_16k_wav,
    get_wav_duration,
    probe_media_duration,
)
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot, SettingsManager
from core.store import JobStore
from llm.local_server import LlamaServerManager
from llm.translator import SubtitleTranslator
from pipeline.publisher import (
    export_verified_generation,
    publish_job_outputs,
    verify_generation_dir,
)
from subtitles.planner import plan_source_cues

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobRunResult:
    job_id: str
    run_id: str
    status: str  # done | export_failed | failed | cancelled
    srt_path: str
    cue_count: int
    duration_s: float
    error_code: str = ""
    error_message: str = ""


def _create_job_logger(log_path: Path, logger_name: str) -> tuple[logging.Logger, logging.FileHandler]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    job_logger = logging.getLogger(logger_name)
    job_logger.setLevel(logging.INFO)
    job_logger.propagate = False
    for existing in list(job_logger.handlers):
        job_logger.removeHandler(existing)
        existing.close()
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    job_logger.addHandler(handler)
    return (job_logger, handler)


class PipelineRunner:
    """Executes end-to-end subtitle generation for a single `JobStore` record."""

    def __init__(
        self,
        paths: WorkspacePaths,
        settings: SettingsManager,
        store: JobStore,
        gpu: GpuCoordinator | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.paths = paths
        self.settings = settings
        self.store = store
        self.gpu = gpu or GpuCoordinator()
        self.event_bus = event_bus or EventBus()
        self.asr_worker = AsrWorkerManager(self.paths, self.gpu)
        self.llama_server = LlamaServerManager(self.paths, self.gpu)
        self.translator = SubtitleTranslator(
            self.paths, self.gpu, local_server=self.llama_server
        )

    def shutdown(self) -> None:
        self.asr_worker.shutdown()
        self.llama_server.shutdown()

    def execute_job(
        self,
        job_id: str,
        *,
        cancel_event: threading.Event | None = None,
        claimed_job: dict[str, Any] | None = None,
        is_pause_requested: Any | None = None,
    ) -> JobRunResult | None:
        job = claimed_job if claimed_job is not None else self.store.start_run(job_id)
        if job is None:
            return None
        self._emit_terminal(job)

        run_id = str(job["run_id"])
        video_path = Path(job["video_path"])
        target_srt_path = Path(job["output_path"])
        mode = str(job["mode"])
        skip_translation = mode == "ja_only"
        started_t = time.perf_counter()

        snapshot: ConfigSnapshot = self.settings.current().with_overrides(
            TRANSLATION_BACKEND=job["backend"],
            TARGET_LANG=job["target_lang"],
            TRANSLATION_MAX_WORKERS=job["max_workers"],
        )

        run_log_enabled = bool(snapshot.get("RUN_LOG_ENABLED", True))
        run_log_path = (
            self.paths.job_logs_dir / job_id / f"{video_path.stem}.run.log"
            if run_log_enabled
            else None
        )
        job_logger: logging.Logger | None = None
        log_handler: logging.FileHandler | None = None

        def _log(msg: str, *, level: str = "info") -> None:
            if job_logger is not None:
                getattr(job_logger, "warning" if level == "warn" else ("error" if level == "stage-error" else "info"))(msg)
            self.event_bus.publish(
                AppEvent(
                    kind="log",
                    job_id=job_id,
                    run_id=run_id,
                    message=f"[{video_path.name}] {msg}",
                    level=level,
                )
            )

        def _report_stage(stage: str, done: int = 0, total: int = 0) -> None:
            base_label = STAGE_LABELS.get(stage, stage)
            label = f"{base_label} {done}/{total}" if total > 0 else base_label
            pct = compute_overall_percent(
                stage, done, total, skip_translation=skip_translation
            )
            rev = self.store.update_progress(
                job_id,
                run_id,
                stage=stage,
                stage_label=label,
                percent=pct,
                done_units=done,
                total_units=total,
            )
            if rev is not None:
                self.event_bus.publish(
                    AppEvent(
                        kind="job",
                        job_id=job_id,
                        run_id=run_id,
                        stage=stage,
                        label=label,
                        done=done,
                        total=total,
                        percent=pct,
                        revision=rev,
                        epoch=self.store.epoch,
                    )
                )

        job_tmp_dir = self.paths.jobs_tmp_dir / job_id
        audio_tmp_dir = job_tmp_dir / "audio"
        chunks_tmp_dir = job_tmp_dir / "chunks"

        try:
            if run_log_path is not None:
                job_logger, log_handler = _create_job_logger(
                    run_log_path, f"jav_sub.job.{job_id}.{run_id}"
                )
            # Fast-path export recovery if a verified generation already exists for this job.
            existing_gen_str = str(job.get("generation_dir") or "").strip()
            if existing_gen_str:
                existing_gen = Path(existing_gen_str)
                if verify_generation_dir(existing_gen) is not None:
                    _report_stage(StageId.EXPORTING.value, 0, 1)
                    cue_count = export_verified_generation(existing_gen, target_srt_path)
                    shutil.rmtree(job_tmp_dir, ignore_errors=True)
                    elapsed = round(time.perf_counter() - started_t, 2)
                    _log(f"已从归档产物直接恢复导出（共 {cue_count} 条字幕，耗时 {elapsed:.1f}s）")
                    done_rec = self.store.finish_run(
                        job_id,
                        run_id,
                        status="done",
                        subtitle_cue_count=cue_count,
                        duration_s=elapsed,
                        generation_dir=str(existing_gen),
                    )
                    self._emit_terminal(done_rec)
                    return JobRunResult(
                        job_id=job_id,
                        run_id=run_id,
                        status="done",
                        srt_path=str(target_srt_path),
                        cue_count=cue_count,
                        duration_s=elapsed,
                    )

            if not video_path.is_file():
                raise AppError("VIDEO_NOT_FOUND", f"找不到源视频文件：{video_path}")

            _log(f"开始任务（模式={mode}，后端={'跳过翻译' if skip_translation else snapshot.translation_backend}）")
            _report_stage(StageId.PROBING.value, 0, 1)

            media_fp = compute_media_fingerprint(video_path)
            duration_s = probe_media_duration(
                video_path,
                paths=self.paths,
                timeout_s=float(snapshot.get("FFPROBE_TIMEOUT_S", 60.0)),
                cancel_event=cancel_event,
            )

            _report_stage(StageId.EXTRACTING_AUDIO.value, 0, 1)
            wav_path = audio_tmp_dir / f"{media_fp}.wav"
            extract_audio_16k_wav(
                video_path,
                wav_path,
                paths=self.paths,
                dynaudnorm=bool(snapshot.get("AUDIO_DYNAUDNORM", True)),
                loudnorm=bool(snapshot.get("AUDIO_USE_LOUDNORM", False)),
                cancel_event=cancel_event,
            )
            wav_dur = get_wav_duration(wav_path) or duration_s

            _report_stage(StageId.CHUNKING.value, 0, 1)
            max_chunk_s = float(snapshot.get("ASR_MOSS_CHUNK_MAX_S", 180.0))
            min_chunk_s = float(snapshot.get("ASR_MOSS_CHUNK_MIN_S", 30.0))
            min_pause_s = float(snapshot.get("ASR_CHUNK_MIN_PAUSE_S", 0.6))
            if wav_dur <= max_chunk_s:
                spans = [(0.0, wav_dur)]
                cut_kinds = ["end"]
            else:
                energy = analyze_wav_energy(wav_path, min_pause_s=min_pause_s)
                planned_spans = plan_chunk_cuts_detailed(
                    energy.pause_runs,
                    energy.duration_s or wav_dur,
                    max_s=max_chunk_s,
                    min_s=min_chunk_s,
                    rms=energy.rms,
                    frame_s=energy.frame_s,
                )
                spans = [(p.start_s, p.end_s) for p in planned_spans]
                cut_kinds = [p.cut_kind for p in planned_spans]

            shutil.rmtree(chunks_tmp_dir, ignore_errors=True)
            chunk_specs = slice_wav_chunks(
                wav_path,
                spans,
                chunks_tmp_dir,
                cut_kinds=cut_kinds,
                cancel_event=cancel_event,
            )
            _log(f"音频时长 {wav_dur:.1f}s，切分为 {len(chunk_specs)} 个识别分块")

            raw_segments = self.asr_worker.transcribe_chunks(
                chunk_specs,
                snapshot,
                cancel_event=cancel_event,
                on_stage=_report_stage,
            )
            shutil.rmtree(chunks_tmp_dir, ignore_errors=True)

            _report_stage(StageId.PLANNING_CUES.value, 0, 1)
            filter_vocalisations = snapshot.filter_vocalisations
            cues = plan_source_cues(
                raw_segments,
                max_source_chars=int(snapshot.get("SUBTITLE_MAX_SOURCE_CHARS", 32)),
                max_display_s=float(snapshot.get("SUBTITLE_MAX_DISPLAY_DURATION_S", 7.0)),
                min_duration_s=float(snapshot.get("MIN_SUBTITLE_DURATION", 0.6)),
                linger_s=float(snapshot.get("SUBTITLE_LINGER_S", 0.35)),
                filter_vocalisations=filter_vocalisations,
            )
            filter_note = "（已开启纯喘息/语气词过滤）" if filter_vocalisations else ""
            _log(f"原文断句完成：共规划 {len(cues)} 条字幕单元{filter_note}")

            translations: list[str] | None = None
            if not skip_translation and cues:
                translations = self.translator.translate_cues(
                    cues,
                    snapshot,
                    max_workers_override=int(job["max_workers"]),
                    cancel_event=cancel_event,
                    on_stage=_report_stage,
                )

            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")

            _report_stage(StageId.EXPORTING.value, 0, 1)
            if log_handler is not None:
                log_handler.flush()

            published = publish_job_outputs(
                self.paths,
                job_id=job_id,
                run_id=run_id,
                video_path=video_path,
                target_srt_path=target_srt_path,
                mode=mode,
                target_lang=snapshot.target_lang,
                cues=cues,
                translations=translations,
                run_log_path=run_log_path,
                metadata={
                    "video_duration_s": round(wav_dur, 2),
                    "backend": "none" if skip_translation else snapshot.translation_backend,
                },
            )

            elapsed = round(time.perf_counter() - started_t, 2)
            if published.export_error:
                _log(published.export_error, level="warn")
                rec = self.store.finish_run(
                    job_id,
                    run_id,
                    status="export_failed",
                    subtitle_cue_count=published.cue_count,
                    duration_s=elapsed,
                    generation_dir=str(published.generation_dir),
                    error_code="EXPORT_FAILED",
                    error_message=published.export_error,
                )
                self._emit_terminal(rec)
                return JobRunResult(
                    job_id=job_id,
                    run_id=run_id,
                    status="export_failed",
                    srt_path=str(target_srt_path),
                    cue_count=published.cue_count,
                    duration_s=elapsed,
                    error_code="EXPORT_FAILED",
                    error_message=published.export_error,
                )

            shutil.rmtree(job_tmp_dir, ignore_errors=True)
            _log(f"任务完成：共导出 {published.cue_count} 条字幕 -> {target_srt_path.name}（耗时 {elapsed:.1f}s）")
            rec = self.store.finish_run(
                job_id,
                run_id,
                status="done",
                subtitle_cue_count=published.cue_count,
                duration_s=elapsed,
                generation_dir=str(published.generation_dir),
            )
            self._emit_terminal(rec)
            return JobRunResult(
                job_id=job_id,
                run_id=run_id,
                status="done",
                srt_path=str(target_srt_path),
                cue_count=published.cue_count,
                duration_s=elapsed,
            )

        except JobCancelledError:
            shutil.rmtree(chunks_tmp_dir, ignore_errors=True)
            elapsed = round(time.perf_counter() - started_t, 2)
            pause_intent = bool(is_pause_requested is not None and is_pause_requested())
            rec = self.store.finish_run(
                job_id,
                run_id,
                status="paused" if pause_intent else "cancelled",
                duration_s=None if pause_intent else elapsed,
                error_code="" if pause_intent else "CANCELLED",
                error_message="" if pause_intent else "任务已取消",
            )
            final_status = str(rec["status"]) if rec is not None else ("paused" if pause_intent else "cancelled")
            if final_status == "paused":
                _log("任务已暂停，恢复后将自动复用已完成缓存", level="warn")
            else:
                _log("任务已取消", level="warn")
            self._emit_terminal(rec)
            return JobRunResult(
                job_id=job_id,
                run_id=run_id,
                status=final_status,
                srt_path=str(target_srt_path),
                cue_count=0,
                duration_s=elapsed,
                error_code="" if final_status == "paused" else "CANCELLED",
                error_message="" if final_status == "paused" else "任务已取消",
            )
        except BaseException as exc:
            # Remove transient chunk slices on failure while preserving `tmp/jobs/<id>/audio/`
            # so failed runs can be retried or reproduced without re-extracting audio.
            shutil.rmtree(chunks_tmp_dir, ignore_errors=True)
            code, user_msg = classify_job_error(exc)
            elapsed = round(time.perf_counter() - started_t, 2)
            _log(f"任务失败 [{code}]：{user_msg}", level="stage-error")
            rec = self.store.finish_run(
                job_id,
                run_id,
                status="failed",
                duration_s=elapsed,
                error_code=code,
                error_message=user_msg,
            )
            self._emit_terminal(rec)
            return JobRunResult(
                job_id=job_id,
                run_id=run_id,
                status="failed",
                srt_path=str(target_srt_path),
                cue_count=0,
                duration_s=elapsed,
                error_code=code,
                error_message=user_msg,
            )
        finally:
            if log_handler is not None and job_logger is not None:
                job_logger.removeHandler(log_handler)
                log_handler.close()

    def _emit_terminal(self, record: dict[str, Any] | None) -> None:
        if record is None:
            return
        self.event_bus.publish(
            AppEvent(
                kind="job",
                job_id=str(record["job_id"]),
                run_id=str(record["run_id"]),
                stage=str(record["stage"]),
                label=str(record["stage_label"]),
                percent=float(record["progress"]),
                revision=int(record["revision"]),
                epoch=self.store.epoch,
                extra={"job": record},
            )
        )
