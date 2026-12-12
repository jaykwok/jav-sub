"""Structured stage events and in-process pub/sub bus for Web SSE and CLI."""

from __future__ import annotations

import asyncio
import enum
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)


class StageId(str, enum.Enum):
    QUEUED = "queued"
    PROBING = "probing"
    EXTRACTING_AUDIO = "extracting_audio"
    CHUNKING = "chunking"
    ASR_LOADING = "asr_loading"
    ASR_TRANSCRIBING = "asr_transcribing"
    PLANNING_CUES = "planning_cues"
    TRANSLATING = "translating"
    REPAIRING = "repairing"
    EXPORTING = "exporting"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


STAGE_LABELS: dict[str, str] = {
    StageId.QUEUED.value: "排队等待中",
    StageId.PROBING.value: "读取媒体信息",
    StageId.EXTRACTING_AUDIO.value: "提取音频",
    StageId.CHUNKING.value: "音频静音切分",
    StageId.ASR_LOADING.value: "准备语音识别引擎",
    StageId.ASR_TRANSCRIBING.value: "日语语音识别",
    StageId.PLANNING_CUES.value: "整理日文断句与时间轴",
    StageId.TRANSLATING.value: "字幕翻译",
    StageId.REPAIRING.value: "复译校验",
    StageId.EXPORTING.value: "导出字幕与归档",
    StageId.DONE.value: "已完成",
    StageId.FAILED.value: "失败",
    StageId.CANCELLED.value: "已取消",
}


def compute_overall_percent(
    stage: str,
    done: int = 0,
    total: int = 0,
    *,
    skip_translation: bool = False,
    skip_asr: bool = False,
) -> float:
    frac = (max(0, min(done, total)) / total) if total > 0 else 0.0
    if skip_asr:
        ranges: dict[str, tuple[float, float]] = {
            StageId.QUEUED.value: (0.0, 0.0),
            StageId.PROBING.value: (1.0, 5.0),
            StageId.TRANSLATING.value: (5.0, 86.0),
            StageId.REPAIRING.value: (86.0, 95.0),
            StageId.EXPORTING.value: (95.0, 99.0),
            StageId.DONE.value: (100.0, 100.0),
        }
    elif skip_translation:
        ranges = {
            StageId.QUEUED.value: (0.0, 0.0),
            StageId.PROBING.value: (1.0, 3.0),
            StageId.EXTRACTING_AUDIO.value: (3.0, 12.0),
            StageId.CHUNKING.value: (12.0, 16.0),
            StageId.ASR_LOADING.value: (16.0, 22.0),
            StageId.ASR_TRANSCRIBING.value: (22.0, 90.0),
            StageId.PLANNING_CUES.value: (90.0, 96.0),
            StageId.EXPORTING.value: (96.0, 99.0),
            StageId.DONE.value: (100.0, 100.0),
        }
    else:
        ranges = {
            StageId.QUEUED.value: (0.0, 0.0),
            StageId.PROBING.value: (1.0, 3.0),
            StageId.EXTRACTING_AUDIO.value: (3.0, 10.0),
            StageId.CHUNKING.value: (10.0, 14.0),
            StageId.ASR_LOADING.value: (14.0, 18.0),
            StageId.ASR_TRANSCRIBING.value: (18.0, 56.0),
            StageId.PLANNING_CUES.value: (56.0, 59.0),
            StageId.TRANSLATING.value: (59.0, 90.0),
            StageId.REPAIRING.value: (90.0, 96.0),
            StageId.EXPORTING.value: (96.0, 99.0),
            StageId.DONE.value: (100.0, 100.0),
        }
    lo, hi = ranges.get(stage, (0.0, 0.0))
    return round(lo + (hi - lo) * frac, 1)


@dataclass(frozen=True)
class AppEvent:
    kind: str  # "job" | "log" | "gpu" | "update" | "config"
    job_id: str = ""
    run_id: str = ""
    stage: str = ""
    label: str = ""
    done: int = 0
    total: int = 0
    percent: float = 0.0
    message: str = ""
    level: str = "info"
    revision: int = 0
    epoch: int = 0
    extra: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": self.kind,
            "timestamp": self.timestamp,
        }
        if self.job_id:
            payload["job_id"] = self.job_id
        if self.run_id:
            payload["run_id"] = self.run_id
        if self.stage:
            payload["stage"] = self.stage
        if self.label:
            payload["label"] = self.label
        if self.total > 0 or self.done > 0:
            payload["done"] = self.done
            payload["total"] = self.total
        if self.percent > 0:
            payload["percent"] = self.percent
        if self.message:
            payload["message"] = self.message
        if self.level:
            payload["level"] = self.level
        if self.revision:
            payload["revision"] = self.revision
        if self.epoch:
            payload["epoch"] = self.epoch
        if self.extra:
            payload.update(self.extra)
        return payload


class EventBus:
    """Thread-safe event hub pushing structured events to SSE queues and listeners."""

    def __init__(self, *, history_limit: int = 200) -> None:
        self._lock = threading.Lock()
        self._sync_listeners: list[Callable[[AppEvent], None]] = []
        self._async_subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()
        self._recent_logs: list[dict[str, Any]] = []
        self._history_limit = max(20, history_limit)

    def subscribe_sync(self, callback: Callable[[AppEvent], None]) -> Callable[[], None]:
        with self._lock:
            self._sync_listeners.append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                if callback in self._sync_listeners:
                    self._sync_listeners.remove(callback)

        return _unsubscribe

    def subscribe_async(
        self, loop: asyncio.AbstractEventLoop, maxsize: int = 256
    ) -> tuple[asyncio.Queue[dict[str, Any]], Callable[[], None]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)
        pair = (loop, queue)
        with self._lock:
            self._async_subscribers.add(pair)

        def _unsubscribe() -> None:
            with self._lock:
                self._async_subscribers.discard(pair)

        return queue, _unsubscribe

    def recent_logs(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent_logs)

    def clear_logs(self) -> None:
        with self._lock:
            self._recent_logs.clear()

    def publish(self, event: AppEvent) -> None:
        serialized = event.to_dict()
        with self._lock:
            if event.message:
                self._recent_logs.append(serialized)
                if len(self._recent_logs) > self._history_limit:
                    self._recent_logs = self._recent_logs[-self._history_limit :]
            listeners = list(self._sync_listeners)
            subscribers = list(self._async_subscribers)

        for callback in listeners:
            try:
                callback(event)
            except Exception:
                logger.debug("Sync event listener failed", exc_info=True)

        for loop, queue in subscribers:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(_push_bounded, queue, serialized)
            except RuntimeError:
                pass


def _push_bounded(queue: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        pass
