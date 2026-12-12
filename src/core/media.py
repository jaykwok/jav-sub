"""FFmpeg/FFprobe discovery, cancellable media subprocesses, and 16 kHz WAV I/O."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.errors import AppError, JobCancelledError
from core.gpu import terminate_process_tree
from core.paths import WorkspacePaths, default_paths, no_window_kwargs as _no_window_kwargs, replace_atomically

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm", ".ts", ".m2ts", ".m4v", ".mpg", ".mpeg"}
)
SUBTITLE_EXTENSIONS: frozenset[str] = frozenset({".srt"})
INPUT_EXTENSIONS: frozenset[str] = VIDEO_EXTENSIONS | SUBTITLE_EXTENSIONS
_JAPANESE_LANG_TAGS: frozenset[str] = frozenset({"jpn", "ja", "jap", "japanese"})
_COMMENTARY_KEYWORDS: tuple[str, ...] = (
    "commentary",
    "audio description",
    "director",
    "副音声",
    "コメンタリー",
    "评论",
    "評論",
    "解说",
    "解說",
    "导评",
)
_JAPANESE_TITLE_KEYWORDS: tuple[str, ...] = ("日本語", "日语", "日語", "japanese", "jpn")


@dataclass(frozen=True)
class AudioStreamInfo:
    stream_index: int
    audio_ordinal: int
    language: str = ""
    title: str = ""
    codec_name: str = ""
    channels: int = 0
    is_default: bool = False
    is_comment: bool = False


@dataclass(frozen=True)
class MediaProbeInfo:
    duration_s: float
    audio_streams: tuple[AudioStreamInfo, ...] = ()
    selected_audio: AudioStreamInfo | None = None
_REGISTERED_DLL_DIRS: dict[str, Any] = {}
_DLL_LOCK = threading.Lock()


def _register_dll_dir_once(directory: Path) -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    resolved = str(directory.resolve())
    with _DLL_LOCK:
        if resolved in _REGISTERED_DLL_DIRS:
            return
        try:
            _REGISTERED_DLL_DIRS[resolved] = os.add_dll_directory(resolved)
        except OSError:
            pass


def find_media_tool(name: str, paths: WorkspacePaths | None = None) -> Path:
    ws = paths or default_paths()
    env_key = "JAV_SUB_FFMPEG_EXE" if "ffmpeg" in name.lower() else "JAV_SUB_FFPROBE_EXE"
    override = os.getenv(env_key, "").strip()
    exe_names = (f"{name}.exe", name) if os.name == "nt" else (name,)

    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    for exe_name in exe_names:
        candidates.append(ws.bin_dir / exe_name)
    found = shutil.which(name)
    if found:
        candidates.append(Path(found))

    for candidate in candidates:
        if candidate.is_file():
            resolved = candidate.resolve()
            _register_dll_dir_once(resolved.parent)
            return resolved

    raise AppError(
        "FFMPEG_MISSING",
        f"未找到 {name} 可执行文件，请确认程序目录 bin/ 完整或已将 FFmpeg 加入系统 PATH。",
    )


def run_cancellable_command(
    cmd: list[str],
    *,
    cancel_event: threading.Event | None = None,
    timeout_s: float | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("任务已取消")

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        **_no_window_kwargs(),
    )

    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain(stream: Any, sink: list[str]) -> None:
        if stream is None:
            return
        try:
            sink.append(stream.read())
        except Exception:
            pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()

    deadline = (
        time.monotonic() + float(timeout_s)
        if timeout_s is not None and timeout_s > 0
        else None
    )
    try:
        while proc.poll() is None:
            if cancel_event is not None and cancel_event.is_set():
                terminate_process_tree(proc, timeout_s=4.0)
                raise JobCancelledError("任务已取消")
            if deadline is not None and time.monotonic() >= deadline:
                terminate_process_tree(proc, timeout_s=4.0)
                raise AppError(
                    "MEDIA_TIMEOUT",
                    f"媒体处理命令执行超时（>{timeout_s:.0f}s）：{Path(cmd[0]).name}",
                )
            time.sleep(0.1)
    except BaseException:
        if proc.poll() is None:
            terminate_process_tree(proc, timeout_s=3.0)
        raise
    finally:
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)

    return subprocess.CompletedProcess(
        args=cmd,
        returncode=proc.returncode or 0,
        stdout="".join(out_chunks),
        stderr="".join(err_chunks),
    )


def compute_media_fingerprint(video_path: Path) -> str:
    """Fast content hash combining file byte length and head/tail 4 MiB samples."""
    sample_bytes = 4 * 1024 * 1024
    path = Path(video_path).resolve()
    size = path.stat().st_size
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(f"size:{size}\n".encode("ascii"))
    with path.open("rb") as handle:
        if size <= sample_bytes * 2:
            while chunk := handle.read(1024 * 1024):
                hasher.update(chunk)
        else:
            hasher.update(handle.read(sample_bytes))
            handle.seek(size - sample_bytes)
            hasher.update(handle.read(sample_bytes))
    return hasher.hexdigest()


def _is_commentary_stream(stream: AudioStreamInfo) -> bool:
    if stream.is_comment:
        return True
    title_l = stream.title.lower()
    return any(kw in title_l for kw in _COMMENTARY_KEYWORDS)


def _is_japanese_stream(stream: AudioStreamInfo) -> bool:
    lang = stream.language.strip().lower()
    if lang in _JAPANESE_LANG_TAGS or lang.startswith("ja-"):
        return True
    title_l = stream.title.lower()
    return any(kw in title_l for kw in _JAPANESE_TITLE_KEYWORDS)


def select_preferred_japanese_audio_stream(
    streams: list[AudioStreamInfo] | tuple[AudioStreamInfo, ...],
) -> AudioStreamInfo | None:
    """Pick the best Japanese non-commentary audio track when multiple tracks exist."""
    if not streams:
        return None
    if len(streams) == 1:
        return streams[0]

    ja_main = [s for s in streams if _is_japanese_stream(s) and not _is_commentary_stream(s)]
    if ja_main:
        ja_main.sort(key=lambda s: (0 if s.is_default else 1, s.audio_ordinal))
        return ja_main[0]

    defaults = [s for s in streams if s.is_default and not _is_commentary_stream(s)]
    if defaults:
        return defaults[0]

    non_comment = [s for s in streams if not _is_commentary_stream(s)]
    if non_comment:
        return non_comment[0]

    return streams[0]


def probe_media_info(
    video_path: Path,
    *,
    paths: WorkspacePaths | None = None,
    timeout_s: float = 60.0,
    cancel_event: threading.Event | None = None,
) -> MediaProbeInfo:
    """Probe media duration and audio stream metadata in a single ffprobe call."""
    ffprobe = find_media_tool("ffprobe", paths)
    res = run_cancellable_command(
        [
            str(ffprobe),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_entries",
            "format=duration:stream=index,codec_type,codec_name,channels:stream_disposition=default,comment:stream_tags=language,title",
            str(video_path),
        ],
        cancel_event=cancel_event,
        timeout_s=timeout_s,
    )
    if res.returncode != 0:
        detail = res.stderr.strip()[-240:]
        raise AppError("MEDIA_PROBE_FAILED", f"无法读取视频时长或文件已损坏：{detail}")
    try:
        payload = json.loads(res.stdout or "{}")
    except ValueError as exc:
        raise AppError("MEDIA_PROBE_FAILED", f"ffprobe 返回了无效的媒体元数据：{res.stdout[:120]!r}") from exc

    raw_dur = (payload.get("format") or {}).get("duration")
    try:
        duration = float(raw_dur)
    except (TypeError, ValueError) as exc:
        raise AppError("MEDIA_PROBE_FAILED", f"ffprobe 返回了无效的视频时长：{raw_dur!r}") from exc
    if duration <= 0.0:
        raise AppError("MEDIA_EMPTY", "视频时长为 0 秒，无法提取音轨。")

    streams: list[AudioStreamInfo] = []
    audio_ord = 0
    for st in payload.get("streams") or []:
        if not isinstance(st, dict) or st.get("codec_type") != "audio":
            continue
        tags = st.get("tags") if isinstance(st.get("tags"), dict) else {}
        disp = st.get("disposition") if isinstance(st.get("disposition"), dict) else {}
        lang = str(tags.get("language") or tags.get("LANGUAGE") or "").strip().lower()
        title = str(tags.get("title") or tags.get("TITLE") or "").strip()
        streams.append(
            AudioStreamInfo(
                stream_index=int(st.get("index") or 0),
                audio_ordinal=audio_ord,
                language=lang,
                title=title,
                codec_name=str(st.get("codec_name") or ""),
                channels=int(st.get("channels") or 0),
                is_default=bool(disp.get("default")),
                is_comment=bool(disp.get("comment")),
            )
        )
        audio_ord += 1

    stream_tuple = tuple(streams)
    selected = select_preferred_japanese_audio_stream(stream_tuple)
    return MediaProbeInfo(duration_s=duration, audio_streams=stream_tuple, selected_audio=selected)


def probe_media_duration(
    video_path: Path,
    *,
    paths: WorkspacePaths | None = None,
    timeout_s: float = 60.0,
    cancel_event: threading.Event | None = None,
) -> float:
    return probe_media_info(
        video_path,
        paths=paths,
        timeout_s=timeout_s,
        cancel_event=cancel_event,
    ).duration_s


def get_wav_duration(wav_path: Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    return float(frames) / float(rate) if rate > 0 else 0.0


def is_valid_16k_wav(wav_path: Path) -> bool:
    if not wav_path.is_file():
        return False
    try:
        with wave.open(str(wav_path), "rb") as wf:
            return (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == 16000
                and wf.getnframes() > 0
            )
    except (OSError, wave.Error):
        return False


def extract_audio_16k_wav(
    video_path: Path,
    output_wav: Path,
    *,
    paths: WorkspacePaths | None = None,
    dynaudnorm: bool = True,
    loudnorm: bool = False,
    audio_stream_ordinal: int | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """Extract 16 kHz mono PCM16 WAV via `.partial.wav` and publish atomically."""
    target = Path(output_wav).resolve()
    if is_valid_16k_wav(target):
        return target

    ffmpeg = find_media_tool("ffmpeg", paths)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.stem}.partial.wav")
    partial.unlink(missing_ok=True)

    filters: list[str] = ["aresample=async=1:first_pts=0"]
    if dynaudnorm:
        filters.append("dynaudnorm=f=150:g=15")
    elif loudnorm:
        filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")

    cmd = [
        str(ffmpeg),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(video_path),
    ]
    if audio_stream_ordinal is not None:
        cmd.extend(["-map", f"0:a:{int(audio_stream_ordinal)}"])
    cmd.extend(
        [
            "-vn",
            "-sn",
            "-dn",
            "-af",
            ",".join(filters),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(partial),
        ]
    )
    try:
        res = run_cancellable_command(cmd, cancel_event=cancel_event)
        if res.returncode != 0:
            detail = res.stderr.strip()[-280:]
            raise AppError("AUDIO_EXTRACT_FAILED", f"FFmpeg 提取音轨失败：{detail}")
        if not is_valid_16k_wav(partial):
            raise AppError("AUDIO_EXTRACT_FAILED", "提取出的音频为空或该视频不包含有效音轨。")
        replace_atomically(partial, target)
        return target
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def load_wav_16k_float32(
    wav_path: Path | str,
    *,
    start_frame: int | None = None,
    end_frame: int | None = None,
) -> np.ndarray:
    """Load a PCM WAV file (or frame slice) into a 1-D 16 kHz float32 array in [-1, 1]."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        nframes = wf.getnframes()
        if start_frame is not None or end_frame is not None:
            s = max(0, min(nframes, int(start_frame or 0)))
            e = nframes if end_frame is None else max(s, min(nframes, int(end_frame)))
            wf.setpos(s)
            raw = wf.readframes(e - s) if e > s else b""
        else:
            raw = wf.readframes(nframes)

    if not raw or channels <= 0 or rate <= 0:
        return np.zeros(0, dtype=np.float32)

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((b.shape[0], 4), dtype=np.uint8)
        padded[:, 1:4] = b
        arr = padded.view("<i4").reshape(-1).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")

    if channels > 1:
        frame_count = arr.size // channels
        arr = arr[: frame_count * channels].reshape(frame_count, channels).mean(axis=1, dtype=np.float32)

    if rate != 16000 and arr.size > 1:
        n_out = max(1, int(round(arr.size * 16000.0 / float(rate))))
        x_old = np.arange(arr.size, dtype=np.float64)
        x_new = np.linspace(0.0, float(arr.size - 1), n_out, dtype=np.float64)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    return np.ascontiguousarray(arr, dtype=np.float32)
