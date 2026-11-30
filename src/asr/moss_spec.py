"""MOSS-Transcribe-Diarize GGUF specification, text cleanup, and transcript parser."""

from __future__ import annotations

import math
import os
import re
import unicodedata
from typing import Any

DEFAULT_ASR_MODEL_REPO = "jaykwok/MOSS-Transcribe-Diarize-JA-NSFW-GGUF"
DEFAULT_ASR_MODEL_FILE = "MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
DEFAULT_ASR_MMPROJ_FILE = "mmproj-MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"
DEFAULT_ASR_MIN_PHYSICAL_VRAM_MB = 4096

DEFAULT_MOSS_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)

DEFAULT_MOSS_CHUNK_MAX_S = 180.0
DEFAULT_MOSS_CHUNK_MIN_S = 30.0
DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND = 22.0
DEFAULT_MOSS_MIN_TOKENS = 256
DEFAULT_MOSS_MAX_TOKENS_CAP = 16384
DEFAULT_MOSS_TRANSCRIPTION_TIMEOUT_S = 600.0
DEFAULT_MOSS_REPETITION_PENALTY = 1.10
DEFAULT_MOSS_RECENT_REPEAT_WINDOW = 160
DEFAULT_MOSS_RECENT_REPEAT_MIN_COUNT = 5
DEFAULT_MOSS_RECENT_REPEAT_PENALTY = 0.60

MOSS_TIMING_SOURCE = "moss_transcribe_diarize_ggml_v1"

_TIMESTAMP_PATTERN = r"\d+(?::\d{1,2}){0,2}(?:\.\d+)?"
# Restrict speaker tags strictly to MOSS speaker labels (S01, SPEAKER_01, SPK1, unk)
# so acoustic tags such as [1.80][laughter] or [0.00][music] are never misread as speakers.
_SPEAKER_ID_PATTERN = r"(?:S\d{1,3}|SPEAKER_?\d{1,3}|SPK_?\d{1,3}|unk)"
_SEGMENT_HEADER_RE = re.compile(
    rf"\[+\s*(?P<start>{_TIMESTAMP_PATTERN})\s*s?\s*\]+\s*"
    rf"\[+\s*(?P<speaker>{_SPEAKER_ID_PATTERN})\s*\]+",
    re.IGNORECASE,
)
_TRAILING_TIMESTAMPS_RE = re.compile(
    rf"(?:\s*\[+\s*{_TIMESTAMP_PATTERN}\s*s?\s*\]+)+\s*$"
)
_SINGLE_TIMESTAMP_RE = re.compile(
    rf"\[+\s*(?P<value>{_TIMESTAMP_PATTERN})\s*s?\s*\]+"
)
_ACOUSTIC_EVENT_TAG_RE = re.compile(
    r"\[+\s*(?:laughter|laugh|music|bgm|applause|cough|sigh|noise|breath|cry|gasp|silence|inaudible)\s*\]+",
    re.IGNORECASE,
)
_WS_RUN_RE = re.compile(r"[ \t\r\n]+")


def normalize_japanese_text(text: str) -> str:
    """Normalize ASR Japanese output without decomposing `…` or CJK brackets."""
    raw = str(text or "")
    if not raw:
        return ""
    raw = _ACOUSTIC_EVENT_TAG_RE.sub("", raw)
    out: list[str] = []
    for ch in raw:
        if ch in ("…", "（", "）", "「", "」", "『", "』", "〜", "～", "ー"):
            out.append(ch)
        else:
            out.append(unicodedata.normalize("NFKC", ch))
    cleaned = "".join(out)
    cleaned = cleaned.replace("...", "…").replace("..", "…")
    cleaned = _WS_RUN_RE.sub(" ", cleaned).strip()
    return cleaned


def build_moss_prompt(prompt_override: str = "", hotwords: str = "") -> str:
    base = prompt_override.strip() or os.getenv("ASR_MOSS_PROMPT", "").strip() or DEFAULT_MOSS_PROMPT
    hw = hotwords.strip() or os.getenv("ASR_MOSS_HOTWORDS", "").strip()
    if hw:
        return f"{base}热词提示：{hw}"
    return base


def compute_moss_max_new_tokens(
    duration_s: float,
    *,
    explicit_cap: int | None = None,
    tokens_per_second: float = DEFAULT_MOSS_DECODE_TOKENS_PER_SECOND,
) -> int:
    if explicit_cap is not None and explicit_cap > 0:
        return max(64, min(65536, int(explicit_cap)))
    env_cap = os.getenv("ASR_MAX_NEW_TOKENS", "").strip()
    if env_cap.isdigit():
        return max(64, min(65536, int(env_cap)))
    effective_dur = max(1.0, float(duration_s or 0.0))
    derived = int(math.ceil(effective_dur * max(2.0, float(tokens_per_second))))
    return max(DEFAULT_MOSS_MIN_TOKENS, min(DEFAULT_MOSS_MAX_TOKENS_CAP, derived))


def _parse_timestamp_seconds(raw: str) -> float | None:
    text = str(raw or "").strip()
    if not text:
        return None
    parts = text.split(":")
    try:
        if len(parts) == 1:
            value = float(parts[0])
        elif len(parts) == 2:
            value = int(parts[0]) * 60.0 + float(parts[1])
        elif len(parts) == 3:
            value = int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        else:
            return None
    except ValueError:
        return None
    if not math.isfinite(value) or value < 0.0:
        return None
    return value


def has_moss_segment_headers(raw_text: str) -> bool:
    return bool(_SEGMENT_HEADER_RE.search(str(raw_text or "")))


def parse_moss_transcript(
    raw_text: str,
    *,
    duration_s: float | None = None,
) -> list[dict[str, Any]]:
    """Parse MOSS `[start][S01]text[end]` output into clean segment dicts."""
    text = _ACOUSTIC_EVENT_TAG_RE.sub("", str(raw_text or ""))
    if not text.strip():
        return []

    matches = list(_SEGMENT_HEADER_RE.finditer(text))
    if not matches:
        return []

    max_duration = (
        float(duration_s)
        if duration_s is not None and math.isfinite(float(duration_s)) and float(duration_s) > 0.0
        else None
    )
    parsed_starts = [_parse_timestamp_seconds(m.group("start")) for m in matches]
    segments: list[dict[str, Any]] = []

    for index, match in enumerate(matches):
        start_s = parsed_starts[index]
        if start_s is None:
            continue
        speaker = str(match.group("speaker") or "").strip().upper()
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[body_start:body_end]

        end_s: float | None = None
        trailing = _TRAILING_TIMESTAMPS_RE.search(body)
        if trailing is not None:
            first_ts = _SINGLE_TIMESTAMP_RE.search(trailing.group(0))
            if first_ts is not None:
                end_s = _parse_timestamp_seconds(first_ts.group("value"))
            body = body[: trailing.start()]

        cleaned = normalize_japanese_text(body)
        if not cleaned:
            continue

        if end_s is None:
            next_start = parsed_starts[index + 1] if index + 1 < len(matches) else None
            if next_start is not None and next_start >= start_s:
                end_s = next_start
            elif max_duration is not None:
                end_s = max(start_s, max_duration)
            else:
                end_s = start_s + 1.0

        if max_duration is not None:
            start_s = min(max(0.0, start_s), max_duration)
            end_s = min(max(start_s, end_s), max_duration)
        else:
            start_s = max(0.0, start_s)
            end_s = max(start_s, end_s)

        segments.append(
            {
                "start": round(float(start_s), 4),
                "end": round(float(end_s), 4),
                "speaker": speaker,
                "text": cleaned,
            }
        )

    segments.sort(key=lambda item: (item["start"], item["end"]))
    return segments
