"""SRT serializer and bilingual JSON sidecar builder."""

from __future__ import annotations

from typing import Any

from core.paths import Path, write_json_atomic, write_text_atomic
from subtitles.ja_style import format_ja_cue
from subtitles.zh_style import format_target_cue


def format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt_and_bilingual_records(
    cues: list[dict[str, Any]],
    translations: list[str] | None,
    *,
    mode: str = "zh",
    target_lang: str = "简体中文",
) -> tuple[str, list[dict[str, Any]]]:
    """Render SRT text and structured cue records for `zh` / `bilingual` / `ja_only`."""
    blocks: list[str] = []
    records: list[dict[str, Any]] = []
    srt_idx = 0

    for idx, cue in enumerate(cues):
        ja_raw = str(cue.get("text") or "").strip()
        tr_raw = (
            str(translations[idx] or "").strip()
            if translations is not None and idx < len(translations)
            else ""
        )
        ja_styled = format_ja_cue(ja_raw)
        tr_styled = format_target_cue(tr_raw, target_lang=target_lang) if mode != "ja_only" else ""

        if mode == "ja_only":
            display_text = ja_styled
        elif mode == "bilingual":
            if ja_styled and tr_styled:
                display_text = f"{ja_styled}\n{tr_styled}"
            else:
                display_text = tr_styled or ja_styled
        else:
            display_text = tr_styled

        records.append(
            {
                "id": idx,
                "start": cue["start"],
                "end": cue["end"],
                "speaker": cue.get("speaker", ""),
                "ja": ja_raw,
                "translation": tr_raw,
                "exported": bool(display_text.strip()),
            }
        )
        if not display_text.strip():
            continue

        srt_idx += 1
        ts_start = format_srt_timestamp(float(cue["start"]))
        ts_end = format_srt_timestamp(max(float(cue["start"]) + 0.05, float(cue["end"])))
        blocks.append(f"{srt_idx}\n{ts_start} --> {ts_end}\n{display_text}")

    srt_content = ("\n\n".join(blocks) + "\n") if blocks else ""
    return (srt_content, records)


def write_srt_file(path: Path, srt_content: str) -> None:
    write_text_atomic(path, srt_content, encoding="utf-8")


def write_bilingual_sidecar(
    path: Path,
    records: list[dict[str, Any]],
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    write_json_atomic(
        path,
        {
            "schema": "bilingual_subtitles_v2",
            "metadata": metadata or {},
            "cues": records,
        },
    )
