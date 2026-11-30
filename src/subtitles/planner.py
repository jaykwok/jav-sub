"""Segment-level Japanese sentence/clause cue planner and timeline normalizer."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

_BRACKET_PAIRS: dict[str, str] = {
    "「": "」",
    "『": "』",
    "（": "）",
    "(": ")",
    "【": "】",
    "“": "”",
}
_CLOSERS = frozenset(_BRACKET_PAIRS.values())
_SENTENCE_END_CHARS = frozenset("。！？!?")
_TRAILING_PARTICLES = frozenset("。！？!?…〜～ー」』）)”")

_CLAUSE_CONNECTIVE_RE = re.compile(
    r"(?:けれども|けれど|だけど|けど|から|ので|のに|たら|なら|ても|でも|し、|て、|で、|が、|、|[ 　]+)"
)
_DECORATION_ONLY_RE = re.compile(r"^[\s\W_♪♫♬♩〜～ー…・。、！？!?,.\-—―()（）「」『』]+$")

MIN_CUE_GAP_S = 0.083  # 2 frames at 24 fps


def is_decoration_only(text: str) -> bool:
    cleaned = str(text or "").strip()
    if not cleaned:
        return True
    if _DECORATION_ONLY_RE.match(cleaned):
        return True
    return not any(
        unicodedata.category(ch)[0] in ("L", "N")
        for ch in cleaned
    )


def _char_timing_weight(ch: str) -> float:
    if ch in "。！？!?":
        return 2.6
    if ch in "、，":
        return 1.6
    if ch == "…":
        return 1.5
    if ch.isspace():
        return 0.4
    if ch.isascii():
        return 0.6
    return 1.0


def _bracket_depths(text: str) -> list[int]:
    """Return bracket nesting depth BEFORE each index `i` (`0..len(text)`)."""
    stack: list[str] = []
    depths = [0] * (len(text) + 1)
    for idx, ch in enumerate(text):
        depths[idx] = len(stack)
        if ch in _BRACKET_PAIRS:
            stack.append(_BRACKET_PAIRS[ch])
        elif ch in _CLOSERS:
            if stack and stack[-1] == ch:
                stack.pop()
            elif ch in stack:
                while stack and stack[-1] != ch:
                    stack.pop()
                if stack:
                    stack.pop()
    depths[len(text)] = len(stack)
    return depths


def split_japanese_sentences(text: str) -> list[str]:
    """Split a turn into complete sentences at top-level `。！？` boundaries."""
    src = str(text or "").strip()
    if not src:
        return []
    depths = _bracket_depths(src)
    cuts: list[int] = [0]
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in _SENTENCE_END_CHARS and depths[i + 1] == 0:
            j = i + 1
            while j < n and src[j] in _TRAILING_PARTICLES:
                j += 1
            if 0 < j < n:
                cuts.append(j)
            i = j
            continue
        i += 1
    cuts.append(n)
    out = [src[cuts[k] : cuts[k + 1]].strip() for k in range(len(cuts) - 1)]
    return [part for part in out if part and not is_decoration_only(part)]


def _clause_cut_candidates(text: str) -> list[int]:
    depths = _bracket_depths(text)
    candidates: set[int] = set()
    for match in _CLAUSE_CONNECTIVE_RE.finditer(text):
        end = match.end()
        if 4 <= end <= len(text) - 4 and depths[end] == 0:
            candidates.add(end)
    return sorted(candidates)


def split_long_japanese_sentence(
    text: str,
    duration_s: float,
    *,
    max_chars: int = 32,
    max_duration_s: float = 7.0,
) -> list[str]:
    """Split an overlong single sentence at safe Japanese clause boundaries."""
    src = text.strip()
    if len(src) <= max_chars and duration_s <= max_duration_s:
        return [src]

    char_chunks = max(1, (len(src) + max_chars - 1) // max_chars)
    dur_chunks = max(1, int(duration_s // max_duration_s) + (1 if duration_s > max_duration_s else 0))
    target_parts = max(char_chunks, dur_chunks)
    if target_parts <= 1:
        return [src]

    cands = _clause_cut_candidates(src)
    if not cands:
        return [src]

    # Greedily pick balanced clause cuts closest to ideal equal-length milestones.
    ideal_step = len(src) / float(target_parts)
    chosen: list[int] = []
    last_cut = 0
    for k in range(1, target_parts):
        goal = ideal_step * k
        valid = [c for c in cands if c >= last_cut + 5 and len(src) - c >= 5]
        if not valid:
            break
        best = min(valid, key=lambda c: abs(c - goal))
        if best - last_cut > max_chars * 1.6:
            earlier = [c for c in valid if c - last_cut <= max_chars * 1.25]
            if earlier:
                best = earlier[-1]
        chosen.append(best)
        last_cut = best

    if not chosen:
        return [src]

    points = [0, *chosen, len(src)]
    return [src[points[i] : points[i + 1]].strip() for i in range(len(points) - 1) if src[points[i] : points[i + 1]].strip()]


def _allocate_proportional_spans(
    parts: list[str],
    start_s: float,
    end_s: float,
) -> list[tuple[float, float]]:
    if not parts:
        return []
    if len(parts) == 1:
        return [(start_s, end_s)]
    total_dur = max(0.05 * len(parts), end_s - start_s)
    weights = [max(1.0, sum(_char_timing_weight(ch) for ch in p)) for p in parts]
    weight_sum = sum(weights)
    spans: list[tuple[float, float]] = []
    cursor = start_s
    for idx, w in enumerate(weights):
        if idx == len(parts) - 1:
            nxt = max(cursor + 0.05, end_s)
        else:
            nxt = cursor + total_dur * (w / weight_sum)
        spans.append((round(cursor, 4), round(nxt, 4)))
        cursor = nxt
    return spans


def _merge_simultaneous_speakers(raw_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Combine simultaneous dual-speaker turns (`curr.start ~= prev.start`) into 2-line dialogue cues."""
    if not raw_segments:
        return []
    merged: list[dict[str, Any]] = []
    i = 0
    n = len(raw_segments)
    while i < n:
        curr = dict(raw_segments[i])
        if i + 1 < n:
            nxt = raw_segments[i + 1]
            c_spk = str(curr.get("speaker") or "")
            n_spk = str(nxt.get("speaker") or "")
            same_onset = abs(float(nxt["start"]) - float(curr["start"])) <= 0.15
            overlaps = float(curr["end"]) > float(nxt["start"]) + 0.25
            if same_onset and overlaps and c_spk and n_spk and c_spk != n_spk:
                c_txt = str(curr["text"]).strip()
                n_txt = str(nxt["text"]).strip()
                if len(c_txt) <= 26 and len(n_txt) <= 26:
                    merged.append(
                        {
                            "start": min(float(curr["start"]), float(nxt["start"])),
                            "end": max(float(curr["end"]), float(nxt["end"])),
                            "speaker": f"{c_spk}+{n_spk}",
                            "text": f"— {c_txt}\n— {n_txt}",
                            "dual_speaker": True,
                        }
                    )
                    i += 2
                    continue
        merged.append(curr)
        i += 1
    return merged


def plan_source_cues(
    asr_segments: list[dict[str, Any]],
    *,
    max_source_chars: int = 32,
    max_display_s: float = 7.0,
    min_duration_s: float = 0.6,
    linger_s: float = 0.35,
) -> list[dict[str, Any]]:
    """Convert raw MOSS segments into clean, non-overlapping pre-translation subtitle cues."""
    filtered = [
        {
            "start": max(0.0, float(seg.get("start", 0.0))),
            "end": max(float(seg.get("start", 0.0)), float(seg.get("end", 0.0))),
            "speaker": str(seg.get("speaker") or "").strip(),
            "text": str(seg.get("text") or "").strip(),
        }
        for seg in asr_segments
        if not is_decoration_only(str(seg.get("text") or ""))
    ]
    if not filtered:
        return []

    filtered.sort(key=lambda item: (item["start"], item["end"]))
    co_merged = _merge_simultaneous_speakers(filtered)

    planned: list[dict[str, Any]] = []
    for seg in co_merged:
        if seg.get("dual_speaker"):
            planned.append(
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "speaker": seg["speaker"],
                    "text": seg["text"],
                    "continues_from_previous": False,
                    "continues_into_next": False,
                }
            )
            continue

        sentences = split_japanese_sentences(seg["text"])
        if not sentences:
            continue
        sent_spans = _allocate_proportional_spans(sentences, seg["start"], seg["end"])

        for sent, (s_start, s_end) in zip(sentences, sent_spans):
            clauses = split_long_japanese_sentence(
                sent,
                max(0.0, s_end - s_start),
                max_chars=max_source_chars,
                max_duration_s=max_display_s,
            )
            clause_spans = _allocate_proportional_spans(clauses, s_start, s_end)
            for c_idx, (clause, (c_start, c_end)) in enumerate(zip(clauses, clause_spans)):
                if is_decoration_only(clause):
                    continue
                planned.append(
                    {
                        "start": c_start,
                        "end": c_end,
                        "speaker": seg["speaker"],
                        "text": clause,
                        "continues_from_previous": c_idx > 0,
                        "continues_into_next": c_idx < len(clauses) - 1,
                    }
                )

    if not planned:
        return []

    # Normalize overlaps, apply reading linger, and assign sequential global IDs.
    n_cues = len(planned)
    for idx, cue in enumerate(planned):
        start = float(cue["start"])
        end = max(start + 0.12, float(cue["end"]))
        desired_end = max(end + max(0.0, linger_s), start + max(0.15, min_duration_s))

        if idx + 1 < n_cues:
            next_start = float(planned[idx + 1]["start"])
            if next_start <= start + 0.12:
                # Partition tight/equal onset fairly instead of creating a 50ms flash cue.
                next_end = max(next_start + 0.24, float(planned[idx + 1]["end"]))
                mid = round((start + next_end) * 0.5, 4)
                end = max(start + 0.12, mid - MIN_CUE_GAP_S * 0.5)
                planned[idx + 1]["start"] = round(end + MIN_CUE_GAP_S, 4)
            else:
                ceiling = max(start + 0.12, next_start - MIN_CUE_GAP_S)
                end = min(desired_end, ceiling)
        else:
            end = desired_end

        cue["id"] = idx
        cue["start"] = round(start, 3)
        cue["end"] = round(max(start + 0.12, end), 3)

    return planned
