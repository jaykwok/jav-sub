"""Subtitle translation prompt contracts (API JSON v4.1 & local Hy-MT3 native v1), glossary rules, and output checks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from subtitles.zh_style import is_chinese_target

PROMPT_VERSION = "v4.1"
LOCAL_PROMPT_VERSION = "hymt3-native-v1"
LOCAL_BATCH_DELIMITER = "###"
LOCAL_SCENE_GAP_S = 15.0

AUTO_MALE_TERM_ROOTS: tuple[str, ...] = ("ちんぽ", "チンポ", "ちんちん", "チンチン")
AUTO_FEMALE_TERM_ROOTS: tuple[str, ...] = ("まんこ", "マンコ")

# Fullwidth Hiragana (excluding ・ U+30FB and ー U+30FC), Fullwidth Katakana, Halfwidth Katakana.
_KANA_CLASS = r"\u3041-\u3096\u309D-\u309F\u30A1-\u30FA\u30FD-\u30FF\uFF66-\uFF9F"
_KANA_RE = re.compile(f"[{_KANA_CLASS}]")
NO_KANA_PLAIN_GBNF = f"root ::= [^{_KANA_CLASS}]+"
_LOCAL_HEADER_PREFIX_RE = re.compile(
    r"^\s*(?:【(?:待翻译台词|待翻译文本|翻译结果|译文)】|翻译结果\s*[：:]|译文\s*[：:])\s*\n?",
    re.I,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
_LEADING_ROLE_LABEL_RE = re.compile(
    r"^\s*(?:男|女|男性|女性|男优|女优|スタッフ|撮影者|カメラマン|"
    r"S\d{1,3}|SPEAKER_?\d{1,3}|[A-Za-z][A-Za-z ._-]{0,16})\s*[：:]\s*",
    re.I,
)
_COMPARE_STRIP_RE = re.compile(r"[\s\W_—―…・。、！？!?,.\-「」『』（）()“”‘’]+")

_WRAP_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ('"', '"'),
    ("'", "'"),
    ("“", "”"),
    ("‘", "’"),
)

_FULL_TONE_DEFAULT = (
    "语域和情绪强度跟随原句：露骨、粗俗或亲昵的原文如实表达，不净化不说教；"
    "也不因为视频题材或场景自行加强语气、添加修饰或把普通对白色情化。"
)
_FULL_TONE_STYLED = (
    "在不歪曲原文核心含义的前提下，语气、口吻与表达风格遵循本次任务中的风格要求；"
    "日常普通对白保持自然通顺。"
)

_SYSTEM_PROMPT_FULL = (
    "你是专业日语字幕译者，目标语言是{target_lang}。\n"
    "优先级：原文含义完整准确 > 用户词汇表 > 原句语气与口吻 > 简洁和显示格式。\n"
    "保留否定、条件、程度、时间、数量以及谁对谁做什么；不为了缩短字幕省略关键信息。"
    "上下文只用于消歧与衔接，不补写原文没有的人物、动作、关系或确定性，不替 ASR 猜改原文。\n"
    "{tone_rule}\n"
    "你会收到聚焦上下文和本次 requested_ids。只输出 requested_ids 对应译文。\n"
    "要求：\n"
    "1. 使用自然口语。简洁以不丢信息为前提；16 字是排版的每行目标，不是每条译文的语义上限。"
    "标点、全半角与两行布局由后续排版统一，不要为满足格式删词。\n"
    "2. 保留疑问、请求、命令和陈述的区别；不要凭空补出日语省略的主语或宾语。\n"
    "3. 真实重复可以用自然中文表达其强调、催促或犹豫，不一律只保留一次；"
    "只在有依据判断为机器循环时概括，不增加原文没有的重复。\n"
    "4. 人名在读音有依据时按日语读音罗马音化，用 Title Case，只保留原文实际称呼的部分；"
    "没有读音依据时保留原名，不虚构姓名读音，不把普通名词认成人名。\n"
    "5. 相同日文短句在不同语境下可以有不同译法；已有译文是参考，不是必须照抄的词汇表。\n"
    "6. 字幕单元已按日语原文确定，逐条翻译；semantic_units 只用于理解相邻分句的完整语义。"
    "每个 requested id 返回一条，只表达本单元的原文，不把别条内容搬进来，不改时间轴。\n"
    "7. 带 cont_prev / cont_next 的条目是长句在原文阶段按分句切分后的相邻单元："
    "cont_prev 表示它接着上一条没说完的话，cont_next 表示这句话在下一条继续。"
    "这类片段按上下文译成能前后衔接的半句，各自都不要补成完整句子，也不要在片段结尾加收句的标点。\n"
    "8. 若某条以 `— ` 包含两行同时说话的对白，译文同样保留两行 `— ` 对白结构。\n"
    "9. 只输出合法 JSON，不要 Markdown、不要解释、不要额外字段；思考过程不要写进最终 content。"
    '最终 content 必须是完整 JSON 对象，形如 {{"translations":[{{"id":0,"text":"..."}}]}}，条数严格匹配本次任务，且不能为空。'
)


class FormatRetryError(RuntimeError):
    """Raised when an LLM reply is malformed JSON or violates requested IDs."""


@dataclass(frozen=True)
class GlossaryEntry:
    source: str
    target: str
    is_auto: bool = False


def normalize_style_text(raw: str) -> str:
    text = str(raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    return " ".join(lines)


def normalize_term_text(raw: str) -> str:
    return re.sub(r"\s+", " ", str(raw or "").replace("\r\n", "\n").replace("\r", "\n")).strip()


def parse_glossary(raw: str) -> list[GlossaryEntry]:
    text = str(raw or "").strip()
    if not text:
        return []
    # Support newline-separated pairs first; fall back to comma-separated pairs on single-line strings.
    chunks = text.splitlines() if "\n" in text else re.split(r"[,，;；]+", text)
    entries: list[GlossaryEntry] = []
    seen: set[str] = set()
    for chunk in chunks:
        item = chunk.strip()
        if not item or item.startswith("#"):
            continue
        sep_match = re.search(r"\s*(?:->|=>|=|→|:|：|-)\s*", item)
        if sep_match is None:
            continue
        src_group = item[: sep_match.start()].strip()
        dst = item[sep_match.end() :].strip()
        if not dst:
            continue
        for src in re.split(r"\s*[/／]\s*", src_group):
            src_clean = src.strip()
            if src_clean and src_clean not in seen:
                seen.add(src_clean)
                entries.append(GlossaryEntry(source=src_clean, target=dst, is_auto=False))
    return entries


def resolve_glossary_entries(
    custom_glossary: str,
    *,
    target_lang: str,
    term_male: str = "",
    term_female: str = "",
) -> list[GlossaryEntry]:
    """Combine explicit user glossary entries with optional Chinese default body-term roots.

    Explicit user entries always come first and override matching auto-expanded roots.
    """
    entries = parse_glossary(custom_glossary)
    if not is_chinese_target(target_lang):
        return entries

    seen = {e.source for e in entries}
    male = normalize_term_text(term_male)
    female = normalize_term_text(term_female)
    if male:
        for root in AUTO_MALE_TERM_ROOTS:
            if root not in seen:
                seen.add(root)
                entries.append(GlossaryEntry(source=root, target=male, is_auto=True))
    if female:
        for root in AUTO_FEMALE_TERM_ROOTS:
            if root not in seen:
                seen.add(root)
                entries.append(GlossaryEntry(source=root, target=female, is_auto=True))
    return entries


def format_glossary_entries(entries: list[GlossaryEntry]) -> str:
    return "\n".join(f"{e.source} -> {e.target}" for e in entries)


def normalize_glossary_text(raw: str) -> str:
    return format_glossary_entries(parse_glossary(raw))


def _build_default_terms_note(term_male: str, term_female: str) -> str:
    male = normalize_term_text(term_male)
    female = normalize_term_text(term_female)
    if male and female:
        return (
            f"\n原文明确提及男性或女性性器官、且词汇表没有另行指定时，中文默认用词分别为「{male}」「{female}」；"
            "只用于对应的原文含义，不据此补词。"
        )
    if male:
        return (
            f"\n原文明确提及男性性器官、且词汇表没有另行指定时，中文默认用词为「{male}」；"
            "只用于对应的原文含义，不据此补词。"
        )
    if female:
        return (
            f"\n原文明确提及女性性器官、且词汇表没有另行指定时，中文默认用词为「{female}」；"
            "只用于对应的原文含义，不据此补词。"
        )
    return ""


class SourceContext:
    """Provides windowed neighbour context and connected multi-clause semantic units."""

    def __init__(self, cues: list[dict[str, Any]]) -> None:
        self.cues = cues
        self._units_by_id: dict[int, dict[str, Any]] = {}
        i = 0
        n = len(cues)
        while i < n:
            if cues[i].get("continues_into_next"):
                start_i = i
                while i + 1 < n and cues[i].get("continues_into_next"):
                    i += 1
                ids = list(range(start_i, i + 1))
                unit = {
                    "ids": ids,
                    "ja": "".join(str(cues[k].get("text", "")).strip() for k in ids),
                }
                for k in ids:
                    self._units_by_id[k] = unit
            i += 1

    def serialize_all(self) -> str:
        items = []
        for idx, seg in enumerate(self.cues):
            entry: dict[str, Any] = {"id": idx, "ja": str(seg.get("text", "")).strip()}
            if seg.get("continues_from_previous"):
                entry["cont_prev"] = True
            if seg.get("continues_into_next"):
                entry["cont_next"] = True
            items.append(entry)
        return json.dumps(items, ensure_ascii=False, separators=(",", ":"))

    def focus(
        self,
        requested_ids: list[int],
        *,
        radius: int = 4,
        context_chars: int = 2400,
    ) -> dict[str, Any]:
        if not requested_ids:
            return {"items": [], "semantic_units": []}
        req_set = set(requested_ids)
        lo = max(0, min(requested_ids) - max(0, radius))
        hi = min(len(self.cues) - 1, max(requested_ids) + max(0, radius))

        items: list[dict[str, Any]] = []
        used_neighbor_chars = 0
        for idx in range(lo, hi + 1):
            seg = self.cues[idx]
            ja = str(seg.get("text", "")).strip()
            is_req = idx in req_set
            if not is_req:
                if used_neighbor_chars + len(ja) > context_chars:
                    continue
                used_neighbor_chars += len(ja)
            entry: dict[str, Any] = {
                "id": idx,
                "ja": ja,
                "role": "translate" if is_req else "context_only",
            }
            if seg.get("continues_from_previous"):
                entry["cont_prev"] = True
            if seg.get("continues_into_next"):
                entry["cont_next"] = True
            items.append(entry)

        seen_unit_starts: set[int] = set()
        units: list[dict[str, Any]] = []
        for idx in requested_ids:
            unit = self._units_by_id.get(idx)
            if unit is not None and unit["ids"][0] not in seen_unit_starts:
                seen_unit_starts.add(unit["ids"][0])
                units.append(unit)
        return {"items": items, "semantic_units": units}


def build_system_prompt(
    *,
    target_lang: str,
    glossary: str,
    style: str = "",
    term_male: str = "",
    term_female: str = "",
) -> str:
    eff_lang = (target_lang or "简体中文").strip() or "简体中文"
    has_style = bool(normalize_style_text(style))
    tone_rule = _FULL_TONE_STYLED if has_style else _FULL_TONE_DEFAULT
    prompt = _SYSTEM_PROMPT_FULL.format(target_lang=eff_lang, tone_rule=tone_rule)
    if is_chinese_target(eff_lang):
        prompt += _build_default_terms_note(term_male, term_female)
    resolved = resolve_glossary_entries(
        glossary,
        target_lang=eff_lang,
        term_male=term_male,
        term_female=term_female,
    )
    norm_glossary = format_glossary_entries(resolved)
    if norm_glossary:
        prompt += f"\n\n以下词汇表必须严格遵守，不得自行创造译名：\n{norm_glossary}"
    return prompt


def build_batch_messages(
    source_context: SourceContext,
    requested_ids: list[int],
    *,
    target_lang: str = "简体中文",
    glossary: str = "",
    style: str = "",
    term_male: str = "",
    term_female: str = "",
    full_prefix_json: str | None = None,
    focus_radius: int = 4,
    focus_context_chars: int = 2400,
    repair_hint: str = "",
) -> list[dict[str, str]]:
    eff_lang = (target_lang or "简体中文").strip() or "简体中文"
    norm_style = normalize_style_text(style)
    sys_prompt = build_system_prompt(
        target_lang=eff_lang,
        glossary=glossary,
        style=norm_style,
        term_male=term_male,
        term_female=term_female,
    )
    ids_json = json.dumps([int(i) for i in requested_ids], ensure_ascii=False)
    focus_data = source_context.focus(
        requested_ids,
        radius=focus_radius,
        context_chars=focus_context_chars,
    )
    focus_payload = (
        focus_data
        if focus_data["semantic_units"]
        else {"items": focus_data["items"]}
    )
    focus_block = (
        "【聚焦上下文：semantic_units 先整体理解，context_only 不输出】\n"
        + json.dumps(focus_payload, ensure_ascii=False, separators=(",", ":"))
    )
    task_lines = [
        "【本次任务】",
        f"requested_ids = {ids_json}",
        f"只翻译 requested_ids 中列出的字幕为{eff_lang}。",
    ]
    if norm_style:
        task_lines.append(
            f"注意翻译的风格符合【{norm_style}】，日常普通对白保持自然通顺。"
        )
    task_lines.extend(
        [
            f"必须只返回这些 id，恰好 {len(requested_ids)} 条，不要返回 context_only 或其他 id。",
            '每个 `text` 只能是翻译结果本身，输出 JSON：{"translations":[{"id":0,"text":"..."}]}',
        ]
    )
    if repair_hint:
        task_lines.append(f"【复译要求】{repair_hint}")

    if full_prefix_json is not None:
        user_content = "\n\n".join(
            [
                "【全片字幕 JSON】\n" + full_prefix_json,
                focus_block,
                "\n".join(task_lines),
            ]
        )
    else:
        user_content = "\n\n".join([focus_block, "\n".join(task_lines)])

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]


def build_bounded_schema(
    requested_ids: list[int],
) -> dict[str, Any]:
    """Build an OpenAI Structured Outputs (`strict: true`) compatible translation schema."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "translations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "id": {
                            "type": "integer",
                            "enum": [int(i) for i in requested_ids],
                        },
                        "text": {"type": "string"},
                    },
                    "required": ["id", "text"],
                },
            },
        },
        "required": ["translations"],
    }


def estimate_response_token_budget(
    cues: list[dict[str, Any]],
    requested_ids: list[int],
) -> int:
    src_chars = sum(
        len(str(cues[i].get("text", ""))) for i in requested_ids if 0 <= i < len(cues)
    )
    body_tokens = int(src_chars * 1.8) + 32 * len(requested_ids) + 64
    return max(256, body_tokens)


def map_hymt_target_lang(target_lang: str) -> tuple[str, bool]:
    """Map UI target language label to Hy-MT3 model-card name and template language flag."""
    raw = (target_lang or "").strip() or "简体中文"
    low = raw.lower()
    if any(t in raw for t in ("繁體", "繁体")) or any(
        t in low for t in ("traditional", "zh-tw", "zh-hk", "zh-tr")
    ):
        return ("繁体中文", True)
    if any(t in raw for t in ("中文", "简体")) or low in ("zh", "zh-cn", "zh-hans", "chinese"):
        return ("中文", True)
    if low in ("english", "en", "en-us", "en-gb") or raw == "英语":
        return ("English", False)
    return (raw, False)


def _filter_glossary_for_text(
    text: str,
    glossary_entries: list[GlossaryEntry],
) -> list[GlossaryEntry]:
    if not text or not glossary_entries:
        return []
    custom = [e for e in glossary_entries if not e.is_auto]
    auto = [e for e in glossary_entries if e.is_auto]
    matched: list[GlossaryEntry] = []
    masked = text
    for entry in sorted(custom, key=lambda e: len(e.source), reverse=True):
        if entry.source in masked:
            matched.append(entry)
            masked = masked.replace(entry.source, " ")
    for entry in auto:
        if entry.source in masked:
            matched.append(entry)
    return matched


def build_local_delimiter_messages(
    cues: list[dict[str, Any]],
    requested_ids: list[int],
    *,
    target_lang: str = "简体中文",
    glossary_entries: list[GlossaryEntry] = (),
    style: str = "",
    delimiter: str = LOCAL_BATCH_DELIMITER,
) -> list[dict[str, str]]:
    """Build single-user-turn Hy-MT3 official Delimiters prompt (no system role)."""
    official_lang, use_zh = map_hymt_target_lang(target_lang)
    norm_style = normalize_style_text(style)
    lines = [str(cues[i].get("text", "")).strip() for i in requested_ids]
    joined = f"\n{delimiter}\n".join(lines)
    matched = _filter_glossary_for_text("\n".join(lines), list(glossary_entries))
    has_dual = any("\n" in ln and ln.startswith(("—", "―", "-")) for ln in lines)

    parts: list[str] = []
    if use_zh:
        if matched:
            parts.append(
                "参考下面的翻译：\n"
                + "\n".join(f"{e.source} 翻译成 {e.target}" for e in matched)
            )
        instr_lines = [
            f"请将以下连续影视对白字幕准确翻译为自然{official_lang}口语。",
            f"你必须在译文中保留等量的分隔符 `{delimiter}`，绝对不可遗漏、合并或改变该符号，并注意分隔符的位置，只输出翻译结果，不要额外解释。",
        ]
        if norm_style:
            instr_lines.append(f"注意翻译的风格要严格符合【{norm_style}】。")
        if has_dual:
            instr_lines.append("含两行 `— ` 的双人同时对白请保持两行 `— ` 格式。")
        parts.append("\n".join(instr_lines) + "\n\n" + joined)
    else:
        if matched:
            parts.append(
                "Reference the following translations:\n"
                + "\n".join(f"{e.source} translates to {e.target}" for e in matched)
            )
        instr_lines = [
            f"Please accurately translate the following consecutive dialogue subtitles into natural {official_lang}.",
            f"You must retain the exact same number of delimiters `{delimiter}` in the translation. "
            "Strictly do not omit, merge, escape, or alter this symbol, and pay close attention to its placement. "
            "Only output the translated result without any additional explanation.",
        ]
        if norm_style:
            instr_lines.append(f"Note that the translation style must strictly conform to [{norm_style}].")
        if has_dual:
            instr_lines.append("Keep two-line `— ` simultaneous dialogue lines as two `— ` lines.")
        parts.append("\n".join(instr_lines) + "\n\n" + joined)

    return [{"role": "user", "content": "\n\n".join(parts)}]


def parse_local_delimiter_reply(
    raw_output: str,
    requested_ids: list[int],
    *,
    delimiter: str = LOCAL_BATCH_DELIMITER,
) -> dict[int, str]:
    cleaned = _THINK_BLOCK_RE.sub("", raw_output or "")
    close_idx = cleaned.lower().rfind("</think>")
    if close_idx != -1:
        cleaned = cleaned[close_idx + len("</think>") :]
    cleaned = cleaned.strip()
    if not cleaned:
        raise FormatRetryError("本地翻译返回了空内容")
    raw_parts = cleaned.split(delimiter)
    if len(raw_parts) != len(requested_ids):
        raise FormatRetryError(
            f"本地分隔符条数不匹配（期望 {len(requested_ids)}，实际 {len(raw_parts)}）"
        )
    out: dict[int, str] = {}
    for idx, part in zip(requested_ids, raw_parts):
        norm = normalize_translated_line(part)
        if norm is None:
            raise FormatRetryError(f"本地分隔符译文第 {idx} 条为空")
        out[int(idx)] = norm
    return out


def build_local_single_messages(
    cues: list[dict[str, Any]],
    cue_idx: int,
    *,
    target_lang: str = "简体中文",
    glossary_entries: list[GlossaryEntry] = (),
    style: str = "",
    repair_hint: str = "",
    include_context: bool = True,
    radius: int = 3,
    max_gap_s: float = LOCAL_SCENE_GAP_S,
) -> list[dict[str, str]]:
    """Build single-user-turn Hy-MT3 official Context + spoken-subtitle prompt for 1 cue."""
    official_lang, use_zh = map_hymt_target_lang(target_lang)
    norm_style = normalize_style_text(style)
    cue = cues[cue_idx]
    src = str(cue.get("text", "")).strip()

    prev_lines: list[str] = []
    next_lines: list[str] = []
    if include_context and radius > 0:
        has_times = "start" in cue and "end" in cue
        cur_start = float(cue.get("start", 0.0))
        prev_chars = 0
        for k in range(cue_idx - 1, max(-1, cue_idx - radius - 1), -1):
            other = cues[k]
            if has_times and "end" in other and (cur_start - float(other.get("end", 0.0))) > max_gap_s:
                break
            txt = str(other.get("text", "")).strip()
            if prev_chars + len(txt) > 240:
                break
            prev_lines.append(txt)
            prev_chars += len(txt)
            if has_times and "start" in other:
                cur_start = float(other.get("start", 0.0))
        prev_lines.reverse()

        cur_end = float(cue.get("end", 0.0))
        next_chars = 0
        for k in range(cue_idx + 1, min(len(cues), cue_idx + radius + 1)):
            other = cues[k]
            if has_times and "start" in other and (float(other.get("start", 0.0)) - cur_end) > max_gap_s:
                break
            txt = str(other.get("text", "")).strip()
            if next_chars + len(txt) > 240:
                break
            next_lines.append(txt)
            next_chars += len(txt)
            if has_times and "end" in other:
                cur_end = float(other.get("end", 0.0))

    matched = _filter_glossary_for_text(src, list(glossary_entries))
    has_dual = "\n" in src and src.startswith(("—", "―", "-"))
    is_cont = bool(cue.get("continues_from_previous") or cue.get("continues_into_next"))
    has_bg = bool(prev_lines or next_lines)

    parts: list[str] = []
    if use_zh:
        if has_bg:
            bg = ["【上下文对白】"]
            if prev_lines:
                bg.append("前文：\n" + "\n".join(prev_lines))
            if next_lines:
                bg.append("后文：\n" + "\n".join(next_lines))
            parts.append("\n".join(bg))
        if matched:
            parts.append(
                "参考下面的翻译：\n"
                + "\n".join(f"{e.source} 翻译成 {e.target}" for e in matched)
            )
        if has_bg:
            instr_lines = [
                f"请结合上下文对话场景，将下方【待翻译台词】翻译为自然的{official_lang}影视字幕口语。"
                "注意按说话人的语气和真实含义意译（不要脱离语境按词典直译单个词），"
                "只需要输出这一句的翻译结果，不要翻译上下文，不要额外解释。"
            ]
        else:
            instr_lines = [
                f"请将以下台词翻译为自然的{official_lang}影视字幕口语，只需要输出翻译后的结果，不要额外解释。"
            ]
        if norm_style:
            instr_lines.append(f"注意翻译的风格要严格符合【{norm_style}】。")
        if has_dual:
            instr_lines.append("保留原有的两行 `— ` 双人对白格式。")
        if is_cont:
            instr_lines.append("本条是长句切分后的片段，请按上下文只译出本片段对应的半句，不要补入相邻片段的内容。")
        if repair_hint:
            instr_lines.append(repair_hint)
        parts.append("\n".join(instr_lines))
        parts.append(f"【待翻译台词】\n{src}" if has_bg else src)
    else:
        if has_bg:
            bg = ["[Context Dialogue]"]
            if prev_lines:
                bg.append("Previous:\n" + "\n".join(prev_lines))
            if next_lines:
                bg.append("Next:\n" + "\n".join(next_lines))
            parts.append("\n".join(bg))
        if matched:
            parts.append(
                "Reference the following translations:\n"
                + "\n".join(f"{e.source} translates to {e.target}" for e in matched)
            )
        if has_bg:
            instr_lines = [
                f"Taking the dialogue context into consideration, translate [Target Line] into natural spoken {official_lang} subtitles. "
                "Translate idiomatically based on tone and intent rather than literally word-for-word. "
                "Output ONLY the translation of [Target Line] without translating the context or adding explanation."
            ]
        else:
            instr_lines = [
                f"Translate the following dialogue line into natural spoken {official_lang} subtitles. "
                "Output ONLY the translated result without any additional explanation."
            ]
        if norm_style:
            instr_lines.append(f"Note that the translation style must strictly conform to [{norm_style}].")
        if has_dual:
            instr_lines.append("Keep the two-line `— ` simultaneous dialogue format.")
        if is_cont:
            instr_lines.append("This line is a split clause fragment; translate only this clause without pulling in adjacent lines.")
        if repair_hint:
            instr_lines.append(repair_hint)
        parts.append("\n".join(instr_lines))
        parts.append(f"[Target Line]\n{src}" if has_bg else src)

    return [{"role": "user", "content": "\n\n".join(parts)}]


def parse_local_single_reply(raw_output: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", raw_output or "")
    close_idx = cleaned.lower().rfind("</think>")
    if close_idx != -1:
        cleaned = cleaned[close_idx + len("</think>") :]
    cleaned = _LOCAL_HEADER_PREFIX_RE.sub("", cleaned.strip())
    norm = normalize_translated_line(cleaned)
    if norm is None:
        raise FormatRetryError("本地单句翻译返回了空内容")
    return norm


def estimate_local_delimiter_budget(
    cues: list[dict[str, Any]],
    requested_ids: list[int],
) -> int:
    src_chars = sum(
        len(str(cues[i].get("text", ""))) for i in requested_ids if 0 <= i < len(cues)
    )
    return max(256, int(src_chars * 2.4) + 16 * len(requested_ids) + 64)


def estimate_local_single_budget(ja_text: str) -> int:
    return max(64, int(len(str(ja_text or "")) * 3.0) + 48)


def _strip_outer_quotes(text: str) -> str:
    cleaned = text
    while len(cleaned) >= 2:
        matched = False
        for left, right in _WRAP_QUOTE_PAIRS:
            if cleaned.startswith(left) and cleaned.endswith(right):
                inner = cleaned[len(left) : len(cleaned) - len(right)].strip()
                if left not in inner and right not in inner:
                    cleaned = inner
                    matched = True
                    break
        if not matched:
            break
    return cleaned


def normalize_translated_line(raw: Any) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"^(?:Translation|Original)>\s*", "", cleaned, flags=re.I)
    cleaned = _strip_outer_quotes(cleaned)
    lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    if not lines:
        return None
    if len(lines) == 2 and all(ln.startswith(("—", "―", "-")) for ln in lines):
        return "\n".join(lines)
    joined = re.sub(r"[ \t]+", " ", " ".join(lines)).strip()
    joined = _LEADING_ROLE_LABEL_RE.sub("", joined, count=1).strip()
    return joined or None


def parse_translation_json(
    raw_output: str,
    requested_ids: list[int],
) -> dict[int, str]:
    cleaned = _THINK_BLOCK_RE.sub("", raw_output or "")
    close_idx = cleaned.lower().rfind("</think>")
    if close_idx != -1:
        cleaned = cleaned[close_idx + len("</think>") :]
    cleaned = cleaned.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    if not cleaned:
        raise FormatRetryError("翻译模型返回了空内容")

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise FormatRetryError(f"翻译模型返回的内容不是合法 JSON：{exc.msg}") from exc

    if not isinstance(parsed, dict) or not isinstance(parsed.get("translations"), list):
        raise FormatRetryError('翻译模型 JSON 缺少 {"translations": [...]} 结构')

    expected_set = {int(i) for i in requested_ids}
    out: dict[int, str] = {}
    for item in parsed["translations"]:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("id")
        if isinstance(raw_id, bool):
            idx = None
        elif isinstance(raw_id, int):
            idx = raw_id
        elif isinstance(raw_id, str) and raw_id.isdigit():
            idx = int(raw_id)
        else:
            idx = None
        if idx is None or idx not in expected_set:
            raise FormatRetryError(f"翻译模型返回了越界或未知的字幕 ID：{raw_id!r}")
        if idx in out:
            raise FormatRetryError(f"翻译模型返回了重复的字幕 ID：{idx}")
        norm = normalize_translated_line(item.get("text"))
        if norm is not None:
            out[idx] = norm
    return out


def is_source_echo(ja_text: str, tr_text: str) -> bool:
    src = _COMPARE_STRIP_RE.sub("", str(ja_text or ""))
    dst = _COMPARE_STRIP_RE.sub("", str(tr_text or ""))
    if not src or not dst:
        return False
    if src == dst and len(src) >= 2:
        # Pure shared kanji nouns (e.g. 先生 / 部長 / 大丈夫? No, 大丈夫 differs inzh)
        # If source contains any kana, identical output is definitely an untranslated echo.
        if _KANA_RE.search(src) or len(src) >= 5:
            return True
    return False


def has_residual_kana(tr_text: str, *, target_lang: str) -> bool:
    if not tr_text:
        return False
    # Target languages other than Japanese should not retain kana characters.
    if "日本" in target_lang or target_lang.lower().startswith("ja"):
        return False
    return bool(_KANA_RE.search(tr_text))


def check_cue_issues(
    ja_text: str,
    tr_text: str | None,
    *,
    target_lang: str,
    glossary_entries: list[GlossaryEntry],
) -> list[str]:
    if tr_text is None or not tr_text.strip():
        return ["empty"]
    issues: list[str] = []
    if is_source_echo(ja_text, tr_text):
        issues.append("echo")
    if has_residual_kana(tr_text, target_lang=target_lang):
        issues.append("kana")
    custom_entries = [e for e in glossary_entries if not e.is_auto]
    auto_entries = [e for e in glossary_entries if e.is_auto]
    missing_glossary = False
    for entry in custom_entries:
        if entry.source in ja_text and entry.target not in tr_text:
            missing_glossary = True
            break
    if not missing_glossary and auto_entries:
        # Mask spans covered by explicit user entries so longer overrides
        # (e.g. `おちんちん -> X`) never collide with shorter auto roots (`ちんちん`).
        masked_ja = ja_text
        for entry in sorted(custom_entries, key=lambda e: len(e.source), reverse=True):
            if entry.source in masked_ja:
                masked_ja = masked_ja.replace(entry.source, " ")
        for entry in auto_entries:
            if entry.source in masked_ja and entry.target not in tr_text:
                missing_glossary = True
                break
    if missing_glossary:
        issues.append("glossary")
    return issues
