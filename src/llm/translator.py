"""Subtitle translator supporting local Hy-MT3 native protocol and OpenAI-compatible JSON batches."""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import threading
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

from core.errors import AppError, JobCancelledError
from core.gpu import GpuCoordinator
from core.hub import check_gguf_ready
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot
from llm.cache import FilmTranslationCache, build_film_cache_key
from llm.local_server import LlamaServerManager
from llm.prompt import (
    LOCAL_BATCH_DELIMITER,
    LOCAL_SCENE_GAP_S,
    NO_KANA_PLAIN_GBNF,
    FormatRetryError,
    GlossaryEntry,
    SourceContext,
    build_batch_messages,
    build_bounded_schema,
    build_local_delimiter_messages,
    build_local_single_messages,
    check_cue_issues,
    estimate_local_delimiter_budget,
    estimate_local_single_budget,
    estimate_response_token_budget,
    is_source_echo,
    map_hymt_target_lang,
    parse_local_delimiter_reply,
    parse_local_single_reply,
    parse_translation_json,
    resolve_glossary_entries,
)
from subtitles.zh_style import is_chinese_target
from llm.transport import (
    MaxTokensCeilingStore,
    ResponseTruncatedError,
    call_llamacpp_chat,
    call_openai_chat,
)

logger = logging.getLogger(__name__)


def _cache_model_identity(
    paths: WorkspacePaths,
    backend: str,
    snapshot: ConfigSnapshot,
    *,
    resolved_model_path: Path | None = None,
) -> str:
    if backend == "llamacpp":
        repo = str(snapshot.get("LLAMACPP_MODEL_REPO"))
        model_file = str(snapshot.get("LLAMACPP_MODEL_FILE"))
        explicit = snapshot.raw("LLAMACPP_GGUF_PATH").strip()
        target = resolved_model_path
        if target is None:
            ready, found = check_gguf_ready(paths, repo, (model_file,), (explicit,))
            if ready and found:
                target = found[0]
        if target is not None:
            try:
                resolved = target.resolve()
                st = resolved.stat()
                with resolved.open("rb") as fh:
                    head_sig = hashlib.sha256(fh.read(65536)).hexdigest()[:16]
                return f"local:{resolved}:{st.st_size}:{st.st_mtime_ns}:{head_sig}"
            except OSError:
                return f"local:{target}"
        return f"local:{explicit}" if explicit else f"{repo}/{model_file}"
    base_url = snapshot.raw("OPENAI_COMPATIBILITY_BASE_URL").strip()
    parsed = urlsplit(base_url)
    host = (parsed.hostname or "").lower()
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    endpoint = f"{parsed.scheme.lower()}://{host}{parsed.path.rstrip('/')}" if host else ""
    model_name = str(snapshot.get("LLM_MODEL_NAME"))
    return f"{endpoint}|{model_name}" if endpoint else model_name


def plan_translation_batches(
    cues: list[dict[str, Any]],
    pending_ids: list[int],
    *,
    max_items: int,
    max_source_chars: int,
    max_gap_s: float | None = None,
) -> list[list[int]]:
    if not pending_ids:
        return []
    batches: list[list[int]] = []
    curr: list[int] = []
    curr_chars = 0

    for idx in pending_ids:
        ja_len = len(str(cues[idx].get("text", "")))
        must_keep_connected = (
            bool(curr)
            and curr[-1] == idx - 1
            and bool(cues[idx].get("continues_from_previous"))
            and len(curr) < max_items + 4
        )
        scene_break = False
        if curr and not must_keep_connected and max_gap_s is not None and max_gap_s > 0:
            prev_cue = cues[curr[-1]]
            curr_cue = cues[idx]
            if "end" in prev_cue and "start" in curr_cue:
                try:
                    gap = float(curr_cue["start"]) - float(prev_cue["end"])
                    if gap > max_gap_s:
                        scene_break = True
                except (TypeError, ValueError):
                    pass
        if curr and not must_keep_connected and (
            scene_break or len(curr) >= max_items or (curr_chars + ja_len > max_source_chars)
        ):
            batches.append(curr)
            curr = []
            curr_chars = 0
        curr.append(idx)
        curr_chars += ja_len

    if curr:
        batches.append(curr)
    return batches


class SubtitleTranslator:
    """Translates planned Japanese cues via local `llama-server` or OpenAI-compatible `/chat/completions`."""

    def __init__(
        self,
        paths: WorkspacePaths,
        gpu: GpuCoordinator,
        local_server: LlamaServerManager | None = None,
    ) -> None:
        self.paths = paths
        self.gpu = gpu
        self.local_server = local_server or LlamaServerManager(paths, gpu)
        self.ceiling_store = MaxTokensCeilingStore(
            paths.llm_cache_dir / "max_tokens.json"
        )

    def translate_cues(
        self,
        cues: list[dict[str, Any]],
        snapshot: ConfigSnapshot,
        *,
        max_workers_override: int | None = None,
        cancel_event: threading.Event | None = None,
        on_stage: Callable[[str, int, int], None] | None = None,
    ) -> list[str]:
        total = len(cues)
        if total == 0:
            return []

        backend = snapshot.translation_backend
        target_lang = snapshot.target_lang
        style_raw = snapshot.translation_style
        term_male_raw = snapshot.term_male
        term_female_raw = snapshot.term_female
        glossary_raw = snapshot.glossary
        glossary_entries = resolve_glossary_entries(
            glossary_raw,
            target_lang=target_lang,
            term_male=term_male_raw,
            term_female=term_female_raw,
        )

        def _open_cache(mid: str) -> tuple[FilmTranslationCache, dict[int, str], list[int]]:
            fkey = build_film_cache_key(
                cues,
                backend=backend,
                model_id=mid,
                target_lang=target_lang,
                glossary=glossary_raw,
                style=style_raw,
                term_male=term_male_raw,
                term_female=term_female_raw,
            )
            store = FilmTranslationCache(self.paths.llm_cache_dir, fkey)
            cached = store.get_all()
            pending = [
                i
                for i in range(total)
                if check_cue_issues(
                    str(cues[i].get("text", "")),
                    cached.get(i),
                    target_lang=target_lang,
                    glossary_entries=glossary_entries,
                )
            ]
            return (store, cached, pending)

        model_id = _cache_model_identity(self.paths, backend, snapshot)
        cache, translations, pending_ids = _open_cache(model_id)
        if not pending_ids:
            if on_stage is not None:
                on_stage("translating", total, total)
            return [translations.get(i, "") for i in range(total)]

        if backend == "llamacpp":
            with self.gpu.lease(
                "llm",
                cancel_event=cancel_event,
                timeout_s=float(snapshot.get("LOCAL_BACKEND_WAIT_TIMEOUT_S", 600.0)),
            ):
                try:
                    endpoint = self.local_server.ensure_running(
                        snapshot, cancel_event=cancel_event
                    )
                    actual_model_id = _cache_model_identity(
                        self.paths, backend, snapshot, resolved_model_path=endpoint.model_path
                    )
                    if actual_model_id != model_id:
                        cache, translations, pending_ids = _open_cache(actual_model_id)
                    if not pending_ids:
                        if on_stage is not None:
                            on_stage("translating", total, total)
                        return [translations.get(i, "") for i in range(total)]
                    self._execute_local_native_translation_and_repair(
                        cues=cues,
                        pending_ids=pending_ids,
                        translations=translations,
                        cache=cache,
                        snapshot=snapshot,
                        glossary_entries=glossary_entries,
                        local_base_url=endpoint.base_url,
                        workers=max(1, endpoint.plan.parallel),
                        batch_size=int(snapshot.get("LLAMACPP_TRANSLATION_BATCH_SIZE", 12)),
                        max_source_chars=int(snapshot.get("LLAMACPP_BATCH_MAX_SOURCE_CHARS", 1200)),
                        ctx_per_slot=endpoint.plan.ctx_per_slot,
                        cancel_event=cancel_event,
                        on_stage=on_stage,
                    )
                finally:
                    self.local_server.shutdown()
        else:
            source_ctx = SourceContext(cues)
            cfg_workers = int(
                max_workers_override
                if max_workers_override is not None
                else snapshot.get("TRANSLATION_MAX_WORKERS", 4)
            )
            self._execute_api_translation_and_repair(
                cues=cues,
                source_ctx=source_ctx,
                pending_ids=pending_ids,
                translations=translations,
                cache=cache,
                snapshot=snapshot,
                glossary_entries=glossary_entries,
                workers=max(1, min(64, cfg_workers)),
                batch_size=int(snapshot.get("TRANSLATION_BATCH_SIZE", 200)),
                max_source_chars=int(snapshot.get("TRANSLATION_BATCH_MAX_SOURCE_CHARS", 6000)),
                focus_radius=6,
                focus_context_chars=4000,
                cancel_event=cancel_event,
                on_stage=on_stage,
            )

        return [translations.get(i, "") for i in range(total)]

    def _execute_api_translation_and_repair(
        self,
        *,
        cues: list[dict[str, Any]],
        source_ctx: SourceContext,
        pending_ids: list[int],
        translations: dict[int, str],
        cache: FilmTranslationCache,
        snapshot: ConfigSnapshot,
        glossary_entries: list[GlossaryEntry],
        workers: int,
        batch_size: int,
        max_source_chars: int,
        focus_radius: int,
        focus_context_chars: int,
        cancel_event: threading.Event | None,
        on_stage: Callable[[str, int, int], None] | None,
    ) -> None:
        total = len(cues)
        target_lang = snapshot.target_lang
        style_raw = snapshot.translation_style
        term_male_raw = snapshot.term_male
        term_female_raw = snapshot.term_female
        glossary_raw = snapshot.glossary
        full_prefix = None if len(cues) > 1800 else source_ctx.serialize_all()

        batches = plan_translation_batches(
            cues,
            pending_ids,
            max_items=batch_size,
            max_source_chars=max_source_chars,
        )
        state_lock = threading.Lock()
        done_cues = total - len(pending_ids)
        if on_stage is not None:
            on_stage("translating", done_cues, total)

        def _translate_span(
            ids: list[int],
            *,
            repair_hint: str = "",
            radius: int = focus_radius,
            ctx_chars: int = focus_context_chars,
        ) -> dict[int, str]:
            """Iteratively translate `ids`, bisecting format/truncation failures on strict progress."""
            collected: dict[int, str] = {}
            stack: list[tuple[list[int], int, int]] = [(list(ids), radius, ctx_chars)]
            while stack:
                span_ids, cur_radius, cur_ctx = stack.pop()
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("任务已取消")

                last_err: Exception | None = None
                prev_truncated = False
                resolved = False
                for attempt in range(3):
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError("任务已取消")
                    is_single = len(span_ids) == 1
                    if is_single and attempt >= 2:
                        eff_radius = 0
                    elif is_single and attempt == 1 and prev_truncated:
                        eff_radius = min(cur_radius, 2)
                    else:
                        eff_radius = cur_radius
                    eff_ctx = (
                        0
                        if eff_radius == 0
                        else (min(cur_ctx, 800) if (is_single and prev_truncated) else cur_ctx)
                    )
                    messages = build_batch_messages(
                        source_ctx,
                        span_ids,
                        target_lang=target_lang,
                        glossary=glossary_raw,
                        style=style_raw,
                        term_male=term_male_raw,
                        term_female=term_female_raw,
                        full_prefix_json=full_prefix if eff_radius > 0 else None,
                        focus_radius=eff_radius,
                        focus_context_chars=eff_ctx,
                        repair_hint=repair_hint,
                    )
                    schema = build_bounded_schema(span_ids)
                    budget = estimate_response_token_budget(cues, span_ids)
                    if is_single and attempt >= 1 and prev_truncated:
                        budget = int(budget * (1.5 if attempt == 1 else 2.0))
                    try:
                        raw = call_openai_chat(
                            messages,
                            schema=schema,
                            token_budget=budget,
                            snapshot=snapshot,
                            ceiling_store=self.ceiling_store,
                            cancel_event=cancel_event,
                        )
                        parsed = parse_translation_json(raw, span_ids)
                        missing = [i for i in span_ids if i not in parsed]
                        if not parsed:
                            raise FormatRetryError("本批译文全部为空")
                        collected.update(parsed)
                        if missing:
                            stack.append((missing, cur_radius, cur_ctx))
                        resolved = True
                        break
                    except (JobCancelledError, AppError):
                        raise
                    except (ResponseTruncatedError, FormatRetryError) as exc:
                        last_err = exc
                        prev_truncated = isinstance(exc, ResponseTruncatedError)
                        if not is_single and (prev_truncated or attempt >= 1):
                            break

                if resolved:
                    continue
                if len(span_ids) > 1:
                    mid = len(span_ids) // 2
                    half_r = max(1, cur_radius // 2)
                    half_ctx = max(600, cur_ctx // 2)
                    stack.append((span_ids[mid:], half_r, half_ctx))
                    stack.append((span_ids[:mid], half_r, half_ctx))
                    continue
                raise AppError(
                    "TRANSLATION_FAILED",
                    f"第 {span_ids[0] + 1} 条字幕多次重试后仍无法得到合法译文：{last_err}",
                )
            return collected

        def _run_batch(batch_ids: list[int]) -> None:
            nonlocal done_cues
            result = _translate_span(batch_ids)
            cache.update_many(result)
            with state_lock:
                translations.update(result)
                done_cues += len(batch_ids)
                current_done = done_cues
            if on_stage is not None:
                on_stage("translating", min(total, current_done), total)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_batch, b) for b in batches]
            for fut in concurrent.futures.as_completed(futures):
                try:
                    fut.result()
                except BaseException:
                    for other in futures:
                        other.cancel()
                    raise

        # --- Localized Repair Pass (Stage 1: contextual, Stage 2: no-kana schema) ---
        suspect_ids = [
            i
            for i in range(total)
            if check_cue_issues(
                str(cues[i].get("text", "")),
                translations.get(i),
                target_lang=target_lang,
                glossary_entries=glossary_entries,
            )
        ]
        if not suspect_ids:
            return

        if on_stage is not None:
            on_stage("repairing", 0, len(suspect_ids))

        repair_batches = plan_translation_batches(
            cues,
            suspect_ids,
            max_items=min(12, batch_size),
            max_source_chars=1200,
        )
        repaired_done = 0
        for r_batch in repair_batches:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            hint = "上一次译文存在假名残留、照抄日文原文或漏用术语表，请完整自然地译为目标语言。"
            try:
                stage1 = _translate_span(r_batch, repair_hint=hint)
                accepted: dict[int, str] = {}
                for idx, cand in stage1.items():
                    prev = translations.get(idx, "")
                    ja_src = str(cues[idx].get("text", ""))
                    # Guard: never overwrite a non-echo translation with a source echo.
                    if prev and not is_source_echo(ja_src, prev) and is_source_echo(ja_src, cand):
                        continue
                    accepted[idx] = cand
                if accepted:
                    translations.update(accepted)
                    cache.update_many(accepted)
            except JobCancelledError:
                raise
            except AppError as exc:
                if exc.code != "TRANSLATION_FAILED":
                    raise
                logger.warning("Repair stage 1 skipped batch %s: %s", r_batch[:3], exc)
            except Exception as exc:
                logger.warning("Repair stage 1 skipped batch %s: %s", r_batch[:3], exc)

            # Stage 2: strict no-kana prompt retry only for cues still exhibiting kana/echo.
            still_kana_or_echo = [
                idx
                for idx in r_batch
                if any(
                    k in ("kana", "echo", "empty")
                    for k in check_cue_issues(
                        str(cues[idx].get("text", "")),
                        translations.get(idx),
                        target_lang=target_lang,
                        glossary_entries=glossary_entries,
                    )
                )
            ]
            if still_kana_or_echo and target_lang.strip() in ("简体中文", "繁體中文", "繁体中文", "English"):
                try:
                    stage2 = _translate_span(
                        still_kana_or_echo,
                        repair_hint="严禁输出任何日文平假名或片假名，必须完全翻译为目标语言。",
                    )
                    translations.update(stage2)
                    cache.update_many(stage2)
                except JobCancelledError:
                    raise
                except AppError as exc:
                    if exc.code != "TRANSLATION_FAILED":
                        raise
                    logger.warning("Repair stage 2 warning on %s: %s", still_kana_or_echo, exc)
                except Exception as exc:
                    logger.warning("Repair stage 2 warning on %s: %s", still_kana_or_echo, exc)

            repaired_done += len(r_batch)
            if on_stage is not None:
                on_stage("repairing", repaired_done, len(suspect_ids))

        # Final verification: fail loudly only if any cue is still completely empty;
        # never blank out cues that still have best-effort text.
        empty_remaining = [
            i for i in range(total) if not str(translations.get(i) or "").strip()
        ]
        if empty_remaining:
            raise AppError(
                "EMPTY_TRANSLATIONS",
                f"仍有 {len(empty_remaining)} 条字幕译文为空（首条 ID {empty_remaining[0]}），任务已失败退出。",
            )

    def _execute_local_native_translation_and_repair(
        self,
        *,
        cues: list[dict[str, Any]],
        pending_ids: list[int],
        translations: dict[int, str],
        cache: FilmTranslationCache,
        snapshot: ConfigSnapshot,
        glossary_entries: list[GlossaryEntry],
        local_base_url: str,
        workers: int,
        batch_size: int,
        max_source_chars: int,
        ctx_per_slot: int,
        cancel_event: threading.Event | None,
        on_stage: Callable[[str, int, int], None] | None,
    ) -> None:
        total = len(cues)
        target_lang = snapshot.target_lang
        style_raw = snapshot.translation_style
        _official_lang, use_zh = map_hymt_target_lang(target_lang)
        allow_no_kana_grammar = is_chinese_target(target_lang) or target_lang.strip().lower() in (
            "english",
            "en",
        )

        batches = plan_translation_batches(
            cues,
            pending_ids,
            max_items=max(1, batch_size),
            max_source_chars=max(200, max_source_chars),
            max_gap_s=LOCAL_SCENE_GAP_S,
        )
        state_lock = threading.Lock()
        done_cues = total - len(pending_ids)
        if on_stage is not None:
            on_stage("translating", done_cues, total)

        def _translate_single(
            cue_idx: int,
            *,
            forbid_kana: bool = False,
            repair_hint: str = "",
        ) -> str:
            ja = str(cues[cue_idx].get("text", "")).strip()
            base_budget = estimate_local_single_budget(ja)
            last_err: Exception | None = None
            prev_truncated = False

            for attempt in range(3):
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("任务已取消")
                include_ctx = attempt < 2
                radius = 3 if attempt == 0 else (1 if prev_truncated else 2)
                budget = base_budget
                local_temp, local_rep_pen = 0.7, 1.05
                if attempt >= 1:
                    if prev_truncated:
                        budget = int(base_budget * (1.5 if attempt == 1 else 2.0))
                    local_temp = 0.3 if attempt == 1 else 0.1
                    local_rep_pen = 1.12 if attempt == 1 else 1.20
                if ctx_per_slot > 0:
                    budget = min(budget, max(64, ctx_per_slot - 256))

                messages = build_local_single_messages(
                    cues,
                    cue_idx,
                    target_lang=target_lang,
                    glossary_entries=glossary_entries,
                    style=style_raw,
                    repair_hint=repair_hint,
                    include_context=include_ctx,
                    radius=radius,
                )
                try:
                    raw = call_llamacpp_chat(
                        local_base_url,
                        messages,
                        grammar=NO_KANA_PLAIN_GBNF if forbid_kana else "",
                        max_tokens=budget,
                        temperature=local_temp,
                        repeat_penalty=local_rep_pen,
                        cancel_event=cancel_event,
                        on_cancelled=self.local_server.mark_retiring_after_cancel,
                    )
                    return parse_local_single_reply(raw)
                except (JobCancelledError, AppError):
                    raise
                except (ResponseTruncatedError, FormatRetryError) as exc:
                    last_err = exc
                    prev_truncated = isinstance(exc, ResponseTruncatedError)

            raise AppError(
                "TRANSLATION_FAILED",
                f"第 {cue_idx + 1} 条字幕多次重试后仍无法得到合法译文：{last_err}",
            )

        def _translate_batch(batch_ids: list[int]) -> dict[int, str]:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            can_use_delim = len(batch_ids) > 1 and not any(
                LOCAL_BATCH_DELIMITER in str(cues[i].get("text", "")) for i in batch_ids
            )
            if can_use_delim:
                messages = build_local_delimiter_messages(
                    cues,
                    batch_ids,
                    target_lang=target_lang,
                    glossary_entries=glossary_entries,
                    style=style_raw,
                )
                budget = estimate_local_delimiter_budget(cues, batch_ids)
                if ctx_per_slot > 0:
                    budget = min(budget, max(256, ctx_per_slot - 256))
                try:
                    raw = call_llamacpp_chat(
                        local_base_url,
                        messages,
                        max_tokens=budget,
                        temperature=0.7,
                        repeat_penalty=1.05,
                        cancel_event=cancel_event,
                        on_cancelled=self.local_server.mark_retiring_after_cancel,
                    )
                    return parse_local_delimiter_reply(raw, batch_ids)
                except (JobCancelledError, AppError):
                    raise
                except (ResponseTruncatedError, FormatRetryError) as exc:
                    logger.info(
                        "Local delimiter batch (%d cues) falling back to single-cue: %s",
                        len(batch_ids),
                        exc,
                    )

            return {idx: _translate_single(idx) for idx in batch_ids}

        def _run_batch(batch_ids: list[int]) -> None:
            nonlocal done_cues
            result = _translate_batch(batch_ids)
            cache.update_many(result)
            with state_lock:
                translations.update(result)
                done_cues += len(batch_ids)
                current_done = done_cues
            if on_stage is not None:
                on_stage("translating", min(total, current_done), total)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_batch, b) for b in batches]
            for fut in concurrent.futures.as_completed(futures):
                try:
                    fut.result()
                except BaseException:
                    for other in futures:
                        other.cancel()
                    raise

        # --- Localized Repair Pass (Stage 1: contextual 1-cue, Stage 2: no-kana plain GBNF) ---
        suspect_ids = [
            i
            for i in range(total)
            if check_cue_issues(
                str(cues[i].get("text", "")),
                translations.get(i),
                target_lang=target_lang,
                glossary_entries=glossary_entries,
            )
        ]
        if not suspect_ids:
            return

        if on_stage is not None:
            on_stage("repairing", 0, len(suspect_ids))

        repaired_done = 0
        stage1_hint = (
            "上一次译文存在假名残留、照抄日文原文或漏用术语表，请完整自然地译为目标语言。"
            if use_zh
            else "The previous translation retained kana, echoed Japanese, or missed glossary terms; translate completely and naturally."
        )
        stage2_hint = (
            "严禁输出任何日文平假名或片假名，必须完全翻译为目标语言。"
            if use_zh
            else "Never output any Japanese hiragana or katakana; translate completely into the target language."
        )

        def _repair_one(idx: int) -> None:
            nonlocal repaired_done
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")
            ja_src = str(cues[idx].get("text", ""))
            try:
                cand = _translate_single(idx, forbid_kana=False, repair_hint=stage1_hint)
                with state_lock:
                    prev = translations.get(idx, "")
                    keep = not (prev and not is_source_echo(ja_src, prev) and is_source_echo(ja_src, cand))
                    if keep:
                        translations[idx] = cand
                if keep:
                    cache.update_many({idx: cand})
            except JobCancelledError:
                raise
            except AppError as exc:
                if exc.code != "TRANSLATION_FAILED":
                    raise
                logger.warning("Local repair stage 1 skipped cue %d: %s", idx, exc)
            except Exception as exc:
                logger.warning("Local repair stage 1 skipped cue %d: %s", idx, exc)

            with state_lock:
                cur_tr = translations.get(idx)
            still_bad = any(
                k in ("kana", "echo", "empty")
                for k in check_cue_issues(
                    ja_src,
                    cur_tr,
                    target_lang=target_lang,
                    glossary_entries=glossary_entries,
                )
            )
            if still_bad and allow_no_kana_grammar:
                try:
                    cand2 = _translate_single(idx, forbid_kana=True, repair_hint=stage2_hint)
                    with state_lock:
                        translations[idx] = cand2
                    cache.update_many({idx: cand2})
                except JobCancelledError:
                    raise
                except AppError as exc:
                    if exc.code != "TRANSLATION_FAILED":
                        raise
                    logger.warning("Local repair stage 2 warning on cue %d: %s", idx, exc)
                except Exception as exc:
                    logger.warning("Local repair stage 2 warning on cue %d: %s", idx, exc)

            with state_lock:
                repaired_done += 1
                cur_done = repaired_done
            if on_stage is not None:
                on_stage("repairing", cur_done, len(suspect_ids))

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            rfuts = [pool.submit(_repair_one, idx) for idx in suspect_ids]
            for fut in concurrent.futures.as_completed(rfuts):
                try:
                    fut.result()
                except BaseException:
                    for other in rfuts:
                        other.cancel()
                    raise

        empty_remaining = [
            i for i in range(total) if not str(translations.get(i) or "").strip()
        ]
        if empty_remaining:
            raise AppError(
                "EMPTY_TRANSLATIONS",
                f"仍有 {len(empty_remaining)} 条字幕译文为空（首条 ID {empty_remaining[0]}），任务已失败退出。",
            )
