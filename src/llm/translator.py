"""Unified batched JSON subtitle translator with bounded localized repair."""

from __future__ import annotations

import concurrent.futures
import logging
import threading
from typing import Any, Callable

import httpx

from core.errors import AppError, JobCancelledError
from core.gpu import GpuCoordinator
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot
from llm.cache import FilmTranslationCache, build_film_cache_key
from llm.local_server import LlamaServerManager
from llm.prompt import (
    FormatRetryError,
    GlossaryEntry,
    SourceContext,
    build_batch_messages,
    build_bounded_schema,
    check_cue_issues,
    estimate_response_token_budget,
    is_source_echo,
    parse_glossary,
    parse_translation_json,
)
from llm.transport import (
    MaxTokensCeilingStore,
    ResponseTruncatedError,
    call_llamacpp_chat,
    call_openai_responses,
)

logger = logging.getLogger(__name__)


def plan_translation_batches(
    cues: list[dict[str, Any]],
    pending_ids: list[int],
    *,
    max_items: int,
    max_source_chars: int,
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
        if curr and not must_keep_connected and (
            len(curr) >= max_items or (curr_chars + ja_len > max_source_chars)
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
    """Translates planned Japanese cues via local `llama-server` or OpenAI `/responses`."""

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
            paths.llm_cache_dir / "max_output_tokens.json"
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
        glossary_raw = snapshot.glossary
        glossary_entries = parse_glossary(glossary_raw)
        effort = str(snapshot.get("LLM_REASONING_EFFORT", "low"))

        model_id = (
            f"{snapshot.get('LLAMACPP_MODEL_REPO')}/{snapshot.get('LLAMACPP_MODEL_FILE')}"
            if backend == "llamacpp"
            else str(snapshot.get("LLM_MODEL_NAME"))
        )
        film_key = build_film_cache_key(
            cues,
            backend=backend,
            model_id=model_id,
            target_lang=target_lang,
            glossary=glossary_raw,
            reasoning_effort=effort,
        )
        cache = FilmTranslationCache(self.paths.llm_cache_dir, film_key)
        translations: dict[int, str] = cache.get_all()

        source_ctx = SourceContext(cues)
        pending_ids = [
            i
            for i in range(total)
            if check_cue_issues(
                str(cues[i].get("text", "")),
                translations.get(i),
                target_lang=target_lang,
                glossary_entries=glossary_entries,
            )
        ]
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
                    self._execute_translation_and_repair(
                        cues=cues,
                        source_ctx=source_ctx,
                        pending_ids=pending_ids,
                        translations=translations,
                        cache=cache,
                        snapshot=snapshot,
                        glossary_entries=glossary_entries,
                        is_local=True,
                        local_base_url=endpoint.base_url,
                        workers=max(1, endpoint.plan.parallel),
                        batch_size=int(snapshot.get("LLAMACPP_TRANSLATION_BATCH_SIZE", 32)),
                        max_source_chars=int(snapshot.get("LLAMACPP_BATCH_MAX_SOURCE_CHARS", 2400)),
                        focus_radius=endpoint.plan.focus_radius,
                        focus_context_chars=endpoint.plan.focus_context_chars,
                        ctx_per_slot=endpoint.plan.ctx_per_slot,
                        cancel_event=cancel_event,
                        on_stage=on_stage,
                    )
                finally:
                    self.local_server.shutdown()
        else:
            cfg_workers = int(
                max_workers_override
                if max_workers_override is not None
                else snapshot.get("TRANSLATION_MAX_WORKERS", 4)
            )
            self._execute_translation_and_repair(
                cues=cues,
                source_ctx=source_ctx,
                pending_ids=pending_ids,
                translations=translations,
                cache=cache,
                snapshot=snapshot,
                glossary_entries=glossary_entries,
                is_local=False,
                local_base_url="",
                workers=max(1, min(64, cfg_workers)),
                batch_size=int(snapshot.get("TRANSLATION_BATCH_SIZE", 200)),
                max_source_chars=int(snapshot.get("TRANSLATION_BATCH_MAX_SOURCE_CHARS", 6000)),
                focus_radius=6,
                focus_context_chars=4000,
                cancel_event=cancel_event,
                on_stage=on_stage,
            )

        return [translations.get(i, "") for i in range(total)]

    def _execute_translation_and_repair(
        self,
        *,
        cues: list[dict[str, Any]],
        source_ctx: SourceContext,
        pending_ids: list[int],
        translations: dict[int, str],
        cache: FilmTranslationCache,
        snapshot: ConfigSnapshot,
        glossary_entries: list[GlossaryEntry],
        is_local: bool,
        local_base_url: str,
        workers: int,
        batch_size: int,
        max_source_chars: int,
        focus_radius: int,
        focus_context_chars: int,
        ctx_per_slot: int = 0,
        cancel_event: threading.Event | None,
        on_stage: Callable[[str, int, int], None] | None,
    ) -> None:
        total = len(cues)
        target_lang = snapshot.target_lang
        glossary_raw = snapshot.glossary
        full_prefix = None if is_local or len(cues) > 1800 else source_ctx.serialize_all()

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
            forbid_kana: bool = False,
            repair_hint: str = "",
            radius: int = focus_radius,
            ctx_chars: int = focus_context_chars,
        ) -> dict[int, str]:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("任务已取消")

            last_err: Exception | None = None
            prev_truncated = False
            for attempt in range(3):
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("任务已取消")
                if len(ids) == 1 and attempt >= 2:
                    eff_radius = 0
                elif len(ids) == 1 and attempt == 1 and prev_truncated:
                    eff_radius = min(radius, 2)
                else:
                    eff_radius = radius
                eff_ctx_chars = 0 if eff_radius == 0 else (min(ctx_chars, 800) if (len(ids) == 1 and prev_truncated) else ctx_chars)
                messages = build_batch_messages(
                    source_ctx,
                    ids,
                    target_lang=target_lang,
                    glossary=glossary_raw,
                    compact=is_local,
                    full_prefix_json=full_prefix if eff_radius > 0 else None,
                    focus_radius=eff_radius,
                    focus_context_chars=eff_ctx_chars,
                    repair_hint=repair_hint,
                )
                schema = build_bounded_schema(cues, ids, forbid_kana=forbid_kana)
                budget = estimate_response_token_budget(
                    cues,
                    ids,
                    reasoning_effort=str(snapshot.get("LLM_REASONING_EFFORT", "low")),
                    is_local=is_local,
                )
                local_temp = 0.7
                local_rep_pen = 1.05
                if len(ids) == 1 and attempt >= 1 and prev_truncated:
                    budget = int(budget * (1.5 if attempt == 1 else 2.0))
                    local_temp = 0.3 if attempt == 1 else 0.1
                    local_rep_pen = 1.12 if attempt == 1 else 1.20
                if is_local and ctx_per_slot > 0:
                    budget = min(budget, max(256, ctx_per_slot - 256))
                try:
                    if is_local:
                        raw = call_llamacpp_chat(
                            local_base_url,
                            messages,
                            schema=schema,
                            max_tokens=budget,
                            temperature=local_temp,
                            repeat_penalty=local_rep_pen,
                            cancel_event=cancel_event,
                            on_cancelled=self.local_server.mark_retiring_after_cancel,
                        )
                    else:
                        raw = call_openai_responses(
                            messages,
                            schema=schema,
                            token_budget=budget,
                            snapshot=snapshot,
                            ceiling_store=self.ceiling_store,
                            cancel_event=cancel_event,
                        )
                    parsed = parse_translation_json(raw, ids)
                    missing = [i for i in ids if i not in parsed]
                    if missing and len(ids) > 1:
                        # Save valid lines and recursively narrow only the missing subset.
                        partial_ok = dict(parsed)
                        partial_ok.update(
                            _translate_span(
                                missing,
                                forbid_kana=forbid_kana,
                                repair_hint=repair_hint,
                                radius=radius,
                                ctx_chars=ctx_chars,
                            )
                        )
                        return partial_ok
                    if missing:
                        raise FormatRetryError(f"字幕 ID {missing[0]} 返回为空")
                    return parsed
                except (JobCancelledError, AppError):
                    raise
                except (ResponseTruncatedError, FormatRetryError, httpx.HTTPError) as exc:
                    last_err = exc
                    prev_truncated = isinstance(exc, ResponseTruncatedError)
                    if prev_truncated and len(ids) > 1:
                        break
                    if attempt < 2 and len(ids) == 1:
                        continue
                    if len(ids) > 1 and attempt >= 1:
                        break

            if len(ids) > 1:
                mid = len(ids) // 2
                left = _translate_span(
                    ids[:mid],
                    forbid_kana=forbid_kana,
                    repair_hint=repair_hint,
                    radius=max(1, radius // 2),
                    ctx_chars=max(600, ctx_chars // 2),
                )
                right = _translate_span(
                    ids[mid:],
                    forbid_kana=forbid_kana,
                    repair_hint=repair_hint,
                    radius=max(1, radius // 2),
                    ctx_chars=max(600, ctx_chars // 2),
                )
                return {**left, **right}

            raise AppError(
                "TRANSLATION_FAILED",
                f"第 {ids[0] + 1} 条字幕多次重试后仍无法得到合法译文：{last_err}",
            )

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
                stage1 = _translate_span(r_batch, forbid_kana=False, repair_hint=hint)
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
            except (JobCancelledError, AppError):
                raise
            except Exception as exc:
                logger.warning("Repair stage 1 skipped batch %s: %s", r_batch[:3], exc)

            # Stage 2: forbid-kana schema retry only for cues still exhibiting kana/echo.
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
                        forbid_kana=True,
                        repair_hint="严禁输出任何日文平假名或片假名，必须完全翻译为目标语言。",
                    )
                    translations.update(stage2)
                    cache.update_many(stage2)
                except JobCancelledError:
                    raise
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
