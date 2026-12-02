"""Cancellable HTTP transports for `/responses` cloud APIs and local `llama-server`."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from core.errors import AppError, JobCancelledError
from core.hub import build_async_http_client, build_sync_http_client
from core.paths import write_json_atomic
from core.settings import ConfigSnapshot, normalize_base_url

logger = logging.getLogger(__name__)

_CREDENTIAL_URL_RE = re.compile(r"(https?://)([^/\s:@]+:[^/\s@]+@)")
_POLICY_REFUSAL_TOKENS = (
    "content_filter",
    "content_policy",
    "cyber_policy",
    "moderation",
    "safety_system",
    "violates our usage",
)
_MAX_TOKENS_REJECT_RE = re.compile(r"(?:at most|maximum[^\d]{0,24}|<=\s*)(\d{3,7})", re.I)


class ResponseTruncatedError(RuntimeError):
    """Raised when an LLM output hits `max_tokens` / context truncation."""


def redact_url_credentials(text: str) -> str:
    return _CREDENTIAL_URL_RE.sub(r"\1***@", str(text or ""))


def run_async_cancellable(
    coro_factory,
    cancel_event: threading.Event | None = None,
) -> Any:
    """Run an async coroutine while polling `cancel_event` every 80ms."""

    async def _runner():
        task = asyncio.create_task(coro_factory())
        try:
            while not task.done():
                if cancel_event is not None and cancel_event.is_set():
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass
                    raise JobCancelledError("任务已取消")
                await asyncio.sleep(0.08)
            return task.result()
        finally:
            if not task.done():
                task.cancel()

    return asyncio.run(_runner())


class MaxTokensCeilingStore:
    """Persists learned provider `max_output_tokens` ceilings per `(base_url, model)`."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        self._lock = threading.Lock()
        self._ceilings: dict[str, int] = self._load()

    def _load(self) -> dict[str, int]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): int(v) for k, v in data.items() if isinstance(v, int) and v >= 256}
        except (OSError, ValueError):
            pass
        return {}

    @staticmethod
    def _key(base_url: str, model: str) -> str:
        raw = f"{base_url.rstrip('/').lower()}|{model.strip()}"
        return hashlib.blake2b(raw.encode("utf-8"), digest_size=12).hexdigest()

    def clamp(self, base_url: str, model: str, budget: int) -> int:
        with self._lock:
            cap = self._ceilings.get(self._key(base_url, model))
        return min(budget, cap) if cap is not None else budget

    def record_ceiling(self, base_url: str, model: str, ceiling: int) -> None:
        if ceiling < 256:
            return
        key = self._key(base_url, model)
        with self._lock:
            prev = self._ceilings.get(key)
            if prev == ceiling:
                return
            self._ceilings[key] = ceiling
            write_json_atomic(self.path, self._ceilings)


def _uses_json_object_mode(base_url: str, snapshot: ConfigSnapshot) -> bool:
    mode = str(snapshot.get("LLM_STRUCTURED_OUTPUT", "auto")).lower()
    if mode == "json_object":
        return True
    if mode == "json_schema":
        return False
    host = (urlsplit(base_url).hostname or "").lower()
    return host.endswith("deepseek.com")


def _extract_responses_output_text(data: dict[str, Any]) -> str:
    if data.get("status") == "incomplete":
        reason = (data.get("incomplete_details") or {}).get("reason")
        if reason in ("max_output_tokens", "length"):
            raise ResponseTruncatedError("API 输出达到 max_output_tokens 上限被截断")

    direct = data.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct

    parts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for block in item.get("content") or []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "refusal":
                    raise AppError(
                        "CONTENT_POLICY_BLOCKED",
                        f"API 服务商内容审查拒绝了本次翻译请求：{str(block.get('refusal') or '')[:160]}",
                    )
                txt = block.get("text")
                if isinstance(txt, str) and txt:
                    parts.append(txt)
    return "".join(parts)


def call_openai_responses(
    messages: list[dict[str, str]],
    *,
    schema: dict[str, Any],
    token_budget: int,
    snapshot: ConfigSnapshot,
    ceiling_store: MaxTokensCeilingStore,
    reasoning_effort: str | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    api_key = snapshot.raw("API_KEY").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise AppError("API_KEY_MISSING", "尚未填写 API Key，请在「翻译设置」中保存有效的 API Key。")

    base_url = normalize_base_url(snapshot.raw("OPENAI_COMPATIBILITY_BASE_URL"))
    endpoint = base_url if base_url.endswith("/responses") else (
        f"{base_url}/responses" if base_url.endswith("/v1") else f"{base_url}/v1/responses"
    )
    model = snapshot.raw("LLM_MODEL_NAME").strip()
    if not model:
        raise AppError("MODEL_NAME_MISSING", "尚未选择 API 翻译模型，请在「翻译设置」中获取并保存模型。")

    effort = reasoning_effort or str(snapshot.get("LLM_REASONING_EFFORT", "low"))
    max_cfg_cap = int(snapshot.get("TRANSLATION_MAX_TOKENS", 65536))
    eff_budget = ceiling_store.clamp(base_url, model, min(max_cfg_cap, int(token_budget)))

    text_format: dict[str, Any] = (
        {"type": "json_object"}
        if _uses_json_object_mode(base_url, snapshot)
        else {
            "type": "json_schema",
            "name": "subtitle_translations",
            "strict": True,
            "schema": schema,
        }
    )

    body: dict[str, Any] = {
        "model": model,
        "input": [
            {"role": m["role"], "content": m["content"]}
            for m in messages
        ],
        "text": {"format": text_format},
        "max_output_tokens": eff_budget,
    }
    if effort in ("low", "high"):
        body["reasoning"] = {"effort": effort}
    elif effort == "none":
        host = (urlsplit(base_url).hostname or "").lower()
        if not host.endswith("deepseek.com"):
            body["reasoning"] = {"effort": "none"}
        body["temperature"] = float(snapshot.get("LLM_TEMPERATURE", 0.6))

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async def _send_once(current_budget: int) -> str:
        req_body = dict(body, max_output_tokens=current_budget)
        async with build_async_http_client(
            snapshot,
            timeout_s=240.0,
            extra_headers=headers,
            use_proxy=True,
        ) as client:
            resp = await client.post(endpoint, json=req_body)
            if resp.status_code >= 400:
                err_text = resp.text[:600]
                lower_err = err_text.lower()
                if any(tok in lower_err for tok in _POLICY_REFUSAL_TOKENS):
                    raise AppError(
                        "CONTENT_POLICY_BLOCKED",
                        f"API 服务商内容策略拦截了请求（HTTP {resp.status_code}），建议更换无审查模型或使用本地翻译。",
                    )
                if resp.status_code == 400 and "max_output_tokens" in lower_err:
                    m = _MAX_TOKENS_REJECT_RE.search(err_text)
                    if m:
                        reported_cap = int(m.group(1))
                        if 256 <= reported_cap < current_budget:
                            resp2 = await client.post(
                                endpoint,
                                json=dict(body, max_output_tokens=reported_cap),
                            )
                            resp2.raise_for_status()
                            ceiling_store.record_ceiling(base_url, model, reported_cap)
                            return _extract_responses_output_text(resp2.json())
                resp.raise_for_status()
            return _extract_responses_output_text(resp.json())

    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            return run_async_cancellable(lambda b=eff_budget: _send_once(b), cancel_event)
        except (JobCancelledError, AppError, ResponseTruncatedError):
            raise
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise
            last_exc = exc
        except (httpx.TransportError, json.JSONDecodeError) as exc:
            if attempt == 2:
                raise
            last_exc = exc
        if cancel_event is not None and cancel_event.wait(timeout=1.5 * (attempt + 1)):
            raise JobCancelledError("任务已取消")
    assert last_exc is not None
    raise last_exc


def call_llamacpp_chat(
    base_url: str,
    messages: list[dict[str, str]],
    *,
    schema: dict[str, Any],
    max_tokens: int,
    temperature: float = 0.7,
    repeat_penalty: float = 1.05,
    cancel_event: threading.Event | None = None,
    on_cancelled: Any = None,
) -> str:
    payload: dict[str, Any] = {
        "model": "hy-mt3-7b",
        "messages": messages,
        "temperature": float(temperature),
        "top_p": 0.6,
        "top_k": 20,
        "repeat_penalty": float(repeat_penalty),
        "max_tokens": max(128, int(max_tokens)),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "subtitle_translations",
                "strict": True,
                "schema": schema,
            },
        },
    }

    async def _post() -> str:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(300.0, connect=10.0),
            trust_env=False,
        ) as client:
            resp = await client.post(f"{base_url}/v1/chat/completions", json=payload)
            if resp.status_code == 400 and "exceed" in resp.text.lower():
                raise ResponseTruncatedError("本地翻译批次超出单槽上下文窗口")
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise ResponseTruncatedError("本地 llama-server 返回了空 choices")
            first = choices[0]
            if first.get("finish_reason") == "length":
                raise ResponseTruncatedError("本地 llama-server 输出达到长度上限被截断")
            content = (first.get("message") or {}).get("content")
            return str(content or "")

    try:
        return run_async_cancellable(_post, cancel_event)
    except JobCancelledError:
        if on_cancelled is not None:
            on_cancelled()
        raise


def fetch_available_models(
    snapshot: ConfigSnapshot,
    *,
    api_key_override: str = "",
    base_url_override: str = "",
) -> list[str]:
    api_key = api_key_override.strip() or snapshot.raw("API_KEY").strip()
    if not api_key:
        raise AppError("API_KEY_MISSING", "请先填写 API Key")
    raw_base = base_url_override.strip() or snapshot.raw("OPENAI_COMPATIBILITY_BASE_URL")
    base_url = normalize_base_url(raw_base)
    models_url = (
        f"{base_url}/models"
        if base_url.endswith("/v1")
        else f"{base_url}/v1/models"
    )

    try:
        with build_sync_http_client(snapshot, timeout_s=20.0) as client:
            resp = client.get(
                models_url,
                headers={"Authorization": f"Bearer {api_key}"},
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        safe_msg = redact_url_credentials(str(exc))
        raise AppError("MODELS_FETCH_FAILED", f"拉取模型列表失败：{safe_msg}") from exc

    raw_list = data.get("data") if isinstance(data, dict) else None
    if not isinstance(raw_list, list):
        raise AppError("MODELS_INVALID_RESPONSE", "服务端返回的模型列表格式无效")
    models = sorted(
        {
            str(item.get("id") or "").strip()
            for item in raw_list
            if isinstance(item, dict) and str(item.get("id") or "").strip()
        }
    )
    return models


import os  # noqa: E402
