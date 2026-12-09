"""Persistent context-isolated LLM translation cache."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from core.paths import write_json_atomic
from llm.prompt import (
    PROMPT_VERSION,
    normalize_glossary_text,
    normalize_style_text,
    normalize_term_text,
)
from subtitles.zh_style import is_chinese_target

LLM_CACHE_SCHEMA = "llm_cue_cache_v2"


def build_film_cache_key(
    cues: list[dict[str, Any]],
    *,
    backend: str,
    model_id: str,
    target_lang: str,
    glossary: str,
    reasoning_effort: str,
    style: str = "",
    term_male: str = "",
    term_female: str = "",
) -> str:
    cue_digest = hashlib.blake2b(
        json.dumps(
            [
                [
                    str(c.get("text", "")).strip(),
                    bool(c.get("continues_from_previous")),
                    bool(c.get("continues_into_next")),
                ]
                for c in cues
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8"),
        digest_size=16,
    )
    eff_lang = target_lang.strip()
    zh_target = is_chinese_target(eff_lang)
    meta = {
        "schema": LLM_CACHE_SCHEMA,
        "prompt": PROMPT_VERSION,
        "cue_digest": cue_digest.hexdigest(),
        "cue_count": len(cues),
        "backend": backend,
        "model": model_id,
        "target_lang": eff_lang,
        "style": normalize_style_text(style),
        "term_male": normalize_term_text(term_male) if zh_target else "",
        "term_female": normalize_term_text(term_female) if zh_target else "",
        "glossary": normalize_glossary_text(glossary),
        "effort": reasoning_effort if backend == "openai" else "local",
    }
    return hashlib.blake2b(
        json.dumps(meta, sort_keys=True, ensure_ascii=False).encode("utf-8"),
        digest_size=16,
    ).hexdigest()


class FilmTranslationCache:
    """Thread-safe per-film cue translation store backed by atomic JSON."""

    def __init__(self, cache_dir: Path, film_key: str) -> None:
        self.path = Path(cache_dir).resolve() / film_key[:2] / f"{film_key}.json"
        self._lock = threading.Lock()
        self._entries: dict[int, str] = self._load()

    def _load(self) -> dict[int, str]:
        if not self.path.is_file():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict) or data.get("schema") != LLM_CACHE_SCHEMA:
            return {}
        raw_items = data.get("items")
        if not isinstance(raw_items, dict):
            return {}
        out: dict[int, str] = {}
        for k, v in raw_items.items():
            if str(k).isdigit() and isinstance(v, str) and v.strip():
                out[int(k)] = v
        return out

    def get_all(self) -> dict[int, str]:
        with self._lock:
            return dict(self._entries)

    def update_many(self, updates: dict[int, str]) -> None:
        clean = {int(k): str(v) for k, v in updates.items() if isinstance(v, str) and v.strip()}
        if not clean:
            return
        with self._lock:
            self._entries.update(clean)
            snapshot = {str(k): v for k, v in sorted(self._entries.items())}
            write_json_atomic(
                self.path,
                {
                    "schema": LLM_CACHE_SCHEMA,
                    "items": snapshot,
                },
            )
