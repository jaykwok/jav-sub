"""Single content-addressed ASR chunk cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from core.paths import write_json_atomic
from core.settings import ConfigSnapshot

ASR_CACHE_SCHEMA = "moss_asr_chunk_v3"


def compute_asr_signature(
    snapshot: ConfigSnapshot,
    *,
    model_sha256: str = "",
    mmproj_sha256: str = "",
) -> str:
    payload = {
        "schema": ASR_CACHE_SCHEMA,
        "repo": snapshot.get("ASR_MODEL_REPO"),
        "model_file": snapshot.get("ASR_MODEL_FILE"),
        "mmproj_file": snapshot.get("ASR_MMPROJ_FILE"),
        "model_sha256": str(model_sha256 or "").strip().lower(),
        "mmproj_sha256": str(mmproj_sha256 or "").strip().lower(),
        "gguf_path": snapshot.raw("ASR_GGUF_PATH"),
        "mmproj_path": snapshot.raw("ASR_MMPROJ_PATH"),
        "prompt": snapshot.raw("ASR_MOSS_PROMPT"),
        "hotwords": snapshot.raw("ASR_MOSS_HOTWORDS"),
        "max_new_tokens": snapshot.raw("ASR_MAX_NEW_TOKENS"),
        "tok_per_s": snapshot.get("ASR_MOSS_DECODE_TOKENS_PER_SECOND"),
        "rep_pen": snapshot.get("ASR_MOSS_REPETITION_PENALTY"),
        "rec_win": snapshot.get("ASR_MOSS_RECENT_REPEAT_WINDOW"),
        "rec_min": snapshot.get("ASR_MOSS_RECENT_REPEAT_MIN_COUNT"),
        "rec_pen": snapshot.get("ASR_MOSS_RECENT_REPEAT_PENALTY"),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.blake2b(encoded, digest_size=12).hexdigest()


class AsrChunkCache:
    """Stores verified MOSS segment outputs keyed by `(asr_signature, pcm_sha256)`."""

    def __init__(self, cache_root: Path, *, enabled: bool = True) -> None:
        self.cache_root = Path(cache_root).resolve()
        self.enabled = bool(enabled)

    def _entry_path(self, signature: str, pcm_sha256: str) -> Path:
        return self.cache_root / signature / pcm_sha256[:2] / f"{pcm_sha256}.json"

    def get(self, signature: str, pcm_sha256: str) -> list[dict[str, Any]] | None:
        if not self.enabled:
            return None
        path = self._entry_path(signature, pcm_sha256)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("schema") != ASR_CACHE_SCHEMA:
            return None
        segments = data.get("segments")
        if not isinstance(segments, list):
            return None
        return [dict(seg) for seg in segments if isinstance(seg, dict)]

    def put(
        self,
        signature: str,
        pcm_sha256: str,
        segments: list[dict[str, Any]],
        *,
        raw_text: str = "",
        duration_s: float = 0.0,
    ) -> None:
        if not self.enabled:
            return
        path = self._entry_path(signature, pcm_sha256)
        write_json_atomic(
            path,
            {
                "schema": ASR_CACHE_SCHEMA,
                "duration_s": round(float(duration_s), 4),
                "raw_text": raw_text,
                "segments": segments,
            },
        )
