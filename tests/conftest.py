"""Global test isolation: every test runs inside its own temporary workspace root."""

from __future__ import annotations

import os
from pathlib import Path

import pytest


from core.settings import SETTINGS_SPECS


@pytest.fixture(autouse=True)
def _isolated_workspace_root(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    ws_root = tmp_path / "workspace"
    ws_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("JAV_SUB_ROOT", str(ws_root))
    for key in (
        *(spec.key for spec in SETTINGS_SPECS),
        "OPENAI_API_KEY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "JAV_SUB_CLI_PROXY",
        "ASR_MAX_NEW_TOKENS",
    ):
        monkeypatch.delenv(key, raising=False)
    # Remove any ambient project keys so tests start from clean defaults unless overridden.
    for key in list(os.environ.keys()):
        if key.startswith(("ASR_", "LLAMACPP_", "SUBTITLE_", "PROXY_", "TRANSLATION_")):
            monkeypatch.delenv(key, raising=False)
    return ws_root
