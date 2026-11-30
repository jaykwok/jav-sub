"""Unit tests for GPU arbitration, fatal CUDA detection, media hashing, and self-updater."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import bootstrap
from core.errors import FatalCudaError, is_fatal_cuda_error
from core.gpu import GpuCoordinator
from core.media import compute_media_fingerprint
from core.paths import WorkspacePaths
from core.updater import (
    PENDING_UPDATE_FILE,
    RELEASE_INDEX_NAME,
    RELEASE_INDEX_SCHEMA,
    RELEASE_MANIFEST_SCHEMA,
    UPDATE_MANIFEST_NAME,
    parse_strict_semver,
    validate_safe_relpath,
    verify_staged_manifest,
)


def test_fatal_cuda_error_catches_ggml_and_llama_native_failures() -> None:
    assert is_fatal_cuda_error(FatalCudaError("no gpu"))
    assert is_fatal_cuda_error(RuntimeError("Whisper encoder CUDA graph compute failed (status=-2)"))
    assert is_fatal_cuda_error(RuntimeError("llama_process(step) failed at pos=128 (rc=1)"))
    assert is_fatal_cuda_error(RuntimeError("llama_get_logits_ith(-1) returned NULL"))
    assert is_fatal_cuda_error(RuntimeError("CUDA out of memory creating llama_context"))
    assert not is_fatal_cuda_error(ValueError("ordinary json parse error"))


def test_gpu_coordinator_evicts_previous_owner_on_stage_switch() -> None:
    gpu = GpuCoordinator()
    evicted: list[str] = []
    gpu.register_evict_hook("asr", lambda: evicted.append("asr") or True)
    gpu.register_evict_hook("llm", lambda: evicted.append("llm") or True)

    with gpu.lease("asr"):
        assert gpu.status_snapshot()["owner"] == "asr"
        assert evicted == ["llm"]

    evicted.clear()
    with gpu.lease("llm"):
        with gpu.lease("llm"):
            snap = gpu.status_snapshot()
            assert snap["owner"] == "llm"
            assert snap["active_leases"] == 2
    assert evicted == ["asr"]


def test_media_fingerprint_distinguishes_different_file_sizes(tmp_path: Path) -> None:
    block = b"A" * (5 * 1024 * 1024)
    f1 = tmp_path / "v1.mp4"
    f2 = tmp_path / "v2.mp4"
    f1.write_bytes(block + b"X" * 1024 + block)
    f2.write_bytes(block + b"X" * 4096 + block)
    assert compute_media_fingerprint(f1) != compute_media_fingerprint(f2)


def test_semver_and_update_path_safety() -> None:
    assert parse_strict_semver("v1.2.3") == (1, 2, 3)
    assert parse_strict_semver("1.2.3-rc1") is None
    assert validate_safe_relpath("src/web/app.py") == "src/web/app.py"
    for bad in ("../outside.py", "config/config.json", "models/x.gguf", "CON.txt", "C:/abs.py"):
        with pytest.raises(ValueError):
            validate_safe_relpath(bad)


def test_bootstrap_dependency_fingerprint_ignores_project_version_bump(tmp_path: Path) -> None:
    def _write_pair(root: Path, ver: str) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "pyproject.toml").write_text(
            f'[project]\nname = "jav-sub"\nversion = "{ver}"\ndependencies = ["httpx"]\n',
            encoding="utf-8",
        )
        (root / "uv.lock").write_text(
            f'version = 1\n\n[[package]]\nname = "jav-sub"\nversion = "{ver}"\nsource = {{ virtual = "." }}\n'
            '[[package]]\nname = "httpx"\nversion = "0.28.0"\n',
            encoding="utf-8",
        )

    r1 = tmp_path / "v1"
    r2 = tmp_path / "v2"
    _write_pair(r1, "1.0.2")
    _write_pair(r2, "1.1.0")
    assert bootstrap.compute_dependency_fingerprint(r1) == bootstrap.compute_dependency_fingerprint(r2)


def test_staged_update_manifest_reverification_and_overlay(tmp_path: Path) -> None:
    install_root = WorkspacePaths(tmp_path / "install").root
    install_root.mkdir(parents=True)
    (install_root / "jav-sub.exe").write_bytes(b"old-exe")
    (install_root / "launcher.py").write_text("# old\n", encoding="utf-8")
    (install_root / "src" / "obsolete").mkdir(parents=True)
    (install_root / "src" / "obsolete" / "dead.py").write_text("x = 1\n", encoding="utf-8")
    (install_root / "config").mkdir()
    (install_root / "config" / "config.json").write_text('{"API_KEY":"keep-me"}', encoding="utf-8")

    payload_files: dict[str, bytes] = {
        "jav-sub.exe": b"new-exe-v110",
        "launcher.py": b"# new launcher\n",
        "pyproject.toml": b'[project]\nname = "jav-sub"\nversion = "1.1.0"\n',
        "uv.lock": b"version = 1\n",
        "src/core/paths.py": b"# paths\n",
    }
    index_bytes = json.dumps(
        {"schema": RELEASE_INDEX_SCHEMA, "files": sorted([*payload_files.keys(), RELEASE_INDEX_NAME])},
        indent=2,
    ).encode("utf-8")
    payload_files[RELEASE_INDEX_NAME] = index_bytes

    updates_dir = install_root / "tmp" / "updates"
    staged_dir = updates_dir / "staged"
    for rel, raw in payload_files.items():
        dst = staged_dir / Path(*rel.split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)

    manifest = {
        "schema": RELEASE_MANIFEST_SCHEMA,
        "git": {"commit": "abcdef123456", "dirty": False},
        "dist_root": "jav-sub",
        "files": [
            {
                "path": rel,
                "root": "dist",
                "category": "payload",
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            for rel, raw in sorted(payload_files.items())
        ],
    }
    verified_list = verify_staged_manifest(staged_dir, manifest)
    assert "launcher.py" in verified_list

    man_bytes = json.dumps(manifest).encode("utf-8")
    (updates_dir / UPDATE_MANIFEST_NAME).write_bytes(man_bytes)
    (updates_dir / PENDING_UPDATE_FILE).write_text(
        json.dumps(
            {
                "schema": "pending_update_v2",
                "version": "1.1.0",
                "staged_dir": "staged",
                "manifest_file": UPDATE_MANIFEST_NAME,
                "manifest_sha256": hashlib.sha256(man_bytes).hexdigest(),
                "files": verified_list,
            }
        ),
        encoding="utf-8",
    )

    outcome = bootstrap.apply_pending_update_if_present(install_root)
    assert outcome == "applied"
    assert (install_root / "jav-sub.exe").read_bytes() == b"new-exe-v110"
    assert not (install_root / "src" / "obsolete" / "dead.py").exists()
    assert (install_root / "config" / "config.json").read_text(encoding="utf-8") == '{"API_KEY":"keep-me"}'
    assert any(install_root.glob("jav-sub.exe.old*"))
    bootstrap.cleanup_old_exe_backups(install_root)
    assert not any(install_root.glob("jav-sub.exe.old*"))


def test_bootstrap_help_succeeds_under_cp1252_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import sys

    raw = io.BytesIO()
    cp1252_stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", cp1252_stream)
    with pytest.raises(SystemExit) as exc_info:
        bootstrap.main(["--help"])
    assert exc_info.value.code == 0
    cp1252_stream.flush()
    assert "jav-sub" in raw.getvalue().decode("utf-8")
