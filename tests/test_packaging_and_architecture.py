"""Packaging manifest/archive verification and repository architectural guardrails."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "packaging") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "packaging"))

from archive_release import archive_release  # noqa: E402
import bootstrap  # noqa: E402
from record_release_manifest import build_manifest, verify  # noqa: E402
from core.paths import write_json_atomic  # noqa: E402


def test_build_setup_ps1_is_strictly_ascii() -> None:
    raw = (REPO_ROOT / "packaging" / "build_setup.ps1").read_bytes()
    non_ascii = [b for b in raw if b > 127]
    assert not non_ascii, "packaging/build_setup.ps1 must stay strictly ASCII for PowerShell 5.1"


def test_retired_offline_bundle_files_stay_removed() -> None:
    for retired in (
        "packaging/build_windows.ps1",
        "packaging/jav-sub-web.spec",
        "packaging/prepare_default_model.py",
        "packaging/model-pins.json",
    ):
        assert not (REPO_ROOT / retired).exists(), f"Retired file resurrected: {retired}"


def test_no_heavy_ml_frameworks_installed() -> None:
    banned = [
        name
        for name in ("torch", "torchcodec", "transformers", "accelerate")
        if importlib.util.find_spec(name) is not None
    ]
    assert not banned


def test_release_index_manifest_and_zip_archive_roundtrip(tmp_path: Path) -> None:
    payload = tmp_path / "jav-sub"
    (payload / "src" / "core").mkdir(parents=True)
    (payload / "bin").mkdir(parents=True)
    (payload / "jav-sub.exe").write_bytes(b"exe")
    (payload / "launcher.py").write_text("# launcher\n", encoding="utf-8")
    (payload / "pyproject.toml").write_text('[project]\nname = "jav-sub"\nversion = "1.1.0"\n', encoding="utf-8")
    (payload / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (payload / "src" / "core" / "paths.py").write_text("x = 1\n", encoding="utf-8")
    (payload / "bin" / "ffmpeg.exe").write_bytes(b"ffmpeg")

    idx_path = bootstrap.write_release_index(payload)
    assert idx_path.is_file()
    indexed = bootstrap.read_release_index(payload)
    assert indexed is not None and "launcher.py" in indexed

    manifest = build_manifest(payload)
    man_path = tmp_path / "setup-manifest.json"
    write_json_atomic(man_path, manifest)
    assert verify(man_path, payload) == 0

    out_dir = tmp_path / "releases"
    gen_dir = archive_release(payload, out_dir, man_path, archive_name="jav-sub-windows-x64.zip")
    assert (gen_dir / "jav-sub-windows-x64.zip").is_file()
    assert (gen_dir / "jav-sub-windows-x64.zip.sha256").is_file()
    assert (gen_dir / "release-manifest.json").is_file()


def test_all_src_python_modules_parse_and_avoid_sandbox_systemexit_hooks() -> None:
    src_root = REPO_ROOT / "src"
    py_files = list(src_root.rglob("*.py"))
    assert py_files
    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        ast.parse(source, filename=str(py_file))
        assert "safe-delete hook" not in source, f"Agent trace found in {py_file}"
