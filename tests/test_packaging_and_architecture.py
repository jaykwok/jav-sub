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


def test_windowless_spec_and_cli_rescue_wrapper(tmp_path: Path) -> None:
    spec_text = (REPO_ROOT / "packaging" / "jav-sub-setup.spec").read_text(encoding="utf-8")
    assert "console=False" in spec_text

    cmd_path = REPO_ROOT / "packaging" / "jav-sub-cli.cmd"
    assert cmd_path.is_file()
    raw = cmd_path.read_bytes()
    assert not [b for b in raw if b > 127], "packaging/jav-sub-cli.cmd must stay strictly ASCII"

    if sys.platform == "win32":
        scripts = tmp_path / ".venv" / "Scripts"
        scripts.mkdir(parents=True)
        py = scripts / "python.exe"
        pyw = scripts / "pythonw.exe"
        py.write_bytes(b"")
        assert bootstrap.venv_pythonw_exe(tmp_path) == py
        pyw.write_bytes(b"")
        assert bootstrap.venv_pythonw_exe(tmp_path) == pyw
        assert "creationflags" in bootstrap._no_window_kwargs()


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
    assert (gen_dir / "jav-sub-update.zip").is_file()
    assert (gen_dir / "jav-sub-update.zip.sha256").is_file()
    assert (gen_dir / "release-manifest.json").is_file()

    import zipfile

    with zipfile.ZipFile(gen_dir / "jav-sub-update.zip", "r") as zf:
        light_names = sorted(zf.namelist())
    assert not any("/bin/" in name.lower() for name in light_names)
    assert "jav-sub/jav-sub.exe" in light_names
    assert "jav-sub/src/core/paths.py" in light_names
    assert "jav-sub/release-files.json" in light_names


def test_all_src_python_modules_parse_and_avoid_sandbox_systemexit_hooks() -> None:
    src_root = REPO_ROOT / "src"
    py_files = list(src_root.rglob("*.py"))
    assert py_files
    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        ast.parse(source, filename=str(py_file))
        assert "safe-delete hook" not in source, f"Agent trace found in {py_file}"


def test_resolve_dropped_video_paths_expands_folders_and_filters_extensions(tmp_path: Path) -> None:
    from web.security import resolve_dropped_video_paths

    sub = tmp_path / "batch"
    sub.mkdir()
    v1 = tmp_path / "sample-a.mp4"
    v2 = sub / "sample-b.mkv"
    ignored = sub / "readme.txt"
    v1.write_bytes(b"a")
    v2.write_bytes(b"b")
    ignored.write_text("hi", encoding="utf-8")

    resolved = resolve_dropped_video_paths([str(v1), str(sub), str(ignored), str(v1)])
    assert resolved == [str(v1.resolve()), str(v2.resolve())]


def test_cli_cmd_propagates_nonzero_exit_code_and_bootstrap_doctor_and_gui_failure(
    monkeypatch, capsys, tmp_path: Path
) -> None:
    import json
    import shutil
    import subprocess

    # 1. Cold-start `doctor --json` keeps stdout pure JSON while setup progress goes to stderr
    assert "doctor" in bootstrap.CLI_PASSTHROUGH_SUBCOMMANDS
    calls: list[list[str]] = []
    synced_stderr_flag: list[bool] = []
    monkeypatch.setattr(bootstrap, "ROOT", tmp_path)
    monkeypatch.setattr(bootstrap, "environment_is_current", lambda _base: False)

    def _fake_sync(*_a, **kw) -> None:
        synced_stderr_flag.append(bool(kw.get("stdout_to_stderr")))
        print("sync progress line")

    def _fake_call(cmd, **_kw) -> int:
        calls.append(list(cmd))
        print('{"ok": true}')
        return 0

    monkeypatch.setattr(bootstrap, "sync_environment", _fake_sync)
    monkeypatch.setattr(bootstrap, "_ensure_interactive_console", lambda: True)
    monkeypatch.setattr(bootstrap.subprocess, "call", _fake_call)
    assert bootstrap.main(["doctor", "--json"]) == 0
    captured = capsys.readouterr()
    assert synced_stderr_flag == [True]
    assert json.loads(captured.out) == {"ok": True}
    assert "sync progress line" in captured.err
    assert calls and calls[0][-2:] == ["doctor", "--json"]

    # 2. Frozen GUI non-zero exit reports to stderr even with --yes (without blocking on stdin)
    console_calls: list[bool] = []
    monkeypatch.setattr(bootstrap, "FROZEN", True)
    monkeypatch.setattr(bootstrap, "environment_is_current", lambda _base: True)
    monkeypatch.setattr(bootstrap, "_attach_parent_console_if_needed", lambda: False)
    monkeypatch.setattr(bootstrap, "_ensure_interactive_console", lambda: console_calls.append(True) or True)
    monkeypatch.setattr(bootstrap, "_release_allocated_console", lambda: None)
    monkeypatch.setattr(bootstrap.subprocess, "call", lambda *_a, **_kw: 23)
    assert bootstrap.main(["--yes"]) == 23
    err_out = capsys.readouterr().err
    assert len(console_calls) == 1
    assert "23" in err_out

    # 3. jav-sub-cli.cmd propagates non-zero exit codes & routes `doctor` through bootstrapper
    if sys.platform == "win32":
        app_dir = tmp_path / "cmd_test"
        scripts = app_dir / ".venv" / "Scripts"
        scripts.mkdir(parents=True)
        shutil.copy2(REPO_ROOT / "packaging" / "jav-sub-cli.cmd", app_dir / "jav-sub-cli.cmd")
        shutil.copy2(sys.executable, scripts / "python.exe")
        pyvenv_cfg = Path(sys.executable).resolve().parent.parent / "pyvenv.cfg"
        if pyvenv_cfg.is_file():
            shutil.copy2(pyvenv_cfg, app_dir / ".venv" / "pyvenv.cfg")
        (app_dir / "launcher.py").write_text("import sys; sys.exit(7)\n", encoding="utf-8")
        (app_dir / "bootstrap.py").write_text("import sys; sys.exit(2)\n", encoding="utf-8")

        r_venv = subprocess.run(
            ["cmd", "/c", str(app_dir / "jav-sub-cli.cmd"), "config"],
            cwd=str(app_dir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert r_venv.returncode == 7

        r_doc = subprocess.run(
            ["cmd", "/c", str(app_dir / "jav-sub-cli.cmd"), "doctor"],
            cwd=str(app_dir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert r_doc.returncode == 2

        r_boot = subprocess.run(
            ["cmd", "/c", str(app_dir / "jav-sub-cli.cmd"), "--bad-flag"],
            cwd=str(app_dir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert r_boot.returncode == 2


def test_bootstrap_no_window_passthrough_and_detached_console_guard(monkeypatch, tmp_path: Path) -> None:
    import io
    import os
    import subprocess
    import types

    import launcher

    # 1. `--no-window` uses python.exe (not pythonw.exe), forwards `--no-window`, and never allocates a console.
    scripts = tmp_path / ".venv" / "Scripts"
    scripts.mkdir(parents=True)
    py_exe = scripts / "python.exe"
    pyw_exe = scripts / "pythonw.exe"
    py_exe.write_bytes(b"")
    pyw_exe.write_bytes(b"")

    monkeypatch.setattr(bootstrap, "ROOT", tmp_path)
    monkeypatch.setattr(bootstrap, "FROZEN", True)
    monkeypatch.setattr(bootstrap, "environment_is_current", lambda _base: True)
    monkeypatch.setattr(bootstrap, "_attach_parent_console_if_needed", lambda: False)

    console_allocs: list[bool] = []
    monkeypatch.setattr(bootstrap, "_ensure_interactive_console", lambda: console_allocs.append(True) or True)
    monkeypatch.setattr(bootstrap, "_release_allocated_console", lambda: None)

    recorded: list[tuple[list[str], dict[str, object]]] = []

    def _fake_call(cmd, **kw) -> int:
        recorded.append((list(cmd), dict(kw)))
        return 0

    monkeypatch.setattr(bootstrap.subprocess, "call", _fake_call)
    assert bootstrap.main(["--no-window"]) == 0
    assert console_allocs == []
    assert len(recorded) == 1
    cmd0 = recorded[0][0]
    assert Path(cmd0[0]) == bootstrap.venv_python_exe(tmp_path)
    assert cmd0[-2:] == [str(tmp_path / "launcher.py"), "--no-window"]

    # Non-zero exit in frozen `--no-window` mode must neither pop up a console nor wait on stdin.
    monkeypatch.setattr(bootstrap.subprocess, "call", lambda *_a, **_kw: 17)
    assert bootstrap.main(["--no-window"]) == 17
    assert console_allocs == []

    # 2. `_child_console_kwargs()` replaces CONOUT$ with DEVNULL when CREATE_NO_WINDOW is set,
    # while keeping real pipes/files intact and replacing invalid fds with DEVNULL.
    if os.name == "nt":
        real_file = (tmp_path / "pipe_sim.log").open("w+", encoding="utf-8")
        con_file = (tmp_path / "con_sim.log").open("w+", encoding="utf-8")
        closed_file = (tmp_path / "closed_sim.log").open("w+", encoding="utf-8")
        bad_fd = closed_file.fileno()
        closed_file.close()

        class _BadFdStream:
            def fileno(self) -> int:
                return bad_fd

        fake_ctypes = types.SimpleNamespace(
            windll=types.SimpleNamespace(kernel32=types.SimpleNamespace(GetConsoleWindow=lambda: 0))
        )
        try:
            monkeypatch.setattr(bootstrap, "ctypes", fake_ctypes)
            monkeypatch.setattr(bootstrap, "_CON_STREAMS", [con_file])
            monkeypatch.setattr(bootstrap.sys, "stdin", _BadFdStream())
            monkeypatch.setattr(bootstrap.sys, "stdout", con_file)
            monkeypatch.setattr(bootstrap.sys, "stderr", real_file)

            kw = bootstrap._child_console_kwargs()
            assert kw["stdin"] == subprocess.DEVNULL
            assert kw["stdout"] == subprocess.DEVNULL
            assert kw["stderr"] is real_file
            assert kw.get("creationflags") == getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)

            # When a real console window exists, CONOUT$ is forwarded normally without CREATE_NO_WINDOW.
            fake_ctypes_visible = types.SimpleNamespace(
                windll=types.SimpleNamespace(kernel32=types.SimpleNamespace(GetConsoleWindow=lambda: 12345))
            )
            monkeypatch.setattr(bootstrap, "ctypes", fake_ctypes_visible)
            kw_vis = bootstrap._child_console_kwargs()
            assert kw_vis["stdout"] is con_file
            assert "creationflags" not in kw_vis

            # 3. launcher._stream_is_usable() distinguishes usable streams vs closed/missing fds.
            assert launcher._stream_is_usable(None) is False
            assert launcher._stream_is_usable(_BadFdStream()) is False
            assert launcher._stream_is_usable(real_file) is True
            assert launcher._stream_is_usable(io.StringIO()) is True
        finally:
            real_file.close()
            con_file.close()
