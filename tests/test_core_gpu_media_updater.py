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


def test_asr_model_updater_paired_manifest_opt_in_dismiss_and_hf_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import time

    import httpx

    from asr.cache import compute_asr_signature
    from asr.moss_spec import DEFAULT_ASR_MMPROJ_FILE, DEFAULT_ASR_MODEL_FILE, DEFAULT_ASR_MODEL_REPO
    from core import model_updater as mu_mod
    from core.hub import repo_dir_slug
    from core.settings import SettingsManager

    old_m = b"old-moss-decoder-bytes-v1"
    old_p = b"old-moss-mmproj-bytes-v1"
    bun_m = b"bundled-moss-decoder-bytes-v2"
    bun_p = b"bundled-moss-mmproj-bytes-v2"
    hf_m = b"hf-newer-moss-decoder-bytes-v3"
    # Note: hf_latest keeps bundled mmproj unchanged to verify single-file download & reuse!
    hf_p = bun_p

    sha = lambda b: hashlib.sha256(b).hexdigest()
    rev_bun = "a" * 40
    rev_hf = "b" * 40
    rev_bad = "c" * 40
    bad_m = b"incompatible-moss-decoder-v4"

    state_box: dict[str, object] = {"remote_rev": rev_hf, "remote_m": hf_m, "remote_p": hf_p, "downloads": []}

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == f"/api/models/{DEFAULT_ASR_MODEL_REPO}":
            rm = state_box["remote_m"]
            rp = state_box["remote_p"]
            assert isinstance(rm, bytes) and isinstance(rp, bytes)
            return httpx.Response(
                200,
                json={
                    "sha": state_box["remote_rev"],
                    "siblings": [
                        {"rfilename": DEFAULT_ASR_MODEL_FILE, "size": len(rm), "lfs": {"oid": sha(rm), "size": len(rm)}},
                        {"rfilename": DEFAULT_ASR_MMPROJ_FILE, "size": len(rp), "lfs": {"oid": sha(rp), "size": len(rp)}},
                    ],
                },
            )
        file_map = {
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bun}/{DEFAULT_ASR_MODEL_FILE}": bun_m,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bun}/{DEFAULT_ASR_MMPROJ_FILE}": bun_p,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_hf}/{DEFAULT_ASR_MODEL_FILE}": hf_m,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_hf}/{DEFAULT_ASR_MMPROJ_FILE}": hf_p,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bad}/{DEFAULT_ASR_MODEL_FILE}": bad_m,
            f"/{DEFAULT_ASR_MODEL_REPO}/resolve/{rev_bad}/{DEFAULT_ASR_MMPROJ_FILE}": hf_p,
        }
        body = file_map.get(path)
        if body is None:
            return httpx.Response(404)
        downloads = state_box["downloads"]
        assert isinstance(downloads, list)
        downloads.append(path)
        return httpx.Response(200, content=body)

    transport = httpx.MockTransport(_mock_handler)
    monkeypatch.setattr(
        mu_mod,
        "build_sync_http_client",
        lambda *_a, **_kw: httpx.Client(transport=transport, follow_redirects=True),
    )

    bundled_spec = mu_mod.AsrModelTargetSpec(
        repo=DEFAULT_ASR_MODEL_REPO,
        revision=rev_bun,
        model_file=DEFAULT_ASR_MODEL_FILE,
        mmproj_file=DEFAULT_ASR_MMPROJ_FILE,
        model_sha256=sha(bun_m),
        mmproj_sha256=sha(bun_p),
        model_bytes=len(bun_m),
        mmproj_bytes=len(bun_p),
        source="bundled",
    )
    monkeypatch.setattr(mu_mod, "get_bundled_asr_spec", lambda: bundled_spec)
    monkeypatch.setattr(mu_mod, "ensure_llama_runtime", lambda *_a, **_kw: tmp_path / "rt")

    ws = WorkspacePaths(tmp_path / "model_ws")
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)
    settings.save({"HF_ENDPOINT": "https://hf.mock.local"})

    trial_calls: list[tuple[str, str]] = []
    evict_calls: list[int] = []
    fail_trial = {"enabled": False, "cancel_mgr": None}

    def _fake_trial(_rt: Path, m_p: Path, p_p: Path) -> None:
        trial_calls.append((m_p.name, p_p.name))
        if fail_trial["cancel_mgr"] is not None:
            fail_trial["cancel_mgr"].cancel_update()
            return
        if fail_trial["enabled"]:
            raise RuntimeError("incompatible GGUF dim")

    def _fake_evict() -> bool:
        evict_calls.append(1)
        return True

    # 0. When no local model exists yet, check_hf_latest result must survive a subsequent status(refresh=True).
    empty_mgr = mu_mod.AsrModelUpdateManager(
        ws, settings, evict_asr_worker=_fake_evict, trial_loader=_fake_trial
    )
    st_empty_check = empty_mgr.check_hf_latest()
    assert st_empty_check["can_update"] is True
    st_empty_refresh = empty_mgr.status(refresh=True, allow_compute_hash=True)
    assert st_empty_refresh["can_update"] is True and st_empty_refresh["target_revision"] == rev_hf

    # Malformed non-hex40 commit sha from an untrusted mirror must be rejected.
    state_box["remote_rev"] = "../../escape"
    st_bad_rev = empty_mgr.check_hf_latest()
    assert st_bad_rev["state"] == "error"
    state_box["remote_rev"] = rev_hf

    # 1. Seed legacy direct-dir old weights -> ready=True (old model still usable), update available.
    legacy_dir = ws.models_dir / repo_dir_slug(DEFAULT_ASR_MODEL_REPO)
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / DEFAULT_ASR_MODEL_FILE).write_bytes(old_m)
    (legacy_dir / DEFAULT_ASR_MMPROJ_FILE).write_bytes(old_p)

    mgr = mu_mod.AsrModelUpdateManager(
        ws, settings, evict_asr_worker=_fake_evict, trial_loader=_fake_trial
    )
    st1 = mgr.status(refresh=True, allow_compute_hash=True)
    assert st1["ready"] is True
    assert st1["update_available"] is True
    assert st1["show_sidebar_notice"] is True
    assert st1["changed_files"] == ["model", "mmproj"]

    old_pair = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert old_pair is not None
    old_sig = compute_asr_signature(
        settings.current(), model_sha256=old_pair.model_sha256, mmproj_sha256=old_pair.mmproj_sha256
    )

    # Dismissing hides sidebar notice for this exact hash pair.
    st_dis = mgr.dismiss_current_update()
    assert st_dis["dismissed"] is True
    assert st_dis["show_sidebar_notice"] is False

    # 2. Updating to bundled pair switches manifest atomically over legacy direct-dir files.
    mgr.start_update()
    deadline = time.monotonic() + 5.0
    while mgr.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    st2 = mgr.status()
    assert st2["state"] == "up_to_date", st2["message"]
    assert st2["active_matches_bundled"] is True
    assert trial_calls == []  # Bundled verified pair skips redundant GPU trial-load.

    bun_pair = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert bun_pair is not None
    assert bun_pair.model_sha256 == sha(bun_m)
    assert bun_pair.mmproj_sha256 == sha(bun_p)
    bun_sig = compute_asr_signature(
        settings.current(), model_sha256=bun_pair.model_sha256, mmproj_sha256=bun_pair.mmproj_sha256
    )
    assert bun_sig != old_sig

    # 3. Manual "Check HF Latest" finds single-file change (model only), downloads ONLY model,
    #    runs trial-load, persists hf_manual, and does NOT prompt to downgrade back to bundled on restart.
    downloads = state_box["downloads"]
    assert isinstance(downloads, list)
    downloads.clear()
    st_hf = mgr.check_hf_latest()
    assert st_hf["update_available"] is True
    assert st_hf["changed_files"] == ["model"]
    assert st_hf["download_bytes"] == len(hf_m)

    mgr.start_update()
    deadline = time.monotonic() + 5.0
    while mgr.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(downloads) == 1
    assert downloads[0].endswith(DEFAULT_ASR_MODEL_FILE)
    assert len(trial_calls) == 1
    assert len(evict_calls) == 1  # Idle resident ASR worker must be evicted before GPU trial-load.

    # Simulate app restart: fresh manager must stay up_to_date without prompting to switch back to bundled A.
    mgr_restarted = mu_mod.AsrModelUpdateManager(
        ws, settings, evict_asr_worker=_fake_evict, trial_loader=_fake_trial
    )
    st_restart = mgr_restarted.status(refresh=True, allow_compute_hash=True)
    assert st_restart["ready"] is True
    assert st_restart["update_available"] is False
    assert st_restart["show_sidebar_notice"] is False
    assert st_restart["active_revision"] == rev_hf

    # 4a. Cancelling during trial-load must NOT switch the active manifest.
    state_box["remote_rev"] = rev_bad
    state_box["remote_m"] = bad_m
    fail_trial["cancel_mgr"] = mgr_restarted
    mgr_restarted.check_hf_latest()
    mgr_restarted.start_update()
    deadline = time.monotonic() + 5.0
    while mgr_restarted.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    fail_trial["cancel_mgr"] = None
    after_cancel = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert after_cancel is not None and after_cancel.model_sha256 == sha(hf_m)

    # 4b. Failed trial-load preserves previous active manifest untouched.
    fail_trial["enabled"] = True
    mgr_restarted.check_hf_latest()
    mgr_restarted.start_update()
    deadline = time.monotonic() + 5.0
    while mgr_restarted.is_updating() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert mgr_restarted.status()["state"] == "error"
    after_fail = mu_mod.inspect_local_asr_pair(ws, settings.current())
    assert after_fail is not None and after_fail.model_sha256 == sha(hf_m)

    # 5. Custom explicit model path disables update prompts.
    settings.save({"ASR_GGUF_PATH": str(legacy_dir / DEFAULT_ASR_MODEL_FILE)})
    st_custom = mgr_restarted.status(refresh=True, allow_compute_hash=True)
    assert st_custom["is_custom"] is True
    assert st_custom["update_available"] is False
    assert st_custom["show_sidebar_notice"] is False
