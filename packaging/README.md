# Windows Release Packaging

`jav-sub` ships as a lightweight Windows x64 ZIP archive (`jav-sub-windows-x64.zip`, ~100 MB) built from `packaging/build_setup.ps1`.

## CI and Release Gate

The `Windows checks` GitHub Actions workflow runs on every push to `main`, pull request, and manual trigger. It installs locked dependencies (`uv sync --locked`), verifies the MOSS GGML C struct ABI and absence of heavy ML frameworks, runs `ruff` and Node/PowerShell checks, smoke-builds `jav-sub.exe`, and executes the regression suite.

Before publishing a release, ensure `Windows checks` passes on the exact source commit, then build from a clean working tree (`-RequireClean`) so `release-manifest.json` records `dirty: false` and `commit == HEAD`.

## Building the Release Archive

```powershell
powershell -ExecutionPolicy Bypass -File packaging/build_setup.ps1 -Clean -RequireClean
```

Outputs a verified release generation under `dist/release-assets/release-<timestamp>-<id>/`:

- `jav-sub-windows-x64.zip`
- `jav-sub-windows-x64.zip.sha256`
- `release-manifest.json`

### Payload Layout

Inside `jav-sub-windows-x64.zip`, the top-level `jav-sub/` folder contains:

- `jav-sub.exe`: pure-stdlib bootstrapper and launcher compiled via `packaging/jav-sub-setup.spec`
- `bin/`: bundled `ffmpeg.exe` and `ffprobe.exe` (static or shared build)
- `launcher.py`, `pyproject.toml`, `uv.lock`, `src/`: application source and locked dependency manifest
- `README.txt`: plain-text quickstart (`packaging/setup-readme.txt`)
- `release-files.json`: complete payload file index used during upgrades to move retired source files into `tmp/upgrade-leftovers/`

Python (~120 MB locked `.venv`, no PyTorch), the pinned Windows x64 CUDA `llama.cpp` runtime (`models/runtime/llama-cpp/`, `v1.1.0` / `b12774` + `cudart`), and the GGUF weights (`MOSS-Transcribe-Diarize-JA-NSFW-BF16` and `Hy-MT3-7B-Q4_K_M`) are downloaded on demand on the user's machine and preserved across upgrades.

### Build Parameters

- `-Clean`: clean PyInstaller analysis cache before building
- `-RequireClean`: fail if `git status --porcelain` is non-empty
- `-SkipArchive`: assemble and verify `dist/setup-payload/jav-sub` without creating the `.zip`
- `-BundleUv`: optionally include `uv.exe` inside the payload
- `-FfmpegExe` / `-FfprobeExe`: explicit binary paths when multiple FFmpeg installations exist

Keep `packaging/build_setup.ps1` strictly ASCII-only for Windows PowerShell 5.1 compatibility.

## Verifying an Extracted Payload

```powershell
$env:PYTHONIOENCODING = "utf-8"
uv run --no-sync python packaging/record_release_manifest.py --dist dist/setup-payload/jav-sub --verify dist/release-assets/release-<timestamp>-<id>/release-manifest.json
```
