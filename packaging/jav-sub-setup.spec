# -*- mode: python ; coding: utf-8 -*-
"""Build `jav-sub.exe` as a lightweight stdlib windowless GUI launcher."""

from pathlib import Path

block_cipher = None
ROOT = Path(SPECPATH).resolve().parent


def _icon_path() -> str | None:
    candidate = ROOT / "src" / "assets" / "images" / "icon.ico"
    return str(candidate) if candidate.is_file() else None


excludes = [
    "numpy",
    "scipy",
    "PIL",
    "fastapi",
    "uvicorn",
    "webview",
    "huggingface_hub",
    "openai",
    "httpx",
    "tkinter",
    "unittest",
    "pydoc_data",
    "sqlite3",
    "_sqlite3",
    "decimal",
    "asyncio",
    "multiprocessing",
    "xmlrpc",
    "pydoc",
    "doctest",
    "pdb",
    "idlelib",
    "ensurepip",
    "venv",
    "pytest",
    "_pytest",
    "PyInstaller",
    "setuptools",
]

a = Analysis(
    [str(ROOT / "bootstrap.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [("X utf8", None, "OPTION")],
    name="jav-sub",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,
    icon=_icon_path(),
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
