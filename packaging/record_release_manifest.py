"""Generate and verify `release-manifest.json` (`release_manifest_v2`) for setup archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from core.paths import write_json_atomic  # noqa: E402

MANIFEST_SCHEMA = "release_manifest_v2"
CATEGORY_BY_SUFFIX = {
    ".gguf": "weights",
    ".exe": "binary",
    ".dll": "binary",
}
REPO_FILES = ("uv.lock", "pyproject.toml")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return res.stdout.strip() if res.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def git_state() -> dict[str, object]:
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
    }


def build_manifest(dist_dir: Path) -> dict[str, object]:
    entries: list[dict[str, object]] = []
    for path in sorted(dist_dir.rglob("*")):
        if not path.is_file():
            continue
        entries.append(
            {
                "path": path.relative_to(dist_dir).as_posix(),
                "root": "dist",
                "category": CATEGORY_BY_SUFFIX.get(path.suffix.lower(), "payload"),
                "bytes": path.stat().st_size,
                "sha256": sha256_of(path),
            }
        )
    for rel_name in REPO_FILES:
        repo_path = ROOT / rel_name
        if repo_path.is_file():
            entries.append(
                {
                    "path": rel_name,
                    "root": "repo",
                    "category": "lock",
                    "bytes": repo_path.stat().st_size,
                    "sha256": sha256_of(repo_path),
                }
            )
    entries.sort(key=lambda item: (str(item["root"]), str(item["path"])))
    return {
        "schema": MANIFEST_SCHEMA,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "dist_root": dist_dir.name,
        "files": entries,
    }


def verify(manifest_path: Path, dist_dir: Path, *, dist_only: bool = False) -> int:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema") != MANIFEST_SCHEMA:
        print(f"[packaging] invalid manifest schema: {manifest_path}", file=sys.stderr)
        return 1

    entries = [
        e for e in (payload.get("files") or [])
        if isinstance(e, dict) and (not dist_only or e.get("root") == "dist")
    ]
    missing: list[str] = []
    changed: list[str] = []
    recorded_dist: set[str] = set()

    for entry in entries:
        root_kind = entry.get("root")
        rel = str(entry.get("path") or "")
        base = ROOT if root_kind == "repo" else dist_dir
        target = (base / rel).resolve()
        if not target.is_relative_to(base.resolve()):
            return 1
        if root_kind == "dist":
            recorded_dist.add(rel)
        if not target.is_file():
            missing.append(rel)
        elif sha256_of(target) != entry.get("sha256"):
            changed.append(rel)

    extra = [
        p.relative_to(dist_dir).as_posix()
        for p in sorted(dist_dir.rglob("*"))
        if p.is_file() and p.relative_to(dist_dir).as_posix() not in recorded_dist
    ]

    if missing or changed or extra:
        print(
            f"[packaging] manifest mismatch: missing={len(missing)}, changed={len(changed)}, extra={len(extra)}",
            file=sys.stderr,
        )
        return 1
    print(f"[packaging] manifest verified ({len(entries)} files)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", default="dist/setup-payload/jav-sub")
    parser.add_argument("--output", default="dist/release-assets/release-manifest.json")
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--verify", default="")
    parser.add_argument("--dist-only", action="store_true")
    args = parser.parse_args(argv)

    dist_dir = Path(args.dist)
    if not dist_dir.is_absolute():
        dist_dir = ROOT / dist_dir
    if not dist_dir.is_dir():
        print(f"[packaging] dist dir not found: {dist_dir}", file=sys.stderr)
        return 1

    if args.verify:
        mpath = Path(args.verify)
        if not mpath.is_absolute():
            mpath = ROOT / mpath
        return verify(mpath, dist_dir, dist_only=args.dist_only)

    manifest = build_manifest(dist_dir)
    git_meta = manifest["git"]
    assert isinstance(git_meta, dict)
    if args.require_clean and git_meta.get("dirty"):
        print("[packaging] error: working tree is dirty (--require-clean)", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    write_json_atomic(out_path, manifest)
    print(f"[packaging] recorded {len(manifest['files'])} hashes -> {out_path}")  # type: ignore[arg-type]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
