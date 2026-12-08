"""Build, unpack, and verify the Windows release `.zip` archive atomically."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

PACKAGING_DIR = Path(__file__).resolve().parent
ROOT = PACKAGING_DIR.parent
for entry in (ROOT / "src", PACKAGING_DIR):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from record_release_manifest import sha256_of, verify  # noqa: E402


def _is_bin_relpath(rel_posix: str) -> bool:
    return rel_posix.lower().startswith("bin/")


def _verify_light_unpacked(manifest_path: Path, unpacked_root: Path) -> None:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected: dict[str, str] = {}
    for entry in payload.get("files") or []:
        if not isinstance(entry, dict) or entry.get("root") != "dist":
            continue
        rel = str(entry.get("path") or "").replace("\\", "/").strip("/")
        if _is_bin_relpath(rel):
            continue
        expected[rel] = str(entry.get("sha256") or "").lower()
    if not expected:
        raise ValueError("Manifest contains no non-bin dist entries for lightweight archive")

    actual_rels: set[str] = set()
    for fpath in sorted(unpacked_root.rglob("*")):
        if not fpath.is_file():
            continue
        rel = fpath.relative_to(unpacked_root).as_posix()
        if _is_bin_relpath(rel):
            raise ValueError(f"Lightweight update archive must not contain bin/ file: {rel}")
        if rel not in expected:
            raise ValueError(f"Lightweight update archive contains unexpected file: {rel}")
        if sha256_of(fpath).lower() != expected[rel]:
            raise ValueError(f"Lightweight update archive SHA-256 mismatch: {rel}")
        actual_rels.add(rel)

    missing = sorted(set(expected.keys()) - actual_rels)
    if missing:
        raise ValueError(f"Lightweight update archive missing files: {missing[:5]}")


def archive_release(
    source: Path,
    output_dir: Path,
    manifest_path: Path,
    *,
    archive_name: str = "jav-sub-windows-x64.zip",
    update_archive_name: str = "jav-sub-update.zip",
) -> Path:
    source = source.resolve()
    output_dir = output_dir.resolve()
    if not source.is_dir():
        raise ValueError("Payload directory does not exist")
    if source == output_dir or source in output_dir.parents:
        raise ValueError("Output directory must not be inside payload directory")
    if Path(archive_name).name != archive_name or Path(archive_name).suffix.lower() != ".zip":
        raise ValueError("Archive name must be a plain .zip filename")
    if update_archive_name:
        if (
            Path(update_archive_name).name != update_archive_name
            or Path(update_archive_name).suffix.lower() != ".zip"
        ):
            raise ValueError("Update archive name must be a plain .zip filename")
        if update_archive_name.lower() == archive_name.lower():
            raise ValueError("Update archive name must differ from full archive name")

    output_dir.mkdir(parents=True, exist_ok=True)
    generation = output_dir / f"release-{datetime.now():%Y%m%d_%H%M%S}-{uuid.uuid4().hex[:8]}"

    with tempfile.TemporaryDirectory(prefix=".archive-", dir=output_dir) as scratch_str:
        scratch = Path(scratch_str)
        bundle = scratch / "bundle"
        bundle.mkdir()
        recorded = bundle / "release-manifest.json"
        shutil.copyfile(manifest_path, recorded)
        if verify(recorded, source):
            raise ValueError("Payload does not match recorded manifest")

        archive = bundle / archive_name
        unpacked = scratch / "unpacked"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as writer:
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    writer.write(path, (Path(source.name) / path.relative_to(source)).as_posix())
        with zipfile.ZipFile(archive, "r") as reader:
            reader.extractall(unpacked)

        children = list(unpacked.iterdir())
        if len(children) != 1 or children[0].name != source.name or not children[0].is_dir():
            raise ValueError("Unpacked archive root layout mismatch")
        if verify(recorded, children[0]):
            raise ValueError("Unpacked archive contents do not match manifest")

        checksum = bundle / f"{archive_name}.sha256"
        checksum.write_text(f"{sha256_of(archive)}  {archive_name}\n", encoding="ascii")

        if update_archive_name:
            light_archive = bundle / update_archive_name
            unpacked_light = scratch / "unpacked-light"
            with zipfile.ZipFile(
                light_archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
            ) as writer:
                for path in sorted(source.rglob("*")):
                    if not path.is_file():
                        continue
                    rel_posix = path.relative_to(source).as_posix()
                    if _is_bin_relpath(rel_posix):
                        continue
                    writer.write(path, (Path(source.name) / path.relative_to(source)).as_posix())
            with zipfile.ZipFile(light_archive, "r") as reader:
                reader.extractall(unpacked_light)
            light_children = list(unpacked_light.iterdir())
            if (
                len(light_children) != 1
                or light_children[0].name != source.name
                or not light_children[0].is_dir()
            ):
                raise ValueError("Unpacked lightweight archive root layout mismatch")
            _verify_light_unpacked(recorded, light_children[0])
            light_checksum = bundle / f"{update_archive_name}.sha256"
            light_checksum.write_text(
                f"{sha256_of(light_archive)}  {update_archive_name}\n", encoding="ascii"
            )

        for path in bundle.iterdir():
            with path.open("r+b") as fh:
                os.fsync(fh.fileno())
        bundle.rename(generation)
    return generation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "dist/setup-payload/jav-sub")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/release-assets")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--name", default="jav-sub-windows-x64.zip")
    parser.add_argument("--update-name", default="jav-sub-update.zip")
    args = parser.parse_args(argv)
    try:
        gen = archive_release(
            args.source,
            args.output,
            args.manifest,
            archive_name=args.name,
            update_archive_name=args.update_name,
        )
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(f"[packaging] archive failed: {exc}", file=sys.stderr)
        return 1
    print(f"[packaging] published verified release: {gen}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
