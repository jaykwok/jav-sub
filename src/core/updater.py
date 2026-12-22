"""Online GitHub release checker, SHA-256 + manifest verifier, and staging updater."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

from core.errors import AppError, JobCancelledError
from core.events import AppEvent, EventBus
from core.hub import USER_AGENT, format_network_error, is_rate_limit_response, stream_download_verified
from core.paths import (
    WorkspacePaths,
    default_paths,
    read_app_version,
    sha256_file as _stream_sha256,
    write_bytes_atomic,
    write_json_atomic,
)
from core.settings import SettingsManager

logger = logging.getLogger(__name__)

GITHUB_LATEST_RELEASE_URL = "https://api.github.com/repos/jaykwok/jav-sub/releases/latest"
GITHUB_RELEASES_PAGE_URL = "https://github.com/jaykwok/jav-sub/releases"
GITHUB_RELEASES_LATEST_PAGE_URL = f"{GITHUB_RELEASES_PAGE_URL}/latest"
UPDATE_ARCHIVE_NAME = "jav-sub-windows-x64.zip"
UPDATE_SHA256_NAME = "jav-sub-windows-x64.zip.sha256"
UPDATE_LIGHT_ARCHIVE_NAME = "jav-sub-update.zip"
UPDATE_LIGHT_SHA256_NAME = "jav-sub-update.zip.sha256"
UPDATE_MANIFEST_NAME = "release-manifest.json"
RELEASE_MANIFEST_SCHEMA = "release_manifest_v2"
RELEASE_INDEX_NAME = "release-files.json"
RELEASE_INDEX_SCHEMA = "release_files_v1"
PENDING_UPDATE_FILE = "pending-update.json"

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_SHA256_RE = re.compile(r"\b([a-fA-F0-9]{64})\b")
_FORBIDDEN_TOP_DIRS = frozenset(
    {".venv", ".python", "models", "config", "outputs", "cache", "logs", "tmp", ".git"}
)
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_ALLOWED_HTTPS_HOST_SUFFIXES = (
    "github.com",
    "githubusercontent.com",
    "githubassets.com",
)


def parse_strict_semver(raw: str) -> tuple[int, int, int] | None:
    match = _SEMVER_RE.match((raw or "").strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def is_allowed_release_url(url: str) -> bool:
    parts = urlsplit((url or "").strip())
    host = (parts.hostname or "").lower()
    if parts.scheme == "http" and host in ("127.0.0.1", "localhost"):
        return True
    if parts.scheme != "https" or not host:
        return False
    return any(
        host == suffix or host.endswith(f".{suffix}")
        for suffix in _ALLOWED_HTTPS_HOST_SUFFIXES
    )


def validate_safe_relpath(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/").strip("/")
    if not norm:
        raise ValueError("压缩包包含空相对路径")
    parts = norm.split("/")
    for part in parts:
        if not part or part in (".", "..") or ":" in part:
            raise ValueError(f"压缩包包含非法路径段：{rel_path}")
        stem = part.split(".", 1)[0].upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise ValueError(f"压缩包包含 Windows 保留设备名：{rel_path}")
    if parts[0].lower() in _FORBIDDEN_TOP_DIRS:
        raise ValueError(f"升级清单不允许覆盖用户数据目录：{parts[0]}")
    return "/".join(parts)


def _is_bin_relpath(rel_path: str) -> bool:
    return rel_path.lower().startswith("bin/")


def _parse_asset_digest(asset: dict[str, Any]) -> str:
    digest_field = str(asset.get("digest") or "")
    if digest_field.startswith("sha256:"):
        return digest_field.split("sha256:", 1)[1].strip().lower()
    return ""


def _validate_manifest_header(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(manifest, dict) or manifest.get("schema") != RELEASE_MANIFEST_SCHEMA:
        raise ValueError(
            f"更新清单 schema 不匹配：{manifest.get('schema') if isinstance(manifest, dict) else type(manifest).__name__!r}"
        )
    git_meta = manifest.get("git")
    if git_meta is not None:
        if not isinstance(git_meta, dict) or bool(git_meta.get("dirty")):
            raise ValueError("拒绝安装来自未提交脏工作区的发行包")
        if "commit" in git_meta and not str(git_meta.get("commit") or "").strip():
            raise ValueError("发行清单缺少有效的源码 commit 标识")

    dist_entries = [
        entry
        for entry in (manifest.get("files") or [])
        if isinstance(entry, dict) and entry.get("root") == "dist"
    ]
    if not dist_entries:
        raise ValueError("release-manifest.json 不包含任何 dist 载荷条目")
    return dist_entries


def _local_bin_matches_manifest(
    install_root: Path,
    manifest: dict[str, Any],
    *,
    cancel_ev: threading.Event | None = None,
) -> list[tuple[str, str]] | None:
    """Return verified ``(rel_path, sha256)`` list for `bin/*` if all match locally."""
    dist_entries = _validate_manifest_header(manifest)
    bin_entries: list[tuple[str, str]] = []
    root_resolved = install_root.resolve()

    for entry in dist_entries:
        rel = validate_safe_relpath(str(entry.get("path") or ""))
        if not _is_bin_relpath(rel):
            continue
        sha = str(entry.get("sha256") or "").strip().lower()
        if len(sha) != 64:
            return None
        bin_entries.append((rel, sha))

    if not bin_entries:
        return None

    for rel, expected_sha in bin_entries:
        if cancel_ev is not None and cancel_ev.is_set():
            raise JobCancelledError("已取消更新")
        candidate = install_root / Path(*rel.split("/"))
        try:
            if candidate.is_symlink() or not candidate.is_file():
                return None
            if not candidate.resolve().is_relative_to(root_resolved):
                return None
            if _stream_sha256(candidate) != expected_sha:
                return None
        except OSError:
            return None
    return bin_entries


def _hydrate_staged_bin(
    install_root: Path,
    stage_dir: Path,
    bin_entries: list[tuple[str, str]],
) -> None:
    """Populate `stage_dir/bin/*` from verified local files (hardlink preferred)."""
    for rel, _sha in bin_entries:
        src = install_root / Path(*rel.split("/"))
        dest = stage_dir / Path(*rel.split("/"))
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"轻量更新包意外包含 bin 文件：{rel}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dest)
        except OSError:
            with src.open("rb") as fin, dest.open("wb") as fout:
                shutil.copyfileobj(fin, fout, length=1024 * 1024)
                fout.flush()
                os.fsync(fout.fileno())


def verify_staged_manifest(staged_dir: Path, manifest: dict[str, Any]) -> list[str]:
    dist_entries = _validate_manifest_header(manifest)

    index_path = staged_dir / RELEASE_INDEX_NAME
    if not index_path.is_file():
        raise ValueError("更新包缺少 release-files.json 文件索引")
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(index_data, dict) or index_data.get("schema") != RELEASE_INDEX_SCHEMA:
        raise ValueError("release-files.json schema 无效")
    raw_files = index_data.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("release-files.json 文件列表为空")
    indexed_files = [validate_safe_relpath(str(item)) for item in raw_files]

    expected_by_path: dict[str, str] = {}
    for entry in dist_entries:
        rel = validate_safe_relpath(str(entry.get("path") or ""))
        sha = str(entry.get("sha256") or "").strip().lower()
        if len(sha) != 64:
            raise ValueError(f"清单条目缺少有效 SHA-256：{rel}")
        expected_by_path[rel.lower()] = sha
        fpath = staged_dir / Path(*rel.split("/"))
        if not fpath.is_file():
            raise ValueError(f"更新包缺失清单声明的文件：{rel}")
        actual = _stream_sha256(fpath)
        if actual != sha:
            raise ValueError(f"文件 SHA-256 校验失败：{rel}")

    for path in staged_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(staged_dir).as_posix()
        if rel.lower() not in expected_by_path:
            raise ValueError(f"更新包包含未在清单登记的额外文件：{rel}")

    return indexed_files


class UpdateManager:
    """Manages online release checks, verified staging, and restart handoff."""

    def __init__(
        self,
        paths: WorkspacePaths | None = None,
        settings: SettingsManager | None = None,
        event_bus: EventBus | None = None,
        *,
        can_apply: Callable[[], tuple[bool, str]] | None = None,
        on_ready_to_restart: Callable[[], None] | None = None,
        release_api_url: str = "",
        release_latest_page_url: str = "",
    ) -> None:
        self.paths = paths or default_paths()
        self.settings = settings or SettingsManager(self.paths)
        self.event_bus = event_bus
        self._can_apply = can_apply or (lambda: (True, ""))
        self._on_ready_to_restart = on_ready_to_restart
        self.release_api_url = (
            release_api_url
            or os.getenv("JAV_SUB_RELEASE_API_URL", "").strip()
            or GITHUB_LATEST_RELEASE_URL
        )
        self.release_latest_page_url = (
            release_latest_page_url.strip()
            if release_latest_page_url.strip()
            else (GITHUB_RELEASES_LATEST_PAGE_URL if self.release_api_url == GITHUB_LATEST_RELEASE_URL else "")
        )
        self._lock = threading.Lock()
        self._cancel_event: threading.Event | None = None
        self._state: dict[str, Any] = {
            "current_version": read_app_version(self.paths.root),
            "latest_version": "",
            "update_available": False,
            "is_git_checkout": (self.paths.root / ".git").exists(),
            "state": "idle",  # idle | checking | available | up_to_date | downloading | ready | error
            "progress": 0.0,
            "message": "尚未检查更新",
            "error_detail": "",
            "release_notes": "",
            "html_url": "",
            "download_url": "",
            "sha256_url": "",
            "light_download_url": "",
            "light_sha256_url": "",
            "light_expected_sha256": "",
            "manifest_url": "",
            "expected_sha256": "",
        }

    def is_updating(self) -> bool:
        with self._lock:
            return self._state["state"] in ("downloading", "ready")

    def status(self) -> dict[str, Any]:
        snap = self.settings.current()
        with self._lock:
            out = dict(self._state)
        out["auto_check_enabled"] = not bool(snap.get("JAV_SUB_DISABLE_UPDATE_CHECK", False))
        return out

    def start_background_check_if_enabled(self) -> None:
        snap = self.settings.current()
        if snap.get("JAV_SUB_DISABLE_UPDATE_CHECK", False):
            return
        if (self.paths.root / ".git").exists():
            return
        threading.Thread(target=self._safe_bg_check, name="update-auto-check", daemon=True).start()

    def _safe_bg_check(self) -> None:
        try:
            self.check_for_updates()
        except Exception as exc:
            logger.debug("Startup update check skipped: %s", exc)

    def _emit(self) -> None:
        if self.event_bus is not None:
            self.event_bus.publish(AppEvent(kind="update", extra={"update": self.status()}))

    def _fetch_latest_via_redirect(self, client: httpx.Client) -> dict[str, Any]:
        latest_url = self.release_latest_page_url.rstrip("/")
        if not latest_url or not latest_url.endswith("/latest") or not is_allowed_release_url(latest_url):
            raise ValueError("未配置受信任的发布页回退地址")
        releases_base = latest_url[: -len("/latest")]
        tag_prefix = f"{releases_base}/tag/"
        resp = client.get(latest_url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
        resp.raise_for_status()
        final_clean = str(resp.url).split("?", 1)[0].split("#", 1)[0].rstrip("/")
        if not is_allowed_release_url(final_clean) or not final_clean.startswith(tag_prefix):
            raise ValueError(f"发布页跳转目标异常：{final_clean}")
        tag = final_clean[len(tag_prefix) :].strip()
        if not tag or "/" in tag or parse_strict_semver(tag) is None:
            raise ValueError(f"发布页未指向正式版标签：{tag or final_clean}")
        dl_base = f"{releases_base}/download/{tag}"
        asset_names = (
            UPDATE_ARCHIVE_NAME,
            UPDATE_SHA256_NAME,
            UPDATE_LIGHT_ARCHIVE_NAME,
            UPDATE_LIGHT_SHA256_NAME,
            UPDATE_MANIFEST_NAME,
        )
        return {
            "tag_name": tag,
            "draft": False,
            "prerelease": False,
            "body": "",
            "html_url": final_clean,
            "assets": [{"name": n, "browser_download_url": f"{dl_base}/{n}"} for n in asset_names],
            "_via_redirect": True,
        }

    def check_for_updates(self) -> dict[str, Any]:
        with self._lock:
            if self._state["state"] in ("downloading", "ready"):
                return dict(self._state)
            self._state["state"] = "checking"
            self._state["message"] = "正在检查新版本..."
            self._state["error_detail"] = ""
        self._emit()

        snap = self.settings.current()
        current_ver = read_app_version(self.paths.root)
        current_tuple = parse_strict_semver(current_ver) or (0, 0, 0)
        fallback_note = ""

        try:
            if not is_allowed_release_url(self.release_api_url):
                raise ValueError("更新检查地址不在受信任的 GitHub 域名列表中")
            with httpx.Client(
                proxy=snap.proxy_url or None,
                timeout=20.0,
                follow_redirects=True,
                headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
                trust_env=False,
            ) as client:
                resp = client.get(self.release_api_url)
                if is_rate_limit_response(resp) and self.release_latest_page_url:
                    try:
                        data = self._fetch_latest_via_redirect(client)
                    except Exception as fb_exc:
                        fallback_note = f"\nFallback redirect failed: {type(fb_exc).__name__}: {fb_exc}"
                        resp.raise_for_status()
                else:
                    resp.raise_for_status()
                    data = resp.json()

            if not isinstance(data, dict) or data.get("draft") or data.get("prerelease"):
                with self._lock:
                    self._state.update(
                        state="up_to_date",
                        current_version=current_ver,
                        update_available=False,
                        error_detail="",
                        message=f"当前已是最新版本 (v{current_ver})",
                    )
                self._emit()
                return self.status()

            tag = str(data.get("tag_name") or "").strip()
            remote_tuple = parse_strict_semver(tag)
            if remote_tuple is None:
                with self._lock:
                    self._state.update(
                        state="up_to_date",
                        current_version=current_ver,
                        update_available=False,
                        error_detail="",
                        message=f"当前已是最新稳定版 (v{current_ver})",
                    )
                self._emit()
                return self.status()

            remote_ver = f"{remote_tuple[0]}.{remote_tuple[1]}.{remote_tuple[2]}"
            assets = {
                str(a.get("name") or ""): a
                for a in (data.get("assets") or [])
                if isinstance(a, dict)
            }
            zip_asset = assets.get(UPDATE_ARCHIVE_NAME) or {}
            sha_asset = assets.get(UPDATE_SHA256_NAME) or {}
            light_zip_asset = assets.get(UPDATE_LIGHT_ARCHIVE_NAME) or {}
            light_sha_asset = assets.get(UPDATE_LIGHT_SHA256_NAME) or {}
            man_asset = assets.get(UPDATE_MANIFEST_NAME) or {}

            digest_sha = _parse_asset_digest(zip_asset)
            light_digest_sha = _parse_asset_digest(light_zip_asset)
            via_redirect = bool(data.get("_via_redirect"))

            available = remote_tuple > current_tuple
            avail_msg = (
                f"发现新版本 v{remote_ver}（受 GitHub 接口限流暂未拉取更新日志，可点「查看发布页」查看）"
                if via_redirect
                else f"发现新版本 v{remote_ver}"
            )
            with self._lock:
                self._state.update(
                    current_version=current_ver,
                    latest_version=remote_ver,
                    update_available=available,
                    state="available" if available else "up_to_date",
                    message=avail_msg if available else f"当前已是最新版本 (v{current_ver})",
                    error_detail="",
                    release_notes=str(data.get("body") or "").strip(),
                    html_url=str(data.get("html_url") or ""),
                    download_url=str(zip_asset.get("browser_download_url") or ""),
                    sha256_url=str(sha_asset.get("browser_download_url") or ""),
                    light_download_url=str(light_zip_asset.get("browser_download_url") or ""),
                    light_sha256_url=str(light_sha_asset.get("browser_download_url") or ""),
                    light_expected_sha256=light_digest_sha,
                    manifest_url=str(man_asset.get("browser_download_url") or ""),
                    expected_sha256=digest_sha,
                )
            self._emit()
            return self.status()
        except Exception as exc:
            msg, detail = format_network_error(exc, action="检查更新")
            with self._lock:
                self._state.update(
                    state="error",
                    message=msg,
                    error_detail=f"{detail}{fallback_note}",
                    html_url=self._state.get("html_url") or GITHUB_RELEASES_PAGE_URL,
                )
            self._emit()
            return self.status()

    def cancel_download(self) -> dict[str, Any]:
        with self._lock:
            ev = self._cancel_event
        if ev is not None:
            ev.set()
        return self.status()

    def start_upgrade(self) -> dict[str, Any]:
        if (self.paths.root / ".git").exists():
            raise AppError("GIT_WORKTREE", "当前目录为 Git 源码仓库，请使用 git pull 更新。")
        ok, reason = self._can_apply()
        if not ok:
            raise AppError("UPDATE_CONFLICT", reason)

        with self._lock:
            if self._state["state"] in ("downloading", "ready"):
                return dict(self._state)
            if not self._state.get("update_available"):
                raise AppError("NO_UPDATE_AVAILABLE", "请先检查并确认存在可用的新版本。")
            dl_url = str(self._state.get("download_url") or "")
            man_url = str(self._state.get("manifest_url") or "")
            sha_url = str(self._state.get("sha256_url") or "")
            light_dl_url = str(self._state.get("light_download_url") or "")
            light_sha_url = str(self._state.get("light_sha256_url") or "")
            if not dl_url or not man_url:
                raise AppError("MISSING_RELEASE_ASSETS", "该发行版缺少完整的升级压缩包或校验清单。")
            cancel_ev = threading.Event()
            self._cancel_event = cancel_ev
            self._state["state"] = "downloading"
            self._state["progress"] = 1.0
            self._state["message"] = "正在下载升级校验清单..."
            self._state["error_detail"] = ""
        self._emit()

        threading.Thread(
            target=self._run_download_and_stage,
            args=(dl_url, sha_url, man_url, cancel_ev, light_dl_url, light_sha_url),
            name="self-updater",
            daemon=True,
        ).start()
        return self.status()

    def _download_archive_and_verify_sha(
        self,
        client: httpx.Client,
        url: str,
        dest_path: Path,
        expected_sha: str,
        *,
        label: str,
        cancel_ev: threading.Event,
    ) -> None:
        def _progress(got: int, total: int) -> None:
            pct = round(min(88.0, (got * 85.0 / total) + 3.0), 1) if total > 0 else 50.0
            got_mb = got / (1024 * 1024)
            size_txt = f"{got_mb:.1f} / {total / (1024 * 1024):.1f} MB" if total > 0 else f"{got_mb:.1f} MB"
            with self._lock:
                self._state["progress"] = pct
                self._state["message"] = f"正在下载{label} ({size_txt})..."
            self._emit()

        stream_download_verified(
            url,
            dest_path,
            client=client,
            expected_sha256=expected_sha,
            attempts=1,
            cancel_event=cancel_ev,
            cancel_message="已取消下载更新",
            on_progress=_progress,
            on_mismatch=lambda _exp, _act: ValueError(f"{label} SHA-256 校验失败"),
        )

    @staticmethod
    def _resolve_archive_sha(
        client: httpx.Client,
        sha_url: str,
        digest_sha: str,
        *,
        label: str,
        ignore_404: bool = False,
    ) -> str:
        sidecar_sha = ""
        if sha_url:
            try:
                sha_resp = client.get(sha_url)
                sha_resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                if ignore_404 and exc.response.status_code == 404:
                    sha_resp = None
                else:
                    raise
            if sha_resp is not None:
                m = _SHA256_RE.search(sha_resp.text)
                if not m:
                    raise ValueError(f"{label} .sha256 校验文件格式无效")
                sidecar_sha = m.group(1).lower()

        if sidecar_sha and digest_sha and sidecar_sha != digest_sha:
            raise ValueError(f"{label} GitHub 资产摘要与 .sha256 文件不一致")
        return sidecar_sha or digest_sha

    def _run_download_and_stage(
        self,
        dl_url: str,
        sha_url: str,
        man_url: str,
        cancel_ev: threading.Event,
        light_dl_url: str = "",
        light_sha_url: str = "",
    ) -> None:
        snap = self.settings.current()
        updates_dir = self.paths.updates_tmp_dir
        zip_path = updates_dir / UPDATE_ARCHIVE_NAME
        light_zip_path = updates_dir / UPDATE_LIGHT_ARCHIVE_NAME
        active_stage_dir: Path | None = None
        try:
            urls_to_check = [dl_url, man_url]
            for opt in (sha_url, light_dl_url, light_sha_url):
                if opt:
                    urls_to_check.append(opt)
            for u in urls_to_check:
                if not is_allowed_release_url(u):
                    raise ValueError(f"不受信任的更新资源地址：{u}")

            shutil.rmtree(updates_dir, ignore_errors=True)
            updates_dir.mkdir(parents=True, exist_ok=True)

            with self._lock:
                digest_sha = str(self._state.get("expected_sha256") or "")
                light_digest_sha = str(self._state.get("light_expected_sha256") or "")
                target_version = str(self._state.get("latest_version") or "")

            indexed_files: list[str] | None = None
            with httpx.Client(
                proxy=snap.proxy_url or None,
                timeout=httpx.Timeout(120.0, connect=20.0),
                follow_redirects=True,
                headers={"User-Agent": USER_AGENT},
                trust_env=False,
            ) as client:
                man_resp = client.get(man_url)
                man_resp.raise_for_status()
                manifest_bytes = man_resp.content
                manifest = json.loads(manifest_bytes.decode("utf-8"))
                _validate_manifest_header(manifest)

                bin_entries: list[tuple[str, str]] | None = None
                if light_dl_url:
                    with self._lock:
                        self._state["progress"] = 2.0
                        self._state["message"] = "正在校验本地 FFmpeg 组件..."
                    self._emit()
                    bin_entries = _local_bin_matches_manifest(
                        self.paths.root, manifest, cancel_ev=cancel_ev
                    )

                if light_dl_url and bin_entries:
                    light_expected_sha = self._resolve_archive_sha(
                        client,
                        light_sha_url,
                        light_digest_sha,
                        label="轻量更新包",
                        ignore_404=True,
                    )
                    if light_expected_sha:
                        light_downloaded = False
                        try:
                            self._download_archive_and_verify_sha(
                                client,
                                light_dl_url,
                                light_zip_path,
                                light_expected_sha,
                                label="轻量更新包",
                                cancel_ev=cancel_ev,
                            )
                            light_downloaded = True
                        except httpx.HTTPStatusError as exc:
                            if exc.response.status_code != 404:
                                raise
                            light_zip_path.unlink(missing_ok=True)
                            logger.info("Lightweight update archive returned 404; falling back to full archive.")
                            with self._lock:
                                self._state["progress"] = 3.0
                                self._state["message"] = "轻量更新包不可用，改用完整更新包..."
                            self._emit()

                        if light_downloaded:
                            if cancel_ev.is_set():
                                raise JobCancelledError("已取消更新")
                            with self._lock:
                                self._state["progress"] = 92.0
                                self._state["message"] = "正在解压轻量更新包并校验全部文件哈希..."
                            self._emit()
                            light_stage_dir = Path(
                                tempfile.mkdtemp(prefix="staged-light-", dir=str(updates_dir))
                            )
                            try:
                                _extract_update_zip_safely(light_zip_path, light_stage_dir)
                                light_zip_path.unlink(missing_ok=True)
                                _hydrate_staged_bin(self.paths.root, light_stage_dir, bin_entries)
                                indexed_files = verify_staged_manifest(light_stage_dir, manifest)
                                active_stage_dir = light_stage_dir
                            except (ValueError, zipfile.BadZipFile) as exc:
                                light_zip_path.unlink(missing_ok=True)
                                shutil.rmtree(light_stage_dir, ignore_errors=True)
                                logger.warning(
                                    "Lightweight update archive failed manifest check (%s); falling back to full archive.",
                                    exc,
                                )
                                with self._lock:
                                    self._state["progress"] = 3.0
                                    self._state["message"] = "轻量更新包与清单不匹配，改用完整更新包..."
                                self._emit()

                if indexed_files is None:
                    expected_sha = self._resolve_archive_sha(
                        client,
                        sha_url,
                        digest_sha,
                        label="完整更新包",
                        ignore_404=False,
                    )
                    if not expected_sha:
                        raise ValueError("缺少压缩包 SHA-256 摘要，拒绝升级")

                    self._download_archive_and_verify_sha(
                        client,
                        dl_url,
                        zip_path,
                        expected_sha,
                        label="完整更新包",
                        cancel_ev=cancel_ev,
                    )

                    if cancel_ev.is_set():
                        raise JobCancelledError("已取消更新")

                    with self._lock:
                        self._state["progress"] = 92.0
                        self._state["message"] = "正在解压并校验全部文件哈希..."
                    self._emit()

                    full_stage_dir = Path(
                        tempfile.mkdtemp(prefix="staged-full-", dir=str(updates_dir))
                    )
                    _extract_update_zip_safely(zip_path, full_stage_dir)
                    zip_path.unlink(missing_ok=True)
                    indexed_files = verify_staged_manifest(full_stage_dir, manifest)
                    active_stage_dir = full_stage_dir

            ok, reason = self._can_apply()
            if not ok:
                raise ValueError(reason)

            # Persist verified release-manifest.json with fsync so bootstrap.py
            # re-verifies every staged file's SHA-256 before overlaying!
            manifest_disk = updates_dir / UPDATE_MANIFEST_NAME
            write_bytes_atomic(manifest_disk, manifest_bytes)

            with self._lock:
                if cancel_ev.is_set():
                    raise JobCancelledError("已取消更新")
                write_json_atomic(
                    updates_dir / PENDING_UPDATE_FILE,
                    {
                        "schema": "pending_update_v2",
                        "version": target_version,
                        "staged_dir": active_stage_dir.name if active_stage_dir is not None else "staged",
                        "manifest_file": UPDATE_MANIFEST_NAME,
                        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                        "files": indexed_files,
                        "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    },
                )
                self._state.update(
                    state="ready",
                    progress=100.0,
                    message=f"v{target_version} 校验通过，正在重启完成安装...",
                )
                self._cancel_event = None
            self._emit()

            if self._on_ready_to_restart is not None:
                self._on_ready_to_restart()
        except JobCancelledError:
            shutil.rmtree(updates_dir, ignore_errors=True)
            with self._lock:
                self._cancel_event = None
                self._state.update(
                    state="available",
                    progress=0.0,
                    message="已取消下载更新",
                )
            self._emit()
        except Exception as exc:
            shutil.rmtree(updates_dir, ignore_errors=True)
            msg, detail = format_network_error(exc, action="升级")
            with self._lock:
                self._cancel_event = None
                self._state.update(
                    state="error",
                    progress=0.0,
                    message=msg,
                    error_detail=detail,
                    html_url=self._state.get("html_url") or GITHUB_RELEASES_PAGE_URL,
                )
            self._emit()


def _extract_update_zip_safely(zip_path: Path, stage_dir: Path) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = stage_dir.resolve()
    seen_casefold: set[str] = set()

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if not infos:
            raise ValueError("更新压缩包为空")
        parts_all = [Path(i.filename.replace("\\", "/")).parts for i in infos]
        strip_outer = (
            all(len(p) > 1 for p in parts_all)
            and len({p[0].lower() for p in parts_all}) == 1
            and parts_all[0][0].lower() == "jav-sub"
        )
        for info in infos:
            # Reject symlinks encoded in Unix external_attr.
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"更新压缩包不允许包含符号链接：{info.filename}")
            parts = Path(info.filename.replace("\\", "/")).parts
            if strip_outer:
                parts = parts[1:]
            rel = validate_safe_relpath("/".join(parts))
            key = rel.lower()
            if key in seen_casefold:
                raise ValueError(f"更新压缩包存在大小写冲突路径：{rel}")
            seen_casefold.add(key)

            dest = (root_resolved / Path(*rel.split("/"))).resolve()
            if not dest.is_relative_to(root_resolved):
                raise ValueError(f"更新压缩包路径越界：{info.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=512 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
