"""FastAPI application factory and REST/SSE routes for jav-sub desktop console."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from core.errors import AppError, OutputConflictError
from core.hub import build_sync_http_client, start_llama_runtime_prefetch
from core.media import SUBTITLE_EXTENSIONS
from core.paths import WorkspaceInstanceLock, WorkspacePaths, default_paths, read_app_version
from core.settings import (
    SPEC_BY_KEY,
    UI_WRITABLE_KEYS,
    VALID_PROXY_PROTOCOLS,
    VALID_SUBTITLE_MODES,
    SettingsManager,
    build_proxy_url,
    mask_secret,
    normalize_base_url,
    normalize_hf_endpoint,
    validate_proxy_host,
    validate_proxy_port,
)
from llm.transport import fetch_available_models, redact_url_credentials
from web.runtime import WebRuntime
from web.security import (
    LocalOriginSecurityMiddleware,
    open_video_with_subtitle,
    pick_native_directory,
    pick_native_folder,
    pick_native_videos,
    resolve_dropped_video_paths,
    reveal_in_folder,
)


class SubmitJobsBody(BaseModel):
    video_paths: list[str] = Field(..., min_length=1, max_length=500)
    mode: str = "zh"
    output_dir: str = ""
    max_workers: int = Field(default=4, ge=1, le=64)
    on_exists: str = "overwrite"


class PreflightJobsBody(BaseModel):
    video_paths: list[str] = Field(..., min_length=1, max_length=500)
    mode: str = "zh"
    output_dir: str = ""


class ReexportJobBody(BaseModel):
    mode: str = "zh"
    output_dir: str = ""


class RetranslateJobBody(BaseModel):
    mode: str = ""


class SettingsUpdateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    TRANSLATION_BACKEND: str | None = None
    API_KEY: str | None = None
    OPENAI_COMPATIBILITY_BASE_URL: str | None = None
    LLM_MODEL_NAME: str | None = None
    TRANSLATION_MAX_WORKERS: int | None = Field(default=None, ge=1, le=64)
    TARGET_LANG: str | None = None
    TRANSLATION_STYLE: str | None = None
    TRANSLATION_TERM_MALE: str | None = None
    TRANSLATION_TERM_FEMALE: str | None = None
    TRANSLATION_CUSTOM_GLOSSARY: str | None = None
    SUBTITLE_FILTER_VOCALISATIONS: bool | None = None
    PROXY_ENABLED: bool | None = None
    PROXY_PROTOCOL: str | None = None
    PROXY_HOST: str | None = None
    PROXY_PORT: str | int | None = None
    HF_ENDPOINT: str | None = None


class ProxyTestBody(BaseModel):
    protocol: str = "http"
    host: str = ""
    port: str | int = ""


class JobActionBody(BaseModel):
    job_id: str


class DroppedPathsBody(BaseModel):
    paths: list[str] = Field(default_factory=list)


class AutoUpdateBody(BaseModel):
    enabled: bool


class StorageCleanBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    categories: list[str] = Field(default_factory=list)
    model_item_ids: list[str] = Field(default_factory=list)


def _state_headers(epoch: int, revision: int) -> dict[str, str]:
    return {
        "X-Jobs-Epoch": str(epoch),
        "X-Jobs-Revision": str(revision),
        "Cache-Control": "no-store",
    }


def create_app(
    *,
    paths: WorkspacePaths | None = None,
    settings: SettingsManager | None = None,
    instance_lock: WorkspaceInstanceLock | None = None,
    on_restart_for_update: Callable[[], None] | None = None,
    start_background_probes: bool = True,
) -> FastAPI:
    ws = paths or default_paths()
    runtime = WebRuntime(
        paths=ws,
        settings=settings,
        instance_lock=instance_lock,
        on_restart_for_update=on_restart_for_update,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_background_probes:
            runtime.start_background_tasks()
        yield
        runtime.shutdown()

    app = FastAPI(title="jav-sub", version=read_app_version(ws.root), lifespan=lifespan)
    app.state.runtime = runtime
    app.add_middleware(LocalOriginSecurityMiddleware)

    def rt() -> WebRuntime:
        return app.state.runtime

    @app.exception_handler(OutputConflictError)
    async def _handle_conflict(_req: Request, exc: OutputConflictError) -> JSONResponse:
        return JSONResponse(
            {
                "detail": exc.user_message,
                "code": exc.code,
                "output_path": exc.output_path,
                "job_id": exc.existing_job_id,
            },
            status_code=409,
        )

    @app.exception_handler(AppError)
    async def _handle_app_error(_req: Request, exc: AppError) -> JSONResponse:
        status_map = {
            "UPDATE_IN_PROGRESS": 409,
            "UPDATE_CONFLICT": 409,
            "NO_UPDATE_AVAILABLE": 409,
            "MISSING_RELEASE_ASSETS": 409,
            "MODEL_UPDATE_IN_PROGRESS": 409,
            "MODEL_UPDATE_BLOCKED": 409,
            "MODEL_CUSTOM_CONFIG": 409,
            "STORAGE_CLEANUP_IN_PROGRESS": 409,
            "STORAGE_CLEANUP_BLOCKED": 409,
            "GIT_WORKTREE": 409,
            "API_KEY_MISSING": 400,
            "MODEL_NAME_MISSING": 400,
            "MODELS_FETCH_FAILED": 502,
            "MODELS_INVALID_RESPONSE": 502,
            "INVALID_MODE": 400,
            "INVALID_SRT": 400,
            "NO_TRANSLATION_IN_ARCHIVE": 400,
            "EMPTY_ARCHIVE": 400,
            "JOB_NOT_DONE": 409,
            "CORRUPT_GENERATION": 409,
            "TARGET_EXISTS": 409,
            "SRT_NOT_FOUND": 404,
        }
        return JSONResponse(
            {"detail": exc.user_message, "code": exc.code},
            status_code=status_map.get(exc.code, 500),
        )

    # --- Config & Settings Routes --------------------------------------------

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        r = rt()
        snap = r.settings.current()
        return {
            "version": read_app_version(r.paths.root),
            "epoch": r.store.epoch,
            "revision": r.store.current_revision(),
            "file_error": r.settings.file_error,
            "issues": [
                {"key": i.key, "raw": i.raw_value, "message": i.message}
                for i in snap.issues
            ],
            "recent_logs": r.event_bus.recent_logs(),
        }

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        r = rt()
        snap = r.settings.current()
        host = snap.raw("PROXY_HOST").strip()
        port = snap.raw("PROXY_PORT").strip()
        api_key = snap.raw("API_KEY").strip()
        return {
            "translation_backend": snap.translation_backend,
            "has_api_key": bool(api_key),
            "api_key_preview": mask_secret(api_key),
            "base_url": snap.raw("OPENAI_COMPATIBILITY_BASE_URL") or "https://openrouter.ai/api/v1",
            "model": snap.raw("LLM_MODEL_NAME"),
            "max_workers": int(snap.get("TRANSLATION_MAX_WORKERS", 4)),
            "target_lang": snap.target_lang,
            "translation_style": snap.translation_style,
            "term_male": snap.term_male,
            "term_female": snap.term_female,
            "custom_glossary": snap.glossary,
            "filter_vocalisations": snap.filter_vocalisations,
            "proxy_enabled": bool(host and port),
            "proxy_protocol": snap.get("PROXY_PROTOCOL", "http"),
            "proxy_host": host,
            "proxy_port": port,
            "hf_endpoint": snap.raw("HF_ENDPOINT"),
        }

    @app.post("/api/settings")
    async def post_settings(body: SettingsUpdateBody) -> dict[str, Any]:
        r = rt()
        prev_snap = r.settings.current()
        updates: dict[str, Any] = {}

        if body.TRANSLATION_BACKEND is not None:
            if body.TRANSLATION_BACKEND not in SPEC_BY_KEY["TRANSLATION_BACKEND"].choices:
                raise HTTPException(400, f"不支持的翻译后端：{body.TRANSLATION_BACKEND}")
            updates["TRANSLATION_BACKEND"] = body.TRANSLATION_BACKEND
        for key in ("API_KEY", "LLM_MODEL_NAME", "TARGET_LANG"):
            val = getattr(body, key)
            if val is not None and val.strip():
                updates[key] = val.strip()
        if body.OPENAI_COMPATIBILITY_BASE_URL is not None and body.OPENAI_COMPATIBILITY_BASE_URL.strip():
            try:
                updates["OPENAI_COMPATIBILITY_BASE_URL"] = normalize_base_url(body.OPENAI_COMPATIBILITY_BASE_URL)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        if body.TRANSLATION_MAX_WORKERS is not None:
            updates["TRANSLATION_MAX_WORKERS"] = str(body.TRANSLATION_MAX_WORKERS)
        for key, label, single_line in (
            ("TRANSLATION_STYLE", "翻译风格提示词", False),
            ("TRANSLATION_TERM_MALE", "男性默认部位译词", True),
            ("TRANSLATION_TERM_FEMALE", "女性默认部位译词", True),
            ("TRANSLATION_CUSTOM_GLOSSARY", "自定义术语表", False),
            ("HF_ENDPOINT", "HF 镜像地址", True),
        ):
            raw_val = getattr(body, key)
            if raw_val is not None:
                cleaned = (
                    " ".join(raw_val.split())
                    if single_line
                    else raw_val.replace("\r\n", "\n").replace("\r", "\n").strip()
                )
                max_len = SPEC_BY_KEY[key].maximum
                if max_len is not None and len(cleaned) > int(max_len):
                    raise HTTPException(400, f"{label}不能超过 {int(max_len)} 字")
                updates[key] = cleaned
        if body.SUBTITLE_FILTER_VOCALISATIONS is not None:
            updates["SUBTITLE_FILTER_VOCALISATIONS"] = "1" if body.SUBTITLE_FILTER_VOCALISATIONS else "0"

        if body.PROXY_ENABLED is False:
            updates["PROXY_HOST"] = ""
            updates["PROXY_PORT"] = ""
        elif (
            body.PROXY_ENABLED is True
            or body.PROXY_PROTOCOL is not None
            or body.PROXY_HOST is not None
            or body.PROXY_PORT is not None
        ):
            proto = (body.PROXY_PROTOCOL or prev_snap.get("PROXY_PROTOCOL", "http")).strip().lower()
            if proto not in VALID_PROXY_PROTOCOLS:
                raise HTTPException(400, f"不支持的代理协议：{proto}")
            try:
                host = validate_proxy_host(
                    body.PROXY_HOST if body.PROXY_HOST is not None else prev_snap.raw("PROXY_HOST")
                )
                port = validate_proxy_port(
                    body.PROXY_PORT if body.PROXY_PORT is not None else prev_snap.raw("PROXY_PORT")
                )
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            if body.PROXY_ENABLED is True and (not host or not port):
                raise HTTPException(400, "启用代理时请完整填写代理地址与端口")
            updates["PROXY_PROTOCOL"] = proto
            updates["PROXY_HOST"] = host
            updates["PROXY_PORT"] = port

        disallowed = set(updates.keys()) - UI_WRITABLE_KEYS
        if disallowed:
            raise HTTPException(400, f"不允许通过网页修改配置项：{sorted(disallowed)}")
        if not updates:
            return await get_settings()

        try:
            new_snap = r.settings.save(updates)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

        if prev_snap.translation_backend == "llamacpp" and new_snap.translation_backend != "llamacpp":
            gpu_snap = r.gpu.status_snapshot()
            if not (gpu_snap["busy"] and gpu_snap["owner"] == "llm"):
                await asyncio.to_thread(r.runner.llama_server.shutdown)
        elif new_snap.translation_backend == "llamacpp":
            start_llama_runtime_prefetch(r.paths, new_snap, r.event_bus)

        r.model_updater.refresh_local_status(
            allow_compute_hash=True,
            max_sync_hash_bytes=64 * 1024 * 1024,
            emit=True,
        )
        return await get_settings()

    @app.post("/api/proxy/test")
    async def test_proxy(body: ProxyTestBody) -> dict[str, Any]:
        r = rt()
        proto = body.protocol.strip().lower()
        if proto not in VALID_PROXY_PROTOCOLS:
            raise HTTPException(400, f"不支持的代理协议：{proto}")
        try:
            host = validate_proxy_host(body.host)
            port = validate_proxy_port(body.port)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not host or not port:
            raise HTTPException(400, "请先完整填写代理地址与端口")

        probe_snap = r.settings.current().with_overrides(
            PROXY_PROTOCOL=proto,
            PROXY_HOST=host,
            PROXY_PORT=port,
        )
        probe_url = normalize_hf_endpoint(probe_snap.raw("HF_ENDPOINT")) + "/api/whoami-v2"
        proxy_url = build_proxy_url(proto, host, port)

        def _probe() -> tuple[bool, str]:
            import time

            t0 = time.perf_counter()
            try:
                with build_sync_http_client(probe_snap, timeout_s=12.0) as client:
                    resp = client.get(probe_url)
                    # 200 or 401 on /api/whoami-v2 both prove TLS + HTTP reachability to HuggingFace.
                    if resp.status_code in (200, 401):
                        ms = int((time.perf_counter() - t0) * 1000)
                        return (True, f"连接成功 ({ms} ms)")
                    return (False, f"远端返回 HTTP {resp.status_code}")
            except Exception as exc:
                return (False, redact_url_credentials(str(exc))[:180])

        ok, detail = await asyncio.to_thread(_probe)
        if ok:
            try:
                r.settings.save(
                    {"PROXY_PROTOCOL": proto, "PROXY_HOST": host, "PROXY_PORT": port}
                )
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        return {"ok": ok, "proxy": proxy_url, "message": detail}

    @app.get("/api/models")
    async def get_models(base_url: str = Query(default="")) -> dict[str, Any]:
        snap = rt().settings.current()
        try:
            models = await asyncio.to_thread(
                fetch_available_models,
                snap,
                base_url_override=base_url,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"models": models}

    @app.get("/api/model-requirements")
    async def get_model_requirements(probe_cuda: bool = Query(default=True)) -> dict[str, Any]:
        return await asyncio.to_thread(
            rt().model_readiness, include_cuda_probe=probe_cuda
        )

    # --- Jobs & GPU Routes ---------------------------------------------------

    @app.get("/api/jobs")
    async def list_jobs(response: Response) -> dict[str, Any]:
        r = rt()
        jobs, epoch, rev = r.store.list_jobs()
        for k, v in _state_headers(epoch, rev).items():
            response.headers[k] = v
        return {"jobs": jobs, "pausing": r.is_pausing(), "epoch": epoch, "revision": rev}

    @app.post("/api/jobs/pause-all")
    async def pause_all_jobs(response: Response) -> dict[str, Any]:
        res = rt().pause_all_jobs()
        for k, v in _state_headers(res["epoch"], res["revision"]).items():
            response.headers[k] = v
        return res

    @app.post("/api/jobs/resume-all")
    async def resume_all_jobs(response: Response) -> dict[str, Any]:
        res = rt().resume_all_jobs()
        for k, v in _state_headers(res["epoch"], res["revision"]).items():
            response.headers[k] = v
        return res

    @app.post("/api/jobs/preflight")
    async def preflight_jobs(body: PreflightJobsBody) -> dict[str, Any]:
        if body.mode not in VALID_SUBTITLE_MODES:
            raise HTTPException(400, f"无效的字幕输出模式：{body.mode}")
        cleaned_paths: list[Path] = []
        for raw_p in body.video_paths:
            p = Path(raw_p.strip()).expanduser()
            if not p.is_file():
                raise HTTPException(400, f"文件不存在：{raw_p}")
            cleaned_paths.append(p.resolve())
        out_dir = body.output_dir.strip()
        if out_dir:
            out_p = Path(out_dir).expanduser()
            if out_p.is_file():
                raise HTTPException(400, f"输出目录不能是已有文件：{out_dir}")
        return await asyncio.to_thread(
            rt().preflight_jobs,
            cleaned_paths,
            mode=body.mode,
            output_dir=out_dir,
        )

    @app.post("/api/jobs")
    async def create_jobs(body: SubmitJobsBody, response: Response) -> dict[str, Any]:
        if body.mode not in VALID_SUBTITLE_MODES:
            raise HTTPException(400, f"无效的字幕输出模式：{body.mode}")
        r = rt()
        cleaned_paths: list[Path] = []
        for raw_p in body.video_paths:
            p = Path(raw_p.strip()).expanduser()
            if not p.is_file():
                raise HTTPException(400, f"文件不存在：{raw_p}")
            cleaned_paths.append(p.resolve())

        out_dir = body.output_dir.strip()
        if out_dir:
            out_p = Path(out_dir).expanduser()
            if out_p.is_file():
                raise HTTPException(400, f"输出目录不能是已有文件：{out_dir}")

        try:
            res = r.submit_user_paths(
                cleaned_paths,
                mode=body.mode,
                output_dir=out_dir,
                max_workers=body.max_workers,
                on_exists=body.on_exists,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        for k, v in _state_headers(int(res["epoch"]), int(res["revision"])).items():
            response.headers[k] = v
        return res

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str, response: Response) -> dict[str, Any]:
        job, is_tomb, epoch, rev = rt().store.get_job(job_id)
        for k, v in _state_headers(epoch, rev).items():
            response.headers[k] = v
        if job is not None:
            return job
        if is_tomb:
            raise HTTPException(status_code=410, detail="该任务已被删除")
        raise HTTPException(status_code=404, detail="找不到该任务")

    @app.get("/api/jobs/{job_id}/subtitles")
    async def get_job_subtitles(job_id: str, response: Response) -> dict[str, Any]:
        payload, is_tomb, epoch, rev = await asyncio.to_thread(rt().get_job_subtitles, job_id)
        for k, v in _state_headers(epoch, rev).items():
            response.headers[k] = v
        if payload is not None:
            return payload
        if is_tomb:
            raise HTTPException(status_code=410, detail="该任务已被删除")
        raise HTTPException(status_code=404, detail="找不到该任务")

    @app.delete("/api/jobs/{job_id}")
    async def remove_or_cancel_job(job_id: str, response: Response) -> dict[str, Any]:
        try:
            res = rt().cancel_or_delete_job(job_id)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        for k, v in _state_headers(res["epoch"], res["revision"]).items():
            response.headers[k] = v
        if res["action"] == "missing":
            raise HTTPException(404, "找不到该任务")
        return res

    @app.delete("/api/jobs")
    async def clear_finished_jobs(response: Response) -> dict[str, Any]:
        r = rt()
        removed, rev = r.clear_finished()
        for k, v in _state_headers(r.store.epoch, rev).items():
            response.headers[k] = v
        return {"removed": removed, "epoch": r.store.epoch, "revision": rev}

    @app.post("/api/jobs/{job_id}/move-next")
    async def move_job_next(job_id: str, response: Response) -> dict[str, Any]:
        r = rt()
        try:
            updated = r.move_job_next(job_id)
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        for k, v in _state_headers(r.store.epoch, int(updated["revision"])).items():
            response.headers[k] = v
        return updated

    @app.post("/api/jobs/{job_id}/retry")
    async def retry_job(job_id: str, response: Response) -> dict[str, Any]:
        r = rt()
        try:
            updated = r.retry_job(job_id)
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        for k, v in _state_headers(r.store.epoch, int(updated["revision"])).items():
            response.headers[k] = v
        return updated

    @app.post("/api/jobs/{job_id}/reexport")
    async def reexport_job(job_id: str, body: ReexportJobBody) -> dict[str, Any]:
        if body.mode not in VALID_SUBTITLE_MODES:
            raise HTTPException(400, f"无效的字幕输出模式：{body.mode}")
        r = rt()
        try:
            return await asyncio.to_thread(
                r.reexport_job,
                job_id,
                mode=body.mode,
                output_dir=body.output_dir,
            )
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/jobs/{job_id}/retranslate")
    async def retranslate_job(job_id: str, body: RetranslateJobBody, response: Response) -> dict[str, Any]:
        if body.mode and body.mode not in ("zh", "bilingual"):
            raise HTTPException(400, f"重新翻译仅支持译文或双语模式：{body.mode}")
        r = rt()
        try:
            res = await asyncio.to_thread(r.retranslate_job, job_id, mode=body.mode)
        except KeyError as exc:
            raise HTTPException(404, "找不到该任务") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        for k, v in _state_headers(int(res["epoch"]), int(res["revision"])).items():
            response.headers[k] = v
        return res

    @app.get("/api/gpu-state")
    async def get_gpu_state() -> dict[str, Any]:
        return rt().gpu.status_snapshot()

    @app.post("/api/gpu-cleanup/retry")
    async def retry_gpu_cleanup() -> dict[str, Any]:
        return await asyncio.to_thread(rt().gpu.retry_cleanup)

    # --- Native File Picker & Explorer/Player Routes -------------------------

    @app.post("/api/pick-files")
    async def api_pick_files() -> dict[str, Any]:
        paths_list = await asyncio.to_thread(pick_native_videos)
        return {"paths": paths_list}

    @app.post("/api/pick-folder")
    async def api_pick_folder() -> dict[str, Any]:
        paths_list = await asyncio.to_thread(pick_native_folder)
        return {"paths": paths_list}

    @app.post("/api/pick-output-dir")
    async def api_pick_output_dir() -> dict[str, Any]:
        selected = await asyncio.to_thread(pick_native_directory, "选择字幕保存目录")
        return {"path": selected}

    @app.post("/api/resolve-dropped")
    async def api_resolve_dropped(body: DroppedPathsBody) -> dict[str, Any]:
        paths_list = await asyncio.to_thread(resolve_dropped_video_paths, body.paths)
        return {"paths": paths_list}

    @app.post("/api/open-video")
    async def api_open_video(body: JobActionBody) -> dict[str, Any]:
        job, _, _, _ = rt().store.get_job(body.job_id)
        if job is None:
            raise HTTPException(404, "找不到对应任务")
        vpath = Path(job["video_path"])
        if str(job.get("job_kind") or "") == "srt" or vpath.suffix.lower() in SUBTITLE_EXTENSIONS:
            raise HTTPException(400, "纯字幕翻译任务没有关联的视频文件可播放")
        spath = Path(job["output_path"])
        try:
            await asyncio.to_thread(open_video_with_subtitle, vpath, spath)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"ok": True}

    @app.post("/api/open-folder")
    async def api_open_folder(body: JobActionBody) -> dict[str, Any]:
        job, _, _, _ = rt().store.get_job(body.job_id)
        if job is None:
            raise HTTPException(404, "找不到对应任务")
        spath = Path(job["output_path"])
        target = spath if spath.exists() else Path(job["video_path"])
        try:
            await asyncio.to_thread(reveal_in_folder, target)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"ok": True}

    # --- Online Self-Updater Routes ------------------------------------------

    @app.get("/api/update/status")
    async def api_update_status() -> dict[str, Any]:
        return rt().updater.status()

    @app.post("/api/update/check")
    async def api_update_check() -> dict[str, Any]:
        return await asyncio.to_thread(rt().updater.check_for_updates)

    @app.post("/api/update/start")
    async def api_update_start() -> dict[str, Any]:
        return rt().start_software_update()

    @app.post("/api/update/cancel")
    async def api_update_cancel() -> dict[str, Any]:
        return rt().updater.cancel_download()

    @app.post("/api/update/auto-check")
    async def api_update_auto_check(body: AutoUpdateBody) -> dict[str, Any]:
        r = rt()
        try:
            r.settings.save({"JAV_SUB_DISABLE_UPDATE_CHECK": "0" if body.enabled else "1"})
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return r.updater.status()

    # --- Opt-in ASR Model Update Routes --------------------------------------

    @app.get("/api/model-update/status")
    async def api_model_update_status() -> dict[str, Any]:
        return await asyncio.to_thread(
            rt().model_updater.status,
            refresh=True,
            allow_compute_hash=True,
        )

    @app.post("/api/model-update/check")
    async def api_model_update_check() -> dict[str, Any]:
        return await asyncio.to_thread(rt().model_updater.check_hf_latest)

    @app.post("/api/model-update/start")
    async def api_model_update_start() -> dict[str, Any]:
        return rt().start_model_update()

    @app.post("/api/model-update/cancel")
    async def api_model_update_cancel() -> dict[str, Any]:
        return rt().model_updater.cancel_update()

    @app.post("/api/model-update/dismiss")
    async def api_model_update_dismiss() -> dict[str, Any]:
        return rt().model_updater.dismiss_current_update()

    # --- Storage Summary & Cleanup Routes ------------------------------------

    @app.get("/api/storage/summary")
    async def api_storage_summary() -> dict[str, Any]:
        return await asyncio.to_thread(rt().storage_summary)

    @app.post("/api/storage/clean")
    async def api_storage_clean(body: StorageCleanBody) -> dict[str, Any]:
        try:
            return rt().start_storage_cleanup(body.categories, body.model_item_ids)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/storage/open-models")
    async def api_storage_open_models() -> dict[str, Any]:
        models_dir = rt().paths.models_dir
        models_dir.mkdir(parents=True, exist_ok=True)
        try:
            await asyncio.to_thread(reveal_in_folder, models_dir)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"ok": True}

    # --- SSE Event Stream ----------------------------------------------------

    @app.get("/api/events")
    async def api_events(request: Request) -> StreamingResponse:
        r = rt()
        loop = asyncio.get_running_loop()
        queue, unsubscribe = r.event_bus.subscribe_async(loop)

        async def _stream():
            try:
                jobs, epoch, rev = r.store.list_jobs()
                init_payload = {
                    "kind": "init",
                    "epoch": epoch,
                    "revision": rev,
                    "jobs": jobs,
                    "pausing": r.is_pausing(),
                    "gpu": r.gpu.status_snapshot(),
                    "update": r.updater.status(),
                    "model_update": r.model_updater.status(refresh=True),
                    "storage": r.storage_status(),
                }
                yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"

                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                unsubscribe()

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # --- Static Assets & SPA -------------------------------------------------

    assets_dir = ws.root / "src" / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    static_dir = Path(__file__).resolve().parent / "static"
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

    return app
