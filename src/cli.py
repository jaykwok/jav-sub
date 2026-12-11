"""First-class headless CLI (`run`, `doctor`, `config`) with `--json` output."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
from pathlib import Path
from typing import Any

from core.events import EventBus
from core.gpu import probe_nvidia_gpus
from core.hub import check_gguf_ready, check_llama_runtime_ready
from core.media import find_media_tool
from core.model_updater import inspect_local_asr_pair
from core.paths import WorkspaceInstanceLock, WorkspacePaths, default_paths, read_app_version
from core.settings import (
    SPEC_BY_KEY,
    VALID_SUBTITLE_MODES,
    VALID_TRANSLATION_BACKENDS,
    SettingsManager,
    mask_secret,
)
from core.store import JobStore, NewJobRequest
from pipeline.runner import PipelineRunner


def build_doctor_report(paths: WorkspacePaths, settings: SettingsManager) -> dict[str, Any]:
    snap = settings.current()
    ffmpeg_ok = False
    ffmpeg_path = ""
    ffprobe_ok = False
    try:
        ffmpeg_path = str(find_media_tool("ffmpeg", paths))
        ffmpeg_ok = True
    except Exception:
        pass
    try:
        find_media_tool("ffprobe", paths)
        ffprobe_ok = True
    except Exception:
        pass

    gpus = probe_nvidia_gpus()
    runtime_ok, runtime_reason = check_llama_runtime_ready(paths, snap)
    asr_ready = inspect_local_asr_pair(paths, snap, allow_compute_hash=False) is not None
    llm_ready, _ = check_gguf_ready(
        paths,
        str(snap.get("LLAMACPP_MODEL_REPO")),
        (str(snap.get("LLAMACPP_MODEL_FILE")),),
        (snap.raw("LLAMACPP_GGUF_PATH"),),
    )

    min_vram = 8000 if snap.translation_backend == "llamacpp" else int(snap.get("ASR_MIN_PHYSICAL_VRAM_MB", 4096))
    gpu_ok = bool(gpus) and gpus[0].total_mb >= int(snap.get("ASR_MIN_PHYSICAL_VRAM_MB", 4096))

    return {
        "ok": bool(ffmpeg_ok and ffprobe_ok and gpu_ok and not settings.file_error),
        "version": read_app_version(paths.root),
        "ffmpeg": {"ok": ffmpeg_ok and ffprobe_ok, "path": ffmpeg_path},
        "cuda": {
            "ok": gpu_ok,
            "recommended_vram_mb": min_vram,
            "devices": [
                {
                    "index": g.index,
                    "name": g.name,
                    "total_mb": g.total_mb,
                    "free_mb": g.free_mb,
                    "driver_version": g.driver_version,
                }
                for g in gpus
            ],
        },
        "models": {
            "llama_cpp_runtime_ready": runtime_ok,
            "llama_cpp_runtime_missing_reason": runtime_reason or "",
            "asr_gguf_ready": asr_ready,
            "local_llm_gguf_ready": llm_ready,
        },
        "config": {
            "file": str(paths.config_file),
            "file_error": settings.file_error,
            "issues": [
                {"key": iss.key, "raw": iss.raw_value, "message": iss.message}
                for iss in snap.issues
            ],
        },
    }


def run_cli(argv: list[str], *, paths: WorkspacePaths | None = None) -> int:
    ws = paths or default_paths()
    ws.ensure_runtime_dirs()
    settings = SettingsManager(ws)

    parser = argparse.ArgumentParser(prog="jav-sub", description="jav-sub 日语字幕生成与翻译命令行")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="无头处理一个或多个视频并导出 SRT 字幕")
    p_run.add_argument("videos", nargs="+", help="输入视频文件路径")
    p_run.add_argument("--mode", choices=VALID_SUBTITLE_MODES, default="zh", help="字幕输出模式")
    p_run.add_argument("--output-dir", default="", help="输出目录（默认保存到视频所在目录）")
    p_run.add_argument("--backend", choices=VALID_TRANSLATION_BACKENDS, default="", help="覆盖翻译后端")
    p_run.add_argument("--target-lang", default="", help="覆盖目标语言")
    p_run.add_argument("--max-workers", type=int, default=0, help="API 并发请求数")
    p_run.add_argument("--json", action="store_true", dest="json_output", help="输出结构化 JSONL 事件")

    p_doc = sub.add_parser("doctor", help="检查本机运行环境、CUDA、FFmpeg 与模型就绪状态")
    p_doc.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 诊断结果")

    p_cfg = sub.add_parser("config", help="查看、校验或修改持久化配置")
    p_cfg.add_argument("action", choices=("show", "validate", "set"), nargs="?", default="show")
    p_cfg.add_argument("pairs", nargs="*", help="KEY=VALUE 配置赋值（仅用于 config set）")
    p_cfg.add_argument("--json", action="store_true", dest="json_output", help="输出 JSON 格式")

    args = parser.parse_args(argv)

    if args.subcommand == "doctor":
        report = build_doctor_report(ws, settings)
        if args.json_output:
            sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        else:
            print(f"jav-sub v{report['version']} 环境自检")
            print(f"  FFmpeg / FFprobe : {'正常' if report['ffmpeg']['ok'] else '缺失'}")
            devs = report["cuda"]["devices"]
            if devs:
                d0 = devs[0]
                print(f"  NVIDIA GPU       : {d0['name']} ({d0['total_mb']} MiB, 空闲 {d0['free_mb']} MiB)")
            else:
                print("  NVIDIA GPU       : 未检测到可用 CUDA 显卡")
            m = report["models"]
            print(f"  CUDA 推理运行库  : {'已就绪' if m['llama_cpp_runtime_ready'] else '首次使用时自动下载'}")
            print(f"  MOSS 识别模型    : {'已就绪' if m['asr_gguf_ready'] else '首次转录时自动下载'}")
            print(f"  Hy-MT3 翻译模型  : {'已就绪' if m['local_llm_gguf_ready'] else '首次本地翻译时自动下载'}")
            if report["config"]["file_error"]:
                print(f"  配置文件错误     : {report['config']['file_error']}")
            for iss in report["config"]["issues"]:
                print(f"  [WARN] {iss['key']}={iss['raw']!r}: {iss['message']}")
        return 0 if report["ok"] else 3

    if args.subcommand == "config":
        if args.action == "set":
            if not args.pairs:
                print("用法: jav-sub config set KEY=VALUE ...", file=sys.stderr)
                return 2
            updates: dict[str, str] = {}
            for pair in args.pairs:
                if "=" not in pair:
                    print(f"无效的 KEY=VALUE 参数: {pair}", file=sys.stderr)
                    return 2
                k, v = pair.split("=", 1)
                updates[k.strip()] = v.strip()
            try:
                snap = settings.save(updates)
            except ValueError as exc:
                print(str(exc), file=sys.stderr)
                return 2
        else:
            snap = settings.current()

        view = {
            spec.key: (mask_secret(snap.raw(spec.key)) if spec.secret else snap.get(spec.key))
            for spec in SPEC_BY_KEY.values()
        }
        payload = {
            "ok": not bool(settings.file_error) and not bool(snap.issues),
            "file_error": settings.file_error,
            "issues": [
                {"key": iss.key, "raw": iss.raw_value, "message": iss.message}
                for iss in snap.issues
            ],
            "settings": view,
        }
        if args.json_output:
            sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        else:
            if args.action == "validate":
                if payload["ok"]:
                    print("配置校验通过。")
                else:
                    if settings.file_error:
                        print(f"[ERROR] {settings.file_error}")
                    for iss in payload["issues"]:
                        print(f"[WARN] {iss['key']}={iss['raw']!r}: {iss['message']}")
            else:
                for k, v in view.items():
                    print(f"{k}={v}")
        return 0 if not settings.file_error else 2

    # subcommand == "run"
    snap = settings.current()
    backend = args.backend or snap.translation_backend
    target_lang = args.target_lang or snap.target_lang
    workers = args.max_workers if args.max_workers > 0 else int(snap.get("TRANSLATION_MAX_WORKERS", 4))

    bus = EventBus()
    if args.json_output:
        bus.subscribe_sync(
            lambda ev: sys.stdout.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")
            or sys.stdout.flush()
        )
    else:
        bus.subscribe_sync(
            lambda ev: print(ev.message, flush=True) if ev.kind == "log" and ev.message else None
        )

    instance_lock = WorkspaceInstanceLock(ws)
    instance_lock.acquire()
    store: JobStore | None = None
    runner: PipelineRunner | None = None
    prev_sigint = signal.getsignal(signal.SIGINT)

    exit_code = 0
    results = []
    try:
        store = JobStore(
            ws.web_db_path,
            recover_interrupted=instance_lock.active_peer_count() == 0,
        )
        runner = PipelineRunner(ws, settings, store, event_bus=bus)
        cancel_ev = threading.Event()
        signal.signal(signal.SIGINT, lambda *_a: cancel_ev.set())
        reqs = [
            NewJobRequest(
                video_path=Path(v),
                output_dir=args.output_dir,
                mode=args.mode,
                target_lang=target_lang,
                backend=backend,
                max_workers=workers,
            )
            for v in args.videos
        ]
        for req in reqs:
            if cancel_ev.is_set():
                exit_code = 130
                break
            claimed = store.submit_and_start(req)
            res = runner.execute_job(str(claimed["job_id"]), cancel_event=cancel_ev, claimed_job=claimed)
            if res is not None:
                results.append(res.__dict__)
                if res.status == "cancelled":
                    exit_code = 130
                    break
                if res.status != "done":
                    exit_code = 4
        if args.json_output:
            sys.stdout.write(
                json.dumps({"kind": "summary", "ok": exit_code == 0, "results": results}, ensure_ascii=False)
                + "\n"
            )
            sys.stdout.flush()
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        failed_ids: set[str] = set()
        can_sweep = False
        if runner is not None:
            runner.shutdown()
        if store is not None:
            try:
                failed_ids = store.failed_job_ids()
                can_sweep = True
            except Exception:
                pass
            store.close()
        instance_lock.release(preserve_job_ids=failed_ids, sweep_tmp=can_sweep)

    return exit_code
