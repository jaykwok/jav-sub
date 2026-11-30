"""Managed local `llama-server` lifecycle coordinated with `GpuCoordinator`."""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from core.errors import AppError, FatalCudaError, JobCancelledError, format_exit_code
from core.gpu import GpuCoordinator, terminate_process_tree
from core.hub import ensure_llama_runtime, resolve_gguf_files
from core.paths import WorkspacePaths
from core.settings import ConfigSnapshot
from llm.vram import LlamaVramPlan, plan_llama_vram

logger = logging.getLogger(__name__)


def _no_window_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _pick_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass(frozen=True)
class LocalServerEndpoint:
    base_url: str
    model_path: Path
    plan: LlamaVramPlan


class LlamaServerManager:
    """Starts, shares, retires, and stops the managed local CUDA `llama-server`."""

    def __init__(self, paths: WorkspacePaths, gpu: GpuCoordinator) -> None:
        self.paths = paths
        self.gpu = gpu
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._endpoint: LocalServerEndpoint | None = None
        self._config_key: tuple[Any, ...] | None = None
        self._retiring: bool = False
        self.gpu.register_evict_hook("llm", self.shutdown)

    def mark_retiring_after_cancel(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._retiring = True
                self.gpu.set_llm_draining(True)

    def shutdown(self) -> bool:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._endpoint = None
            self._config_key = None
            self._retiring = False
        if proc is None or proc.poll() is not None:
            self.gpu.set_llm_draining(False)
            return True

        stopped = terminate_process_tree(proc, timeout_s=6.0)
        if not stopped and proc.poll() is None:
            self.gpu.record_stuck_process("llm", proc)
            return False
        self.gpu.set_llm_draining(False)
        return True

    def ensure_running(
        self,
        snapshot: ConfigSnapshot,
        *,
        cancel_event: threading.Event | None = None,
    ) -> LocalServerEndpoint:
        """Resolve runtime & GGUF weights and return a healthy local `llama-server` endpoint."""
        runtime_dir = ensure_llama_runtime(
            self.paths,
            snapshot,
            require_ggml_dlls=False,
            cancel_event=cancel_event,
        )
        server_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        explicit_srv = snapshot.raw("LLAMACPP_SERVER_PATH", "").strip()
        if explicit_srv and Path(explicit_srv).expanduser().is_file():
            server_exe = Path(explicit_srv).expanduser().resolve()
        else:
            server_exe = (runtime_dir / server_name).resolve()
        if not server_exe.is_file():
            raise AppError("LLAMACPP_MISSING", f"未找到 llama-server 可执行文件：{server_exe}")

        (model_path,) = resolve_gguf_files(
            self.paths,
            snapshot,
            str(snapshot.get("LLAMACPP_MODEL_REPO")),
            (str(snapshot.get("LLAMACPP_MODEL_FILE")),),
            (snapshot.raw("LLAMACPP_GGUF_PATH"),),
            cancel_event=cancel_event,
        )

        desired_key = (
            str(server_exe),
            str(model_path),
            snapshot.get("LLAMACPP_CTX_SIZE"),
            snapshot.get("LLAMACPP_PARALLEL"),
            snapshot.get("LLAMACPP_N_GPU_LAYERS"),
        )

        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and not self._retiring
                and self._endpoint is not None
                and self._config_key == desired_key
            ):
                return self._endpoint

        if not self.shutdown():
            raise AppError(
                "GPU_CLEANUP_PENDING",
                "旧的本地翻译服务尚未退出，请点击顶部「重试清理」后再试。",
            )

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任务已取消")

        plan = plan_llama_vram(model_path, snapshot)
        port = _pick_ephemeral_port()
        ngl = int(snapshot.get("LLAMACPP_N_GPU_LAYERS", 999))

        cmd = [
            str(server_exe),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-m",
            str(model_path),
            "-ngl",
            str(ngl),
            "-c",
            str(plan.total_ctx),
            "-np",
            str(plan.parallel),
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--kv-unified",
            "--no-webui",
        ]

        env = dict(os.environ)
        env["LLAMA_ARG_FIT"] = "off"
        env["PATH"] = str(server_exe.parent) + os.pathsep + env.get("PATH", "")

        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.paths.logs_dir / "llamacpp_server.log"
        log_fh = log_path.open("a", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=log_fh,
                text=True,
                encoding="utf-8",
                env=env,
                **_no_window_kwargs(),
            )
        finally:
            log_fh.close()

        base_url = f"http://127.0.0.1:{port}"
        startup_timeout = float(snapshot.get("LLAMACPP_STARTUP_TIMEOUT_S", 300.0))
        deadline = time.monotonic() + startup_timeout

        try:
            with httpx.Client(timeout=2.0, trust_env=False) as client:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise JobCancelledError("任务已取消")
                    rc = proc.poll()
                    if rc is not None:
                        raise FatalCudaError(
                            f"本地翻译引擎启动失败（退出码 {format_exit_code(rc)}），请检查显存占用与 logs/llamacpp_server.log。"
                        )
                    if time.monotonic() >= deadline:
                        raise AppError(
                            "LLAMACPP_STARTUP_TIMEOUT",
                            f"本地翻译引擎加载超时（>{startup_timeout:.0f}s）。",
                        )
                    try:
                        resp = client.get(f"{base_url}/health")
                        if resp.status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.25)
        except BaseException:
            terminate_process_tree(proc, timeout_s=5.0)
            raise

        endpoint = LocalServerEndpoint(
            base_url=base_url,
            model_path=model_path,
            plan=plan,
        )
        with self._lock:
            self._proc = proc
            self._endpoint = endpoint
            self._config_key = desired_key
            self._retiring = False
            self.gpu.set_llm_draining(False)
        return endpoint
