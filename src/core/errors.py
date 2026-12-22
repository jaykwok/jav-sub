"""Structured application errors, cancellation, and fatal CUDA failure detection."""

from __future__ import annotations

import httpx


class JobCancelledError(Exception):
    """Raised when a job or stage is cooperatively cancelled."""


class AppError(RuntimeError):
    """Structured error carrying an API/CLI error code and user-facing Chinese message."""

    def __init__(
        self,
        code: str,
        user_message: str,
        *,
        detail: str = "",
        retryable: bool = False,
    ) -> None:
        super().__init__(user_message if not detail else f"{user_message} ({detail})")
        self.code = code
        self.user_message = user_message
        self.detail = detail
        self.retryable = retryable


class OutputConflictError(AppError):
    def __init__(self, output_path: str, existing_job_id: str | None = None) -> None:
        super().__init__(
            "OUTPUT_CONFLICT",
            f"目标字幕路径正在被其他任务使用：{output_path}",
            retryable=False,
        )
        self.output_path = output_path
        self.existing_job_id = existing_job_id


class FatalCudaError(AppError):
    def __init__(self, user_message: str, *, detail: str = "") -> None:
        super().__init__("CUDA_FATAL", user_message, detail=detail, retryable=False)


_NTSTATUS_NAMES: dict[int, tuple[str, str]] = {
    0xC0000005: ("STATUS_ACCESS_VIOLATION", "原生库发生内存访问越界"),
    0xC000001D: ("STATUS_ILLEGAL_INSTRUCTION", "CPU 不支持所需指令集（如 AVX2）"),
    0xC000007B: ("STATUS_INVALID_IMAGE_FORMAT", "32/64 位 DLL 架构不匹配"),
    0xC0000135: ("STATUS_DLL_NOT_FOUND", "缺少必要的运行时 DLL（如 CUDA 或 VC++ 运行库）"),
    0xC0000142: ("STATUS_DLL_INIT_FAILED", "DLL 初始化失败（常见于显卡驱动异常或桌面会话受限）"),
    0xC0000409: ("STATUS_STACK_BUFFER_OVERRUN", "原生库触发栈保护中止"),
}

_FATAL_CUDA_PATTERNS: tuple[str, ...] = (
    "cuda out of memory",
    "out of memory allocating",
    "cuda 显存不足",
    "ggml cuda 设备不可用",
    "无法初始化 ggml cuda",
    "cuda graph compute failed",
    "llama_init_from_model",
    "llama_batch_ext",
    "llama_process(",
    "llama_get_logits_ith",
    "cuda error",
    "cublas",
    "illegal memory access",
    "device-side assert",
    "driver version is insufficient",
    "no cuda-capable device",
)


def format_exit_code(exit_code: int | None) -> str:
    if exit_code is None:
        return "running"
    unsigned = exit_code & 0xFFFFFFFF
    if unsigned in _NTSTATUS_NAMES:
        symbol, desc = _NTSTATUS_NAMES[unsigned]
        return f"{exit_code} (0x{unsigned:08X} {symbol}: {desc})"
    if unsigned >= 0x80000000:
        return f"{exit_code} (0x{unsigned:08X})"
    return str(exit_code)


def is_fatal_cuda_error(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    seen: set[int] = set()
    curr: BaseException | None = exc
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        if isinstance(curr, FatalCudaError):
            return True
        msg = str(curr).lower()
        if any(pat in msg for pat in _FATAL_CUDA_PATTERNS):
            return True
        curr = curr.__cause__ or curr.__context__
    return False


def classify_job_error(exc: BaseException) -> tuple[str, str]:
    """Map an exception into ``(error_code, clean_user_message)``."""
    if isinstance(exc, JobCancelledError):
        return ("CANCELLED", "任务已取消")
    if isinstance(exc, AppError):
        return (exc.code, exc.user_message)

    raw = str(exc).strip() or type(exc).__name__
    lower = raw.lower()

    if is_fatal_cuda_error(exc):
        if "out of memory" in lower or "显存不足" in lower or "status=-2" in lower:
            return (
                "OUT_OF_MEMORY",
                "显卡显存不足，请关闭其他占用显存的程序后重试（语音识别需 ≥ 4 GB 物理显存，本地翻译推荐 ≥ 8 GB 显存）。",
            )
        return (
            "CUDA_ERROR",
            f"CUDA 推理引擎运行异常，请检查 NVIDIA 显卡驱动与显存状态：{raw[:240]}",
        )

    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (401, 403):
            return ("API_AUTH_ERROR", f"API 鉴权失败（HTTP {status}），请检查 API Key 是否有效。")
        if status == 404:
            return (
                "API_ENDPOINT_NOT_FOUND",
                "API 返回 HTTP 404，请检查 Base URL、模型名称及该服务是否支持 /chat/completions 接口。",
            )
        if status == 429:
            return ("API_RATE_LIMITED", "API 触发限流（HTTP 429），请调低并发请求数或稍后重试。")
        return ("API_HTTP_ERROR", f"API 请求失败（HTTP {status}）：{raw[:200]}")

    if isinstance(exc, (httpx.ConnectError, httpx.TimeoutException, httpx.NetworkError)):
        return (
            "NETWORK_ERROR",
            f"网络连接超时或失败，请检查网络与代理设置：{raw[:200]}",
        )

    return ("PIPELINE_ERROR", raw[:320])
