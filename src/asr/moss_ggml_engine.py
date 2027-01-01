"""Pure-Python ctypes GPU (CUDA / Vulkan) inference engine for MOSS-Transcribe-Diarize GGUF.

Drives official upstream ``ggml-org/llama.cpp`` (pinned ``v1.1.1`` / ``b12977``)
shared libraries (`ggml-base.dll`, `ggml.dll`, `ggml-cuda.dll` / `ggml-vulkan.dll`, `llama.dll`):
1. Audio encoder: 24-layer Whisper-Medium (pure F32 SDPA) + 4x time-merge + VQAdaptor.
2. Decoder: Qwen3-0.6B GGUF with interleaved 5-second digit embedding anchors.
3. Repetition guard: exact HF repetition penalty plus structural-token-exempt
   recent-window frequency penalty.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import re
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from asr.moss_mel import WHISPER_N_SAMPLES, compute_audio_token_length, extract_moss_mel_chunks
from asr.moss_spec import detect_moss_repetition_loop, detect_token_cycle
from core.gpu import (
    GGML_BACKEND_DEVICE_TYPE_GPU,
    select_ggml_discrete_devices,
    validate_vulkan_device_identity,
)
from core.hub import (
    PINNED_LLAMACPP_ABI_TAG,
    PINNED_LLAMACPP_VERSION,
)

logger = logging.getLogger(__name__)

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

GGML_STATUS_SUCCESS = 0
LLAMA_PROCESS_TYPE_DECODE = 1
LLAMA_FLASH_ATTN_TYPE_ENABLED = 1
LLAMA_SPLIT_MODE_NONE = 0

DEFAULT_BASE_N_CTX = 8192
MAX_SAFE_N_CTX = 32768
DEFAULT_ASR_MAX_AUTO_PARALLEL = 6
DEFAULT_ASR_MAX_MANUAL_PARALLEL = 8
DEFAULT_ASR_UNIFIED_SLOT_CTX = 6144
MIN_ASR_UNIFIED_POOL_CTX = 14336

_MOSS_DEFAULT_WEIGHTS_MIB = 1750.0
_MOSS_F16_KV_MIB_PER_1K = 112.0  # 28 layers * 8 KV heads * 128 head_dim * 2 (K+V) * 2 B / 1024
_MOSS_CUDA_BASE_OVERHEAD_MIB = 1250.0
_MOSS_VULKAN_BASE_OVERHEAD_MIB = 1762.0
_MOSS_EXTRA_SLOT_OVERHEAD_MIB = 80.0
_MOSS_POOL_SAFETY_MARGIN_TOKENS = 256

_MOSS_STRUCTURAL_TOKEN_RE = re.compile(r"^[\u0120\s0-9\[\]\.\:Ss_-]+$")
_EMPTY_BRACKET_TOKEN_RE = re.compile(r"\[[\u0120\s]*\]")
_AUDIO_TOKENS_PER_SECOND = 12.5
_TIME_MARKER_EVERY_SECONDS = 5
_TOKENS_PER_MARKER = int(_AUDIO_TOKENS_PER_SECOND * _TIME_MARKER_EVERY_SECONDS)  # 62


def is_moss_structural_token_text(txt: str) -> bool:
    """Return True for valid MOSS structural tokens exempt from recent-repeat penalty."""
    if not txt:
        return False
    if txt.startswith("<|"):
        return True
    return bool(
        _MOSS_STRUCTURAL_TOKEN_RE.match(txt) and not _EMPTY_BRACKET_TOKEN_RE.search(txt)
    )

_DLL_LOCK = threading.Lock()
_REGISTERED_DLL_DIRS: dict[str, Any] = {}


class _ContextOomError(RuntimeError):
    """Raised when llama_init_from_model fails to allocate a GPU context."""


_FATAL_GPU_ERROR_MARKERS = (
    "illegal memory access",
    "device-side assert",
    "device lost",
    "devicelost",
    "error_device_lost",
    "invalid device",
    "access violation",
)
_FATAL_GPU_WORD_RE = re.compile(r"\babi\b", re.IGNORECASE)

_CONTEXT_OOM_MARKERS = (
    "out of memory",
    "out_of_device_memory",
    "outofdevicememory",
    "failed to allocate",
    "unable to allocate",
    "insufficient memory",
    "bad_alloc",
    "oom",
)


def _has_fatal_gpu_marker(text: str) -> bool:
    low = (text or "").lower()
    if any(tok in low for tok in _FATAL_GPU_ERROR_MARKERS):
        return True
    return bool(_FATAL_GPU_WORD_RE.search(low))


def _is_context_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, _ContextOomError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    if _has_fatal_gpu_marker(msg):
        return False
    return any(tok in msg for tok in _CONTEXT_OOM_MARKERS)


class GgmlInitParams(ctypes.Structure):
    _fields_ = [
        ("mem_size", ctypes.c_size_t),
        ("mem_buffer", ctypes.c_void_p),
        ("no_alloc", ctypes.c_bool),
    ]


class GgufInitParams(ctypes.Structure):
    _fields_ = [
        ("no_alloc", ctypes.c_bool),
        ("ctx", ctypes.POINTER(ctypes.c_void_p)),
    ]


class LlamaModelParams(ctypes.Structure):
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("load_mode", ctypes.c_int32),
        ("lazy_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.c_void_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("load_mtp", ctypes.c_bool),
    ]


class LlamaContextParams(ctypes.Structure):
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_rs_seq", ctypes.c_uint32),
        ("n_outputs_max", ctypes.c_uint32),
        ("n_outputs_max_per_seq", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("ctx_type", ctypes.c_int32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("attention_type", ctypes.c_int32),
        ("flash_attn_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("moe_cache_size", ctypes.c_size_t),
        ("moe_cache_cpu_share", ctypes.c_float),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_data", ctypes.c_void_p),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("samplers", ctypes.c_void_p),
        ("n_samplers", ctypes.c_size_t),
        ("ctx_other", ctypes.c_void_p),
    ]


class LlamaEmbd(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(ctypes.c_float)),
        ("n_rows", ctypes.c_size_t),
        ("n_embd", ctypes.c_size_t),
    ]


_LOG_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    None, ctypes.c_int32, ctypes.c_char_p, ctypes.c_void_p
)


_RECENT_LLAMA_ERRORS: deque[str] = deque(maxlen=8)
_FIRST_FATAL_LLAMA_ERROR: str = ""


_LLAMA_VERBOSE = False


def _llama_log_callback(level: int, text: bytes, _user_data: ctypes.c_void_p) -> None:
    global _FIRST_FATAL_LLAMA_ERROR
    if not text:
        return
    try:
        msg = text.decode("utf-8", "replace").rstrip()
        if not msg:
            return
        if level == 4:
            _RECENT_LLAMA_ERRORS.append(msg)
            if not _FIRST_FATAL_LLAMA_ERROR and _has_fatal_gpu_marker(msg):
                _FIRST_FATAL_LLAMA_ERROR = msg
            logger.error("[llama.cpp] %s", msg)
        elif _LLAMA_VERBOSE:
            logger.info("[llama.cpp] %s", msg)
    except Exception:
        pass


_LLAMA_LOG_CB = _LOG_CALLBACK_TYPE(_llama_log_callback)


def _shared_lib_names() -> tuple[str, str, str]:
    return ("ggml-base.dll", "ggml.dll", "llama.dll")


def _decode_raw_tensor_f32(raw: bytes, ggml_type: int, shape: tuple[int, int]) -> np.ndarray:
    expected_elems = shape[0] * shape[1]
    if ggml_type == GGML_TYPE_F32:
        arr = np.frombuffer(raw, dtype=np.float32)
    elif ggml_type == GGML_TYPE_F16:
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32)
    else:
        raise RuntimeError(f"Unsupported digit_embd ggml tensor type: {ggml_type}")
    if arr.size != expected_elems:
        raise RuntimeError(
            f"digit_embd element count mismatch: got {arr.size}, expected {expected_elems}"
        )
    return arr.reshape(shape).copy()


class _GgmlLlamaLibs:
    """Loader for `ggml-org/llama.cpp` (b12977) shared libs (backends initialized once per dir)."""

    _backends_loaded_from: str = ""

    def __init__(self, runtime_dir: Path) -> None:
        self.runtime_dir = Path(runtime_dir).resolve()
        rt_str = str(self.runtime_dir)

        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            with _DLL_LOCK:
                if rt_str not in _REGISTERED_DLL_DIRS:
                    _REGISTERED_DLL_DIRS[rt_str] = os.add_dll_directory(rt_str)

        current_path = os.environ.get("PATH", "")
        if rt_str not in current_path.split(os.pathsep):
            os.environ["PATH"] = rt_str + os.pathsep + current_path

        base_name, ggml_name, llama_name = _shared_lib_names()
        for name in (base_name, ggml_name, llama_name):
            candidate = self.runtime_dir / name
            if not candidate.is_file():
                raise FileNotFoundError(
                    f"受管 llama.cpp 运行时目录缺少必要共享库 {name}：{self.runtime_dir}"
                )

        self.ggml_base = ctypes.CDLL(str(self.runtime_dir / base_name))
        self.ggml = ctypes.CDLL(str(self.runtime_dir / ggml_name))
        self.llama = ctypes.CDLL(str(self.runtime_dir / llama_name))
        self._bind_signatures()
        self._verify_abi()

        global _LLAMA_VERBOSE
        _LLAMA_VERBOSE = os.getenv("MOSS_GGML_VERBOSE", "0").strip() == "1"
        # Always install log callback so OOM / fatal GPU error detection stays active even when verbose.
        self.llama.llama_log_set(_LLAMA_LOG_CB, None)

        with _DLL_LOCK:
            if _GgmlLlamaLibs._backends_loaded_from != rt_str:
                self.ggml.ggml_backend_load_all_from_path(rt_str.encode("utf-8"))
                self.llama.llama_backend_init()
                _GgmlLlamaLibs._backends_loaded_from = rt_str

    def _bind_signatures(self) -> None:
        b = self.ggml_base
        g = self.ggml
        l = self.llama
        c_vp = ctypes.c_void_p
        c_i32 = ctypes.c_int32
        c_i64 = ctypes.c_int64
        c_u32 = ctypes.c_uint32
        c_sz = ctypes.c_size_t
        c_f32 = ctypes.c_float
        c_b = ctypes.c_bool
        c_cp = ctypes.c_char_p

        g.ggml_backend_load_all_from_path.argtypes = [c_cp]
        g.ggml_backend_load_all_from_path.restype = None
        g.ggml_backend_dev_count.argtypes = []
        g.ggml_backend_dev_count.restype = c_sz
        g.ggml_backend_dev_get.argtypes = [c_sz]
        g.ggml_backend_dev_get.restype = c_vp

        b.ggml_backend_dev_name.argtypes = [c_vp]
        b.ggml_backend_dev_name.restype = c_cp
        b.ggml_backend_dev_description.argtypes = [c_vp]
        b.ggml_backend_dev_description.restype = c_cp
        b.ggml_backend_dev_memory.argtypes = [c_vp, ctypes.POINTER(c_sz), ctypes.POINTER(c_sz)]
        b.ggml_backend_dev_memory.restype = None
        b.ggml_backend_dev_type.argtypes = [c_vp]
        b.ggml_backend_dev_type.restype = c_i32
        b.ggml_backend_dev_init.argtypes = [c_vp, c_cp]
        b.ggml_backend_dev_init.restype = c_vp
        b.ggml_backend_free.argtypes = [c_vp]
        b.ggml_backend_free.restype = None
        b.ggml_backend_get_default_buffer_type.argtypes = [c_vp]
        b.ggml_backend_get_default_buffer_type.restype = c_vp
        b.ggml_backend_alloc_ctx_tensors.argtypes = [c_vp, c_vp]
        b.ggml_backend_alloc_ctx_tensors.restype = c_vp
        b.ggml_backend_buffer_free.argtypes = [c_vp]
        b.ggml_backend_buffer_free.restype = None
        b.ggml_backend_buffer_set_usage.argtypes = [c_vp, c_i32]
        b.ggml_backend_buffer_set_usage.restype = None
        b.ggml_backend_tensor_set.argtypes = [c_vp, c_vp, c_sz, c_sz]
        b.ggml_backend_tensor_set.restype = None
        b.ggml_backend_tensor_get.argtypes = [c_vp, c_vp, c_sz, c_sz]
        b.ggml_backend_tensor_get.restype = None
        b.ggml_backend_graph_compute.argtypes = [c_vp, c_vp]
        b.ggml_backend_graph_compute.restype = c_i32
        b.ggml_backend_synchronize.argtypes = [c_vp]
        b.ggml_backend_synchronize.restype = None

        b.ggml_gallocr_new.argtypes = [c_vp]
        b.ggml_gallocr_new.restype = c_vp
        b.ggml_gallocr_free.argtypes = [c_vp]
        b.ggml_gallocr_free.restype = None
        b.ggml_gallocr_alloc_graph.argtypes = [c_vp, c_vp]
        b.ggml_gallocr_alloc_graph.restype = c_b

        b.gguf_init_from_file.argtypes = [c_cp, GgufInitParams]
        b.gguf_init_from_file.restype = c_vp
        b.gguf_free.argtypes = [c_vp]
        b.gguf_free.restype = None
        b.gguf_get_data_offset.argtypes = [c_vp]
        b.gguf_get_data_offset.restype = c_sz
        b.gguf_get_n_tensors.argtypes = [c_vp]
        b.gguf_get_n_tensors.restype = c_i64
        b.gguf_get_tensor_name.argtypes = [c_vp, c_i64]
        b.gguf_get_tensor_name.restype = c_cp
        b.gguf_get_tensor_offset.argtypes = [c_vp, c_i64]
        b.gguf_get_tensor_offset.restype = c_sz
        b.gguf_get_tensor_size.argtypes = [c_vp, c_i64]
        b.gguf_get_tensor_size.restype = c_sz
        b.gguf_get_tensor_type.argtypes = [c_vp, c_i64]
        b.gguf_get_tensor_type.restype = c_i32
        b.gguf_find_key.argtypes = [c_vp, c_cp]
        b.gguf_find_key.restype = c_i64
        b.gguf_get_val_u32.argtypes = [c_vp, c_i64]
        b.gguf_get_val_u32.restype = c_u32
        b.gguf_get_val_f32.argtypes = [c_vp, c_i64]
        b.gguf_get_val_f32.restype = c_f32

        b.ggml_init.argtypes = [GgmlInitParams]
        b.ggml_init.restype = c_vp
        b.ggml_free.argtypes = [c_vp]
        b.ggml_free.restype = None
        b.ggml_tensor_overhead.argtypes = []
        b.ggml_tensor_overhead.restype = c_sz
        b.ggml_graph_overhead_custom.argtypes = [c_sz, c_b]
        b.ggml_graph_overhead_custom.restype = c_sz
        b.ggml_get_tensor.argtypes = [c_vp, c_cp]
        b.ggml_get_tensor.restype = c_vp
        b.ggml_new_tensor_2d.argtypes = [c_vp, c_i32, c_i64, c_i64]
        b.ggml_new_tensor_2d.restype = c_vp
        b.ggml_set_input.argtypes = [c_vp]
        b.ggml_set_input.restype = None
        b.ggml_set_output.argtypes = [c_vp]
        b.ggml_set_output.restype = None
        b.ggml_new_graph_custom.argtypes = [c_vp, c_sz, c_b]
        b.ggml_new_graph_custom.restype = c_vp
        b.ggml_build_forward_expand.argtypes = [c_vp, c_vp]
        b.ggml_build_forward_expand.restype = None

        b.ggml_conv_1d.argtypes = [c_vp, c_vp, c_vp, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        b.ggml_conv_1d.restype = c_vp
        b.ggml_add.argtypes = [c_vp, c_vp, c_vp]
        b.ggml_add.restype = c_vp
        b.ggml_mul.argtypes = [c_vp, c_vp, c_vp]
        b.ggml_mul.restype = c_vp
        b.ggml_mul_mat.argtypes = [c_vp, c_vp, c_vp]
        b.ggml_mul_mat.restype = c_vp
        b.ggml_norm.argtypes = [c_vp, c_vp, c_f32]
        b.ggml_norm.restype = c_vp
        b.ggml_gelu_erf.argtypes = [c_vp, c_vp]
        b.ggml_gelu_erf.restype = c_vp
        b.ggml_silu.argtypes = [c_vp, c_vp]
        b.ggml_silu.restype = c_vp
        b.ggml_transpose.argtypes = [c_vp, c_vp]
        b.ggml_transpose.restype = c_vp
        b.ggml_cont.argtypes = [c_vp, c_vp]
        b.ggml_cont.restype = c_vp
        b.ggml_reshape_2d.argtypes = [c_vp, c_vp, c_i64, c_i64]
        b.ggml_reshape_2d.restype = c_vp
        b.ggml_reshape_3d.argtypes = [c_vp, c_vp, c_i64, c_i64, c_i64]
        b.ggml_reshape_3d.restype = c_vp
        b.ggml_permute.argtypes = [
            c_vp,
            c_vp,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        b.ggml_permute.restype = c_vp
        b.ggml_soft_max_ext.argtypes = [c_vp, c_vp, c_vp, c_f32, c_f32]
        b.ggml_soft_max_ext.restype = c_vp

        l.llama_log_set.argtypes = [_LOG_CALLBACK_TYPE, c_vp]
        l.llama_log_set.restype = None
        l.llama_backend_init.argtypes = []
        l.llama_backend_init.restype = None
        l.llama_supports_gpu_offload.argtypes = []
        l.llama_supports_gpu_offload.restype = c_b
        l.llama_model_default_params.argtypes = []
        l.llama_model_default_params.restype = LlamaModelParams
        l.llama_context_default_params.argtypes = []
        l.llama_context_default_params.restype = LlamaContextParams
        l.llama_model_load_from_file.argtypes = [c_cp, LlamaModelParams]
        l.llama_model_load_from_file.restype = c_vp
        l.llama_model_free.argtypes = [c_vp]
        l.llama_model_free.restype = None
        l.llama_model_get_vocab.argtypes = [c_vp]
        l.llama_model_get_vocab.restype = c_vp
        l.llama_model_n_embd.argtypes = [c_vp]
        l.llama_model_n_embd.restype = c_i32
        l.llama_model_n_ctx_train.argtypes = [c_vp]
        l.llama_model_n_ctx_train.restype = c_i32
        l.llama_init_from_model.argtypes = [c_vp, LlamaContextParams]
        l.llama_init_from_model.restype = c_vp
        l.llama_free.argtypes = [c_vp]
        l.llama_free.restype = None
        l.llama_get_memory.argtypes = [c_vp]
        l.llama_get_memory.restype = c_vp
        l.llama_memory_clear.argtypes = [c_vp, c_b]
        l.llama_memory_clear.restype = None
        l.llama_memory_seq_rm.argtypes = [c_vp, c_i32, c_i32, c_i32]
        l.llama_memory_seq_rm.restype = c_b

        l.llama_batch_ext_init.argtypes = [c_vp]
        l.llama_batch_ext_init.restype = c_vp
        l.llama_batch_ext_free.argtypes = [c_vp]
        l.llama_batch_ext_free.restype = None
        l.llama_batch_ext_clear.argtypes = [c_vp]
        l.llama_batch_ext_clear.restype = None
        l.llama_batch_ext_add_token.argtypes = [c_vp, c_i32, c_i32]
        l.llama_batch_ext_add_token.restype = c_i32
        l.llama_batch_ext_add_embd.argtypes = [c_vp, c_i32, LlamaEmbd]
        l.llama_batch_ext_add_embd.restype = c_i32
        l.llama_batch_ext_set_pos.argtypes = [c_vp, c_i32, ctypes.POINTER(c_i32)]
        l.llama_batch_ext_set_pos.restype = c_b
        l.llama_batch_ext_set_output_logits.argtypes = [c_vp, c_i32, c_b]
        l.llama_batch_ext_set_output_logits.restype = c_b
        l.llama_process.argtypes = [c_vp, c_i32, c_vp]
        l.llama_process.restype = c_i32
        l.llama_get_logits_ith.argtypes = [c_vp, c_i32]
        l.llama_get_logits_ith.restype = ctypes.POINTER(c_f32)

        l.llama_vocab_n_tokens.argtypes = [c_vp]
        l.llama_vocab_n_tokens.restype = c_i32
        l.llama_vocab_get_text.argtypes = [c_vp, c_i32]
        l.llama_vocab_get_text.restype = c_cp
        l.llama_vocab_is_eog.argtypes = [c_vp, c_i32]
        l.llama_vocab_is_eog.restype = c_b
        l.llama_vocab_is_control.argtypes = [c_vp, c_i32]
        l.llama_vocab_is_control.restype = c_b
        l.llama_tokenize.argtypes = [
            c_vp,
            c_cp,
            c_i32,
            ctypes.POINTER(c_i32),
            c_i32,
            c_b,
            c_b,
        ]
        l.llama_tokenize.restype = c_i32
        l.llama_token_to_piece.argtypes = [
            c_vp,
            c_i32,
            ctypes.c_char_p,
            c_i32,
            c_i32,
            c_b,
        ]
        l.llama_token_to_piece.restype = c_i32

    def _verify_abi(self) -> None:
        mp = self.llama.llama_model_default_params()
        cp = self.llama.llama_context_default_params()
        if (
            mp.main_gpu != 0
            or mp.vocab_only is not False
            or cp.n_ctx != 512
            or cp.offload_kqv is not True
        ):
            raise RuntimeError(
                f"llama.dll C ABI 与锁定版本 {PINNED_LLAMACPP_VERSION} ({PINNED_LLAMACPP_ABI_TAG}) 不一致；"
                "请删除 models/runtime/llama-cpp 后重新自动安装受管运行库。"
            )


def _collect_ggml_gpu_devices(libs: _GgmlLlamaLibs) -> list[tuple[dict[str, Any], Any]]:
    """Collect discrete `GGML_BACKEND_DEVICE_TYPE_GPU` `(info, dev_handle)` pairs from loaded libs."""
    b = libs.ggml_base
    g = libs.ggml
    out: list[tuple[dict[str, Any], Any]] = []
    n_devs = int(g.ggml_backend_dev_count())
    for i in range(n_devs):
        dev = g.ggml_backend_dev_get(i)
        dtype = int(b.ggml_backend_dev_type(dev))
        if dtype != GGML_BACKEND_DEVICE_TYPE_GPU:
            continue
        name = (b.ggml_backend_dev_name(dev) or b"").decode("utf-8", "replace").strip()
        upper_name = name.upper()
        if upper_name.startswith("CUDA"):
            backend = "cuda"
        elif upper_name.startswith("VULKAN"):
            backend = "vulkan"
        else:
            continue
        desc = (b.ggml_backend_dev_description(dev) or b"").decode("utf-8", "replace").strip()
        free_b = ctypes.c_size_t(0)
        tot_b = ctypes.c_size_t(0)
        b.ggml_backend_dev_memory(dev, ctypes.byref(free_b), ctypes.byref(tot_b))
        out.append(
            (
                {
                    "name": name,
                    "description": desc,
                    "type": dtype,
                    "backend": backend,
                    "total_mb": int(tot_b.value // (1024 * 1024)),
                    "free_mb": int(free_b.value // (1024 * 1024)),
                },
                dev,
            )
        )
    return out


def enumerate_ggml_gpu_devices(runtime_dir: Path) -> list[dict[str, Any]]:
    """Enumerate discrete `GGML_BACKEND_DEVICE_TYPE_GPU` CUDA/Vulkan devices from `runtime_dir`."""
    return [info for info, _dev in _collect_ggml_gpu_devices(_GgmlLlamaLibs(runtime_dir))]


class MossAudioEncoderGgml:
    """GGML GPU (CUDA / Vulkan) Whisper-Medium (24L) + 4x time-merge + VQAdaptor from `mmproj-*.gguf`."""

    def __init__(
        self,
        libs: _GgmlLlamaLibs,
        mmproj_path: Path,
        gpu_device_index: int = 0,
        *,
        gpu_device_name: str = "",
        expected_gpu_name: str = "",
        expected_gpu_total_mb: int = 0,
        backend: str = "",
        allow_non_amd_vulkan: bool = False,
    ) -> None:
        self.libs = libs
        self.b = libs.ggml_base
        self.mmproj_path = Path(mmproj_path).resolve()
        self.backend = None
        self.buft = None
        self.gguf_ctx = None
        self.weights_ctx = None
        self.weights_buf = None
        self.whisper_galloc = None
        self.vq_galloc = None
        self.digit_embd: np.ndarray | None = None

        collected = _collect_ggml_gpu_devices(libs)
        handle_by_name = {info["name"]: dev for info, dev in collected}
        raw_infos = [info for info, _dev in collected]
        req_backend = str(backend or "").strip().lower()
        if req_backend in ("cuda", "vulkan"):
            eff_backend = req_backend
        else:
            has_cuda = any(info["backend"] == "cuda" for info in raw_infos)
            eff_backend = "cuda" if has_cuda else "vulkan"
        selected, _primary = select_ggml_discrete_devices(
            raw_infos,
            backend=eff_backend,
            allow_non_amd_vulkan=allow_non_amd_vulkan,
        )

        chosen: dict[str, Any] | None = None
        req_dev_name = str(gpu_device_name or "").strip()
        if req_dev_name:
            wanted = req_dev_name.upper()
            for cand in selected:
                if str(cand.get("name") or "").upper() == wanted:
                    chosen = cand
                    break
            if chosen is None:
                avail = ", ".join(str(c.get("name") or "") for c in selected) or "无"
                raise RuntimeError(
                    f"请求的 ggml GPU 设备 {req_dev_name} 不可用（可用设备：{avail}）；"
                    "已禁用设备回退与 CPU 回退，请检查显卡驱动与推理运行库。"
                )
        elif eff_backend == "cuda":
            wanted_cuda = f"CUDA{int(gpu_device_index)}"
            for cand in selected:
                if str(cand.get("name") or "").upper() == wanted_cuda:
                    chosen = cand
                    break
            if chosen is None:
                avail = ", ".join(str(c.get("name") or "") for c in selected) or "无"
                raise RuntimeError(
                    f"请求的 CUDA 设备 {wanted_cuda} 不可用（可用设备：{avail}）；"
                    "已禁用设备回退与 CPU 回退，请检查显卡驱动与推理运行库。"
                )
        else:
            if not selected or gpu_device_index < 0 or gpu_device_index >= len(selected):
                raise RuntimeError(
                    f"ggml GPU 设备不可用（检测到 {len(selected)} 张独立显卡，请求索引 {gpu_device_index}）；"
                    "正式 ASR 流程已禁用 CPU 回退。请检查显卡驱动与推理运行库。"
                )
            chosen = selected[gpu_device_index]
        if eff_backend == "vulkan" and (expected_gpu_name or expected_gpu_total_mb > 0):
            validate_vulkan_device_identity(
                chosen,
                expected_name=expected_gpu_name,
                expected_total_mb=expected_gpu_total_mb,
            )
        self.device_name = str(chosen["name"])
        self.gpu_dev = handle_by_name[self.device_name]
        self.backend = self.b.ggml_backend_dev_init(self.gpu_dev, None)
        if not self.backend:
            raise RuntimeError(f"无法初始化 ggml 后端 {self.device_name}")
        self.buft = self.b.ggml_backend_get_default_buffer_type(self.backend)
        if not self.buft:
            self.close()
            raise RuntimeError(f"无法获取 ggml 后端缓冲类型 {self.device_name}")

        try:
            self._load_mmproj_weights()
        except BaseException:
            self.close()
            raise

    def _get_kv_u32(self, key: str, default: int) -> int:
        kid = self.b.gguf_find_key(self.gguf_ctx, key.encode("utf-8"))
        if kid < 0:
            return default
        return int(self.b.gguf_get_val_u32(self.gguf_ctx, kid))

    def _get_kv_f32(self, key: str, default: float) -> float:
        kid = self.b.gguf_find_key(self.gguf_ctx, key.encode("utf-8"))
        if kid < 0:
            return default
        return float(self.b.gguf_get_val_f32(self.gguf_ctx, kid))

    def _load_mmproj_weights(self) -> None:
        ctx_ptr = ctypes.c_void_p(0)
        params = GgufInitParams(no_alloc=True, ctx=ctypes.pointer(ctx_ptr))
        self.gguf_ctx = self.b.gguf_init_from_file(
            str(self.mmproj_path).encode("utf-8"), params
        )
        if not self.gguf_ctx or not ctx_ptr.value:
            raise RuntimeError(f"无法加载 MOSS 音频投影权重：{self.mmproj_path}")
        self.weights_ctx = ctx_ptr.value

        self.n_layers = self._get_kv_u32("clip.audio.block_count", 24)
        self.n_embd = self._get_kv_u32("clip.audio.embedding_length", 1024)
        self.n_head = self._get_kv_u32("clip.audio.attention.head_count", 16)
        self.n_mel = self._get_kv_u32("clip.audio.num_mel_bins", 80)
        self.stack_factor = self._get_kv_u32("clip.audio.projector.stack_factor", 4)
        self.ln_eps = self._get_kv_f32("clip.audio.attention.layer_norm_epsilon", 1e-5)
        self.proj_dim = self._get_kv_u32("clip.audio.projection_dim", 1024)
        self.d_head = self.n_embd // self.n_head

        self.weights_buf = self.b.ggml_backend_alloc_ctx_tensors(
            self.weights_ctx, self.backend
        )
        if not self.weights_buf:
            raise RuntimeError("GPU 显存不足：无法为 MOSS 音频编码器分配权重缓冲。")
        self.b.ggml_backend_buffer_set_usage(self.weights_buf, 1)

        data_offset = int(self.b.gguf_get_data_offset(self.gguf_ctx))
        n_tensors = int(self.b.gguf_get_n_tensors(self.gguf_ctx))
        with self.mmproj_path.open("rb") as f:
            for i in range(n_tensors):
                t_name = self.b.gguf_get_tensor_name(self.gguf_ctx, i)
                t_off = int(self.b.gguf_get_tensor_offset(self.gguf_ctx, i))
                t_size = int(self.b.gguf_get_tensor_size(self.gguf_ctx, i))
                t_type = int(self.b.gguf_get_tensor_type(self.gguf_ctx, i))
                t_ptr = self.b.ggml_get_tensor(self.weights_ctx, t_name)
                if not t_ptr:
                    raise RuntimeError(f"mmproj GGUF 缺少张量：{t_name!r}")
                f.seek(data_offset + t_off)
                raw = f.read(t_size)
                if len(raw) != t_size:
                    raise EOFError(
                        f"mmproj 张量 {t_name!r} 数据不完整：{len(raw)} < {t_size}"
                    )
                if t_name == b"mm.a.digit_embd.weight":
                    self.digit_embd = _decode_raw_tensor_f32(
                        raw, t_type, (10, self.proj_dim)
                    )
                self.b.ggml_backend_tensor_set(t_ptr, raw, 0, t_size)

        self.b.ggml_backend_synchronize(self.backend)
        self.whisper_galloc = self.b.ggml_gallocr_new(self.buft)
        self.vq_galloc = self.b.ggml_gallocr_new(self.buft)
        if not self.whisper_galloc or not self.vq_galloc:
            raise RuntimeError("无法分配 ggml 音频编码图内存分配器（ggml_gallocr_new 返回 NULL）")

    def _w(self, name: str) -> ctypes.c_void_p:
        t = self.b.ggml_get_tensor(self.weights_ctx, name.encode("utf-8"))
        if not t:
            raise KeyError(f"Tensor {name!r} not found in mmproj GGUF")
        return t

    def encode_whisper_chunk(self, mel_80x3000: np.ndarray) -> np.ndarray:
        b = self.b
        mel = np.ascontiguousarray(mel_80x3000, dtype=np.float32)
        if mel.shape != (self.n_mel, 3000):
            raise ValueError(f"Expected mel shape ({self.n_mel}, 3000), got {mel.shape}")

        max_nodes = 4096
        buf_size = (
            b.ggml_tensor_overhead() * max_nodes
            + b.ggml_graph_overhead_custom(max_nodes, False)
        )
        gctx = b.ggml_init(
            GgmlInitParams(mem_size=buf_size, mem_buffer=None, no_alloc=True)
        )
        if not gctx:
            raise RuntimeError("ggml_init failed for Whisper encoder graph")
        try:
            gf = b.ggml_new_graph_custom(gctx, max_nodes, False)
            inp = b.ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 3000, self.n_mel)
            b.ggml_set_input(inp)

            cur = b.ggml_conv_1d(gctx, self._w("a.conv1d.1.weight"), inp, 1, 1, 1)
            cur = b.ggml_add(gctx, cur, self._w("a.conv1d.1.bias"))
            cur = b.ggml_gelu_erf(gctx, cur)

            cur = b.ggml_conv_1d(gctx, self._w("a.conv1d.2.weight"), cur, 2, 1, 1)
            cur = b.ggml_add(gctx, cur, self._w("a.conv1d.2.bias"))
            cur = b.ggml_gelu_erf(gctx, cur)

            cur = b.ggml_cont(gctx, b.ggml_transpose(gctx, cur))
            cur = b.ggml_add(gctx, cur, self._w("a.position_embd.weight"))

            n_pos = 1500
            scale = 1.0 / math.sqrt(float(self.d_head))
            for il in range(self.n_layers):
                res = cur
                cur = b.ggml_norm(gctx, cur, self.ln_eps)
                cur = b.ggml_mul(gctx, cur, self._w(f"a.blk.{il}.ln1.weight"))
                cur = b.ggml_add(gctx, cur, self._w(f"a.blk.{il}.ln1.bias"))

                q = b.ggml_add(
                    gctx,
                    b.ggml_mul_mat(gctx, self._w(f"a.blk.{il}.attn_q.weight"), cur),
                    self._w(f"a.blk.{il}.attn_q.bias"),
                )
                k = b.ggml_mul_mat(gctx, self._w(f"a.blk.{il}.attn_k.weight"), cur)
                v = b.ggml_add(
                    gctx,
                    b.ggml_mul_mat(gctx, self._w(f"a.blk.{il}.attn_v.weight"), cur),
                    self._w(f"a.blk.{il}.attn_v.bias"),
                )

                # Pure F32 SDPA prevents FP16 K/V outlier precision loss in late Whisper layers.
                q = b.ggml_permute(
                    gctx,
                    b.ggml_reshape_3d(gctx, q, self.d_head, self.n_head, n_pos),
                    0, 2, 1, 3,
                )
                k = b.ggml_permute(
                    gctx,
                    b.ggml_reshape_3d(gctx, k, self.d_head, self.n_head, n_pos),
                    0, 2, 1, 3,
                )
                v = b.ggml_cont(
                    gctx,
                    b.ggml_permute(
                        gctx,
                        b.ggml_reshape_3d(gctx, v, self.d_head, self.n_head, n_pos),
                        1, 2, 0, 3,
                    ),
                )
                kq = b.ggml_mul_mat(gctx, k, q)
                kq = b.ggml_soft_max_ext(gctx, kq, None, scale, 0.0)
                kqv = b.ggml_mul_mat(gctx, v, kq)
                attn = b.ggml_cont(gctx, b.ggml_permute(gctx, kqv, 0, 2, 1, 3))
                attn = b.ggml_reshape_2d(gctx, attn, self.n_embd, n_pos)

                cur = b.ggml_add(
                    gctx,
                    b.ggml_mul_mat(gctx, self._w(f"a.blk.{il}.attn_out.weight"), attn),
                    self._w(f"a.blk.{il}.attn_out.bias"),
                )
                cur = b.ggml_add(gctx, cur, res)

                res = cur
                cur = b.ggml_norm(gctx, cur, self.ln_eps)
                cur = b.ggml_mul(gctx, cur, self._w(f"a.blk.{il}.ln2.weight"))
                cur = b.ggml_add(gctx, cur, self._w(f"a.blk.{il}.ln2.bias"))
                cur = b.ggml_add(
                    gctx,
                    b.ggml_mul_mat(gctx, self._w(f"a.blk.{il}.ffn_up.weight"), cur),
                    self._w(f"a.blk.{il}.ffn_up.bias"),
                )
                cur = b.ggml_gelu_erf(gctx, cur)
                cur = b.ggml_add(
                    gctx,
                    b.ggml_mul_mat(gctx, self._w(f"a.blk.{il}.ffn_down.weight"), cur),
                    self._w(f"a.blk.{il}.ffn_down.bias"),
                )
                cur = b.ggml_add(gctx, cur, res)

            cur = b.ggml_norm(gctx, cur, self.ln_eps)
            cur = b.ggml_mul(gctx, cur, self._w("a.post_ln.weight"))
            cur = b.ggml_add(gctx, cur, self._w("a.post_ln.bias"))
            b.ggml_set_output(cur)
            b.ggml_build_forward_expand(gf, cur)

            if not b.ggml_gallocr_alloc_graph(self.whisper_galloc, gf):
                raise RuntimeError("GPU out of memory allocating Whisper encoder compute graph")

            b.ggml_backend_tensor_set(inp, mel.ctypes.data, 0, mel.nbytes)
            status = b.ggml_backend_graph_compute(self.backend, gf)
            if status != GGML_STATUS_SUCCESS:
                raise RuntimeError(f"Whisper encoder GPU graph compute failed (status={status})")

            out = np.empty((n_pos, self.n_embd), dtype=np.float32)
            b.ggml_backend_tensor_get(cur, out.ctypes.data, 0, out.nbytes)
            return out
        finally:
            b.ggml_free(gctx)

    def run_vq_adaptor(self, merged_features: np.ndarray) -> np.ndarray:
        b = self.b
        feat = np.ascontiguousarray(merged_features, dtype=np.float32)
        n_tokens, in_dim = feat.shape
        if n_tokens <= 0:
            raise ValueError("Merged audio features cannot have 0 tokens")
        if in_dim != self.n_embd * self.stack_factor:
            raise ValueError(
                f"Expected merged dim {self.n_embd * self.stack_factor}, got {in_dim}"
            )

        max_nodes = 128
        buf_size = (
            b.ggml_tensor_overhead() * max_nodes
            + b.ggml_graph_overhead_custom(max_nodes, False)
        )
        gctx = b.ggml_init(
            GgmlInitParams(mem_size=buf_size, mem_buffer=None, no_alloc=True)
        )
        if not gctx:
            raise RuntimeError("ggml_init failed for VQAdaptor graph")
        try:
            gf = b.ggml_new_graph_custom(gctx, max_nodes, False)
            inp = b.ggml_new_tensor_2d(gctx, GGML_TYPE_F32, in_dim, n_tokens)
            b.ggml_set_input(inp)

            cur = b.ggml_add(
                gctx,
                b.ggml_mul_mat(gctx, self._w("mm.a.mlp.1.weight"), inp),
                self._w("mm.a.mlp.1.bias"),
            )
            cur = b.ggml_silu(gctx, cur)
            cur = b.ggml_add(
                gctx,
                b.ggml_mul_mat(gctx, self._w("mm.a.mlp.2.weight"), cur),
                self._w("mm.a.mlp.2.bias"),
            )
            cur = b.ggml_norm(gctx, cur, 1e-6)
            cur = b.ggml_mul(gctx, cur, self._w("mm.a.norm_post.weight"))
            cur = b.ggml_add(gctx, cur, self._w("mm.a.norm_post.bias"))
            b.ggml_set_output(cur)
            b.ggml_build_forward_expand(gf, cur)

            if not b.ggml_gallocr_alloc_graph(self.vq_galloc, gf):
                raise RuntimeError("GPU out of memory allocating VQAdaptor graph")

            b.ggml_backend_tensor_set(inp, feat.ctypes.data, 0, feat.nbytes)
            status = b.ggml_backend_graph_compute(self.backend, gf)
            if status != GGML_STATUS_SUCCESS:
                raise RuntimeError(f"VQAdaptor GPU graph compute failed (status={status})")

            out = np.empty((n_tokens, self.proj_dim), dtype=np.float32)
            b.ggml_backend_tensor_get(cur, out.ctypes.data, 0, out.nbytes)
            return out
        finally:
            b.ggml_free(gctx)

    def encode_audio(self, audio_16k: np.ndarray) -> np.ndarray:
        mels, token_lengths = extract_moss_mel_chunks(audio_16k)
        parts = []
        for idx, tlen in enumerate(token_lengths):
            enc_out = self.encode_whisper_chunk(mels[idx])
            parts.append(enc_out[: max(1, int(tlen)) * self.stack_factor])
        concat = np.concatenate(parts, axis=0)
        t_trim = (concat.shape[0] // self.stack_factor) * self.stack_factor
        merged = concat[:t_trim].reshape(
            t_trim // self.stack_factor, self.n_embd * self.stack_factor
        )
        return self.run_vq_adaptor(merged)

    def close(self) -> None:
        if self.whisper_galloc:
            self.b.ggml_gallocr_free(self.whisper_galloc)
            self.whisper_galloc = None
        if self.vq_galloc:
            self.b.ggml_gallocr_free(self.vq_galloc)
            self.vq_galloc = None
        if self.weights_buf:
            self.b.ggml_backend_buffer_free(self.weights_buf)
            self.weights_buf = None
        if self.weights_ctx:
            self.b.ggml_free(self.weights_ctx)
            self.weights_ctx = None
        if self.gguf_ctx:
            self.b.gguf_free(self.gguf_ctx)
            self.gguf_ctx = None
        if self.backend:
            self.b.ggml_backend_free(self.backend)
            self.backend = None


@dataclass(frozen=True)
class AsrConcurrencyPlan:
    parallel: int
    n_ctx: int
    kv_unified: bool
    estimated_vram_mib: float
    auto: bool = True


_MOSS_POOL_PRESETS: dict[int, int] = {
    1: DEFAULT_BASE_N_CTX,
    2: 14336,
    3: 18432,
    4: 24576,
    5: 32768,
    6: 40960,
    7: 47104,
    8: 53248,
}


def compute_moss_pool_ctx(
    parallel: int,
    *,
    slot_ctx: int = DEFAULT_ASR_UNIFIED_SLOT_CTX,
) -> int:
    """Return total F16 KV context size for `parallel` MOSS slots."""
    par = max(1, int(parallel))
    if slot_ctx == DEFAULT_ASR_UNIFIED_SLOT_CTX and par in _MOSS_POOL_PRESETS:
        return _MOSS_POOL_PRESETS[par]
    if par <= 1:
        return DEFAULT_BASE_N_CTX
    raw = max(MIN_ASR_UNIFIED_POOL_CTX, par * max(4096, int(slot_ctx)))
    return ((raw + 255) // 256) * 256


def estimate_moss_vram_mib(
    parallel: int,
    pool_ctx: int,
    *,
    weights_mib: float = _MOSS_DEFAULT_WEIGHTS_MIB,
    backend: str = "cuda",
) -> float:
    """Estimate peak MOSS VRAM footprint (weights + F16 KV + encoder/compute buffers)."""
    par = max(1, int(parallel))
    kv_mib = (max(512, int(pool_ctx)) / 1024.0) * _MOSS_F16_KV_MIB_PER_1K
    base_oh = (
        _MOSS_VULKAN_BASE_OVERHEAD_MIB
        if str(backend or "").strip().lower() == "vulkan"
        else _MOSS_CUDA_BASE_OVERHEAD_MIB
    )
    return round(
        float(weights_mib) + kv_mib + base_oh + max(0, par - 1) * _MOSS_EXTRA_SLOT_OVERHEAD_MIB,
        1,
    )


def plan_asr_concurrency(
    device: Any | None,
    raw_setting: Any = "auto",
    *,
    model_path: Path | None = None,
    mmproj_path: Path | None = None,
) -> AsrConcurrencyPlan:
    """Plan MOSS F16 KV concurrency slots from GPU VRAM and `ASR_PARALLEL` setting."""
    weights_mib = _MOSS_DEFAULT_WEIGHTS_MIB
    if model_path is not None and mmproj_path is not None:
        try:
            total_bytes = int(Path(model_path).stat().st_size) + int(Path(mmproj_path).stat().st_size)
            if total_bytes >= 256 * 1024 * 1024:
                weights_mib = total_bytes / (1024.0 * 1024.0)
        except OSError:
            pass

    backend = str(getattr(device, "backend", "cuda") or "cuda").strip().lower()

    if isinstance(raw_setting, int) and not isinstance(raw_setting, bool):
        par = max(1, min(DEFAULT_ASR_MAX_MANUAL_PARALLEL, int(raw_setting)))
        pool_ctx = compute_moss_pool_ctx(par)
        return AsrConcurrencyPlan(
            parallel=par,
            n_ctx=pool_ctx,
            kv_unified=(par > 1),
            estimated_vram_mib=estimate_moss_vram_mib(
                par, pool_ctx, weights_mib=weights_mib, backend=backend
            ),
            auto=False,
        )

    if device is None:
        return AsrConcurrencyPlan(
            parallel=1,
            n_ctx=DEFAULT_BASE_N_CTX,
            kv_unified=False,
            estimated_vram_mib=estimate_moss_vram_mib(
                1, DEFAULT_BASE_N_CTX, weights_mib=weights_mib, backend=backend
            ),
            auto=True,
        )

    total_mb = int(getattr(device, "total_mb", 0) or 0)
    free_mb = int(getattr(device, "free_mb", 0) or 0)
    if total_mb <= 0 or free_mb <= 0:
        return AsrConcurrencyPlan(
            parallel=1,
            n_ctx=DEFAULT_BASE_N_CTX,
            kv_unified=False,
            estimated_vram_mib=estimate_moss_vram_mib(
                1, DEFAULT_BASE_N_CTX, weights_mib=weights_mib, backend=backend
            ),
            auto=True,
        )

    if backend == "vulkan":
        free_budget = float(free_mb) - max(768.0, total_mb * 0.08)
    else:
        free_budget = float(free_mb) - max(512.0, total_mb * 0.06)
    total_budget = float(total_mb) - max(1536.0, total_mb * 0.14)
    effective_budget = min(free_budget, total_budget)

    auto_cap = (
        DEFAULT_ASR_MAX_MANUAL_PARALLEL
        if total_mb >= 20480
        else DEFAULT_ASR_MAX_AUTO_PARALLEL
    )
    for par in range(auto_cap, 0, -1):
        pool_ctx = compute_moss_pool_ctx(par)
        est = estimate_moss_vram_mib(par, pool_ctx, weights_mib=weights_mib, backend=backend)
        if est <= effective_budget:
            return AsrConcurrencyPlan(
                parallel=par,
                n_ctx=pool_ctx,
                kv_unified=(par > 1),
                estimated_vram_mib=est,
                auto=True,
            )

    return AsrConcurrencyPlan(
        parallel=1,
        n_ctx=DEFAULT_BASE_N_CTX,
        kv_unified=False,
        estimated_vram_mib=estimate_moss_vram_mib(
            1, DEFAULT_BASE_N_CTX, weights_mib=weights_mib, backend=backend
        ),
        auto=True,
    )


class SparseSlotSampler:
    """Bit-for-bit equivalent sparse repetition + recent-window penalty sampler."""

    def __init__(
        self,
        prompt_seen: list[int] | set[int] | tuple[int, ...],
        exempt_mask: np.ndarray,
        *,
        rep_pen: float = 1.10,
        win: int = 160,
        min_cnt: int = 5,
        rec_pen: float = 0.60,
    ) -> None:
        self.exempt_mask = exempt_mask
        self.n_vocab = int(exempt_mask.shape[0])
        self.rep_pen = float(rep_pen)
        self.win = max(0, int(win))
        self.min_cnt = max(1, int(min_cnt))
        self.rec_pen = float(rec_pen)
        self.seen_set: set[int] = {
            int(t) for t in prompt_seen if 0 <= int(t) < self.n_vocab
        }
        self.seen_list: list[int] = list(self.seen_set)
        self.recent_q: deque[int] = deque()
        self.recent_counts: Counter[int] = Counter()

    def sample_next(self, logits: np.ndarray) -> int:
        scores = np.array(logits, dtype=np.float32, copy=True)
        if self.rep_pen > 1.0 and self.seen_list:
            idx = np.fromiter(self.seen_list, dtype=np.intp, count=len(self.seen_list))
            vals = scores[idx]
            scores[idx] = np.where(vals < 0.0, vals * self.rep_pen, vals / self.rep_pen)

        if self.win > 0 and self.rec_pen > 0.0 and len(self.recent_q) >= self.min_cnt:
            for tid, cnt in self.recent_counts.items():
                if cnt >= self.min_cnt and not self.exempt_mask[tid]:
                    excess = cnt - (self.min_cnt - 1)
                    scores[tid] -= np.float32(excess) * self.rec_pen

        return int(np.argmax(scores))

    def record(self, tok: int) -> None:
        tid = int(tok)
        if 0 <= tid < self.n_vocab and tid not in self.seen_set:
            self.seen_set.add(tid)
            self.seen_list.append(tid)
        if self.win > 0 and 0 <= tid < self.n_vocab:
            self.recent_q.append(tid)
            self.recent_counts[tid] += 1
            if len(self.recent_q) > self.win:
                old = self.recent_q.popleft()
                c = self.recent_counts[old] - 1
                if c <= 0:
                    del self.recent_counts[old]
                else:
                    self.recent_counts[old] = c


@dataclass(frozen=True)
class MossBatchItem:
    item_id: int
    prompt: str
    max_new_tokens: int
    audio_16k: np.ndarray | None = None
    audio_loader: Callable[[], np.ndarray] | None = None
    repetition_penalty: float = 1.10
    recent_repeat_window: int = 160
    recent_repeat_min_count: int = 5
    recent_repeat_penalty: float = 0.60


@dataclass(frozen=True)
class MossDecodeOutput:
    text: str
    token_ids: list[int]
    prompt_tokens: int
    generated_tokens: int
    truncated_at_cap: bool
    encode_s: float
    prefill_s: float
    decode_s: float
    loop_detected: bool = False


class MossGgmlEngine:
    """Self-owned GPU (CUDA / Vulkan) MOSS-Transcribe-Diarize engine (AudioEncoder + Qwen3-0.6B decoder)."""

    supports_dynamic_enqueue: bool = True

    def __init__(
        self,
        *,
        runtime_dir: Path,
        model_path: Path,
        mmproj_path: Path,
        n_ctx: int = DEFAULT_BASE_N_CTX,
        n_batch: int = 1024,
        n_seq_max: int = 1,
        kv_unified: bool = False,
        auto_fallback_parallel: bool = False,
        gpu_device_index: int = 0,
        gpu_device_name: str = "",
        expected_gpu_name: str = "",
        expected_gpu_total_mb: int = 0,
        backend: str = "",
        allow_non_amd_vulkan: bool = False,
    ) -> None:
        self.libs = _GgmlLlamaLibs(runtime_dir)
        self.l = self.libs.llama
        if not self.l.llama_supports_gpu_offload():
            raise RuntimeError(
                "受管 llama.dll 未启用 GPU 卸载，正式 ASR 流程已禁用 CPU 回退。"
            )

        self.model = None
        self.ctx = None
        self.batch_ext = None
        self.encoder = None
        self._dev_arr = None
        self.base_n_seq_max = max(1, int(n_seq_max))
        self.base_kv_unified = bool(kv_unified) if self.base_n_seq_max > 1 else False
        self.base_n_ctx = int(n_ctx)
        self.n_seq_max = self.base_n_seq_max
        self.kv_unified = self.base_kv_unified
        self.n_ctx = self.base_n_ctx
        self.n_batch = int(n_batch)

        try:
            self.encoder = MossAudioEncoderGgml(
                self.libs,
                mmproj_path,
                gpu_device_index=gpu_device_index,
                gpu_device_name=gpu_device_name,
                expected_gpu_name=expected_gpu_name,
                expected_gpu_total_mb=expected_gpu_total_mb,
                backend=backend,
                allow_non_amd_vulkan=allow_non_amd_vulkan,
            )

            mp = self.l.llama_model_default_params()
            mp.n_gpu_layers = 999
            mp.split_mode = LLAMA_SPLIT_MODE_NONE
            mp.main_gpu = 0
            self._dev_arr = (ctypes.c_void_p * 2)(self.encoder.gpu_dev, None)
            mp.devices = ctypes.cast(self._dev_arr, ctypes.c_void_p)
            self.model = self.l.llama_model_load_from_file(
                str(Path(model_path).resolve()).encode("utf-8"), mp
            )
            if not self.model:
                raise RuntimeError(f"GPU out of memory or invalid GGUF loading MOSS decoder: {model_path}")

            self.vocab = self.l.llama_model_get_vocab(self.model)
            self.n_vocab = int(self.l.llama_vocab_n_tokens(self.vocab))
            self.n_embd = int(self.l.llama_model_n_embd(self.model))
            raw_ctx_train = int(self.l.llama_model_n_ctx_train(self.model))
            self.max_n_ctx = raw_ctx_train if raw_ctx_train > 0 else MAX_SAFE_N_CTX

            if self.encoder.proj_dim != self.n_embd:
                raise RuntimeError(
                    f"MOSS 权重维度不匹配：mmproj proj_dim={self.encoder.proj_dim} != decoder n_embd={self.n_embd}"
                )

            self.digit_token_ids = {
                d: self.tokenize(d, parse_special=False)[0] for d in "0123456789"
            }
            self.exempt_mask = self._build_exempt_mask()
            self._init_context_with_fallback(
                self.base_n_ctx,
                n_seq_max=self.base_n_seq_max,
                kv_unified=self.base_kv_unified,
                auto_fallback=bool(auto_fallback_parallel),
            )
        except BaseException:
            self.close()
            raise

    def _init_context_with_fallback(
        self,
        n_ctx: int,
        *,
        n_seq_max: int,
        kv_unified: bool,
        auto_fallback: bool,
    ) -> None:
        if not auto_fallback or n_seq_max <= 1:
            self._init_context(n_ctx, n_seq_max=n_seq_max, kv_unified=kv_unified)
            self.base_n_ctx = self.n_ctx
            self.base_n_seq_max = self.n_seq_max
            self.base_kv_unified = self.kv_unified
            return

        candidates: list[tuple[int, int, bool]] = [(n_seq_max, int(n_ctx), bool(kv_unified))]
        for k in range(n_seq_max - 1, 0, -1):
            candidates.append((k, compute_moss_pool_ctx(k), k > 1))

        last_exc: Exception | None = None
        for idx, (k, ctx_k, unified_k) in enumerate(candidates):
            try:
                self._init_context(ctx_k, n_seq_max=k, kv_unified=unified_k)
                self.base_n_ctx = self.n_ctx
                self.base_n_seq_max = self.n_seq_max
                self.base_kv_unified = self.kv_unified
                if idx > 0:
                    logger.warning(
                        "MOSS 多路并发自动降级：%d 路 -> %d 路（pool_ctx=%d），原因：%s",
                        n_seq_max,
                        k,
                        ctx_k,
                        last_exc,
                    )
                return
            except RuntimeError as exc:
                if not _is_context_oom_error(exc) or idx + 1 >= len(candidates):
                    raise
                last_exc = exc

    def _init_context(
        self,
        n_ctx: int,
        *,
        n_seq_max: int = 1,
        kv_unified: bool = False,
    ) -> None:
        if self.batch_ext:
            self.l.llama_batch_ext_free(self.batch_ext)
            self.batch_ext = None
        if self.ctx:
            self.l.llama_free(self.ctx)
            self.ctx = None

        seq_max = max(1, int(n_seq_max))
        unified = bool(kv_unified) if seq_max > 1 else False
        cp = self.l.llama_context_default_params()
        cp.n_ctx = int(n_ctx)
        cp.n_batch = int(self.n_batch)
        cp.n_ubatch = int(self.n_batch)
        cp.n_seq_max = seq_max
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED
        cp.type_k = GGML_TYPE_F16
        cp.type_v = GGML_TYPE_F16
        cp.offload_kqv = True
        cp.op_offload = True
        cp.no_perf = True
        cp.kv_unified = unified
        global _FIRST_FATAL_LLAMA_ERROR
        _RECENT_LLAMA_ERRORS.clear()
        _FIRST_FATAL_LLAMA_ERROR = ""
        self.ctx = self.l.llama_init_from_model(self.model, cp)
        if not self.ctx:
            detail = " | ".join(_RECENT_LLAMA_ERRORS)
            if _FIRST_FATAL_LLAMA_ERROR:
                fatal_detail = (
                    detail
                    if _FIRST_FATAL_LLAMA_ERROR in detail
                    else f"{_FIRST_FATAL_LLAMA_ERROR} | {detail}" if detail else _FIRST_FATAL_LLAMA_ERROR
                )
                raise RuntimeError(
                    f"llama_init_from_model failed (n_ctx={n_ctx}, n_seq_max={seq_max}): {fatal_detail}"
                )
            detail_lower = detail.lower()
            if detail:
                if _has_fatal_gpu_marker(detail_lower):
                    raise RuntimeError(
                        f"llama_init_from_model failed (n_ctx={n_ctx}, n_seq_max={seq_max}): {detail}"
                    )
                if any(tok in detail_lower for tok in _CONTEXT_OOM_MARKERS):
                    raise _ContextOomError(
                        f"GPU out of memory creating llama_context (n_ctx={n_ctx}, n_seq_max={seq_max}): {detail}"
                    )
                raise RuntimeError(
                    f"llama_init_from_model failed (n_ctx={n_ctx}, n_seq_max={seq_max}): {detail}"
                )
            raise _ContextOomError(
                f"GPU out of memory creating llama_context (n_ctx={n_ctx}, n_seq_max={seq_max})"
            )
        self.n_ctx = int(n_ctx)
        self.n_seq_max = seq_max
        self.kv_unified = unified
        self.batch_ext = self.l.llama_batch_ext_init(self.ctx)
        if not self.batch_ext:
            raise RuntimeError("Failed to initialize llama_batch_ext")

    def tokenize(self, text: str, *, parse_special: bool = True) -> list[int]:
        if not text:
            return []
        raw = text.encode("utf-8")
        cap = max(32, len(raw) + 8)
        buf = (ctypes.c_int32 * cap)()
        n = self.l.llama_tokenize(
            self.vocab, raw, len(raw), buf, cap, False, bool(parse_special)
        )
        if n < 0:
            cap = -n + 4
            buf = (ctypes.c_int32 * cap)()
            n = self.l.llama_tokenize(
                self.vocab, raw, len(raw), buf, cap, False, bool(parse_special)
            )
        if n < 0:
            raise RuntimeError(f"llama_tokenize failed: {n}")
        return [int(buf[i]) for i in range(n)]

    def detokenize(self, token_ids: list[int], *, skip_special: bool = True) -> str:
        out = bytearray()
        piece_buf = ctypes.create_string_buffer(256)
        for tid in token_ids:
            if skip_special and (
                self.l.llama_vocab_is_control(self.vocab, tid)
                or self.l.llama_vocab_is_eog(self.vocab, tid)
            ):
                continue
            n = self.l.llama_token_to_piece(
                self.vocab, int(tid), piece_buf, 256, 0, not skip_special
            )
            if n < 0:
                big = ctypes.create_string_buffer(-n + 4)
                n = self.l.llama_token_to_piece(
                    self.vocab, int(tid), big, -n + 4, 0, not skip_special
                )
                if n > 0:
                    out.extend(big.raw[:n])
            elif n > 0:
                out.extend(piece_buf.raw[:n])
        return out.decode("utf-8", errors="replace")

    def _build_exempt_mask(self) -> np.ndarray:
        mask = np.zeros(self.n_vocab, dtype=bool)
        for tid in range(self.n_vocab):
            if self.l.llama_vocab_is_control(self.vocab, tid) or self.l.llama_vocab_is_eog(
                self.vocab, tid
            ):
                mask[tid] = True
                continue
            raw = self.l.llama_vocab_get_text(self.vocab, tid)
            if not raw:
                continue
            txt = raw.decode("utf-8", errors="replace")
            if is_moss_structural_token_text(txt):
                mask[tid] = True
        return mask

    def _interleave_audio_and_markers(
        self, audio_embeds: np.ndarray
    ) -> tuple[np.ndarray | None, list[tuple[str, Any]]]:
        n_audio = int(audio_embeds.shape[0])
        duration = n_audio / _AUDIO_TOKENS_PER_SECOND

        if self.encoder is not None and self.encoder.digit_embd is not None:
            digit_embd = self.encoder.digit_embd
            pieces: list[np.ndarray] = []
            consumed = 0
            for sec in range(
                _TIME_MARKER_EVERY_SECONDS,
                int(duration) + 1,
                _TIME_MARKER_EVERY_SECONDS,
            ):
                pos = (sec // _TIME_MARKER_EVERY_SECONDS) * _TOKENS_PER_MARKER
                seg_len = pos - consumed
                if seg_len > 0:
                    pieces.append(audio_embeds[consumed : consumed + seg_len])
                    consumed += seg_len
                for ch in str(sec):
                    pieces.append(digit_embd[int(ch) : int(ch) + 1])
            if consumed < n_audio:
                pieces.append(audio_embeds[consumed:n_audio])
            return np.ascontiguousarray(np.concatenate(pieces, axis=0), dtype=np.float32), []

        segments: list[tuple[str, Any]] = []
        consumed = 0
        for sec in range(
            _TIME_MARKER_EVERY_SECONDS,
            int(duration) + 1,
            _TIME_MARKER_EVERY_SECONDS,
        ):
            pos = (sec // _TIME_MARKER_EVERY_SECONDS) * _TOKENS_PER_MARKER
            seg_len = pos - consumed
            if seg_len > 0:
                segments.append(("embd", audio_embeds[consumed : consumed + seg_len]))
                consumed += seg_len
            segments.append(("tokens", [self.digit_token_ids[ch] for ch in str(sec)]))
        if consumed < n_audio:
            segments.append(("embd", audio_embeds[consumed:n_audio]))
        return None, segments

    def _process_token_chunk(
        self,
        tokens: list[int],
        pos_start: int,
        *,
        seq_id: int = 0,
        output_last: bool = False,
    ) -> int:
        l = self.l
        pos = pos_start
        for offset in range(0, len(tokens), self.n_batch):
            sub = tokens[offset : offset + self.n_batch]
            is_final_chunk = (offset + len(sub)) == len(tokens)
            l.llama_batch_ext_clear(self.batch_ext)
            for j, tid in enumerate(sub):
                idx = l.llama_batch_ext_add_token(self.batch_ext, int(seq_id), int(tid))
                if idx < 0:
                    raise RuntimeError(f"llama_batch_ext_add_token failed: {idx}")
                p = ctypes.c_int32(pos)
                l.llama_batch_ext_set_pos(self.batch_ext, idx, ctypes.byref(p))
                if output_last and is_final_chunk and j == len(sub) - 1:
                    l.llama_batch_ext_set_output_logits(self.batch_ext, idx, True)
                pos += 1
            rc = l.llama_process(self.ctx, LLAMA_PROCESS_TYPE_DECODE, self.batch_ext)
            if rc != 0:
                raise RuntimeError(f"llama_process(tokens, seq={seq_id}) failed (rc={rc})")
        return pos

    def _process_embd_chunk(
        self,
        embds: np.ndarray,
        pos_start: int,
        *,
        seq_id: int = 0,
        output_last: bool = False,
    ) -> int:
        l = self.l
        arr = np.ascontiguousarray(embds, dtype=np.float32)
        if arr.ndim != 2 or int(arr.shape[1]) != self.n_embd:
            raise ValueError(
                f"Embedding width mismatch: got {arr.shape}, expected (*, {self.n_embd})"
            )
        n_rows = int(arr.shape[0])
        pos = pos_start
        for offset in range(0, n_rows, self.n_batch):
            sub = np.ascontiguousarray(
                arr[offset : offset + self.n_batch], dtype=np.float32
            )
            rows = int(sub.shape[0])
            is_final_chunk = (offset + rows) == n_rows
            l.llama_batch_ext_clear(self.batch_ext)
            for j in range(rows):
                row_ptr = sub[j].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                idx = l.llama_batch_ext_add_embd(
                    self.batch_ext,
                    int(seq_id),
                    LlamaEmbd(data=row_ptr, n_rows=1, n_embd=self.n_embd),
                )
                if idx < 0:
                    raise RuntimeError(f"llama_batch_ext_add_embd failed: {idx}")
                p = ctypes.c_int32(pos)
                l.llama_batch_ext_set_pos(self.batch_ext, idx, ctypes.byref(p))
                if output_last and is_final_chunk and j == rows - 1:
                    l.llama_batch_ext_set_output_logits(self.batch_ext, idx, True)
                pos += 1
            rc = l.llama_process(self.ctx, LLAMA_PROCESS_TYPE_DECODE, self.batch_ext)
            if rc != 0:
                raise RuntimeError(f"llama_process(embd, seq={seq_id}) failed (rc={rc})")
        return pos

    def _tokenize_prompt_wrapper(self, prompt: str) -> tuple[list[int], list[int]]:
        before_ids = self.tokenize(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n<|audio_start|>",
            parse_special=True,
        )
        # Tokenize user-configurable prompt/hotwords with parse_special=False so
        # literal `<|...|>` text cannot inject ChatML control tokens.
        after_ids = (
            self.tokenize("<|audio_end|>\n", parse_special=True)
            + self.tokenize(prompt, parse_special=False)
            + self.tokenize("<|im_end|>\n<|im_start|>assistant\n", parse_special=True)
        )
        return before_ids, after_ids

    def _collect_prompt_seen(
        self,
        before_ids: list[int],
        after_ids: list[int],
        n_audio_tokens: int,
    ) -> list[int]:
        digit_ids_in_span: list[int] = []
        duration = int(n_audio_tokens) / _AUDIO_TOKENS_PER_SECOND
        for sec in range(
            _TIME_MARKER_EVERY_SECONDS,
            int(duration) + 1,
            _TIME_MARKER_EVERY_SECONDS,
        ):
            for ch in str(sec):
                digit_ids_in_span.append(self.digit_token_ids[ch])
        return list(set(before_ids + digit_ids_in_span + after_ids))

    def _prefill_prepared_seq(
        self,
        seq_id: int,
        before_ids: list[int],
        after_ids: list[int],
        merged_audio: np.ndarray | None,
        fallback_segments: list[tuple[str, Any]],
        *,
        clear_all: bool,
    ) -> tuple[np.ndarray, int]:
        mem = self.l.llama_get_memory(self.ctx)
        if clear_all:
            self.l.llama_memory_clear(mem, True)
        else:
            self.l.llama_memory_seq_rm(mem, int(seq_id), -1, -1)

        pos = self._process_token_chunk(before_ids, 0, seq_id=seq_id, output_last=False)
        if merged_audio is not None:
            pos = self._process_embd_chunk(merged_audio, pos, seq_id=seq_id, output_last=False)
        else:
            for kind, val in fallback_segments:
                if kind == "embd":
                    pos = self._process_embd_chunk(val, pos, seq_id=seq_id, output_last=False)
                else:
                    pos = self._process_token_chunk(val, pos, seq_id=seq_id, output_last=False)
        pos = self._process_token_chunk(after_ids, pos, seq_id=seq_id, output_last=True)

        logits_ptr = self.l.llama_get_logits_ith(self.ctx, -1)
        if not logits_ptr:
            raise RuntimeError("llama_get_logits_ith(-1) returned NULL after prefill")
        first_logits = np.ctypeslib.as_array(logits_ptr, shape=(self.n_vocab,)).copy()
        return first_logits, pos

    def prefill(
        self,
        audio_16k: np.ndarray,
        prompt: str,
        *,
        max_new_tokens: int,
    ) -> tuple[np.ndarray, int, list[int], float, float]:
        t0 = time.perf_counter()
        audio_embeds = self.encoder.encode_audio(audio_16k)
        encode_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        before_ids, after_ids = self._tokenize_prompt_wrapper(prompt)
        merged_audio, fallback_segments = self._interleave_audio_and_markers(audio_embeds)
        audio_span_len = (
            int(merged_audio.shape[0])
            if merged_audio is not None
            else sum(
                int(val.shape[0]) if kind == "embd" else len(val)
                for kind, val in fallback_segments
            )
        )
        prompt_tokens = len(before_ids) + audio_span_len + len(after_ids)
        needed_ctx = prompt_tokens + int(max_new_tokens) + 64
        if needed_ctx > self.max_n_ctx:
            raise RuntimeError(
                f"MOSS chunk context ({needed_ctx} tokens) exceeds model max context ({self.max_n_ctx})"
            )
        slot_ctx_cap = (
            self.n_ctx
            if (self.kv_unified or self.n_seq_max <= 1)
            else (self.n_ctx // max(1, self.n_seq_max))
        )
        if needed_ctx > slot_ctx_cap:
            new_ctx = min(self.max_n_ctx, ((needed_ctx + 2047) // 2048) * 2048)
            self._init_context(new_ctx, n_seq_max=1, kv_unified=False)
        elif (
            self.n_seq_max == 1
            and self.n_ctx > max(16384, self.base_n_ctx)
            and needed_ctx <= self.base_n_ctx
        ):
            # Reclaim excess KV VRAM after an unusually long single-slot chunk.
            self._init_context(
                self.base_n_ctx,
                n_seq_max=self.base_n_seq_max,
                kv_unified=self.base_kv_unified,
            )

        first_logits, pos = self._prefill_prepared_seq(
            0,
            before_ids,
            after_ids,
            merged_audio,
            fallback_segments,
            clear_all=True,
        )
        prefill_s = time.perf_counter() - t1
        prompt_seen = self._collect_prompt_seen(before_ids, after_ids, int(audio_embeds.shape[0]))
        return first_logits, pos, prompt_seen, encode_s, prefill_s

    def transcribe(
        self,
        audio_16k: np.ndarray,
        prompt: str,
        *,
        max_new_tokens: int,
        repetition_penalty: float = 1.10,
        recent_repeat_window: int = 160,
        recent_repeat_min_count: int = 5,
        recent_repeat_penalty: float = 0.60,
    ) -> MossDecodeOutput:
        logits, pos, prompt_seen, encode_s, prefill_s = self.prefill(
            audio_16k,
            prompt,
            max_new_tokens=max_new_tokens,
        )
        t_dec = time.perf_counter()
        prompt_tokens = pos
        generated: list[int] = []
        sampler = SparseSlotSampler(
            prompt_seen,
            self.exempt_mask,
            rep_pen=float(repetition_penalty),
            win=int(recent_repeat_window),
            min_cnt=int(recent_repeat_min_count),
            rec_pen=float(recent_repeat_penalty),
        )

        hit_eog = False
        loop_detected = False
        max_new = max(1, int(max_new_tokens))
        for _step in range(max_new):
            next_tok = sampler.sample_next(logits)
            if self.l.llama_vocab_is_eog(self.vocab, next_tok):
                hit_eog = True
                break

            generated.append(next_tok)
            sampler.record(next_tok)

            if len(generated) >= 96 and (len(generated) % 32 == 0):
                recent_ids = generated[-384:]
                if detect_token_cycle(recent_ids) or detect_moss_repetition_loop(
                    self.detokenize(recent_ids, skip_special=True)
                ):
                    loop_detected = True
                    break

            if len(generated) >= max_new:
                break

            self.l.llama_batch_ext_clear(self.batch_ext)
            idx = self.l.llama_batch_ext_add_token(self.batch_ext, 0, next_tok)
            if idx < 0:
                raise RuntimeError(f"llama_batch_ext_add_token(step) failed: {idx}")
            p = ctypes.c_int32(pos)
            self.l.llama_batch_ext_set_pos(self.batch_ext, idx, ctypes.byref(p))
            self.l.llama_batch_ext_set_output_logits(self.batch_ext, idx, True)
            rc = self.l.llama_process(self.ctx, LLAMA_PROCESS_TYPE_DECODE, self.batch_ext)
            if rc != 0:
                raise RuntimeError(f"llama_process(step) failed at pos={pos} (rc={rc})")
            pos += 1
            logits_ptr = self.l.llama_get_logits_ith(self.ctx, -1)
            if not logits_ptr:
                raise RuntimeError(f"llama_get_logits_ith(-1) returned NULL at pos={pos}")
            logits = np.ctypeslib.as_array(logits_ptr, shape=(self.n_vocab,))

        decode_s = time.perf_counter() - t_dec
        text = self.detokenize(generated, skip_special=True).strip()
        if not loop_detected and (detect_token_cycle(generated[-384:]) or detect_moss_repetition_loop(text)):
            loop_detected = True
        truncated = (not hit_eog) and (not loop_detected) and (len(generated) >= max_new)
        return MossDecodeOutput(
            text=text,
            token_ids=generated,
            prompt_tokens=prompt_tokens,
            generated_tokens=len(generated),
            truncated_at_cap=truncated,
            encode_s=encode_s,
            prefill_s=prefill_s,
            decode_s=decode_s,
            loop_detected=loop_detected,
        )

    def transcribe_batch(
        self,
        items: list[MossBatchItem],
        *,
        on_item_done: Callable[[int, MossDecodeOutput], Any] | None = None,
    ) -> dict[int, MossDecodeOutput]:
        """Decode multiple chunks concurrently in a unified F16 KV pool with dynamic slot refill.

        If `on_item_done(item_id, out)` returns an iterable of follow-up `MossBatchItem`s
        (for example, bisected sub-chunks or enhanced leaf retries), those items are
        prepended to the live pending queue so freed KV slots are refilled immediately
        without draining the pool.
        """
        if not items:
            return {}

        def _enqueue_follow_ups(target: deque[MossBatchItem], extra: Any) -> None:
            if not extra:
                return
            for follow_up in reversed(list(extra)):
                target.appendleft(follow_up)

        results: dict[int, MossDecodeOutput] = {}
        if self.base_n_seq_max <= 1 or len(items) == 1:
            serial_q: deque[MossBatchItem] = deque(items)
            while serial_q:
                item = serial_q.popleft()
                audio = item.audio_16k if item.audio_16k is not None else item.audio_loader()  # type: ignore[misc]
                out = self.transcribe(
                    audio,
                    item.prompt,
                    max_new_tokens=item.max_new_tokens,
                    repetition_penalty=item.repetition_penalty,
                    recent_repeat_window=item.recent_repeat_window,
                    recent_repeat_min_count=item.recent_repeat_min_count,
                    recent_repeat_penalty=item.recent_repeat_penalty,
                )
                results[item.item_id] = out
                if on_item_done is not None:
                    _enqueue_follow_ups(serial_q, on_item_done(item.item_id, out))
            return results

        if (self.n_seq_max, self.n_ctx, self.kv_unified) != (
            self.base_n_seq_max,
            self.base_n_ctx,
            self.base_kv_unified,
        ):
            self._init_context(
                self.base_n_ctx,
                n_seq_max=self.base_n_seq_max,
                kv_unified=self.base_kv_unified,
            )

        pool_usable = (
            self.n_ctx - _MOSS_POOL_SAFETY_MARGIN_TOKENS
            if self.n_ctx >= 4096
            else self.n_ctx
        )
        per_seq_limit = (
            pool_usable
            if self.kv_unified
            else max(512, self.n_ctx // max(1, self.n_seq_max))
        )
        prompt_cache: dict[str, tuple[list[int], list[int]]] = {}

        def _get_prompt_ids(prompt_str: str) -> tuple[list[int], list[int]]:
            cached = prompt_cache.get(prompt_str)
            if cached is None:
                cached = self._tokenize_prompt_wrapper(prompt_str)
                prompt_cache[prompt_str] = cached
            return cached

        @dataclass
        class _PreparedItem:
            item: MossBatchItem
            before_ids: list[int]
            after_ids: list[int]
            merged_audio: np.ndarray | None
            fallback_segments: list[tuple[str, Any]]
            prompt_seen: list[int]
            needed_ctx: int
            max_new: int
            encode_s: float

        @dataclass
        class _ActiveSlot:
            seq_id: int
            item: MossBatchItem
            pos: int
            prompt_tokens: int
            reserved_ctx: int
            max_new: int
            encode_s: float
            prefill_s: float
            decode_start_t: float
            sampler: SparseSlotSampler
            generated: list[int]
            next_tok: int

        pending: deque[MossBatchItem] = deque(items)
        oversized: list[MossBatchItem] = []
        free_seq_ids: deque[int] = deque(range(self.n_seq_max))
        active: list[_ActiveSlot] = []
        prepared_head: _PreparedItem | None = None

        mem = self.l.llama_get_memory(self.ctx)
        self.l.llama_memory_clear(mem, True)

        def _emit_done(
            item_id: int,
            out: MossDecodeOutput,
            *,
            follow_up_queue: deque[MossBatchItem] = pending,
        ) -> None:
            results[item_id] = out
            if on_item_done is not None:
                _enqueue_follow_ups(follow_up_queue, on_item_done(item_id, out))

        def _prepare_next() -> _PreparedItem | None:
            nonlocal prepared_head
            if prepared_head is not None:
                return prepared_head
            while pending:
                item = pending.popleft()
                if item.audio_16k is not None:
                    audio = item.audio_16k
                elif item.audio_loader is not None:
                    audio = item.audio_loader()
                else:
                    raise ValueError(f"MossBatchItem({item.item_id}) missing audio_16k and audio_loader")
                before_ids, after_ids = _get_prompt_ids(item.prompt)
                max_new = max(1, int(item.max_new_tokens))
                n_samples = int(np.asarray(audio).size)
                if n_samples > 0:
                    est_audio = sum(
                        compute_audio_token_length(min(WHISPER_N_SAMPLES, n_samples - s))
                        for s in range(0, n_samples, WHISPER_N_SAMPLES)
                    )
                    est_markers = sum(
                        len(str(sec))
                        for sec in range(
                            _TIME_MARKER_EVERY_SECONDS,
                            int(est_audio / _AUDIO_TOKENS_PER_SECOND) + 1,
                            _TIME_MARKER_EVERY_SECONDS,
                        )
                    )
                    est_needed = len(before_ids) + est_audio + est_markers + len(after_ids) + max_new + 64
                    if est_needed > self.max_n_ctx:
                        raise RuntimeError(
                            f"MOSS chunk context ({est_needed} tokens) exceeds model max context ({self.max_n_ctx})"
                        )
                    if est_needed > per_seq_limit:
                        # Avoid running GPU Whisper encoder before deferring oversized chunks to serial decode.
                        oversized.append(item)
                        continue
                t0 = time.perf_counter()
                audio_embeds = self.encoder.encode_audio(audio)
                encode_s = time.perf_counter() - t0
                merged_audio, fallback_segments = self._interleave_audio_and_markers(audio_embeds)
                audio_span_len = (
                    int(merged_audio.shape[0])
                    if merged_audio is not None
                    else sum(
                        int(val.shape[0]) if kind == "embd" else len(val)
                        for kind, val in fallback_segments
                    )
                )
                prompt_tokens = len(before_ids) + audio_span_len + len(after_ids)
                needed_ctx = prompt_tokens + max_new + 64
                if needed_ctx > self.max_n_ctx:
                    raise RuntimeError(
                        f"MOSS chunk context ({needed_ctx} tokens) exceeds model max context ({self.max_n_ctx})"
                    )
                if needed_ctx > per_seq_limit:
                    oversized.append(item)
                    continue
                prompt_seen = self._collect_prompt_seen(
                    before_ids, after_ids, int(audio_embeds.shape[0])
                )
                prepared_head = _PreparedItem(
                    item=item,
                    before_ids=before_ids,
                    after_ids=after_ids,
                    merged_audio=merged_audio,
                    fallback_segments=fallback_segments,
                    prompt_seen=prompt_seen,
                    needed_ctx=needed_ctx,
                    max_new=max_new,
                    encode_s=encode_s,
                )
                return prepared_head
            return None

        def _fill_free_slots() -> None:
            nonlocal prepared_head
            while free_seq_ids:
                prep = _prepare_next()
                if prep is None:
                    return
                used_reserved = sum(s.reserved_ctx for s in active)
                if self.kv_unified and active and (used_reserved + prep.needed_ctx > pool_usable):
                    # Wait for an active slot to finish and free KV pool cells.
                    return

                prepared_head = None
                seq_id = free_seq_ids.popleft()
                t_pre = time.perf_counter()
                first_logits, pos = self._prefill_prepared_seq(
                    seq_id,
                    prep.before_ids,
                    prep.after_ids,
                    prep.merged_audio,
                    prep.fallback_segments,
                    clear_all=False,
                )
                prefill_s = time.perf_counter() - t_pre

                sampler = SparseSlotSampler(
                    prep.prompt_seen,
                    self.exempt_mask,
                    rep_pen=float(prep.item.repetition_penalty),
                    win=int(prep.item.recent_repeat_window),
                    min_cnt=int(prep.item.recent_repeat_min_count),
                    rec_pen=float(prep.item.recent_repeat_penalty),
                )
                tok0 = sampler.sample_next(first_logits)
                if self.l.llama_vocab_is_eog(self.vocab, tok0):
                    self.l.llama_memory_seq_rm(self.l.llama_get_memory(self.ctx), int(seq_id), -1, -1)
                    free_seq_ids.append(seq_id)
                    _emit_done(
                        prep.item.item_id,
                        MossDecodeOutput(
                            text="",
                            token_ids=[],
                            prompt_tokens=pos,
                            generated_tokens=0,
                            truncated_at_cap=False,
                            encode_s=prep.encode_s,
                            prefill_s=prefill_s,
                            decode_s=0.0,
                            loop_detected=False,
                        ),
                    )
                    continue

                sampler.record(tok0)
                if prep.max_new <= 1:
                    self.l.llama_memory_seq_rm(self.l.llama_get_memory(self.ctx), int(seq_id), -1, -1)
                    free_seq_ids.append(seq_id)
                    txt = self.detokenize([tok0], skip_special=True).strip()
                    _emit_done(
                        prep.item.item_id,
                        MossDecodeOutput(
                            text=txt,
                            token_ids=[tok0],
                            prompt_tokens=pos,
                            generated_tokens=1,
                            truncated_at_cap=True,
                            encode_s=prep.encode_s,
                            prefill_s=prefill_s,
                            decode_s=0.0,
                            loop_detected=False,
                        ),
                    )
                    continue

                active.append(
                    _ActiveSlot(
                        seq_id=seq_id,
                        item=prep.item,
                        pos=pos,
                        prompt_tokens=pos,
                        reserved_ctx=prep.needed_ctx,
                        max_new=prep.max_new,
                        encode_s=prep.encode_s,
                        prefill_s=prefill_s,
                        decode_start_t=time.perf_counter(),
                        sampler=sampler,
                        generated=[tok0],
                        next_tok=tok0,
                    )
                )

        l = self.l
        try:
            _fill_free_slots()
            while active:
                l.llama_batch_ext_clear(self.batch_ext)
                batch_indices: list[int] = []
                for slot in active:
                    idx = l.llama_batch_ext_add_token(
                        self.batch_ext, int(slot.seq_id), int(slot.next_tok)
                    )
                    if idx < 0:
                        raise RuntimeError(f"llama_batch_ext_add_token(batch step) failed: {idx}")
                    p = ctypes.c_int32(slot.pos)
                    l.llama_batch_ext_set_pos(self.batch_ext, idx, ctypes.byref(p))
                    l.llama_batch_ext_set_output_logits(self.batch_ext, idx, True)
                    slot.pos += 1
                    batch_indices.append(idx)

                rc = l.llama_process(self.ctx, LLAMA_PROCESS_TYPE_DECODE, self.batch_ext)
                if rc != 0:
                    raise RuntimeError(
                        f"llama_process(batch decode, active={len(active)}) failed (rc={rc})"
                    )

                still_active: list[_ActiveSlot] = []
                finished_now: list[tuple[_ActiveSlot, bool, bool]] = []
                for slot, b_idx in zip(active, batch_indices):
                    logits_ptr = l.llama_get_logits_ith(self.ctx, int(b_idx))
                    if not logits_ptr:
                        raise RuntimeError(f"llama_get_logits_ith({b_idx}) returned NULL")
                    logits = np.ctypeslib.as_array(logits_ptr, shape=(self.n_vocab,))
                    tok = slot.sampler.sample_next(logits)
                    hit_eog = bool(l.llama_vocab_is_eog(self.vocab, tok))
                    loop_hit = False
                    if not hit_eog:
                        slot.generated.append(tok)
                        slot.sampler.record(tok)
                        slot.next_tok = tok
                        n_gen = len(slot.generated)
                        if n_gen >= 96 and (n_gen % 32 == 0):
                            recent_ids = slot.generated[-384:]
                            if detect_token_cycle(recent_ids) or detect_moss_repetition_loop(
                                self.detokenize(recent_ids, skip_special=True)
                            ):
                                loop_hit = True

                    at_cap = (not hit_eog) and (len(slot.generated) >= slot.max_new)
                    if hit_eog or loop_hit or at_cap:
                        finished_now.append((slot, hit_eog, loop_hit))
                    else:
                        still_active.append(slot)

                active = still_active
                if finished_now:
                    mem_cur = l.llama_get_memory(self.ctx)
                    for slot, hit_eog, loop_hit in finished_now:
                        l.llama_memory_seq_rm(mem_cur, int(slot.seq_id), -1, -1)
                        free_seq_ids.append(slot.seq_id)
                        decode_s = time.perf_counter() - slot.decode_start_t
                        txt = self.detokenize(slot.generated, skip_special=True).strip()
                        if not loop_hit and (
                            detect_token_cycle(slot.generated[-384:])
                            or detect_moss_repetition_loop(txt)
                        ):
                            loop_hit = True
                        truncated = (
                            (not hit_eog)
                            and (not loop_hit)
                            and (len(slot.generated) >= slot.max_new)
                        )
                        _emit_done(
                            slot.item.item_id,
                            MossDecodeOutput(
                                text=txt,
                                token_ids=list(slot.generated),
                                prompt_tokens=slot.prompt_tokens,
                                generated_tokens=len(slot.generated),
                                truncated_at_cap=truncated,
                                encode_s=slot.encode_s,
                                prefill_s=slot.prefill_s,
                                decode_s=decode_s,
                                loop_detected=loop_hit,
                            ),
                        )
                    if pending or prepared_head is not None:
                        _fill_free_slots()
        finally:
            if self.ctx:
                self.l.llama_memory_clear(self.l.llama_get_memory(self.ctx), True)

        # Decode any unusually long chunks serially after the shared pool has drained.
        oversized_q: deque[MossBatchItem] = deque(oversized)
        while oversized_q:
            item = oversized_q.popleft()
            audio = item.audio_16k if item.audio_16k is not None else item.audio_loader()  # type: ignore[misc]
            out = self.transcribe(
                audio,
                item.prompt,
                max_new_tokens=item.max_new_tokens,
                repetition_penalty=item.repetition_penalty,
                recent_repeat_window=item.recent_repeat_window,
                recent_repeat_min_count=item.recent_repeat_min_count,
                recent_repeat_penalty=item.recent_repeat_penalty,
            )
            _emit_done(item.item_id, out, follow_up_queue=oversized_q)

        return results

    def close(self) -> None:
        if getattr(self, "batch_ext", None):
            self.l.llama_batch_ext_free(self.batch_ext)
            self.batch_ext = None
        if getattr(self, "ctx", None):
            self.l.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            self.l.llama_model_free(self.model)
            self.model = None
        self._dev_arr = None
        if getattr(self, "encoder", None):
            self.encoder.close()
            self.encoder = None
