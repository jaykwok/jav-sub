"""GGUF header inspection and adaptive VRAM slot/context planner for llama-server."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

from core.errors import FatalCudaError
from core.gpu import probe_nvidia_gpus
from core.settings import ConfigSnapshot

_GGUF_MAGIC = b"GGUF"
_Q8_0_BYTES_PER_ELEM = 34.0 / 32.0
_BASE_OVERHEAD_MIB = 280.0
_EXTRA_SLOT_OVERHEAD_MIB = 32.0
_MIN_FREE_RESERVE_MIB = 512.0
_MIN_TOTAL_RESERVE_MIB = 2176.0

_ADAPTIVE_LADDER: tuple[tuple[int, int], ...] = (
    (1, 4096),
    (2, 4096),
    (3, 4096),
    (3, 6144),
    (4, 6144),
    (4, 8192),
)


@dataclass(frozen=True)
class GgufGeometry:
    weights_mib: float
    n_layer: int
    n_head_kv: int
    head_dim_k: int
    head_dim_v: int


DEFAULT_HYMT3_GEOMETRY = GgufGeometry(
    weights_mib=4907.2,
    n_layer=32,
    n_head_kv=8,
    head_dim_k=128,
    head_dim_v=128,
)


@dataclass(frozen=True)
class LlamaVramPlan:
    ctx_per_slot: int
    parallel: int
    total_ctx: int
    focus_radius: int
    focus_context_chars: int
    estimated_vram_mib: float


_SCALAR_SIZES: dict[int, str] = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


def _skip_or_read(fh, vtype: int, keep: bool):
    fmt = _SCALAR_SIZES.get(vtype)
    if fmt is not None:
        raw = fh.read(struct.calcsize(fmt))
        return struct.unpack(fmt, raw)[0] if keep and len(raw) == struct.calcsize(fmt) else None
    if vtype == 8:
        slen = struct.unpack("<Q", fh.read(8))[0]
        data = fh.read(slen)
        return data.decode("utf-8", errors="replace") if keep else None
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", fh.read(12))
        elem_fmt = _SCALAR_SIZES.get(elem_type)
        if elem_fmt is not None:
            fh.seek(struct.calcsize(elem_fmt) * count, 1)
        else:
            for _ in range(count):
                _skip_or_read(fh, elem_type, False)
        return None
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def inspect_gguf_geometry(gguf_path: Path) -> GgufGeometry:
    try:
        weights_mib = gguf_path.stat().st_size / (1024.0 * 1024.0)
        with gguf_path.open("rb") as fh:
            if fh.read(4) != _GGUF_MAGIC:
                return DEFAULT_HYMT3_GEOMETRY
            version = struct.unpack("<I", fh.read(4))[0]
            if version not in (2, 3):
                return DEFAULT_HYMT3_GEOMETRY
            _n_tensors, n_kv = struct.unpack("<QQ", fh.read(16))
            wanted_suffixes = (
                ".block_count",
                ".attention.head_count_kv",
                ".attention.head_count",
                ".attention.key_length",
                ".attention.value_length",
                ".embedding_length",
            )
            found: dict[str, int] = {}
            for _ in range(min(n_kv, 4096)):
                klen = struct.unpack("<Q", fh.read(8))[0]
                key = fh.read(klen).decode("utf-8", errors="replace")
                vtype = struct.unpack("<I", fh.read(4))[0]
                keep = key.endswith(wanted_suffixes)
                val = _skip_or_read(fh, vtype, keep)
                if keep and isinstance(val, int):
                    for suf in wanted_suffixes:
                        if key.endswith(suf):
                            found[suf] = val
            n_layer = found.get(".block_count", 32)
            n_head = found.get(".attention.head_count", 32)
            n_head_kv = found.get(".attention.head_count_kv", 8)
            n_embd = found.get(".embedding_length", 4096)
            default_hd = max(64, n_embd // max(1, n_head))
            hd_k = found.get(".attention.key_length", default_hd)
            hd_v = found.get(".attention.value_length", default_hd)
            return GgufGeometry(
                weights_mib=weights_mib,
                n_layer=n_layer,
                n_head_kv=n_head_kv,
                head_dim_k=hd_k,
                head_dim_v=hd_v,
            )
    except Exception:
        return DEFAULT_HYMT3_GEOMETRY


def estimate_vram_mib(geom: GgufGeometry, parallel: int, ctx_per_slot: int) -> float:
    total_tokens = max(1, parallel) * max(512, ctx_per_slot)
    kv_elems = geom.n_layer * geom.n_head_kv * (geom.head_dim_k + geom.head_dim_v) * total_tokens
    kv_mib = (kv_elems * _Q8_0_BYTES_PER_ELEM) / (1024.0 * 1024.0)
    overhead = _BASE_OVERHEAD_MIB + max(0, parallel - 1) * _EXTRA_SLOT_OVERHEAD_MIB
    return round(geom.weights_mib + kv_mib + overhead, 1)


def plan_llama_vram(gguf_path: Path, snapshot: ConfigSnapshot) -> LlamaVramPlan:
    geom = inspect_gguf_geometry(gguf_path)
    cfg_ctx = snapshot.get("LLAMACPP_CTX_SIZE", "auto")
    cfg_par = snapshot.get("LLAMACPP_PARALLEL", "auto")

    gpus = probe_nvidia_gpus()
    if not gpus:
        raise FatalCudaError(
            "未检测到可用的 NVIDIA CUDA 显卡，无法启动本地翻译服务。"
        )
    gpu = gpus[0]

    if isinstance(cfg_ctx, int) and isinstance(cfg_par, int):
        est = estimate_vram_mib(geom, cfg_par, cfg_ctx)
        return LlamaVramPlan(
            ctx_per_slot=cfg_ctx,
            parallel=cfg_par,
            total_ctx=cfg_ctx * cfg_par,
            focus_radius=6 if cfg_ctx >= 6144 else 4,
            focus_context_chars=3200 if cfg_ctx >= 6144 else 2400,
            estimated_vram_mib=est,
        )

    free_budget = float(gpu.free_mb) - max(_MIN_FREE_RESERVE_MIB, gpu.total_mb * 0.06)
    total_budget = float(gpu.total_mb) - max(_MIN_TOTAL_RESERVE_MIB, gpu.total_mb * 0.12)
    effective_budget = min(free_budget, total_budget)

    chosen: tuple[int, int] | None = None
    for parallel, ctx_slot in _ADAPTIVE_LADDER:
        if isinstance(cfg_par, int) and parallel != cfg_par:
            continue
        if isinstance(cfg_ctx, int) and ctx_slot != cfg_ctx:
            continue
        if estimate_vram_mib(geom, parallel, ctx_slot) <= effective_budget:
            chosen = (parallel, ctx_slot)

    if chosen is None:
        min_par = cfg_par if isinstance(cfg_par, int) else 1
        min_ctx = cfg_ctx if isinstance(cfg_ctx, int) else 4096
        needed = estimate_vram_mib(geom, min_par, min_ctx)
        if float(gpu.free_mb) < needed - 128.0:
            raise FatalCudaError(
                f"显卡当前可用显存不足以运行本地 Hy-MT3-7B 模型（可用 {gpu.free_mb} MiB，最低需约 {needed:.0f} MiB），"
                "请关闭其他占用显存的程序，或改用 API 翻译 / 仅日文模式。"
            )
        chosen = (min_par, min_ctx)

    par, ctx_s = chosen
    est = estimate_vram_mib(geom, par, ctx_s)
    return LlamaVramPlan(
        ctx_per_slot=ctx_s,
        parallel=par,
        total_ctx=par * ctx_s,
        focus_radius=6 if ctx_s >= 6144 else 4,
        focus_context_chars=3200 if ctx_s >= 6144 else 2400,
        estimated_vram_mib=est,
    )
