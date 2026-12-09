# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CPU 4-bit N-gram PLE PTQ (arXiv:2610.31646) & Zero-Copy Pinned Gather.

Compresses Qwen3.8-Flash-Next's 51.2 GB FP8 N-gram PLE table (320M rows x 160 dim)
to 26.24 GB (-48.75% host RAM, 0 bytes VRAM) using a universal 16-level Gaussian
Lloyd-Max 4-bit codebook + 3-iter Error-fitted FP16 per-row scale packed into
82-byte contiguous rows ([80B nibbles | 2B fp16 scale], 2 cache lines vs 3 for FP8).

Also provides:
  - Fast 48-thread C++/OpenMP CPU packer & on-the-fly gatherer (`ple_q4_cpu.so`)
  - Zero-copy Triton GPU gather kernel reading 82B/row directly from pinned host RAM
  - Qwen4-Flash multi-PLE (1x/2x/4x) host RAM OOM-avoidance analyzer

Opt-in kill switch in SGLang: `SGLANG_PLE_Q4=1` (default 0).
"""
from __future__ import annotations

import importlib.util
import logging
import os
import threading
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Exact 16-level Gaussian N(0,1) Lloyd-Max codebook (arXiv:2610.31646)
LM4_CODEBOOK_VALUES: tuple[float, ...] = (
    -2.732596, -2.069017, -1.618050, -1.256173,
    -0.942343, -0.656756, -0.388047, -0.128397,
     0.128397,  0.388047,  0.656756,  0.942343,
     1.256173,  1.618050,  2.069017,  2.732596,
)
LM4_POS_VALUES: tuple[float, ...] = LM4_CODEBOOK_VALUES[8:]

_LOCK = threading.RLock()
_CPU_EXT = None
_CPU_EXT_FAILED = False


def is_ple_q4_enabled() -> bool:
    return os.environ.get("SGLANG_PLE_Q4", "0").strip().lower() in ("1", "true", "yes", "on")


def ple_q4_row_bytes(embedding_dim: int) -> int:
    if embedding_dim <= 0 or (embedding_dim % 2) != 0:
        raise ValueError(f"PLE Q4 requires positive even embedding_dim, got {embedding_dim}")
    return embedding_dim // 2 + 2


def _jit_cache_cpu_so_path() -> Optional[Path]:
    import hashlib
    import sys

    here = Path(__file__).resolve().parent
    src = here / "csrc" / "ple_q4_cpu.cpp"
    if not src.is_file():
        return None
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    cache_dir = Path(
        os.environ.get(
            "SGLANG_JIT_CACHE_DIR",
            os.path.expanduser("~/.cache/sglang/jit"),
        )
    )
    return cache_dir / f"ple_q4_cpu_{py_tag}_{src_hash}.so"


def _auto_build_cpu_so() -> Optional[Path]:
    import subprocess
    import sys

    here = Path(__file__).resolve().parent
    builder = here / "csrc" / "build_ple_q4_cpu.py"
    target = _jit_cache_cpu_so_path()
    if target is None or not builder.is_file():
        return None
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target.with_suffix(f".tmp.{os.getpid()}.so")
    try:
        res = subprocess.run(
            [sys.executable, str(builder), "--out", str(tmp_out)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not tmp_out.is_file():
            logger.warning(
                "[ple-q4] JIT build failed (rc=%s): %s",
                res.returncode,
                (res.stderr or res.stdout)[-400:],
            )
            return None
        os.replace(tmp_out, target)
        return target
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass


def load_cpu_ext():
    global _CPU_EXT, _CPU_EXT_FAILED
    if _CPU_EXT is not None:
        return _CPU_EXT
    if _CPU_EXT_FAILED:
        return None
    with _LOCK:
        if _CPU_EXT is not None:
            return _CPU_EXT
        if _CPU_EXT_FAILED:
            return None
        try:
            here = Path(__file__).resolve().parent
            so_path = here / "csrc" / "ple_q4_cpu.so"
            if not so_path.is_file():
                jit_so = _jit_cache_cpu_so_path()
                if jit_so is not None and jit_so.is_file():
                    so_path = jit_so
                else:
                    built = _auto_build_cpu_so()
                    if built is not None:
                        so_path = built
            if not so_path.is_file():
                raise FileNotFoundError(f"ple_q4_cpu.so not found at {so_path}")
            spec = importlib.util.spec_from_file_location("ple_q4_cpu", str(so_path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot load spec for {so_path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _CPU_EXT = mod
            return _CPU_EXT
        except Exception as exc:
            _CPU_EXT_FAILED = True
            logger.warning("[ple-q4] C++ CPU extension unavailable, falling back to PyTorch: %s", exc)
            return None


def pack_ple_fp8_to_q4_torch(
    src_fp8: torch.Tensor,
    n_iter: int = 3,
    chunk_rows: int = 65536,
) -> torch.Tensor:
    """Pure-PyTorch reference packer: FP8 E4M3 [N, D] -> packed Q4 uint8 [N, D//2 + 2]."""
    assert src_fp8.dim() == 2 and src_fp8.shape[1] % 2 == 0
    num_rows, dim = src_fp8.shape
    packed_w = dim // 2
    out = torch.empty((num_rows, packed_w + 2), dtype=torch.uint8, device="cpu")
    cb = torch.tensor(LM4_CODEBOOK_VALUES, dtype=torch.float32)
    mids = 0.5 * (cb[:-1] + cb[1:])

    for r0 in range(0, num_rows, chunk_rows):
        r1 = min(num_rows, r0 + chunk_rows)
        x = src_fp8[r0:r1].to(torch.float32)
        s = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        for _ in range(max(0, int(n_iter))):
            q = torch.bucketize(x / s, mids, right=True)
            c = cb[q]
            den = (c * c).sum(dim=-1, keepdim=True).clamp(min=1e-12)
            s = ((x * c).sum(dim=-1, keepdim=True) / den).clamp(min=1e-8)
        s_fp16 = s.squeeze(-1).to(torch.float16)
        s_q = s_fp16.to(torch.float32).unsqueeze(-1).clamp(min=1e-12)
        q = torch.bucketize(x / s_q, mids, right=True).to(torch.uint8)
        packed = (q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)
        out[r0:r1, :packed_w] = packed
        out[r0:r1, packed_w:] = s_fp16.view(torch.uint8).reshape(-1, 2)
    return out


def _default_pack_threads() -> int:
    # Zen 5 / AVX-512 saturates cleanly on physical cores without SMT contention.
    ncpu = os.cpu_count() or 16
    phys = (ncpu // 2) if ncpu > 24 else ncpu
    return max(1, min(24, phys))


def advise_ple_table(
    table: torch.Tensor,
    *,
    hugepage: bool = True,
    willneed: bool = False,
) -> int:
    """Apply page-aligned Linux madvise(MADV_HUGEPAGE / MADV_WILLNEED) on a CPU PLE table."""
    ext = load_cpu_ext()
    if ext is None or not hasattr(ext, "advise_table_cpu"):
        return 0
    if table.device.type != "cpu" or not table.is_contiguous():
        return 0
    return int(ext.advise_table_cpu(table, bool(hugepage), bool(willneed)))


def pack_ple_fp8_to_q4(
    src_fp8: torch.Tensor,
    dst_q4: Optional[torch.Tensor] = None,
    n_iter: int = 3,
    num_threads: int = 0,
) -> torch.Tensor:
    """Pack FP8 E4M3 PLE rows [N, D] into [N, D//2 + 2] 4-bit Lloyd-Max + FP16 scale."""
    assert src_fp8.dim() == 2 and src_fp8.shape[1] % 2 == 0
    num_rows, dim = src_fp8.shape
    row_bytes = ple_q4_row_bytes(dim)
    if dst_q4 is None:
        dst_q4 = torch.empty((num_rows, row_bytes), dtype=torch.uint8, device="cpu")
    ext = load_cpu_ext()
    if ext is not None and src_fp8.device.type == "cpu" and dst_q4.device.type == "cpu":
        src_c = src_fp8.contiguous()
        # Explicitly override OpenMP thread count because ModelRunner.load_model() calls
        # torch.set_num_threads(1), which would otherwise throttle 51.2 GB packing to 1 core.
        eff_threads = int(num_threads) if int(num_threads) > 0 else _default_pack_threads()
        ext.pack_fp8_to_q4_cpu(src_c, dst_q4, int(n_iter), eff_threads)
        return dst_q4
    packed = pack_ple_fp8_to_q4_torch(src_fp8.cpu(), n_iter=n_iter)
    dst_q4.copy_(packed)
    return dst_q4


def dequant_ple_q4_torch(
    table_q4: torch.Tensor,
    weight_scale: float = 1.0,
) -> torch.Tensor:
    """Pure-PyTorch reference dequantizer: packed Q4 uint8 [..., D//2+2] -> float32 [..., D]."""
    packed_w = table_q4.shape[-1] - 2
    dim = packed_w * 2
    flat = table_q4.reshape(-1, packed_w + 2)
    cb = torch.tensor(LM4_CODEBOOK_VALUES, dtype=torch.float32, device=table_q4.device)
    nib_lo = (flat[:, :packed_w] & 0x0F).to(torch.long)
    nib_hi = ((flat[:, :packed_w] >> 4) & 0x0F).to(torch.long)
    s16 = flat[:, packed_w:].contiguous().view(torch.float16).to(torch.float32)
    out = torch.empty((flat.shape[0], dim), dtype=torch.float32, device=table_q4.device)
    out[:, 0::2] = cb[nib_lo]
    out[:, 1::2] = cb[nib_hi]
    out.mul_(s16 * float(weight_scale))
    return out.reshape(*table_q4.shape[:-1], dim)


def gather_ple_q4_cpu(
    table_q4: torch.Tensor,
    ids: torch.Tensor,
    weight_scale: float = 1.0,
    out: Optional[torch.Tensor] = None,
    num_threads: int = 0,
) -> torch.Tensor:
    """CPU on-the-fly 4-bit Lloyd-Max gather -> BF16 (0 bytes VRAM)."""
    flat_ids = ids.reshape(-1).to(dtype=torch.int64, device="cpu").contiguous()
    dim = (table_q4.shape[1] - 2) * 2
    if out is None:
        out = torch.empty((*ids.shape, dim), dtype=torch.bfloat16, device="cpu")
    ext = load_cpu_ext()
    if ext is not None:
        ext.gather_q4_to_bf16_cpu(
            table_q4.contiguous(),
            flat_ids,
            out.reshape(-1, dim),
            float(weight_scale),
            int(num_threads),
        )
        return out
    rows = table_q4[flat_ids.clamp(0, table_q4.shape[0] - 1)]
    deq = dequant_ple_q4_torch(rows, weight_scale=weight_scale).to(torch.bfloat16)
    in_range = (flat_ids >= 0) & (flat_ids < table_q4.shape[0])
    deq = torch.where(in_range.unsqueeze(-1), deq, torch.zeros_like(deq))
    out.reshape(-1, dim).copy_(deq)
    return out


def gather_ple_fp8_cpu(
    table_fp8: torch.Tensor,
    ids: torch.Tensor,
    weight_scale: float = 1.0,
    out: Optional[torch.Tensor] = None,
    num_threads: int = 0,
) -> torch.Tensor:
    """CPU FP8 E4M3 baseline gather -> BF16 (for apples-to-apples CPU latency measurement)."""
    flat_ids = ids.reshape(-1).to(dtype=torch.int64, device="cpu").contiguous()
    dim = table_fp8.shape[1]
    if out is None:
        out = torch.empty((*ids.shape, dim), dtype=torch.bfloat16, device="cpu")
    ext = load_cpu_ext()
    if ext is not None:
        ext.gather_fp8_to_bf16_cpu(
            table_fp8.contiguous(),
            flat_ids,
            out.reshape(-1, dim),
            float(weight_scale),
            int(num_threads),
        )
        return out
    rows = table_fp8[flat_ids.clamp(0, table_fp8.shape[0] - 1)].to(torch.float32) * float(weight_scale)
    in_range = (flat_ids >= 0) & (flat_ids < table_fp8.shape[0])
    rows = torch.where(in_range.unsqueeze(-1), rows, torch.zeros_like(rows)).to(torch.bfloat16)
    out.reshape(-1, dim).copy_(rows)
    return out


@triton.jit
def _gather_ple_q4_from_pinned_kernel(
    weight_q4_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    row_stride_bytes,
    tp_vocab_start,
    tp_vocab_end,
    BLOCK_D: tl.constexpr,
    ALIGNED_SCALE: tl.constexpr,
):
    """Zero-copy Triton GPU gather from pinned 82B/row 4-bit Lloyd-Max PLE host RAM (0 VRAM)."""
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)

    base_u8 = weight_q4_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8)) + local_idx * row_stride_bytes
    packed_w = embedding_dim // 2

    # Read 2-byte FP16 per-row scale from bytes [packed_w, packed_w + 1]
    if ALIGNED_SCALE:
        scale_ptr = (base_u8 + packed_w).to(tl.pointer_type(tl.float16))
        row_scale = tl.load(scale_ptr).to(tl.float32)
    else:
        s_lo = tl.load(base_u8 + packed_w).to(tl.uint16)
        s_hi = tl.load(base_u8 + packed_w + 1).to(tl.uint16)
        s_u16 = s_lo | (s_hi << 8)
        row_scale = s_u16.to(tl.float16, bitcast=True).to(tl.float32)

    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    byte_idx = offsets >> 1
    packed_b = tl.load(base_u8 + byte_idx, mask=mask, other=0)
    q = tl.where((offsets & 1) == 0, packed_b & 0x0F, (packed_b >> 4) & 0x0F)

    # Register-only 16-level symmetric Gaussian Lloyd-Max decode (zero VRAM LUT)
    is_neg = q < 8
    m = tl.where(is_neg, 7 - q, q - 8)
    mag = tl.where(m == 0, 0.128397,
          tl.where(m == 1, 0.388047,
          tl.where(m == 2, 0.656756,
          tl.where(m == 3, 0.942343,
          tl.where(m == 4, 1.256173,
          tl.where(m == 5, 1.618050,
          tl.where(m == 6, 2.069017, 2.732596)))))))
    val = tl.where(is_neg, -mag, mag) * row_scale
    val_bf16 = tl.where(in_range, val, 0.0).to(tl.bfloat16)

    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        val_bf16,
        mask=mask,
    )


def gather_ple_q4_pinned_gpu(
    weight_q4_pinned: torch.Tensor,
    input_ids: torch.Tensor,
    embedding_dim: int,
    tp_vocab_start: int = 0,
    tp_vocab_end: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch zero-copy Triton gather from pinned host Q4 table [N, D//2+2] -> GPU BF16."""
    if tp_vocab_end is None:
        tp_vocab_end = int(weight_q4_pinned.shape[0])
    expected_shape = (*input_ids.shape, embedding_dim)
    if out is None:
        out = torch.empty(expected_shape, dtype=torch.bfloat16, device=input_ids.device)
    flat_ids = input_ids.reshape(-1).long()
    if flat_ids.numel():
        block_d = triton.next_power_of_2(embedding_dim)
        row_bytes = ple_q4_row_bytes(embedding_dim)
        packed_w = embedding_dim // 2
        ptr = int(weight_q4_pinned.data_ptr())
        aligned_scale = ((ptr % 2) == 0) and ((packed_w % 2) == 0) and ((row_bytes % 2) == 0)
        _gather_ple_q4_from_pinned_kernel[(flat_ids.numel(),)](
            ptr,
            flat_ids,
            out,
            embedding_dim=embedding_dim,
            row_stride_bytes=row_bytes,
            tp_vocab_start=tp_vocab_start,
            tp_vocab_end=tp_vocab_end,
            BLOCK_D=block_d,
            ALIGNED_SCALE=aligned_scale,
        )
    return out


def qwen4_host_ram_budget(
    ple_layers: int = 4,
    rows_per_layer: int = 320_000_000,
    dim: int = 160,
    host_ram_gib: float = 251.0,
    fixed_host_gib: float = 113.3,
) -> dict[str, float | bool]:
    """Compute host RAM occupancy for FP8 vs 4-bit Lloyd-Max PLE across multi-PLE Qwen4-Flash."""
    gib = float(1 << 30)
    fp8_bytes = ple_layers * rows_per_layer * dim
    q4_bytes = ple_layers * rows_per_layer * ple_q4_row_bytes(dim)
    fp8_gib = fp8_bytes / gib
    q4_gib = q4_bytes / gib
    return {
        "ple_layers": ple_layers,
        "fp8_ple_gb": round(fp8_bytes / 1e9, 2),
        "q4_ple_gb": round(q4_bytes / 1e9, 2),
        "reduction_pct": round((1.0 - q4_bytes / fp8_bytes) * 100.0, 2),
        "ram_freed_gib": round(fp8_gib - q4_gib, 2),
        "fp8_total_host_gib": round(fixed_host_gib + fp8_gib, 2),
        "q4_total_host_gib": round(fixed_host_gib + q4_gib, 2),
        "fp8_fits_251gib": (fixed_host_gib + fp8_gib) <= (host_ram_gib - 10.0),
        "q4_fits_251gib": (fixed_host_gib + q4_gib) <= (host_ram_gib - 10.0),
    }
