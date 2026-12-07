# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""JIT-compiled SM120 zero-SMEM warp-shuffle RHT-256 CUDA kernels (ctypes, CUDA-graph safe)."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_LIB = None
_LIB_FAILED = False
_LOGGED_ACTIVE = False


def _find_nvcc() -> Optional[str]:
    for cand in (
        os.environ.get("CUDACXX"),
        os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"),
        shutil.which("nvcc"),
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _cache_dir() -> str:
    base = os.environ.get(
        "HB_1K_JIT_CACHE_DIR",
        os.environ.get("SGLANG_JIT_CACHE_DIR", os.path.expanduser("~/.cache/sglang/jit")),
    )
    os.makedirs(base, exist_ok=True)
    return base


def _load_lib():
    global _LIB, _LIB_FAILED, _LOGGED_ACTIVE
    if _LIB is not None:
        return _LIB
    if _LIB_FAILED:
        return None

    cu_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rht256_sm120.cu")
    if not os.path.isfile(cu_path):
        _LIB_FAILED = True
        return None
    with open(cu_path, "rb") as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()[:16]

    arch = os.environ.get("HB_1K_CUDA_ARCH", "sm_120a")
    so_path = os.path.join(_cache_dir(), f"rht256_{arch}_{src_hash}.so")

    if not os.path.isfile(so_path):
        nvcc = _find_nvcc()
        if nvcc is None:
            logger.warning("[hb-1k-kernel] rht256_cuda: nvcc not found; falling back to Triton")
            _LIB_FAILED = True
            return None
        cuda_root = os.path.dirname(os.path.dirname(nvcc))
        inc_dir = os.path.join(cuda_root, "targets", "x86_64-linux", "include")
        lib_dir = os.path.join(cuda_root, "targets", "x86_64-linux", "lib")
        tmp_so = f"{so_path}.tmp.{os.getpid()}"
        cmd = [
            nvcc,
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            f"-arch={arch}",
            "-shared",
            "-Xcompiler",
            "-fPIC",
        ]
        for ccbin in ("/usr/bin/g++-13", "/usr/bin/g++"):
            if os.path.isfile(ccbin) and os.access(ccbin, os.X_OK):
                cmd += ["-ccbin", ccbin]
                break
        if os.path.isdir(inc_dir):
            cmd += [f"-I{inc_dir}"]
        if os.path.isdir(lib_dir):
            cmd += [f"-L{lib_dir}", "-Xlinker", f"-rpath,{lib_dir}"]
        cmd += ["-o", tmp_so, cu_path, "-lcudart"]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                logger.warning(
                    "[hb-1k-kernel] rht256_cuda nvcc failed (rc=%d): %s",
                    res.returncode,
                    (res.stderr or res.stdout)[-500:],
                )
                try:
                    os.unlink(tmp_so)
                except OSError:
                    pass
                _LIB_FAILED = True
                return None
            os.replace(tmp_so, so_path)
        except Exception as exc:
            logger.warning("[hb-1k-kernel] rht256_cuda compile error: %s", exc)
            _LIB_FAILED = True
            return None

    try:
        lib = ctypes.CDLL(so_path)
        lib.hb_rht256_forward_bf16.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.hb_rht256_forward_bf16.restype = ctypes.c_int

        lib.hb_fused_gated_rmsnorm_rht256_bf16.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_float, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.hb_fused_gated_rmsnorm_rht256_bf16.restype = ctypes.c_int

        lib.hb_fused_gated_rmsnorm_rht256_zscale_bf16.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_float, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.hb_fused_gated_rmsnorm_rht256_zscale_bf16.restype = ctypes.c_int

        lib.hb_fused_sigmoid_mul_rht256_bf16.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.hb_fused_sigmoid_mul_rht256_bf16.restype = ctypes.c_int

        _LIB = lib
        if not _LOGGED_ACTIVE:
            _LOGGED_ACTIVE = True
            logger.info("[hb-1k-kernel] rht256_sm120 CUDA active (%s)", os.path.basename(so_path))
        return _LIB
    except Exception as exc:
        logger.warning("[hb-1k-kernel] rht256_cuda load error: %s", exc)
        _LIB_FAILED = True
        return None


def _pick_warps(total_blocks: int) -> int:
    override = os.environ.get("HB_1K_RHT_CUDA_WARPS")
    if override in ("1", "2", "4"):
        return int(override)
    # Measured fastest on RTX PRO 6000 Blackwell: w=4 beats w=1,2 across GDN/QSA/H22
    return 4


def rht256_forward_cuda(
    x: torch.Tensor,
    signs: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    warps_per_cta: Optional[int] = None,
    use_pdl: bool = True,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    if (
        x.dtype != torch.bfloat16
        or signs.dtype != torch.float32
        or signs.shape != (256,)
        or not signs.is_contiguous()
        or x.stride(1) != 1
        or (x.stride(0) % 8) != 0
        or (x.shape[1] % 256) != 0
    ):
        return None
    if out is None:
        out = torch.empty_like(x)
    elif out.dtype != torch.bfloat16 or out.stride(1) != 1 or (out.stride(0) % 8) != 0:
        return None
    m, k = x.shape
    bpr = k // 256
    wpc = warps_per_cta if warps_per_cta is not None else _pick_warps(m * bpr)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    err = lib.hb_rht256_forward_bf16(
        x.data_ptr(),
        signs.data_ptr(),
        out.data_ptr(),
        int(m),
        int(bpr),
        int(x.stride(0)),
        int(out.stride(0)),
        int(wpc),
        int(bool(use_pdl)),
        int(stream),
    )
    if err != 0:
        raise RuntimeError(f"hb_rht256_forward_bf16 cudaError={err}")
    return out


def fused_gated_rmsnorm_rht256_cuda(
    x: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    signs: torch.Tensor,
    *,
    sigmoid_gate: bool = False,
    out: Optional[torch.Tensor] = None,
    normed_out: Optional[torch.Tensor] = None,
    warps_per_cta: Optional[int] = None,
    use_pdl: bool = True,
    z_scale: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    if (
        x.dtype != torch.bfloat16
        or z.dtype != torch.bfloat16
        or norm_weight.dtype not in (torch.bfloat16, torch.float32)
        or norm_weight.numel() != 128
        or not norm_weight.is_contiguous()
        or signs.dtype != torch.float32
        or signs.shape != (256,)
        or not signs.is_contiguous()
        or x.stride(1) != 1
        or z.stride(1) != 1
        or (x.stride(0) % 8) != 0
        or (z.stride(0) % 8) != 0
        or (x.shape[1] % 256) != 0
    ):
        return None
    if z_scale is not None:
        if (
            z_scale.dtype != torch.float32
            or not z_scale.is_contiguous()
            or z_scale.numel() < x.shape[0]
        ):
            return None
    if out is None:
        out = torch.empty_like(x)
    elif out.dtype != torch.bfloat16 or out.stride(1) != 1 or (out.stride(0) % 8) != 0:
        return None
    if normed_out is not None and (
        normed_out is out
        or normed_out.dtype != torch.bfloat16
        or normed_out.shape != x.shape
        or normed_out.stride(1) != 1
        or (normed_out.stride(0) % 8) != 0
    ):
        return None
    m, k = x.shape
    bpr = k // 256
    wpc = warps_per_cta if warps_per_cta is not None else _pick_warps(m * bpr)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    if z_scale is not None:
        err = lib.hb_fused_gated_rmsnorm_rht256_zscale_bf16(
            x.data_ptr(),
            z.data_ptr(),
            norm_weight.data_ptr(),
            signs.data_ptr(),
            out.data_ptr(),
            normed_out.data_ptr() if normed_out is not None else 0,
            z_scale.data_ptr(),
            int(m),
            int(bpr),
            int(x.stride(0)),
            int(z.stride(0)),
            int(out.stride(0)),
            int(normed_out.stride(0)) if normed_out is not None else 0,
            float(eps),
            int(bool(sigmoid_gate)),
            int(norm_weight.dtype == torch.float32),
            int(wpc),
            int(bool(use_pdl)),
            int(stream),
        )
        if err != 0:
            raise RuntimeError(f"hb_fused_gated_rmsnorm_rht256_zscale_bf16 cudaError={err}")
        return out
    err = lib.hb_fused_gated_rmsnorm_rht256_bf16(
        x.data_ptr(),
        z.data_ptr(),
        norm_weight.data_ptr(),
        signs.data_ptr(),
        out.data_ptr(),
        normed_out.data_ptr() if normed_out is not None else 0,
        int(m),
        int(bpr),
        int(x.stride(0)),
        int(z.stride(0)),
        int(out.stride(0)),
        int(normed_out.stride(0)) if normed_out is not None else 0,
        float(eps),
        int(bool(sigmoid_gate)),
        int(norm_weight.dtype == torch.float32),
        int(wpc),
        int(bool(use_pdl)),
        int(stream),
    )
    if err != 0:
        raise RuntimeError(f"hb_fused_gated_rmsnorm_rht256_bf16 cudaError={err}")
    return out


def fused_sigmoid_mul_rht256_cuda(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    signs: torch.Tensor,
    *,
    inplace: bool = True,
    out: Optional[torch.Tensor] = None,
    gated_out: Optional[torch.Tensor] = None,
    warps_per_cta: Optional[int] = None,
    use_pdl: bool = True,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    if (
        attn_output.dtype != torch.bfloat16
        or gate.dtype != torch.bfloat16
        or signs.dtype != torch.float32
        or signs.shape != (256,)
        or not signs.is_contiguous()
        or attn_output.stride(1) != 1
        or (attn_output.stride(0) % 8) != 0
    ):
        return None
    if gate.ndim == 3 and attn_output.ndim == 2:
        num_tokens, num_heads, head_dim = gate.shape
        if head_dim != 256 or gate.stride(2) != 1:
            return None
        gate_stride_row = gate.stride(0)
        gate_stride_head = gate.stride(1)
    else:
        num_tokens, hidden_dim = attn_output.shape
        if hidden_dim % 256 != 0 or gate.stride(1) != 1:
            return None
        num_heads = hidden_dim // 256
        gate_stride_row = gate.stride(0)
        gate_stride_head = 256
    if (gate_stride_row % 8) != 0 or (gate_stride_head % 8) != 0:
        return None
    if out is None:
        out = attn_output if inplace else torch.empty_like(attn_output)
    elif out.dtype != torch.bfloat16 or out.stride(1) != 1 or (out.stride(0) % 8) != 0:
        return None
    if gated_out is not None and (
        gated_out is out
        or gated_out.dtype != torch.bfloat16
        or gated_out.shape != attn_output.shape
        or gated_out.stride(1) != 1
        or (gated_out.stride(0) % 8) != 0
    ):
        return None
    wpc = warps_per_cta if warps_per_cta is not None else _pick_warps(num_tokens * num_heads)
    stream = torch.cuda.current_stream(attn_output.device).cuda_stream
    err = lib.hb_fused_sigmoid_mul_rht256_bf16(
        out.data_ptr(),
        gated_out.data_ptr() if gated_out is not None else 0,
        attn_output.data_ptr(),
        gate.data_ptr(),
        signs.data_ptr(),
        int(num_tokens),
        int(num_heads),
        int(attn_output.stride(0)),
        int(out.stride(0)),
        int(gated_out.stride(0)) if gated_out is not None else 0,
        int(gate_stride_row),
        int(gate_stride_head),
        int(wpc),
        int(bool(use_pdl)),
        int(stream),
    )
    if err != 0:
        raise RuntimeError(f"hb_fused_sigmoid_mul_rht256_bf16 cudaError={err}")
    return out
