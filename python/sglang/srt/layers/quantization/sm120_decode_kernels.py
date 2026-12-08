# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""JIT-compiled SM120 Native CUDA Decode/Verify Kernels (ctypes, CUDA-graph safe).

Wraps `sm120_decode_kernels.cu` for:
  1. Dense NVFP4 GEMV (`sm120_nvfp4_gemv`)
  2. HyperConnection Mix2 (`sm120_hc_k0`, `sm120_hc_k1_nvfp4`, `sm120_hc_k1_fp8`, `sm120_hc_k2_fp8_perm`)
  3. Fused MoE Router + Softmax Top-10 + VT MaskTail (`sm120_fused_router_top10`)
  4. Fused Shared Expert (`sm120_shared_gate_up_silu_sgate`, `sm120_fp8_gemv`)
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
from typing import Optional, Tuple

import torch

from sglang.kernels.triton_pdl import PDL

logger = logging.getLogger(__name__)

_LIB = None
_LIB_FAILED = False
_LOGGED_ACTIVE = False

# Pre-allocated CUDA-graph-safe per-(device, slot) workspaces
_WS_FLOATS = 1 << 20   # 1M floats = 4 MB per slot
_WS_COUNTERS = 2048
_WS_CACHE: dict = {}
_ROUTER_WS_CACHE: dict = {}
_HC_TACT_CACHE: dict = {}
_HC_BARRIER_CACHE: dict = {}
_HC_FUSED_WS_CACHE: dict = {}
_SE_WS_CACHE: dict = {}


def _find_nvcc() -> Optional[str]:
    for cand in (
        os.environ.get("CUDACXX"),
        os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"),
        shutil.which("nvcc"),
        "/usr/local/cuda/bin/nvcc",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _cache_dir() -> str:
    base = os.environ.get(
        "HB_V4_JIT_CACHE_DIR",
        os.environ.get("SGLANG_JIT_CACHE_DIR", os.path.expanduser("~/.cache/sglang/jit")),
    )
    os.makedirs(base, exist_ok=True)
    return base


def get_so_path() -> Tuple[str, str]:
    cu_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sm120_decode_kernels.cu")
    with open(cu_path, "rb") as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()[:16]
    so_path = os.path.join(_cache_dir(), f"sm120_decode_kernels_sm120a_{src_hash}.so")
    return cu_path, so_path


def build_so(force: bool = False) -> Optional[str]:
    cu_path, so_path = get_so_path()
    if not os.path.isfile(cu_path):
        return None
    if os.path.isfile(so_path) and not force:
        return so_path
    nvcc = _find_nvcc()
    if nvcc is None:
        logger.warning("[hb-v4-sub5ms] sm120_decode_kernels: nvcc not found")
        return None
    cuda_root = os.path.dirname(os.path.dirname(nvcc))
    inc_dir = os.path.join(cuda_root, "targets", "x86_64-linux", "include")
    lib_dir = os.path.join(cuda_root, "lib")
    tmp_so = f"{so_path}.tmp.{os.getpid()}"
    cmd = [
        nvcc,
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        "-gencode=arch=compute_120a,code=sm_120a",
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
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        logger.warning(
            "[hb-v4-sub5ms] sm120_decode_kernels nvcc failed (rc=%d): %s",
            res.returncode,
            (res.stderr or res.stdout)[-800:],
        )
        try:
            os.unlink(tmp_so)
        except OSError:
            pass
        return None
    os.replace(tmp_so, so_path)
    return so_path


def _load_lib():
    global _LIB, _LIB_FAILED, _LOGGED_ACTIVE
    if _LIB is not None:
        return _LIB
    if _LIB_FAILED:
        return None
    so_path = build_so(force=False)
    if so_path is None:
        _LIB_FAILED = True
        return None
    try:
        lib = ctypes.CDLL(so_path)
        u64 = ctypes.c_uint64
        i64 = ctypes.c_int64
        i32 = ctypes.c_int
        f32 = ctypes.c_float

        lib.hb_sm120_nvfp4_gemv_bf16.argtypes = [
            u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32,
            i64, i64, i64, i64, i64, i32,
            i32, i32, i32, u64,
        ]
        lib.hb_sm120_nvfp4_gemv_bf16.restype = i32

        lib.hb_sm120_hc_k0_stats_apply.argtypes = [
            u64, u64, u64, u64, u64,
            u64, u64,
            u64, u64, u64, u64, u64,
            i32, i32, i32, f32,
            i32, i32, i32, i32,
            i32, u64,
        ]
        lib.hb_sm120_hc_k0_stats_apply.restype = i32

        lib.hb_sm120_hc_k1_down_nvfp4.argtypes = [
            u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, f32,
            i32, i32, u64,
        ]
        lib.hb_sm120_hc_k1_down_nvfp4.restype = i32

        lib.hb_sm120_hc_k1_down_fp8.argtypes = [
            u64, u64, u64, u64, u64, u64,
            i32, i32, i32, f32,
            i32, i32, u64,
        ]
        lib.hb_sm120_hc_k1_down_fp8.restype = i32

        lib.hb_sm120_hc_k2_up_fp8_perm.argtypes = [
            u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32,
            i32, i32, i32, u64,
        ]
        lib.hb_sm120_hc_k2_up_fp8_perm.restype = i32

        lib.hb_sm120_fused_router_512x2560_top10.argtypes = [
            u64, u64, u64, u64, u64, u64, i32, u64, u64,
            i32, i32, u64,
        ]
        lib.hb_sm120_fused_router_512x2560_top10.restype = i32

        lib.hb_sm120_shared_gate_up_silu_sgate.argtypes = [
            u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, i32, u64,
        ]
        lib.hb_sm120_shared_gate_up_silu_sgate.restype = i32

        lib.hb_sm120_fp8_gemv_bf16.argtypes = [
            u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32,
            i64, i64, i64, i32,
            i32, i32, i32, i32, u64,
        ]
        lib.hb_sm120_fp8_gemv_bf16.restype = i32

        lib.hb_sm120_bf16_gemv_ba.argtypes = [
            u64, u64, u64, u64,
            i32, i32, i32,
            i64, i64, i64, i32,
            i32, u64,
        ]
        lib.hb_sm120_bf16_gemv_ba.restype = i32

        lib.hb_sm120_router_2k_top10.argtypes = [
            u64, u64, u64, u64, u64, u64, i32, u64, u64,
            i32, i32, u64,
        ]
        lib.hb_sm120_router_2k_top10.restype = i32

        lib.hb_sm120_router_softmax_top10_vt.argtypes = [
            u64, u64, i32, u64, u64, i32, i32, u64,
        ]
        lib.hb_sm120_router_softmax_top10_vt.restype = i32

        lib.hb_sm120_gdn_wy_output_only.argtypes = [
            u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32,
            i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64,
            f32, i32, i32, u64,
        ]
        lib.hb_sm120_gdn_wy_output_only.restype = i32

        lib.hb_sm120_nvfp4_outproj_v3.argtypes = [
            u64, u64, u64, u64, u64,
            i32, i32, i32,
            i64, i64, i64, i64,
            i32, i32, u64,
        ]
        lib.hb_sm120_nvfp4_outproj_v3.restype = i32

        lib.hb_sm120_hc_k2_up_mxfp6_perm.argtypes = [
            u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32,
            i32, i32, i32, u64,
        ]
        lib.hb_sm120_hc_k2_up_mxfp6_perm.restype = i32

        lib.hb_sm120_hc_k1_k2_fused_mxfp6.argtypes = [
            u64, u64, u64, u64, u64, u64, u64,
            u64, u64,
            u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32,
            i32, u64,
        ]
        lib.hb_sm120_hc_k1_k2_fused_mxfp6.restype = i32

        lib.hb_sm120_hc_k1_k2_fused_fp8.argtypes = [
            u64, u64, u64, u64, u64, u64,
            u64, u64,
            u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32,
            i32, u64,
        ]
        lib.hb_sm120_hc_k1_k2_fused_fp8.restype = i32

        lib.hb_sm120_hc_k1_k2_fused_nvfp4.argtypes = [
            u64, u64, u64, u64, u64, u64, u64,
            u64, u64,
            u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32,
            i32, u64,
        ]
        lib.hb_sm120_hc_k1_k2_fused_nvfp4.restype = i32

        lib.hb_sm120_se_fused_nvfp4.argtypes = [
            u64, u64, u64, u64, u64, u64, u64, u64,
            u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, u64,
        ]
        lib.hb_sm120_se_fused_nvfp4.restype = i32

        lib.hb_sm120_nvfp4_outproj_v4.argtypes = [
            u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32,
            i64, i64, i64, i64,
            i32, i32, i32, u64,
        ]
        lib.hb_sm120_nvfp4_outproj_v4.restype = i32

        lib.hb_sm120_hc_k2_up_nvfp4_perm.argtypes = [
            u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, f32,
            i32, i32, i32, u64,
        ]
        lib.hb_sm120_hc_k2_up_nvfp4_perm.restype = i32

        lib.hb_sm120_shared_gate_up_mxfp6_silu_sgate.argtypes = [
            u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, u64,
        ]
        lib.hb_sm120_shared_gate_up_mxfp6_silu_sgate.restype = i32

        lib.hb_sm120_mxfp6_gemv_bf16.argtypes = [
            u64, u64, u64, u64, u64, u64,
            i32, i32, i32,
            i64, i64, i64, i32,
            i32, i32, u64,
        ]
        lib.hb_sm120_mxfp6_gemv_bf16.restype = i32

        lib.hb_sm120_shared_gate_up_nvfp4_silu_sgate.argtypes = [
            u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, u64,
        ]
        lib.hb_sm120_shared_gate_up_nvfp4_silu_sgate.restype = i32

        lib.hb_sm120_nvfp4_gemv_k64_bf16.argtypes = [
            u64, u64, u64, u64, u64,
            i32, i32, i32,
            i64, i64, i64, i64,
            i32, i32, i32, u64,
        ]
        lib.hb_sm120_nvfp4_gemv_k64_bf16.restype = i32

        lib.hb_sm120_nvfp4_qkvz_ba_fused.argtypes = [
            u64, u64, u64, u64, u64,
            u64, u64, u64, u64,
            i32, i32, i32, i32, i32, i32,
            i64, i64, i64, i64, i64, i64, i64,
            i32, i32, i32, u64,
        ]
        lib.hb_sm120_nvfp4_qkvz_ba_fused.restype = i32

        _LIB = lib
        if not _LOGGED_ACTIVE:
            _LOGGED_ACTIVE = True
            logger.info("[hb-v4-sub5ms] sm120_decode_kernels CUDA active (%s)", os.path.basename(so_path))
        return _LIB
    except Exception as exc:
        logger.warning("[hb-v4-sub5ms] sm120_decode_kernels load error: %s", exc)
        _LIB_FAILED = True
        return None


def _current_slot() -> int:
    try:
        from sglang.srt.layers.quantization import w8a16_gemv as _w8
        return int(getattr(_w8, "_SLOT", 0))
    except Exception:
        return 0


def _norm_dev(device: torch.device) -> Tuple[str, int]:
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else (
        torch.cuda.current_device() if dev.type == "cuda" else 0
    )
    return (dev.type, int(idx))


def _get_ws(device: torch.device, slot: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    if slot is None:
        slot = _current_slot()
    key = (_norm_dev(device), slot)
    ws = _WS_CACHE.get(key)
    if ws is None:
        ws = (
            torch.empty(_WS_FLOATS, dtype=torch.float32, device=device),
            torch.zeros(_WS_COUNTERS, dtype=torch.int32, device=device),
        )
        _WS_CACHE[key] = ws
    return ws


def _get_router_ws(device: torch.device, slot: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if slot is None:
        slot = _current_slot()
    key = (_norm_dev(device), slot)
    ws = _ROUTER_WS_CACHE.get(key)
    if ws is None:
        ws = (
            torch.empty((32 * 5 * 32 * 16,), dtype=torch.float32, device=device),
            torch.empty((64, 512), dtype=torch.bfloat16, device=device),
            torch.zeros((33,), dtype=torch.int32, device=device),
        )
        _ROUTER_WS_CACHE[key] = ws
    return ws


def _get_hc_tact(device: torch.device, max_m: int = 64, lowrank: int = 320, slot: Optional[int] = None) -> torch.Tensor:
    if slot is None:
        slot = _current_slot()
    key = (_norm_dev(device), lowrank, slot)
    buf = _HC_TACT_CACHE.get(key)
    if buf is None or buf.shape[0] < max_m:
        buf = torch.empty((max(max_m, 64), lowrank), dtype=torch.bfloat16, device=device)
        _HC_TACT_CACHE[key] = buf
    return buf


def _get_hc_barrier(device: torch.device, slot: Optional[int] = None) -> torch.Tensor:
    if slot is None:
        slot = _current_slot()
    key = (_norm_dev(device), slot)
    buf = _HC_BARRIER_CACHE.get(key)
    if buf is None:
        buf = torch.zeros((16,), dtype=torch.int32, device=device)
        _HC_BARRIER_CACHE[key] = buf
    return buf


def _get_hc_fused_ws(device: torch.device, slot: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if slot is None:
        slot = _current_slot()
    key = (_norm_dev(device), slot)
    ws = _HC_FUSED_WS_CACHE.get(key)
    if ws is None:
        ws = (
            torch.empty((40 * 4 * 16 * 8,), dtype=torch.float32, device=device),  # K1 split-K=4 partials
            torch.zeros((128,), dtype=torch.int32, device=device),                # K1 counters
            torch.zeros((16,), dtype=torch.int32, device=device),                 # 160-CTA barrier
        )
        _HC_FUSED_WS_CACHE[key] = ws
    return ws


def _get_se_ws(device: torch.device, slot: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if slot is None:
        slot = _current_slot()
    key = (_norm_dev(device), slot)
    ws = _SE_WS_CACHE.get(key)
    if ws is None:
        ws = (
            torch.empty((16, 640), dtype=torch.bfloat16, device=device),       # mid_ptr
            torch.empty((80 * 4 * 16 * 8,), dtype=torch.float32, device=device),  # ws_ptr
            torch.zeros((128,), dtype=torch.int32, device=device),             # cnt_ptr
            torch.zeros((16,), dtype=torch.int32, device=device),              # bar_ptr
        )
        _SE_WS_CACHE[key] = ws
    return ws


def prealloc_all(device: torch.device) -> None:
    for s in (0, 1, 2):
        _get_ws(device, s)
        _get_router_ws(device, s)
        _get_hc_barrier(device, s)
        _get_hc_fused_ws(device, s)
        _get_se_ws(device, s)
        _get_hc_tact(device, 64, 320, slot=s)


# ---------------------------------------------------------------------------
# High-level Python entry points (CUDA-graph safe)
# ---------------------------------------------------------------------------

def sm120_nvfp4_gemv(
    x: torch.Tensor,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gscale: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    out2: Optional[torch.Tensor] = None,
    split_n: int = 0,
    variant: int = 0,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    N = wq.shape[0]
    if (
        M < 1 or M > 32
        or (N & 15) != 0
        or (K % 512) != 0
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or wq.stride(1) != 1
        or bs.stride(1) != 1
        or (out is not None and (out.dtype != torch.bfloat16 or out.stride(1) != 1))
        or (out2 is not None and (out2.dtype != torch.bfloat16 or out2.stride(1) != 1))
    ):
        return None
    if out2 is None:
        y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        y2 = y
        split_n = 0
    else:
        y = out if out is not None else torch.empty((M, split_n), dtype=torch.bfloat16, device=x.device)
        y2 = out2
    g = gscale.reshape(-1)
    if g.dtype != torch.float32 or not g.is_contiguous():
        g = g.contiguous().float()
    ws, cnt = _get_ws(x.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_nvfp4_gemv_bf16(
        x.data_ptr(), wq.data_ptr(), bs.data_ptr(), g.data_ptr(),
        y.data_ptr(), y2.data_ptr(), ws.data_ptr(), cnt.data_ptr(),
        M, N, K,
        x.stride(0), wq.stride(0), bs.stride(0), y.stride(0), y2.stride(0), split_n,
        int(g.numel() > 1), int(variant), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_nvfp4_gemv_bf16 failed: err={err}")
    return y if out2 is None else (y, y2)


def sm120_hc_k0(
    x_out: torch.Tensor,
    norm_w: torch.Tensor,
    inv_rms: torch.Tensor,
    normed: torch.Tensor,
    t_raw: torch.Tensor,
    inject_w: torch.Tensor,
    gate_partials: torch.Tensor,
    apply_resid: torch.Tensor,
    apply_block: torch.Tensor,
    apply_part: torch.Tensor,
    apply_shared: torch.Tensor,
    apply_sgate: torch.Tensor,
    *,
    num_rows: int,
    lowrank: int,
    prev_splits: int,
    eps: float,
    fuse_apply: bool,
    fuse_shared: bool,
    fuse_gate: bool,
    zero_traw: bool = False,
    use_pdl: Optional[bool] = None,
) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x_out.device).cuda_stream)
    err = lib.hb_sm120_hc_k0_stats_apply(
        x_out.data_ptr(), norm_w.data_ptr(), inv_rms.data_ptr(),
        normed.data_ptr(), t_raw.data_ptr(),
        inject_w.data_ptr(), gate_partials.data_ptr(),
        apply_resid.data_ptr(), apply_block.data_ptr(), apply_part.data_ptr(),
        apply_shared.data_ptr(), apply_sgate.data_ptr(),
        int(num_rows), int(lowrank), int(prev_splits), float(eps),
        int(fuse_apply), int(fuse_shared), int(fuse_gate), int(zero_traw),
        pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_hc_k0_stats_apply failed: err={err}")
    return True


def sm120_hc_k1_nvfp4(
    normed: torch.Tensor,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gs: torch.Tensor,
    *,
    t_act: Optional[torch.Tensor] = None,
    inv_hc: float = 0.25,
    variant: int = 0,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = normed.shape
    lowrank = wq.shape[0]
    if t_act is None:
        t_act = _get_hc_tact(normed.device, M, lowrank)[:M]
    ws, cnt = _get_ws(normed.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(normed.device).cuda_stream)
    err = lib.hb_sm120_hc_k1_down_nvfp4(
        normed.data_ptr(), wq.data_ptr(), bs.data_ptr(), gs.data_ptr(),
        t_act.data_ptr(), ws.data_ptr(), cnt.data_ptr(),
        M, K, lowrank, float(inv_hc), int(variant), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_hc_k1_down_nvfp4 failed: err={err}")
    return t_act


def sm120_hc_k1_fp8(
    normed: torch.Tensor,
    w8: torch.Tensor,
    s8: torch.Tensor,
    *,
    t_act: Optional[torch.Tensor] = None,
    inv_hc: float = 0.25,
    variant: int = 1,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = normed.shape
    lowrank = w8.shape[0]
    if t_act is None:
        t_act = _get_hc_tact(normed.device, M, lowrank)[:M]
    ws, cnt = _get_ws(normed.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(normed.device).cuda_stream)
    err = lib.hb_sm120_hc_k1_down_fp8(
        normed.data_ptr(), w8.data_ptr(), s8.data_ptr(),
        t_act.data_ptr(), ws.data_ptr(), cnt.data_ptr(),
        M, K, lowrank, float(inv_hc), int(variant), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_hc_k1_down_fp8 failed: err={err}")
    return t_act


def sm120_hc_k2_fp8_perm(
    normed: torch.Tensor,
    w_up_perm: torch.Tensor,
    t_in: torch.Tensor,
    s_up_perm: torch.Tensor,
    out: torch.Tensor,
    *,
    hs: int = 2560,
    inv_hc: float = 0.25,
    warps_per_cta: int = 4,
    t_raw_f32: Optional[bool] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = normed.shape
    lowrank = t_in.shape[1]
    raw_flag = (t_in.dtype == torch.float32) if t_raw_f32 is None else bool(t_raw_f32)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(normed.device).cuda_stream)
    err = lib.hb_sm120_hc_k2_up_fp8_perm(
        normed.data_ptr(), w_up_perm.data_ptr(), t_in.data_ptr(),
        s_up_perm.data_ptr(), out.data_ptr(),
        M, K, hs, lowrank, float(inv_hc), int(warps_per_cta), int(raw_flag), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_hc_k2_up_fp8_perm failed: err={err}")
    return out


def sm120_fused_router_top10(
    x: torch.Tensor,
    w_router: torch.Tensor,
    *,
    vt_lens: Optional[torch.Tensor] = None,
    vt_batch_size: int = 1,
    out_weights: Optional[torch.Tensor] = None,
    out_ids: Optional[torch.Tensor] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    if (
        M < 1 or M > 32
        or K != 2560
        or w_router.shape != (512, 2560)
        or x.dtype != torch.bfloat16
        or w_router.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not w_router.is_contiguous()
    ):
        return None
    if out_weights is None:
        out_weights = torch.empty((M, 10), dtype=torch.float32, device=x.device)
    if out_ids is None:
        out_ids = torch.empty((M, 10), dtype=torch.int32, device=x.device)
    pws, lws, cnt = _get_router_ws(x.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_fused_router_512x2560_top10(
        x.data_ptr(), w_router.data_ptr(), pws.data_ptr(), lws.data_ptr(), cnt.data_ptr(),
        vt_lens.data_ptr() if vt_lens is not None else 0, int(vt_batch_size),
        out_weights.data_ptr(), out_ids.data_ptr(),
        M, pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_fused_router_512x2560_top10 failed: err={err}")
    return out_weights, out_ids


def sm120_shared_gate_up_silu_sgate(
    x: torch.Tensor,
    w8: torch.Tensor,
    s8: torch.Tensor,
    *,
    sgate_w: Optional[torch.Tensor] = None,
    mid_out: Optional[torch.Tensor] = None,
    sgate_out: Optional[torch.Tensor] = None,
    warps_k: int = 5,
    use_pdl: Optional[bool] = None,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    N2 = w8.shape[0]
    I = N2 // 2
    if M < 1 or M > 32 or (I & 7) != 0 or (K & 63) != 0:
        return None
    if mid_out is None:
        mid_out = torch.empty((M, I), dtype=torch.bfloat16, device=x.device)
    if sgate_w is not None and sgate_out is None:
        sgate_out = torch.empty((M,), dtype=torch.float32, device=x.device)
    sc = s8.reshape(-1)
    if sc.dtype != torch.float32 or not sc.is_contiguous():
        sc = sc.contiguous().float()
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_shared_gate_up_silu_sgate(
        x.data_ptr(), w8.data_ptr(), sc.data_ptr(),
        sgate_w.data_ptr() if sgate_w is not None else 0,
        mid_out.data_ptr(),
        sgate_out.data_ptr() if sgate_out is not None else 0,
        M, I, K, int(sc.numel() > 1), int(warps_k), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_shared_gate_up_silu_sgate failed: err={err}")
    return mid_out, sgate_out


def sm120_fp8_gemv(
    x: torch.Tensor,
    w8: torch.Tensor,
    s8: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    out2: Optional[torch.Tensor] = None,
    split_n: int = 0,
    warps_k: int = 4,
    split_k: int = 1,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    N = w8.shape[0]
    if M < 1 or M > 32 or (N & 15) != 0 or (K & 63) != 0:
        return None
    if out2 is None:
        y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        y2 = y
        split_n = 0
    else:
        y = out if out is not None else torch.empty((M, split_n), dtype=torch.bfloat16, device=x.device)
        y2 = out2
    sc = s8.reshape(-1)
    if sc.dtype != torch.float32 or not sc.is_contiguous():
        sc = sc.contiguous().float()
    ws, cnt = _get_ws(x.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_fp8_gemv_bf16(
        x.data_ptr(), w8.data_ptr(), sc.data_ptr(),
        y.data_ptr(), y2.data_ptr(), ws.data_ptr(), cnt.data_ptr(),
        M, N, K,
        x.stride(0), y.stride(0), y2.stride(0), int(split_n),
        int(sc.numel() > 1), int(warps_k), int(split_k), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_fp8_gemv_bf16 failed: err={err}")
    return y if out2 is None else (y, y2)


def sm120_bf16_gemv_ba(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    out2: Optional[torch.Tensor] = None,
    split_n: int = 0,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    N = w.shape[0]
    if M < 1 or M > 32 or K != 2560 or (N & 7) != 0:
        return None
    if out2 is None:
        y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        y2 = y
        split_n = 0
    else:
        y = out if out is not None else torch.empty((M, split_n), dtype=torch.bfloat16, device=x.device)
        y2 = out2
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_bf16_gemv_ba(
        x.data_ptr(), w.data_ptr(), y.data_ptr(), y2.data_ptr(),
        M, N, K, x.stride(0), y.stride(0), y2.stride(0), int(split_n),
        pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_bf16_gemv_ba failed: err={err}")
    return y if out2 is None else (y, y2)


def sm120_router_2k_top10(
    x: torch.Tensor,
    w_router: torch.Tensor,
    *,
    vt_lens: Optional[torch.Tensor] = None,
    vt_batch_size: int = 1,
    out_weights: Optional[torch.Tensor] = None,
    out_ids: Optional[torch.Tensor] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    if (
        M < 1 or M > 32
        or K != 2560
        or w_router.shape != (512, 2560)
        or x.dtype != torch.bfloat16
        or w_router.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not w_router.is_contiguous()
    ):
        return None
    if out_weights is None:
        out_weights = torch.empty((M, 10), dtype=torch.float32, device=x.device)
    if out_ids is None:
        out_ids = torch.empty((M, 10), dtype=torch.int32, device=x.device)
    pws, lws, cnt = _get_router_ws(x.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_router_2k_top10(
        x.data_ptr(), w_router.data_ptr(), pws.data_ptr(), lws.data_ptr(), cnt.data_ptr(),
        vt_lens.data_ptr() if vt_lens is not None else 0, int(vt_batch_size),
        out_weights.data_ptr(), out_ids.data_ptr(),
        M, pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_router_2k_top10 failed: err={err}")
    return out_weights, out_ids


def sm120_router_softmax_top10_vt(
    logits: torch.Tensor,
    *,
    vt_lens: Optional[torch.Tensor] = None,
    vt_batch_size: int = 1,
    out_weights: Optional[torch.Tensor] = None,
    out_ids: Optional[torch.Tensor] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, E = logits.shape
    if M < 1 or E != 512 or logits.dtype != torch.bfloat16 or not logits.is_contiguous():
        return None
    if out_weights is None:
        out_weights = torch.empty((M, 10), dtype=torch.float32, device=logits.device)
    if out_ids is None:
        out_ids = torch.empty((M, 10), dtype=torch.int32, device=logits.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(logits.device).cuda_stream)
    err = lib.hb_sm120_router_softmax_top10_vt(
        logits.data_ptr(),
        vt_lens.data_ptr() if vt_lens is not None else 0, int(vt_batch_size),
        out_weights.data_ptr(), out_ids.data_ptr(),
        M, pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_router_softmax_top10_vt failed: err={err}")
    return out_weights, out_ids


def sm120_gdn_wy_output_only(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    *,
    scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    v_split: int = 4,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    B, T, HK, K_dim = q.shape
    HV, V_dim = v.shape[2], v.shape[3]
    if (
        T < 1 or T > 16
        or K_dim != 128 or V_dim != 128
        or (HV % HK) != 0
        or q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16
        or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16
        or initial_state_source.dtype != torch.bfloat16
        or q.stride(3) != 1 or k.stride(3) != 1 or v.stride(3) != 1
        or a.stride(2) != 1 or b.stride(2) != 1
        or not initial_state_source.is_contiguous()
    ):
        return None
    if out is None:
        out = torch.empty((B, T, HV, V_dim), dtype=torch.bfloat16, device=q.device)
    q_scale = float(scale if scale is not None else (K_dim ** -0.5))
    dt_bf_ptr = dt_bias.data_ptr() if dt_bias.dtype == torch.bfloat16 else 0
    dt_f32_ptr = dt_bias.data_ptr() if dt_bias.dtype == torch.float32 else 0
    if dt_bf_ptr == 0 and dt_f32_ptr == 0:
        dt_bias = dt_bias.float()
        dt_f32_ptr = dt_bias.data_ptr()
    idx64_ptr = initial_state_indices.data_ptr() if initial_state_indices.dtype == torch.int64 else 0
    idx32_ptr = initial_state_indices.data_ptr() if initial_state_indices.dtype == torch.int32 else 0
    if idx64_ptr == 0 and idx32_ptr == 0:
        initial_state_indices = initial_state_indices.to(torch.int64)
        idx64_ptr = initial_state_indices.data_ptr()
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(q.device).cuda_stream)
    err = lib.hb_sm120_gdn_wy_output_only(
        q.data_ptr(), k.data_ptr(), v.data_ptr(),
        a.data_ptr(), b.data_ptr(),
        A_log.data_ptr(), dt_bf_ptr, dt_f32_ptr,
        initial_state_source.data_ptr(), idx64_ptr, idx32_ptr,
        out.data_ptr(),
        B, T, HK, HV,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        q_scale, int(v_split), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_gdn_wy_output_only failed: err={err}")
    return out


def sm120_nvfp4_outproj_v3(
    x: torch.Tensor,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gscale: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    N = wq.shape[0]
    if (
        M < 1 or M > 16
        or K != 6144
        or (N & 15) != 0
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or wq.stride(1) != 1
        or bs.stride(1) != 1
    ):
        return None
    y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if y.dtype != torch.bfloat16 or y.stride(1) != 1:
        return None
    g = gscale.reshape(-1)
    if g.dtype != torch.float32 or not g.is_contiguous():
        g = g.contiguous().float()
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_nvfp4_outproj_v3(
        x.data_ptr(), wq.data_ptr(), bs.data_ptr(), g.data_ptr(), y.data_ptr(),
        M, N, K,
        x.stride(0), wq.stride(0), bs.stride(0), y.stride(0),
        int(g.numel() > 1), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_nvfp4_outproj_v3 failed: err={err}")
    return y


def sm120_hc_k2_mxfp6_perm(
    normed: torch.Tensor,
    wq4: torch.Tensor,
    wq2: torch.Tensor,
    sf: torch.Tensor,
    t_in: torch.Tensor,
    out: torch.Tensor,
    *,
    hs: int = 2560,
    inv_hc: float = 0.25,
    warps_per_cta: int = 4,
    t_raw_f32: Optional[bool] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = normed.shape
    lowrank = t_in.shape[1]
    raw_flag = (t_in.dtype == torch.float32) if t_raw_f32 is None else bool(t_raw_f32)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(normed.device).cuda_stream)
    err = lib.hb_sm120_hc_k2_up_mxfp6_perm(
        normed.data_ptr(), wq4.data_ptr(), wq2.data_ptr(), sf.data_ptr(),
        t_in.data_ptr(), out.data_ptr(),
        M, K, hs, lowrank, float(inv_hc), int(warps_per_cta), int(raw_flag), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_hc_k2_up_mxfp6_perm failed: err={err}")
    return out


def sm120_hc_k1_k2_fused_mxfp6(
    normed: torch.Tensor,
    wd_q: torch.Tensor,
    wd_bs: torch.Tensor,
    wd_gs: torch.Tensor,
    wu_q4: torch.Tensor,
    wu_q2: torch.Tensor,
    wu_sf: torch.Tensor,
    out: torch.Tensor,
    *,
    inject_w: Optional[torch.Tensor] = None,
    gate_partials: Optional[torch.Tensor] = None,
    hs: int = 2560,
    inv_hc: float = 0.25,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = normed.shape
    lowrank = wd_q.shape[0]
    if M < 1 or M > 16 or K != 10240 or hs != 2560 or lowrank != 320:
        return None
    t_act = _get_hc_tact(normed.device, M, lowrank)[:M]
    ws, cnt, bar = _get_hc_fused_ws(normed.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(normed.device).cuda_stream)
    inj_ptr = inject_w.data_ptr() if (inject_w is not None and gate_partials is not None) else 0
    gp_ptr = gate_partials.data_ptr() if (inject_w is not None and gate_partials is not None) else 0
    err = lib.hb_sm120_hc_k1_k2_fused_mxfp6(
        normed.data_ptr(),
        wd_q.data_ptr(), wd_bs.data_ptr(), wd_gs.data_ptr(),
        wu_q4.data_ptr(), wu_q2.data_ptr(), wu_sf.data_ptr(),
        inj_ptr, gp_ptr,
        t_act.data_ptr(), ws.data_ptr(), cnt.data_ptr(), bar.data_ptr(),
        out.data_ptr(),
        M, K, hs, lowrank, float(inv_hc), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_hc_k1_k2_fused_mxfp6 failed: err={err}")
    return out


def sm120_hc_k1_k2_fused_fp8(
    normed: torch.Tensor,
    wd_q: torch.Tensor,
    wd_bs: torch.Tensor,
    wd_gs: torch.Tensor,
    wu_fp8: torch.Tensor,
    su_fp8: torch.Tensor,
    out: torch.Tensor,
    *,
    inject_w: Optional[torch.Tensor] = None,
    gate_partials: Optional[torch.Tensor] = None,
    hs: int = 2560,
    inv_hc: float = 0.25,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = normed.shape
    lowrank = wd_q.shape[0]
    if M < 1 or M > 16 or K != 10240 or hs != 2560 or lowrank != 320:
        return None
    t_act = _get_hc_tact(normed.device, M, lowrank)[:M]
    ws, cnt, bar = _get_hc_fused_ws(normed.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(normed.device).cuda_stream)
    inj_ptr = inject_w.data_ptr() if (inject_w is not None and gate_partials is not None) else 0
    gp_ptr = gate_partials.data_ptr() if (inject_w is not None and gate_partials is not None) else 0
    err = lib.hb_sm120_hc_k1_k2_fused_fp8(
        normed.data_ptr(),
        wd_q.data_ptr(), wd_bs.data_ptr(), wd_gs.data_ptr(),
        wu_fp8.data_ptr(), su_fp8.data_ptr(),
        inj_ptr, gp_ptr,
        t_act.data_ptr(), ws.data_ptr(), cnt.data_ptr(), bar.data_ptr(),
        out.data_ptr(),
        M, K, hs, lowrank, float(inv_hc), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_hc_k1_k2_fused_fp8 failed: err={err}")
    return out


def sm120_hc_k1_k2_fused_nvfp4(
    normed: torch.Tensor,
    wd_q: torch.Tensor,
    wd_bs: torch.Tensor,
    wd_gs: torch.Tensor,
    wu_q: torch.Tensor,
    wu_bs: torch.Tensor,
    wu_gs: torch.Tensor,
    out: torch.Tensor,
    *,
    inject_w: Optional[torch.Tensor] = None,
    gate_partials: Optional[torch.Tensor] = None,
    hs: int = 2560,
    inv_hc: float = 0.25,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = normed.shape
    lowrank = wd_q.shape[0]
    if M < 1 or M > 16 or K != 10240 or hs != 2560 or lowrank != 320:
        return None
    t_act = _get_hc_tact(normed.device, M, lowrank)[:M]
    ws, cnt, bar = _get_hc_fused_ws(normed.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(normed.device).cuda_stream)
    inj_ptr = inject_w.data_ptr() if (inject_w is not None and gate_partials is not None) else 0
    gp_ptr = gate_partials.data_ptr() if (inject_w is not None and gate_partials is not None) else 0
    err = lib.hb_sm120_hc_k1_k2_fused_nvfp4(
        normed.data_ptr(),
        wd_q.data_ptr(), wd_bs.data_ptr(), wd_gs.data_ptr(),
        wu_q.data_ptr(), wu_bs.data_ptr(), wu_gs.data_ptr(),
        inj_ptr, gp_ptr,
        t_act.data_ptr(), ws.data_ptr(), cnt.data_ptr(), bar.data_ptr(),
        out.data_ptr(),
        M, K, hs, lowrank, float(inv_hc), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_hc_k1_k2_fused_nvfp4 failed: err={err}")
    return out


def sm120_se_fused_nvfp4(
    x: torch.Tensor,
    gu_wq: torch.Tensor,
    gu_bs: torch.Tensor,
    gu_gs: torch.Tensor,
    dn_wq: torch.Tensor,
    dn_bs: torch.Tensor,
    dn_gs: torch.Tensor,
    *,
    sgate_w: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    sgate_out: Optional[torch.Tensor] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    I = gu_wq.shape[0] // 2
    if (
        M < 1 or M > 16 or I != 640 or K != 2560
        or x.dtype != torch.bfloat16 or x.stride(1) != 1
        or (out is not None and (out.dtype != torch.bfloat16 or out.stride(1) != 1))
    ):
        return None
    if out is None:
        out = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
    if sgate_w is not None and sgate_out is None:
        sgate_out = torch.empty((M,), dtype=torch.float32, device=x.device)
    g_gu = gu_gs.reshape(-1)
    if g_gu.dtype != torch.float32 or not g_gu.is_contiguous():
        g_gu = g_gu.contiguous().float()
    g_dn = dn_gs.reshape(-1)
    if g_dn.dtype != torch.float32 or not g_dn.is_contiguous():
        g_dn = g_dn.contiguous().float()
    mid, ws, cnt, bar = _get_se_ws(x.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_se_fused_nvfp4(
        x.data_ptr(),
        gu_wq.data_ptr(), gu_bs.data_ptr(), g_gu.data_ptr(),
        dn_wq.data_ptr(), dn_bs.data_ptr(), g_dn.data_ptr(),
        sgate_w.data_ptr() if sgate_w is not None else 0,
        mid.data_ptr(), ws.data_ptr(), cnt.data_ptr(), bar.data_ptr(),
        out.data_ptr(),
        sgate_out.data_ptr() if sgate_out is not None else 0,
        M, I, K, int(g_gu.numel() > 1), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_se_fused_nvfp4 failed: err={err}")
    return out, sgate_out


def sm120_nvfp4_outproj_v4(
    x: torch.Tensor,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gscale: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    split_k: int = 2,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    N = wq.shape[0]
    if (
        M < 1 or M > 16
        or K != 6144
        or (N & 7) != 0
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or wq.stride(1) != 1
        or bs.stride(1) != 1
    ):
        return None
    y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if y.dtype != torch.bfloat16 or y.stride(1) != 1:
        return None
    g = gscale.reshape(-1)
    if g.dtype != torch.float32 or not g.is_contiguous():
        g = g.contiguous().float()
    ws, cnt = _get_ws(x.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_nvfp4_outproj_v4(
        x.data_ptr(), wq.data_ptr(), bs.data_ptr(), g.data_ptr(),
        ws.data_ptr(), cnt.data_ptr(), y.data_ptr(),
        M, N, K,
        x.stride(0), wq.stride(0), bs.stride(0), y.stride(0),
        int(g.numel() > 1), int(split_k), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_nvfp4_outproj_v4 failed: err={err}")
    return y


def sm120_hc_k2_nvfp4_perm(
    normed: torch.Tensor,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gs: torch.Tensor,
    t_in: torch.Tensor,
    out: torch.Tensor,
    *,
    hs: int = 2560,
    inv_hc: float = 0.25,
    warps_per_cta: int = 4,
    t_raw_f32: Optional[bool] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = normed.shape
    lowrank = t_in.shape[1]
    raw_flag = (t_in.dtype == torch.float32) if t_raw_f32 is None else bool(t_raw_f32)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(normed.device).cuda_stream)
    err = lib.hb_sm120_hc_k2_up_nvfp4_perm(
        normed.data_ptr(), wq.data_ptr(), bs.data_ptr(), gs.data_ptr(),
        t_in.data_ptr(), out.data_ptr(),
        M, K, hs, lowrank, float(inv_hc), int(warps_per_cta), int(raw_flag), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_hc_k2_up_nvfp4_perm failed: err={err}")
    return out


def sm120_shared_gate_up_mxfp6_silu_sgate(
    x: torch.Tensor,
    wq4: torch.Tensor,
    wq2: torch.Tensor,
    sf: torch.Tensor,
    *,
    sgate_w: Optional[torch.Tensor] = None,
    mid_out: Optional[torch.Tensor] = None,
    sgate_out: Optional[torch.Tensor] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    I = wq4.shape[0] // 2
    if M < 1 or M > 32 or (I & 7) != 0 or (K & 63) != 0:
        return None
    if mid_out is None:
        mid_out = torch.empty((M, I), dtype=torch.bfloat16, device=x.device)
    if sgate_w is not None and sgate_out is None:
        sgate_out = torch.empty((M,), dtype=torch.float32, device=x.device)
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_shared_gate_up_mxfp6_silu_sgate(
        x.data_ptr(), wq4.data_ptr(), wq2.data_ptr(), sf.data_ptr(),
        sgate_w.data_ptr() if sgate_w is not None else 0,
        mid_out.data_ptr(),
        sgate_out.data_ptr() if sgate_out is not None else 0,
        M, I, K, pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_shared_gate_up_mxfp6_silu_sgate failed: err={err}")
    return mid_out, sgate_out


def sm120_mxfp6_gemv(
    x: torch.Tensor,
    wq4: torch.Tensor,
    wq2: torch.Tensor,
    sf: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    out2: Optional[torch.Tensor] = None,
    split_n: int = 0,
    warps_k: int = 5,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor | Tuple[torch.Tensor, torch.Tensor]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    N = wq4.shape[0]
    if M < 1 or M > 32 or (N & 15) != 0 or (K & 63) != 0:
        return None
    if out2 is None:
        y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        y2 = y
        split_n = 0
    else:
        y = out if out is not None else torch.empty((M, split_n), dtype=torch.bfloat16, device=x.device)
        y2 = out2
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_mxfp6_gemv_bf16(
        x.data_ptr(), wq4.data_ptr(), wq2.data_ptr(), sf.data_ptr(),
        y.data_ptr(), y2.data_ptr(),
        M, N, K,
        x.stride(0), y.stride(0), y2.stride(0), int(split_n),
        int(warps_k), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_mxfp6_gemv_bf16 failed: err={err}")
    return y if out2 is None else (y, y2)


def sm120_shared_gate_up_nvfp4_silu_sgate(
    x: torch.Tensor,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gs: torch.Tensor,
    *,
    sgate_w: Optional[torch.Tensor] = None,
    mid_out: Optional[torch.Tensor] = None,
    sgate_out: Optional[torch.Tensor] = None,
    use_pdl: Optional[bool] = None,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    I = wq.shape[0] // 2
    if M < 1 or M > 32 or (I & 7) != 0 or K != 2560:
        return None
    if mid_out is None:
        mid_out = torch.empty((M, I), dtype=torch.bfloat16, device=x.device)
    if sgate_w is not None and sgate_out is None:
        sgate_out = torch.empty((M,), dtype=torch.float32, device=x.device)
    g = gs.reshape(-1)
    if g.dtype != torch.float32 or not g.is_contiguous():
        g = g.contiguous().float()
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_shared_gate_up_nvfp4_silu_sgate(
        x.data_ptr(), wq.data_ptr(), bs.data_ptr(), g.data_ptr(),
        sgate_w.data_ptr() if sgate_w is not None else 0,
        mid_out.data_ptr(),
        sgate_out.data_ptr() if sgate_out is not None else 0,
        M, I, K, int(g.numel() > 1), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_shared_gate_up_nvfp4_silu_sgate failed: err={err}")
    return mid_out, sgate_out


def sm120_nvfp4_gemv_k64(
    x: torch.Tensor,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gs: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    warps_k: int = 5,
    use_pdl: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    lib = _load_lib()
    if lib is None:
        return None
    M, K = x.shape
    N = wq.shape[0]
    if M < 1 or M > 32 or (N & 15) != 0 or (K & 63) != 0:
        return None
    y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    g = gs.reshape(-1)
    if g.dtype != torch.float32 or not g.is_contiguous():
        g = g.contiguous().float()
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_nvfp4_gemv_k64_bf16(
        x.data_ptr(), wq.data_ptr(), bs.data_ptr(), g.data_ptr(), y.data_ptr(),
        M, N, K,
        x.stride(0), wq.stride(0), bs.stride(0), y.stride(0),
        int(g.numel() > 1), int(warps_k), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_nvfp4_gemv_k64_bf16 failed: err={err}")
    return y


def sm120_nvfp4_qkvz_ba_fused(
    x: torch.Tensor,
    qkvz_wq: torch.Tensor,
    qkvz_bs: torch.Tensor,
    qkvz_gs: torch.Tensor,
    ba_w: torch.Tensor,
    out_qkv: torch.Tensor,
    out_z: torch.Tensor,
    out_b: torch.Tensor,
    out_a: torch.Tensor,
    *,
    split_qkv: int,
    split_ba: int,
    variant: int = 0,
    use_pdl: Optional[bool] = None,
) -> bool:
    lib = _load_lib()
    if lib is None:
        return False
    M, K = x.shape
    N_qkvz = qkvz_wq.shape[0]
    N_ba = ba_w.shape[0]
    if (
        M < 1 or M > 16
        or K != 2560
        or (N_qkvz & 63) != 0
        or (N_ba & 7) != 0
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or qkvz_wq.stride(1) != 1
        or qkvz_bs.stride(1) != 1
        or ba_w.dtype != torch.bfloat16
        or not ba_w.is_contiguous()
        or out_qkv.stride(1) != 1
        or out_z.stride(1) != 1
        or out_b.stride(1) != 1
        or out_a.stride(1) != 1
    ):
        return False
    g = qkvz_gs.reshape(-1)
    if g.dtype != torch.float32 or not g.is_contiguous():
        g = g.contiguous().float()
    pdl = int(PDL if use_pdl is None else use_pdl)
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    err = lib.hb_sm120_nvfp4_qkvz_ba_fused(
        x.data_ptr(),
        qkvz_wq.data_ptr(), qkvz_bs.data_ptr(), g.data_ptr(),
        ba_w.data_ptr(),
        out_qkv.data_ptr(), out_z.data_ptr(), out_b.data_ptr(), out_a.data_ptr(),
        M, N_qkvz, int(split_qkv), N_ba, int(split_ba), K,
        x.stride(0), qkvz_wq.stride(0), qkvz_bs.stride(0),
        out_qkv.stride(0), out_z.stride(0), out_b.stride(0), out_a.stride(0),
        int(g.numel() > 1), int(variant), pdl, stream,
    )
    if err != 0:
        raise RuntimeError(f"hb_sm120_nvfp4_qkvz_ba_fused failed: err={err}")
    return True
