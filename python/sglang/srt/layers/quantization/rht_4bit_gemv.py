# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Blackwell sm_120a Triton kernels and offline MSE-optimal packers for Pillar 2 (Dense RHT + 4-bit).

Provides:
  1. Offline packers (vectorized, row-chunked, deterministic, CPU or CUDA):
       - quantize_nvfp4_mse: per-16 E4M3 block scale chosen by exact L2 MSE search
         (wire-compatible with sglang w4a16_nvfp4_gemv, zero runtime overhead).
       - quantize_mxfp4_mse: OCP MXFP4 (per-32 E8M0) with optional {-1,0,+1} MSE shift.
       - build_rht_signs / apply_rht_torch / inv_rht_torch: exact Sylvester-Hadamard RHT.
  2. Online FWHT & fused activation-rotation kernels (CUDA-graph safe, zero host sync):
       - rht_forward: standalone Pease FWHT-128 / FWHT-256 kernel.
       - fused_gated_rmsnorm_rht: GDN gated RMSNorm + RHT-128 or RHT-256 in 1 launch.
       - fused_sigmoid_mul_rht256: QSA attention sigmoid gate + RHT-256 in 1 launch (0 extra launch).
  3. Blackwell PTX 4-bit & indexed-store GEMV kernels:
       - w4a16_nvfp4_gemv_norm_gated: H1-B fused gated RMSNorm (+ optional RHT-128) inside NVFP4 PTX GEMV.
       - w4a16_mxfp4_gemv: 4.25-bit OCP MXFP4 GEMV (cvt.rn.bf16x2.e2m1x2 + 1-shift u16<<7 E8M0->bf16)
         with optional row_idx-mapped epilogue store.
       - w4a16_nvfp4_gemv_indexed: NVFP4 PTX GEMV with row_idx-mapped epilogue store (H22 lm_head cold).
       - w8a16_gemv_indexed: FP8 W8A16 GEMV with row_idx-mapped epilogue store (H22 lm_head hot).
"""

from __future__ import annotations

import logging
import math
import os
from typing import Dict, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.triton_pdl import PDL, pdl_trigger, pdl_wait
from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import (
    _FP4_BLK,
    _FP4_TRICK,
    E2M1_MAX,
    E4M3_MAX,
    NVFP4_EXTEND_OPT,
    NVFP4_GEMV_PTX,
    _load_block_scales,
    _unpack_dequant,
    _unpack_dequant_ptx,
)
from sglang.srt.layers.quantization.w8a16_gemv import _m_pad, _num_sms, _workspace

logger = logging.getLogger(__name__)
_HB_1K_RHT_CUDA = os.environ.get("HB_1K_RHT_CUDA", "0") == "1"
_HB_1K_H22_OPT = os.environ.get("HB_1K_H22_OPT", "0") == "1"

ALPHAS_NV4_MSE = (0.68, 0.74, 0.80, 0.86, 0.92, 0.98, 1.02)
_MX_BLK = tl.constexpr(32)
_RHT_SIGNS_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}
_RHT_MAT_T_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


def get_rht_signs(dim: int, device: torch.device, seed: int = 20261201) -> torch.Tensor:
    key = (dim, seed, str(device))
    t = _RHT_SIGNS_CACHE.get(key)
    if t is None:
        t = build_rht_signs(dim, seed=seed, device=device)
        _RHT_SIGNS_CACHE[key] = t
    return t


def get_rht_matrix_t_bf16(dim: int, device: torch.device, seed: int = 20261201) -> torch.Tensor:
    key = (dim, seed, str(device))
    t = _RHT_MAT_T_CACHE.get(key)
    if t is None:
        t = build_rht_matrix(dim, seed=seed, device=device).t().to(torch.bfloat16).contiguous()
        _RHT_MAT_T_CACHE[key] = t
    return t


# ---------------------------------------------------------------------------
# 1. Exact RHT helpers & offline MSE-optimal packers (CPU or CUDA)
# ---------------------------------------------------------------------------


def build_rht_signs(dim: int, seed: int = 20261201, device: Optional[torch.device] = None) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    s = (torch.randint(0, 2, (dim,), generator=g) * 2 - 1).to(torch.float32)
    return s.to(device=device) if device is not None else s


def build_rht_matrix(dim: int, seed: int = 20261201, device: Optional[torch.device] = None) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < dim:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    h = (h / math.sqrt(dim)).to(torch.float32)
    signs = build_rht_signs(dim, seed=seed)
    r = (h * signs[None, :]).contiguous()
    return r.to(device=device) if device is not None else r


def apply_rht_torch(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Compute x @ (H_D @ diag(signs))^T via exact Pease FWHT in float32."""
    d = signs.shape[0]
    orig = x.shape
    v = (x.to(torch.float32).reshape(-1, d) * signs[None, :])
    m = v.shape[0]
    steps = int(math.log2(d))
    for _ in range(steps):
        v3 = v.reshape(m, d // 2, 2)
        a, b = v3[:, :, 0], v3[:, :, 1]
        v = torch.stack((a + b, a - b), dim=1).reshape(m, d)
    return (v * (1.0 / math.sqrt(d))).reshape(orig)


def _e2m1_encode_nibbles(x_scaled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode float32 x_scaled -> (uint8 nibbles [0..15], float32 dequantized value)."""
    sign_bit = torch.where(x_scaled < 0.0, 8, 0).to(torch.uint8)
    mag = x_scaled.abs()
    code = torch.zeros_like(sign_bit)
    val = torch.zeros_like(mag)
    for idx, (bnd, lv) in enumerate(
        zip((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)),
        start=1,
    ):
        above = (mag > bnd) if (idx % 2 == 1) else (mag >= bnd)
        code = torch.where(above, torch.tensor(idx, dtype=torch.uint8, device=x_scaled.device), code)
        val = torch.where(above, lv, val)
    nib = sign_bit | code
    qval = torch.copysign(val, x_scaled)
    return nib, qval


@triton.jit
def _e2m1_encode_triton(xs):
    sign_bit = tl.where(xs < 0.0, 8, 0).to(tl.uint8)
    mag = tl.abs(xs)
    c1 = mag > 0.25
    c2 = mag >= 0.75
    c3 = mag > 1.25
    c4 = mag >= 1.75
    c5 = mag > 2.5
    c6 = mag >= 3.5
    c7 = mag > 5.0
    code = tl.where(
        c7, 7,
        tl.where(
            c6, 6,
            tl.where(
                c5, 5,
                tl.where(
                    c4, 4,
                    tl.where(
                        c3, 3,
                        tl.where(c2, 2, tl.where(c1, 1, 0)),
                    ),
                ),
            ),
        ),
    ).to(tl.uint8)
    val = tl.where(
        c7, 6.0,
        tl.where(
            c6, 4.0,
            tl.where(
                c5, 3.0,
                tl.where(
                    c4, 2.0,
                    tl.where(
                        c3, 1.5,
                        tl.where(c2, 1.0, tl.where(c1, 0.5, 0.0)),
                    ),
                ),
            ),
        ),
    )
    nib = sign_bit | code
    qval = tl.where(xs < 0.0, -val, val)
    return nib, qval


@triton.jit
def _quantize_nvfp4_mse_kernel(
    w_ptr,
    gscale_ptr,
    inv_g_ptr,
    alphas_ptr,
    wq_ptr,
    bs_ptr,
    num_blks,
    NUM_ALPHAS: tl.constexpr,
    BLOCK_BLKS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    blk_ids = pid * BLOCK_BLKS + tl.arange(0, BLOCK_BLKS)
    blk_mask = blk_ids < num_blks
    j = tl.arange(0, 8)
    base_in = blk_ids[:, None] * 16 + j[None, :] * 2
    x_lo = tl.load(w_ptr + base_in, mask=blk_mask[:, None], other=0.0).to(tl.float32)
    x_hi = tl.load(w_ptr + base_in + 1, mask=blk_mask[:, None], other=0.0).to(tl.float32)

    bmax = tl.maximum(
        tl.max(tl.abs(x_lo), axis=1),
        tl.max(tl.abs(x_hi), axis=1),
    )
    gscale = tl.load(gscale_ptr).to(tl.float32)
    inv_g = tl.load(inv_g_ptr).to(tl.float32)

    best_nib_lo = tl.zeros((BLOCK_BLKS, 8), dtype=tl.uint8)
    best_nib_hi = tl.zeros((BLOCK_BLKS, 8), dtype=tl.uint8)
    best_bs_u8 = tl.zeros((BLOCK_BLKS,), dtype=tl.uint8)
    best_err = tl.full((BLOCK_BLKS,), float("inf"), dtype=tl.float32)

    for ai in tl.static_range(NUM_ALPHAS):
        a = tl.load(alphas_ptr + ai).to(tl.float32)
        bs_raw = tl.minimum(tl.div_rn(a * bmax, 6.0) * inv_g, 448.0)
        bs_e4 = tl.cast(bs_raw, tl.float8e4nv, fp_downcast_rounding="rtne")
        bs_u8 = bs_e4.to(tl.uint8, bitcast=True)
        bs_f32 = bs_e4.to(tl.float32) * gscale
        safe = tl.where(bs_f32 == 0.0, 1.0, bs_f32)
        nib_lo, q_lo = _e2m1_encode_triton(tl.div_rn(x_lo, safe[:, None]))
        nib_hi, q_hi = _e2m1_encode_triton(tl.div_rn(x_hi, safe[:, None]))
        if NUM_ALPHAS == 1:
            best_nib_lo = nib_lo
            best_nib_hi = nib_hi
            best_bs_u8 = bs_u8
        else:
            d_lo = x_lo - q_lo * bs_f32[:, None]
            d_hi = x_hi - q_hi * bs_f32[:, None]
            err = tl.sum(d_lo * d_lo + d_hi * d_hi, axis=1)
            if ai == 0:
                best_nib_lo = nib_lo
                best_nib_hi = nib_hi
                best_bs_u8 = bs_u8
                best_err = err
            else:
                better = err < best_err
                best_nib_lo = tl.where(better[:, None], nib_lo, best_nib_lo)
                best_nib_hi = tl.where(better[:, None], nib_hi, best_nib_hi)
                best_bs_u8 = tl.where(better, bs_u8, best_bs_u8)
                best_err = tl.where(better, err, best_err)

    packed = best_nib_lo | (best_nib_hi << 4)
    base_out = blk_ids[:, None] * 8 + j[None, :]
    tl.store(wq_ptr + base_out, packed, mask=blk_mask[:, None])
    tl.store(bs_ptr + blk_ids, best_bs_u8, mask=blk_mask)


_ALPHAS_TENSOR_CACHE: Dict[Tuple[Tuple[float, ...], str], torch.Tensor] = {}


def _get_alphas_tensor(alphas: Tuple[float, ...], device: torch.device) -> torch.Tensor:
    key = (tuple(float(a) for a in alphas), str(device))
    t = _ALPHAS_TENSOR_CACHE.get(key)
    if t is None:
        t = torch.tensor(key[0], dtype=torch.float32, device=device)
        _ALPHAS_TENSOR_CACHE[key] = t
    return t


def _quantize_nvfp4_mse_triton_chunk(
    wc: torch.Tensor,
    gscale_c: torch.Tensor,
    inv_g_c: torch.Tensor,
    alphas: Tuple[float, ...],
) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, k = wc.shape
    wc_c = wc.contiguous()
    num_blks = rows * (k // 16)
    wq_c = torch.empty((rows, k // 2), dtype=torch.uint8, device=wc_c.device)
    bs_c = torch.empty((rows, k // 16), dtype=torch.uint8, device=wc_c.device)
    alphas_t = _get_alphas_tensor(alphas, wc_c.device)
    block_blks = 64
    _quantize_nvfp4_mse_kernel[(triton.cdiv(num_blks, block_blks),)](
        wc_c,
        gscale_c,
        inv_g_c,
        alphas_t,
        wq_c,
        bs_c,
        num_blks,
        NUM_ALPHAS=len(alphas),
        BLOCK_BLKS=block_blks,
        num_warps=4,
    )
    return wq_c, bs_c


def quantize_nvfp4_mse(
    w: torch.Tensor,
    alphas: Tuple[float, ...] = ALPHAS_NV4_MSE,
    chunk_rows: int = 4096,
    rht_signs: Optional[torch.Tensor] = None,
    compute_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [N, K] weight to NVFP4 (wq [N,K//2] u8, bs [N,K//16] u8 e4m3, gscale [1] fp32).

    Optional `rht_signs` applies block-diagonal RHT along K prior to packing.
    When len(alphas) > 1, picks per-16-block E4M3 scale minimizing block L2 MSE.
    When `compute_device` is provided (e.g. CUDA for a CPU input tensor), each chunk is
    packed on `compute_device` (bounding transient VRAM to ~chunk_rows*K*4 B) and returned
    on `w.device`.
    """
    n, k = w.shape
    assert k % 16 == 0, f"K={k} must be divisible by 16"
    out_dev = w.device
    cdev = torch.device(compute_device) if compute_device is not None else out_dev
    signs_c = rht_signs.to(cdev) if rht_signs is not None else None
    use_triton = (
        cdev.type == "cuda"
        and os.getenv("SGLANG_NVFP4_PACK_TRITON", "1") != "0"
    )
    use_triton_rht = (
        use_triton
        and signs_c is not None
        and signs_c.shape[0] in (128, 256)
        and k % signs_c.shape[0] == 0
    )

    if use_triton and out_dev == cdev and (signs_c is None or n * k * 4 <= (96 << 20)):
        # Single-pass GPU fast path: zero fp32 allocation when no RHT; bounded <=96MiB when RHT.
        if use_triton_rht:
            wc = torch.empty((n, k), dtype=torch.float32, device=cdev)
            rht_forward(w.contiguous(), signs_c, out=wc)
        elif signs_c is not None:
            wc = apply_rht_torch(w.to(dtype=torch.float32), signs_c)
        else:
            wc = w.contiguous()
        amax_t = wc.abs().amax().to(torch.float32)
        gscale_c = (amax_t.clamp(min=1e-12) / (E4M3_MAX * E2M1_MAX)).reshape(1)
        inv_g_c = 1.0 / gscale_c
        wq_c, bs_c = _quantize_nvfp4_mse_triton_chunk(wc, gscale_c, inv_g_c, alphas)
        del wc
        return wq_c, bs_c, gscale_c

    # Pass 1: global amax (post-RHT if enabled)
    amax_t = torch.tensor(0.0, dtype=torch.float32, device=cdev)
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        if use_triton_rht:
            wc = torch.empty((r1 - r0, k), dtype=torch.float32, device=cdev)
            rht_forward(w[r0:r1].to(device=cdev).contiguous(), signs_c, out=wc)
        else:
            wc = w[r0:r1].to(device=cdev, dtype=torch.float32)
            if signs_c is not None:
                wc = apply_rht_torch(wc, signs_c)
        amax_t = torch.maximum(amax_t, wc.abs().amax())
        del wc
    gscale_c = (amax_t.clamp(min=1e-12) / (E4M3_MAX * E2M1_MAX)).reshape(1)
    inv_g = 1.0 / gscale_c

    wq = torch.empty((n, k // 2), dtype=torch.uint8, device=out_dev)
    bs = torch.empty((n, k // 16), dtype=torch.uint8, device=out_dev)

    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        if use_triton_rht:
            wc = torch.empty((r1 - r0, k), dtype=torch.float32, device=cdev)
            rht_forward(w[r0:r1].to(device=cdev).contiguous(), signs_c, out=wc)
        else:
            wc = w[r0:r1].to(device=cdev, dtype=torch.float32)
            if signs_c is not None:
                wc = apply_rht_torch(wc, signs_c)
        if use_triton:
            wq_c, best_bs_u8 = _quantize_nvfp4_mse_triton_chunk(wc, gscale_c, inv_g, alphas)
            wq[r0:r1] = wq_c.to(out_dev)
            bs[r0:r1] = best_bs_u8.to(out_dev)
            del wc
            continue
        blk = wc.reshape(r1 - r0, k // 16, 16)
        bmax = blk.abs().amax(dim=-1, keepdim=True)

        best_nib = None
        best_bs_u8 = None
        best_err = None
        for a in alphas:
            bs_e4 = (a * bmax / E2M1_MAX * inv_g).to(torch.float8_e4m3fn)
            bs_f32 = bs_e4.to(torch.float32) * gscale_c
            safe = torch.where(bs_f32 == 0, torch.ones_like(bs_f32), bs_f32)
            nib, qval = _e2m1_encode_nibbles(blk / safe)
            q_rec = qval * bs_f32
            if best_nib is None:
                best_nib = nib
                best_bs_u8 = bs_e4.view(torch.uint8).squeeze(-1)
                if len(alphas) > 1:
                    best_err = (blk - q_rec).pow(2).sum(dim=-1, keepdim=True)
            else:
                err = (blk - q_rec).pow(2).sum(dim=-1, keepdim=True)
                better = err < best_err
                best_nib = torch.where(better, nib, best_nib)
                best_bs_u8 = torch.where(better.squeeze(-1), bs_e4.view(torch.uint8).squeeze(-1), best_bs_u8)
                best_err = torch.where(better, err, best_err)

        nib_flat = best_nib.reshape(r1 - r0, k)
        wq_c = nib_flat[:, 0::2] | (nib_flat[:, 1::2] << 4)
        wq[r0:r1] = wq_c.to(out_dev)
        bs[r0:r1] = best_bs_u8.to(out_dev)

    return wq, bs, gscale_c.to(out_dev)


def quantize_mxfp4_mse(
    w: torch.Tensor,
    shifts: Tuple[float, ...] = (-1.0, 0.0, 1.0),
    chunk_rows: int = 4096,
    rht_signs: Optional[torch.Tensor] = None,
    compute_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack [N, K] weight to OCP MXFP4 (wq [N,K//2] u8, e8m0 [N,K//32] u8)."""
    n, k = w.shape
    assert k % 32 == 0, f"K={k} must be divisible by 32"
    out_dev = w.device
    cdev = torch.device(compute_device) if compute_device is not None else out_dev
    signs_c = rht_signs.to(cdev) if rht_signs is not None else None

    wq = torch.empty((n, k // 2), dtype=torch.uint8, device=out_dev)
    e8m0 = torch.empty((n, k // 32), dtype=torch.uint8, device=out_dev)

    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        wc = w[r0:r1].to(device=cdev, dtype=torch.float32)
        if signs_c is not None:
            wc = apply_rht_torch(wc, signs_c)
        blk = wc.reshape(r1 - r0, k // 32, 32)
        amax = blk.abs().amax(dim=-1, keepdim=True)
        is_zero = amax == 0.0
        safe_amax = torch.where(is_zero, torch.ones_like(amax), amax)
        base_exp = torch.floor(torch.log2(safe_amax)).clamp(min=-125.0, max=127.0) - 2.0

        best_nib = None
        best_e8 = None
        best_err = None
        for sh in shifts:
            exp = (base_exp + sh).clamp(min=-126.0, max=127.0)
            sc = torch.where(is_zero, torch.zeros_like(amax), torch.pow(2.0, exp))
            e_u8 = torch.where(is_zero, torch.zeros_like(exp), exp + 127.0).to(torch.uint8).squeeze(-1)
            safe = torch.where(sc == 0, torch.ones_like(sc), sc)
            nib, qval = _e2m1_encode_nibbles(blk / safe)
            nib = torch.where(is_zero, torch.zeros_like(nib), nib)
            q_rec = qval * sc
            if best_nib is None:
                best_nib = nib
                best_e8 = e_u8
                if len(shifts) > 1:
                    best_err = (blk - q_rec).pow(2).sum(dim=-1, keepdim=True)
            else:
                err = (blk - q_rec).pow(2).sum(dim=-1, keepdim=True)
                better = err < best_err
                best_nib = torch.where(better, nib, best_nib)
                best_e8 = torch.where(better.squeeze(-1), e_u8, best_e8)
                best_err = torch.where(better, err, best_err)

        nib_flat = best_nib.reshape(r1 - r0, k)
        wq_c = nib_flat[:, 0::2] | (nib_flat[:, 1::2] << 4)
        wq[r0:r1] = wq_c.to(out_dev)
        e8m0[r0:r1] = best_e8.to(out_dev)

    return wq, e8m0


def dequantize_mxfp4_ref(wq: torch.Tensor, e8m0: torch.Tensor) -> torch.Tensor:
    """Reference float32 dequantizer for OCP MXFP4 (CPU or CUDA)."""
    n, kh = wq.shape
    k = kh * 2
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=wq.device,
    )
    lo = lut[(wq & 0x0F).to(torch.long)]
    hi = lut[((wq >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack((lo, hi), dim=-1).reshape(n, k // 32, 32)
    e_i32 = e8m0.to(torch.int32)
    sc = torch.where(e_i32 == 0, torch.zeros_like(e_i32, dtype=torch.float32), torch.pow(2.0, (e_i32 - 127).float()))
    return (vals * sc[:, :, None]).reshape(n, k)


@triton.jit
def _dequant_mxfp4_bf16_kernel(
    q_ptr,
    e_ptr,
    out_ptr,
    N,
    K,
    stride_qn,
    stride_en,
    stride_on,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PTX: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    BLOCK_KB: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // _MX_BLK
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_n64 = offs_n.to(tl.int64)
    k0 = pid_k * BLOCK_K
    n_mask = offs_n < N
    qb = tl.load(
        q_ptr + offs_n64[:, None] * stride_qn + (k0 // 2 + tl.arange(0, BLOCK_KB))[None, :],
        mask=n_mask[:, None],
        other=0,
    )
    if USE_PTX:
        w = _unpack_dequant_ptx(qb, BLOCK_N, BLOCK_KB)
    else:
        w = _unpack_dequant(qb, BLOCK_N, BLOCK_KB) * _FP4_TRICK
    e8 = tl.load(
        e_ptr + offs_n64[:, None] * stride_en + (k0 // _MX_BLK + tl.arange(0, NB))[None, :],
        mask=n_mask[:, None],
        other=0,
    )
    sc = (e8.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
    sc = tl.reshape(tl.broadcast_to(sc[:, :, None], (BLOCK_N, NB, _MX_BLK)), (BLOCK_N, BLOCK_K))
    out = (w * sc).to(tl.bfloat16)
    tl.store(
        out_ptr + offs_n64[:, None] * stride_on + (k0 + tl.arange(0, BLOCK_K))[None, :],
        out,
        mask=n_mask[:, None],
    )


def dequantize_mxfp4_bf16(
    wq: torch.Tensor,
    e8m0: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast GPU Triton OCP MXFP4 -> bf16 dequant (wide-M prefill fallback)."""
    N, KH = wq.shape
    K = KH * 2
    assert K % 256 == 0, f"K={K} must be a multiple of 256"
    if out is None:
        out = torch.empty((N, K), dtype=torch.bfloat16, device=wq.device)
    block_n, block_k = 32, 256
    _dequant_mxfp4_bf16_kernel[(triton.cdiv(N, block_n), K // block_k)](
        wq,
        e8m0,
        out,
        N,
        K,
        wq.stride(0),
        e8m0.stride(0),
        out.stride(0),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        USE_PTX=NVFP4_GEMV_PTX,
        num_warps=4,
        num_stages=2,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Triton Online Pease FWHT & Fused Activation-Rotation Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _pease_fwht_1d(v, D: tl.constexpr, LOG2_D: tl.constexpr, INV_SQRT_D: tl.constexpr):
    """Exact Sylvester-Hadamard transform on 1D vector v[D] in float32."""
    for _ in tl.static_range(LOG2_D):
        v2 = tl.reshape(v, (D // 2, 2))
        a, b = tl.split(v2)
        v = tl.reshape(tl.trans(tl.join(a + b, a - b)), (D,))
    return v * INV_SQRT_D


@triton.jit
def _rht_forward_kernel(
    x_ptr,
    signs_ptr,
    out_ptr,
    stride_xm,
    stride_om,
    D: tl.constexpr,
    LOG2_D: tl.constexpr,
    INV_SQRT_D: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    m = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, D)
    pdl_wait(USE_PDL)
    x = tl.load(x_ptr + m * stride_xm + blk * D + offs).to(tl.float32)
    s = tl.load(signs_ptr + offs).to(tl.float32)
    y = _pease_fwht_1d(x * s, D, LOG2_D, INV_SQRT_D)
    tl.store(out_ptr + m * stride_om + blk * D + offs, y.to(out_ptr.dtype.element_ty))
    pdl_trigger(USE_PDL)


def rht_forward(
    x: torch.Tensor,
    signs: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply block-diagonal RHT-D (D=128 or 256) along last dim of [M, K] BF16/FP32 tensor."""
    m, k = x.shape
    d = signs.shape[0]
    assert d in (128, 256) and k % d == 0
    if _HB_1K_RHT_CUDA and d == 256 and x.is_cuda:
        from sglang.srt.layers.quantization.rht256_cuda import rht256_forward_cuda

        res = rht256_forward_cuda(x, signs, out=out, use_pdl=PDL)
        if res is not None:
            return res
    if out is None:
        out = torch.empty_like(x)
    _rht_forward_kernel[(m, k // d)](
        x,
        signs,
        out,
        x.stride(0),
        out.stride(0),
        D=d,
        LOG2_D=7 if d == 128 else 8,
        INV_SQRT_D=1.0 / math.sqrt(d),
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=2 if d == 128 else 4,
    )
    return out


@triton.jit
def _fused_gated_rmsnorm_rht_kernel(
    x_ptr,
    z_ptr,
    nw_ptr,
    signs_ptr,
    out_ptr,
    normed_out_ptr,
    z_scale_ptr,
    stride_xm,
    stride_zm,
    stride_om,
    stride_nm,
    eps,
    HEAD_DIM: tl.constexpr,
    RHT_DIM: tl.constexpr,
    LOG2_RHT: tl.constexpr,
    INV_SQRT_RHT: tl.constexpr,
    SIGMOID_GATE: tl.constexpr,
    HAS_NORMED_OUT: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
    HAS_Z_SCALE: tl.constexpr = False,
):
    """Fused GDN gated RMSNorm (per HEAD_DIM=128) + RHT (D=128 or D=256)."""
    m = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, RHT_DIM)
    pdl_wait(USE_PDL)
    base_x = x_ptr + m * stride_xm + blk * RHT_DIM
    base_z = z_ptr + m * stride_zm + blk * RHT_DIM
    xf = tl.load(base_x + offs).to(tl.float32)
    zf = tl.load(base_z + offs).to(tl.float32)
    if HAS_Z_SCALE:
        zs = tl.load(z_scale_ptr + m).to(tl.bfloat16).to(tl.float32)
        zf = (zf * zs).to(tl.bfloat16).to(tl.float32)
    nw = tl.load(nw_ptr + (offs % HEAD_DIM)).to(tl.float32)

    if RHT_DIM == HEAD_DIM:
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / HEAD_DIM + eps)
        yn = xf * rstd * nw
    else:
        # RHT_DIM == 2 * HEAD_DIM (256 = 2 x 128 v-heads): normalize each 128-head independently!
        x2 = tl.reshape(xf, (2, HEAD_DIM))
        rstd2 = tl.rsqrt(tl.sum(x2 * x2, axis=1) / HEAD_DIM + eps)
        yn = tl.reshape(x2 * rstd2[:, None], (RHT_DIM,)) * nw

    if SIGMOID_GATE:
        yn = yn * tl.sigmoid(zf)
    else:
        yn = yn * (zf * tl.sigmoid(zf))
    # Match baseline BF16 precision before rotation
    yn_bf16 = yn.to(tl.bfloat16)
    if HAS_NORMED_OUT:
        tl.store(normed_out_ptr + m * stride_nm + blk * RHT_DIM + offs, yn_bf16)
    yn = yn_bf16.to(tl.float32)

    s = tl.load(signs_ptr + offs).to(tl.float32)
    y_rot = _pease_fwht_1d(yn * s, RHT_DIM, LOG2_RHT, INV_SQRT_RHT)
    tl.store(out_ptr + m * stride_om + blk * RHT_DIM + offs, y_rot.to(out_ptr.dtype.element_ty))
    pdl_trigger(USE_PDL)


def fused_gated_rmsnorm_rht(
    x: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    signs: torch.Tensor,
    head_dim: int = 128,
    sigmoid_gate: bool = False,
    out: Optional[torch.Tensor] = None,
    normed_out: Optional[torch.Tensor] = None,
    z_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute RHT(RMSNormGated(x, z)) in one kernel launch. x/z: [M, K] bf16."""
    m, k = x.shape
    rht_dim = signs.shape[0]
    assert rht_dim in (head_dim, 2 * head_dim) and k % rht_dim == 0
    if out is None:
        out = torch.empty_like(x)
    if normed_out is not None:
        assert normed_out is not out and normed_out.shape == x.shape
    if _HB_1K_RHT_CUDA and rht_dim == 256 and head_dim == 128 and x.is_cuda:
        from sglang.srt.layers.quantization.rht256_cuda import (
            fused_gated_rmsnorm_rht256_cuda,
        )

        res = fused_gated_rmsnorm_rht256_cuda(
            x,
            z,
            norm_weight,
            eps,
            signs,
            sigmoid_gate=sigmoid_gate,
            out=out,
            normed_out=normed_out,
            use_pdl=PDL,
            z_scale=z_scale,
        )
        if res is not None:
            return res
    has_normed_out = normed_out is not None
    normed_arg = normed_out if has_normed_out else out
    has_z_scale = z_scale is not None
    zs_arg = z_scale.contiguous() if has_z_scale else signs
    _fused_gated_rmsnorm_rht_kernel[(m, k // rht_dim)](
        x,
        z,
        norm_weight,
        signs,
        out,
        normed_arg,
        zs_arg,
        x.stride(0),
        z.stride(0),
        out.stride(0),
        normed_arg.stride(0),
        eps,
        HEAD_DIM=head_dim,
        RHT_DIM=rht_dim,
        LOG2_RHT=7 if rht_dim == 128 else 8,
        INV_SQRT_RHT=1.0 / math.sqrt(rht_dim),
        SIGMOID_GATE=sigmoid_gate,
        HAS_NORMED_OUT=has_normed_out,
        USE_PDL=PDL,
        HAS_Z_SCALE=has_z_scale,
        launch_pdl=PDL,
        num_warps=2 if rht_dim == 128 else 4,
    )
    return out


@triton.jit
def _fused_sigmoid_mul_rht256_kernel(
    out_ptr,
    gated_out_ptr,
    attn_ptr,
    gate_ptr,
    signs_ptr,
    attn_stride_row,
    out_stride_row,
    gated_stride_row,
    gate_stride_row,
    gate_stride_head,
    HEAD_DIM: tl.constexpr,
    HAS_GATED_OUT: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    """Fused QSA attention output gate (attn * sigmoid(gate)) + RHT-256 in 1 launch."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, HEAD_DIM)
    pdl_wait(USE_PDL)
    attn = tl.load(attn_ptr + row * attn_stride_row + head * HEAD_DIM + d).to(tl.float32)
    gate_off = row * gate_stride_row + head * gate_stride_head + d
    g = tl.load(gate_ptr + gate_off).to(tl.float32)
    gated_bf16 = (attn * tl.sigmoid(g)).to(tl.bfloat16)
    if HAS_GATED_OUT:
        tl.store(gated_out_ptr + row * gated_stride_row + head * HEAD_DIM + d, gated_bf16)
    gated = gated_bf16.to(tl.float32)
    s = tl.load(signs_ptr + d).to(tl.float32)
    y_rot = _pease_fwht_1d(gated * s, HEAD_DIM, 8, 0.0625)
    tl.store(out_ptr + row * out_stride_row + head * HEAD_DIM + d, y_rot.to(out_ptr.dtype.element_ty))
    pdl_trigger(USE_PDL)


def fused_sigmoid_mul_rht256(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    signs: torch.Tensor,
    inplace: bool = True,
    out: Optional[torch.Tensor] = None,
    gated_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Drop-in replacement for fused_sigmoid_mul that also applies per-head RHT-256."""
    assert signs.shape == (256,)
    if out is None:
        out = attn_output if inplace else torch.empty_like(attn_output)
    if gated_out is not None:
        assert gated_out is not out and gated_out.shape == attn_output.shape
    if attn_output.shape[0] == 0:
        return out
    if _HB_1K_RHT_CUDA and attn_output.is_cuda:
        from sglang.srt.layers.quantization.rht256_cuda import (
            fused_sigmoid_mul_rht256_cuda,
        )

        res = fused_sigmoid_mul_rht256_cuda(
            attn_output,
            gate,
            signs,
            inplace=inplace,
            out=out,
            gated_out=gated_out,
            use_pdl=PDL,
        )
        if res is not None:
            return res
    if gate.ndim == 3 and attn_output.ndim == 2:
        num_tokens, num_heads, head_dim = gate.shape
        hidden_dim = num_heads * head_dim
        assert head_dim == 256 and attn_output.shape == (num_tokens, hidden_dim)
        gate_stride_row = gate.stride(0)
        gate_stride_head = gate.stride(1)
    else:
        num_tokens, hidden_dim = attn_output.shape
        head_dim = 256
        num_heads = hidden_dim // head_dim
        gate_stride_row = gate.stride(0)
        gate_stride_head = head_dim
    has_gated_out = gated_out is not None
    gated_arg = gated_out if has_gated_out else out
    _fused_sigmoid_mul_rht256_kernel[(num_tokens, num_heads)](
        out,
        gated_arg,
        attn_output,
        gate,
        signs,
        attn_output.stride(0),
        out.stride(0),
        gated_arg.stride(0),
        gate_stride_row,
        gate_stride_head,
        HEAD_DIM=256,
        HAS_GATED_OUT=has_gated_out,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Fused Gated-RMSNorm (+ optional RHT-128 Tensor-Core dot) NVFP4 PTX GEMV
# ---------------------------------------------------------------------------


@triton.jit
def _w4a16_nvfp4_gemv_norm_gated_kernel(
    x_ptr,
    z_ptr,
    nw_ptr,
    rmat_ptr,
    q_ptr,
    s_ptr,
    g_ptr,
    y_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_zm,
    stride_qn,
    stride_sn,
    stride_ym,
    norm_eps,
    PER_CHANNEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    M_PAD: tl.constexpr,
    SPLITS: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PTX: tl.constexpr,
    NORM_SIGMOID: tl.constexpr,
    USE_RHT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """H1-B fused gated RMSNorm (NORM_G == BLOCK_K == 128) inside Blackwell PTX NVFP4 GEMV."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    BLOCK_KB: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // _FP4_BLK

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M_PAD)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, BLOCK_KB)
    n_mask = offs_n < N
    m_mask = offs_m < M

    norm_w = tl.load(nw_ptr + offs_k).to(tl.float32)
    if USE_RHT:
        # Load [128, 128] R_128^T bf16 once per CTA (L1-resident across all CTAs)
        rmat = tl.load(rmat_ptr + offs_k[:, None] * BLOCK_K + offs_k[None, :])

    pdl_wait(USE_PDL)
    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(pid_k * BLOCK_K, K, SPLITS * BLOCK_K):
        qb = tl.load(
            q_ptr + offs_n[:, None] * stride_qn + (k0 // 2 + offs_kb)[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        if USE_PTX:
            w = _unpack_dequant_ptx(qb, BLOCK_N, BLOCK_KB)
        else:
            w = _unpack_dequant(qb, BLOCK_N, BLOCK_KB)
        s = _load_block_scales(
            s_ptr, offs_n, k0 // _FP4_BLK, n_mask, BLOCK_N, BLOCK_K, stride_sn, NB, False
        )
        w = w * s

        kk = k0 + offs_k
        if USE_DOT:
            x = tl.load(x_ptr + offs_m[:, None] * stride_xm + kk[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            z = tl.load(z_ptr + offs_m[:, None] * stride_zm + kk[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=1) / BLOCK_K + norm_eps)
            yn = x * rstd[:, None] * norm_w[None, :]
            if NORM_SIGMOID:
                yn = yn * tl.sigmoid(z)
            else:
                yn = yn * (z * tl.sigmoid(z))
            xb = yn.to(tl.bfloat16)
            if USE_RHT:
                xb = tl.dot(xb, rmat, out_dtype=tl.float32).to(tl.bfloat16)
            acc += tl.dot(xb, tl.trans(w), out_dtype=tl.float32)
        else:
            xv = tl.load(x_ptr + kk).to(tl.float32)
            zv = tl.load(z_ptr + kk).to(tl.float32)
            rstd1 = tl.rsqrt(tl.sum(xv * xv, axis=0) / BLOCK_K + norm_eps)
            yv = xv * rstd1 * norm_w
            if NORM_SIGMOID:
                yv = yv * tl.sigmoid(zv)
            else:
                yv = yv * (zv * tl.sigmoid(zv))
            yv = yv.to(tl.bfloat16).to(tl.float32)
            if USE_RHT:
                yv = tl.sum(yv[:, None] * rmat.to(tl.float32), axis=0)
            acc += tl.sum(w.to(tl.float32) * yv[None, :], axis=1)[None, :]

    if SPLITS == 1:
        if PER_CHANNEL:
            gs = tl.load(g_ptr + offs_n, mask=n_mask, other=0.0)
            acc = acc * (gs if USE_PTX else gs * _FP4_TRICK)[None, :]
        else:
            gs = tl.load(g_ptr)
            acc = acc * (gs if USE_PTX else gs * _FP4_TRICK)
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            acc.to(tl.bfloat16).to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )
        pdl_trigger(USE_PDL)
        return

    slot = offs_m[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    base = ws_ptr + (pid_n * SPLITS) * (M_PAD * BLOCK_N)
    tl.store(base + pid_k * (M_PAD * BLOCK_N) + slot, acc, cache_modifier=".cg")
    tl.debug_barrier()
    done = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
    if done == SPLITS - 1:
        tot = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
        for s_i in tl.static_range(SPLITS):
            tot += tl.load(base + s_i * (M_PAD * BLOCK_N) + slot, cache_modifier=".cg")
        if PER_CHANNEL:
            gs = tl.load(g_ptr + offs_n, mask=n_mask, other=0.0)
            tot = tot * (gs if USE_PTX else gs * _FP4_TRICK)[None, :]
        else:
            gs = tl.load(g_ptr)
            tot = tot * (gs if USE_PTX else gs * _FP4_TRICK)
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            tot.to(tl.bfloat16).to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )
        tl.store(cnt_ptr + pid_n, 0, cache_modifier=".cg")
    pdl_trigger(USE_PDL)


def w4a16_nvfp4_gemv_norm_gated(
    x: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gscale: torch.Tensor,
    *,
    sigmoid_gate: bool = False,
    rmat_t_bf16: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    cfg: Optional[Tuple[int, int, int, bool, int, int]] = None,
) -> torch.Tensor:
    """Fused gated RMSNorm (group=128) + optional RHT-128 + Blackwell PTX NVFP4 GEMV."""
    m, k = x.shape
    n = wq.shape[0]
    assert k % 128 == 0 and norm_weight.numel() == 128
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    g = gscale.reshape(-1)
    if g.dtype != torch.float32 or not g.is_contiguous():
        g = g.contiguous().float()
    if cfg is None:
        cfg = (64, 128, 4, m > 1, 8, 3)
    block_n, block_k, splits, use_dot, num_warps, num_stages = cfg
    assert block_k == 128
    use_dot = use_dot or m > 1
    m_pad = _m_pad(m, use_dot)
    if m_pad >= 64 and num_stages > 2:
        num_stages = 2
    ws, cnt = _workspace(x.device)
    n_blocks = triton.cdiv(n, block_n)
    use_rht = rmat_t_bf16 is not None
    r_arg = rmat_t_bf16 if use_rht else x  # unused dummy ptr when USE_RHT=False
    _w4a16_nvfp4_gemv_norm_gated_kernel[(n_blocks, splits)](
        x,
        z,
        norm_weight,
        r_arg,
        wq,
        bs.view(torch.float8_e4m3fn),
        g,
        out,
        ws,
        cnt,
        m,
        n,
        k,
        x.stride(0),
        z.stride(0),
        wq.stride(0),
        bs.stride(0),
        out.stride(0),
        eps,
        PER_CHANNEL=g.numel() > 1,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        M_PAD=m_pad,
        SPLITS=splits,
        USE_DOT=use_dot,
        USE_PTX=NVFP4_GEMV_PTX,
        NORM_SIGMOID=sigmoid_gate,
        USE_RHT=use_rht,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Blackwell PTX OCP MXFP4 (4.25-bit) GEMV + Indexed-Out GEMVs (H22 lm_head)
# ---------------------------------------------------------------------------


@triton.jit
def _store_maybe_indexed(
    acc,
    y_ptr,
    row_idx_ptr,
    offs_m,
    offs_n,
    stride_ym,
    stride_yn,
    m_mask,
    n_mask,
    INDEXED: tl.constexpr,
):
    val = acc.to(tl.bfloat16).to(y_ptr.dtype.element_ty)
    if INDEXED:
        dst_n = tl.load(row_idx_ptr + offs_n, mask=n_mask, other=0).to(tl.int64)
        tl.store(
            y_ptr + offs_m.to(tl.int64)[:, None] * stride_ym + dst_n[None, :] * stride_yn,
            val,
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        tl.store(
            y_ptr + offs_m.to(tl.int64)[:, None] * stride_ym + offs_n.to(tl.int64)[None, :] * stride_yn,
            val,
            mask=m_mask[:, None] & n_mask[None, :],
        )


@triton.jit
def _w4a16_mxfp4_gemv_kernel(
    x_ptr,
    q_ptr,
    e_ptr,
    y_ptr,
    row_idx_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_qn,
    stride_en,
    stride_ym,
    stride_yn,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    M_PAD: tl.constexpr,
    SPLITS: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PTX: tl.constexpr,
    INDEXED: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Blackwell PTX 4.25-bit OCP MXFP4 GEMV (1-inst e2m1->bf16x2 + 1-shift u16<<7 E8M0->bf16)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    BLOCK_KB: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // _MX_BLK

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M_PAD)
    offs_kb = tl.arange(0, BLOCK_KB)
    n_mask = offs_n < N
    m_mask = offs_m < M

    pdl_wait(USE_PDL)
    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(pid_k * BLOCK_K, K, SPLITS * BLOCK_K):
        qb = tl.load(
            q_ptr + offs_n[:, None] * stride_qn + (k0 // 2 + offs_kb)[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        if USE_PTX:
            w = _unpack_dequant_ptx(qb, BLOCK_N, BLOCK_KB)
        else:
            w = _unpack_dequant(qb, BLOCK_N, BLOCK_KB) * _FP4_TRICK
        e8 = tl.load(
            e_ptr + offs_n[:, None] * stride_en + (k0 // _MX_BLK + tl.arange(0, NB))[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        # Exact IEEE-754 BF16 power-of-2 decode: (e8m0 << 7) -> 2^(e-127) (0 -> +0.0)
        sc = (e8.to(tl.uint16) << 7).to(tl.bfloat16, bitcast=True)
        sc = tl.reshape(tl.broadcast_to(sc[:, :, None], (BLOCK_N, NB, _MX_BLK)), (BLOCK_N, BLOCK_K))
        w = w * sc
        if USE_DOT:
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + (k0 + tl.arange(0, BLOCK_K))[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            acc += tl.dot(x, tl.trans(w), out_dtype=tl.float32)
        else:
            xv = tl.load(x_ptr + (k0 + tl.arange(0, BLOCK_K))).to(tl.float32)
            acc += tl.sum(w.to(tl.float32) * xv[None, :], axis=1)[None, :]

    if SPLITS == 1:
        _store_maybe_indexed(acc, y_ptr, row_idx_ptr, offs_m, offs_n, stride_ym, stride_yn, m_mask, n_mask, INDEXED)
        pdl_trigger(USE_PDL)
        return

    slot = offs_m[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    base = ws_ptr + (pid_n * SPLITS) * (M_PAD * BLOCK_N)
    tl.store(base + pid_k * (M_PAD * BLOCK_N) + slot, acc, cache_modifier=".cg")
    tl.debug_barrier()
    done = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
    if done == SPLITS - 1:
        tot = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
        for s_i in tl.static_range(SPLITS):
            tot += tl.load(base + s_i * (M_PAD * BLOCK_N) + slot, cache_modifier=".cg")
        _store_maybe_indexed(tot, y_ptr, row_idx_ptr, offs_m, offs_n, stride_ym, stride_yn, m_mask, n_mask, INDEXED)
        tl.store(cnt_ptr + pid_n, 0, cache_modifier=".cg")
    pdl_trigger(USE_PDL)


def w4a16_mxfp4_gemv(
    x: torch.Tensor,
    wq: torch.Tensor,
    e8m0: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    row_idx: Optional[torch.Tensor] = None,
    cfg: Optional[Tuple[int, int, int, bool, int, int]] = None,
) -> torch.Tensor:
    m, k = x.shape
    n = wq.shape[0]
    assert wq.shape[1] == k // 2 and e8m0.shape == (n, k // 32)
    if out is None:
        assert row_idx is None
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if cfg is None:
        if n >= 65536:
            cfg = (128, 256, 1, m > 1, 4, 2) if m <= 16 else (128, 256, 1, True, 8, 2)
        elif n <= 4096 and k >= 4096:
            cfg = (64, 256, 4, m > 1, 8, 3)
        else:
            cfg = (64, 256, 1, m > 1, 4, 3)
    block_n, block_k, splits, use_dot, num_warps, num_stages = cfg
    assert k % block_k == 0
    use_dot = use_dot or m > 1
    m_pad = _m_pad(m, use_dot)
    if m_pad >= 64 and num_stages > 2:
        num_stages = 2
    ws, cnt = _workspace(x.device)
    n_blocks = triton.cdiv(n, block_n)
    indexed = row_idx is not None
    idx_arg = row_idx if indexed else cnt
    _w4a16_mxfp4_gemv_kernel[(n_blocks, splits)](
        x,
        wq,
        e8m0,
        out,
        idx_arg,
        ws,
        cnt,
        m,
        n,
        k,
        x.stride(0),
        wq.stride(0),
        e8m0.stride(0),
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        M_PAD=m_pad,
        SPLITS=splits,
        USE_DOT=use_dot,
        USE_PTX=NVFP4_GEMV_PTX,
        INDEXED=indexed,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


@triton.jit
def _w4a16_nvfp4_gemv_indexed_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    g_ptr,
    y_ptr,
    row_idx_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_qn,
    stride_sn,
    stride_ym,
    stride_yn,
    PER_CHANNEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    M_PAD: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PTX: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """SPLITS=1 wide-N NVFP4 PTX GEMV writing directly into y[:, row_idx[n]] (H22 lm_head cold)."""
    pid_n = tl.program_id(0)
    BLOCK_KB: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // _FP4_BLK

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M_PAD)
    offs_kb = tl.arange(0, BLOCK_KB)
    n_mask = offs_n < N
    m_mask = offs_m < M

    pdl_wait(USE_PDL)
    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        qb = tl.load(
            q_ptr + offs_n[:, None] * stride_qn + (k0 // 2 + offs_kb)[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        if USE_PTX:
            w = _unpack_dequant_ptx(qb, BLOCK_N, BLOCK_KB)
        else:
            w = _unpack_dequant(qb, BLOCK_N, BLOCK_KB)
        s = _load_block_scales(
            s_ptr, offs_n, k0 // _FP4_BLK, n_mask, BLOCK_N, BLOCK_K, stride_sn, NB, False
        )
        w = w * s
        if USE_DOT:
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + (k0 + tl.arange(0, BLOCK_K))[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            acc += tl.dot(x, tl.trans(w), out_dtype=tl.float32)
        else:
            xv = tl.load(x_ptr + (k0 + tl.arange(0, BLOCK_K))).to(tl.float32)
            acc += tl.sum(w.to(tl.float32) * xv[None, :], axis=1)[None, :]

    if PER_CHANNEL:
        gs = tl.load(g_ptr + offs_n, mask=n_mask, other=0.0)
        acc = acc * (gs if USE_PTX else gs * _FP4_TRICK)[None, :]
    else:
        gs = tl.load(g_ptr)
        acc = acc * (gs if USE_PTX else gs * _FP4_TRICK)
    _store_maybe_indexed(acc, y_ptr, row_idx_ptr, offs_m, offs_n, stride_ym, stride_yn, m_mask, n_mask, True)
    pdl_trigger(USE_PDL)


def w4a16_nvfp4_gemv_indexed(
    x: torch.Tensor,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gscale: torch.Tensor,
    out: torch.Tensor,
    row_idx: torch.Tensor,
    cfg: Optional[Tuple[int, int, bool, int, int]] = None,
) -> torch.Tensor:
    m, k = x.shape
    n = wq.shape[0]
    g = gscale.reshape(-1)
    if g.dtype != torch.float32 or not g.is_contiguous():
        g = g.contiguous().float()
    if cfg is None:
        if m <= 16:
            cfg = (128, 256, m > 1, 4, 2)
        elif m <= 32:
            cfg = (128, 256, True, 8, 3 if NVFP4_EXTEND_OPT else 2)
        else:
            # M=33..64: single-pass SMEM-safe tile (SM120 sweep winner: 485.4us vs 503.8us)
            cfg = (128, 256, True, 8, 2)
    block_n, block_k, use_dot, num_warps, num_stages = cfg
    use_dot = use_dot or m > 1
    m_pad = _m_pad(m, use_dot)
    _w4a16_nvfp4_gemv_indexed_kernel[(triton.cdiv(n, block_n),)](
        x,
        wq,
        bs.view(torch.float8_e4m3fn),
        g,
        out,
        row_idx,
        m,
        n,
        k,
        x.stride(0),
        wq.stride(0),
        bs.stride(0),
        out.stride(0),
        out.stride(1),
        PER_CHANNEL=g.numel() > 1,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        M_PAD=m_pad,
        USE_DOT=use_dot,
        USE_PTX=NVFP4_GEMV_PTX,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


@triton.jit
def _w8a16_gemv_indexed_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    row_idx_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_ym,
    stride_yn,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    M_PAD: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """SPLITS=1 FP8 W8A16 GEMV writing directly into y[:, row_idx[n]] (H22 lm_head hot-32K)."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M_PAD)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n < N
    m_mask = offs_m < M

    pdl_wait(USE_PDL)
    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + kk[None, :], mask=n_mask[:, None], other=0.0)
        if USE_DOT:
            x = tl.load(x_ptr + offs_m[:, None] * stride_xm + kk[None, :], mask=m_mask[:, None], other=0.0)
            acc += tl.dot(x, tl.trans(w.to(tl.bfloat16)), out_dtype=tl.float32)
        else:
            xv = tl.load(x_ptr + kk).to(tl.float32)
            acc += tl.sum(w.to(tl.float32) * xv[None, :], axis=1)[None, :]

    sc = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc * sc[None, :]
    _store_maybe_indexed(acc, y_ptr, row_idx_ptr, offs_m, offs_n, stride_ym, stride_yn, m_mask, n_mask, True)
    pdl_trigger(USE_PDL)


def w8a16_gemv_indexed(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    row_idx: torch.Tensor,
    cfg: Optional[Tuple[int, int, bool, int, int]] = None,
) -> torch.Tensor:
    m, k = x.shape
    n = w_fp8.shape[0]
    s = scale.reshape(-1)
    if s.dtype != torch.float32 or not s.is_contiguous():
        s = s.contiguous().float()
    if cfg is None:
        if m > 32:
            # M=33..64: keep SMEM well under 99 KiB (BLOCK_K=128, stages=2 -> ~64 KiB)
            cfg = (128, 128, True, 8, 2) if not _HB_1K_H22_OPT else (64, 128, True, 4, 2)
        elif m > 1:
            cfg = (64, 256, True, 4, 3) if _HB_1K_H22_OPT else (128, 256, True, 8, 3)
        else:
            cfg = (32, 256, False, 4, 3)
    block_n, block_k, use_dot, num_warps, num_stages = cfg
    use_dot = use_dot or m > 1
    m_pad = _m_pad(m, use_dot)
    _w8a16_gemv_indexed_kernel[(triton.cdiv(n, block_n),)](
        x,
        w_fp8,
        s,
        out,
        row_idx,
        m,
        n,
        k,
        x.stride(0),
        w_fp8.stride(0),
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        M_PAD=m_pad,
        USE_DOT=use_dot,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
