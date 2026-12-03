# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Real packed RHT-256 + OCP MXFP4 (4.25 bit/elem) KV storage and Triton kernels.

Physical storage per (token, kv_head): 136 bytes (uint8[slots, HKV, 136])
  - bytes   0..127: 256 E2M1 FP4 nibbles packed 2 per byte (lo nibble = even, hi nibble = odd)
  - bytes 128..135: 8 OCP E8M0 shared exponent bytes (one per 32-element block)
    * 0      -> scale = 0.0 (exact via IEEE-754 (0 << 23) bitcast)
    * 1..254 -> scale = 2^(e - 127) (exact via IEEE-754 (e << 23) bitcast)

Per-token storage across 12 target + 1 MTP layer (2 kv_heads x 256 dim):
  - Main K/V: 13 * 2 * 2 * 136 = 7,072 B  (vs 13,312 B FP8 -> -46.9%)
  - QSA idx :                      832 B
  - Total   :                    7,904 B/tok (vs 14,144 B FP8 -> 1.79x KV capacity)

Orthogonal rotation algebra (R_K, R_V in R^{256x256}, R^T R = I):
  - Write : store MXFP4(K @ R_K^T) and MXFP4(V @ R_V^T)
  - Read  : rotate Q once (Q_rot = Q @ R_K^T), run attention directly in rotated
            space (ZERO inverse rotation in the 2,051-col loop), then rotate
            output once (O = O_rot @ R_V).
"""

from __future__ import annotations

import math
import os
from typing import Dict, Iterable

import torch
import triton
import triton.language as tl

from sglang.kernels.triton_pdl import PDL, pdl_trigger, pdl_wait
from sglang.srt.layers.attention.qsa.decode_attn import (
    QSADecodeAttnWorkspace,
    _BLOCK_H,
    _LOG2E,
    _launch_config,
    _store_split,
)

PACKED_HEAD_BYTES = 136
_HEAD_DIM = 256
_PACKED_VAL_BYTES = 128
_NUM_BLOCKS = 8
_BLOCK_ELEMS = 32
_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def _build_hadamard(dim: int) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < dim:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / math.sqrt(dim)).to(torch.float32)


class QSAPackedMXFP4State:
    """Pre-allocated per-layer RHT-256 orthogonal matrices (CUDA-graph safe)."""

    def __init__(self, *, layer_ids: Iterable[int], device: torch.device) -> None:
        self.device = torch.device(device)
        self.rot_k: Dict[int, torch.Tensor] = {}
        self.rot_k_t: Dict[int, torch.Tensor] = {}
        self.rot_v: Dict[int, torch.Tensor] = {}
        self.rot_v_t: Dict[int, torch.Tensor] = {}
        # BF16 copies for fast Tensor-Core Q / K / V / O projections
        self.rot_k_bf16: Dict[int, torch.Tensor] = {}
        self.rot_k_t_bf16: Dict[int, torch.Tensor] = {}
        self.rot_v_bf16: Dict[int, torch.Tensor] = {}
        self.rot_v_t_bf16: Dict[int, torch.Tensor] = {}

        h_mat = _build_hadamard(_HEAD_DIM)
        for lid in layer_ids:
            lid = int(lid)
            rk = self._make_rot(h_mat, seed=20261201 + lid * 31)
            rv = self._make_rot(h_mat, seed=20261201 + lid * 31 + 17)
            self.rot_k[lid] = rk
            self.rot_k_t[lid] = rk.t().contiguous()
            self.rot_v[lid] = rv
            self.rot_v_t[lid] = rv.t().contiguous()
            self.rot_k_bf16[lid] = rk.to(torch.bfloat16).contiguous()
            self.rot_k_t_bf16[lid] = rk.t().to(torch.bfloat16).contiguous()
            self.rot_v_bf16[lid] = rv.to(torch.bfloat16).contiguous()
            self.rot_v_t_bf16[lid] = rv.t().to(torch.bfloat16).contiguous()

    def _make_rot(self, h_mat: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        signs = (torch.randint(0, 2, (_HEAD_DIM,), generator=g) * 2 - 1).to(torch.float32)
        return (h_mat * signs[None, :]).to(device=self.device, dtype=torch.float32).contiguous()

    def rotate_q(self, layer_id: int, q: torch.Tensor) -> torch.Tensor:
        return torch.matmul(q.to(torch.float32), self.rot_k_t[layer_id]).to(q.dtype)

    def rotate_k(self, layer_id: int, k: torch.Tensor) -> torch.Tensor:
        return torch.matmul(k.to(torch.float32), self.rot_k_t[layer_id]).to(k.dtype)

    def rotate_v(self, layer_id: int, v: torch.Tensor) -> torch.Tensor:
        return torch.matmul(v.to(torch.float32), self.rot_v_t[layer_id]).to(v.dtype)

    def unrotate_o(self, layer_id: int, o: torch.Tensor) -> torch.Tensor:
        return torch.matmul(o.to(torch.float32), self.rot_v[layer_id]).to(o.dtype)


@triton.jit
def _e2m1_pack_nibble(x_scaled):
    """Quantize float32 value in [-inf, inf] to 4-bit E2M1 nibble (uint8, RNE)."""
    sign_bit = tl.where(x_scaled < 0.0, 8, 0).to(tl.uint8)
    mag = tl.abs(x_scaled)
    # Positive E2M1 codes 0..7: [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    # Midpoints (ties-to-even): >0.25 (code 1), >=0.75 (code 2), >1.25 (code 3),
    # >=1.75 (code 4), >2.5 (code 5), >=3.5 (code 6), >5.0 (code 7)
    code = tl.zeros_like(sign_bit)
    code = tl.where(mag > 0.25, 1, code).to(tl.uint8)
    code = tl.where(mag >= 0.75, 2, code).to(tl.uint8)
    code = tl.where(mag > 1.25, 3, code).to(tl.uint8)
    code = tl.where(mag >= 1.75, 4, code).to(tl.uint8)
    code = tl.where(mag > 2.5, 5, code).to(tl.uint8)
    code = tl.where(mag >= 3.5, 6, code).to(tl.uint8)
    code = tl.where(mag > 5.0, 7, code).to(tl.uint8)
    return sign_bit | code


@triton.jit
def _e2m1x2_to_f16_pair_ptx(packed_u8):
    """Unpack uint8[..., N] (2 FP4 per byte) into (lo_f16, hi_f16) via sm_120a PTX."""
    return tl.inline_asm_elementwise(
        "{ .reg .b8 b0, b1; .reg .b32 r0, r1; "
        "mov.b16 {b0, b1}, $2; "
        "cvt.rn.f16x2.e2m1x2 r0, b0; cvt.rn.f16x2.e2m1x2 r1, b1; "
        "prmt.b32 $0, r0, r1, 0x5410; prmt.b32 $1, r0, r1, 0x7632; }",
        "=r,=r,h",
        [packed_u8],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=2,
    )


@triton.jit
def _e2m1_nibble_to_f32_sw(nib):
    """Software fallback E2M1 nibble [0..15] -> float32 (for interpreter/testing)."""
    sign = tl.where((nib & 8) != 0, -1.0, 1.0)
    m = nib & 7
    val = tl.zeros_like(sign)
    val = tl.where(m == 1, 0.5, val)
    val = tl.where(m == 2, 1.0, val)
    val = tl.where(m == 3, 1.5, val)
    val = tl.where(m == 4, 2.0, val)
    val = tl.where(m == 5, 3.0, val)
    val = tl.where(m == 6, 4.0, val)
    val = tl.where(m == 7, 6.0, val)
    return sign * val


@triton.jit
def _unpack_mxfp4_tile(packed_u8, scales_u8, USE_PTX: tl.constexpr):
    """Unpack packed_u8 [M, 128] + scales_u8 [M, 8] -> [M, 256] float16.

    Each of the 8 scales applies to 16 consecutive packed bytes (32 elements).
    """
    M: tl.constexpr = packed_u8.shape[0]
    if USE_PTX:
        lo_f16, hi_f16 = _e2m1x2_to_f16_pair_ptx(packed_u8)
        lo = lo_f16.to(tl.float32)
        hi = hi_f16.to(tl.float32)
    else:
        lo = _e2m1_nibble_to_f32_sw(packed_u8 & 0x0F)
        hi = _e2m1_nibble_to_f32_sw(packed_u8 >> 4)

    sc_f32 = (scales_u8.to(tl.int32) << 23).to(tl.float32, bitcast=True)  # [M, 8]
    lo_b = lo.reshape(M, 8, 16) * sc_f32[:, :, None]
    hi_b = hi.reshape(M, 8, 16) * sc_f32[:, :, None]
    out = tl.join(lo_b.reshape(M, 128), hi_b.reshape(M, 128)).reshape(M, 256)
    return out.to(tl.float16)


@triton.jit
def _pack_mxfp4_kv_scatter_kernel(
    src_k_ptr,
    src_v_ptr,
    dst_k_ptr,
    dst_v_ptr,
    loc_ptr,
    sk_t,
    sk_h,
    sv_t,
    sv_h,
    dk_t,
    dk_h,
    dv_t,
    dv_h,
    HKV: tl.constexpr,
):
    """Fused K+V OCP MXFP4 pack & scatter: [T, HKV, 256] -> dst[loc, HKV, 136] uint8."""
    tok = tl.program_id(0)
    h = tl.program_id(1)
    is_v = tl.program_id(2)

    slot = tl.load(loc_ptr + tok).to(tl.int64)
    if is_v == 0:
        src_base = src_k_ptr + tok.to(tl.int64) * sk_t + h.to(tl.int64) * sk_h
        dst_base = dst_k_ptr + slot * dk_t + h.to(tl.int64) * dk_h
    else:
        src_base = src_v_ptr + tok.to(tl.int64) * sv_t + h.to(tl.int64) * sv_h
        dst_base = dst_v_ptr + slot * dv_t + h.to(tl.int64) * dv_h

    # Load 8 blocks x 16 pairs (= 256 elements) as even/odd halves
    offs_blk = tl.arange(0, 8)[:, None]   # [8, 1]
    offs_pair = tl.arange(0, 16)[None, :]  # [1, 16]
    even_idx = offs_blk * 32 + offs_pair * 2
    odd_idx = even_idx + 1

    x_even = tl.load(src_base + even_idx).to(tl.float32)  # [8, 16]
    x_odd = tl.load(src_base + odd_idx).to(tl.float32)    # [8, 16]

    amax = tl.maximum(
        tl.max(tl.abs(x_even), axis=1),
        tl.max(tl.abs(x_odd), axis=1),
    )  # [8]
    is_zero = amax == 0.0
    safe_amax = tl.where(is_zero, 1.0, amax)
    # OCP MXFP4 v1.0: shared_exp = floor(log2(amax)) - 2, biased by +127
    # Extract IEEE-754 float32 biased exponent directly: ((bits >> 23) & 0xFF) == floor(log2(x)) + 127
    raw_exp = ((safe_amax.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 2
    biased_exp = tl.where(is_zero, 0, tl.minimum(tl.maximum(raw_exp, 1), 254))
    scale_u8 = biased_exp.to(tl.uint8)  # [8]
    # Inverse scale: 2^(127 - (biased_exp - 127)) = 2^(254 - biased_exp)
    inv_exp = tl.where(is_zero, 127, 254 - biased_exp)
    inv_scale = (inv_exp.to(tl.int32) << 23).to(tl.float32, bitcast=True)[:, None]  # [8, 1]

    n_even = _e2m1_pack_nibble(x_even * inv_scale)
    n_odd = _e2m1_pack_nibble(x_odd * inv_scale)
    packed = tl.where(is_zero[:, None], 0, (n_even | (n_odd << 4))).to(tl.uint8)  # [8, 16]

    byte_idx = offs_blk * 16 + offs_pair
    tl.store(dst_base + byte_idx, packed)
    tl.store(dst_base + 128 + tl.arange(0, 8), scale_u8)


def pack_mxfp4_kv_scatter(
    src_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_k: torch.Tensor,
    dst_v: torch.Tensor,
    loc: torch.Tensor,
) -> None:
    """Pack rotated [T, HKV, 256] K/V and scatter into uint8[slots, HKV, 136] pools."""
    t = src_k.shape[0]
    if t == 0:
        return
    hkv = src_k.shape[1]
    _pack_mxfp4_kv_scatter_kernel[(t, hkv, 2)](
        src_k,
        src_v,
        dst_k,
        dst_v,
        loc,
        src_k.stride(0),
        src_k.stride(1),
        src_v.stride(0),
        src_v.stride(1),
        dst_k.stride(0),
        dst_k.stride(1),
        dst_v.stride(0),
        dst_v.stride(1),
        HKV=hkv,
        num_warps=2,
    )


@triton.jit
def _unpack_mxfp4_flat_kernel(
    src_ptr,
    dst_ptr,
    ss_t,
    ss_h,
    ds_t,
    ds_h,
    T,
    HKV: tl.constexpr,
    BLOCK_T: tl.constexpr,
    USE_PTX: tl.constexpr,
):
    """Coalesced flat unpack uint8[T, HKV, 136] -> bf16[T, HKV, 256] for prefill."""
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = offs_t < T

    src_row = src_ptr + offs_t.to(tl.int64)[:, None] * ss_t + h.to(tl.int64) * ss_h
    packed = tl.load(
        src_row + tl.arange(0, 128)[None, :], mask=tmask[:, None], other=0
    )
    scales = tl.load(
        src_row + 128 + tl.arange(0, 8)[None, :], mask=tmask[:, None], other=0
    )
    vals_f16 = _unpack_mxfp4_tile(packed, scales, USE_PTX=USE_PTX)
    dst_row = dst_ptr + offs_t.to(tl.int64)[:, None] * ds_t + h.to(tl.int64) * ds_h
    tl.store(
        dst_row + tl.arange(0, 256)[None, :],
        vals_f16.to(dst_ptr.dtype.element_ty),
        mask=tmask[:, None],
    )


def unpack_mxfp4_flat(src: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Unpack contiguous uint8[T, HKV, 136] -> out_dtype[T, HKV, 256]."""
    t, hkv, b = src.shape
    assert b == PACKED_HEAD_BYTES
    out = torch.empty((t, hkv, _HEAD_DIM), dtype=out_dtype, device=src.device)
    if t == 0:
        return out
    block_t = 16
    grid = (triton.cdiv(t, block_t), hkv)
    _unpack_mxfp4_flat_kernel[grid](
        src,
        out,
        src.stride(0),
        src.stride(1),
        out.stride(0),
        out.stride(1),
        t,
        HKV=hkv,
        BLOCK_T=block_t,
        USE_PTX=not _INTERPRET,
        num_warps=4,
    )
    return out


@triton.jit
def _qsa_decode_attn_mxfp4_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    seq_lens_ptr,
    topk_ptr,
    req_to_token_ptr,
    row_req_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    arrivals_ptr,
    qk_scale,
    topk_stride,
    req_to_token_stride,
    NCOLS: tl.constexpr,
    HKV: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PREFIX_VALID: tl.constexpr,
    USE_PDL: tl.constexpr,
    USE_PTX: tl.constexpr,
    F32_DOT: tl.constexpr,
):
    sid = tl.program_id(0)
    kvh = tl.program_id(1)
    row = tl.program_id(2)
    grp = row * HKV + kvh
    offs_h = tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    offs_p = tl.arange(0, 128)
    offs_s = tl.arange(0, 8)
    hmask = offs_h < GROUP
    qo_off = (grp * GROUP + offs_h)[:, None] * D + offs_d[None, :]
    row_stride = HKV * 136
    hd_base = kvh * 136

    pdl_wait(USE_PDL)
    q = tl.load(q_ptr + qo_off, mask=hmask[:, None], other=0.0).to(tl.float16)
    length = tl.load(seq_lens_ptr + row)
    req = tl.load(row_req_ptr + row).to(tl.int64)
    ncols = tl.minimum(length, NCOLS) if PREFIX_VALID else NCOLS
    chunk = tl.cdiv(tl.cdiv(ncols, NUM_SPLITS), BLOCK_N) * BLOCK_N
    start = sid * chunk
    end = tl.minimum(start + chunk, ncols)

    m_i = tl.full([BLOCK_H], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_H], tl.float32)
    acc = tl.zeros([BLOCK_H, D], tl.float32)
    for n0 in range(start, end, BLOCK_N):
        cols = n0 + offs_n
        pos = tl.load(topk_ptr + row * topk_stride + cols, mask=cols < end, other=-1)
        valid = (pos >= 0) & (pos < length)
        slot = tl.load(
            req_to_token_ptr + req * req_to_token_stride + pos, mask=valid, other=0
        )
        base_off = slot.to(tl.int64)[:, None] * row_stride + hd_base
        kp = tl.load(k_ptr + base_off + offs_p[None, :])
        ks = tl.load(k_ptr + base_off + 128 + offs_s[None, :])
        k = _unpack_mxfp4_tile(kp, ks, USE_PTX=USE_PTX)

        vp = tl.load(v_ptr + base_off + offs_p[None, :])
        vs = tl.load(v_ptr + base_off + 128 + offs_s[None, :])
        v = _unpack_mxfp4_tile(vp, vs, USE_PTX=USE_PTX)

        if F32_DOT:
            s = tl.dot(q.to(tl.float32), tl.trans(k.to(tl.float32)), input_precision="ieee")
        else:
            s = tl.dot(q, tl.trans(k))
        s = tl.where(valid[None, :], s * qk_scale, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.where(valid[None, :], tl.exp2(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        if F32_DOT:
            acc += tl.dot(p, v.to(tl.float32), input_precision="ieee")
        else:
            acc += tl.dot(p.to(tl.float16), v)
        m_i = m_new

    _store_split(
        acc,
        m_i,
        l_i,
        out_ptr,
        partial_out_ptr,
        partial_lse_ptr,
        arrivals_ptr,
        grp,
        sid,
        qo_off,
        offs_h,
        offs_d,
        hmask,
        GROUP=GROUP,
        BLOCK_H=BLOCK_H,
        D=D,
        NUM_SPLITS=NUM_SPLITS,
    )
    pdl_trigger(USE_PDL)


def qsa_decode_attention_mxfp4(
    *,
    q_rot: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req_pool_indices: torch.Tensor,
    topk_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    workspace: QSADecodeAttnWorkspace,
    prefix_valid: bool,
) -> torch.Tensor:
    """Split-KV decode attention over packed uint8[slots, HKV, 136] OCP MXFP4 pool."""
    rows, num_q_heads, head_dim = q_rot.shape
    num_kv_heads = k_buffer.shape[1]
    assert head_dim == _HEAD_DIM and k_buffer.shape[2] == PACKED_HEAD_BYTES
    num_splits, block_n, num_warps, kv_stages, _ = _launch_config(rows)
    # Keep tile moderate so register pressure stays low with fused unpack
    block_n = min(block_n, 32)
    kv_stages = min(kv_stages, 2)
    if num_splits > 1 and rows * num_kv_heads * num_splits > workspace.max_parts:
        raise ValueError(
            f"QSA MXFP4 decode workspace too small: rows={rows}, splits={num_splits}"
        )
    q_rot = q_rot.contiguous()
    out_rot = torch.empty_like(q_rot)
    _qsa_decode_attn_mxfp4_kernel[(num_splits, num_kv_heads, rows)](
        q_rot,
        k_buffer,
        v_buffer,
        out_rot,
        seq_lens,
        topk_indices,
        req_to_token,
        row_req_pool_indices,
        workspace.partial_out,
        workspace.partial_lse,
        workspace.arrivals,
        sm_scale * _LOG2E,
        topk_indices.stride(0),
        req_to_token.stride(0),
        NCOLS=topk_indices.shape[1],
        HKV=num_kv_heads,
        GROUP=num_q_heads // num_kv_heads,
        BLOCK_H=_BLOCK_H,
        D=head_dim,
        NUM_SPLITS=num_splits,
        BLOCK_N=block_n,
        PREFIX_VALID=prefix_valid,
        USE_PDL=PDL,
        USE_PTX=not _INTERPRET,
        F32_DOT=_INTERPRET,
        num_warps=num_warps,
        num_stages=3 * kv_stages - 2,
        launch_pdl=PDL,
    )
    return out_rot
