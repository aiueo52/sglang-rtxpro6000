# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Zero-copy strided GDN prefill preprocessing kernels (SM120 / CUDA).

Eliminates:
  - `fused_qkvzba_split_reshape_cat_contiguous` (268 MB GMEM copy per layer @ M=8192)
  - `y.mul_(tok_scale)` on `in_proj_qkvz` (`HAS_SCALE=True` folds per-token scale in registers)
  - Separate `causal_conv1d_fn` + `q/k/v.contiguous()` + 2x `l2norm_fwd`
  - Separate `fused_gdn_gating` (49K 1-warp CTAs) + `torch.exp(g)` + `beta.to(fp32)`

Kill switch: `SGLANG_GDN_PREFILL_ZEROCOPY=0`.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.mamba.causal_conv1d_triton import PAD_SLOT_ID

logger = logging.getLogger(__name__)

_GDN_ZEROCOPY_LOGGED = False
_GDN_RECURRENT_PREFILL_LOGGED = False


_GDN_ZEROCOPY_ENABLED = os.environ.get("SGLANG_GDN_PREFILL_ZEROCOPY", "1").strip().lower() not in (
    "",
    "0",
    "false",
    "off",
    "none",
)
try:
    _GDN_RECURRENT_MAX_M = int(os.environ.get("SGLANG_GDN_RECURRENT_PREFILL_MAX_M", "192"))
except ValueError:
    _GDN_RECURRENT_MAX_M = 192


def gdn_prefill_zerocopy_enabled() -> bool:
    return _GDN_ZEROCOPY_ENABLED


def gdn_recurrent_prefill_max_m() -> int:
    return _GDN_RECURRENT_MAX_M


class StridedGDNPrefillInput:
    """Carrier for strided `in_proj_qkvz` + `in_proj_ba` outputs on zero-copy prefill."""

    __slots__ = ("qkvz", "ba", "qkvz_scale")

    def __init__(
        self,
        qkvz: torch.Tensor,
        ba: torch.Tensor,
        qkvz_scale: Optional[torch.Tensor] = None,
    ) -> None:
        self.qkvz = qkvz
        self.ba = ba
        self.qkvz_scale = qkvz_scale

    @property
    def shape(self):
        return self.qkvz.shape

    @property
    def dtype(self):
        return self.qkvz.dtype

    @property
    def device(self):
        return self.qkvz.device

    def new_empty(self, *size, **kwargs):
        return self.qkvz.new_empty(*size, **kwargs)


@triton.jit
def _gdn_strided_conv1d_split_l2norm_kernel(
    qkvz_ptr,
    scale_ptr,
    w_ptr,
    bias_ptr,
    cs_ptr,
    cache_idx_ptr,
    has_init_ptr,
    cu_seqlens_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    stride_xm,
    stride_wd,
    stride_ww,
    stride_css,
    stride_csd,
    stride_cst,
    Q_DIM: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    CONV_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    PAD_SLOT: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    FUSE_L2NORM: tl.constexpr,
    L2_EPS: tl.constexpr,
):
    idx_seq = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    c_blk = tl.program_id(2).to(tl.int64)

    slot = tl.load(cache_idx_ptr + idx_seq).to(tl.int64)
    if slot == PAD_SLOT:
        return

    seq_start = tl.load(cu_seqlens_ptr + idx_seq).to(tl.int64)
    seq_end = tl.load(cu_seqlens_ptr + idx_seq + 1).to(tl.int64)
    seq_len_i = seq_end - seq_start
    tok0 = chunk_idx * BLOCK_M
    seg_len = tl.minimum(BLOCK_M, seq_len_i - tok0)
    if seg_len <= 0:
        return

    in_dtype = qkvz_ptr.dtype.element_ty
    c0 = c_blk * BLOCK_C
    c_offs = c0 + tl.arange(0, BLOCK_C)
    c_mask = c_offs < CONV_DIM

    w_base = w_ptr + c_offs * stride_wd
    w0 = tl.load(w_base + 0 * stride_ww, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_ww, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_ww, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_ww, mask=c_mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias_v = tl.load(bias_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
    else:
        bias_v = 0.0

    # Load 3-token causal conv history and (in chunk 0 only) update conv_states in place.
    # Because BLOCK_M >= 16 >= 3, chunk_idx > 0 never reads conv_states -> zero data race.
    if chunk_idx == 0:
        cs_base = cs_ptr + slot * stride_css + c_offs * stride_csd
        load_init = tl.load(has_init_ptr + idx_seq).to(tl.int1)
        if load_init:
            col0_d = tl.load(cs_base + 0 * stride_cst, mask=c_mask, other=0.0)
            col1_d = tl.load(cs_base + 1 * stride_cst, mask=c_mask, other=0.0)
            col2_d = tl.load(cs_base + 2 * stride_cst, mask=c_mask, other=0.0)
        else:
            col0_d = tl.zeros((BLOCK_C,), dtype=in_dtype)
            col1_d = tl.zeros((BLOCK_C,), dtype=in_dtype)
            col2_d = tl.zeros((BLOCK_C,), dtype=in_dtype)

        if seq_len_i >= 3:
            t_m3 = seq_end - 3
            t_m2 = seq_end - 2
            t_m1 = seq_end - 1
            ns0 = tl.load(qkvz_ptr + t_m3 * stride_xm + c_offs, mask=c_mask, other=0.0)
            ns1 = tl.load(qkvz_ptr + t_m2 * stride_xm + c_offs, mask=c_mask, other=0.0)
            ns2 = tl.load(qkvz_ptr + t_m1 * stride_xm + c_offs, mask=c_mask, other=0.0)
            if HAS_SCALE:
                sc0 = tl.load(scale_ptr + t_m3).to(in_dtype).to(tl.float32)
                sc1 = tl.load(scale_ptr + t_m2).to(in_dtype).to(tl.float32)
                sc2 = tl.load(scale_ptr + t_m1).to(in_dtype).to(tl.float32)
                ns0 = (ns0.to(tl.float32) * sc0).to(in_dtype)
                ns1 = (ns1.to(tl.float32) * sc1).to(in_dtype)
                ns2 = (ns2.to(tl.float32) * sc2).to(in_dtype)
            tl.store(cs_base + 0 * stride_cst, ns0, mask=c_mask)
            tl.store(cs_base + 1 * stride_cst, ns1, mask=c_mask)
            tl.store(cs_base + 2 * stride_cst, ns2, mask=c_mask)
        elif seq_len_i == 2:
            t_0 = seq_start
            t_1 = seq_start + 1
            ns1 = tl.load(qkvz_ptr + t_0 * stride_xm + c_offs, mask=c_mask, other=0.0)
            ns2 = tl.load(qkvz_ptr + t_1 * stride_xm + c_offs, mask=c_mask, other=0.0)
            if HAS_SCALE:
                sc0 = tl.load(scale_ptr + t_0).to(in_dtype).to(tl.float32)
                sc1 = tl.load(scale_ptr + t_1).to(in_dtype).to(tl.float32)
                ns1 = (ns1.to(tl.float32) * sc0).to(in_dtype)
                ns2 = (ns2.to(tl.float32) * sc1).to(in_dtype)
            tl.store(cs_base + 0 * stride_cst, col2_d, mask=c_mask)
            tl.store(cs_base + 1 * stride_cst, ns1, mask=c_mask)
            tl.store(cs_base + 2 * stride_cst, ns2, mask=c_mask)
        else:
            t_0 = seq_start
            ns2 = tl.load(qkvz_ptr + t_0 * stride_xm + c_offs, mask=c_mask, other=0.0)
            if HAS_SCALE:
                sc0 = tl.load(scale_ptr + t_0).to(in_dtype).to(tl.float32)
                ns2 = (ns2.to(tl.float32) * sc0).to(in_dtype)
            tl.store(cs_base + 0 * stride_cst, col1_d, mask=c_mask)
            tl.store(cs_base + 1 * stride_cst, col2_d, mask=c_mask)
            tl.store(cs_base + 2 * stride_cst, ns2, mask=c_mask)

        col0 = col0_d.to(tl.float32)
        col1 = col1_d.to(tl.float32)
        col2 = col2_d.to(tl.float32)
    else:
        t_m3 = seq_start + tok0 - 3
        t_m2 = seq_start + tok0 - 2
        t_m1 = seq_start + tok0 - 1
        x_m3 = tl.load(qkvz_ptr + t_m3 * stride_xm + c_offs, mask=c_mask, other=0.0)
        x_m2 = tl.load(qkvz_ptr + t_m2 * stride_xm + c_offs, mask=c_mask, other=0.0)
        x_m1 = tl.load(qkvz_ptr + t_m1 * stride_xm + c_offs, mask=c_mask, other=0.0)
        if HAS_SCALE:
            sc0 = tl.load(scale_ptr + t_m3).to(in_dtype).to(tl.float32)
            sc1 = tl.load(scale_ptr + t_m2).to(in_dtype).to(tl.float32)
            sc2 = tl.load(scale_ptr + t_m1).to(in_dtype).to(tl.float32)
            col0 = (x_m3.to(tl.float32) * sc0).to(in_dtype).to(tl.float32)
            col1 = (x_m2.to(tl.float32) * sc1).to(in_dtype).to(tl.float32)
            col2 = (x_m1.to(tl.float32) * sc2).to(in_dtype).to(tl.float32)
        else:
            col0 = x_m3.to(tl.float32)
            col1 = x_m2.to(tl.float32)
            col2 = x_m1.to(tl.float32)

    for i in range(0, seg_len):
        t = seq_start + tok0 + i
        x_raw = tl.load(qkvz_ptr + t * stride_xm + c_offs, mask=c_mask, other=0.0)
        if HAS_SCALE:
            sc = tl.load(scale_ptr + t).to(in_dtype).to(tl.float32)
            col3 = (x_raw.to(tl.float32) * sc).to(in_dtype).to(tl.float32)
        else:
            col3 = x_raw.to(tl.float32)

        acc = bias_v + w0 * col0 + w1 * col1 + w2 * col2 + w3 * col3
        if SILU_ACTIVATION:
            acc = acc * tl.sigmoid(acc)
        y_out = acc.to(in_dtype)

        if c0 < Q_DIM:
            if FUSE_L2NORM:
                yf = y_out.to(tl.float32)
                y_out = (yf / tl.sqrt(tl.sum(yf * yf, axis=0) + L2_EPS)).to(in_dtype)
            tl.store(q_out_ptr + t * Q_DIM + c_offs, y_out, mask=c_mask)
        elif c0 < Q_DIM + K_DIM:
            if FUSE_L2NORM:
                yf = y_out.to(tl.float32)
                y_out = (yf / tl.sqrt(tl.sum(yf * yf, axis=0) + L2_EPS)).to(in_dtype)
            tl.store(k_out_ptr + t * K_DIM + (c_offs - Q_DIM), y_out, mask=c_mask)
        else:
            tl.store(
                v_out_ptr + t * V_DIM + (c_offs - (Q_DIM + K_DIM)),
                y_out,
                mask=c_mask,
            )

        col0 = col1
        col1 = col2
        col2 = col3


def gdn_strided_conv1d_split_l2norm(
    qkvz: torch.Tensor,
    conv_weights: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    conv_states: torch.Tensor,
    has_initial_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    qkvz_scale: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    fuse_l2norm: bool = True,
    seq_lens_cpu: Optional[Sequence[int]] = None,
    l2_eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused strided-input conv1d + optional deferred scale + split + Q/K L2-norm.

    Returns contiguous `(q, k, v)` shaped `[1, seq_len, H, D]` (matching GDN extend API).
    """
    global _GDN_ZEROCOPY_LOGGED
    seq_len = qkvz.shape[0]
    q_dim = num_q_heads * head_k_dim
    k_dim = num_k_heads * head_k_dim
    v_dim = num_v_heads * head_v_dim
    conv_dim = q_dim + k_dim + v_dim
    assert head_k_dim == 128 and head_v_dim == 128 and conv_weights.shape[-1] == 4

    q_out = torch.empty((seq_len, num_q_heads, head_k_dim), dtype=qkvz.dtype, device=qkvz.device)
    k_out = torch.empty((seq_len, num_k_heads, head_k_dim), dtype=qkvz.dtype, device=qkvz.device)
    v_out = torch.empty((seq_len, num_v_heads, head_v_dim), dtype=qkvz.dtype, device=qkvz.device)

    if seq_len == 0:
        return q_out.unsqueeze(0), k_out.unsqueeze(0), v_out.unsqueeze(0)

    if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
        num_seqs = len(seq_lens_cpu)
        max_seq_len = max(int(s) for s in seq_lens_cpu)
    else:
        num_seqs = int(query_start_loc.shape[0]) - 1
        max_seq_len = seq_len

    block_m = 16 if max_seq_len <= 128 else 64
    block_c = 128
    grid = (num_seqs, triton.cdiv(max_seq_len, block_m), triton.cdiv(conv_dim, block_c))

    has_scale = qkvz_scale is not None
    scale_arg = qkvz_scale.contiguous() if has_scale else conv_weights
    has_bias = conv_bias is not None
    bias_arg = conv_bias.contiguous() if has_bias else conv_weights

    if not _GDN_ZEROCOPY_LOGGED:
        _GDN_ZEROCOPY_LOGGED = True
        logger.info(
            "[hb-v4-prefill] GDN_ZEROCOPY active: seq=%d num_seqs=%d max_seq=%d "
            "block_m=%d has_scale=%s fuse_l2=%s",
            seq_len, num_seqs, max_seq_len, block_m, has_scale, fuse_l2norm,
        )

    _gdn_strided_conv1d_split_l2norm_kernel[grid](
        qkvz,
        scale_arg,
        conv_weights,
        bias_arg,
        conv_states,
        cache_indices,
        has_initial_states,
        query_start_loc,
        q_out,
        k_out,
        v_out,
        qkvz.stride(0),
        conv_weights.stride(0),
        conv_weights.stride(1),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        Q_DIM=q_dim,
        K_DIM=k_dim,
        V_DIM=v_dim,
        CONV_DIM=conv_dim,
        BLOCK_M=block_m,
        BLOCK_C=block_c,
        PAD_SLOT=PAD_SLOT_ID,
        HAS_SCALE=has_scale,
        HAS_BIAS=has_bias,
        SILU_ACTIVATION=activation in ("silu", "swish"),
        FUSE_L2NORM=fuse_l2norm,
        L2_EPS=l2_eps,
        num_warps=4,
    )
    return q_out.unsqueeze(0), k_out.unsqueeze(0), v_out.unsqueeze(0)


@triton.jit(do_not_specialize=["seq_len"])
def _gdn_gating_alpha_beta_kernel(
    alpha_ptr,
    beta_ptr,
    a_log_ptr,
    ba_ptr,
    dt_bias_ptr,
    seq_len,
    stride_ba,
    NUM_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLK_H: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESH: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    h = tl.arange(0, BLK_H)
    m_mask = m < seq_len
    h_mask = h < NUM_HEADS
    mask = m_mask[:, None] & h_mask[None, :]

    a_log = tl.load(a_log_ptr + h, mask=h_mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + h, mask=h_mask, other=0.0).to(tl.float32)
    neg_exp_a = -tl.exp(a_log)

    b_val = tl.load(
        ba_ptr + m[:, None] * stride_ba + h[None, :], mask=mask, other=0.0
    )
    a_val = tl.load(
        ba_ptr + m[:, None] * stride_ba + (NUM_HEADS + h[None, :]), mask=mask, other=0.0
    )

    x = a_val.to(tl.float32) + dt_bias[None, :]
    bx = SOFTPLUS_BETA * x
    softplus_x = tl.where(
        bx <= SOFTPLUS_THRESH, (1.0 / SOFTPLUS_BETA) * tl.log(1.0 + tl.exp(bx)), x
    )
    g = neg_exp_a[None, :] * softplus_x
    alpha = tl.exp(g)
    # Match fused_gdn_gating.py:41 rounding of beta through b.dtype -> fp32
    beta_out = tl.sigmoid(b_val.to(tl.float32)).to(ba_ptr.dtype.element_ty).to(tl.float32)

    out_off = m[:, None] * NUM_HEADS + h[None, :]
    tl.store(alpha_ptr + out_off, alpha, mask=mask)
    tl.store(beta_ptr + out_off, beta_out, mask=mask)


def gdn_gating_alpha_beta_from_ba(
    A_log: torch.Tensor,
    ba: torch.Tensor,
    dt_bias: torch.Tensor,
    num_v_heads: int,
    beta: float = 1.0,
    threshold: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused strided `ba` -> fp32 `(alpha, beta)` ready for FlashInfer GDN prefill.

    `ba` has shape `[seq_len, 2 * num_v_heads]` with `b = ba[:, :HV]`, `a = ba[:, HV:]`.
    Returns `(alpha, beta)` shaped `[1, seq_len, num_v_heads]` in float32.
    """
    seq_len = ba.shape[0]
    alpha = torch.empty((1, seq_len, num_v_heads), dtype=torch.float32, device=ba.device)
    beta_out = torch.empty((1, seq_len, num_v_heads), dtype=torch.float32, device=ba.device)
    if seq_len == 0:
        return alpha, beta_out
    block_m = 16 if seq_len <= 128 else 64
    blk_h = triton.next_power_of_2(num_v_heads)
    grid = (triton.cdiv(seq_len, block_m),)
    _gdn_gating_alpha_beta_kernel[grid](
        alpha,
        beta_out,
        A_log,
        ba,
        dt_bias,
        seq_len,
        ba.stride(0),
        NUM_HEADS=num_v_heads,
        BLOCK_M=block_m,
        BLK_H=blk_h,
        SOFTPLUS_BETA=beta,
        SOFTPLUS_THRESH=threshold,
        num_warps=4,
    )
    return alpha, beta_out


@triton.jit
def _gdn_small_m_recurrent_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    ba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    ssm_ptr,
    cache_idx_ptr,
    has_init_ptr,
    cu_seqlens_ptr,
    o_ptr,
    track_dst_ptr,
    track_step_ptr,
    scale,
    stride_ba,
    stride_ss0,
    stride_ssh,
    stride_ssv,
    stride_ssk,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    SOFTPLUS_THRESH: tl.constexpr,
    HAS_DIRECT_TRACK: tl.constexpr,
):
    """Single-kernel small-M GDN prefill: fuses ba gating + recurrent update + strided pool I/O + direct radix track."""
    i_v = tl.program_id(0).to(tl.int64)
    i_nh = tl.program_id(1).to(tl.int64)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    slot = tl.load(cache_idx_ptr + i_n).to(tl.int64)
    if slot < 0:
        return

    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    seq_len_i = eos - bos
    if seq_len_i <= 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    a_log = tl.load(a_log_ptr + i_hv).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + i_hv).to(tl.float32)
    neg_exp_a_log2 = -tl.exp(a_log) * 1.4426950408889634

    vh_off = i_hv * stride_ssh + o_v[:, None] * stride_ssv + o_k[None, :] * stride_ssk
    state_ptrs = ssm_ptr + slot * stride_ss0 + vh_off
    load_init = tl.load(has_init_ptr + i_n).to(tl.int1)
    if load_init:
        b_h = tl.load(state_ptrs).to(tl.float32)
    else:
        b_h = tl.zeros([BV, BK], dtype=tl.float32)

    if HAS_DIRECT_TRACK:
        t_dst = tl.load(track_dst_ptr + i_n).to(tl.int64)
        t_step = tl.load(track_step_ptr + i_n).to(tl.int64)
    else:
        t_dst = tl.full((), -1, dtype=tl.int64)
        t_step = tl.full((), 0, dtype=tl.int64)

    p_q = q_ptr + (bos * H + i_h) * K + o_k
    p_k = k_ptr + (bos * H + i_h) * K + o_k
    p_v = v_ptr + (bos * HV + i_hv) * V + o_v
    p_o = o_ptr + (bos * HV + i_hv) * V + o_v
    p_b = ba_ptr + bos * stride_ba + i_hv
    p_a = ba_ptr + bos * stride_ba + HV + i_hv

    ba_dtype = ba_ptr.dtype.element_ty
    o_dtype = o_ptr.dtype.element_ty
    ssm_dtype = ssm_ptr.dtype.element_ty

    for step_idx in range(0, seq_len_i):
        b_q = tl.load(p_q).to(tl.float32) * scale
        b_k = tl.load(p_k).to(tl.float32)
        b_v = tl.load(p_v).to(tl.float32)

        a_val = tl.load(p_a).to(tl.float32) + dt_bias
        bx = SOFTPLUS_BETA * a_val
        softplus_x = tl.where(
            bx <= SOFTPLUS_THRESH,
            (1.0 / SOFTPLUS_BETA) * tl.log(1.0 + tl.math.exp2(bx * 1.4426950408889634)),
            a_val,
        )
        alpha = tl.math.exp2(neg_exp_a_log2 * softplus_x)
        b_val = tl.load(p_b).to(tl.float32)
        beta = tl.sigmoid(b_val).to(ba_dtype).to(tl.float32)

        b_h *= alpha
        b_v -= tl.sum(b_h * b_k[None, :], axis=1)
        b_v *= beta
        b_h += b_v[:, None] * b_k[None, :]
        b_o = tl.sum(b_h * b_q[None, :], axis=1)
        tl.store(p_o, b_o.to(o_dtype))

        if HAS_DIRECT_TRACK:
            if t_dst >= 0 and (step_idx + 1) == t_step:
                tl.store(ssm_ptr + t_dst * stride_ss0 + vh_off, b_h.to(ssm_dtype))

        p_q += H * K
        p_k += H * K
        p_v += HV * V
        p_o += HV * V
        p_b += stride_ba
        p_a += stride_ba

    tl.store(state_ptrs, b_h.to(ssm_dtype))


def gdn_small_m_recurrent_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ba: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: Optional[float] = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    track_dst_per_seq: Optional[torch.Tensor] = None,
    track_step_per_seq: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused small-M GDN prefill directly on (possibly strided) ssm_states pool.

    Expects contiguous pre-L2-normed `q [1, T, H, 128]`, `k [1, T, H, 128]`, `v [1, T, HV, 128]`.
    When `track_dst_per_seq` and `track_step_per_seq` are provided, writes the radix-tracked
    checkpoint (aligned or unaligned) directly into `ssm_states[dst]` inside the same kernel.
    Returns `core_attn_out [1, T, HV, 128]` and updates `ssm_states` in place.
    """
    global _GDN_RECURRENT_PREFILL_LOGGED
    _, seq_len, num_q_heads, head_k_dim = q.shape
    num_v_heads, head_v_dim = v.shape[2], v.shape[3]
    assert head_k_dim == 128 and head_v_dim == 128
    assert num_v_heads % num_q_heads == 0

    out = torch.empty((1, seq_len, num_v_heads, head_v_dim), dtype=v.dtype, device=v.device)
    if seq_len == 0:
        return out

    num_seqs = int(cu_seqlens.shape[0]) - 1
    sc = float(scale) if (scale is not None and scale != 0.0) else (head_k_dim ** -0.5)
    # SM120 tuned winner: BV=32, nw=8, ns=2 (1.85ms @ M=64, 2.67ms @ M=96, 3.54ms @ M=128 / 36 layers).
    bv = 32
    has_direct_track = track_dst_per_seq is not None and track_step_per_seq is not None
    tdst_arg = track_dst_per_seq if has_direct_track else cache_indices
    tstep_arg = track_step_per_seq if has_direct_track else cache_indices
    grid = (head_v_dim // bv, num_seqs * num_v_heads)
    if not _GDN_RECURRENT_PREFILL_LOGGED:
        _GDN_RECURRENT_PREFILL_LOGGED = True
        logger.info(
            "[hb-v4-prefill] GDN_SMALL_M_RECURRENT active: seq=%d num_seqs=%d H=%d HV=%d max_m=%d direct_track=%s",
            seq_len, num_seqs, num_q_heads, num_v_heads, _GDN_RECURRENT_MAX_M, has_direct_track,
        )
    _gdn_small_m_recurrent_kernel[grid](
        q,
        k,
        v,
        ba,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        has_initial_states,
        cu_seqlens,
        out,
        tdst_arg,
        tstep_arg,
        sc,
        ba.stride(0),
        ssm_states.stride(0),
        ssm_states.stride(1),
        ssm_states.stride(2),
        ssm_states.stride(3),
        H=num_q_heads,
        HV=num_v_heads,
        K=head_k_dim,
        V=head_v_dim,
        BK=head_k_dim,
        BV=bv,
        SOFTPLUS_BETA=softplus_beta,
        SOFTPLUS_THRESH=softplus_threshold,
        HAS_DIRECT_TRACK=has_direct_track,
        num_warps=8,
        num_stages=2,
    )
    return out
