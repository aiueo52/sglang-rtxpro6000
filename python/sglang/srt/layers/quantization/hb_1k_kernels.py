# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Blackwell SM120 fused kernels for hb-1k-kernel.

Contains:
  1. `draft_recur_fused_head_m1`: 1-kernel M=1 draft recurrent lm_head fusing
     32K NVFP4 prefix + 256 FP8 FIFO + inline context masking + direct fp32 output
     + per-CTA max/sum/best-key partials (for `_draft_finalize_fused_m1_kernel`).
  2. `mtp_fc_hidden_fused`: 1-kernel MTP entry fusing `fc_embed_table` gather +
     quantized `fc_hidden` GEMV (`nvfp4_diag` or `fp8`) + residual add.
  3. `w4a16_nvfp4_gemv_sigmoid_gated`: 1-kernel unrotated QSA `o_proj` fusing
     `attn * sigmoid(gate)` inside the BLOCK_K=256 NVFP4 PTX GEMV A-load.
  4. Per-channel MSE-opt NVFP4 HC packers + Blackwell PTX NVFP4 / permuted FP8
     HC K1 (`_hc_down_*`) and K2 (`_hc_up_*`) kernels + arbitrary-K dequant helper.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.sparse_rs import _logit_keys
from sglang.kernels.triton_pdl import PDL, pdl_trigger, pdl_wait
from sglang.srt.layers.quantization.rht_4bit_gemv import (
    ALPHAS_NV4_MSE,
    _e2m1_encode_nibbles,
)
from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import (
    _FP4_BLK,
    _FP4_TRICK,
    E2M1_MAX,
    E4M3_MAX,
    NVFP4_GEMV_PTX,
    _load_block_scales,
    _unpack_dequant,
    _unpack_dequant_ptx,
)
from sglang.srt.layers.quantization.w8a16_gemv import _m_pad, _workspace

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Draft Recurrent Head 4-in-1 Fused Kernel (M=1)
# ---------------------------------------------------------------------------


@triton.jit
def _draft_recur_fused_head_m1_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    g_ptr,
    tail_w_ptr,
    tail_s_ptr,
    resident_ptr,
    prefix_mask_ptr,
    logits_out_ptr,
    pkeys_out_ptr,
    pmax_out_ptr,
    psum_out_ptr,
    K,
    stride_qn,
    stride_sn,
    stride_twn,
    PREFIX_N: tl.constexpr,
    CAP_N: tl.constexpr,
    FULL_VOCAB: tl.constexpr,
    HAS_PREFIX_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PTX: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Single-launch M=1 NVFP4 prefix + FP8 FIFO + mask + fp32 logits + per-CTA partials."""
    pid = tl.program_id(0)
    PREFIX_CTAS: tl.constexpr = PREFIX_N // BLOCK_N
    BLOCK_KB: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // _FP4_BLK

    offs_bn = tl.arange(0, BLOCK_N)
    offs_kb = tl.arange(0, BLOCK_KB)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    if pid < PREFIX_CTAS:
        offs_n = pid * BLOCK_N + offs_bn
        n_mask = offs_n < PREFIX_N
        pdl_wait(USE_PDL)
        gs = tl.load(g_ptr)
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
            sc = _load_block_scales(
                s_ptr, offs_n, k0 // _FP4_BLK, n_mask, BLOCK_N, BLOCK_K, stride_sn, NB, False
            )
            w = w * sc
            xv = tl.load(x_ptr + (k0 + offs_k)).to(tl.float32)
            acc += tl.sum(w.to(tl.float32) * xv[None, :], axis=1)
        acc = acc * (gs if USE_PTX else gs * _FP4_TRICK)
        # Match baseline bf16 GEMV store followed by fp32 cast bit-for-bit
        vals = acc.to(tl.bfloat16).to(tl.float32)
        indices = offs_n
        v_mask = n_mask
    else:
        slot = (pid - PREFIX_CTAS) * BLOCK_N + offs_bn
        s_mask = slot < CAP_N
        pdl_wait(USE_PDL)
        ts = tl.load(tail_s_ptr + slot, mask=s_mask, other=0.0)
        for k0 in range(0, K, BLOCK_K):
            w8 = tl.load(
                tail_w_ptr + slot[:, None] * stride_twn + (k0 + offs_k)[None, :],
                mask=s_mask[:, None],
                other=0.0,
            )
            xv = tl.load(x_ptr + (k0 + offs_k)).to(tl.float32)
            acc += tl.sum(w8.to(tl.float32) * xv[None, :], axis=1)
        vals = (acc * ts).to(tl.bfloat16).to(tl.float32)
        # Inline context vocabulary masking (matches _mask_context_logits_kernel)
        tok = tl.load(resident_ptr + slot, mask=s_mask, other=-1)
        invalid = tok < 0
        if HAS_PREFIX_MASK:
            dup = tl.load(
                prefix_mask_ptr + tl.maximum(tok, 0),
                mask=s_mask & (tok >= 0) & (tok < FULL_VOCAB),
                other=False,
            )
            invalid = invalid | dup
        vals = tl.where(invalid, -float("inf"), vals)
        indices = PREFIX_N + slot
        v_mask = s_mask

    tl.store(logits_out_ptr + indices, vals, mask=v_mask)

    # Per-CTA softmax max/sum + best key (exact match to _draft_partial_topk_kernel)
    vals_m = tl.where(v_mask, vals, -float("inf"))
    cvals = tl.where(vals_m == vals_m, vals_m, -1e30)
    cmax = tl.max(cvals, axis=0)
    sum_max = tl.where(cmax == -float("inf"), 0.0, cmax)
    csum = tl.sum(tl.exp(cvals - sum_max), axis=0)
    tl.store(pmax_out_ptr + pid, cmax)
    tl.store(psum_out_ptr + pid, csum)

    keys = _logit_keys(vals=vals_m, indices=indices.to(tl.int64))
    keys = tl.where(v_mask, keys, -9223372036854775807 - 1)
    tl.store(pkeys_out_ptr + pid, tl.max(keys, axis=0))
    pdl_trigger(USE_PDL)


def draft_recur_fused_head_m1(
    x: torch.Tensor,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gscale: torch.Tensor,
    tail_w_t: torch.Tensor,
    tail_scale: torch.Tensor,
    resident_tokens: torch.Tensor,
    prefix_mask: Optional[torch.Tensor],
    full_vocab: int,
    logits_out: torch.Tensor,
    pkeys_out: torch.Tensor,
    pmax_out: torch.Tensor,
    psum_out: torch.Tensor,
    *,
    block_n: int = 32,
    block_k: int = 256,
    num_warps: int = 4,
    num_stages: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 1-kernel M=1 recurrent draft head + context FIFO + mask + partials."""
    prefix_n = wq.shape[0]
    cap_n = tail_w_t.shape[0]
    k = x.shape[1]
    assert x.shape[0] == 1 and prefix_n % block_n == 0 and cap_n % block_n == 0
    if (
        k == 2560
        and block_n in (32, 64, 128)
        and wq.is_contiguous()
        and bs.is_contiguous()
        and tail_w_t.is_contiguous()
    ):
        from sglang.srt.speculative.sm120_draft_fast import (
            SM120_DRAFT_HEAD,
            SM120_DRAFT_PDL,
            load_sm120_draft_fast,
        )

        if SM120_DRAFT_HEAD:
            ext = load_sm120_draft_fast()
            if ext is not None:
                ext.run_draft_head_4in1_m1(
                    x,
                    wq,
                    bs,
                    gscale.reshape(-1),
                    tail_w_t,
                    tail_scale.reshape(-1),
                    resident_tokens,
                    prefix_mask,
                    full_vocab,
                    logits_out,
                    pkeys_out,
                    pmax_out,
                    psum_out,
                    block_n,
                    SM120_DRAFT_PDL and bool(PDL),
                )
                return logits_out, pkeys_out, pmax_out, psum_out
    total_ctas = (prefix_n + cap_n) // block_n
    has_pmask = prefix_mask is not None
    pmask_arg = prefix_mask if has_pmask else resident_tokens
    _draft_recur_fused_head_m1_kernel[(total_ctas,)](
        x,
        wq,
        bs.view(torch.float8_e4m3fn),
        gscale.reshape(-1),
        tail_w_t,
        tail_scale.reshape(-1),
        resident_tokens,
        pmask_arg,
        logits_out,
        pkeys_out,
        pmax_out,
        psum_out,
        k,
        wq.stride(0),
        bs.stride(0),
        tail_w_t.stride(0),
        PREFIX_N=prefix_n,
        CAP_N=cap_n,
        FULL_VOCAB=full_vocab,
        HAS_PREFIX_MASK=has_pmask,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        USE_PTX=NVFP4_GEMV_PTX,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return logits_out, pkeys_out, pmax_out, psum_out


# ---------------------------------------------------------------------------
# 2. Per-Channel MSE-Optimal NVFP4 Packer & Arbitrary-K Dequant Helper
# ---------------------------------------------------------------------------


@torch.no_grad()
def quantize_nvfp4_mse_per_channel(
    w: torch.Tensor,
    alphas: Tuple[float, ...] = ALPHAS_NV4_MSE,
    chunk_rows: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [N, K] weight to per-channel-gscale MSE-opt NVFP4 (wq, bs, gscale[N])."""
    n, k = w.shape
    assert k % 16 == 0, f"K={k} must be divisible by 16"
    dev = w.device
    wq = torch.empty((n, k // 2), dtype=torch.uint8, device=dev)
    bs = torch.empty((n, k // 16), dtype=torch.uint8, device=dev)
    gscale = torch.empty((n,), dtype=torch.float32, device=dev)

    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        wc = w[r0:r1].to(torch.float32)
        rmax = wc.abs().amax(dim=1).clamp(min=1e-12)
        gs = rmax / (E4M3_MAX * E2M1_MAX)
        gscale[r0:r1] = gs
        inv_g = (1.0 / gs)[:, None, None]
        gs_3d = gs[:, None, None]

        blk = wc.reshape(r1 - r0, k // 16, 16)
        bmax = blk.abs().amax(dim=-1, keepdim=True)

        best_nib = None
        best_bs_u8 = None
        best_err = None
        for a in alphas:
            bs_e4 = (a * bmax / E2M1_MAX * inv_g).clamp(min=0.0, max=E4M3_MAX).to(torch.float8_e4m3fn)
            bs_f32 = bs_e4.to(torch.float32) * gs_3d
            safe = torch.where(bs_f32 == 0, torch.ones_like(bs_f32), bs_f32)
            nib, qval = _e2m1_encode_nibbles(blk / safe)
            nib = torch.where(bs_f32 == 0, torch.zeros_like(nib), nib)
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
                best_bs_u8 = torch.where(
                    better.squeeze(-1), bs_e4.view(torch.uint8).squeeze(-1), best_bs_u8
                )
                best_err = torch.where(better, err, best_err)

        nib_flat = best_nib.reshape(r1 - r0, k)
        wq[r0:r1] = nib_flat[:, 0::2] | (nib_flat[:, 1::2] << 4)
        bs[r0:r1] = best_bs_u8

    return wq.contiguous(), bs.contiguous(), gscale.contiguous()


@triton.jit
def _dequant_nvfp4_bf16_anyk_kernel(
    q_ptr,
    s_ptr,
    g_ptr,
    out_ptr,
    N,
    K,
    stride_qn,
    stride_sn,
    stride_on,
    PER_CHANNEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_PTX: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    BLOCK_KB: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // _FP4_BLK
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k0 = pid_k * BLOCK_K
    n_mask = offs_n < N
    qb = tl.load(
        q_ptr + offs_n[:, None] * stride_qn + (k0 // 2 + tl.arange(0, BLOCK_KB))[None, :],
        mask=n_mask[:, None],
        other=0,
    )
    if USE_PTX:
        w = _unpack_dequant_ptx(qb, BLOCK_N, BLOCK_KB)
    else:
        w = _unpack_dequant(qb, BLOCK_N, BLOCK_KB)
    s = tl.load(
        s_ptr + offs_n[:, None] * stride_sn + (k0 // _FP4_BLK + tl.arange(0, NB))[None, :],
        mask=n_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    s = tl.reshape(tl.broadcast_to(s[:, :, None], (BLOCK_N, NB, _FP4_BLK)), (BLOCK_N, BLOCK_K))
    wf = (w * s).to(tl.float32)
    if PER_CHANNEL:
        g = tl.load(g_ptr + offs_n, mask=n_mask, other=0.0)[:, None]
    else:
        g = tl.load(g_ptr)
    if not USE_PTX:
        g = g * _FP4_TRICK
    tl.store(
        out_ptr + offs_n[:, None] * stride_on + (k0 + tl.arange(0, BLOCK_K))[None, :],
        (wf * g).to(tl.bfloat16),
        mask=n_mask[:, None],
    )


def dequantize_nvfp4_bf16_anyk(
    wq: torch.Tensor, bs: torch.Tensor, gscale: torch.Tensor
) -> torch.Tensor:
    """Fast Triton NVFP4 -> bf16 dequant supporting any K % 64 == 0 (e.g. K=320, 10240)."""
    N, KH = wq.shape
    K = KH * 2
    assert K % 64 == 0, f"K={K} must be a multiple of 64"
    out = torch.empty((N, K), dtype=torch.bfloat16, device=wq.device)
    g = gscale.reshape(-1).contiguous().float()
    block_k = 256 if (K % 256 == 0) else 64
    block_n = 32
    _dequant_nvfp4_bf16_anyk_kernel[(triton.cdiv(N, block_n), K // block_k)](
        wq,
        bs.view(torch.float8_e4m3fn),
        g,
        out,
        N,
        K,
        wq.stride(0),
        bs.stride(0),
        out.stride(0),
        PER_CHANNEL=g.numel() > 1,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        USE_PTX=NVFP4_GEMV_PTX,
        num_warps=4,
        num_stages=2,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Fused MTP Entry: fc_embed_table gather + quantized fc_hidden + residual add
# ---------------------------------------------------------------------------


@torch.no_grad()
def quantize_fc_hidden_diag_nvfp4(
    w: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract exact diagonal (82.6% energy) + per-channel MSE-opt NVFP4 off-diagonal."""
    assert w.dim() == 2 and w.shape[0] == w.shape[1]
    wf = w.float()
    diag = torch.diagonal(wf).contiguous()
    w_off = wf - torch.diag(diag)
    wq, bs, gs = quantize_nvfp4_mse_per_channel(w_off, alphas=ALPHAS_NV4_MSE)
    return wq, bs, gs, diag


@torch.no_grad()
def quantize_fc_hidden_fp8(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row FP8 E4M3 quantization of fc_hidden (relRMSE=0.0110)."""
    wf = w.float()
    amax = wf.abs().amax(dim=1).clamp(min=1e-12)
    scale = (amax / 448.0).contiguous()
    q = (wf / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, scale


@triton.jit
def _mtp_fc_hidden_fused_nvfp4_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    g_ptr,
    diag_ptr,
    ids_ptr,
    table_ptr,
    y_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_qn,
    stride_sn,
    stride_tm,
    stride_ym,
    HC: tl.constexpr,
    HAS_DIAG: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    M_PAD: tl.constexpr,
    SPLITS: tl.constexpr,
    USE_PTX: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Fused (x @ W_off_nvfp4^T + x * diag).bf16 + table[ids[m // HC]] for M <= 16."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    BLOCK_KB: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // _FP4_BLK

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M_PAD)
    offs_kb = tl.arange(0, BLOCK_KB)
    offs_k = tl.arange(0, BLOCK_K)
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
            w = _unpack_dequant(qb, BLOCK_N, BLOCK_KB)
        sc = _load_block_scales(
            s_ptr, offs_n, k0 // _FP4_BLK, n_mask, BLOCK_N, BLOCK_K, stride_sn, NB, False
        )
        w = w * sc
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + (k0 + offs_k)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        acc += tl.dot(x, tl.trans(w), out_dtype=tl.float32)

    if SPLITS == 1:
        tot = acc
        do_epilogue = True
    else:
        slot = offs_m[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        base = ws_ptr + (pid_n * SPLITS) * (M_PAD * BLOCK_N)
        tl.store(base + pid_k * (M_PAD * BLOCK_N) + slot, acc, cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        do_epilogue = done == SPLITS - 1
        tot = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
        if do_epilogue:
            for s_i in tl.static_range(SPLITS):
                tot += tl.load(base + s_i * (M_PAD * BLOCK_N) + slot, cache_modifier=".cg")
            tl.store(cnt_ptr + pid_n, 0, cache_modifier=".cg")

    if do_epilogue:
        gs = tl.load(g_ptr + offs_n, mask=n_mask, other=0.0)
        tot = tot * (gs if USE_PTX else gs * _FP4_TRICK)[None, :]
        if HAS_DIAG:
            d = tl.load(diag_ptr + offs_n, mask=n_mask, other=0.0)
            xd = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :],
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            tot = tot + xd * d[None, :]
        tok_ids = tl.load(ids_ptr + (offs_m // HC), mask=m_mask, other=0).to(tl.int64)
        emb = tl.load(
            table_ptr + tok_ids[:, None] * stride_tm + offs_n[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        out = (tot.to(tl.bfloat16) + emb).to(tl.bfloat16)
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            out,
            mask=m_mask[:, None] & n_mask[None, :],
        )
    pdl_trigger(USE_PDL)


@triton.jit
def _mtp_fc_hidden_fused_fp8_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    ids_ptr,
    table_ptr,
    y_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_tm,
    stride_ym,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    M_PAD: tl.constexpr,
    SPLITS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Fused (x @ W_fp8^T).bf16 + table[ids[m // HC]] for M <= 16."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M_PAD)
    offs_k = tl.arange(0, BLOCK_K)
    n_mask = offs_n < N
    m_mask = offs_m < M

    pdl_wait(USE_PDL)
    acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
    for k0 in range(pid_k * BLOCK_K, K, SPLITS * BLOCK_K):
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + (k0 + offs_k)[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        acc += tl.dot(x, tl.trans(w.to(tl.bfloat16)), out_dtype=tl.float32)

    if SPLITS == 1:
        tot = acc
        do_epilogue = True
    else:
        slot = offs_m[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        base = ws_ptr + (pid_n * SPLITS) * (M_PAD * BLOCK_N)
        tl.store(base + pid_k * (M_PAD * BLOCK_N) + slot, acc, cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        do_epilogue = done == SPLITS - 1
        tot = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
        if do_epilogue:
            for s_i in tl.static_range(SPLITS):
                tot += tl.load(base + s_i * (M_PAD * BLOCK_N) + slot, cache_modifier=".cg")
            tl.store(cnt_ptr + pid_n, 0, cache_modifier=".cg")

    if do_epilogue:
        sc = tl.load(s_ptr + offs_n, mask=n_mask, other=0.0)
        tot = tot * sc[None, :]
        tok_ids = tl.load(ids_ptr + (offs_m // HC), mask=m_mask, other=0).to(tl.int64)
        emb = tl.load(
            table_ptr + tok_ids[:, None] * stride_tm + offs_n[None, :],
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        out = (tot.to(tl.bfloat16) + emb).to(tl.bfloat16)
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            out,
            mask=m_mask[:, None] & n_mask[None, :],
        )
    pdl_trigger(USE_PDL)


def mtp_fc_hidden_fused(
    x_rows: torch.Tensor,
    input_ids_1d: torch.Tensor,
    fc_embed_table: torch.Tensor,
    hc_count: int,
    quant_blob: tuple,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run fused MTP entry (fc_embed_table gather + quantized fc_hidden + add)."""
    m, k = x_rows.shape
    mode = quant_blob[0]
    n = k
    assert m <= 16 and k % 256 == 0
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_rows.device)
    m_pad = _m_pad(m, True)
    ws, cnt = _workspace(x_rows.device)

    if mode == "nvfp4_diag":
        _, wq, bs, gs, diag = quant_blob
        block_n, block_k, splits, warps, stages = 32, 256, 2, 4, 3
        _mtp_fc_hidden_fused_nvfp4_kernel[(triton.cdiv(n, block_n), splits)](
            x_rows,
            wq,
            bs.view(torch.float8_e4m3fn),
            gs,
            diag,
            input_ids_1d,
            fc_embed_table,
            out,
            ws,
            cnt,
            m,
            n,
            k,
            x_rows.stride(0),
            wq.stride(0),
            bs.stride(0),
            fc_embed_table.stride(0),
            out.stride(0),
            HC=hc_count,
            HAS_DIAG=True,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            M_PAD=m_pad,
            SPLITS=splits,
            USE_PTX=NVFP4_GEMV_PTX,
            USE_PDL=PDL,
            launch_pdl=PDL,
            num_warps=warps,
            num_stages=stages,
        )
    elif mode == "fp8":
        _, w_fp8, s_fp8 = quant_blob
        block_n, block_k, splits, warps, stages = 32, 256, 2, 4, 3
        _mtp_fc_hidden_fused_fp8_kernel[(triton.cdiv(n, block_n), splits)](
            x_rows,
            w_fp8,
            s_fp8,
            input_ids_1d,
            fc_embed_table,
            out,
            ws,
            cnt,
            m,
            n,
            k,
            x_rows.stride(0),
            w_fp8.stride(0),
            fc_embed_table.stride(0),
            out.stride(0),
            HC=hc_count,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            M_PAD=m_pad,
            SPLITS=splits,
            USE_PDL=PDL,
            launch_pdl=PDL,
            num_warps=warps,
            num_stages=stages,
        )
    else:
        raise ValueError(f"Unsupported HB_1K_MTP_FC_MODE: {mode}")
    return out


# ---------------------------------------------------------------------------
# 4. Fused Sigmoid-Gated Unrotated NVFP4 GEMV (Draft QSA o_proj, head_dim=256)
# ---------------------------------------------------------------------------


@triton.jit
def _w4a16_nvfp4_gemv_sigmoid_gated_kernel(
    attn_ptr,
    gate_ptr,
    q_ptr,
    s_ptr,
    g_ptr,
    y_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    N,
    K,
    stride_am,
    stride_gm,
    stride_gh,
    stride_qn,
    stride_sn,
    stride_ym,
    PER_CHANNEL: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    M_PAD: tl.constexpr,
    SPLITS: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PTX: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Fused (attn * sigmoid(gate)).bf16 @ W_nvfp4^T where BLOCK_K is 256 (1 head) or 512 (2 heads)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    BLOCK_KB: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // _FP4_BLK
    HEADS_PER_BK: tl.constexpr = BLOCK_K // 256

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M_PAD)
    offs_k = tl.arange(0, BLOCK_K)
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
            w = _unpack_dequant(qb, BLOCK_N, BLOCK_KB)
        sc = _load_block_scales(
            s_ptr, offs_n, k0 // _FP4_BLK, n_mask, BLOCK_N, BLOCK_K, stride_sn, NB, False
        )
        w = w * sc

        head = k0 // 256
        if USE_DOT:
            a = tl.load(
                attn_ptr + offs_m[:, None] * stride_am + (k0 + offs_k)[None, :],
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            gv = tl.load(
                gate_ptr + offs_m[:, None] * stride_gm + head * stride_gh + offs_k[None, :],
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            x = (a * tl.sigmoid(gv)).to(tl.bfloat16)
            acc += tl.dot(x, tl.trans(w), out_dtype=tl.float32)
        else:
            a = tl.load(attn_ptr + (k0 + offs_k)).to(tl.float32)
            if HEADS_PER_BK == 1:
                gv = tl.load(gate_ptr + head * stride_gh + offs_k).to(tl.float32)
            else:
                g2 = tl.load(
                    gate_ptr
                    + (head + tl.arange(0, HEADS_PER_BK)[:, None]) * stride_gh
                    + tl.arange(0, 256)[None, :]
                ).to(tl.float32)
                gv = tl.reshape(g2, (BLOCK_K,))
            xv = (a * tl.sigmoid(gv)).to(tl.bfloat16).to(tl.float32)
            acc += tl.sum(w.to(tl.float32) * xv[None, :], axis=1)[None, :]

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


def w4a16_nvfp4_gemv_sigmoid_gated(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    wq: torch.Tensor,
    bs: torch.Tensor,
    gscale: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    cfg: Optional[Tuple[int, int, int, bool, int, int]] = None,
) -> torch.Tensor:
    """Fused (attn * sigmoid(gate)) + Blackwell PTX NVFP4 GEMV (head_dim == 256)."""
    m, k = attn_output.shape
    n = wq.shape[0]
    assert k % 256 == 0
    if gate.ndim == 3:
        assert gate.shape[0] == m and gate.shape[2] == 256 and gate.shape[1] * 256 == k
        stride_gm = gate.stride(0)
        stride_gh = gate.stride(1)
    else:
        assert gate.shape == (m, k)
        stride_gm = gate.stride(0)
        stride_gh = 256
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=attn_output.device)
    g = gscale.reshape(-1)
    if g.dtype != torch.float32 or not g.is_contiguous():
        g = g.contiguous().float()
    if cfg is None:
        cfg = (16, 256, 4, False, 4, 2) if m <= 1 else (32, 256, 4, True, 4, 3)
    block_n, block_k, splits, use_dot, num_warps, num_stages = cfg
    use_dot = use_dot or m > 1
    assert block_k == 256 or (block_k == 512 and not use_dot and k % 512 == 0)
    m_pad = _m_pad(m, use_dot)
    if m_pad >= 64 and num_stages > 2:
        num_stages = 2
    ws, cnt = _workspace(attn_output.device)
    _w4a16_nvfp4_gemv_sigmoid_gated_kernel[(triton.cdiv(n, block_n), splits)](
        attn_output,
        gate,
        wq,
        bs.view(torch.float8_e4m3fn),
        g,
        out,
        ws,
        cnt,
        m,
        n,
        k,
        attn_output.stride(0),
        stride_gm,
        stride_gh,
        wq.stride(0),
        bs.stride(0),
        out.stride(0),
        PER_CHANNEL=g.numel() > 1,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        M_PAD=m_pad,
        SPLITS=splits,
        USE_DOT=use_dot,
        USE_PTX=NVFP4_GEMV_PTX,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


# ---------------------------------------------------------------------------
# 5. HC Mix2 Permuted FP8 & Blackwell PTX Per-Channel NVFP4 K1/K2 Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _hc_down_fp8_m1_kernel(
    normed_ptr,
    w_down_ptr,
    s_down_ptr,
    t_raw_ptr,
    K,
    LOWRANK,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_G: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """M=1 broadcast FP8 HC K1 (no tl.dot M_PAD=16 padding)."""
    kg = tl.program_id(0)
    nb = tl.program_id(1)
    pdl_wait(USE_PDL)
    k0 = kg * (BLOCK_K * BLOCK_G)
    offs_k = tl.arange(0, BLOCK_K)
    n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = n < LOWRANK
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for g in tl.range(0, BLOCK_G, num_stages=NUM_STAGES):
        k = k0 + g * BLOCK_K + offs_k
        xv = tl.load(normed_ptr + k).to(tl.float32)
        w = tl.load(w_down_ptr + n[:, None] * K + k[None, :], mask=mask_n[:, None], other=0.0)
        acc += tl.sum(w.to(tl.float32) * xv[None, :], axis=1)
    acc = acc * tl.load(s_down_ptr + n, mask=mask_n, other=0.0)
    tl.atomic_add(t_raw_ptr + n, acc, mask=mask_n, sem="relaxed", scope="gpu")
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_up_fp8_perm_kernel(
    normed_ptr,
    w_up_perm_ptr,
    t_raw_ptr,
    out_ptr,
    s_up_perm_ptr,
    num_rows,
    K,
    HS,
    LOWRANK,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Bit-exact FP8 HC K2 reading contiguous [HS, HC, LOWRANK] permuted w_up."""
    jb = tl.program_id(0)
    pdl_wait(USE_PDL)
    offs_j = tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    offs_r = tl.arange(0, BLOCK_R)
    j = jb * BLOCK_J + offs_j
    mask_j = j < HS
    jc = jb * (BLOCK_J * HC) + tl.arange(0, BLOCK_J * HC)
    mask_jc = jc < (HS * HC)

    if USE_DOT:
        offs_m = tl.arange(0, ROWS)
        mask_m = offs_m < num_rows
        acc = tl.zeros((ROWS, BLOCK_J * HC), dtype=tl.float32)
        for r0 in tl.range(0, LOWRANK, BLOCK_R, num_stages=NUM_STAGES):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_m[:, None] & mask_r[None, :],
                other=0.0,
            )
            a = a * inv_hc
            t = (a * tl.sigmoid(a)).to(out_ptr.dtype.element_ty)
            w = tl.load(
                w_up_perm_ptr + jc[:, None] * LOWRANK + r[None, :],
                mask=mask_jc[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w.to(tl.bfloat16)), acc)
        acc = acc * tl.load(s_up_perm_ptr + jc, mask=mask_jc, other=0.0)[None, :]
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, BLOCK_J, HC)))
        xg = tl.load(
            normed_ptr
            + offs_m[:, None, None] * K
            + offs_c[None, None, :] * HS
            + j[None, :, None],
            mask=mask_m[:, None, None] & mask_j[None, :, None],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=2) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )
    else:
        acc = tl.zeros((BLOCK_J * HC,), dtype=tl.float32)
        for r0 in tl.range(0, LOWRANK, BLOCK_R, num_stages=NUM_STAGES):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(t_raw_ptr + r, mask=mask_r, other=0.0) * inv_hc
            t = (a * tl.sigmoid(a)).to(out_ptr.dtype.element_ty).to(tl.float32)
            w = tl.load(
                w_up_perm_ptr + jc[:, None] * LOWRANK + r[None, :],
                mask=mask_jc[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc += tl.sum(w.to(tl.float32) * t[None, :], axis=1)
        acc = acc * tl.load(s_up_perm_ptr + jc, mask=mask_jc, other=0.0)
        gate = tl.sigmoid(tl.reshape(acc, (BLOCK_J, HC)))
        xg = tl.load(
            normed_ptr + offs_c[None, :] * HS + j[:, None],
            mask=mask_j[:, None],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(out_ptr + j, out.to(out_ptr.dtype.element_ty), mask=mask_j)
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_down_nvfp4_kernel(
    normed_ptr,
    wq_ptr,
    bs_ptr,
    gs_ptr,
    t_raw_ptr,
    inject_w_ptr,
    gate_partials_ptr,
    num_rows,
    K,
    HS,
    LOWRANK,
    stride_qn,
    stride_sn,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_G: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PTX: tl.constexpr,
    FUSE_GATE_K1: tl.constexpr = False,
    LOWRANK_BLOCKS: tl.constexpr = 5,
    USE_PDL: tl.constexpr = False,
):
    """Blackwell PTX per-channel NVFP4 HC K1 down-projection (with optional K1-fused combine gate)."""
    kg = tl.program_id(0)
    nb = tl.program_id(1)
    BLOCK_KB: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // _FP4_BLK

    pdl_wait(USE_PDL)
    k0 = kg * (BLOCK_K * BLOCK_G)
    offs_k = tl.arange(0, BLOCK_K)
    offs_kb = tl.arange(0, BLOCK_KB)

    if FUSE_GATE_K1 and nb == LOWRANK_BLOCKS:
        c = k0 // HS
        offs_g = tl.arange(0, 16)
        mask_g = offs_g < HC
        if USE_DOT:
            offs_m = tl.arange(0, ROWS)
            mask_m = offs_m < num_rows
            acc_g = tl.zeros((ROWS, 16), dtype=tl.float32)
            for g in tl.range(0, BLOCK_G, num_stages=NUM_STAGES):
                kc = k0 + g * BLOCK_K
                x = tl.load(
                    normed_ptr + offs_m[:, None] * K + (kc + offs_k)[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                )
                gw = tl.load(
                    inject_w_ptr + offs_g[:, None] * K + (kc + offs_k)[None, :],
                    mask=mask_g[:, None],
                    other=0.0,
                )
                acc_g = tl.dot(x, tl.trans(gw), acc_g)
            tl.atomic_add(
                gate_partials_ptr
                + offs_m[:, None] * (HC * HC)
                + c * HC
                + offs_g[None, :],
                acc_g,
                mask=mask_m[:, None] & mask_g[None, :],
                sem="relaxed",
                scope="gpu",
            )
        else:
            acc_g = tl.zeros((16,), dtype=tl.float32)
            for g in tl.range(0, BLOCK_G, num_stages=NUM_STAGES):
                kc = k0 + g * BLOCK_K
                xv = tl.load(normed_ptr + (kc + offs_k)).to(tl.float32)
                gw = tl.load(
                    inject_w_ptr + offs_g[:, None] * K + (kc + offs_k)[None, :],
                    mask=mask_g[:, None],
                    other=0.0,
                ).to(tl.float32)
                acc_g += tl.sum(gw * xv[None, :], axis=1)
            tl.atomic_add(
                gate_partials_ptr + c * HC + offs_g,
                acc_g,
                mask=mask_g,
                sem="relaxed",
                scope="gpu",
            )
        pdl_trigger(USE_PDL)
        return

    n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = n < LOWRANK

    if USE_DOT:
        offs_m = tl.arange(0, ROWS)
        mask_m = offs_m < num_rows
        acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        for g in tl.range(0, BLOCK_G, num_stages=NUM_STAGES):
            kc = k0 + g * BLOCK_K
            qb = tl.load(
                wq_ptr + n[:, None] * stride_qn + (kc // 2 + offs_kb)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            if USE_PTX:
                w = _unpack_dequant_ptx(qb, BLOCK_N, BLOCK_KB)
            else:
                w = _unpack_dequant(qb, BLOCK_N, BLOCK_KB)
            sc = _load_block_scales(
                bs_ptr, n, kc // _FP4_BLK, mask_n, BLOCK_N, BLOCK_K, stride_sn, NB, False
            )
            w = w * sc
            x = tl.load(
                normed_ptr + offs_m[:, None] * K + (kc + offs_k)[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc)
        gs = tl.load(gs_ptr + n, mask=mask_n, other=0.0)
        acc = acc * (gs if USE_PTX else gs * _FP4_TRICK)[None, :]
        tl.atomic_add(
            t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
            sem="relaxed",
            scope="gpu",
        )
    else:
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for g in tl.range(0, BLOCK_G, num_stages=NUM_STAGES):
            kc = k0 + g * BLOCK_K
            qb = tl.load(
                wq_ptr + n[:, None] * stride_qn + (kc // 2 + offs_kb)[None, :],
                mask=mask_n[:, None],
                other=0,
            )
            if USE_PTX:
                w = _unpack_dequant_ptx(qb, BLOCK_N, BLOCK_KB)
            else:
                w = _unpack_dequant(qb, BLOCK_N, BLOCK_KB)
            sc = _load_block_scales(
                bs_ptr, n, kc // _FP4_BLK, mask_n, BLOCK_N, BLOCK_K, stride_sn, NB, False
            )
            w = w * sc
            xv = tl.load(normed_ptr + (kc + offs_k)).to(tl.float32)
            acc += tl.sum(w.to(tl.float32) * xv[None, :], axis=1)
        gs = tl.load(gs_ptr + n, mask=mask_n, other=0.0)
        acc = acc * (gs if USE_PTX else gs * _FP4_TRICK)
        tl.atomic_add(t_raw_ptr + n, acc, mask=mask_n, sem="relaxed", scope="gpu")
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_up_nvfp4_perm_kernel(
    normed_ptr,
    wq_perm_ptr,
    bs_perm_ptr,
    gs_perm_ptr,
    t_raw_ptr,
    out_ptr,
    num_rows,
    K,
    HS,
    LOWRANK,
    stride_qn,
    stride_sn,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PTX: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """Blackwell PTX per-channel NVFP4 HC K2 reading contiguous [HS, HC, LOWRANK] w_up."""
    jb = tl.program_id(0)
    BLOCK_N: tl.constexpr = BLOCK_J * HC
    BLOCK_RB: tl.constexpr = BLOCK_R // 2
    NRB: tl.constexpr = BLOCK_R // _FP4_BLK

    pdl_wait(USE_PDL)
    offs_j = tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    offs_r = tl.arange(0, BLOCK_R)
    offs_rb = tl.arange(0, BLOCK_RB)
    j = jb * BLOCK_J + offs_j
    mask_j = j < HS
    jc = jb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_jc = jc < (HS * HC)

    if USE_DOT:
        offs_m = tl.arange(0, ROWS)
        mask_m = offs_m < num_rows
        acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
        for r0 in tl.range(0, LOWRANK, BLOCK_R, num_stages=NUM_STAGES):
            r = r0 + offs_r
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ) * inv_hc
            t = (a * tl.sigmoid(a)).to(out_ptr.dtype.element_ty)
            qb = tl.load(
                wq_perm_ptr + jc[:, None] * stride_qn + (r0 // 2 + offs_rb)[None, :],
                mask=mask_jc[:, None],
                other=0,
            )
            if USE_PTX:
                w = _unpack_dequant_ptx(qb, BLOCK_N, BLOCK_RB)
            else:
                w = _unpack_dequant(qb, BLOCK_N, BLOCK_RB)
            sc = _load_block_scales(
                bs_perm_ptr, jc, r0 // _FP4_BLK, mask_jc, BLOCK_N, BLOCK_R, stride_sn, NRB, False
            )
            w = w * sc
            acc = tl.dot(t, tl.trans(w), acc)
        gs = tl.load(gs_perm_ptr + jc, mask=mask_jc, other=0.0)
        acc = acc * (gs if USE_PTX else gs * _FP4_TRICK)[None, :]
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, BLOCK_J, HC)))
        xg = tl.load(
            normed_ptr
            + offs_m[:, None, None] * K
            + offs_c[None, None, :] * HS
            + j[None, :, None],
            mask=mask_m[:, None, None] & mask_j[None, :, None],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=2) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )
    else:
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for r0 in tl.range(0, LOWRANK, BLOCK_R, num_stages=NUM_STAGES):
            r = r0 + offs_r
            a = tl.load(t_raw_ptr + r) * inv_hc
            t = (a * tl.sigmoid(a)).to(out_ptr.dtype.element_ty).to(tl.float32)
            qb = tl.load(
                wq_perm_ptr + jc[:, None] * stride_qn + (r0 // 2 + offs_rb)[None, :],
                mask=mask_jc[:, None],
                other=0,
            )
            if USE_PTX:
                w = _unpack_dequant_ptx(qb, BLOCK_N, BLOCK_RB)
            else:
                w = _unpack_dequant(qb, BLOCK_N, BLOCK_RB)
            sc = _load_block_scales(
                bs_perm_ptr, jc, r0 // _FP4_BLK, mask_jc, BLOCK_N, BLOCK_R, stride_sn, NRB, False
            )
            w = w * sc
            acc += tl.sum(w.to(tl.float32) * t[None, :], axis=1)
        gs = tl.load(gs_perm_ptr + jc, mask=mask_jc, other=0.0)
        acc = acc * (gs if USE_PTX else gs * _FP4_TRICK)
        gate = tl.sigmoid(tl.reshape(acc, (BLOCK_J, HC)))
        xg = tl.load(
            normed_ptr + offs_c[None, :] * HS + j[:, None],
            mask=mask_j[:, None],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(out_ptr + j, out.to(out_ptr.dtype.element_ty), mask=mask_j)
    pdl_trigger(USE_PDL)
