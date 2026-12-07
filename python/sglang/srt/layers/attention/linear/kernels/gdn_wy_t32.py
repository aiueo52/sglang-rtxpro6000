# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Parallel WY GDN verify & recovery kernels for T in (16, 32] on SM120.

FlashInfer's CuTe-DSL ``gated_delta_rule_mtp_wy_output_only`` kernel hardcodes
``T_KERNEL = 16``. For wider speculative verification (e.g. ``W=24`` or ``W=32``
under Hybrid PLD burst mode with ``gdn_mtp_cache_mode=none``), this module
provides two single-launch Triton kernels:

1. ``gdn_wy_output_only_t32``: output-only verify over all ``T <= 32`` tokens
   with a single ``H0`` state load per CTA (~6.3 us/layer).
2. ``gdn_wy_recover_t32``: accepted-state recovery folding ``m = accepted_step + 1``
   steps in constant parallel time (~8.2 us/layer vs ~16.8 us serial).

Both kernels invert ``(I + L)`` via **parallel Schur-complement block doubling**
(block sizes 1 -> 2 -> 4 -> 8 -> 16 -> 32, 8 tiny 32x32 TF32 matmuls) instead of
Neumann series squaring, because powers ``L^{16}`` explode to ``>10^6`` on
correlated tokens at ``T=32`` whereas Schur doubling keeps every intermediate
bounded by ``O(1)`` (max error ``< 8e-4`` even for identical keys at ``beta=1``).

100% CUDA-graph safe, zero host sync, supports strided Q/K/V and any B >= 1.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _invert_unit_lower_t32(L, row, col):
    """Exact (I + L)^{-1} for 32x32 strictly lower-triangular L via Schur doubling.

    Maintains block-diagonal inverses M_k of size 2^k with O(1)-bounded entries
    at every stage (immune to Neumann L^{16} cancellation on correlated keys).
    """
    eye = tl.where(row == col, 1.0, 0.0).to(tl.float32)
    # Level 0 (1 -> 2): closed form (zero matmuls).
    off1 = ((row & 1) == 1) & (col == row - 1)
    M = eye - tl.where(off1, L, 0.0)

    # Level 1 (2 -> 4)
    bi = row >> 1
    bj = col >> 1
    B2 = tl.where(((bi & 1) == 1) & (bj == bi - 1), L, 0.0)
    M = M - tl.dot(
        tl.dot(M, B2, input_precision="tf32", out_dtype=tl.float32),
        M,
        input_precision="tf32",
        out_dtype=tl.float32,
    )

    # Level 2 (4 -> 8)
    bi = row >> 2
    bj = col >> 2
    B4 = tl.where(((bi & 1) == 1) & (bj == bi - 1), L, 0.0)
    M = M - tl.dot(
        tl.dot(M, B4, input_precision="tf32", out_dtype=tl.float32),
        M,
        input_precision="tf32",
        out_dtype=tl.float32,
    )

    # Level 3 (8 -> 16)
    bi = row >> 3
    bj = col >> 3
    B8 = tl.where(((bi & 1) == 1) & (bj == bi - 1), L, 0.0)
    M = M - tl.dot(
        tl.dot(M, B8, input_precision="tf32", out_dtype=tl.float32),
        M,
        input_precision="tf32",
        out_dtype=tl.float32,
    )

    # Level 4 (16 -> 32)
    bi = row >> 4
    bj = col >> 4
    B16 = tl.where(((bi & 1) == 1) & (bj == bi - 1), L, 0.0)
    M = M - tl.dot(
        tl.dot(M, B16, input_precision="tf32", out_dtype=tl.float32),
        M,
        input_precision="tf32",
        out_dtype=tl.float32,
    )
    return M


@triton.jit
def _gdn_wy_output_only_t32_kernel(
    Q,
    K,
    V,
    A_ptr,
    B_ptr,
    A_log_ptr,
    DtBias_ptr,
    H0_ptr,
    H0_idx_ptr,
    Out,
    scale,
    T,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_ab,
    stride_at,
    stride_ah,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_h0_slot,
    stride_ob,
    stride_ot,
    stride_oh,
    H: tl.constexpr,
    HV: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    T_PAD: tl.constexpr,
    BV: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bhv = tl.program_id(1)
    i_b = i_bhv // HV
    i_hv = i_bhv % HV
    i_h = i_hv // (HV // H)

    t_offs = tl.arange(0, T_PAD)
    k_offs = tl.arange(0, K_DIM)
    v_offs = i_v * BV + tl.arange(0, BV)

    t_mask = t_offs < T
    v_mask = v_offs < V_DIM

    # Load Q, K: [T_PAD, K_DIM]
    q_ptrs = (
        Q
        + i_b.to(tl.int64) * stride_qb
        + t_offs[:, None].to(tl.int64) * stride_qt
        + i_h.to(tl.int64) * stride_qh
        + k_offs[None, :]
    )
    k_ptrs = (
        K
        + i_b.to(tl.int64) * stride_kb
        + t_offs[:, None].to(tl.int64) * stride_kt
        + i_h.to(tl.int64) * stride_kh
        + k_offs[None, :]
    )
    q_f = tl.load(q_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
    k_f = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)

    # In-kernel L2 normalization on Q and K + scale on Q
    q_inv = tl.rsqrt(tl.sum(q_f * q_f, axis=1) + 1e-6)
    k_inv = tl.rsqrt(tl.sum(k_f * k_f, axis=1) + 1e-6)
    q_n = tl.where(t_mask[:, None], q_f * (q_inv * scale)[:, None], 0.0)
    k_n = tl.where(t_mask[:, None], k_f * k_inv[:, None], 0.0)

    # Load a, b, A_log, dt_bias -> g, G (cumsum), beta
    a_ptrs = (
        A_ptr
        + i_b.to(tl.int64) * stride_ab
        + t_offs.to(tl.int64) * stride_at
        + i_hv.to(tl.int64) * stride_ah
    )
    b_ptrs = (
        B_ptr
        + i_b.to(tl.int64) * stride_bb
        + t_offs.to(tl.int64) * stride_bt
        + i_hv.to(tl.int64) * stride_bh
    )
    a_val = tl.load(a_ptrs, mask=t_mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptrs, mask=t_mask, other=0.0).to(tl.float32)
    a_log = tl.load(A_log_ptr + i_hv).to(tl.float32)
    dt_bias = tl.load(DtBias_ptr + i_hv).to(tl.float32)

    x = a_val + dt_bias
    sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))), x)
    g = tl.where(t_mask, -tl.exp(a_log) * sp, 0.0)
    G = tl.cumsum(g, axis=0)
    beta = tl.where(t_mask, 1.0 / (1.0 + tl.exp(-b_val)), 0.0)
    expG = tl.where(t_mask, tl.exp(G), 0.0)

    # KKT & QKT: [T_PAD, T_PAD]
    kkt = tl.dot(k_n, tl.trans(k_n), input_precision="tf32", out_dtype=tl.float32)
    qkt = tl.dot(q_n, tl.trans(k_n), input_precision="tf32", out_dtype=tl.float32)

    # Pairwise decay E_{ij} = exp(G_i - G_j) for i >= j
    row = t_offs[:, None]
    col = t_offs[None, :]
    causal = row >= col
    strict_lower = row > col
    dG = tl.where(causal, G[:, None] - G[None, :], -1e9)
    E = tl.where(causal, tl.exp(dG), 0.0)

    # Strictly lower L_{ij} = beta_i * E_{ij} * <k_i, k_j>
    L = tl.where(strict_lower, beta[:, None] * E * kkt, 0.0)

    # Numerically stable parallel Schur-doubling inverse A_inv = (I + L)^{-1}
    A_inv = _invert_unit_lower_t32(L, row, col)

    # MA = M @ A_inv where M = causal(E * QKT)
    M = tl.where(causal, E * qkt, 0.0)
    MA = tl.dot(M, A_inv, input_precision="tf32", out_dtype=tl.float32)

    # P_H = exp(G) * Q - MA @ (beta * exp(G) * K)   [T_PAD, K_DIM]
    k_scaled = (beta * expG)[:, None] * k_n
    mw = tl.dot(MA, k_scaled, input_precision="tf32", out_dtype=tl.float32)
    ph = (expG[:, None] * q_n - mw).to(tl.bfloat16)

    # Load V tile [T_PAD, BV] and compute local term MA @ (beta * V)
    v_ptrs = (
        V
        + i_b.to(tl.int64) * stride_vb
        + t_offs[:, None].to(tl.int64) * stride_vt
        + i_hv.to(tl.int64) * stride_vh
        + v_offs[None, :]
    )
    v_f = tl.load(v_ptrs, mask=t_mask[:, None] & v_mask[None, :], other=0.0).to(
        tl.float32
    )
    v_scaled = beta[:, None] * v_f
    out = tl.dot(MA, v_scaled, input_precision="tf32", out_dtype=tl.float32)

    # Load H0 tile [BV, K_DIM] once and accumulate P_H @ H0^T
    h_idx = tl.load(H0_idx_ptr + i_b).to(tl.int64)
    if h_idx >= 0:
        h0_ptrs = (
            H0_ptr
            + h_idx * stride_h0_slot
            + i_hv.to(tl.int64) * (V_DIM * K_DIM)
            + v_offs[:, None].to(tl.int64) * K_DIM
            + k_offs[None, :]
        )
        h0_tile = tl.load(h0_ptrs, mask=v_mask[:, None], other=0.0).to(tl.bfloat16)
        out += tl.dot(ph, tl.trans(h0_tile), out_dtype=tl.float32)

    # Store output [B, T, HV, V]
    o_ptrs = (
        Out
        + i_b.to(tl.int64) * stride_ob
        + t_offs[:, None].to(tl.int64) * stride_ot
        + i_hv.to(tl.int64) * stride_oh
        + v_offs[None, :]
    )
    tl.store(
        o_ptrs,
        out.to(Out.dtype.element_ty),
        mask=t_mask[:, None] & v_mask[None, :],
    )


def gdn_wy_output_only_t32(
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    scale: Optional[float] = None,
    output: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Output-only parallel WY GDN verification for 1 <= T <= 32 (BF16 state pool)."""
    B, T, H, K_dim = q.shape
    HV = v.shape[2]
    V_dim = v.shape[3]
    assert 1 <= T <= 32, f"gdn_wy_output_only_t32 expects 1 <= T <= 32, got T={T}"
    assert K_dim == 128 and V_dim == 128, f"Expected K=V=128, got K={K_dim}, V={V_dim}"
    assert HV % H == 0, f"HV={HV} must be a multiple of H={H}"

    if scale is None:
        scale = 1.0 / math.sqrt(K_dim)
    if output is None:
        output = torch.empty((B, T, HV, V_dim), dtype=q.dtype, device=q.device)

    BV = 64
    NV = triton.cdiv(V_dim, BV)
    grid = (NV, B * HV)
    _gdn_wy_output_only_t32_kernel[grid](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_state_source,
        initial_state_indices,
        output,
        float(scale),
        T,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        initial_state_source.stride(0),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        H=H,
        HV=HV,
        K_DIM=128,
        V_DIM=128,
        T_PAD=32,
        BV=BV,
        num_warps=4,
        num_stages=2,
    )
    return output


@triton.jit
def _gdn_wy_recover_t32_kernel(
    K,
    V,
    A_ptr,
    B_ptr,
    A_log_ptr,
    DtBias_ptr,
    H0_ptr,
    H0_in_idx_ptr,
    H0_out_idx_ptr,
    AccSteps_ptr,
    T,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_ab,
    stride_at,
    stride_ah,
    stride_bb,
    stride_bt,
    stride_bh,
    stride_h0_slot,
    stride_h0_hv,
    stride_h0_v,
    H: tl.constexpr,
    HV: tl.constexpr,
    K_DIM: tl.constexpr,
    V_DIM: tl.constexpr,
    T_PAD: tl.constexpr,
    BV: tl.constexpr,
    SAME_POOL: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_bhv = tl.program_id(1)
    i_b = i_bhv // HV
    i_hv = i_bhv % HV
    i_h = i_hv // (HV // H)

    read_idx = tl.load(H0_in_idx_ptr + i_b).to(tl.int64)
    if read_idx >= 0:
        if SAME_POOL:
            write_idx = read_idx
        else:
            write_idx = tl.maximum(tl.load(H0_out_idx_ptr + i_b).to(tl.int64), 0)

        acc_step = tl.load(AccSteps_ptr + i_b).to(tl.int32)
        m = tl.maximum(0, tl.minimum(acc_step + 1, T))

        t_offs = tl.arange(0, T_PAD)
        k_offs = tl.arange(0, K_DIM)
        v_offs = i_v * BV + tl.arange(0, BV)
        v_mask = v_offs < V_DIM

        h_in_ptrs = (
            H0_ptr
            + read_idx * stride_h0_slot
            + i_hv.to(tl.int64) * stride_h0_hv
            + v_offs[:, None].to(tl.int64) * stride_h0_v
            + k_offs[None, :]
        )
        h_out_ptrs = (
            H0_ptr
            + write_idx * stride_h0_slot
            + i_hv.to(tl.int64) * stride_h0_hv
            + v_offs[:, None].to(tl.int64) * stride_h0_v
            + k_offs[None, :]
        )
        h0_bf = tl.load(h_in_ptrs, mask=v_mask[:, None], other=0.0)
        if m == 0:
            if not SAME_POOL:
                tl.store(h_out_ptrs, h0_bf, mask=v_mask[:, None])
        else:
            t_mask = t_offs < m

            # Load K: [T_PAD, K_DIM] and L2-normalize in kernel
            k_ptrs = (
                K
                + i_b.to(tl.int64) * stride_kb
                + t_offs[:, None].to(tl.int64) * stride_kt
                + i_h.to(tl.int64) * stride_kh
                + k_offs[None, :]
            )
            k_f = tl.load(k_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
            k_inv = tl.rsqrt(tl.sum(k_f * k_f, axis=1) + 1e-6)
            k_n = tl.where(t_mask[:, None], k_f * k_inv[:, None], 0.0)

            # Load a, b, A_log, dt_bias -> g, G (cumsum), G_last, beta
            a_ptrs = (
                A_ptr
                + i_b.to(tl.int64) * stride_ab
                + t_offs.to(tl.int64) * stride_at
                + i_hv.to(tl.int64) * stride_ah
            )
            b_ptrs = (
                B_ptr
                + i_b.to(tl.int64) * stride_bb
                + t_offs.to(tl.int64) * stride_bt
                + i_hv.to(tl.int64) * stride_bh
            )
            a_val = tl.load(a_ptrs, mask=t_mask, other=0.0).to(tl.float32)
            b_val = tl.load(b_ptrs, mask=t_mask, other=0.0).to(tl.float32)
            a_log = tl.load(A_log_ptr + i_hv).to(tl.float32)
            dt_bias = tl.load(DtBias_ptr + i_hv).to(tl.float32)

            x = a_val + dt_bias
            sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))), x)
            g = tl.where(t_mask, -tl.exp(a_log) * sp, 0.0)
            G = tl.cumsum(g, axis=0)
            G_last = tl.sum(g, axis=0)
            beta = tl.where(t_mask, 1.0 / (1.0 + tl.exp(-b_val)), 0.0)
            expG = tl.where(t_mask, tl.exp(G), 0.0)

            # Strictly lower L_{ij} = beta_i * exp(G_i - G_j) * <k_i, k_j> for i > j
            kkt = tl.dot(k_n, tl.trans(k_n), input_precision="tf32", out_dtype=tl.float32)
            row = t_offs[:, None]
            col = t_offs[None, :]
            strict_lower = (row > col) & t_mask[:, None] & t_mask[None, :]
            dG = tl.where(strict_lower, G[:, None] - G[None, :], -1e9)
            L = tl.where(strict_lower, beta[:, None] * tl.exp(dG) * kkt, 0.0)

            # Numerically stable parallel Schur-doubling inverse A_inv = (I + L)^{-1}
            A_inv = _invert_unit_lower_t32(L, row, col)

            # W = A_inv @ (beta * exp(G) * K)   [T_PAD, K_DIM]
            k_scaled = (beta * expG)[:, None] * k_n
            W = tl.dot(A_inv, k_scaled, input_precision="tf32", out_dtype=tl.float32)

            # U = A_inv @ (beta * V) - W @ H0^T   [T_PAD, BV]
            v_ptrs = (
                V
                + i_b.to(tl.int64) * stride_vb
                + t_offs[:, None].to(tl.int64) * stride_vt
                + i_hv.to(tl.int64) * stride_vh
                + v_offs[None, :]
            )
            v_f = tl.load(v_ptrs, mask=t_mask[:, None] & v_mask[None, :], other=0.0).to(
                tl.float32
            )
            v_scaled = beta[:, None] * v_f
            h0_f = h0_bf.to(tl.float32)
            U = tl.dot(
                A_inv, v_scaled, input_precision="tf32", out_dtype=tl.float32
            ) - tl.dot(W, tl.trans(h0_f), input_precision="tf32", out_dtype=tl.float32)
            U = tl.where(t_mask[:, None], U, 0.0)

            # H_m = exp(G_last) * H0 + U^T @ (exp(G_last - G) * K)   [BV, K_DIM]
            decay_end = tl.where(t_mask, tl.exp(tl.minimum(G_last - G, 0.0)), 0.0)
            k_end = decay_end[:, None] * k_n
            h_new = tl.exp(G_last) * h0_f + tl.dot(
                tl.trans(U), k_end, input_precision="tf32", out_dtype=tl.float32
            )
            tl.store(h_out_ptrs, h_new.to(H0_ptr.dtype.element_ty), mask=v_mask[:, None])


def gdn_wy_recover_t32(
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    output_state_indices: Optional[torch.Tensor] = None,
    accepted_steps: torch.Tensor,
) -> None:
    """Parallel WY accepted-state recovery for 1 <= T <= 32 (BF16 state pool).

    Folds ``m = accepted_steps[b] + 1`` steps (matching FlashInfer
    ``gated_delta_rule_mtp(..., disable_output=True)`` semantics) in a single
    parallel launch — constant ~7-8 us/layer independent of ``m`` up to 32.
    Supports both in-place (``output_state_indices is initial_state_indices``)
    and split-pool boundary recovery, strided K/V, and CUDA graph capture.
    """
    B, T, H, K_dim = k.shape
    HV = v.shape[2]
    V_dim = v.shape[3]
    assert 1 <= T <= 32, f"gdn_wy_recover_t32 expects 1 <= T <= 32, got T={T}"
    assert K_dim == 128 and V_dim == 128, f"Expected K=V=128, got K={K_dim}, V={V_dim}"
    assert HV % H == 0, f"HV={HV} must be a multiple of H={H}"

    same_pool = (
        output_state_indices is None or output_state_indices is initial_state_indices
    )
    out_idx = initial_state_indices if same_pool else output_state_indices

    BV = 32
    NV = triton.cdiv(V_dim, BV)
    grid = (NV, B * HV)
    _gdn_wy_recover_t32_kernel[grid](
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_state_source,
        initial_state_indices,
        out_idx,
        accepted_steps,
        T,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        a.stride(0),
        a.stride(1),
        a.stride(2),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        initial_state_source.stride(0),
        initial_state_source.stride(1),
        initial_state_source.stride(2),
        H=H,
        HV=HV,
        K_DIM=128,
        V_DIM=128,
        T_PAD=32,
        BV=BV,
        SAME_POOL=same_pool,
        num_warps=4,
        num_stages=2,
    )
