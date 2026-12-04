# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Large-M prefill fusion kernels for Hyper-Connection (GatedResidual).

Active ONLY for large-M prefill (M > 128, never inside CUDA-graph decode or
draft-extend). Controlled by ``SGLANG_HC_PREFILL_FUSED``:
  - ``1`` / ``fp8`` (default): fused combine+norm, aligned [w_down; w_inj; 0pad]
    BF16 GEMM, fused silu+gate+FP8 quant, FP8 Tensor Core ``w_up`` reusing the
    already resident ``_mix2_fp8`` weights (falls back to BF16 if ``_mix2_fp8``
    is absent), and fused up+gate+mean.
  - ``bf16``: strictly BF16 GEMMs for both ``w_down_inj`` and ``w_up``.
  - ``0`` / ``off``: disabled (legacy path).
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)
_HC_PREFILL_LOGGED: set = set()

HC_PREFILL_MIN_M = 129


def hc_prefill_fused_mode() -> str:
    raw = os.environ.get("SGLANG_HC_PREFILL_FUSED", "fp8").strip().lower()
    if raw in ("", "0", "off", "false", "none"):
        return "off"
    if raw == "bf16":
        return "bf16"
    return "fp8"


@triton.jit
def _hc_combine_apply_norm_tiled_kernel(
    r_ptr,
    bo_ptr,
    gate_ptr,
    nw_ptr,
    r_out_ptr,
    norm_out_ptr,
    sh_ptr,
    sh_gate_ptr,
    stride_rm,
    stride_rc,
    stride_bom,
    stride_gm,
    stride_rom,
    stride_roc,
    stride_nom,
    stride_noc,
    stride_shm,
    eps,
    H: tl.constexpr,
    TILE: tl.constexpr,
    N_TILES: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    g = tl.load(gate_ptr + m * stride_gm + c).to(tl.float32)
    sg = tl.load(sh_gate_ptr + m).to(tl.float32) if HAS_SHARED else 0.0

    r_base = r_ptr + m * stride_rm + c * stride_rc
    bo_base = bo_ptr + m * stride_bom
    ro_base = r_out_ptr + m * stride_rom + c * stride_roc
    no_base = norm_out_ptr + m * stride_nom + c * stride_noc
    nw_base = nw_ptr + c * H
    sh_base = sh_ptr + m * stride_shm

    offs = tl.arange(0, TILE)
    ss = tl.zeros((TILE,), dtype=tl.float32)
    for t in tl.static_range(N_TILES):
        idx = t * TILE + offs
        rv = tl.load(r_base + idx).to(tl.float32)
        bv = tl.load(bo_base + idx).to(tl.float32)
        if HAS_SHARED:
            sv = tl.load(sh_base + idx).to(tl.float32)
            bv = (bv + sg * sv).to(tl.bfloat16).to(tl.float32)
        rn = (rv + g * bv).to(tl.bfloat16)
        tl.store(ro_base + idx, rn)
        rnf = rn.to(tl.float32)
        ss += rnf * rnf

    rstd = tl.rsqrt(tl.sum(ss, axis=0) / H + eps)

    for t in tl.static_range(N_TILES):
        idx = t * TILE + offs
        rn = tl.load(ro_base + idx).to(tl.float32)
        nw = tl.load(nw_base + idx).to(tl.float32)
        nm = (rn * rstd * (1.0 + nw)).to(tl.bfloat16)
        tl.store(no_base + idx, nm)


def hc_combine_apply_norm_prefill(
    r: torch.Tensor,
    block_out: torch.Tensor,
    gate: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
    shared_output: Optional[torch.Tensor] = None,
    shared_gate: Optional[torch.Tensor] = None,
    inplace_r: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused HC combine apply (+ optional shared-expert join) + GroupedGemmaRMSNorm."""
    M = block_out.shape[0]
    tile = 512
    assert hidden_size % tile == 0
    r_3d = r.view(M, hc_count, hidden_size)
    r_out = r_3d if inplace_r else torch.empty_like(r_3d)
    norm_out = torch.empty_like(r_3d)
    has_shared = shared_output is not None and shared_gate is not None
    sh_arg = shared_output if has_shared else block_out
    sg_arg = shared_gate if has_shared else gate
    _hc_combine_apply_norm_tiled_kernel[(M, hc_count)](
        r_3d,
        block_out,
        gate,
        norm_weight,
        r_out,
        norm_out,
        sh_arg,
        sg_arg,
        r_3d.stride(0),
        r_3d.stride(1),
        block_out.stride(0),
        gate.stride(0),
        r_out.stride(0),
        r_out.stride(1),
        norm_out.stride(0),
        norm_out.stride(1),
        sh_arg.stride(0),
        eps,
        H=hidden_size,
        TILE=tile,
        N_TILES=hidden_size // tile,
        HAS_SHARED=has_shared,
        num_warps=4,
        num_stages=2,
    )
    return (
        r_out.view(M, hc_count * hidden_size),
        norm_out.view(M, hc_count * hidden_size),
    )


@triton.jit
def _hc_combine_apply_only_kernel(
    r_ptr,
    bo_ptr,
    gate_ptr,
    r_out_ptr,
    sh_ptr,
    sh_gate_ptr,
    stride_rm,
    stride_rc,
    stride_bom,
    stride_gm,
    stride_rom,
    stride_roc,
    stride_shm,
    TILE: tl.constexpr,
    N_TILES: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    g = tl.load(gate_ptr + m * stride_gm + c).to(tl.float32)
    sg = tl.load(sh_gate_ptr + m).to(tl.float32) if HAS_SHARED else 0.0

    r_base = r_ptr + m * stride_rm + c * stride_rc
    bo_base = bo_ptr + m * stride_bom
    ro_base = r_out_ptr + m * stride_rom + c * stride_roc
    sh_base = sh_ptr + m * stride_shm

    offs = tl.arange(0, TILE)
    for t in tl.static_range(N_TILES):
        idx = t * TILE + offs
        rv = tl.load(r_base + idx).to(tl.float32)
        bv = tl.load(bo_base + idx).to(tl.float32)
        if HAS_SHARED:
            sv = tl.load(sh_base + idx).to(tl.float32)
            bv = (bv + sg * sv).to(tl.bfloat16).to(tl.float32)
        rn = (rv + g * bv).to(tl.bfloat16)
        tl.store(ro_base + idx, rn)


def hc_combine_apply_only_prefill(
    r: torch.Tensor,
    block_out: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    shared_output: Optional[torch.Tensor] = None,
    shared_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Standalone HC combine apply using precomputed [M, hc] gate."""
    M = block_out.shape[0]
    tile = 512
    assert hidden_size % tile == 0
    r_3d = r.view(M, hc_count, hidden_size)
    r_out = torch.empty_like(r_3d)
    has_shared = shared_output is not None and shared_gate is not None
    sh_arg = shared_output if has_shared else block_out
    sg_arg = shared_gate if has_shared else gate
    _hc_combine_apply_only_kernel[(M, hc_count)](
        r_3d,
        block_out,
        gate,
        r_out,
        sh_arg,
        sg_arg,
        r_3d.stride(0),
        r_3d.stride(1),
        block_out.stride(0),
        gate.stride(0),
        r_out.stride(0),
        r_out.stride(1),
        sh_arg.stride(0),
        TILE=tile,
        N_TILES=hidden_size // tile,
        HAS_SHARED=has_shared,
        num_warps=4,
        num_stages=2,
    )
    return r_out.view(M, hc_count * hidden_size)


@triton.jit
def _hc_down_silu_gate_kernel(
    raw_ptr,
    down_out_ptr,
    down_scale_ptr,
    gate_out_ptr,
    stride_raw,
    stride_down,
    stride_gate,
    inv_hc,
    LOWRANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    HAS_INJ: tl.constexpr,
    OUT_FP8: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < LOWRANK
    raw_row = raw_ptr + m * stride_raw
    x = tl.load(raw_row + r_offs, mask=r_mask, other=0.0).to(tl.float32) * inv_hc
    s = x * tl.sigmoid(x)
    if OUT_FP8:
        amax = tl.maximum(tl.max(tl.abs(s), axis=0), 1e-12)
        scale = amax / 448.0
        q = tl.clamp(s / scale, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(down_out_ptr + m * stride_down + r_offs, q, mask=r_mask)
        tl.store(down_scale_ptr + m, scale)
    else:
        tl.store(down_out_ptr + m * stride_down + r_offs, s.to(tl.bfloat16), mask=r_mask)

    if HAS_INJ:
        c_offs = tl.arange(0, HC_PAD)
        c_mask = c_offs < HC
        inj = tl.load(raw_row + LOWRANK + c_offs, mask=c_mask, other=0.0).to(tl.float32) * inv_hc
        g = 2.0 * tl.sigmoid(inj)
        tl.store(gate_out_ptr + m * stride_gate + c_offs, g, mask=c_mask)


def hc_down_silu_gate_prefill(
    raw: torch.Tensor,
    lowrank: int,
    hc_count: int,
    has_inj: bool = True,
    out_fp8: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused SiLU(raw[:, :lowrank] / hc) (+ optional FP8 quant) and 2*sigmoid(raw[:, lowrank:lowrank+hc] / hc)."""
    M = raw.shape[0]
    block_r = triton.next_power_of_2(lowrank)
    hc_pad = triton.next_power_of_2(max(hc_count, 4))
    if out_fp8:
        down_out = torch.empty((M, lowrank), dtype=torch.float8_e4m3fn, device=raw.device)
        down_scale = torch.empty((M, 1), dtype=torch.float32, device=raw.device)
    else:
        down_out = torch.empty((M, lowrank), dtype=torch.bfloat16, device=raw.device)
        down_scale = None
    gate_out = (
        torch.empty((M, hc_count), dtype=torch.float32, device=raw.device)
        if has_inj
        else None
    )
    ds_arg = down_scale if down_scale is not None else down_out
    g_arg = gate_out if gate_out is not None else down_out
    g_stride = gate_out.stride(0) if gate_out is not None else 0
    _hc_down_silu_gate_kernel[(M,)](
        raw,
        down_out,
        ds_arg,
        g_arg,
        raw.stride(0),
        down_out.stride(0),
        g_stride,
        1.0 / float(hc_count),
        LOWRANK=lowrank,
        BLOCK_R=block_r,
        HC=hc_count,
        HC_PAD=hc_pad,
        HAS_INJ=has_inj,
        OUT_FP8=out_fp8,
        num_warps=4,
    )
    return down_out, down_scale, gate_out


@triton.jit
def _hc_mix_up_gate_mean_kernel(
    up_ptr,
    norm_ptr,
    out_ptr,
    stride_um,
    stride_uc,
    stride_nm,
    stride_nc,
    stride_om,
    INV_HC: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    h_offs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    u_base = up_ptr + m * stride_um + h_offs
    n_base = norm_ptr + m * stride_nm + h_offs
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for c in tl.static_range(HC):
        u = tl.load(u_base + c * stride_uc).to(tl.float32)
        n = tl.load(n_base + c * stride_nc).to(tl.float32)
        acc += tl.sigmoid(u) * n
    out = (acc * INV_HC).to(tl.bfloat16)
    tl.store(out_ptr + m * stride_om + h_offs, out)


def hc_mix_up_gate_mean_prefill(
    up_out: torch.Tensor,
    normed: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    """Fused (sigmoid(up_out) * normed).mean(dim=-2) for large-M prefill."""
    M = normed.shape[0]
    block_h = 512
    assert hidden_size % block_h == 0
    up_3d = up_out.view(M, hc_count, hidden_size)
    n_3d = normed.view(M, hc_count, hidden_size)
    out = torch.empty((M, hidden_size), dtype=normed.dtype, device=normed.device)
    _hc_mix_up_gate_mean_kernel[(M, hidden_size // block_h)](
        up_3d,
        n_3d,
        out,
        up_3d.stride(0),
        up_3d.stride(1),
        n_3d.stride(0),
        n_3d.stride(1),
        out.stride(0),
        INV_HC=1.0 / float(hc_count),
        HC=hc_count,
        BLOCK_H=block_h,
        num_warps=4,
        num_stages=2,
    )
    return out


def hc_mix_from_normed_prefill(
    normed: torch.Tensor,
    w_down_inj: torch.Tensor,
    w_up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    hidden_size: int,
    has_inj: bool = True,
    w_up_fp8: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run aligned [w_down; w_inj; 0pad] GEMM + fused SiLU/gate + w_up GEMM + gate*mean.

    Returns ``(mixed_input [M, H], inj_gate [M, hc] or None)``.
    """
    use_fp8_up = (
        w_up_fp8 is not None
        and lowrank % 16 == 0
        and (hc_count * hidden_size) % 16 == 0
    )
    tag = "fp8_up" if use_fp8_up else "bf16"
    if tag not in _HC_PREFILL_LOGGED:
        _HC_PREFILL_LOGGED.add(tag)
        logger.info(
            "[hb-prefill-fast] HC_PREFILL_FUSED active: mode=%s M=%d hc=%d H=%d lowrank=%d",
            tag, normed.shape[0], hc_count, hidden_size, lowrank,
        )
    raw = torch.nn.functional.linear(normed, w_down_inj)
    down, down_scale, inj_gate = hc_down_silu_gate_prefill(
        raw, lowrank, hc_count, has_inj=has_inj, out_fp8=use_fp8_up
    )
    if use_fp8_up:
        from sgl_kernel import fp8_scaled_mm

        if len(w_up_fp8) == 3:
            wu_fp8, su, w_up_perm = w_up_fp8
        else:
            wu_fp8, su = w_up_fp8
            w_up_perm = False
        up_out = fp8_scaled_mm(
            down, wu_fp8.t(), down_scale, su.view(1, -1), out_dtype=torch.bfloat16
        )
        if w_up_perm:
            up_out = (
                up_out.view(-1, hidden_size, hc_count)
                .transpose(1, 2)
                .contiguous()
                .view(-1, hc_count * hidden_size)
            )
    else:
        up_out = torch.nn.functional.linear(down, w_up)
    mixed = hc_mix_up_gate_mean_prefill(up_out, normed, hc_count, hidden_size)
    return mixed, inj_gate
