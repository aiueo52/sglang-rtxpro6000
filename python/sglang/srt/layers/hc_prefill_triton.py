# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Large-M prefill fusion kernels for Hyper-Connection (GatedResidual).

Active for eager prefill (M >= SGLANG_HC_PREFILL_MIN_M, default 33; never
inside CUDA-graph capture, decode, or draft-extend). Controlled by
``SGLANG_HC_PREFILL_FUSED``:
  - ``1`` / ``fp8`` (default): fused combine+norm (+ optional bo_scale),
    aligned [w_down; w_inj; 0pad] BF16 GEMM, fused silu+gate+FP8 quant, and
    fused FP8 Tensor Core ``w_up + sigmoid * normed + mean`` reusing the
    already resident ``_mix2_fp8`` / ``_hb_hc_pack`` weights (eliminates both
    the 168 MB ``up_out`` round-trip and any ``w_up_perm`` transpose copy).
  - ``bf16``: strictly BF16 math for both ``w_down_inj`` and fused
    ``w_up + sigmoid * normed + mean``.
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

HC_PREFILL_MIN_M = int(os.environ.get("SGLANG_HC_PREFILL_MIN_M", "33"))


def _parse_hc_prefill_fused_mode() -> str:
    raw = os.environ.get("SGLANG_HC_PREFILL_FUSED", "bf16").strip().lower()
    if raw in ("", "0", "off", "false", "none"):
        return "off"
    if raw == "bf16":
        return "bf16"
    return "fp8"


_HC_PREFILL_FUSED_MODE = _parse_hc_prefill_fused_mode()
_HC_PREFILL_WUP_FUSED = os.environ.get("SGLANG_HC_PREFILL_WUP_FUSED", "1").strip().lower() not in (
    "",
    "0",
    "off",
    "false",
    "none",
)
_HC_PREFILL_SPLIT_WINJ = os.environ.get("SGLANG_HC_PREFILL_SPLIT_WINJ", "1").strip().lower() not in (
    "",
    "0",
    "off",
    "false",
    "none",
)


def hc_prefill_fused_mode() -> str:
    return _HC_PREFILL_FUSED_MODE


def _hc_prefill_wup_fused_enabled() -> bool:
    return _HC_PREFILL_WUP_FUSED


def hc_prefill_split_winj_enabled() -> bool:
    return _HC_PREFILL_SPLIT_WINJ


@triton.jit
def _hc_combine_apply_norm_tiled_kernel(
    r_ptr,
    bo_ptr,
    gate_ptr,
    nw_ptr,
    r_out_ptr,
    norm_out_ptr,
    bo_scale_ptr,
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
    HAS_BO_SCALE: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    g = tl.load(gate_ptr + m * stride_gm + c).to(tl.float32)
    sg = tl.load(sh_gate_ptr + m).to(tl.float32) if HAS_SHARED else 0.0
    bo_sc = tl.load(bo_scale_ptr + m).to(tl.bfloat16).to(tl.float32) if HAS_BO_SCALE else 1.0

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
        if HAS_BO_SCALE:
            bv = (bv * bo_sc).to(tl.bfloat16).to(tl.float32)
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


@triton.jit
def _hc_combine_apply_norm_5reg_kernel(
    r_ptr,
    bo_ptr,
    gate_ptr,
    nw_ptr,
    r_out_ptr,
    norm_out_ptr,
    bo_scale_ptr,
    sh_ptr,
    sh_gate_ptr,
    winj_ptr,
    inj_part_ptr,
    stride_rm,
    stride_rc,
    stride_bom,
    stride_gm,
    stride_rom,
    stride_roc,
    stride_nom,
    stride_noc,
    stride_shm,
    stride_wij,
    stride_wic,
    stride_ipm,
    stride_ipc,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    HAS_BO_SCALE: tl.constexpr,
    HAS_WINJ: tl.constexpr,
):
    """Single-pass register-resident combine+norm (+ optional w_inj dot) for H=2560 (5 x 512)."""
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    g = tl.load(gate_ptr + m * stride_gm + c).to(tl.float32)
    sg = tl.load(sh_gate_ptr + m).to(tl.float32) if HAS_SHARED else 0.0
    bo_sc = tl.load(bo_scale_ptr + m).to(tl.bfloat16).to(tl.float32) if HAS_BO_SCALE else 1.0

    r_base = r_ptr + m * stride_rm + c * stride_rc
    bo_base = bo_ptr + m * stride_bom
    ro_base = r_out_ptr + m * stride_rom + c * stride_roc
    no_base = norm_out_ptr + m * stride_nom + c * stride_noc
    nw_base = nw_ptr + c * H
    sh_base = sh_ptr + m * stride_shm

    o0 = tl.arange(0, 512)
    o1 = o0 + 512
    o2 = o0 + 1024
    o3 = o0 + 1536
    o4 = o0 + 2048

    bv0 = tl.load(bo_base + o0).to(tl.float32)
    if HAS_BO_SCALE:
        bv0 = (bv0 * bo_sc).to(tl.bfloat16).to(tl.float32)
    if HAS_SHARED:
        bv0 = (bv0 + sg * tl.load(sh_base + o0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    rn0 = (tl.load(r_base + o0).to(tl.float32) + g * bv0).to(tl.bfloat16)
    tl.store(ro_base + o0, rn0)
    r0 = rn0.to(tl.float32)

    bv1 = tl.load(bo_base + o1).to(tl.float32)
    if HAS_BO_SCALE:
        bv1 = (bv1 * bo_sc).to(tl.bfloat16).to(tl.float32)
    if HAS_SHARED:
        bv1 = (bv1 + sg * tl.load(sh_base + o1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    rn1 = (tl.load(r_base + o1).to(tl.float32) + g * bv1).to(tl.bfloat16)
    tl.store(ro_base + o1, rn1)
    r1 = rn1.to(tl.float32)

    bv2 = tl.load(bo_base + o2).to(tl.float32)
    if HAS_BO_SCALE:
        bv2 = (bv2 * bo_sc).to(tl.bfloat16).to(tl.float32)
    if HAS_SHARED:
        bv2 = (bv2 + sg * tl.load(sh_base + o2).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    rn2 = (tl.load(r_base + o2).to(tl.float32) + g * bv2).to(tl.bfloat16)
    tl.store(ro_base + o2, rn2)
    r2 = rn2.to(tl.float32)

    bv3 = tl.load(bo_base + o3).to(tl.float32)
    if HAS_BO_SCALE:
        bv3 = (bv3 * bo_sc).to(tl.bfloat16).to(tl.float32)
    if HAS_SHARED:
        bv3 = (bv3 + sg * tl.load(sh_base + o3).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    rn3 = (tl.load(r_base + o3).to(tl.float32) + g * bv3).to(tl.bfloat16)
    tl.store(ro_base + o3, rn3)
    r3 = rn3.to(tl.float32)

    bv4 = tl.load(bo_base + o4).to(tl.float32)
    if HAS_BO_SCALE:
        bv4 = (bv4 * bo_sc).to(tl.bfloat16).to(tl.float32)
    if HAS_SHARED:
        bv4 = (bv4 + sg * tl.load(sh_base + o4).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    rn4 = (tl.load(r_base + o4).to(tl.float32) + g * bv4).to(tl.bfloat16)
    tl.store(ro_base + o4, rn4)
    r4 = rn4.to(tl.float32)

    ss = tl.sum(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4, axis=0)
    rstd = tl.rsqrt(ss / H + eps)

    nm0 = (r0 * rstd * (1.0 + tl.load(nw_base + o0).to(tl.float32))).to(tl.bfloat16)
    nm1 = (r1 * rstd * (1.0 + tl.load(nw_base + o1).to(tl.float32))).to(tl.bfloat16)
    nm2 = (r2 * rstd * (1.0 + tl.load(nw_base + o2).to(tl.float32))).to(tl.bfloat16)
    nm3 = (r3 * rstd * (1.0 + tl.load(nw_base + o3).to(tl.float32))).to(tl.bfloat16)
    nm4 = (r4 * rstd * (1.0 + tl.load(nw_base + o4).to(tl.float32))).to(tl.bfloat16)
    tl.store(no_base + o0, nm0)
    tl.store(no_base + o1, nm1)
    tl.store(no_base + o2, nm2)
    tl.store(no_base + o3, nm3)
    tl.store(no_base + o4, nm4)

    if HAS_WINJ:
        n0 = nm0.to(tl.float32)
        n1 = nm1.to(tl.float32)
        n2 = nm2.to(tl.float32)
        n3 = nm3.to(tl.float32)
        n4 = nm4.to(tl.float32)
        ip_base = inj_part_ptr + m * stride_ipm + c * stride_ipc
        for j in tl.static_range(HC):
            wj_base = winj_ptr + j * stride_wij + c * stride_wic
            acc_j = (
                n0 * tl.load(wj_base + o0).to(tl.float32)
                + n1 * tl.load(wj_base + o1).to(tl.float32)
                + n2 * tl.load(wj_base + o2).to(tl.float32)
                + n3 * tl.load(wj_base + o3).to(tl.float32)
                + n4 * tl.load(wj_base + o4).to(tl.float32)
            )
            tl.store(ip_base + j, tl.sum(acc_j, axis=0))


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
    bo_scale: Optional[torch.Tensor] = None,
    inplace_r: bool = True,
    w_inj: Optional[torch.Tensor] = None,
    inj_part_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused HC combine apply (+ optional bo_scale / shared-expert join / w_inj dot) + GroupedGemmaRMSNorm."""
    M = block_out.shape[0]
    tile = 512
    assert hidden_size % tile == 0
    r_3d = r.view(M, hc_count, hidden_size)
    r_out = r_3d if inplace_r else torch.empty_like(r_3d)
    norm_out = torch.empty_like(r_3d)
    has_shared = shared_output is not None and shared_gate is not None
    has_bo_scale = bo_scale is not None
    sh_arg = shared_output if has_shared else block_out
    sg_arg = shared_gate.contiguous().view(-1) if has_shared else gate
    bs_arg = bo_scale.contiguous().view(-1) if has_bo_scale else gate
    if hidden_size == 2560:
        has_winj = w_inj is not None and inj_part_out is not None
        winj_arg = w_inj.view(hc_count, hc_count, hidden_size) if has_winj else norm_weight
        ip_arg = inj_part_out if has_winj else gate
        _hc_combine_apply_norm_5reg_kernel[(M, hc_count)](
            r_3d,
            block_out,
            gate,
            norm_weight,
            r_out,
            norm_out,
            bs_arg,
            sh_arg,
            sg_arg,
            winj_arg,
            ip_arg,
            r_3d.stride(0),
            r_3d.stride(1),
            block_out.stride(0),
            gate.stride(0),
            r_out.stride(0),
            r_out.stride(1),
            norm_out.stride(0),
            norm_out.stride(1),
            sh_arg.stride(0),
            winj_arg.stride(0) if has_winj else 0,
            winj_arg.stride(1) if has_winj else 0,
            ip_arg.stride(0) if has_winj else 0,
            ip_arg.stride(1) if has_winj else 0,
            eps,
            H=hidden_size,
            HC=hc_count,
            HAS_SHARED=has_shared,
            HAS_BO_SCALE=has_bo_scale,
            HAS_WINJ=has_winj,
            num_warps=4,
            num_stages=1,
        )
    else:
        _hc_combine_apply_norm_tiled_kernel[(M, hc_count)](
            r_3d,
            block_out,
            gate,
            norm_weight,
            r_out,
            norm_out,
            bs_arg,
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
            HAS_BO_SCALE=has_bo_scale,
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
    bo_scale_ptr,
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
    HAS_BO_SCALE: tl.constexpr,
):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    g = tl.load(gate_ptr + m * stride_gm + c).to(tl.float32)
    sg = tl.load(sh_gate_ptr + m).to(tl.float32) if HAS_SHARED else 0.0
    bo_sc = tl.load(bo_scale_ptr + m).to(tl.bfloat16).to(tl.float32) if HAS_BO_SCALE else 1.0

    r_base = r_ptr + m * stride_rm + c * stride_rc
    bo_base = bo_ptr + m * stride_bom
    ro_base = r_out_ptr + m * stride_rom + c * stride_roc
    sh_base = sh_ptr + m * stride_shm

    offs = tl.arange(0, TILE)
    for t in tl.static_range(N_TILES):
        idx = t * TILE + offs
        rv = tl.load(r_base + idx).to(tl.float32)
        bv = tl.load(bo_base + idx).to(tl.float32)
        if HAS_BO_SCALE:
            bv = (bv * bo_sc).to(tl.bfloat16).to(tl.float32)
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
    bo_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Standalone HC combine apply using precomputed [M, hc] gate."""
    M = block_out.shape[0]
    tile = 512
    assert hidden_size % tile == 0
    r_3d = r.view(M, hc_count, hidden_size)
    r_out = torch.empty_like(r_3d)
    has_shared = shared_output is not None and shared_gate is not None
    has_bo_scale = bo_scale is not None
    sh_arg = shared_output if has_shared else block_out
    sg_arg = shared_gate.contiguous().view(-1) if has_shared else gate
    bs_arg = bo_scale.contiguous().view(-1) if has_bo_scale else gate
    _hc_combine_apply_only_kernel[(M, hc_count)](
        r_3d,
        block_out,
        gate,
        r_out,
        bs_arg,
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
        HAS_BO_SCALE=has_bo_scale,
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
    inj_part_ptr,
    stride_raw,
    stride_down,
    stride_gate,
    stride_ipm,
    stride_ipc,
    inv_hc,
    LOWRANK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    HAS_INJ: tl.constexpr,
    HAS_INJ_PART: tl.constexpr,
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

    if HAS_INJ_PART:
        c_offs = tl.arange(0, HC_PAD)
        c_mask = c_offs < HC
        inj = tl.zeros((HC_PAD,), dtype=tl.float32)
        ip_row = inj_part_ptr + m * stride_ipm
        for sc in tl.static_range(HC):
            inj += tl.load(ip_row + sc * stride_ipc + c_offs, mask=c_mask, other=0.0)
        g = 2.0 * tl.sigmoid(inj * inv_hc)
        tl.store(gate_out_ptr + m * stride_gate + c_offs, g, mask=c_mask)
    elif HAS_INJ:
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
    inj_part: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused SiLU(raw[:, :lowrank] / hc) (+ optional FP8 quant) and 2*sigmoid(inj / hc)."""
    M = raw.shape[0]
    block_r = triton.next_power_of_2(lowrank)
    hc_pad = triton.next_power_of_2(max(hc_count, 4))
    has_inj_part = inj_part is not None
    need_gate = has_inj or has_inj_part
    if out_fp8:
        down_out = torch.empty((M, lowrank), dtype=torch.float8_e4m3fn, device=raw.device)
        down_scale = torch.empty((M, 1), dtype=torch.float32, device=raw.device)
    else:
        down_out = torch.empty((M, lowrank), dtype=torch.bfloat16, device=raw.device)
        down_scale = None
    gate_out = (
        torch.empty((M, hc_count), dtype=torch.float32, device=raw.device)
        if need_gate
        else None
    )
    ds_arg = down_scale if down_scale is not None else down_out
    g_arg = gate_out if gate_out is not None else down_out
    g_stride = gate_out.stride(0) if gate_out is not None else 0
    ip_arg = inj_part if has_inj_part else down_out
    _hc_down_silu_gate_kernel[(M,)](
        raw,
        down_out,
        ds_arg,
        g_arg,
        ip_arg,
        raw.stride(0),
        down_out.stride(0),
        g_stride,
        ip_arg.stride(0) if has_inj_part else 0,
        ip_arg.stride(1) if has_inj_part else 0,
        1.0 / float(hc_count),
        LOWRANK=lowrank,
        BLOCK_R=block_r,
        HC=hc_count,
        HC_PAD=hc_pad,
        HAS_INJ=has_inj and not has_inj_part,
        HAS_INJ_PART=has_inj_part,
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
    stride_uh,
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
    u_base = up_ptr + m * stride_um + h_offs * stride_uh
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
    w_up_perm: bool = False,
) -> torch.Tensor:
    """Fused (sigmoid(up_out) * normed).mean(dim=-2) for prefill (supports permuted [M, H, HC] directly)."""
    M = normed.shape[0]
    block_h = 512
    assert hidden_size % block_h == 0
    if w_up_perm:
        up_3d = up_out.view(M, hidden_size, hc_count)
        stride_um, stride_uh, stride_uc = up_3d.stride(0), up_3d.stride(1), up_3d.stride(2)
    else:
        up_3d = up_out.view(M, hc_count, hidden_size)
        stride_um, stride_uc, stride_uh = up_3d.stride(0), up_3d.stride(1), up_3d.stride(2)
    n_3d = normed.view(M, hc_count, hidden_size)
    out = torch.empty((M, hidden_size), dtype=normed.dtype, device=normed.device)
    _hc_mix_up_gate_mean_kernel[(M, hidden_size // block_h)](
        up_3d,
        n_3d,
        out,
        stride_um,
        stride_uh,
        stride_uc,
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


@triton.jit(do_not_specialize=["M"])
def _hc_fused_wup_gate_mean_kernel(
    down_ptr,
    down_scale_ptr,
    wu_ptr,
    su_ptr,
    norm_ptr,
    out_ptr,
    M,
    stride_dm,
    stride_dr,
    stride_wun,
    stride_wur,
    stride_nm,
    stride_nc,
    stride_om,
    INV_HC: tl.constexpr,
    HC: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_R: tl.constexpr,
    IS_FP8: tl.constexpr,
    WU_PERM: tl.constexpr,
):
    """Fused (sigmoid(down @ wu.T) * normed).mean(dim=-2) — eliminates 168 MB up_out GMEM round-trip."""
    pm = tl.program_id(0).to(tl.int64)
    ph = tl.program_id(1).to(tl.int64)
    offs_m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_h = ph * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_m = offs_m < M

    ds = tl.load(down_scale_ptr + offs_m, mask=mask_m, other=1.0).to(tl.float32) if IS_FP8 else 1.0
    out_acc = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)

    for c in tl.static_range(HC):
        acc_u = tl.zeros((BLOCK_M, BLOCK_H), dtype=tl.float32)
        if WU_PERM:
            n_idx = offs_h * HC + c
        else:
            n_idx = c * H + offs_h
        for r0 in range(0, R, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R)
            d_tile = tl.load(
                down_ptr + offs_m[:, None] * stride_dm + offs_r[None, :] * stride_dr,
                mask=mask_m[:, None],
                other=0.0,
            )
            w_tile = tl.load(
                wu_ptr + n_idx[:, None] * stride_wun + offs_r[None, :] * stride_wur
            )
            acc_u = tl.dot(d_tile, tl.trans(w_tile), acc_u)
        if IS_FP8:
            su_tile = tl.load(su_ptr + n_idx).to(tl.float32)
            acc_u = acc_u * ds[:, None] * su_tile[None, :]
        n_tile = tl.load(
            norm_ptr + offs_m[:, None] * stride_nm + c * stride_nc + offs_h[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        out_acc += tl.sigmoid(acc_u) * n_tile

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_h[None, :],
        (out_acc * INV_HC).to(tl.bfloat16),
        mask=mask_m[:, None],
    )


def hc_mix_from_normed_prefill(
    normed: torch.Tensor,
    w_down_inj: torch.Tensor,
    w_up: torch.Tensor,
    lowrank: int,
    hc_count: int,
    hidden_size: int,
    has_inj: bool = True,
    w_up_fp8: Optional[Tuple[torch.Tensor, ...]] = None,
    inj_part: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run aligned [w_down; w_inj; 0pad] (or split w_down + inj_part) GEMM + fused SiLU/gate + fused w_up+gate*mean.

    Returns ``(mixed_input [M, H], inj_gate [M, hc] or None)``.
    """
    M = normed.shape[0]
    use_fp8_up = (
        w_up_fp8 is not None
        and lowrank % 16 == 0
        and (hc_count * hidden_size) % 16 == 0
    )
    can_fuse_wup = (
        _hc_prefill_wup_fused_enabled()
        and lowrank % 64 == 0
        and hidden_size % 128 == 0
        and hc_count > 0
    )
    tag = (
        ("fused_fp8_up" if use_fp8_up else "fused_bf16")
        if can_fuse_wup
        else ("fp8_up" if use_fp8_up else "bf16")
    )
    if inj_part is not None:
        tag = f"{tag}_splitwinj"
    if tag not in _HC_PREFILL_LOGGED:
        _HC_PREFILL_LOGGED.add(tag)
        base_mode = "fp8_up" if use_fp8_up else "bf16"
        logger.info(
            "[hb-prefill-fast] HC_PREFILL_FUSED active: mode=%s (%s) M=%d hc=%d H=%d lowrank=%d",
            base_mode, tag, M, hc_count, hidden_size, lowrank,
        )
    raw = torch.nn.functional.linear(normed, w_down_inj)
    down, down_scale, inj_gate = hc_down_silu_gate_prefill(
        raw, lowrank, hc_count, has_inj=has_inj, out_fp8=use_fp8_up, inj_part=inj_part
    )
    if can_fuse_wup:
        if use_fp8_up:
            if len(w_up_fp8) == 3:
                wu_mat, su, w_up_perm = w_up_fp8
            else:
                wu_mat, su = w_up_fp8
                w_up_perm = False
            ds_arg = down_scale.view(-1)
            su_arg = su.view(-1)
        else:
            wu_mat = w_up
            w_up_perm = False
            ds_arg = down
            su_arg = down
        # SM120 tuned tiles with coalesced w_tile loads:
        # small-M uses 32x64 for SM fill, large-M uses 64x64/4w/4s (FP8, 239us) or 64x128/8w/3s (BF16, 354us).
        if M <= 512:
            bm, bh, nw, ns = 32, 64, 4, 3
        elif use_fp8_up:
            bm, bh, nw, ns = 64, 64, 4, 4
        else:
            bm, bh, nw, ns = 64, 128, 8, 3
        n_3d = normed.view(M, hc_count, hidden_size)
        out = torch.empty((M, hidden_size), dtype=normed.dtype, device=normed.device)
        grid = (triton.cdiv(M, bm), hidden_size // bh)
        _hc_fused_wup_gate_mean_kernel[grid](
            down,
            ds_arg,
            wu_mat,
            su_arg,
            n_3d,
            out,
            M,
            down.stride(0),
            down.stride(1),
            wu_mat.stride(0),
            wu_mat.stride(1),
            n_3d.stride(0),
            n_3d.stride(1),
            out.stride(0),
            INV_HC=1.0 / float(hc_count),
            HC=hc_count,
            H=hidden_size,
            R=lowrank,
            BLOCK_M=bm,
            BLOCK_H=bh,
            BLOCK_R=64,
            IS_FP8=use_fp8_up,
            WU_PERM=w_up_perm,
            num_warps=nw,
            num_stages=ns,
        )
        return out, inj_gate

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
    else:
        up_out = torch.nn.functional.linear(down, w_up)
        w_up_perm = False
    mixed = hc_mix_up_gate_mean_prefill(
        up_out, normed, hc_count, hidden_size, w_up_perm=w_up_perm
    )
    return mixed, inj_gate
