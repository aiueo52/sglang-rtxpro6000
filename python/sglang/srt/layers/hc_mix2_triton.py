# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Non-persistent HC per-branch norm + low-rank mix for decode-size batches.

The persistent variant in ``hc_fused_triton`` serializes the down projection,
a grid barrier, and the up projection inside one launch, so at M<=16 neither
weight stream ever runs at full rate. This module splits the same math into
three independent launches, each of which streams one thing:

* K0 (grid = M * hc) -- one CTA per (row, branch): the sum of squares, the
  ``inv_rms`` it implies, the bf16 ``normed`` row chunk, and a slice of the
  fp32 split-K workspace cleared for K1's atomics. Folding the clear in here
  is what keeps the graph free of a separate memset node. Two optional stages
  ride along on the branch slice this CTA already owns: ``FUSE_APPLY`` runs
  the *previous* HC boundary's combine apply as a prologue (``x_ptr`` is then
  the output residual, ``apply_resid_ptr`` the input one) and ``FUSE_GATE``
  dots ``normed`` against the inject weight as an epilogue, leaving the gate
  partials the *next* boundary's apply needs.
* K1 (grid = k_groups x n_blocks) -- ``BLOCK_G`` chunks of ``BLOCK_K`` columns
  against the matching ``w_down`` tile, accumulated in registers and pushed to
  ``t_raw`` with one device-scope atomic per CTA.
* K2 (grid = j_blocks) -- ``silu(t_raw / hc)`` rounded to bf16, one ``tl.dot``
  per r-chunk against ``w_up``, then the sigmoid-gated mean over the hc
  branches.

``stats_mode`` picks where the norm happens. "norm" (the default, above) is the
fastest measured: K1 reading a materialized ``normed`` keeps its tile in the
dot's own layout, which is worth more than the extra 327 KB round trip. "stats"
has K0 emit only ``inv_rms`` and K1 normalize on the fly; "redundant" drops K0
entirely and makes every K1 CTA re-read its whole 2560-wide branch, which is
far slower at M=16. See bench/hc_mix2 for the numbers.

A CTA's whole column range must lie inside one branch, hence the
``hs % (BLOCK_K * BLOCK_G) == 0`` requirement: one ``inv_rms`` per row suffices.

The two mix weights (6.5 MB each in bf16) are the whole cost of K1 and K2 at
decode widths, so they can be carried as fp8 e4m3 with one fp32 scale per output
row (``quantize_hc_mix2_weights_fp8``); K1 scales its fp32 partial by the per-n
scale before the atomic add and K2 scales the finished accumulator by the per-j
scale, both exact w.r.t. the split. ``SGLANG_HC_MIX2_FP8=1`` turns it on in
``GatedResidual``; ``normed`` is unaffected (bit-identical) either way.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.triton_pdl import PDL, pdl_trigger, pdl_wait

logger = logging.getLogger(__name__)
_HC_MIX2_MAX_ROWS = int(os.environ.get("SGLANG_HC_MIX2_MAX_ROWS", "16"))
if not 16 <= _HC_MIX2_MAX_ROWS <= 128:
    raise ValueError("SGLANG_HC_MIX2_MAX_ROWS must be in [16, 128]")
_HC_MIX2_LOGGED_WIDE: set[int] = set()
_LOGGED_HC_GATE_K1 = False
_SM120_HC_CUDA = int(os.environ.get("SGLANG_SM120_HC_MIX2_CUDA", "0"))
_SM120_HC_K2_MAX_M = int(os.environ.get("SGLANG_SM120_HC_K2_MAX_M", "16"))
_SM120_HC_FUSED_K1K2 = os.environ.get("SGLANG_SM120_HC_FUSED_K1K2", "0").lower() in (
    "1", "true", "yes", "on"
)
_SM120_HC_FUSED_K1K2_MAX_M = min(
    16, max(1, int(os.environ.get("SGLANG_SM120_HC_FUSED_K1K2_MAX_M", "8") or "8"))
)
_LOGGED_SM120_HC_CUDA = False
_LOGGED_SM120_HC_FUSED = False
_LOGGED_HC_UP_PERM = False


class HCMix2Config(msgspec.Struct, frozen=True):
    """Launch geometry for the three kernels; swept by bench/hc_mix2."""

    # K1: BLOCK_K must divide hs so a chunk never straddles two branches.
    block_n: int = 16
    block_k: int = 128
    block_g: int = 2
    block_s: int = 512
    down_warps: int = 8
    down_stages: int = 2
    # K2
    block_j: int = 16
    block_r: int = 64
    up_warps: int = 4
    up_stages: int = 4
    # K0 mode: "stats" writes inv_rms only, "norm" also materializes normed so
    # K1 reads it back, "redundant" drops K0 (K1 recomputes the branch
    # statistics per CTA) and zeroes the workspace with a memset instead.
    stats_mode: str = "norm"
    stats_block: int = 4096
    stats_warps: int = 8


# FP8 (e4m3) weights halve the bytes each K1/K2 tile streams, so the geometry
# that was bandwidth-optimal for bf16 is not optimal here. Swept with
# bench/hc_mix2/bench_hc_mix2_fp8.py --sweep down/up (CUPTI medians, 82 weight
# copies = 512 MB working set, RTX PRO 6000 Blackwell Max-Q):
#
#   K1  bf16 default tile (16,128,2,w8,s2) on fp8 weights   5.31 us
#       [64, 128] x 4 k-groups, 8 warps, 4 stages           3.81 us   <- pinned
#   K2  the bf16 tile is still the winner (16, 64, w4, s4)  4.64 us
#
# The wide n block is what fp8 buys: the same 2 KB tile now spans 64 lowrank
# columns instead of 16, so K1 needs a quarter of the CTAs and each one keeps
# four k-chunks in flight.
_FP8_BASE = HCMix2Config(
    block_n=64,
    block_k=128,
    block_g=4,
    down_warps=8,
    down_stages=4,
    block_j=16,
    block_r=64,
    up_warps=4,
    up_stages=4,
)


def _env_config(
    default: HCMix2Config | None = None, prefix: str = "SGLANG_HC_MIX2_"
) -> HCMix2Config:
    def _int(name: str, value: int) -> int:
        return int(os.environ.get(prefix + name, str(value)))

    if default is None:
        default = HCMix2Config()
    return HCMix2Config(
        block_n=_int("BLOCK_N", default.block_n),
        block_k=_int("BLOCK_K", default.block_k),
        block_g=_int("BLOCK_G", default.block_g),
        block_s=_int("BLOCK_S", default.block_s),
        down_warps=_int("DOWN_WARPS", default.down_warps),
        down_stages=_int("DOWN_STAGES", default.down_stages),
        block_j=_int("BLOCK_J", default.block_j),
        block_r=_int("BLOCK_R", default.block_r),
        up_warps=_int("UP_WARPS", default.up_warps),
        up_stages=_int("UP_STAGES", default.up_stages),
        stats_mode=os.environ.get(prefix + "STATS_MODE", default.stats_mode),
        stats_block=_int("STATS_BLOCK", default.stats_block),
        stats_warps=_int("STATS_WARPS", default.stats_warps),
    )


_DEFAULT_CONFIG = _env_config()
# `SGLANG_HC_MIX2_FP8_BLOCK_N` etc. override the fp8 geometry only; the bare
# `SGLANG_HC_MIX2_FP8` flag (read in hyperconnection.py) turns the path on.
_DEFAULT_CONFIG_FP8 = _env_config(_FP8_BASE, "SGLANG_HC_MIX2_FP8_")

@triton.jit
def _hc_branch_stats_kernel(
    x_ptr,
    norm_w_ptr,
    inv_rms_ptr,
    normed_ptr,
    t_raw_ptr,
    inject_w_ptr,
    gate_partials_ptr,
    apply_resid_ptr,
    apply_block_ptr,
    apply_part_ptr,
    apply_shared_ptr,
    apply_sgate_ptr,
    num_tasks,
    zero_span,
    K,
    HS,
    eps,
    HC: tl.constexpr,
    BLOCK_S: tl.constexpr,
    ZERO_BLOCK: tl.constexpr,
    WRITE_NORMED: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    FUSE_GATE: tl.constexpr,
    FUSE_APPLY: tl.constexpr,
    FUSE_SHARED: tl.constexpr,
    PREV_SPLITS: tl.constexpr,
    ZERO_GATE_PARTIALS: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(0)
    m = pid // HC
    c = pid % HC
    base = m * K + c * HS
    offs = tl.arange(0, BLOCK_S)
    # `x` is the previous kernel's output; nothing above this point touches
    # memory, so the CTAs can be scheduled while that kernel drains.
    pdl_wait(USE_PDL)

    if SINGLE_TILE:
        # One branch fits in one tile: issue the x and weight loads together so
        # the weight latency overlaps the sum-of-squares reduction instead of
        # starting a second dependent round trip after it.
        mask_s = offs < HS
        if FUSE_APPLY:
            # Previous boundary's HC combine apply (SGLANG_HC_APPLY_MIX_FUSED):
            # this CTA owns branch `c` of the row, which is exactly the slice
            # the apply would write, so form the new residual here and keep it
            # in registers instead of storing it and reading it back.
            if FUSE_SHARED:
                # R6's shared-expert join (`routed + gate * shared`) rides in
                # the same prologue at the layer->layer boundary. The three row
                # loads are issued *before* the gate reduction here: with the
                # shared row there are three of them and the reduction's own
                # chain of scalar loads is long enough that leaving them behind
                # it costs 0.18 us a launch at M=16 (measured; the two-load
                # `else` below keeps R7's original order, which measures the
                # same either way).
                y = tl.load(
                    apply_block_ptr + m * HS + offs, mask=mask_s, other=0.0
                ).to(tl.float32)
                sh = tl.load(
                    apply_shared_ptr + m * HS + offs, mask=mask_s, other=0.0
                ).to(tl.float32)
                g = tl.load(apply_sgate_ptr + m)
                r = tl.load(
                    apply_resid_ptr + base + offs, mask=mask_s, other=0.0
                ).to(tl.float32)
                total = 0.0
                for ps in tl.static_range(PREV_SPLITS):
                    total += tl.load(
                        apply_part_ptr + (m * PREV_SPLITS + ps) * HC + c
                    )
                a = 2.0 / (1.0 + tl.exp(-total / HC))
                # Round the sum back to the storage dtype first: that
                # reproduces the bf16 store `fused_gate_sigmoid_mul_add` would
                # have made before the combine read it, which is what
                # `hc_combine_apply`'s `kUseShared` path does too.
                y = (y + g * sh).to(x_ptr.dtype.element_ty).to(tl.float32)
            else:
                total = 0.0
                for ps in tl.static_range(PREV_SPLITS):
                    total += tl.load(
                        apply_part_ptr + (m * PREV_SPLITS + ps) * HC + c
                    )
                a = 2.0 / (1.0 + tl.exp(-total / HC))
                y = tl.load(
                    apply_block_ptr + m * HS + offs, mask=mask_s, other=0.0
                ).to(tl.float32)
                r = tl.load(
                    apply_resid_ptr + base + offs, mask=mask_s, other=0.0
                ).to(tl.float32)
            xb = (r + a * y).to(x_ptr.dtype.element_ty)
            tl.store(x_ptr + base + offs, xb, mask=mask_s)
            x = xb.to(tl.float32)
        else:
            x = tl.load(x_ptr + base + offs, mask=mask_s, other=0.0).to(tl.float32)
        if WRITE_NORMED:
            w = tl.load(norm_w_ptr + c * HS + offs, mask=mask_s, other=0.0).to(
                tl.float32
            )
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / HS + eps)
        tl.store(inv_rms_ptr + pid, inv_rms)
        if WRITE_NORMED:
            nrm = (x * inv_rms * (1.0 + w)).to(normed_ptr.dtype.element_ty)
            tl.store(normed_ptr + base + offs, nrm, mask=mask_s)
            if FUSE_GATE:
                # HC-combine gate epilogue (SGLANG_HC_GATE_EARLY): this CTA
                # already holds branch `c` of the normed row, so the branch's
                # slice of each of the HC inject-weight rows is dotted here and
                # left as one partial per (row, branch, gate). The apply stage
                # after the block sums the HC partials; the standalone gate
                # kernel is then never launched.
                nrm32 = nrm.to(tl.float32)
                for cc in tl.static_range(HC):
                    gw = tl.load(
                        inject_w_ptr + cc * K + c * HS + offs,
                        mask=mask_s,
                        other=0.0,
                    ).to(tl.float32)
                    tl.store(
                        gate_partials_ptr + pid * HC + cc,
                        tl.sum(nrm32 * gw, axis=0),
                    )
    else:
        # FUSE_APPLY / FUSE_GATE are gated to the single-tile shape by the
        # launcher, so this branch stays the plain statistics pass.
        acc = tl.zeros((BLOCK_S,), dtype=tl.float32)
        for s0 in range(0, HS, BLOCK_S):
            s = s0 + offs
            x = tl.load(x_ptr + base + s, mask=s < HS, other=0.0).to(tl.float32)
            acc += x * x
        inv_rms = tl.rsqrt(tl.sum(acc, axis=0) / HS + eps)
        tl.store(inv_rms_ptr + pid, inv_rms)
        if WRITE_NORMED:
            for s0 in range(0, HS, BLOCK_S):
                s = s0 + offs
                mask_s = s < HS
                x = tl.load(x_ptr + base + s, mask=mask_s, other=0.0).to(tl.float32)
                w = tl.load(norm_w_ptr + c * HS + s, mask=mask_s, other=0.0).to(
                    tl.float32
                )
                tl.store(
                    normed_ptr + base + s,
                    (x * inv_rms * (1.0 + w)).to(normed_ptr.dtype.element_ty),
                    mask=mask_s,
                )

    offs_z = tl.arange(0, ZERO_BLOCK)
    for z0 in range(pid * ZERO_BLOCK, zero_span, num_tasks * ZERO_BLOCK):
        idx = z0 + offs_z
        tl.store(t_raw_ptr + idx, 0.0, mask=idx < zero_span)
    if ZERO_GATE_PARTIALS:
        for cc in tl.static_range(HC):
            tl.store(gate_partials_ptr + pid * HC + cc, 0.0)
    # K1 atomically accumulates into t_raw (and gate_partials when FUSE_GATE_K1);
    # its own gdc_wait keeps its stores behind this clear.
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_down_kernel(
    x_ptr,
    norm_w_ptr,
    w_down_ptr,
    inv_rms_ptr,
    normed_ptr,
    t_raw_ptr,
    s_down_ptr,
    inject_w_ptr,
    gate_partials_ptr,
    num_rows,
    K,
    HS,
    LOWRANK,
    eps,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_S: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    REDUNDANT_STATS: tl.constexpr,
    READ_NORMED: tl.constexpr,
    W_FP8: tl.constexpr,
    FUSE_GATE_K1: tl.constexpr = False,
    LOWRANK_BLOCKS: tl.constexpr = 5,
    USE_PDL: tl.constexpr = False,
):
    kg = tl.program_id(0)
    nb = tl.program_id(1)
    pdl_wait(USE_PDL)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    k0 = kg * (BLOCK_K * BLOCK_G)
    c = k0 // HS
    branch_base = c * HS
    offs_k = tl.arange(0, BLOCK_K)

    if FUSE_GATE_K1 and nb == LOWRANK_BLOCKS:
        offs_g = tl.arange(0, 16)
        mask_g = offs_g < HC
        acc_g = tl.zeros((ROWS, 16), dtype=tl.float32)
        for g in tl.range(0, BLOCK_G, num_stages=NUM_STAGES):
            k = k0 + g * BLOCK_K + offs_k
            normed = tl.load(
                normed_ptr + offs_m[:, None] * K + k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            gw = tl.load(
                inject_w_ptr + offs_g[:, None] * K + k[None, :],
                mask=mask_g[:, None],
                other=0.0,
            )
            acc_g = tl.dot(normed, tl.trans(gw), acc_g)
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
        pdl_trigger(USE_PDL)
        return

    if READ_NORMED:
        pass
    elif REDUNDANT_STATS:
        offs_s = tl.arange(0, BLOCK_S)
        acc_sq = tl.zeros((ROWS,), dtype=tl.float32)
        for s0 in range(0, HS, BLOCK_S):
            s = s0 + offs_s
            xs = tl.load(
                x_ptr + offs_m[:, None] * K + (branch_base + s)[None, :],
                mask=mask_m[:, None] & (s < HS)[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_sq += tl.sum(xs * xs, axis=1)
        inv_rms = tl.rsqrt(acc_sq / HS + eps)
    else:
        inv_rms = tl.load(inv_rms_ptr + offs_m * HC + c, mask=mask_m, other=1.0)

    n = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = n < LOWRANK
    acc = tl.zeros((ROWS, BLOCK_N), dtype=tl.float32)
    for g in tl.range(0, BLOCK_G, num_stages=NUM_STAGES):
        k = k0 + g * BLOCK_K + offs_k
        if READ_NORMED:
            normed = tl.load(
                normed_ptr + offs_m[:, None] * K + k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
        else:
            x = tl.load(
                x_ptr + offs_m[:, None] * K + k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(norm_w_ptr + k).to(tl.float32)
            normed = (x * inv_rms[:, None] * (1.0 + w[None, :])).to(
                x_ptr.dtype.element_ty
            )
            if nb == 0:
                tl.store(
                    normed_ptr + offs_m[:, None] * K + k[None, :],
                    normed,
                    mask=mask_m[:, None],
                )
        w_down = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :], mask=mask_n[:, None], other=0.0
        )
        if W_FP8:
            acc = tl.dot(normed, tl.trans(w_down.to(tl.bfloat16)), acc)
        else:
            acc = tl.dot(normed, tl.trans(w_down), acc)
    if W_FP8:
        # One fp32 scale per output row n. The split-K partials are summed with
        # atomics, and scaling is linear, so applying it here is exact.
        acc = acc * tl.load(s_down_ptr + n, mask=mask_n, other=0.0)[None, :]
    tl.atomic_add(
        t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
        sem="relaxed",
        scope="gpu",
    )
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_up_kernel(
    normed_ptr,
    w_up_ptr,
    t_raw_ptr,
    out_ptr,
    s_up_ptr,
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
    W_FP8: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    jb = tl.program_id(0)
    pdl_wait(USE_PDL)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    offs_j = tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    j = jb * BLOCK_J + offs_j
    mask_j = j < HS
    cj = tl.reshape(offs_c[:, None] * HS + j[None, :], (HC * BLOCK_J,))
    mask_cj = tl.reshape(
        tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
    )

    acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
    offs_r = tl.arange(0, BLOCK_R)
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
            w_up_ptr + cj[:, None] * LOWRANK + r[None, :],
            mask=mask_cj[:, None] & mask_r[None, :],
            other=0.0,
        )
        if W_FP8:
            acc = tl.dot(t, tl.trans(w.to(tl.bfloat16)), acc)
        else:
            acc = tl.dot(t, tl.trans(w), acc)

    if W_FP8:
        # One fp32 scale per output column (the flattened c*HS + j row of w_up);
        # the whole r reduction for that column lives in this CTA, so scaling the
        # finished accumulator is exact.
        acc = acc * tl.load(s_up_ptr + cj, mask=mask_cj, other=0.0)[None, :]
    gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
    xg = tl.load(
        normed_ptr
        + offs_m[:, None, None] * K
        + offs_c[None, :, None] * HS
        + j[None, None, :],
        mask=mask_m[:, None, None] & mask_j[None, None, :],
        other=0.0,
    ).to(tl.float32)
    out = tl.sum(gate * xg, axis=1) * inv_hc
    tl.store(
        out_ptr + offs_m[:, None] * HS + j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_j[None, :],
    )
    pdl_trigger(USE_PDL)


@triton.jit
def _hc_up_perm_kernel(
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
    W_FP8: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    jb = tl.program_id(0)
    pdl_wait(USE_PDL)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows
    offs_j = tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    j = jb * BLOCK_J + offs_j
    mask_j = j < HS
    jc = jb * (BLOCK_J * HC) + tl.arange(0, BLOCK_J * HC)
    mask_jc = jc < (HS * HC)

    acc = tl.zeros((ROWS, BLOCK_J * HC), dtype=tl.float32)
    offs_r = tl.arange(0, BLOCK_R)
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
        if W_FP8:
            acc = tl.dot(t, tl.trans(w.to(tl.bfloat16)), acc)
        else:
            acc = tl.dot(t, tl.trans(w), acc)

    if W_FP8:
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
    pdl_trigger(USE_PDL)


def quantize_hc_mix2_weights_fp8(
    w_down: torch.Tensor, w_up: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-output-row FP8 E4M3 quantization of the mix2 weights.

    Mirrors ``hc_mix_triton.quantize_hc_mix_weights_fp8`` but takes ``w_up`` in
    the natural ``[hc * hs, lowrank]`` nn.Linear layout the three-kernel path
    reads (no permute/pad). Returns ``(w_down_fp8[320, K], s_down[320],
    w_up_fp8[K, 320], s_up[K])`` with fp32 scales.
    """

    def _q(w: torch.Tensor):
        wf = w.float()
        amax = wf.abs().amax(dim=1).clamp(min=1e-12)
        scale = amax / 448.0
        q = (wf / scale[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q.contiguous(), scale.contiguous()

    wd, sd = _q(w_down)
    wu, su = _q(w_up)
    return wd, sd, wu, su


def dequantize_hc_mix2_weight(w_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """bf16 view of an fp8 mix2 weight (for the prefill / fallback GEMM paths)."""
    return (w_fp8.float() * scale[:, None]).to(torch.bfloat16)


def hc_norm_mix2_supported(
    hyper_input: torch.Tensor,
    norm_w: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    config: HCMix2Config | None = None,
) -> bool:
    if config is None:
        config = (
            _DEFAULT_CONFIG_FP8
            if w_down.dtype == torch.float8_e4m3fn
            else _DEFAULT_CONFIG
        )
    if not (
        hyper_input.is_cuda
        and hyper_input.dim() == 2
        and hyper_input.dtype == torch.bfloat16
        and 1 <= hyper_input.shape[0] <= _HC_MIX2_MAX_ROWS
        and hyper_input.shape[1] == hc * hs
        and hyper_input.is_contiguous()
        and hs % (config.block_k * config.block_g) == 0
        and w_down.shape[0] % config.block_n == 0
    ):
        return False
    if not (
        norm_w.is_cuda
        and norm_w.device == hyper_input.device
        and norm_w.dtype == torch.bfloat16
        and norm_w.is_contiguous()
    ):
        return False
    # The mix weights are either both bf16 or both fp8 e4m3 (weight-only, with
    # per-output-row fp32 scales supplied by the caller).
    w_dtype = w_down.dtype
    if w_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return False
    return all(
        w.is_cuda
        and w.device == hyper_input.device
        and w.dtype == w_dtype
        and w.is_contiguous()
        for w in (w_down, w_up)
    )


def hc_apply_norm_mix2_supported(
    hs: int,
    w_down: torch.Tensor,
    config: HCMix2Config | None = None,
) -> bool:
    """Whether `hc_norm_mix2` can absorb the previous boundary's combine apply.

    K0 must exist (not the "redundant" stats mode) and one branch must fit in
    one tile, which is what lets the applied row stay in registers.
    """
    if config is None:
        config = (
            _DEFAULT_CONFIG_FP8
            if w_down.dtype in (torch.float8_e4m3fn, torch.uint8)
            else _DEFAULT_CONFIG
        )
    return config.stats_mode != "redundant" and config.stats_block >= hs


def hc_norm_mix2(
    hyper_input: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    config: HCMix2Config | None = None,
    s_down: torch.Tensor | None = None,
    s_up: torch.Tensor | None = None,
    inject_weight: torch.Tensor | None = None,
    apply_inputs: tuple | None = None,
    *,
    after_normed: Callable[[torch.Tensor], None] | None = None,
    hb_pack: tuple | None = None,
    gate_in_k1: bool = False,
    w_up_permuted: bool = False,
    is_draft: bool = False,
    fused_gate_partials: torch.Tensor | None = None,
    allow_sm120_hc: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-branch Gemma RMSNorm followed by the gated low-rank mix.

    Returns ``(mixed[M, hs], normed[M, hc * hs])`` in the input dtype. ``t_raw``
    is accumulated with device-scope atomics, so the summation order of the
    down projection is not reproducible across launches.

    ``w_down``/``w_up`` may be fp8 e4m3 (weight-only), in which case ``s_down``
    (one fp32 scale per lowrank row) and ``s_up`` (one per hc*hs row) are
    required; ``normed`` is bit-identical to the bf16 path either way.

    ``inject_weight`` adds the next combine's gate to K0 and makes the return
    ``(mixed, normed, gate_partials[M, hc, hc])``. ``apply_inputs`` is
    ``(block_output, gate_partials)`` -- or ``(block_output, gate_partials,
    shared_output, shared_gate)`` to fold R6's shared-expert join in -- of the
    *previous* boundary: K0 then applies that combine to ``hyper_input`` first,
    and the return grows to ``(mixed, normed, gate_partials, applied)`` where
    ``applied`` is the combined residual. Check
    `hc_apply_norm_mix2_supported` before passing it.

    ``after_normed(normed)`` is called right after the launch that completes
    ``normed`` (K0 in the "norm" stats mode, K1 otherwise), so a caller can
    fork work that only reads it onto another stream.
    """
    w_fp8 = (hb_pack is None) and (w_down.dtype == torch.float8_e4m3fn)
    if config is None:
        config = _DEFAULT_CONFIG_FP8 if (w_fp8 or hb_pack is not None) else _DEFAULT_CONFIG
    if hb_pack is not None:
        lowrank = hb_pack[1].shape[0]
    else:
        if w_fp8:
            assert s_down is not None and s_up is not None
            assert w_up.dtype == torch.float8_e4m3fn
        else:
            # W_FP8 is a constexpr, so the scale loads are not even traced on the
            # bf16 path; pass the weights themselves rather than allocating a dummy
            # buffer here (an allocation inside a CUDA-graph capture would come from
            # the graph's private pool).
            s_down, s_up = w_down, w_up
        lowrank = w_down.shape[0]
    rows, k = hyper_input.shape
    device = hyper_input.device
    if rows > 64:
        # Seamless 64-row chunking for M=65..128 (e.g. minigun32 c=32 S=2 M=96):
        # keeps SMEM within 64-row budget while retaining fused k1_nvfp4_k2_fp8 + FUSE_GATE_K1.
        mixed_all = torch.empty((rows, hs), dtype=hyper_input.dtype, device=device)
        normed_all = torch.empty_like(hyper_input)
        gate_all = None
        applied_all = torch.empty_like(hyper_input) if apply_inputs is not None else None
        for m0 in range(0, rows, 64):
            m1 = min(rows, m0 + 64)
            app_slice = (
                tuple(t[m0:m1] if t is not None else None for t in apply_inputs)
                if apply_inputs is not None
                else None
            )
            res = hc_norm_mix2(
                hyper_input[m0:m1],
                norm_w,
                eps,
                w_down,
                w_up,
                hc,
                hs,
                config=config,
                s_down=s_down,
                s_up=s_up,
                inject_weight=inject_weight,
                apply_inputs=app_slice,
                after_normed=None,
                hb_pack=hb_pack,
                gate_in_k1=gate_in_k1,
                w_up_permuted=w_up_permuted,
                is_draft=is_draft,
                fused_gate_partials=None,
                allow_sm120_hc=allow_sm120_hc,
            )
            mixed_all[m0:m1].copy_(res[0])
            normed_all[m0:m1].copy_(res[1])
            if len(res) >= 3 and res[2] is not None:
                if gate_all is None:
                    gate_all = torch.empty((rows, *res[2].shape[1:]), dtype=res[2].dtype, device=device)
                gate_all[m0:m1].copy_(res[2])
            if len(res) >= 4 and res[3] is not None and applied_all is not None:
                applied_all[m0:m1].copy_(res[3])
        if after_normed is not None:
            after_normed(normed_all)
        if apply_inputs is not None:
            return mixed_all, normed_all, gate_all, applied_all
        if inject_weight is not None:
            return mixed_all, normed_all, gate_all
        return mixed_all, normed_all
    rows_pad = 16 if rows <= 16 else (32 if rows <= 32 else 64)
    if rows > 16 and rows not in _HC_MIX2_LOGGED_WIDE:
        _HC_MIX2_LOGGED_WIDE.add(rows)
        print(
            f"[hb-hc-mix2] active wide-M: rows={rows} rows_pad={rows_pad} "
            f"w_fp8={w_fp8} hb_pack={hb_pack is not None} apply={apply_inputs is not None}",
            flush=True,
        )

    mixed = torch.empty((rows, hs), dtype=hyper_input.dtype, device=device)
    redundant_stats = config.stats_mode == "redundant"
    read_normed = config.stats_mode == "norm"
    single_tile = config.stats_block >= hs
    fuse_apply = apply_inputs is not None and not redundant_stats and single_tile
    if fuse_apply:
        # `hyper_input` is the *previous* boundary's residual: K0 runs that
        # boundary's combine apply on it and writes the result to `applied`,
        # which is this boundary's hyper input and the tensor the next combine
        # reads back. Nothing else re-reads the row in between.
        prev_block_output, prev_partials = apply_inputs[0], apply_inputs[1]
        prev_shared = apply_inputs[2] if len(apply_inputs) > 2 else None
        prev_sgate = apply_inputs[3] if len(apply_inputs) > 3 else None
        prev_splits = prev_partials.shape[1]
        applied = torch.empty_like(hyper_input)
    else:
        prev_block_output = prev_partials = hyper_input
        prev_shared = prev_sgate = None
        prev_splits = 1
        applied = None
    fuse_shared = fuse_apply and prev_shared is not None
    if fuse_shared:
        assert prev_sgate is not None
    else:
        # FUSE_SHARED is a constexpr, so these loads are never traced; pass a
        # live tensor rather than allocating a dummy inside a graph capture.
        prev_shared = prev_sgate = hyper_input
    if apply_inputs is not None and not fuse_apply:
        # The caller must have checked `hc_apply_norm_mix2_supported`; running
        # the mix on the un-applied row would be silently wrong.
        raise RuntimeError("hc_norm_mix2: this config cannot absorb the apply")
    x_for_mix = applied if fuse_apply else hyper_input
    _fused_k1k2_mode = (
        hb_pack[0]
        if (
            hb_pack is not None
            and hb_pack[0] in ("k1_nvfp4_k2_fp8", "nvfp4_perm", "k1_nvfp4_k2_mxfp6")
        )
        else ""
    )
    _use_sm120_fused_k1k2 = (
        allow_sm120_hc
        and bool(_fused_k1k2_mode)
        and _SM120_HC_FUSED_K1K2
        and not is_draft
        and hc == 4
        and hs == 2560
        and lowrank == 320
        and 1 <= rows <= _SM120_HC_FUSED_K1K2_MAX_M
        and not redundant_stats
        and read_normed
        and single_tile
        and hyper_input.dtype == torch.bfloat16
    )
    _piggyback_gate_fused = (
        _use_sm120_fused_k1k2
        and inject_weight is not None
        and fused_gate_partials is not None
    )
    fuse_gate_k1 = (
        gate_in_k1
        and not _use_sm120_fused_k1k2
        and not (is_draft and rows == 1)
        and (
            hb_pack is None
            or hb_pack[0] == "k1_nvfp4_k2_fp8"
            or (hb_pack[0] == "fp8_perm" and rows > 1)
        )
        and inject_weight is not None
        and not redundant_stats
        and read_normed
        and single_tile
        and hc <= 16
    )
    fuse_gate = (
        not fuse_gate_k1
        and not _piggyback_gate_fused
        and inject_weight is not None
        and not redundant_stats
        and read_normed
        and single_tile
    )
    gate_partials = (
        fused_gate_partials
        if _piggyback_gate_fused
        else (
            torch.empty((rows, hc, hc), dtype=torch.float32, device=device)
            if (fuse_gate or fuse_gate_k1)
            else None
        )
    )
    if fuse_gate_k1:
        global _LOGGED_HC_GATE_K1
        if not _LOGGED_HC_GATE_K1:
            _LOGGED_HC_GATE_K1 = True
            logger.info("[hb-normal-exact] HC Mix2 K1-fused combine gate active (grid +1 N-block)")
    if w_up_permuted and hb_pack is None:
        global _LOGGED_HC_UP_PERM
        if not _LOGGED_HC_UP_PERM:
            _LOGGED_HC_UP_PERM = True
            logger.info("[hb-normal-exact] HC Mix2 K2 pre-permuted w_up [HS,HC,LOWRANK] active")
    normed = torch.empty_like(hyper_input)
    if (
        is_draft
        and rows == 1
        and hc == 4
        and hs == 2560
        and lowrank == 320
        and not redundant_stats
        and read_normed
        and single_tile
        and not fuse_gate_k1
        and (
            (hb_pack is not None and hb_pack[0] in ("k1_nvfp4_k2_fp8", "fp8_perm"))
            or (hb_pack is None and w_fp8)
        )
    ):
        from sglang.srt.speculative.sm120_draft_fast import (
            DRAFT_HC_K1_RPC,
            DRAFT_HC_K2_JPC,
            SM120_DRAFT_HC,
            SM120_DRAFT_PDL,
            load_sm120_draft_fast,
        )

        if SM120_DRAFT_HC:
            ext = load_sm120_draft_fast()
            if ext is not None:
                pdl_on = SM120_DRAFT_PDL and bool(PDL)
                inv_rms = torch.empty((1, hc), dtype=torch.float32, device=device)
                t_act = torch.empty((lowrank,), dtype=torch.bfloat16, device=device)
                ext.run_hc_k0_stats_m1(
                    hyper_input,
                    norm_w,
                    applied if fuse_apply else None,
                    normed,
                    inv_rms,
                    inject_weight if fuse_gate else None,
                    gate_partials if fuse_gate else None,
                    prev_block_output if fuse_apply else None,
                    prev_partials if fuse_apply else None,
                    prev_shared if fuse_shared else None,
                    prev_sgate if fuse_shared else None,
                    float(eps),
                    pdl_on,
                )
                if after_normed is not None:
                    after_normed(normed)
                if hb_pack is not None and hb_pack[0] == "k1_nvfp4_k2_fp8":
                    ext.run_hc_mix_nvfp4_k2_fp8_m1(
                        normed,
                        hb_pack[1],
                        hb_pack[2],
                        hb_pack[3],
                        hb_pack[4],
                        hb_pack[5],
                        t_act,
                        mixed,
                        DRAFT_HC_K1_RPC,
                        DRAFT_HC_K2_JPC,
                        pdl_on,
                    )
                elif hb_pack is not None and hb_pack[0] == "fp8_perm":
                    ext.run_hc_mix_fp8_m1(
                        normed,
                        hb_pack[1],
                        hb_pack[2],
                        hb_pack[3],
                        hb_pack[4],
                        t_act,
                        mixed,
                        True,
                        DRAFT_HC_K1_RPC,
                        DRAFT_HC_K2_JPC,
                        pdl_on,
                    )
                else:
                    ext.run_hc_mix_fp8_m1(
                        normed,
                        w_down,
                        s_down,
                        w_up,
                        s_up,
                        t_act,
                        mixed,
                        bool(w_up_permuted),
                        DRAFT_HC_K1_RPC,
                        DRAFT_HC_K2_JPC,
                        pdl_on,
                    )
                if apply_inputs is not None:
                    return mixed, normed, gate_partials, applied
                if inject_weight is not None:
                    return mixed, normed, gate_partials
                return mixed, normed
    _is_mxfp6_pack = hb_pack is not None and hb_pack[0] == "k1_nvfp4_k2_mxfp6"
    _use_sm120_hc = (
        allow_sm120_hc
        and (_SM120_HC_CUDA > 0 or _is_mxfp6_pack or _use_sm120_fused_k1k2)
        and hc == 4
        and hs == 2560
        and lowrank == 320
        and 1 <= rows <= (32 if _is_mxfp6_pack else max(_SM120_HC_K2_MAX_M, _SM120_HC_FUSED_K1K2_MAX_M if _use_sm120_fused_k1k2 else 0))
        and not redundant_stats
        and read_normed
        and single_tile
        and hyper_input.dtype == torch.bfloat16
    )
    _use_sm120_k0 = _use_sm120_hc and _SM120_HC_CUDA in (1, 2)
    _use_sm120_k1 = (
        _use_sm120_hc
        and not _use_sm120_fused_k1k2
        and _SM120_HC_CUDA == 2
        and not fuse_gate_k1
        and rows <= 8
        and hb_pack is not None
        and hb_pack[0] in ("k1_nvfp4_k2_fp8", "k1_nvfp4_k2_mxfp6")
    )
    _dk = None
    if _use_sm120_hc:
        from sglang.srt.layers.quantization import sm120_decode_kernels as _dk
        global _LOGGED_SM120_HC_CUDA
        if not _LOGGED_SM120_HC_CUDA and not torch.cuda.is_current_stream_capturing():
            _LOGGED_SM120_HC_CUDA = True
            logger.info(
                "[hb-v4-sub5ms] SM120 CUDA HC Mix2 active (mode=%d, k0_cuda=%s, k1_cuda_m<=8=%s, k2_cuda=True)",
                _SM120_HC_CUDA,
                _use_sm120_k0,
                _SM120_HC_CUDA == 2,
            )

    if redundant_stats:
        # No K0 to fold the clear into, so the graph carries a 20 KB memset.
        t_raw = torch.zeros((rows_pad, lowrank), dtype=torch.float32, device=device)
        inv_rms = t_raw
    else:
        t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
        inv_rms = torch.empty((rows_pad, hc), dtype=torch.float32, device=device)
        if _use_sm120_k0 and not fuse_gate_k1 and _dk is not None:
            _dk.sm120_hc_k0(
                x_for_mix,
                norm_w,
                inv_rms,
                normed,
                t_raw,
                inject_weight if fuse_gate else normed,
                gate_partials if fuse_gate else t_raw,
                hyper_input,
                prev_block_output,
                prev_partials,
                prev_shared,
                prev_sgate,
                num_rows=rows,
                lowrank=lowrank,
                prev_splits=prev_splits,
                eps=eps,
                fuse_apply=fuse_apply,
                fuse_shared=fuse_shared,
                fuse_gate=fuse_gate,
                zero_traw=not _use_sm120_k1,
            )
        else:
            num_tasks = rows * hc
            zero_span = rows * lowrank
            _hc_branch_stats_kernel[(num_tasks,)](
                x_for_mix,
                norm_w,
                inv_rms,
                normed,
                t_raw,
                inject_weight if fuse_gate else normed,
                gate_partials if (fuse_gate or fuse_gate_k1) else t_raw,
                hyper_input,
                prev_block_output,
                prev_partials,
                prev_shared,
                prev_sgate,
                num_tasks,
                zero_span,
                k,
                hs,
                eps,
                HC=hc,
                BLOCK_S=config.stats_block,
                ZERO_BLOCK=max(64, triton.next_power_of_2(zero_span // num_tasks)),
                WRITE_NORMED=read_normed,
                SINGLE_TILE=single_tile,
                FUSE_GATE=fuse_gate,
                FUSE_APPLY=fuse_apply,
                FUSE_SHARED=fuse_shared,
                PREV_SPLITS=prev_splits,
                ZERO_GATE_PARTIALS=fuse_gate_k1,
                USE_PDL=PDL,
                launch_pdl=PDL,
                num_warps=config.stats_warps,
            )
        if after_normed is not None and read_normed:
            after_normed(normed)

    if hb_pack is not None:
        from sglang.srt.layers.quantization.hb_1k_kernels import (
            _hc_down_fp8_m1_kernel,
            _hc_down_nvfp4_kernel,
            _hc_up_fp8_perm_kernel,
            _hc_up_nvfp4_perm_kernel,
        )
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import NVFP4_GEMV_PTX

        hb_mode = hb_pack[0]
        down_stages = min(config.down_stages, 2) if rows_pad >= 64 else config.down_stages
        up_stages = 3 if rows_pad >= 64 else 4
        if _use_sm120_fused_k1k2 and _dk is not None:
            global _LOGGED_SM120_HC_FUSED
            if not _LOGGED_SM120_HC_FUSED and not torch.cuda.is_current_stream_capturing():
                _LOGGED_SM120_HC_FUSED = True
                logger.info(
                    "[hb-v5-4ms] 1-Launch Fused HC K1+K2+Gate active (mode=%s, piggyback_gate=%s, max_m=%d)",
                    hb_mode,
                    _piggyback_gate_fused,
                    _SM120_HC_FUSED_K1K2_MAX_M,
                )
            _inj = inject_weight if _piggyback_gate_fused else None
            _gp = fused_gate_partials if _piggyback_gate_fused else None
            if hb_mode == "k1_nvfp4_k2_fp8":
                _, wd_q, wd_bs, wd_gs, wu_p, su_p = hb_pack
                _dk.sm120_hc_k1_k2_fused_fp8(
                    normed, wd_q, wd_bs, wd_gs, wu_p, su_p, mixed,
                    inject_w=_inj, gate_partials=_gp, hs=hs, inv_hc=1.0 / hc,
                )
            elif hb_mode == "nvfp4_perm":
                _, wd_q, wd_bs, wd_gs, wu_q, wu_bs, wu_gs = hb_pack
                _dk.sm120_hc_k1_k2_fused_nvfp4(
                    normed, wd_q, wd_bs, wd_gs, wu_q, wu_bs, wu_gs, mixed,
                    inject_w=_inj, gate_partials=_gp, hs=hs, inv_hc=1.0 / hc,
                )
            elif hb_mode == "k1_nvfp4_k2_mxfp6":
                _, wd_q, wd_bs, wd_gs, wu_q4, wu_q2, wu_sf = hb_pack
                _dk.sm120_hc_k1_k2_fused_mxfp6(
                    normed, wd_q, wd_bs, wd_gs, wu_q4, wu_q2, wu_sf, mixed,
                    inject_w=_inj, gate_partials=_gp, hs=hs, inv_hc=1.0 / hc,
                )
            if apply_inputs is not None:
                return mixed, normed, gate_partials, applied
            if inject_weight is not None:
                return mixed, normed, gate_partials
            return mixed, normed
        _t_act_cuda = None
        if hb_mode == "fp8_perm":
            wd_p, sd_p, wu_p, su_p = hb_pack[1], hb_pack[2], hb_pack[3], hb_pack[4]
            if rows == 1:
                _hc_down_fp8_m1_kernel[(k // 512, lowrank // 16)](
                    normed,
                    wd_p,
                    sd_p,
                    t_raw,
                    k,
                    lowrank,
                    BLOCK_N=16,
                    BLOCK_K=256,
                    BLOCK_G=2,
                    NUM_STAGES=3,
                    USE_PDL=PDL,
                    launch_pdl=PDL,
                    num_warps=4,
                )
            else:
                lowrank_blocks_p = triton.cdiv(lowrank, config.block_n)
                _hc_down_kernel[
                    (
                        k // (config.block_k * config.block_g),
                        lowrank_blocks_p + (1 if fuse_gate_k1 else 0),
                    )
                ](
                    x_for_mix,
                    norm_w,
                    wd_p,
                    inv_rms,
                    normed,
                    t_raw,
                    sd_p,
                    inject_weight if fuse_gate_k1 else normed,
                    gate_partials if fuse_gate_k1 else t_raw,
                    rows,
                    k,
                    hs,
                    lowrank,
                    eps,
                    ROWS=rows_pad,
                    HC=hc,
                    BLOCK_N=config.block_n,
                    BLOCK_K=config.block_k,
                    BLOCK_G=config.block_g,
                    BLOCK_S=config.block_s,
                    NUM_STAGES=down_stages,
                    REDUNDANT_STATS=redundant_stats,
                    READ_NORMED=read_normed,
                    W_FP8=True,
                    FUSE_GATE_K1=fuse_gate_k1,
                    LOWRANK_BLOCKS=lowrank_blocks_p,
                    USE_PDL=PDL,
                    launch_pdl=PDL,
                    num_warps=config.down_warps,
                )
        else:
            wd_q, wd_bs, wd_gs = hb_pack[1], hb_pack[2], hb_pack[3]
            lowrank_blocks_nv = triton.cdiv(lowrank, 64)
            nv_grid = (k // 512, lowrank_blocks_nv + (1 if fuse_gate_k1 else 0))
            if _use_sm120_k1 and _dk is not None:
                _t_act_cuda = _dk.sm120_hc_k1_nvfp4(
                    normed, wd_q, wd_bs, wd_gs, inv_hc=1.0 / hc
                )
            elif rows == 1:
                _t_act_cuda = None
                # 100 (+20 gate) CTAs (1 wave on 188 SMs) + BLOCK_K=512 (exact 32B scale sector)
                _hc_down_nvfp4_kernel[nv_grid](
                    normed,
                    wd_q,
                    wd_bs.view(torch.float8_e4m3fn),
                    wd_gs,
                    t_raw,
                    inject_weight if fuse_gate_k1 else normed,
                    gate_partials if fuse_gate_k1 else t_raw,
                    rows,
                    k,
                    hs,
                    lowrank,
                    wd_q.stride(0),
                    wd_bs.stride(0),
                    ROWS=1,
                    HC=hc,
                    BLOCK_N=64,
                    BLOCK_K=512,
                    BLOCK_G=1,
                    NUM_STAGES=2,
                    USE_DOT=False,
                    USE_PTX=NVFP4_GEMV_PTX,
                    FUSE_GATE_K1=fuse_gate_k1,
                    LOWRANK_BLOCKS=lowrank_blocks_nv,
                    USE_PDL=PDL,
                    launch_pdl=PDL,
                    num_warps=8,
                )
            else:
                # For ROWS=64, use BLOCK_K=256 x BLOCK_G=2 (still 512 K/CTA -> same grid) to stay well under 99 KiB SMEM.
                nv_bk, nv_bg = (256, 2) if rows_pad >= 64 else (512, 1)
                _hc_down_nvfp4_kernel[nv_grid](
                    normed,
                    wd_q,
                    wd_bs.view(torch.float8_e4m3fn),
                    wd_gs,
                    t_raw,
                    inject_weight if fuse_gate_k1 else normed,
                    gate_partials if fuse_gate_k1 else t_raw,
                    rows,
                    k,
                    hs,
                    lowrank,
                    wd_q.stride(0),
                    wd_bs.stride(0),
                    ROWS=rows_pad,
                    HC=hc,
                    BLOCK_N=64,
                    BLOCK_K=nv_bk,
                    BLOCK_G=nv_bg,
                    NUM_STAGES=2,
                    USE_DOT=True,
                    USE_PTX=NVFP4_GEMV_PTX,
                    FUSE_GATE_K1=fuse_gate_k1,
                    LOWRANK_BLOCKS=lowrank_blocks_nv,
                    USE_PDL=PDL,
                    launch_pdl=PDL,
                    num_warps=8,
                )
        if after_normed is not None and not read_normed:
            after_normed(normed)
        if hb_mode in ("fp8_perm", "k1_nvfp4_k2_fp8"):
            wu_p, su_p = (
                (hb_pack[3], hb_pack[4])
                if hb_mode == "fp8_perm"
                else (hb_pack[4], hb_pack[5])
            )
            if _use_sm120_hc and _dk is not None:
                _t_k2_in = _t_act_cuda if (_use_sm120_k1 and _t_act_cuda is not None) else t_raw
                _dk.sm120_hc_k2_fp8_perm(
                    normed,
                    wu_p,
                    _t_k2_in,
                    su_p,
                    mixed,
                    hs=hs,
                    inv_hc=1.0 / hc,
                    warps_per_cta=4,
                    t_raw_f32=(_t_k2_in.dtype == torch.float32),
                )
            else:
                # USE_DOT=True (ROWS=16) is faster even at M=1 (3.98 vs 4.58 us on SM120)
                _hc_up_fp8_perm_kernel[(triton.cdiv(hs, 16),)](
                    normed,
                    wu_p,
                    t_raw,
                    mixed,
                    su_p,
                    rows,
                    k,
                    hs,
                    lowrank,
                    1.0 / hc,
                    ROWS=rows_pad,
                    HC=hc,
                    BLOCK_J=16,
                    BLOCK_R=64,
                    NUM_STAGES=up_stages,
                    USE_DOT=True,
                    USE_PDL=PDL,
                    launch_pdl=PDL,
                    num_warps=4,
                )
        elif hb_mode == "k1_nvfp4_k2_mxfp6":
            wu_q4, wu_q2, wu_sf = hb_pack[4], hb_pack[5], hb_pack[6]
            _t_k2_in = _t_act_cuda if (_use_sm120_k1 and _t_act_cuda is not None) else t_raw
            if _dk is None:
                from sglang.srt.layers.quantization import sm120_decode_kernels as _dk
            _dk.sm120_hc_k2_mxfp6_perm(
                normed,
                wu_q4,
                wu_q2,
                wu_sf,
                _t_k2_in,
                mixed,
                hs=hs,
                inv_hc=1.0 / hc,
                warps_per_cta=4,
                t_raw_f32=(_t_k2_in.dtype == torch.float32),
            )
        else:
            wu_q, wu_bs, wu_gs = hb_pack[4], hb_pack[5], hb_pack[6]
            if _use_sm120_hc and _dk is not None:
                _t_k2_in = _t_act_cuda if (_use_sm120_k1 and _t_act_cuda is not None) else t_raw
                _dk.sm120_hc_k2_nvfp4_perm(
                    normed,
                    wu_q,
                    wu_bs,
                    wu_gs,
                    _t_k2_in,
                    mixed,
                    hs=hs,
                    inv_hc=1.0 / hc,
                    warps_per_cta=4,
                    t_raw_f32=(_t_k2_in.dtype == torch.float32),
                )
            else:
                _hc_up_nvfp4_perm_kernel[(triton.cdiv(hs, 16),)](
                    normed,
                    wu_q,
                    wu_bs.view(torch.float8_e4m3fn),
                    wu_gs,
                    t_raw,
                    mixed,
                    rows,
                    k,
                    hs,
                    lowrank,
                    wu_q.stride(0),
                    wu_bs.stride(0),
                    1.0 / hc,
                    ROWS=1 if rows == 1 else rows_pad,
                    HC=hc,
                    BLOCK_J=16,
                    BLOCK_R=64,
                    NUM_STAGES=3,
                    USE_DOT=rows > 1,
                    USE_PTX=NVFP4_GEMV_PTX,
                    USE_PDL=PDL,
                    launch_pdl=PDL,
                    num_warps=4,
                )
        if apply_inputs is not None:
            return mixed, normed, gate_partials, applied
        if inject_weight is not None:
            return mixed, normed, gate_partials
        return mixed, normed

    lowrank_blocks = triton.cdiv(lowrank, config.block_n)
    down_stages_std = min(config.down_stages, 2) if rows_pad >= 64 else config.down_stages
    up_stages_std = min(config.up_stages, 3) if rows_pad >= 64 else config.up_stages
    _hc_down_kernel[
        (k // (config.block_k * config.block_g), lowrank_blocks + (1 if fuse_gate_k1 else 0))
    ](
        x_for_mix,
        norm_w,
        w_down,
        inv_rms,
        normed,
        t_raw,
        s_down,
        inject_weight if fuse_gate_k1 else normed,
        gate_partials if fuse_gate_k1 else t_raw,
        rows,
        k,
        hs,
        lowrank,
        eps,
        ROWS=rows_pad,
        HC=hc,
        BLOCK_N=config.block_n,
        BLOCK_K=config.block_k,
        BLOCK_G=config.block_g,
        BLOCK_S=config.block_s,
        NUM_STAGES=down_stages_std,
        REDUNDANT_STATS=redundant_stats,
        READ_NORMED=read_normed,
        W_FP8=w_fp8,
        FUSE_GATE_K1=fuse_gate_k1,
        LOWRANK_BLOCKS=lowrank_blocks,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=config.down_warps,
    )
    if after_normed is not None and not read_normed:
        after_normed(normed)

    if w_up_permuted:
        if _use_sm120_hc and w_fp8 and _dk is not None:
            _dk.sm120_hc_k2_fp8_perm(
                normed,
                w_up,
                t_raw,
                s_up,
                mixed,
                hs=hs,
                inv_hc=1.0 / hc,
                warps_per_cta=4,
                t_raw_f32=True,
            )
        else:
            _hc_up_perm_kernel[(triton.cdiv(hs, config.block_j),)](
                normed,
                w_up,
                t_raw,
                mixed,
                s_up,
                rows,
                k,
                hs,
                lowrank,
                1.0 / hc,
                ROWS=rows_pad,
                HC=hc,
                BLOCK_J=config.block_j,
                BLOCK_R=config.block_r,
                NUM_STAGES=up_stages_std,
                W_FP8=w_fp8,
                USE_PDL=PDL,
                launch_pdl=PDL,
                num_warps=8 if w_fp8 else config.up_warps,
            )
    else:
        _hc_up_kernel[(triton.cdiv(hs, config.block_j),)](
            normed,
            w_up,
            t_raw,
            mixed,
            s_up,
            rows,
            k,
            hs,
            lowrank,
            1.0 / hc,
            ROWS=rows_pad,
            HC=hc,
            BLOCK_J=config.block_j,
            BLOCK_R=config.block_r,
            NUM_STAGES=up_stages_std,
            W_FP8=w_fp8,
            USE_PDL=PDL,
            launch_pdl=PDL,
            num_warps=config.up_warps,
        )
    if apply_inputs is not None:
        return mixed, normed, gate_partials, applied
    if inject_weight is not None:
        return mixed, normed, gate_partials
    return mixed, normed
