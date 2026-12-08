# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Blackwell SM120 Triton kernels for Looped Qwen4-Exp (`hyperloop`).

Zero-sync, CUDA-graph-safe kernels eliminating cuBLAS small-M gaps and intermediate
residual materializations in `LoopedQwen4Runtime`:
  1. `triton_grouped_rms_unit`: 1-launch per-stream unit RMSNorm (+ optional RMS).
  2. `triton_dual_shrink`: 1-launch dual A-projection for `HCPreFoldedWorkspaceEntry`.
  3. `triton_workspace_crosspass_apply`: 1-launch fused `WorkspaceEntry` + `CrossPassMixer[0]`.
  4. `triton_combine_crosspass_apply`: 1-launch fused `_PendingHCCombine` + `CrossPassMixer`.
  5. `triton_crosspass_apply`: 1-launch fused `x * scale_x + h @ mix_bg`.
  6. `triton_lora_shrink` / `triton_lora_expand_add` / `triton_lora_expand_silu_mul`:
     split-K shrink + multi-slice / split-dest expand-add (and fused SiLU+mul for
     `shared_expert.gate_up_proj`) replacing 300+ small-M cuBLAS calls per step.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.triton_pdl import PDL, pdl_trigger, pdl_wait

_LORA_WS_FLOATS = 65536
_LORA_WS_COUNTERS = 16
# Keyed by (device_index, scratch_slot) so concurrent alt_stream / main_stream
# LoRA launches never alias scratch space and CUDA graph capture never caches
# transient capture-stream pointers or graph-pool-allocated counters.
_LORA_WS: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _current_lora_slot() -> int:
    try:
        from sglang.srt.layers.quantization import w8a16_gemv as _w8

        return int(getattr(_w8, "_SLOT", 0))
    except Exception:
        return 0


def _lora_workspace_slot(device: torch.device, slot: int) -> Tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else (
        torch.cuda.current_device() if device.type == "cuda" else 0
    )
    key = (int(dev_idx), int(slot))
    entry = _LORA_WS.get(key)
    if entry is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "LoRA split-K workspace missed during CUDA graph capture; call prealloc(device) first"
            )
        ws = torch.empty(_LORA_WS_FLOATS, dtype=torch.float32, device=device)
        cnt = torch.zeros(_LORA_WS_COUNTERS, dtype=torch.int32, device=device)
        entry = (ws, cnt)
        _LORA_WS[key] = entry
    return entry


def prealloc(device: torch.device) -> None:
    """Preallocate LoRA split-K workspaces for all scratch slots before CUDA graph capture."""
    for slot in (0, 1, 2):
        _lora_workspace_slot(device, slot)


def _lora_workspace(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    return _lora_workspace_slot(device, _current_lora_slot())


def _m_pad(m: int) -> int:
    if m <= 1:
        return 1
    if m <= 16:
        return 16
    if m <= 32:
        return 32
    return 64


def _pick_splits(n_kb: int, max_splits: int) -> int:
    cap = min(max_splits, max(1, n_kb))
    for d in range(cap, 0, -1):
        if n_kb % d == 0:
            return d
    return cap


# ---------------------------------------------------------------------------
# 1. Grouped per-stream unit RMSNorm (WorkspaceEntry / CrossPassMixer inputs)
# ---------------------------------------------------------------------------


@triton.jit
def _grouped_rms_unit_kernel(
    x_ptr,
    unit_ptr,
    rms_ptr,
    stride_xm,
    stride_um,
    stride_rm,
    eps,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    WRITE_RMS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    m = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_S)
    mask = offs < D
    pdl_wait(USE_PDL)
    xf = tl.load(x_ptr + m * stride_xm + c * D + offs, mask=mask, other=0.0).to(tl.float32)
    ms = tl.sum(xf * xf, axis=0) / D + eps
    inv_rms = tl.rsqrt(ms)
    unit = (xf * inv_rms).to(unit_ptr.dtype.element_ty)
    tl.store(unit_ptr + m * stride_um + c * D + offs, unit, mask=mask)
    if WRITE_RMS:
        rms_val = (ms * inv_rms).to(rms_ptr.dtype.element_ty)
        rms_vec = tl.zeros((BLOCK_S,), dtype=rms_ptr.dtype.element_ty) + rms_val
        tl.store(rms_ptr + m * stride_rm + c * D + offs, rms_vec, mask=mask)
    pdl_trigger(USE_PDL)


def triton_grouped_rms_unit(
    x: torch.Tensor,
    hc_count: int,
    eps: float,
    *,
    out_dtype: torch.dtype,
    return_rms: bool = False,
):
    x_2d = x.reshape(-1, x.shape[-1])
    m, total_d = x_2d.shape
    d = total_d // hc_count
    block_s = triton.next_power_of_2(d)
    unit = torch.empty(x.shape, dtype=out_dtype, device=x.device)
    unit_2d = unit.view(m, total_d)
    if return_rms:
        rms = torch.empty(x.shape, dtype=out_dtype, device=x.device)
        rms_2d = rms.view(m, total_d)
    else:
        rms = None
        rms_2d = unit_2d
    if m == 0:
        return (unit, rms) if return_rms else unit
    _grouped_rms_unit_kernel[(m, hc_count)](
        x_2d,
        unit_2d,
        rms_2d,
        x_2d.stride(0),
        unit_2d.stride(0),
        rms_2d.stride(0),
        float(eps),
        D=d,
        BLOCK_S=block_s,
        WRITE_RMS=return_rms,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=8,
    )
    return (unit, rms) if return_rms else unit


# ---------------------------------------------------------------------------
# 2. CrossPassMixer & WorkspaceEntry fused kernels
# ---------------------------------------------------------------------------


@triton.jit
def _combine_crosspass_apply_kernel(
    x_ptr,
    y_ptr,
    part_ptr,
    sh_ptr,
    sg_ptr,
    sx_ptr,
    h_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    R,
    stride_xm,
    stride_ym,
    stride_shm,
    stride_hm,
    stride_wn,
    stride_om,
    HC: tl.constexpr,
    HS: tl.constexpr,
    HAS_COMBINE: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    PREV_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    M_PAD: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_r = tl.arange(0, BLOCK_R)

    pdl_wait(USE_PDL)
    if USE_DOT:
        offs_m = tl.arange(0, M_PAD)
        m_mask = offs_m < M
        acc = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
        for r0 in range(0, R, BLOCK_R):
            r = r0 + offs_r
            r_mask = r < R
            ht = tl.load(
                h_ptr + offs_m[:, None] * stride_hm + r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            wt = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(ht, tl.trans(wt), acc)
    else:
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for r0 in range(0, R, BLOCK_R):
            r = r0 + offs_r
            r_mask = r < R
            hv = tl.load(h_ptr + r, mask=r_mask, other=0.0).to(tl.float32)
            wt = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(wt * hv[None, :], axis=1)

    sx = tl.load(sx_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)

    if HAS_COMBINE:
        branch = (pid_n * BLOCK_N) // HS
        col_in_branch = (pid_n * BLOCK_N) % HS + tl.arange(0, BLOCK_N)
        c_mask = col_in_branch < HS
        if USE_DOT:
            total = tl.zeros((M_PAD,), dtype=tl.float32)
            for ps in tl.static_range(PREV_SPLITS):
                total += tl.load(
                    part_ptr + (offs_m * PREV_SPLITS + ps) * HC + branch,
                    mask=m_mask,
                    other=0.0,
                )
            a = 2.0 / (1.0 + tl.exp(-total / HC))
            r_val = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :],
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            y_val = tl.load(
                y_ptr + offs_m[:, None] * stride_ym + col_in_branch[None, :],
                mask=m_mask[:, None] & c_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_SHARED:
                sh_val = tl.load(
                    sh_ptr + offs_m[:, None] * stride_shm + col_in_branch[None, :],
                    mask=m_mask[:, None] & c_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                sg_val = tl.load(sg_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
                y_val = (y_val + sg_val[:, None] * sh_val).to(tl.bfloat16).to(tl.float32)
            x_comb = (r_val + a[:, None] * y_val).to(tl.bfloat16).to(tl.float32)
            out = (x_comb * sx[None, :]).to(tl.bfloat16).to(tl.float32) + acc
            tl.store(
                out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
                out.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
        else:
            total = 0.0
            for ps in tl.static_range(PREV_SPLITS):
                total += tl.load(part_ptr + ps * HC + branch)
            a = 2.0 / (1.0 + tl.exp(-total / HC))
            r_val = tl.load(x_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            y_val = tl.load(y_ptr + col_in_branch, mask=c_mask, other=0.0).to(tl.float32)
            if HAS_SHARED:
                sh_val = tl.load(sh_ptr + col_in_branch, mask=c_mask, other=0.0).to(tl.float32)
                sg_val = tl.load(sg_ptr).to(tl.float32)
                y_val = (y_val + sg_val * sh_val).to(tl.bfloat16).to(tl.float32)
            x_comb = (r_val + a * y_val).to(tl.bfloat16).to(tl.float32)
            out = (x_comb * sx).to(tl.bfloat16).to(tl.float32) + acc
            tl.store(out_ptr + offs_n, out.to(out_ptr.dtype.element_ty), mask=n_mask)
    else:
        if USE_DOT:
            x_val = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :],
                mask=m_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            out = (x_val * sx[None, :]).to(tl.bfloat16).to(tl.float32) + acc
            tl.store(
                out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
                out.to(out_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )
        else:
            x_val = tl.load(x_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
            out = (x_val * sx).to(tl.bfloat16).to(tl.float32) + acc
            tl.store(out_ptr + offs_n, out.to(out_ptr.dtype.element_ty), mask=n_mask)
    pdl_trigger(USE_PDL)


def triton_crosspass_apply(
    x_2d: torch.Tensor,
    scale_x: torch.Tensor,
    h_2d: torch.Tensor,
    mix_bg_nk: torch.Tensor,
) -> torch.Tensor:
    m, n = x_2d.shape
    r = h_2d.shape[1]
    out = torch.empty_like(x_2d)
    if m == 0:
        return out
    use_dot = m > 1
    m_pad = _m_pad(m)
    block_n = 64
    block_r = 64 if r > 32 else (32 if r > 16 else 16)
    _combine_crosspass_apply_kernel[(triton.cdiv(n, block_n),)](
        x_2d,
        x_2d,
        x_2d,
        x_2d,
        x_2d,
        scale_x,
        h_2d,
        mix_bg_nk,
        out,
        m,
        n,
        r,
        x_2d.stride(0),
        1,
        1,
        h_2d.stride(0),
        mix_bg_nk.stride(0),
        out.stride(0),
        HC=1,
        HS=n,
        HAS_COMBINE=False,
        HAS_SHARED=False,
        PREV_SPLITS=1,
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        M_PAD=m_pad,
        USE_DOT=use_dot,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=4,
        num_stages=3,
    )
    return out


def triton_combine_crosspass_apply(
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    gate_partials: torch.Tensor,
    shared_output: Optional[torch.Tensor],
    shared_gate: Optional[torch.Tensor],
    scale_x: torch.Tensor,
    h_2d: torch.Tensor,
    mix_bg_nk: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    m, n = hyper_input.shape
    r = h_2d.shape[1]
    out = torch.empty_like(hyper_input)
    if m == 0:
        return out
    has_shared = shared_output is not None and shared_gate is not None
    sh_arg = shared_output if has_shared else block_output
    sg_arg = shared_gate if has_shared else gate_partials
    use_dot = m > 1
    m_pad = _m_pad(m)
    block_n = 64
    block_r = 64 if r > 32 else (32 if r > 16 else 16)
    _combine_crosspass_apply_kernel[(triton.cdiv(n, block_n),)](
        hyper_input,
        block_output,
        gate_partials,
        sh_arg,
        sg_arg,
        scale_x,
        h_2d,
        mix_bg_nk,
        out,
        m,
        n,
        r,
        hyper_input.stride(0),
        block_output.stride(0),
        sh_arg.stride(0),
        h_2d.stride(0),
        mix_bg_nk.stride(0),
        out.stride(0),
        HC=hc_count,
        HS=hidden_size,
        HAS_COMBINE=True,
        HAS_SHARED=has_shared,
        PREV_SPLITS=int(gate_partials.shape[1]),
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        M_PAD=m_pad,
        USE_DOT=use_dot,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=4,
        num_stages=3,
    )
    return out


@triton.jit
def _dual_shrink_kernel(
    x0_ptr,
    w0_ptr,
    x1_ptr,
    w1_ptr,
    y_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    R,
    K,
    stride_x0m,
    stride_x1m,
    stride_w0r,
    stride_w1r,
    stride_ym,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
    M_PAD: tl.constexpr,
    SPLITS: tl.constexpr,
    EVEN_K: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid_r = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_k = tl.arange(0, BLOCK_K)
    r_mask = offs_r < R

    pdl_wait(USE_PDL)
    if USE_DOT:
        offs_m = tl.arange(0, M_PAD)
        m_mask = offs_m < M
        acc = tl.zeros((M_PAD, BLOCK_R), dtype=tl.float32)
        for k0 in range(pid_k * BLOCK_K, K, SPLITS * BLOCK_K):
            kk = k0 + offs_k
            k_ok = True if EVEN_K else (kk < K)
            w0 = tl.load(
                w0_ptr + offs_r[:, None] * stride_w0r + kk[None, :],
                mask=r_mask[:, None] & (True if EVEN_K else k_ok[None, :]),
                other=0.0,
            )
            x0 = tl.load(
                x0_ptr + offs_m[:, None] * stride_x0m + kk[None, :],
                mask=m_mask[:, None] & (True if EVEN_K else k_ok[None, :]),
                other=0.0,
            )
            acc = tl.dot(x0, tl.trans(w0), acc)
            w1 = tl.load(
                w1_ptr + offs_r[:, None] * stride_w1r + kk[None, :],
                mask=r_mask[:, None] & (True if EVEN_K else k_ok[None, :]),
                other=0.0,
            )
            x1 = tl.load(
                x1_ptr + offs_m[:, None] * stride_x1m + kk[None, :],
                mask=m_mask[:, None] & (True if EVEN_K else k_ok[None, :]),
                other=0.0,
            )
            acc = tl.dot(x1, tl.trans(w1), acc)
    else:
        offs_m = tl.arange(0, 1)
        m_mask = offs_m < M
        acc = tl.zeros((1, BLOCK_R), dtype=tl.float32)
        for k0 in range(pid_k * BLOCK_K, K, SPLITS * BLOCK_K):
            kk = k0 + offs_k
            k_ok = True if EVEN_K else (kk < K)
            w0 = tl.load(
                w0_ptr + offs_r[:, None] * stride_w0r + kk[None, :],
                mask=r_mask[:, None] & (True if EVEN_K else k_ok[None, :]),
                other=0.0,
            ).to(tl.float32)
            x0v = tl.load(x0_ptr + kk, mask=True if EVEN_K else k_ok, other=0.0).to(tl.float32)
            acc += tl.sum(w0 * x0v[None, :], axis=1)[None, :]
            w1 = tl.load(
                w1_ptr + offs_r[:, None] * stride_w1r + kk[None, :],
                mask=r_mask[:, None] & (True if EVEN_K else k_ok[None, :]),
                other=0.0,
            ).to(tl.float32)
            x1v = tl.load(x1_ptr + kk, mask=True if EVEN_K else k_ok, other=0.0).to(tl.float32)
            acc += tl.sum(w1 * x1v[None, :], axis=1)[None, :]

    if SPLITS == 1:
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_r[None, :],
            acc.to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None] & r_mask[None, :],
        )
        pdl_trigger(USE_PDL)
        return

    slot = offs_m[:, None] * BLOCK_R + tl.arange(0, BLOCK_R)[None, :]
    base = ws_ptr + (pid_r * SPLITS) * (M_PAD * BLOCK_R)
    tl.store(base + pid_k * (M_PAD * BLOCK_R) + slot, acc, cache_modifier=".cg")
    tl.debug_barrier()
    done = tl.atomic_add(cnt_ptr + pid_r, 1, sem="acq_rel", scope="gpu")
    if done == SPLITS - 1:
        tot = tl.zeros((M_PAD, BLOCK_R), dtype=tl.float32)
        for s in tl.static_range(SPLITS):
            tot += tl.load(base + s * (M_PAD * BLOCK_R) + slot, cache_modifier=".cg")
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_r[None, :],
            tot.to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None] & r_mask[None, :],
        )
        tl.store(cnt_ptr + pid_r, 0, cache_modifier=".cg")
    tl.debug_barrier()
    pdl_trigger(USE_PDL)


def triton_dual_shrink(
    x0_2d: torch.Tensor,
    w0_nk: torch.Tensor,
    x1_2d: torch.Tensor,
    w1_nk: torch.Tensor,
) -> torch.Tensor:
    m, k = x0_2d.shape
    r = w0_nk.shape[0]
    out = torch.empty((m, r), dtype=x0_2d.dtype, device=x0_2d.device)
    if m == 0:
        return out
    use_dot = m > 1
    m_pad = _m_pad(m)
    block_r = 64 if r >= 64 else max(16, triton.next_power_of_2(r))
    r_blocks = triton.cdiv(r, block_r)
    block_k = 128 if k >= 128 else 64
    n_kb = triton.cdiv(k, block_k)
    max_sp = min(_LORA_WS_COUNTERS, _LORA_WS_FLOATS // max(1, r_blocks * m_pad * block_r))
    splits = _pick_splits(n_kb, min(16, max(1, max_sp)))
    if r_blocks > _LORA_WS_COUNTERS:
        splits = 1
    ws, cnt = _lora_workspace(x0_2d.device)
    _dual_shrink_kernel[(r_blocks, splits)](
        x0_2d,
        w0_nk,
        x1_2d,
        w1_nk,
        out,
        ws,
        cnt,
        m,
        r,
        k,
        x0_2d.stride(0),
        x1_2d.stride(0),
        w0_nk.stride(0),
        w1_nk.stride(0),
        out.stride(0),
        BLOCK_R=block_r,
        BLOCK_K=block_k,
        M_PAD=m_pad,
        SPLITS=splits,
        EVEN_K=(k % block_k == 0),
        USE_DOT=use_dot,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=4,
        num_stages=3,
    )
    return out


@triton.jit
def _workspace_crosspass_apply_kernel(
    a_ptr,
    su_ptr,
    ar_ptr,
    one_m_gs_ptr,
    gs_ns_ptr,
    he_ptr,
    we_ptr,
    sx_ptr,
    hm_ptr,
    wm_ptr,
    out_ptr,
    M,
    N,
    RE,
    RM,
    stride_am,
    stride_sum,
    stride_arm,
    stride_hem,
    stride_wen,
    stride_hmm,
    stride_wmn,
    stride_om,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    M_PAD: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N
    offs_r = tl.arange(0, BLOCK_R)

    pdl_wait(USE_PDL)
    if USE_DOT:
        offs_m = tl.arange(0, M_PAD)
        m_mask = offs_m < M
        acc_e = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
        for r0 in range(0, RE, BLOCK_R):
            r = r0 + offs_r
            r_mask = r < RE
            ht = tl.load(
                he_ptr + offs_m[:, None] * stride_hem + r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            wt = tl.load(
                we_ptr + offs_n[:, None] * stride_wen + r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            acc_e = tl.dot(ht, tl.trans(wt), acc_e)
        acc_m = tl.zeros((M_PAD, BLOCK_N), dtype=tl.float32)
        for r0 in range(0, RM, BLOCK_R):
            r = r0 + offs_r
            r_mask = r < RM
            ht = tl.load(
                hm_ptr + offs_m[:, None] * stride_hmm + r[None, :],
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            wt = tl.load(
                wm_ptr + offs_n[:, None] * stride_wmn + r[None, :],
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            acc_m = tl.dot(ht, tl.trans(wt), acc_m)
        av = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_n[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        suv = tl.load(su_ptr + offs_m[:, None] * stride_sum + offs_n[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        arv = tl.load(ar_ptr + offs_m[:, None] * stride_arm + offs_n[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        omg = tl.load(one_m_gs_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        gns = tl.load(gs_ns_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        sx = tl.load(sx_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        x0 = (av * omg + (suv * arv) * gns + acc_e).to(tl.bfloat16).to(tl.float32)
        out = (x0 * sx).to(tl.bfloat16).to(tl.float32) + acc_m
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )
    else:
        acc_e = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for r0 in range(0, RE, BLOCK_R):
            r = r0 + offs_r
            r_mask = r < RE
            hv = tl.load(he_ptr + r, mask=r_mask, other=0.0).to(tl.float32)
            wt = tl.load(we_ptr + offs_n[:, None] * stride_wen + r[None, :], mask=n_mask[:, None] & r_mask[None, :], other=0.0).to(tl.float32)
            acc_e += tl.sum(wt * hv[None, :], axis=1)
        acc_m = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for r0 in range(0, RM, BLOCK_R):
            r = r0 + offs_r
            r_mask = r < RM
            hv = tl.load(hm_ptr + r, mask=r_mask, other=0.0).to(tl.float32)
            wt = tl.load(wm_ptr + offs_n[:, None] * stride_wmn + r[None, :], mask=n_mask[:, None] & r_mask[None, :], other=0.0).to(tl.float32)
            acc_m += tl.sum(wt * hv[None, :], axis=1)
        av = tl.load(a_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        suv = tl.load(su_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        arv = tl.load(ar_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        omg = tl.load(one_m_gs_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        gns = tl.load(gs_ns_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        sx = tl.load(sx_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        x0 = (av * omg + (suv * arv) * gns + acc_e).to(tl.bfloat16).to(tl.float32)
        out = (x0 * sx).to(tl.bfloat16).to(tl.float32) + acc_m
        tl.store(out_ptr + offs_n, out.to(out_ptr.dtype.element_ty), mask=n_mask)
    pdl_trigger(USE_PDL)


def triton_workspace_crosspass_apply(
    a_2d: torch.Tensor,
    su_2d: torch.Tensor,
    ar_2d: torch.Tensor,
    one_m_gs: torch.Tensor,
    gs_ns: torch.Tensor,
    h_entry: torch.Tensor,
    entry_bg_nk: torch.Tensor,
    scale_x: torch.Tensor,
    h_mix: torch.Tensor,
    mix_bg_nk: torch.Tensor,
) -> torch.Tensor:
    m, n = a_2d.shape
    re = h_entry.shape[1]
    rm = h_mix.shape[1]
    out = torch.empty_like(a_2d)
    if m == 0:
        return out
    use_dot = m > 1
    m_pad = _m_pad(m)
    block_n = 64
    r_min = min(re, rm)
    block_r = 64 if r_min >= 64 else (32 if r_min >= 32 else 16)
    _workspace_crosspass_apply_kernel[(triton.cdiv(n, block_n),)](
        a_2d,
        su_2d,
        ar_2d,
        one_m_gs,
        gs_ns,
        h_entry,
        entry_bg_nk,
        scale_x,
        h_mix,
        mix_bg_nk,
        out,
        m,
        n,
        re,
        rm,
        a_2d.stride(0),
        su_2d.stride(0),
        ar_2d.stride(0),
        h_entry.stride(0),
        entry_bg_nk.stride(0),
        h_mix.stride(0),
        mix_bg_nk.stride(0),
        out.stride(0),
        BLOCK_N=block_n,
        BLOCK_R=block_r,
        M_PAD=m_pad,
        USE_DOT=use_dot,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=4,
        num_stages=3,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Fast SlicedLoRALinear Kernels (shrink + multi-slice/split expand + SiLU)
# ---------------------------------------------------------------------------


@triton.jit
def _lora_shrink_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    R,
    K,
    stride_xm,
    stride_wr,
    stride_ym,
    R_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    M_PAD: tl.constexpr,
    SPLITS: tl.constexpr,
    EVEN_K: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid_k = tl.program_id(0)
    offs_r = tl.arange(0, R_PAD)
    offs_k = tl.arange(0, BLOCK_K)
    r_mask = offs_r < R

    pdl_wait(USE_PDL)
    if USE_DOT:
        offs_m = tl.arange(0, M_PAD)
        m_mask = offs_m < M
        acc = tl.zeros((M_PAD, R_PAD), dtype=tl.float32)
        for k0 in range(pid_k * BLOCK_K, K, SPLITS * BLOCK_K):
            kk = k0 + offs_k
            k_ok = True if EVEN_K else (kk < K)
            w = tl.load(
                w_ptr + offs_r[:, None] * stride_wr + kk[None, :],
                mask=r_mask[:, None] & (True if EVEN_K else k_ok[None, :]),
                other=0.0,
            )
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + kk[None, :],
                mask=m_mask[:, None] & (True if EVEN_K else k_ok[None, :]),
                other=0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc)
    else:
        offs_m = tl.arange(0, 1)
        m_mask = offs_m < M
        acc = tl.zeros((1, R_PAD), dtype=tl.float32)
        for k0 in range(pid_k * BLOCK_K, K, SPLITS * BLOCK_K):
            kk = k0 + offs_k
            k_ok = True if EVEN_K else (kk < K)
            w = tl.load(
                w_ptr + offs_r[:, None] * stride_wr + kk[None, :],
                mask=r_mask[:, None] & (True if EVEN_K else k_ok[None, :]),
                other=0.0,
            ).to(tl.float32)
            xv = tl.load(x_ptr + kk, mask=True if EVEN_K else k_ok, other=0.0).to(tl.float32)
            acc += tl.sum(w * xv[None, :], axis=1)[None, :]

    if SPLITS == 1:
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_r[None, :],
            acc.to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None] & r_mask[None, :],
        )
        pdl_trigger(USE_PDL)
        return

    slot = offs_m[:, None] * R_PAD + offs_r[None, :]
    tl.store(ws_ptr + pid_k * (M_PAD * R_PAD) + slot, acc, cache_modifier=".cg")
    tl.debug_barrier()
    done = tl.atomic_add(cnt_ptr, 1, sem="acq_rel", scope="gpu")
    if done == SPLITS - 1:
        tot = tl.zeros((M_PAD, R_PAD), dtype=tl.float32)
        for s in tl.static_range(SPLITS):
            tot += tl.load(ws_ptr + s * (M_PAD * R_PAD) + slot, cache_modifier=".cg")
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_r[None, :],
            tot.to(y_ptr.dtype.element_ty),
            mask=m_mask[:, None] & r_mask[None, :],
        )
        tl.store(cnt_ptr, 0, cache_modifier=".cg")
    tl.debug_barrier()
    pdl_trigger(USE_PDL)


def triton_lora_shrink(x_2d: torch.Tensor, a_cat_nk: torch.Tensor) -> torch.Tensor:
    m, k = x_2d.shape
    r = a_cat_nk.shape[0]
    h = torch.empty((m, r), dtype=x_2d.dtype, device=x_2d.device)
    if m == 0:
        return h
    use_dot = m > 1
    m_pad = _m_pad(m)
    r_pad = max(16, triton.next_power_of_2(r))
    block_k = 128 if k >= 128 else 64
    n_kb = triton.cdiv(k, block_k)
    max_sp = _LORA_WS_FLOATS // max(1, m_pad * r_pad)
    splits = _pick_splits(n_kb, min(16, max(1, max_sp)))
    ws, cnt = _lora_workspace(x_2d.device)
    _lora_shrink_kernel[(splits,)](
        x_2d,
        a_cat_nk,
        h,
        ws,
        cnt,
        m,
        r,
        k,
        x_2d.stride(0),
        a_cat_nk.stride(0),
        h.stride(0),
        R_PAD=r_pad,
        BLOCK_K=block_k,
        M_PAD=m_pad,
        SPLITS=splits,
        EVEN_K=(k % block_k == 0),
        USE_DOT=use_dot,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=4,
        num_stages=3,
    )
    return h


@triton.jit
def _expand_add_slice(
    h_ptr,
    b_ptr,
    o_ptr,
    M,
    col,
    n_lim,
    dst_col0,
    r0,
    r_len,
    stride_hm,
    stride_bn,
    stride_om,
    M_PAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
    R_PAD: tl.constexpr,
    USE_DOT: tl.constexpr,
):
    offs_m = tl.arange(0, M_PAD)
    offs_r = tl.arange(0, R_PAD)
    m_mask = offs_m < M
    n_mask = col < n_lim
    r_mask = offs_r < r_len
    b = tl.load(
        b_ptr + col[:, None] * stride_bn + offs_r[None, :],
        mask=n_mask[:, None] & r_mask[None, :],
        other=0.0,
    )
    if USE_DOT:
        h = tl.load(
            h_ptr + offs_m[:, None] * stride_hm + (r0 + offs_r)[None, :],
            mask=m_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        delta = tl.dot(h, tl.trans(b), out_dtype=tl.float32)
    else:
        hv = tl.load(h_ptr + r0 + offs_r, mask=r_mask, other=0.0).to(tl.float32)
        delta = tl.sum(b.to(tl.float32) * hv[None, :], axis=1)[None, :]
    o_ptrs = o_ptr + offs_m[:, None] * stride_om + (dst_col0 + col)[None, :]
    cur = tl.load(o_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    tl.store(
        o_ptrs,
        (cur + delta).to(o_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


@triton.jit
def _lora_expand_add_kernel(
    h_ptr,
    b0_ptr, o0_ptr, s0, n0, r0_0, r_len0, stride_b0, stride_o0, nb0,
    b1_ptr, o1_ptr, s1, n1, r0_1, r_len1, stride_b1, stride_o1, nb1,
    b2_ptr, o2_ptr, s2, n2, r0_2, r_len2, stride_b2, stride_o2,
    M,
    stride_hm,
    N_SLICES: tl.constexpr,
    BLOCK_N: tl.constexpr,
    R_PAD: tl.constexpr,
    M_PAD: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    pdl_wait(USE_PDL)
    if N_SLICES == 1:
        col = pid_n * BLOCK_N + offs_n
        _expand_add_slice(
            h_ptr, b0_ptr, o0_ptr, M, col, n0, s0, r0_0, r_len0,
            stride_hm, stride_b0, stride_o0,
            M_PAD=M_PAD, BLOCK_N=BLOCK_N, R_PAD=R_PAD, USE_DOT=USE_DOT,
        )
    elif N_SLICES == 2:
        if pid_n < nb0:
            col = pid_n * BLOCK_N + offs_n
            _expand_add_slice(
                h_ptr, b0_ptr, o0_ptr, M, col, n0, s0, r0_0, r_len0,
                stride_hm, stride_b0, stride_o0,
                M_PAD=M_PAD, BLOCK_N=BLOCK_N, R_PAD=R_PAD, USE_DOT=USE_DOT,
            )
        else:
            col = (pid_n - nb0) * BLOCK_N + offs_n
            _expand_add_slice(
                h_ptr, b1_ptr, o1_ptr, M, col, n1, s1, r0_1, r_len1,
                stride_hm, stride_b1, stride_o1,
                M_PAD=M_PAD, BLOCK_N=BLOCK_N, R_PAD=R_PAD, USE_DOT=USE_DOT,
            )
    else:
        if pid_n < nb0:
            col = pid_n * BLOCK_N + offs_n
            _expand_add_slice(
                h_ptr, b0_ptr, o0_ptr, M, col, n0, s0, r0_0, r_len0,
                stride_hm, stride_b0, stride_o0,
                M_PAD=M_PAD, BLOCK_N=BLOCK_N, R_PAD=R_PAD, USE_DOT=USE_DOT,
            )
        elif pid_n < (nb0 + nb1):
            col = (pid_n - nb0) * BLOCK_N + offs_n
            _expand_add_slice(
                h_ptr, b1_ptr, o1_ptr, M, col, n1, s1, r0_1, r_len1,
                stride_hm, stride_b1, stride_o1,
                M_PAD=M_PAD, BLOCK_N=BLOCK_N, R_PAD=R_PAD, USE_DOT=USE_DOT,
            )
        else:
            col = (pid_n - nb0 - nb1) * BLOCK_N + offs_n
            _expand_add_slice(
                h_ptr, b2_ptr, o2_ptr, M, col, n2, s2, r0_2, r_len2,
                stride_hm, stride_b2, stride_o2,
                M_PAD=M_PAD, BLOCK_N=BLOCK_N, R_PAD=R_PAD, USE_DOT=USE_DOT,
            )
    pdl_trigger(USE_PDL)


def triton_lora_expand_add(
    h_cat: torch.Tensor,
    slices: Sequence[Tuple[torch.Tensor, torch.Tensor, int, int, int, int]],
) -> None:
    """In-place multi-slice / multi-destination LoRA expand-add.

    Each slice tuple is `(b_nk, dst_2d, dst_col0, n_cols, r0, r_len)`.
    """
    n_slices = len(slices)
    assert 1 <= n_slices <= 3
    m = h_cat.shape[0]
    if m == 0:
        return
    max_n = max(s[3] for s in slices)
    block_n = 32 if max_n <= 512 else 64
    max_r = max(s[5] for s in slices)
    r_pad = max(16, triton.next_power_of_2(max_r))
    use_dot = m > 1
    m_pad = _m_pad(m)

    b0, o0, s0, n0, r0_0, rl0 = slices[0]
    nb0 = triton.cdiv(n0, block_n)
    if n_slices >= 2:
        b1, o1, s1, n1, r0_1, rl1 = slices[1]
        nb1 = triton.cdiv(n1, block_n)
    else:
        b1, o1, s1, n1, r0_1, rl1, nb1 = b0, o0, s0, n0, r0_0, rl0, 0
    if n_slices == 3:
        b2, o2, s2, n2, r0_2, rl2 = slices[2]
        nb2 = triton.cdiv(n2, block_n)
    else:
        b2, o2, s2, n2, r0_2, rl2, nb2 = b0, o0, s0, n0, r0_0, rl0, 0

    total_nb = nb0 + nb1 + nb2
    _lora_expand_add_kernel[(total_nb,)](
        h_cat,
        b0, o0, s0, n0, r0_0, rl0, b0.stride(0), o0.stride(0), nb0,
        b1, o1, s1, n1, r0_1, rl1, b1.stride(0), o1.stride(0), nb1,
        b2, o2, s2, n2, r0_2, rl2, b2.stride(0), o2.stride(0),
        m,
        h_cat.stride(0),
        N_SLICES=n_slices,
        BLOCK_N=block_n,
        R_PAD=r_pad,
        M_PAD=m_pad,
        USE_DOT=use_dot,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=4,
    )


@triton.jit
def _lora_expand_silu_mul_kernel(
    gu_ptr,
    h_ptr,
    b0_ptr,
    b1_ptr,
    out_ptr,
    M,
    H,
    r0_0,
    rl0,
    r0_1,
    rl1,
    stride_gum,
    stride_hm,
    stride_b0,
    stride_b1,
    stride_om,
    BLOCK_N: tl.constexpr,
    R_PAD: tl.constexpr,
    M_PAD: tl.constexpr,
    USE_DOT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    col = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = col < H
    offs_m = tl.arange(0, M_PAD)
    offs_r = tl.arange(0, R_PAD)
    m_mask = offs_m < M
    r0_mask = offs_r < rl0
    r1_mask = offs_r < rl1

    pdl_wait(USE_PDL)
    b0 = tl.load(b0_ptr + col[:, None] * stride_b0 + offs_r[None, :], mask=n_mask[:, None] & r0_mask[None, :], other=0.0)
    b1 = tl.load(b1_ptr + col[:, None] * stride_b1 + offs_r[None, :], mask=n_mask[:, None] & r1_mask[None, :], other=0.0)
    if USE_DOT:
        h0 = tl.load(h_ptr + offs_m[:, None] * stride_hm + (r0_0 + offs_r)[None, :], mask=m_mask[:, None] & r0_mask[None, :], other=0.0)
        h1 = tl.load(h_ptr + offs_m[:, None] * stride_hm + (r0_1 + offs_r)[None, :], mask=m_mask[:, None] & r1_mask[None, :], other=0.0)
        dg = tl.dot(h0, tl.trans(b0), out_dtype=tl.float32)
        du = tl.dot(h1, tl.trans(b1), out_dtype=tl.float32)
    else:
        hv0 = tl.load(h_ptr + r0_0 + offs_r, mask=r0_mask, other=0.0).to(tl.float32)
        hv1 = tl.load(h_ptr + r0_1 + offs_r, mask=r1_mask, other=0.0).to(tl.float32)
        dg = tl.sum(b0.to(tl.float32) * hv0[None, :], axis=1)[None, :]
        du = tl.sum(b1.to(tl.float32) * hv1[None, :], axis=1)[None, :]
    g_base = tl.load(gu_ptr + offs_m[:, None] * stride_gum + col[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    u_base = tl.load(gu_ptr + offs_m[:, None] * stride_gum + (H + col)[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
    g = (g_base + dg).to(tl.bfloat16).to(tl.float32)
    u = (u_base + du).to(tl.bfloat16).to(tl.float32)
    y = (g * tl.sigmoid(g)) * u
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + col[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )
    pdl_trigger(USE_PDL)


def triton_lora_expand_silu_mul(
    gate_up: torch.Tensor,
    h_cat: torch.Tensor,
    b0_nk: torch.Tensor,
    r0_0: int,
    rl0: int,
    b1_nk: torch.Tensor,
    r0_1: int,
    rl1: int,
) -> torch.Tensor:
    m, two_h = gate_up.shape
    h_dim = two_h // 2
    out = torch.empty((m, h_dim), dtype=gate_up.dtype, device=gate_up.device)
    if m == 0:
        return out
    use_dot = m > 1
    m_pad = _m_pad(m)
    r_pad = max(16, triton.next_power_of_2(max(rl0, rl1)))
    block_n = 32
    _lora_expand_silu_mul_kernel[(triton.cdiv(h_dim, block_n),)](
        gate_up,
        h_cat,
        b0_nk,
        b1_nk,
        out,
        m,
        h_dim,
        r0_0,
        rl0,
        r0_1,
        rl1,
        gate_up.stride(0),
        h_cat.stride(0),
        b0_nk.stride(0),
        b1_nk.stride(0),
        out.stride(0),
        BLOCK_N=block_n,
        R_PAD=r_pad,
        M_PAD=m_pad,
        USE_DOT=use_dot,
        USE_PDL=PDL,
        launch_pdl=PDL,
        num_warps=4,
    )
    return out
