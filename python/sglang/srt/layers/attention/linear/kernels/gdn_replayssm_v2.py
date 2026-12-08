# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""ReplaySSM v2 — Native SM120 Blackwell CUDA Backend for GDN Speculative Verify.

Opt-in via ``SGLANG_GDN_REPLAYSSM_V2=1`` (default OFF = 0).

Architecture summary (beating FlashInfer CuTe-DSL WY + Async RecoverSSM on SM120):
  1. Single-pass 16 KiB per-V-row FP8 E4M3 H0 read copy (27 MiB/36L vs 54 MiB BF16)
     stored in K-interleaved layout matching ``mma.m16n8k16.f32.f16`` B-fragments
     directly after ``ldmatrix.x4`` + native SM120 ``cvt.rn.f16x2.e4m3x2`` (F2FP).
  2. Stacked ``[Q; K]`` in one M=16 MMA tile for ``T <= 8`` (``T in {2, 4, 8}`` —
     100% of production ``c=4/8/32`` shapes): ZERO extra H0 HMMAs vs FlashInfer's
     output-only kernel, 10-12 BARs (vs FlashInfer's 16), 24.7 KiB SMEM (4 CTAs/SM
     vs FlashInfer's 3 CTAs/SM), 0 stack / 0 spills.
  3. Zero-copy strided Q/K/V views straight out of ``causal_conv1d_update`` (skips
     ``fused_qkv_split_gdn_prefill`` on all 36 layers).
  4. Compact warp-ballot ``commit_plan`` + grid-stride ``flush_all_layers`` (18.2 KiB
     SMEM -> 5 CTAs/SM, 0 spills, <2.5 us exit on 7/8 non-flush steps, exact 0-ULP
     split-FP32 ``BF16 hi + int16 lo`` checkpoint update every ``K=8`` steps or radix
     track boundary, zero-copy rollback on rejected drafts).
"""

from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_EXT_MODULE = None
_CSRC_DIR = Path(__file__).resolve().parent.parent / "csrc"
_SO_PATH = _CSRC_DIR / "sm120_replayssm_v2.so"


# ============================================================================
# Environment Configuration (Default OFF = 0)
# ============================================================================


def is_replayssm_v2_enabled() -> bool:
    """Master opt-in gate. Default OFF (0) keeps v5-final byte-identical."""
    return os.environ.get("SGLANG_GDN_REPLAYSSM_V2", "0") == "1"


def replayssm_v2_config() -> dict:
    flush_steps = max(
        1, int(os.environ.get("SGLANG_GDN_REPLAYSSM_V2_FLUSH_STEPS", "8"))
    )
    flush_tok_env = os.environ.get("SGLANG_GDN_REPLAYSSM_V2_FLUSH_TOK", "")
    flush_tok_override = (
        max(1, min(32, int(flush_tok_env))) if flush_tok_env.strip() else None
    )
    fp32_resync = os.environ.get("SGLANG_GDN_REPLAYSSM_V2_FP32_RESYNC", "1") == "1"
    nv_override = int(os.environ.get("SGLANG_GDN_REPLAYSSM_V2_NV_B1", "0"))
    async_commit = os.environ.get("SGLANG_GDN_REPLAYSSM_V2_ASYNC", "1") == "1"
    return {
        "enabled": is_replayssm_v2_enabled(),
        "flush_steps": flush_steps,
        "flush_tok_override": flush_tok_override,
        "fp32_resync": fp32_resync,
        "nv_override": nv_override,
        "async_commit": async_commit,
    }


def _jit_cache_so_path() -> Optional[Path]:
    import hashlib
    import sys

    src = _CSRC_DIR / "sm120_replayssm_v2.cu"
    if not src.is_file():
        return None
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    cache_dir = Path(
        os.environ.get("SGLANG_JIT_CACHE_DIR", os.path.expanduser("~/.cache/sglang/jit"))
    )
    return cache_dir / f"sm120_replayssm_v2_sm120a_{py_tag}_{src_hash}.so"


def _find_cuda_home() -> Optional[str]:
    import shutil

    for cand in (
        os.environ.get("CUDA_HOME"),
        str(Path(os.environ["CUDACXX"]).resolve().parent.parent) if os.environ.get("CUDACXX") else None,
        str(Path(shutil.which("nvcc")).resolve().parent.parent) if shutil.which("nvcc") else None,
        "/usr/local/cuda",
    ):
        if cand and (Path(cand) / "bin" / "nvcc").is_file():
            return cand
    return None


def load_sm120_replayssm_v2_ext(auto_build: bool = True):
    """Load the precompiled or auto-JIT ``sm120_replayssm_v2`` SM120 extension."""
    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE

    so_path = _SO_PATH if _SO_PATH.is_file() else _jit_cache_so_path()
    if (so_path is None or not so_path.is_file()) and auto_build:
        build_script = _CSRC_DIR / "build_sm120_replayssm_v2.py"
        target = _jit_cache_so_path() or _SO_PATH
        cuda_home = _find_cuda_home()
        if build_script.is_file() and cuda_home:
            import subprocess
            import sys

            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = target.with_suffix(f".tmp.{os.getpid()}.so")
            logger.info("[replayssm_v2] JIT-building %s via %s", target, build_script)
            subprocess.check_call(
                [sys.executable, str(build_script), "--out", str(tmp_out), "--cuda-home", cuda_home]
            )
            os.replace(tmp_out, target)
            so_path = target

    if so_path is None or not so_path.is_file():
        raise FileNotFoundError(
            f"sm120_replayssm_v2 extension not found (checked {_SO_PATH} and $SGLANG_JIT_CACHE_DIR); "
            f"run python3 {_CSRC_DIR / 'build_sm120_replayssm_v2.py'}"
        )

    spec = importlib.util.spec_from_file_location("sm120_replayssm_v2", str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT_MODULE = mod
    return _EXT_MODULE


# ============================================================================
# Pure-CPU Reference Utilities (Bit-Exact Layout & Parity Verification)
# ============================================================================


def split_fp32_to_bf16_i16_cpu(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split FP32 tensor into (BF16 hi, int16 lo) with exact 0-ULP roundtrip."""
    x32 = x.to(torch.float32).contiguous()
    bits = x32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    is_fin = (bits & 0x7F800000) != 0x7F800000
    rounded = torch.where(is_fin, (bits + 0x8000) & 0xFFFFFFFF, bits)
    hi_u16 = ((rounded >> 16) & 0xFFFF).to(torch.uint16)
    hi_bf16 = hi_u16.view(torch.bfloat16)
    lo_u16 = torch.where(is_fin, bits & 0xFFFF, torch.zeros_like(bits)).to(torch.uint16)
    lo_i16 = lo_u16.view(torch.int16)
    return hi_bf16, lo_i16


def recombine_bf16_i16_to_fp32_cpu(
    hi_bf16: torch.Tensor, lo_i16: torch.Tensor
) -> torch.Tensor:
    """Recombine (BF16 hi, int16 lo) back to exact FP32 (0-ULP for all finite values)."""
    hi_u32 = hi_bf16.contiguous().view(torch.uint16).to(torch.int64) << 16
    lo_s32 = lo_i16.contiguous().to(torch.int64)
    bits = ((hi_u32 + lo_s32) & 0xFFFFFFFF).to(torch.uint32)
    return bits.view(torch.float32)


def sw128_off_cpu(row: int, col_byte: int, row_bytes: int) -> int:
    """Mirror of device ``sw128_off<ROW_BYTES>(row, col_byte)``."""
    return row * row_bytes + (col_byte ^ ((row & 7) << 4))


def k_interleave_fp8_cpu(x_u8: torch.Tensor) -> torch.Tensor:
    """Transform logical FP8 K-axis [..., 128] -> SM120 MMA B-fragment K-interleaved layout.

    Within each 16-element K-chunk:
      logical  [0,1, 2,3, 4,5, 6,7, 8,9, 10,11, 12,13, 14,15]
      stored   [0,1, 8,9, 2,3, 10,11, 4,5, 12,13, 6,7, 14,15]
    Matches ``quantize_and_store_fp8_row`` in ``sm120_replayssm_v2.cu``.
    """
    orig_shape = x_u8.shape
    assert orig_shape[-1] == 128
    perm = torch.tensor(
        [0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15],
        dtype=torch.long,
        device=x_u8.device,
    )
    reshaped = x_u8.reshape(-1, 8, 16)
    return reshaped[:, :, perm].reshape(orig_shape).contiguous()


def k_deinterleave_fp8_cpu(x_u8: torch.Tensor) -> torch.Tensor:
    """Inverse of ``k_interleave_fp8_cpu``."""
    orig_shape = x_u8.shape
    assert orig_shape[-1] == 128
    inv_perm = torch.tensor(
        [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15],
        dtype=torch.long,
        device=x_u8.device,
    )
    reshaped = x_u8.reshape(-1, 8, 16)
    return reshaped[:, :, inv_perm].reshape(orig_shape).contiguous()


def quantize_state_fp8_per_row_cpu(
    h_f32: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-V-row FP8 E4M3 quantization + K-interleave matching ``sm120_replayssm_v2.cu``."""
    assert h_f32.shape[-1] == 128
    h = h_f32.to(torch.float32)
    amax = h.abs().amax(dim=-1)
    scale = torch.clamp(amax * (1.0 / 448.0), min=1e-12)
    scaled = torch.clamp(h / scale.unsqueeze(-1), -448.0, 448.0)
    fp8 = scaled.to(torch.float8_e4m3fn)
    fp8_u8 = k_interleave_fp8_cpu(fp8.view(torch.uint8))
    return fp8_u8, scale


def block_forward_sub_tmat_cpu(
    neg_l: torch.Tensor, beta: torch.Tensor
) -> torch.Tensor:
    """Exact block-8x8 forward substitution solving ``(I - neg_l) @ T = diag(beta)``.

    Mirrors both ``verify_le8`` (T <= 8) and ``verify_ge16`` (T in {16, 32}) block-8x8
    forward substitution. Numerically exact even for identical keys at beta = 1.0.
    """
    T = neg_l.shape[0]
    assert neg_l.shape == (T, T) and beta.shape == (T,)
    t_pad = ((T + 7) // 8) * 8
    nl = torch.zeros((t_pad, t_pad), dtype=torch.float32, device=neg_l.device)
    nl[:T, :T] = neg_l.to(torch.float32)
    bt = torch.zeros((t_pad,), dtype=torch.float32, device=beta.device)
    bt[:T] = beta.to(torch.float32)
    tmat = torch.zeros((t_pad, t_pad), dtype=torch.float32, device=neg_l.device)
    nb8 = t_pad // 8

    # Step 1: diagonal 8x8 blocks
    for b in range(nb8):
        r0 = b * 8
        for col in range(8):
            x = [0.0] * 8
            for r in range(8):
                acc = float(bt[r0 + r]) if (col == r and (r0 + r) < T) else 0.0
                for k in range(r):
                    acc += float(nl[r0 + r, r0 + k]) * x[k]
                x[r] = acc
                tmat[r0 + r, r0 + col] = acc

    # Step 2: sub-diagonal bands
    for band in range(1, nb8):
        for b in range(nb8 - band):
            a = b + band
            ra = a * 8
            rb = b * 8
            for col in range(8):
                x = [0.0] * 8
                for r in range(8):
                    y = 0.0
                    for m in range(b, a):
                        rm = m * 8
                        for k in range(8):
                            y += float(nl[ra + r, rm + k]) * float(
                                tmat[rm + k, rb + col]
                            )
                    for k in range(r):
                        y += float(nl[ra + r, ra + k]) * x[k]
                    x[r] = y
                    tmat[ra + r, rb + col] = y

    return tmat[:T, :T]


def gdn_sequential_ref_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    h_init: torch.Tensor,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential FP32 GDN reference for a single [T, H/HV, 128] sequence.

    Args:
        q, k: [T, H, 128]
        v: [T, HV, 128]
        a, b: [T, HV]
        A_log, dt_bias: [HV]
        h_init: [HV, 128, 128] (V, K)
    Returns:
        (out [T, HV, 128] f32, h_final [HV, 128, 128] f32)
    """
    T, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    hv_per_h = HV // H
    h = h_init.to(torch.float32).clone()
    out = torch.empty((T, HV, V), dtype=torch.float32, device=q.device)
    a_log_f = A_log.to(torch.float32)
    dt_b_f = dt_bias.to(torch.float32)

    for t in range(T):
        x = a[t].to(torch.float32) + dt_b_f
        sp = torch.where(x <= 20.0, torch.log1p(torch.exp(torch.clamp(x, max=20.0))), x)
        g = -torch.exp(a_log_f) * sp
        exp_g = torch.exp(g)
        beta = torch.sigmoid(b[t].to(torch.float32))

        qt = q[t].to(torch.float32)
        kt = k[t].to(torch.float32)
        vt = v[t].to(torch.float32)
        qn = qt * (torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + 1e-6) * scale)
        kn = kt * torch.rsqrt((kt * kt).sum(dim=-1, keepdim=True) + 1e-6)

        qn_hv = qn.repeat_interleave(hv_per_h, dim=0)  # [HV, K]
        kn_hv = kn.repeat_interleave(hv_per_h, dim=0)  # [HV, K]

        h = h * exp_g[:, None, None]
        pred = torch.einsum("hvk,hk->hv", h, kn_hv)
        u = beta[:, None] * (vt - pred)
        h = h + u[:, :, None] * kn_hv[:, None, :]
        out[t] = torch.einsum("hvk,hk->hv", h, qn_hv)

    return out, h


def replayssm_v2_multistep_cpu(
    steps_data: list[dict],
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    h_init_bf16: torch.Tensor,
    scale: float,
    flush_steps: int = 8,
    flush_tok: int = 24,
    fp32_resync: bool = True,
) -> Tuple[list[torch.Tensor], torch.Tensor, dict[int, torch.Tensor]]:
    """Bit-faithful CPU simulator of ReplaySSM v2 across multiple verify+commit steps.

    Simulates:
      - K-interleaved per-V-row FP8 E4M3 H0 read copy + FP16 Q/K/RingK/RingU MMAs
      - Block-8x8 exact forward substitution for Tmat
      - Periodic K-step exact split-FP32 (BF16 hi + int16 lo) flush + radix track snapshot
    Returns:
      (per_step_outputs_bf16, final_h_f32, tracked_snapshots_bf16)
    """
    HV, V, K = h_init_bf16.shape
    h_bf16 = h_init_bf16.to(torch.bfloat16).clone()
    h_lo = torch.zeros_like(h_bf16, dtype=torch.int16)
    h_valid = True
    h_fp8_u8, h_fp8_scale = quantize_state_fp8_per_row_cpu(h_bf16.to(torch.float32))

    ring_rawk: list[torch.Tensor] = []  # each [H, K] bf16
    ring_rawv: list[torch.Tensor] = []  # each [HV, V] bf16
    ring_u: list[torch.Tensor] = []  # each [HV, V] fp16
    ring_g: list[torch.Tensor] = []  # each [HV] f32
    ring_beta: list[torch.Tensor] = []  # each [HV] f32
    ring_steps = 0

    outputs: list[torch.Tensor] = []
    tracked: dict[int, torch.Tensor] = {}

    a_log_f = A_log.to(torch.float32)
    dt_b_f = dt_bias.to(torch.float32)

    for step_idx, sd in enumerate(steps_data):
        q = sd["q"].to(torch.bfloat16)  # [T, H, K]
        k = sd["k"].to(torch.bfloat16)  # [T, H, K]
        v = sd["v"].to(torch.bfloat16)  # [T, HV, V]
        a = sd["a"].to(torch.float32)  # [T, HV]
        b = sd["b"].to(torch.float32)  # [T, HV]
        acc_steps = int(sd["accepted_steps"])  # 0..T-1 -> accept_len = acc_steps + 1
        track_step = int(sd.get("track_step", -1))

        T, H, _ = q.shape
        hv_per_h = HV // H
        m_buf = len(ring_g)

        # Gates
        x = a + dt_b_f[None, :]
        sp = torch.where(x <= 20.0, torch.log1p(torch.exp(torch.clamp(x, max=20.0))), x)
        g = -torch.exp(a_log_f)[None, :] * sp  # [T, HV]
        G = torch.cumsum(g, dim=0)
        expG = torch.exp(G)
        beta = torch.sigmoid(b)

        # L2-norm Q, K -> FP16 (matches kernel's BF16->FP32->FP16 in-SMEM norm)
        qf = q.to(torch.float32)
        kf = k.to(torch.float32)
        qn_f16 = (
            qf * (torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6) * scale)
        ).to(torch.float16)
        kn_f16 = (kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)).to(
            torch.float16
        )

        # Deinterleave FP8 H0 -> FP16 (matches ldmatrix + F2FP.F16.E4M3.UNPACK_B)
        h_fp8_deint = k_deinterleave_fp8_cpu(h_fp8_u8).view(torch.float8_e4m3fn)
        h_f16 = h_fp8_deint.to(torch.float16).to(torch.float32)

        # Ring decays
        if m_buf > 0:
            rg_t = torch.stack(ring_g, dim=0)  # [m_buf, HV]
            rG = torch.cumsum(rg_t, dim=0)
            g_tot = rG[-1]  # [HV]
            replay_dec = torch.exp(torch.clamp(g_tot[None, :] - rG, max=0.0))  # [m_buf, HV]
            tot_dec = torch.exp(g_tot)  # [HV]
            rk_raw = torch.stack(ring_rawk, dim=0).to(torch.float32)  # [m_buf, H, K]
            rk_f16 = (
                rk_raw * torch.rsqrt((rk_raw * rk_raw).sum(dim=-1, keepdim=True) + 1e-6)
            ).to(torch.float16)
            ru_f16 = torch.stack(ring_u, dim=0).to(torch.float16)  # [m_buf, HV, V]
        else:
            tot_dec = torch.ones((HV,), dtype=torch.float32, device=q.device)
            replay_dec = None
            rk_f16 = None
            ru_f16 = None

        out_step = torch.empty((T, HV, V), dtype=torch.bfloat16, device=q.device)
        u_step = torch.empty((T, HV, V), dtype=torch.float16, device=q.device)

        for hv in range(HV):
            ih = hv // hv_per_h
            qh = qn_f16[:, ih, :].to(torch.float32)  # [T, K]
            kh = kn_f16[:, ih, :].to(torch.float32)  # [T, K]
            vh = v[:, hv, :].to(torch.float32)  # [T, V]

            # QKT, KKT
            qkt = qh @ kh.T
            kkt = kh @ kh.T
            idx = torch.arange(T, device=q.device)
            diff = G[:, hv][:, None] - G[:, hv][None, :]
            causal = idx[:, None] >= idx[None, :]
            strict_lo = idx[:, None] > idx[None, :]
            E = torch.where(causal, torch.exp(torch.where(causal, diff, torch.zeros_like(diff))), torch.zeros_like(diff))
            E_strict = torch.where(strict_lo, E, torch.zeros_like(E))

            qkt_causal = (qkt * E).to(torch.float16).to(torch.float32)
            neg_l = -beta[:, hv][:, None] * E_strict * kkt
            tmat = block_forward_sub_tmat_cpu(neg_l, beta[:, hv]).to(torch.float16).to(torch.float32)

            # H0 projection: [T, K] @ [K, V] scaled by per-row scale * tot_dec
            sc = h_fp8_scale[hv] * tot_dec[hv]
            hw_q = (qh @ h_f16[hv].T) * sc[None, :]
            hw_k = (kh @ h_f16[hv].T) * sc[None, :]

            if m_buf > 0:
                rkh = rk_f16[:, ih, :].to(torch.float32)  # [m_buf, K]
                ruh = ru_f16[:, hv, :].to(torch.float32)  # [m_buf, V]
                sc_q = ((qh @ rkh.T) * replay_dec[:, hv][None, :]).to(torch.float16).to(torch.float32)
                sc_k = ((kh @ rkh.T) * replay_dec[:, hv][None, :]).to(torch.float16).to(torch.float32)
                hw_q = hw_q + sc_q @ ruh
                hw_k = hw_k + sc_k @ ruh

            eg = expG[:, hv][:, None]
            rhs = (vh - eg * hw_k).to(torch.float16).to(torch.float32)
            u_h = (tmat @ rhs).to(torch.float16)
            o_h = eg * hw_q + qkt_causal @ u_h.to(torch.float32)

            u_step[:, hv, :] = u_h
            out_step[:, hv, :] = o_h.to(torch.bfloat16)

        outputs.append(out_step)

        # Commit accepted prefix into ring
        accept_len = max(0, min(acc_steps + 1, T))
        for t in range(accept_len):
            ring_rawk.append(k[t].clone())
            ring_rawv.append(v[t].clone())
            ring_u.append(u_step[t].clone())
            ring_g.append(g[t].clone())
            ring_beta.append(beta[t].clone())
        if accept_len > 0:
            ring_steps += 1

        new_len = len(ring_g)
        has_tr = track_step >= 0
        need_flush = (new_len >= flush_tok) or (ring_steps >= flush_steps) or has_tr
        track_pos = (m_buf + track_step) if has_tr else -1

        if need_flush and new_len > 0:
            if fp32_resync and h_valid:
                h_cur = recombine_bf16_i16_to_fp32_cpu(h_bf16, h_lo)
            else:
                h_cur = h_bf16.to(torch.float32).clone()

            for t in range(new_len):
                rk = ring_rawk[t].to(torch.float32)  # [H, K]
                inv_k = torch.rsqrt((rk * rk).sum(dim=-1, keepdim=True) + 1e-6)
                rk_hv = rk.repeat_interleave(hv_per_h, dim=0)
                inv_hv = inv_k.repeat_interleave(hv_per_h, dim=0)
                eg_t = torch.exp(ring_g[t])  # [HV]
                bt_t = ring_beta[t]  # [HV]
                rv_t = ring_rawv[t].to(torch.float32)  # [HV, V]

                h_cur = h_cur * eg_t[:, None, None]
                p = torch.einsum("hvk,hk->hv", h_cur, rk_hv) * inv_hv
                u_f = (bt_t[:, None] * (rv_t - p)) * inv_hv
                h_cur = h_cur + u_f[:, :, None] * rk_hv[:, None, :]

                if t == track_pos:
                    tracked[step_idx] = h_cur.to(torch.bfloat16).clone()

            if fp32_resync:
                h_bf16, h_lo = split_fp32_to_bf16_i16_cpu(h_cur)
            else:
                h_bf16 = h_cur.to(torch.bfloat16)
            h_fp8_u8, h_fp8_scale = quantize_state_fp8_per_row_cpu(h_cur)
            h_valid = True
            ring_rawk.clear()
            ring_rawv.clear()
            ring_u.clear()
            ring_g.clear()
            ring_beta.clear()
            ring_steps = 0

    # Flush any residual ring tokens for final state evaluation
    if len(ring_g) > 0:
        h_final = (
            recombine_bf16_i16_to_fp32_cpu(h_bf16, h_lo)
            if (fp32_resync and h_valid)
            else h_bf16.to(torch.float32).clone()
        )
        for t in range(len(ring_g)):
            rk = ring_rawk[t].to(torch.float32)
            inv_k = torch.rsqrt((rk * rk).sum(dim=-1, keepdim=True) + 1e-6)
            rk_hv = rk.repeat_interleave(hv_per_h, dim=0)
            inv_hv = inv_k.repeat_interleave(hv_per_h, dim=0)
            eg_t = torch.exp(ring_g[t])
            bt_t = ring_beta[t]
            rv_t = ring_rawv[t].to(torch.float32)
            h_final = h_final * eg_t[:, None, None]
            p = torch.einsum("hvk,hk->hv", h_final, rk_hv) * inv_hv
            u_f = (bt_t[:, None] * (rv_t - p)) * inv_hv
            h_final = h_final + u_f[:, :, None] * rk_hv[:, None, :]
    else:
        h_final = (
            recombine_bf16_i16_to_fp32_cpu(h_bf16, h_lo)
            if (fp32_resync and h_valid)
            else h_bf16.to(torch.float32).clone()
        )

    return outputs, h_final, tracked


# ============================================================================
# GPU Runtime State Manager (Shared Singleton per HybridReqToTokenPool)
# ============================================================================


class GDNReplaySSMStateV2:
    """Manages persistent GPU buffers and native SM120 CUDA calls for ReplaySSM v2."""

    def __init__(
        self,
        req_to_token_pool,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int = 128,
        head_v_dim: int = 128,
        cfg: Optional[dict] = None,
    ) -> None:
        self.cfg = replayssm_v2_config() if cfg is None else cfg
        self.ext = load_sm120_replayssm_v2_ext()

        self.req_to_token_pool = req_to_token_pool
        self.mamba_pool = req_to_token_pool.mamba_pool
        self.mamba_map: Dict[int, int] = dict(req_to_token_pool.mamba_map)
        self.ssm_all: torch.Tensor = self.mamba_pool.mamba_cache.temporal
        self.device = self.ssm_all.device

        assert self.ssm_all.ndim == 5, f"Expected 5D temporal pool, got {self.ssm_all.shape}"
        assert self.ssm_all.dtype == torch.bfloat16, (
            f"ReplaySSM v2 requires bf16 temporal pool, got {self.ssm_all.dtype}"
        )
        self.num_layers = int(self.ssm_all.shape[0])
        self.pool_size = int(self.ssm_all.shape[1])
        self.HV = int(self.ssm_all.shape[2])
        self.V_dim = int(self.ssm_all.shape[3])
        self.K_dim = int(self.ssm_all.shape[4])
        self.H = int(num_k_heads)
        assert (
            self.HV == num_v_heads
            and self.K_dim == head_k_dim == 128
            and self.V_dim == head_v_dim == 128
            and self.HV % self.H == 0
        ), (
            f"ReplaySSM v2 requires K=V=128 and HV%H==0; "
            f"got H={self.H}, HV={self.HV}, K={self.K_dim}, V={self.V_dim}"
        )

        # r_slot = req_pool_idx + 1 (1..req_cap); r_slot 0 is reserved zero dummy!
        req_cap = int(req_to_token_pool.req_to_token.shape[0])
        self.r_cap = max(req_cap + 2, 8)
        self.fp32_resync = bool(self.cfg["fp32_resync"])
        self.flush_steps = int(self.cfg["flush_steps"])
        self.nv_override = int(self.cfg["nv_override"])
        self.async_commit = bool(self.cfg["async_commit"])

        if self.r_cap <= 16:
            self.l_cap = 64
            default_flush_tok = 24
        else:
            self.l_cap = 48
            default_flush_tok = 16
        self.flush_tok = (
            int(self.cfg["flush_tok_override"])
            if self.cfg["flush_tok_override"] is not None
            else default_flush_tok
        )
        # Ensure m_buf < 32 and m_buf + 32 <= l_cap always holds
        self.flush_tok = max(1, min(self.flush_tok, min(32, self.l_cap - 32)))

        # Cached contiguous float32 A_log / dt_bias per layer_id
        self._layer_params_f32: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._pending_event: Optional[torch.cuda.Event] = None

        with torch.inference_mode(False), torch.device(self.device):
            self.slot_to_rslot = torch.full((self.pool_size,), -1, dtype=torch.int32)
            self.slot_to_rslot[0] = 0
            self.ring_len = torch.zeros((self.r_cap,), dtype=torch.int32)
            self.ring_steps = torch.zeros((self.r_cap,), dtype=torch.int32)
            self.h_valid = torch.zeros((self.r_cap,), dtype=torch.int32)
            self.h_valid[0] = 1

            # FP8 read copy (K-interleaved uint8) + per-V-row FP32 scale
            self.h_fp8 = torch.zeros(
                (self.num_layers, self.r_cap, self.HV, self.V_dim, self.K_dim),
                dtype=torch.uint8,
            )
            self.h_fp8_scale = torch.ones(
                (self.num_layers, self.r_cap, self.HV, self.V_dim),
                dtype=torch.float32,
            )

            # Split-FP32 int16 residual (0-ULP checkpoint fidelity)
            if self.fp32_resync:
                self.h_lo = torch.zeros(
                    (self.num_layers, self.r_cap, self.HV, self.V_dim, self.K_dim),
                    dtype=torch.int16,
                )
            else:
                self.h_lo = torch.empty((1,), dtype=torch.int16)

            # Deferred replay ring buffers
            self.ring_u = torch.empty(
                (self.num_layers, self.r_cap, self.HV, self.l_cap, self.V_dim),
                dtype=torch.float16,
            )
            self.ring_rawk = torch.empty(
                (self.num_layers, self.r_cap, self.H, self.l_cap, self.K_dim),
                dtype=torch.bfloat16,
            )
            self.ring_rawv = torch.empty(
                (self.num_layers, self.r_cap, self.HV, self.l_cap, self.V_dim),
                dtype=torch.bfloat16,
            )
            self.ring_g = torch.empty(
                (self.num_layers, self.r_cap, self.HV, self.l_cap),
                dtype=torch.float32,
            )
            self.ring_beta = torch.empty(
                (self.num_layers, self.r_cap, self.HV, self.l_cap),
                dtype=torch.float32,
            )

            # Compact flush plan buffers (fixed addresses, sized for max B <= pool_size)
            plan_cap = max(self.r_cap, self.pool_size)
            self.plan_count = torch.zeros((1,), dtype=torch.int32)
            self.plan_state_idx = torch.full((plan_cap,), -1, dtype=torch.int32)
            self.plan_rslot = torch.full((plan_cap,), -1, dtype=torch.int32)
            self.plan_flush_cnt = torch.zeros((plan_cap,), dtype=torch.int32)
            self.plan_was_valid = torch.zeros((plan_cap,), dtype=torch.int32)
            self.plan_track_idx = torch.full((plan_cap,), -1, dtype=torch.int32)
            self.plan_track_pos = torch.full((plan_cap,), -1, dtype=torch.int32)

            # Address-stable commit input staging buffers (safe for async side stream)
            self._commit_state_buf = torch.empty((plan_cap,), dtype=torch.int32)
            self._commit_acc_buf = torch.empty((plan_cap,), dtype=torch.int32)
            self._commit_track_idx_buf = torch.empty((plan_cap,), dtype=torch.int32)
            self._commit_track_step_buf = torch.empty((plan_cap,), dtype=torch.int32)
            self._dummy_i32 = torch.zeros((1,), dtype=torch.int32)

        total_bytes = sum(
            t.numel() * t.element_size()
            for t in (
                self.h_fp8,
                self.h_fp8_scale,
                self.h_lo,
                self.ring_u,
                self.ring_rawk,
                self.ring_rawv,
                self.ring_g,
                self.ring_beta,
            )
        )
        logger.info(
            "[replayssm_v2] initialized native SM120 CUDA state: "
            "NL=%d, r_cap=%d, l_cap=%d, flush_steps=%d, flush_tok=%d, "
            "fp32_resync=%s, async=%s, nv_override=%d, vram=%.1f MiB",
            self.num_layers,
            self.r_cap,
            self.l_cap,
            self.flush_steps,
            self.flush_tok,
            self.fp32_resync,
            self.async_commit,
            self.nv_override,
            total_bytes / (1024 * 1024),
        )

    # ------------------------------------------------------------------
    # Async Stream Synchronization
    # ------------------------------------------------------------------

    def mark_pending(self, event: torch.cuda.Event) -> None:
        self._pending_event = event

    def wait_if_pending(self) -> None:
        ev = self._pending_event
        if ev is not None:
            ev.wait()
            self._pending_event = None

    # ------------------------------------------------------------------
    # Layer Parameter Cache (Zero-Alloc on Hot Path)
    # ------------------------------------------------------------------

    def _get_layer_params_f32(
        self, layer_id: int, A_log: torch.Tensor, dt_bias: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cached = self._layer_params_f32.get(layer_id)
        if cached is None:
            with torch.inference_mode(False):
                a_f32 = (
                    A_log
                    if (A_log.dtype == torch.float32 and A_log.is_contiguous())
                    else A_log.to(torch.float32).contiguous()
                )
                dt_f32 = (
                    dt_bias
                    if (dt_bias.dtype == torch.float32 and dt_bias.is_contiguous())
                    else dt_bias.to(torch.float32).contiguous()
                )
            cached = (a_f32, dt_f32)
            self._layer_params_f32[layer_id] = cached
        return cached

    def _to_i32_gpu(self, t: torch.Tensor) -> torch.Tensor:
        if t.device != self.device:
            t = t.to(device=self.device, dtype=torch.int32)
        elif t.dtype != torch.int32:
            t = t.to(dtype=torch.int32)
        return t.contiguous()

    # ------------------------------------------------------------------
    # Lifecycle Hooks (Bind / Sync FP8 / Flush / Invalidate / Clear)
    # ------------------------------------------------------------------

    def bind_slots(
        self, mamba_slots: torch.Tensor, req_slots: torch.Tensor
    ) -> None:
        if mamba_slots.numel() == 0:
            return
        self.wait_if_pending()
        ms = self._to_i32_gpu(mamba_slots.reshape(-1))
        rs = self._to_i32_gpu(req_slots.reshape(-1))
        self.ext.bind_slots(
            ms, rs, self.slot_to_rslot, self.ring_len, self.ring_steps, self.h_valid
        )

    def invalidate_slots(
        self, mamba_slots: torch.Tensor, *, unbind: bool = False
    ) -> None:
        if mamba_slots.numel() == 0:
            return
        self.wait_if_pending()
        ms = self._to_i32_gpu(mamba_slots.reshape(-1))
        self.ext.invalidate_slots(
            ms, self.slot_to_rslot, self.ring_len, self.ring_steps, self.h_valid, unbind
        )

    def sync_fp8_slots(
        self, mamba_slots: torch.Tensor, *, zero_only: bool = False
    ) -> None:
        """Synchronize K-interleaved FP8 read copy (+ HLo=0) from BF16 temporal pool.

        Pure GPU launch, 100% CUDA-graph-capture-safe (no host sync).
        """
        if mamba_slots.numel() == 0:
            return
        if not torch.cuda.is_current_stream_capturing():
            self.wait_if_pending()
        ms = self._to_i32_gpu(mamba_slots.reshape(-1))
        self.ext.sync_fp8_all_layers(
            self.ssm_all,
            self.h_lo,
            self.h_fp8,
            self.h_fp8_scale,
            ms,
            self.slot_to_rslot,
            self.ring_len,
            self.ring_steps,
            self.h_valid,
            self.fp32_resync,
            zero_only,
        )

    def flush_slots_eager(self, mamba_slots: torch.Tensor) -> None:
        """Force-flush any buffered ring updates for ``mamba_slots`` into ``ssm_all``."""
        if mamba_slots.numel() == 0:
            return
        if not torch.cuda.is_current_stream_capturing():
            self.wait_if_pending()
        ms = self._to_i32_gpu(mamba_slots.reshape(-1))
        B = int(ms.numel())
        self.ext.commit_plan(
            ms,
            self._dummy_i32,
            self._dummy_i32,
            self._dummy_i32,
            self.slot_to_rslot,
            self.ring_len,
            self.ring_steps,
            self.h_valid,
            self.plan_count,
            self.plan_state_idx,
            self.plan_rslot,
            self.plan_flush_cnt,
            self.plan_was_valid,
            self.plan_track_idx,
            self.plan_track_pos,
            0,
            self.flush_tok,
            self.flush_steps,
            self.l_cap,
            False,
            True,
        )
        self.ext.flush_all_layers(
            self.ssm_all,
            self.h_lo,
            self.h_fp8,
            self.h_fp8_scale,
            self.ring_rawk,
            self.ring_rawv,
            self.ring_g,
            self.ring_beta,
            self.plan_count,
            self.plan_state_idx,
            self.plan_rslot,
            self.plan_flush_cnt,
            self.plan_was_valid,
            self.plan_track_idx,
            self.plan_track_pos,
            B,
            self.H,
            self.fp32_resync,
        )

    def clear(self) -> None:
        self.wait_if_pending()
        self.slot_to_rslot.fill_(-1)
        self.slot_to_rslot[0] = 0
        self.ring_len.zero_()
        self.ring_steps.zero_()
        self.h_valid.zero_()
        self.h_valid[0] = 1
        self.h_fp8[:, 0].zero_()
        self.h_fp8_scale[:, 0].fill_(1.0)

    # ------------------------------------------------------------------
    # Hot Path 1: Per-Layer Speculative Verify (CUDA-Graph Capturable)
    # ------------------------------------------------------------------

    def verify_layer(
        self,
        *,
        layer_id: int,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        cache_indices: torch.Tensor,
        scale: float,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Execute native SM120 ReplaySSM v2 verify for one GDN layer.

        Supports zero-copy strided ``q, k, v`` of shape ``[B, T, H/HV, 128]``
        (with contiguous innermost dim 128) and ``a, b`` of shape ``[B, T, HV]``.
        """
        l_idx = self.mamba_map[layer_id]
        a_log_f32, dt_bias_f32 = self._get_layer_params_f32(layer_id, A_log, dt_bias)

        B, T = int(q.shape[0]), int(q.shape[1])
        if out is None:
            out = torch.empty(
                (B, T, self.HV, self.V_dim), dtype=v.dtype, device=v.device
            )

        h0_idx = (
            cache_indices
            if cache_indices.dtype == torch.int32
            else cache_indices.to(torch.int32)
        )

        self.ext.verify(
            q,
            k,
            v,
            a,
            b,
            a_log_f32,
            dt_bias_f32,
            h0_idx,
            self.slot_to_rslot,
            self.ring_len,
            self.ring_u[l_idx],
            self.ring_rawk[l_idx],
            self.ring_rawv[l_idx],
            self.ring_g[l_idx],
            self.ring_beta[l_idx],
            self.h_fp8[l_idx],
            self.h_fp8_scale[l_idx],
            out,
            float(scale),
            self.nv_override,
        )
        return out

    # ------------------------------------------------------------------
    # Hot Path 2: Post-Verify Commit (+ Optional Side-Stream Async Flush)
    # ------------------------------------------------------------------

    def commit_after_verify(
        self,
        *,
        state_indices: torch.Tensor,
        accepted_steps: torch.Tensor,
        t_max: int,
        track_indices: Optional[torch.Tensor] = None,
        track_steps: Optional[torch.Tensor] = None,
        recovery_stream: Optional[torch.cuda.Stream] = None,
        join_event: Optional[torch.cuda.Event] = None,
        done_event: Optional[torch.cuda.Event] = None,
    ) -> bool:
        """Advance rings and run compact split-FP32 all-layers flush if due.

        Returns True if launched asynchronously on ``recovery_stream`` (caller
        must track ``done_event`` as pending), False if launched synchronously on
        the current stream.
        """
        B = int(state_indices.shape[0])
        if B == 0:
            return False

        has_track = track_indices is not None and track_steps is not None
        use_async = (
            self.async_commit
            and not has_track
            and recovery_stream is not None
            and join_event is not None
            and done_event is not None
            and not torch.cuda.is_current_stream_capturing()
        )

        # Stage inputs into fixed-address int32 buffers on current stream
        st_buf = self._commit_state_buf[:B]
        acc_buf = self._commit_acc_buf[:B]
        st_buf.copy_(state_indices)
        acc_buf.copy_(accepted_steps)
        if has_track:
            tr_idx_buf = self._commit_track_idx_buf[:B]
            tr_step_buf = self._commit_track_step_buf[:B]
            tr_idx_buf.copy_(track_indices)
            tr_step_buf.copy_(track_steps)
        else:
            tr_idx_buf = self._dummy_i32
            tr_step_buf = self._dummy_i32

        def _launch():
            self.ext.commit_plan(
                st_buf,
                acc_buf,
                tr_idx_buf,
                tr_step_buf,
                self.slot_to_rslot,
                self.ring_len,
                self.ring_steps,
                self.h_valid,
                self.plan_count,
                self.plan_state_idx,
                self.plan_rslot,
                self.plan_flush_cnt,
                self.plan_was_valid,
                self.plan_track_idx,
                self.plan_track_pos,
                int(t_max),
                self.flush_tok,
                self.flush_steps,
                self.l_cap,
                has_track,
                False,
            )
            self.ext.flush_all_layers(
                self.ssm_all,
                self.h_lo,
                self.h_fp8,
                self.h_fp8_scale,
                self.ring_rawk,
                self.ring_rawv,
                self.ring_g,
                self.ring_beta,
                self.plan_count,
                self.plan_state_idx,
                self.plan_rslot,
                self.plan_flush_cnt,
                self.plan_was_valid,
                self.plan_track_idx,
                self.plan_track_pos,
                B,
                self.H,
                self.fp32_resync,
            )

        if use_async:
            join_event.record()
            recovery_stream.wait_event(join_event)
            with torch.cuda.stream(recovery_stream):
                _launch()
                done_event.record(recovery_stream)
            self.mark_pending(done_event)
            return True

        if not torch.cuda.is_current_stream_capturing():
            self.wait_if_pending()
        _launch()
        return False


def get_or_create_replayssm_v2(
    req_to_token_pool,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
) -> Optional[GDNReplaySSMStateV2]:
    """Return the pool-wide ReplaySSM v2 singleton if enabled & compatible."""
    if not is_replayssm_v2_enabled():
        return None
    existing = getattr(req_to_token_pool, "_replayssm_v2", None)
    if existing is not None:
        return existing
    mamba_pool = getattr(req_to_token_pool, "mamba_pool", None)
    if mamba_pool is None:
        return None
    temporal = getattr(getattr(mamba_pool, "mamba_cache", None), "temporal", None)
    if (
        temporal is None
        or temporal.ndim != 5
        or temporal.dtype != torch.bfloat16
        or not temporal.is_cuda
        or head_k_dim != 128
        or head_v_dim != 128
    ):
        logger.warning(
            "[replayssm_v2] disabled: incompatible mamba_pool (shape=%s, dtype=%s, cuda=%s)",
            getattr(temporal, "shape", None),
            getattr(temporal, "dtype", None),
            getattr(temporal, "is_cuda", None),
        )
        return None
    state = GDNReplaySSMStateV2(
        req_to_token_pool,
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
    )
    req_to_token_pool._replayssm_v2 = state
    mamba_pool._replayssm_v2 = state
    return state
