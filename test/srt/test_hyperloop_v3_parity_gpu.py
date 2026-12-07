#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""SM120 GPU parity verification for all `hyperloop` CUDA & Triton kernels.

Must be executed on a target SM120 GPU with `SGLANG_LOOPED_CKPT` set. Tests every kernel for
M in (1, 2, 4, 8, 16, 32) against pure PyTorch / reference implementations.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import safetensors.torch as st_torch
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "python"))

_CKPT_ENV = os.environ.get("SGLANG_LOOPED_CKPT", "").strip()
CKPT_S2 = Path(_CKPT_ENV) if _CKPT_ENV else None


def _check(name: str, got: torch.Tensor, ref: torch.Tensor, max_tol: float = 0.032, min_cos: float = 0.9999):
    diff = (got.float() - ref.float()).abs()
    max_d = diff.max().item()
    mean_d = diff.mean().item()
    cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos >= min_cos and max_d <= max_tol, f"{name} FAIL: max={max_d} mean={mean_d} cos={cos}"
    return max_d, mean_d, cos


def _sylvester_fwht_1d(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    v = x.float()
    step = 1
    while step < d:
        v = v.reshape(*x.shape[:-1], d // (2 * step), 2, step)
        a, b = v[..., 0, :], v[..., 1, :]
        v = torch.stack([a + b, a - b], dim=-2).reshape(x.shape)
        step *= 2
    return v / math.sqrt(d)


def _rht256_ref(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return _sylvester_fwht_1d(x.reshape(-1, 256).float() * signs.float().unsqueeze(0)).to(x.dtype).reshape(x.shape)


def test_rht256_dual_outputs():
    print("=== GPU Test 1: rht256_sm120 CUDA & Triton dual-output parity ===", flush=True)
    import sglang.srt.layers.quantization.rht_4bit_gemv as r4
    from sglang.srt.layers.quantization.rht_4bit_gemv import (
        fused_gated_rmsnorm_rht,
        fused_sigmoid_mul_rht256,
    )

    dev = torch.device("cuda")
    torch.manual_seed(7)
    signs = torch.where(torch.rand(256, device=dev) > 0.5, 1.0, -1.0).to(torch.float32)
    nw = torch.randn(128, dtype=torch.bfloat16, device=dev)
    eps = 1e-6

    orig_cuda_flag = r4._HB_1K_RHT_CUDA
    try:
        for use_cuda in (True, False):
            r4._HB_1K_RHT_CUDA = use_cuda
            tag = "CUDA" if use_cuda else "Triton"
            for m in (1, 2, 4, 8, 16, 32):
                attn = torch.randn(m, 6144, dtype=torch.bfloat16, device=dev) * 0.6
                gate = torch.randn(m, 24, 256, dtype=torch.bfloat16, device=dev) * 0.8
                gated_ref = (attn.float() * torch.sigmoid(gate.reshape(m, 6144).float())).to(torch.bfloat16)
                rot_ref = _rht256_ref(gated_ref, signs)

                gated_got = attn.clone()
                rot_got = fused_sigmoid_mul_rht256(
                    gated_got, gate, signs, inplace=False, gated_out=gated_got
                )
                _check(f"sigmoid_mul_rht256[{tag},M={m}].gated", gated_got, gated_ref, max_tol=0.016, min_cos=0.99999)
                _check(f"sigmoid_mul_rht256[{tag},M={m}].rot", rot_got, rot_ref, max_tol=0.032, min_cos=0.9999)

                for sg in (False, True):
                    x = torch.randn(m, 6144, dtype=torch.bfloat16, device=dev) * 0.6
                    z = torch.randn(m, 6144, dtype=torch.bfloat16, device=dev) * 0.7
                    xf = x.reshape(-1, 128).float()
                    zf = z.reshape(-1, 128).float()
                    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
                    g_val = torch.sigmoid(zf) if sg else (zf * torch.sigmoid(zf))
                    normed_ref = (xf * rstd * nw.float() * g_val).to(torch.bfloat16).reshape(m, 6144)
                    nrot_ref = _rht256_ref(normed_ref, signs)

                    normed_got = x.clone()
                    nrot_got = fused_gated_rmsnorm_rht(
                        normed_got, z, nw, eps, signs, head_dim=128, sigmoid_gate=sg, normed_out=normed_got
                    )
                    _check(f"norm_rht256[{tag},sg={sg},M={m}].normed", normed_got, normed_ref, max_tol=0.032, min_cos=0.9999)
                    _check(f"norm_rht256[{tag},sg={sg},M={m}].rot", nrot_got, nrot_ref, max_tol=0.032, min_cos=0.9999)

                    # v4 track7 z_scale + dual normed_out combined parity
                    zs = torch.rand(m, dtype=torch.float32, device=dev) * 1.4 + 0.3
                    z_sc = (z.float() * zs.to(torch.bfloat16).float()[:, None]).to(torch.bfloat16)
                    zf_sc = z_sc.reshape(-1, 128).float()
                    g_sc = torch.sigmoid(zf_sc) if sg else (zf_sc * torch.sigmoid(zf_sc))
                    normed_zs_ref = (xf * rstd * nw.float() * g_sc).to(torch.bfloat16).reshape(m, 6144)
                    nrot_zs_ref = _rht256_ref(normed_zs_ref, signs)

                    normed_zs_got = x.clone()
                    nrot_zs_got = fused_gated_rmsnorm_rht(
                        normed_zs_got, z, nw, eps, signs, head_dim=128, sigmoid_gate=sg, normed_out=normed_zs_got, z_scale=zs
                    )
                    _check(f"norm_rht256_zs[{tag},sg={sg},M={m}].normed", normed_zs_got, normed_zs_ref, max_tol=0.032, min_cos=0.9999)
                    _check(f"norm_rht256_zs[{tag},sg={sg},M={m}].rot", nrot_zs_got, nrot_zs_ref, max_tol=0.032, min_cos=0.9999)
    finally:
        r4._HB_1K_RHT_CUDA = orig_cuda_flag
    print("  [PASS] CUDA & Triton RHT-256 dual-output (+z_scale) parity across M=1..32", flush=True)


def test_looped_hc_and_workspace_kernels():
    print("=== GPU Test 2: grouped_rms_unit, WorkspaceEntry+Mixer[0], Combine+CrossPass ===", flush=True)
    from sglang.kernels.ops.elementwise.hc_combine import hc_combine_apply
    from sglang.srt.models.qwen4_exp import _PendingHCCombine
    from sglang.srt.models.qwen4_exp_looped import (
        HCPreFoldedCrossPassMixer,
        HCPreFoldedWorkspaceEntry,
        grouped_rms_unit,
    )
    from sglang.srt.models.qwen4_exp_looped_kernels import triton_grouped_rms_unit

    dev = torch.device("cuda")
    if CKPT_S2 is None or not CKPT_S2.is_file():
        print("  [SKIP] Set SGLANG_LOOPED_CKPT to run GPU mixer parity", flush=True)
        return
    tensors = st_torch.load_file(str(CKPT_S2), device="cpu")
    hidden, hc_count, rank = 2560, 4, 128
    hc_hidden = hidden * hc_count

    we = HCPreFoldedWorkspaceEntry(hidden, hc_count, rank, eps=1e-6)
    we.load_from_ckpt(tensors, p_idx=0, rem_idx=0, per_pass=True, max_slot=1, device=dev)
    we.prepare_fast_buffers(torch.bfloat16, drop_fp32=False)

    mx = HCPreFoldedCrossPassMixer(hidden, hc_count, rank, eps=1e-6)
    mx.load_from_ckpt(tensors, step_idx=3, p_idx=0, rem_idx=0, per_pass=True, max_slot=1, device=dev)
    aw_nk = mx.prepare_fast_buffers(torch.bfloat16, drop_fp32=False)

    # Minimal mock GatedResidual.combine for _PendingHCCombine.materialize()
    class _MockHC:
        def combine(self, bo, res, so=None, sg=None):
            return hc_combine_apply(bo, res[0], res[2], hc_count, hidden, shared_output=so, shared_gate=sg)

    torch.manual_seed(17)
    for m in (1, 2, 4, 8, 16, 32):
        anchor = torch.randn(m, hc_hidden, dtype=torch.bfloat16, device=dev) * 0.7
        m_prev = torch.randn(m, hc_hidden, dtype=torch.bfloat16, device=dev) * 0.7
        au_t, ar_t = triton_grouped_rms_unit(anchor, hc_count, 1e-6, out_dtype=torch.bfloat16, return_rms=True)
        # Compare against pure fp32 reference
        af = anchor.float().view(m, hc_count, hidden)
        ms = af.pow(2).mean(dim=-1, keepdim=True) + 1e-6
        inv = torch.rsqrt(ms)
        au_ref = (af * inv).view(m, hc_hidden).to(torch.bfloat16)
        ar_ref = (ms * inv).expand_as(af).reshape(m, hc_hidden).to(torch.bfloat16)
        _check(f"grouped_rms_unit[M={m}]", au_t, au_ref, max_tol=0.016, min_cos=0.99999)
        _check(f"grouped_rms[M={m}]", ar_t, ar_ref, max_tol=0.016, min_cos=0.99999)

        mu = grouped_rms_unit(m_prev, hc_count, 1e-6, out_dtype=torch.bfloat16, return_rms=False)
        h = torch.matmul(mu, aw_nk.t())

        ref_w = mx(we(anchor, m_prev), m_prev)
        got_w = we.forward_fast_with_mixer(anchor, au_t, ar_t, mu, mx, h)
        _check(f"workspace_crosspass[M={m}]", got_w, ref_w, max_tol=0.04, min_cos=0.9999)

        # Combine + CrossPassMixer (both plain and shared-expert join, splits=4 and splits=8)
        for splits in (4, 8):
            for with_shared in (False, True):
                bo = torch.randn(m, hidden, dtype=torch.bfloat16, device=dev) * 0.5
                partials = torch.randn(m, splits, hc_count, dtype=torch.float32, device=dev) * 0.3
                so = torch.randn(m, hidden, dtype=torch.bfloat16, device=dev) * 0.5 if with_shared else None
                sg = torch.rand(m, dtype=torch.float32, device=dev) if with_shared else None
                pend = _PendingHCCombine(_MockHC(), bo, (anchor, anchor, partials), so, sg)

                applied_ref = pend.materialize()
                out_ref = (applied_ref * mx.scale_x_fast)
                out_ref.addmm_(h, mx.mix_bg_fast)
                out_got = mx.apply_with_h(pend, h)
                _check(f"combine_crosspass[M={m},sp={splits},sh={with_shared}]", out_got, out_ref, max_tol=0.032, min_cos=0.99999)

    print("  [PASS] All WorkspaceEntry + CrossPassMixer + Combine Triton kernels match on SM120", flush=True)


def test_sliced_lora_triton_gpu():
    print("=== GPU Test 3: SlicedLoRALinear Triton shrink/expand/split/silu_mul ===", flush=True)
    from sglang.srt.models.qwen4_exp_looped import SlicedLoRALinear, fold_lora_pair

    dev = torch.device("cuda")
    if CKPT_S2 is None or not CKPT_S2.is_file():
        print("  [SKIP] Set SGLANG_LOOPED_CKPT to run GPU mixer parity", flush=True)
        return
    tensors = st_torch.load_file(str(CKPT_S2), device="cpu")

    def _pair(pfx):
        p = fold_lora_pair(tensors, pfx, lora_alpha=32.0, p_idx=0, rem_idx=0, per_pass=True, dtype=torch.bfloat16)
        assert p is not None
        return p[0].to(dev), p[1].to(dev)

    class _MockBase(nn.Module):
        def __init__(self, in_f, out_f):
            super().__init__()
            self.w = torch.randn(out_f, in_f, dtype=torch.bfloat16, device=dev) * 0.02

        def forward(self, x):
            return torch.matmul(x, self.w.t()), None

    def _ref_apply(base_out, x, slices):
        out = base_out.clone()
        for s, e, a_t, b_t in slices:
            delta = torch.matmul(torch.matmul(x, a_t), b_t)
            out[:, s:e].add_(delta)
        return out

    cases = [
        ("o_proj", 6144, 2560, None, [(0, 2560, *_pair("core_steps.3.layer.self_attn.o_proj"))]),
        ("mlp_gate", 2560, 512, None, [(0, 512, *_pair("core_steps.0.layer.mlp.gate"))]),
        ("qkv_proj", 2560, 13312, None, [
            (0, 12288, *_pair("core_steps.3.layer.self_attn.q_proj")),
            (12288, 12800, *_pair("core_steps.3.layer.self_attn.k_proj")),
            (12800, 13312, *_pair("core_steps.3.layer.self_attn.v_proj")),
        ]),
        ("in_proj_qkvz", 2560, 16384, 10240, [
            (0, 10240, *_pair("core_steps.0.layer.linear_attn.in_proj_qkv")),
            (10240, 16384, *_pair("core_steps.0.layer.linear_attn.in_proj_z")),
        ]),
        ("in_proj_ba", 2560, 96, 48, [
            (0, 48, *_pair("core_steps.0.layer.linear_attn.in_proj_b")),
            (48, 96, *_pair("core_steps.0.layer.linear_attn.in_proj_a")),
        ]),
        ("shared_gate_up", 2560, 1280, None, [
            (0, 640, *_pair("core_steps.0.layer.mlp.shared_expert.gate_proj")),
            (640, 1280, *_pair("core_steps.0.layer.mlp.shared_expert.up_proj")),
        ]),
    ]

    torch.manual_seed(31)
    for name, in_f, out_f, split_n, slices in cases:
        base = _MockBase(in_f, out_f)
        mod = SlicedLoRALinear(base, slices, fp32_eval=False).to(dev)
        for m in (1, 2, 4, 8, 16, 32):
            x = torch.randn(m, in_f, dtype=torch.bfloat16, device=dev) * 0.6
            base_out, _ = base(x)
            ref = _ref_apply(base_out, x, slices)
            got = mod.apply_lora_inplace_(x, base_out.clone())
            _check(f"lora_{name}[M={m}]", got, ref, max_tol=0.032, min_cos=0.9999)

            if split_n is not None:
                # Test both contiguous and strided-row stash views (like RecoverSSM ab_out)
                stash0 = torch.empty((m, split_n + 16), dtype=torch.bfloat16, device=dev)
                stash1 = torch.empty((m, (out_f - split_n) + 16), dtype=torch.bfloat16, device=dev)
                o0 = stash0[:, :split_n]
                o1 = stash1[:, : out_f - split_n]
                o0.copy_(base_out[:, :split_n])
                o1.copy_(base_out[:, split_n:])
                mod.apply_lora_split_inplace_(x, o0, o1, split_n)
                got_sp = torch.cat([o0, o1], dim=-1)
                _check(f"lora_split_{name}[M={m}]", got_sp, ref, max_tol=0.032, min_cos=0.9999)

            if name == "shared_gate_up":
                silu_got = mod.apply_lora_silu_mul(x, base_out)
                assert silu_got is not None
                g_ref, u_ref = ref.chunk(2, dim=-1)
                silu_ref = (F.silu(g_ref.float()) * u_ref.float()).to(torch.bfloat16)
                _check(f"lora_silu_mul[M={m}]", silu_got, silu_ref, max_tol=0.032, min_cos=0.9999)

    print("  [PASS] All Triton SlicedLoRALinear kernels match on SM120", flush=True)


def main():
    assert torch.cuda.is_available(), "CUDA required for GPU parity check"
    test_rht256_dual_outputs()
    test_looped_hc_and_workspace_kernels()
    test_sliced_lora_triton_gpu()
    print("\nALL HYPERLOOP V3 SM120 GPU PARITY TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
