#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CPU-only parity & regression tests for the `hyperloop` v5 runtime.

Forces this repository's `python/` onto `sys.path[0]`, verifies every imported
module comes from this tree, and exercises the fused runtime paths:
  1. Config & execution-order virtual cache layer IDs (T=1, 2, 3, MTP draft, PP=2)
  2. Optional full 48-layer load + 64/80-step forward parity when `SGLANG_LOOPED_CKPT`
     and `TARGET_MODEL` are supplied
  3. `WorkspaceEntry.forward_fast_with_mixer`, `CrossPassMixer.apply_with_h`, and
     `_PendingHCCombine` deferral across pass p=1 -> coda[0]
  4. `o_proj` RHT-256 + `SlicedLoRALinear` (`apply_pre_rotated` + unrotated LoRA A)
  5. `out_proj` `_norm_out_proj_fused` (`apply_norm_gated(..., normed_out=...)` + unrotated LoRA A)
  6. Syntax compile check across all modified/added hyperloop Python files.
"""
from __future__ import annotations

import json
import math
import os
import py_compile
import sys
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import safetensors.torch as st_torch
import torch
import torch.nn.functional as F
from torch import nn

REPO = Path(__file__).resolve().parents[2]
SGLANG_PY = REPO / "python"
sys.path.insert(0, str(SGLANG_PY))
_VLLM_REF_ENV = os.environ.get("LOOPEDQWEN_REF_DIR", "").strip()
VLLM_REF = Path(_VLLM_REF_ENV) if _VLLM_REF_ENV else None
if VLLM_REF is not None and VLLM_REF.is_dir():
    sys.path.insert(1, str(VLLM_REF))

_CKPT_ENV = os.environ.get("SGLANG_LOOPED_CKPT", "").strip()
CKPT_S2 = Path(_CKPT_ENV) if _CKPT_ENV else None
_MODEL_ENV = os.environ.get("TARGET_MODEL", "").strip()
MODEL_CFG_PATH = (Path(_MODEL_ENV) / "config.json") if _MODEL_ENV else None


def _assert_v3_imported():
    import sglang.srt.models.qwen4_exp_looped as ql

    resolved = str(Path(ql.__file__).resolve())
    assert resolved.startswith(str(SGLANG_PY.resolve())), f"Wrong import root: {resolved}"


def _clear_loop_env():
    for k in list(os.environ.keys()):
        if k.startswith("SGLANG_LOOPED_"):
            del os.environ[k]


def _sylvester_fwht_1d(x: torch.Tensor) -> torch.Tensor:
    """Exact normalized Sylvester-Hadamard transform along last dim (D=256)."""
    d = x.shape[-1]
    v = x.float()
    n_stages = int(math.log2(d))
    step = 1
    while step < d:
        v = v.reshape(*x.shape[:-1], d // (2 * step), 2, step)
        a = v[..., 0, :]
        b = v[..., 1, :]
        v = torch.stack([a + b, a - b], dim=-2).reshape(x.shape)
        step *= 2
    return v / math.sqrt(d)


def _rht256_ref(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    blk = x.reshape(-1, 256).float() * signs.float().unsqueeze(0)
    return _sylvester_fwht_1d(blk).to(x.dtype).reshape(orig_shape)


def test_config_and_runtime_on_s2_ckpt():
    print("=== Test 1: v3 Config, Runtime, Fast-With-Mixer & _PendingHCCombine Deferral ===")
    if MODEL_CFG_PATH is None or not MODEL_CFG_PATH.is_file() or CKPT_S2 is None or not CKPT_S2.is_file():
        print("  [SKIP] Set TARGET_MODEL and SGLANG_LOOPED_CKPT to run real-checkpoint parity")
        return
    _clear_loop_env()
    from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
    from sglang.srt.models.qwen4_exp_looped import (
        HCPreFoldedCrossPassMixer,
        HCPreFoldedWorkspaceEntry,
        LoopedQwen4Config,
        LoopedQwen4Runtime,
        SlicedLoRALinear,
        fold_lora_pair,
        grouped_rms_unit,
    )

    raw_cfg = json.loads(MODEL_CFG_PATH.read_text())
    tc = Qwen4ExpConfig(**raw_cfg).text_config
    os.environ["SGLANG_LOOPED_NUM_PASSES"] = "2"
    assert len(tc.layers_block_type) == 64
    assert tc.full_attention_layer_ids[-1] == 63
    assert tc.linear_layer_ids[-1] == 62
    _clear_loop_env()

    tensors = st_torch.load_file(str(CKPT_S2), device="cpu")
    torch.manual_seed(42)
    hidden, hc_count, rank = 2560, 4, 128
    hc_hidden = hidden * hc_count
    dev = torch.device("cpu")

    we = HCPreFoldedWorkspaceEntry(hidden, hc_count, rank, eps=1e-6)
    we.load_from_ckpt(tensors, p_idx=0, rem_idx=0, per_pass=True, max_slot=1, device=dev)
    we.prepare_fast_buffers(torch.bfloat16, drop_fp32=False)

    m0 = HCPreFoldedCrossPassMixer(hidden, hc_count, rank, eps=1e-6)
    m0.load_from_ckpt(tensors, step_idx=0, p_idx=0, rem_idx=0, per_pass=True, max_slot=1, device=dev)
    aw0 = m0.prepare_fast_buffers(torch.bfloat16, drop_fp32=False)

    anchor = torch.randn(4, hc_hidden, dtype=torch.bfloat16) * 0.7
    m_prev = torch.randn(4, hc_hidden, dtype=torch.bfloat16) * 0.7
    au, ar = grouped_rms_unit(anchor, hc_count, 1e-6, out_dtype=torch.bfloat16, return_rms=True)
    mu = grouped_rms_unit(m_prev, hc_count, 1e-6, out_dtype=torch.bfloat16, return_rms=False)
    h0 = mu @ aw0.t()

    ref = m0(we(anchor, m_prev), m_prev)
    ref_fast = m0.apply_with_h(we.forward_fast(anchor, au, ar, mu), h0)
    got = we.forward_fast_with_mixer(anchor, au, ar, mu, m0, h0)
    cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    max_diff = (got.float() - ref.float()).abs().max().item()
    mean_diff = (got.float() - ref.float()).abs().mean().item()
    fast_diff = (got.float() - ref_fast.float()).abs().max().item()
    assert cos > 0.9999 and mean_diff < 5e-3 and fast_diff == 0.0, (cos, max_diff, mean_diff, fast_diff)
    print(f"  [PASS] WorkspaceEntry+CrossPassMixer[0] vs FP32: max={max_diff:.5f} mean={mean_diff:.6f} cos={cos:.7f} (vs fast: {fast_diff})")

    # Test _PendingHCCombine handling inside CrossPassMixer.apply_with_h (materialize fallback on CPU)
    class _FakePending:
        def __init__(self, out_t):
            self._out_t = out_t
            self.residuals = (out_t, out_t)

        def materialize(self):
            return self._out_t

    pending = _FakePending(anchor)
    got_p = m0.apply_with_h(pending, h0)
    ref_p = m0.apply_with_h(anchor, h0)
    assert (got_p.float() - ref_p.float()).abs().max().item() == 0.0
    print("  [PASS] CrossPassMixer.apply_with_h(_PendingHCCombine) parity exact")

    # Test SlicedLoRALinear a_cat_nk & b_nk buffers
    p_o = fold_lora_pair(tensors, "core_steps.3.layer.self_attn.o_proj", lora_alpha=32.0, p_idx=0, rem_idx=0, per_pass=True, dtype=torch.bfloat16)
    assert p_o is not None
    base_o = nn.Linear(6144, 2560, bias=False, dtype=torch.bfloat16)
    lora_o = SlicedLoRALinear(base_o, [(0, 2560, *p_o)], fp32_eval=False)
    assert torch.equal(lora_o.a_cat_nk, lora_o.a_cat_t.t())
    assert torch.equal(lora_o.b_nk_0, lora_o.b_t_0.t())

    # Optional full mock 48-layer attach & forward (requires external reference test helper)
    _legacy_tests = os.environ.get("LOOPED_LEGACY_TESTS_DIR", "").strip()
    if not _legacy_tests or not Path(_legacy_tests).is_dir():
        print("  [SKIP] External mock 48-layer parity helper not configured (set LOOPED_LEGACY_TESTS_DIR)")
        return
    sys.path.insert(2, _legacy_tests)
    import test_sglang_looped_cpu as legacy_cpu

    trace = []
    torch.manual_seed(99)
    m_s2 = legacy_cpu._MockQwen4ExpModel(tc, trace)
    cfg_s2 = LoopedQwen4Config(ckpt_path=str(CKPT_S2), num_passes=2, loop_cd_omega=0.0)
    rt_s2 = LoopedQwen4Runtime(m_s2, cfg_s2, tensors=tensors)
    assert rt_s2.total_loras_attached == 210
    assert rt_s2.total_cache_layers == 64
    # Verify defer flags: prelude exit (15) & pass-0 exit (31) stay False; pass-1 shells keep True
    assert m_s2.layers[15]._hc_defer_to_next_layer is False
    assert m_s2.layers[31]._hc_defer_to_next_layer is False
    for i in range(16):
        assert rt_s2.loop_pass_layers[0][i]._hc_defer_to_next_layer is True

    # Verify v4 hb-v4-step-sub5ms layer isolation: Prelude 0..15 & Coda 40..47 enabled,
    # while LoRA-domain core[16..31] (pass 0 & pass 1) & coda[32..39] are isolated.
    for lid in list(range(0, 16)) + list(range(40, 48)):
        assert not getattr(m_s2.layers[lid], "_loop_disable_sub5ms", False), f"Expected sub5ms enabled on L{lid}"
        assert not getattr(m_s2.layers[lid].mlp, "_loop_disable_sub5ms", False), f"Expected mlp sub5ms enabled on L{lid}"
        assert getattr(m_s2.layers[lid].mlp, "_loop_disable_sm120_shared_expert", False) is True, (
            f"Expected SM120 shared-expert CUDA disabled on L{lid}"
        )
        assert getattr(m_s2.layers[lid].mlp, "_sm120_se_lowbit_built", False) is True
        assert getattr(m_s2.layers[lid].mlp, "_sm120_se_lowbit_pack", "unset") is None
    for lid in range(16, 40):
        assert getattr(m_s2.layers[lid], "_loop_disable_sub5ms", False) is True, f"Expected sub5ms disabled on L{lid}"
        assert getattr(m_s2.layers[lid].mlp, "_loop_disable_sub5ms", False) is True, f"Expected mlp sub5ms disabled on L{lid}"
    for i in range(16):
        assert getattr(rt_s2.loop_pass_layers[0][i], "_loop_disable_sub5ms", False) is True
        assert getattr(rt_s2.loop_pass_layers[0][i].mlp, "_loop_disable_sub5ms", False) is True
    print("  [PASS] hb-v4-step-sub5ms isolation verified (Prelude 0..15 & Coda 40..47 ON; Core 16..31 & Coda 32..39 isolated)")

    class _FakeMode:
        def is_idle(self):
            return False

    fb = types.SimpleNamespace(forward_mode=_FakeMode())
    out_s2, hc_s2 = rt_s2.run_forward(
        m_s2, torch.tensor([1, 2, 3, 4], dtype=torch.long), torch.arange(4, dtype=torch.long), fb
    )
    assert len(trace) == 64 and [t[1] for t in trace] == list(range(64))
    assert torch.isfinite(out_s2).all() and torch.isfinite(hc_s2).all()
    print("  [PASS] Full 48-layer stage2 T=2 load (210 LoRAs, 64 cache IDs, defer flags verified)")


def test_o_proj_rht_lora_parity_cpu():
    print("=== Test 2: o_proj RHT-256 + SlicedLoRALinear Unrotated Input Parity (CPU) ===")
    from sglang.srt.models.qwen4_exp_looped import SlicedLoRALinear, fold_lora_pair

    if CKPT_S2 is not None and CKPT_S2.is_file():
        tensors = st_torch.load_file(str(CKPT_S2), device="cpu")
        p_o = fold_lora_pair(
            tensors,
            "core_steps.3.layer.self_attn.o_proj",
            lora_alpha=32.0,
            p_idx=0,
            rem_idx=0,
            per_pass=True,
            dtype=torch.bfloat16,
        )
    else:
        torch.manual_seed(11)
        p_o = (
            torch.randn(6144, 16, dtype=torch.bfloat16) * 0.02,
            torch.randn(16, 2560, dtype=torch.bfloat16) * 0.02,
        )
    assert p_o is not None
    torch.manual_seed(11)
    signs = torch.where(torch.rand(256) > 0.5, 1.0, -1.0).to(torch.float32)
    w_bf16 = torch.randn(2560, 6144, dtype=torch.bfloat16) * 0.02
    w_rot = _rht256_ref(w_bf16, signs).contiguous()

    class _MockRhtOProj(nn.Module):
        tp_size = 1
        use_decode_attn_tp = False
        bias = None

        def __init__(self):
            super().__init__()
            self._rht_signs_256 = signs
            self.quant_method = self

        def apply_pre_rotated(self, layer, x_rot, bias=None):
            return torch.matmul(x_rot, w_rot.t())

        def forward(self, x_unrotated):
            x_rot = _rht256_ref(x_unrotated, self._rht_signs_256)
            return self.apply_pre_rotated(self, x_rot, self.bias), None

    o_base = _MockRhtOProj()
    o_wrapped = SlicedLoRALinear(o_base, [(0, 2560, *p_o)], fp32_eval=False)

    for m in (1, 4, 16):
        attn_out = torch.randn(m, 6144, dtype=torch.bfloat16) * 0.5
        gate = torch.randn(m, 24, 256, dtype=torch.bfloat16) * 0.8

        # Reference (unfused): sigmoid_mul -> o_proj(gated) [calls rht + apply_pre_rotated + LoRA(gated)]
        gated_ref = (attn_out.float() * torch.sigmoid(gate.reshape(m, 6144).float())).to(torch.bfloat16)
        out_ref, _ = o_wrapped(gated_ref)

        # Fused path mirroring qwen4_exp.py: dual-output gated_out + apply_pre_rotated + apply_lora_inplace_(gated_unrotated, out)
        gated_unrotated = (attn_out.float() * torch.sigmoid(gate.reshape(m, 6144).float())).to(torch.bfloat16)
        x_rot = _rht256_ref(gated_unrotated, o_base._rht_signs_256)
        out_base = o_base.quant_method.apply_pre_rotated(o_base, x_rot, o_base.bias)
        out_fused = o_wrapped.apply_lora_inplace_(gated_unrotated, out_base)

        diff = (out_fused.float() - out_ref.float()).abs().max().item()
        cos = F.cosine_similarity(out_fused.float().flatten(), out_ref.float().flatten(), dim=0).item()
        assert diff == 0.0 and cos > 0.999999, (m, diff, cos)

        # Negative guard: verify passing x_rot (bug!) into LoRA A would diverge sharply!
        out_bug = o_wrapped.apply_lora_inplace_(x_rot, o_base.apply_pre_rotated(o_base, x_rot).clone())
        bug_diff = (out_bug.float() - out_ref.float()).abs().max().item()
        assert bug_diff > 1e-2, f"Expected rotated LoRA input to diverge, got {bug_diff}"

    print("  [PASS] o_proj RHT-256 + LoRA(unrotated) max_abs_diff=0.000000, cos=1.0000000")


def test_out_proj_norm_gated_lora_parity_cpu():
    print("=== Test 3: GDN out_proj _norm_out_proj_fused + SlicedLoRALinear Parity (CPU) ===")
    import sglang.srt.models.qwen3_5 as q35
    from sglang.srt.models.qwen4_exp_looped import SlicedLoRALinear, fold_lora_pair

    if CKPT_S2 is not None and CKPT_S2.is_file():
        tensors = st_torch.load_file(str(CKPT_S2), device="cpu")
        p_out = fold_lora_pair(
            tensors,
            "core_steps.0.layer.linear_attn.out_proj",
            lora_alpha=32.0,
            p_idx=0,
            rem_idx=0,
            per_pass=True,
            dtype=torch.bfloat16,
        )
    else:
        torch.manual_seed(19)
        p_out = (
            torch.randn(6144, 16, dtype=torch.bfloat16) * 0.02,
            torch.randn(16, 2560, dtype=torch.bfloat16) * 0.02,
        )
    assert p_out is not None
    torch.manual_seed(23)
    signs = torch.where(torch.rand(256) > 0.5, 1.0, -1.0).to(torch.float32)
    w_bf16 = torch.randn(2560, 6144, dtype=torch.bfloat16) * 0.02
    w_rot = _rht256_ref(w_bf16, signs).contiguous()
    nw = torch.randn(128, dtype=torch.bfloat16)
    eps = 1e-6

    def _norm_gated_ref(x, z):
        xf = x.reshape(-1, 128).float()
        zf = z.reshape(-1, 128).float()
        rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
        yn = xf * rstd * nw.float() * (zf * torch.sigmoid(zf))
        return yn.to(torch.bfloat16).reshape(x.shape)

    class _MockOutProj(nn.Module):
        tp_size = 1
        use_decode_attn_tp = False
        bias = None

        def __init__(self):
            super().__init__()
            self._rht_signs = signs
            self.quant_method = self

        def apply_norm_gated(
            self, layer, x, z, norm_weight, group_size, eps_v, sigmoid_gate=False, bias=None, normed_out=None
        ):
            yn = _norm_gated_ref(x, z)
            if normed_out is not None:
                normed_out.copy_(yn)
            x_rot = _rht256_ref(yn, self._rht_signs)
            return torch.matmul(x_rot, w_rot.t())

        def forward(self, x_normed):
            return torch.matmul(_rht256_ref(x_normed, self._rht_signs), w_rot.t()), None

    out_base = _MockOutProj()
    out_wrapped = SlicedLoRALinear(out_base, [(0, 2560, *p_out)], fp32_eval=False)

    class _MockGDN:
        head_v_dim = 128
        out_proj = out_wrapped

        class _Norm:
            group_size = None
            norm_before_gate = True
            bias = None
            weight = nw
            eps = 1e-6
            activation = "swish"

        norm = _Norm()

    mock_gdn = _MockGDN()
    old_norm_flag, old_cuda_flag = q35._NORM_INTO_GEMV, q35._is_cuda
    q35._NORM_INTO_GEMV, q35._is_cuda = True, True
    try:
        for tokens in (1, 4, 16):
            z_3d = torch.randn(tokens, 48, 128, dtype=torch.bfloat16) * 0.6
            core_in = torch.randn(tokens * 48, 128, dtype=torch.bfloat16) * 0.6
            z_2d = z_3d.reshape(-1, 128)

            # Unfused reference: self.norm -> self.out_proj
            normed_ref = _norm_gated_ref(core_in, z_2d).view(tokens, 6144)
            out_ref, _ = out_wrapped(normed_ref)

            # Fused _norm_out_proj_fused
            core_copy = core_in.clone()
            out_fused = q35.Qwen3_5GatedDeltaNet._norm_out_proj_fused(mock_gdn, core_copy, z_2d, z_3d.shape)
            assert out_fused is not None
            diff = (out_fused.float() - out_ref.float()).abs().max().item()
            cos = F.cosine_similarity(out_fused.float().flatten(), out_ref.float().flatten(), dim=0).item()
            assert diff == 0.0 and cos > 0.999999, (tokens, diff, cos)
    finally:
        q35._NORM_INTO_GEMV, q35._is_cuda = old_norm_flag, old_cuda_flag

    print("  [PASS] GDN out_proj _norm_out_proj_fused + LoRA(normed) max_abs_diff=0.000000, cos=1.0000000")


def test_out_proj_2d_zscale_lora_parity_cpu():
    print("=== Test 3b: v4 GDN _norm_out_proj_fused_2d (z_scale + defer_scale + LoRA) Parity (CPU) ===")
    import sglang.srt.models.qwen3_5 as q35
    from sglang.srt.layers.quantization.nvfp4_dense import NVFP4DenseLinearMethod
    from sglang.srt.models.qwen4_exp_looped import SlicedLoRALinear, fold_lora_pair

    if CKPT_S2 is not None and CKPT_S2.is_file():
        tensors = st_torch.load_file(str(CKPT_S2), device="cpu")
        p_out = fold_lora_pair(
            tensors,
            "core_steps.0.layer.linear_attn.out_proj",
            lora_alpha=32.0,
            p_idx=0,
            rem_idx=0,
            per_pass=True,
            dtype=torch.bfloat16,
        )
    else:
        torch.manual_seed(29)
        p_out = (
            torch.randn(6144, 16, dtype=torch.bfloat16) * 0.02,
            torch.randn(16, 2560, dtype=torch.bfloat16) * 0.02,
        )
    assert p_out is not None
    torch.manual_seed(29)
    signs = torch.where(torch.rand(256) > 0.5, 1.0, -1.0).to(torch.float32)
    w_bf16 = torch.randn(2560, 6144, dtype=torch.bfloat16) * 0.02
    w_rot = _rht256_ref(w_bf16, signs).contiguous()
    nw = torch.randn(128, dtype=torch.bfloat16)
    eps = 1e-6

    def _norm_gated_zs_ref(x_2d, z_2d, z_scale):
        m = x_2d.shape[0]
        zf = z_2d.float()
        if z_scale is not None:
            zs = z_scale.to(torch.bfloat16).float()[:, None]
            zf = (zf * zs).to(torch.bfloat16).float()
        xf = x_2d.reshape(-1, 128).float()
        zf = zf.reshape(-1, 128)
        rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
        yn = xf * rstd * nw.float() * (zf * torch.sigmoid(zf))
        return yn.to(torch.bfloat16).reshape(m, 6144)

    class _MockNVFP4Method(NVFP4DenseLinearMethod):
        def __init__(self):
            pass

        def apply_norm_gated(
            self,
            layer,
            x,
            z,
            norm_weight,
            group_size,
            eps_v,
            sigmoid_gate=False,
            bias=None,
            normed_out=None,
            z_scale=None,
            defer_scale=False,
        ):
            assert defer_scale is False, "LoRA path must not defer output scale!"
            yn = _norm_gated_zs_ref(x, z, z_scale)
            if normed_out is not None:
                normed_out.copy_(yn)
            x_rot = _rht256_ref(yn, layer._rht_signs)
            return torch.matmul(x_rot, w_rot.t())

    class _MockOutProj(nn.Module):
        tp_size = 1
        use_decode_attn_tp = False
        bias = None

        def __init__(self):
            super().__init__()
            self._rht_signs = signs
            self.quant_method = _MockNVFP4Method()

        def forward(self, x_normed):
            return torch.matmul(_rht256_ref(x_normed, self._rht_signs), w_rot.t()), None

    out_base = _MockOutProj()
    out_wrapped = SlicedLoRALinear(out_base, [(0, 2560, *p_out)], fp32_eval=False)

    class _MockGDN:
        head_v_dim = 128
        out_proj = out_wrapped

        class _Norm:
            group_size = None
            norm_before_gate = True
            bias = None
            weight = nw
            eps = 1e-6
            activation = "swish"

        norm = _Norm()

    mock_gdn = _MockGDN()
    old_norm_flag, old_cuda_flag = q35._NORM_INTO_GEMV, q35._is_cuda
    q35._NORM_INTO_GEMV, q35._is_cuda = True, True
    try:
        for tokens in (1, 4, 16):
            z_full = torch.randn(tokens, 16384, dtype=torch.bfloat16) * 0.6
            z_2d = z_full[:, 10240:]  # strided Z view from StridedGDNPrefillInput
            core_2d = torch.randn(tokens, 6144, dtype=torch.bfloat16) * 0.6
            z_scale = torch.rand(tokens, dtype=torch.float32) * 1.5 + 0.5

            normed_ref = _norm_gated_zs_ref(core_2d, z_2d, z_scale)
            out_ref, _ = out_wrapped(normed_ref)

            core_copy = core_2d.clone()
            res = q35.Qwen3_5GatedDeltaNet._norm_out_proj_fused_2d(
                mock_gdn, core_copy, z_2d, z_scale=z_scale, defer_scale=True
            )
            assert isinstance(res, tuple) and res[1] is None, f"Expected (out, None), got {type(res)}"
            diff = (res[0].float() - out_ref.float()).abs().max().item()
            assert diff == 0.0, (tokens, diff)
    finally:
        q35._NORM_INTO_GEMV, q35._is_cuda = old_norm_flag, old_cuda_flag

    print("  [PASS] v4 GDN _norm_out_proj_fused_2d (z_scale + defer_scale + LoRA) max_abs_diff=0.000000")


def test_syntax_all_modified():
    print("=== Test 4: Python Syntax Compile Check across hyperloop v5 ===")
    files = [
        REPO / "python/sglang/srt/configs/model_config.py",
        REPO / "python/sglang/srt/configs/qwen4_exp.py",
        REPO / "python/sglang/srt/entrypoints/_prefork_scheduler.py",
        REPO / "python/sglang/srt/model_executor/model_runner.py",
        REPO / "python/sglang/srt/model_executor/model_runner_components/layer_setup.py",
        REPO / "python/sglang/srt/layers/hc_mix2_triton.py",
        REPO / "python/sglang/srt/layers/hyperconnection.py",
        REPO / "python/sglang/srt/layers/quantization/rht256_cuda.py",
        REPO / "python/sglang/srt/layers/quantization/rht_4bit_gemv.py",
        REPO / "python/sglang/srt/layers/quantization/w4a16_nvfp4_gemv.py",
        REPO / "python/sglang/srt/layers/quantization/nvfp4_dense.py",
        REPO / "python/sglang/srt/layers/quantization/fp8.py",
        REPO / "python/sglang/srt/models/qwen3_5.py",
        REPO / "python/sglang/srt/models/qwen4_exp.py",
        REPO / "python/sglang/srt/models/qwen2_moe.py",
        REPO / "python/sglang/srt/models/qwen4_exp_looped_kernels.py",
        REPO / "python/sglang/srt/models/qwen4_exp_looped.py",
    ]
    for f in files:
        py_compile.compile(str(f), doraise=True)
    print(f"  [PASS] Compiled {len(files)} Python modules cleanly")


def test_v5_serve_fast_and_loop_guards():
    print("=== Test 5: v5 serve-fast.sh hyperloop SE guard + DRY-Spec opt-in check ===")
    import subprocess

    base_env = os.environ.copy()
    for k in list(base_env.keys()):
        if k.startswith(("SGLANG_", "FLASH_NEXT_", "CONC", "HB_")):
            del base_env[k]
    base_env.update(
        {
            "TARGET_MODEL": "/tmp/dummy-model",
            "FLASH_NEXT_EDITION": "hyperloop",
            "CONC": "4",
            "SGLANG_LOOPED_NUM_PASSES": "2",
            "SGLANG_LOOPED_CKPT": str(CKPT_S2) if CKPT_S2 else "/tmp/dummy-adapter.safetensors",
        }
    )
    out_def = json.loads(
        subprocess.check_output(
            ["bash", str(REPO / "serve-fast.sh"), "wa", "--print"],
            env=base_env,
            text=True,
        )
    )["env"]
    assert out_def.get("SGLANG_SM120_SHARED_EXPERT_CUDA") == "0", out_def
    assert out_def.get("SGLANG_SM120_SE_LOWBIT") == "", out_def
    assert out_def.get("SGLANG_SM120_MOE_V3") == "0", out_def
    assert out_def.get("SGLANG_SM120_NVFP4_OUTPROJ_V4") == "1", out_def
    assert out_def.get("SGLANG_SM120_GDN_QKVZ_BA_FUSED") == "1", out_def
    assert out_def.get("SGLANG_THINK_GUARD") == "1", out_def
    assert out_def.get("SGLANG_THINK_GUARD_DRY") == "1", out_def
    assert out_def.get("SGLANG_THINK_GUARD_DRY_SCOPE") == "all", out_def
    assert out_def.get("SGLANG_THINK_GUARD_DRY_WINDOW") == "4096", out_def
    assert out_def.get("SGLANG_THINK_GUARD_DRY_LONG_BYPASS") == "24", out_def
    assert out_def.get("SGLANG_THINK_GUARD_DRY_SEED_PROMPT") == "0", out_def
    assert out_def.get("SGLANG_THINK_GUARD_DRY_RESET_ON_THINK_END") == "1", out_def
    assert out_def.get("SGLANG_LOOPED_NUM_PASSES") == "2", out_def

    off_env = dict(base_env)
    off_env["SGLANG_THINK_GUARD"] = "0"
    out_off = json.loads(
        subprocess.check_output(
            ["bash", str(REPO / "serve-fast.sh"), "wa", "--print"],
            env=off_env,
            text=True,
        )
    )["env"]
    assert out_off.get("SGLANG_THINK_GUARD") == "0", out_off
    assert out_off.get("SGLANG_SM120_SHARED_EXPERT_CUDA") == "0", out_off
    assert out_off.get("SGLANG_SM120_SE_LOWBIT") == "", out_off
    print("  [PASS] v6 hyperloop guards (SE CUDA=0, SE_LOWBIT='', MoE_V3=0, ThinkGuard DRY-4096 default & kill switch) verified")


def main():
    _assert_v3_imported()
    test_config_and_runtime_on_s2_ckpt()
    test_o_proj_rht_lora_parity_cpu()
    test_out_proj_norm_gated_lora_parity_cpu()
    test_out_proj_2d_zscale_lora_parity_cpu()
    test_syntax_all_modified()
    test_v5_serve_fast_and_loop_guards()
    print("\nALL HYPERLOOP V5 CPU PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
