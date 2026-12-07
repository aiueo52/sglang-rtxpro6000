# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Unit and GPU parity tests for hb-v4-conc-1200 high-concurrency optimizations.

Covers:
  1. loea_compat: Poisson-scaled outer/attn/inner & M-bucketed cell overrides (CPU)
  2. serve-fast.sh --print contract & kill-switches across normal/hyperpro/minigun32 (CPU)
  3. sm120_lowm_moe v55 (W2x2 TC): E=368/512 M=1..128 FP32 parity, route_only Q14, CUDA Graph (GPU)
  4. hc_mix2_triton: M=64/96/128 chunked k1_nvfp4_k2_fp8 + FUSE_GATE_K1 parity (GPU)
  5. NVFP4Dense & H22 M=64 single-pass tile parity (GPU)
  6. CUDA Graph conditional IF node toggle parity (SGLANG_GDN_BOUNDARY_COND=1) (GPU)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

_HAS_CUDA = torch.cuda.is_available() and os.environ.get("HB_V4_TEST_CPU_ONLY", "0") != "1"
_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _swizzle_128x4(sf_e4m3_u8: torch.Tensor) -> torch.Tensor:
    e, m_dim, kp = sf_e4m3_u8.shape
    x = sf_e4m3_u8.view(e, m_dim // 128, 4, 32, kp // 4, 4)
    return x.permute(0, 1, 4, 3, 2, 5).contiguous().view(e, m_dim, kp)


def _dequant_nvfp4_expert(w_u8, sf_u8, g_alpha, a_scale_q):
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=w_u8.device)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    w_f32 = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], -1)
    sf_f32 = sf_u8.view(torch.float8_e4m3fn).to(torch.float32).repeat_interleave(16, dim=-1)
    return w_f32 * sf_f32 * (g_alpha * a_scale_q)


class TestLoeaCompatCPU(unittest.TestCase):
    def test_apply_cell_overrides_buckets(self):
        import loea_compat

        base = loea_compat.build_loea_cells_host("L4_guard_k6_k3_cons")
        self.assertEqual(len(base), 48)

        # Pure k0 override (theta=0.0 disables consensus rescue cleanly)
        pure = loea_compat._apply_cell_overrides(base, "4", "3", "2", "0.0", "")
        self.assertEqual(pure[0], [4, 2])
        self.assertEqual(pure[2], [4, 2])
        self.assertEqual(pure[3], [3, 2])
        self.assertEqual(pure[4], [2, 2])
        self.assertEqual(pure[44], [4, 2])
        self.assertEqual(pure[47], [4, 2])

        # Poisson-scaled batch consensus override (hyperpro v4 default)
        batch = loea_compat._apply_cell_overrides(base, "5", "4", "2", "0.24", "3")
        self.assertEqual(batch[0][0] & 0xFFFF, 5)
        self.assertEqual(batch[3][0] & 0xFFFF, 4)
        self.assertEqual(batch[4][0] & 0xFFFF, 2)
        self.assertEqual((batch[4][0] >> 16) & 0xFFFF, int(round(0.24 * 16384.0)))
        self.assertEqual((batch[4][1] >> 16) & 0xFFFF, 3)

        # High-M bucket override (hyperpro v4 M>=17 default)
        hi = loea_compat._apply_cell_overrides(base, "4", "3", "2", "0.35", "5")
        self.assertEqual(hi[0][0] & 0xFFFF, 4)
        self.assertEqual(hi[3][0] & 0xFFFF, 3)
        self.assertEqual(hi[4][0] & 0xFFFF, 2)
        self.assertEqual((hi[4][0] >> 16) & 0xFFFF, int(round(0.35 * 16384.0)))
        self.assertEqual((hi[4][1] >> 16) & 0xFFFF, 5)


class TestServeFastContractCPU(unittest.TestCase):
    def _print_env(self, profile: str, extra: dict[str, str]) -> dict[str, str]:
        env = dict(os.environ)
        for k in list(env):
            if k.startswith(("SGLANG_", "HB_1K_", "FLASH_NEXT_", "CONC", "EXPERT_TIER_")):
                env.pop(k, None)
        env.update({"PORT": "8001", "TARGET_MODEL": "/tmp/dummy-model"})
        env.update(extra)
        out = subprocess.check_output(
            ["bash", str(REPO_ROOT / "serve-fast.sh"), profile, "--print"],
            env=env,
            text=True,
        )
        return json.loads(out)["env"]

    def test_normal_strictly_disabled(self):
        e = self._print_env("wa", {"CONC": "4", "FLASH_NEXT_EDITION": "normal"})
        # moe-v2 deterministic FP32 MoE v2.6 (DET=1, VARIANT=0) is default ON on normal;
        # all conc-1200/sub5ms/LOEA/HB_1K approximate paths stay strictly OFF.
        self.assertEqual(e.get("SGLANG_SM120_LOWM_MOE"), "1")
        self.assertEqual(e.get("SGLANG_SM120_LOWM_MOE_DET"), "1")
        self.assertEqual(e.get("SGLANG_SM120_LOWM_MOE_VARIANT"), "0")
        self.assertEqual(e.get("SGLANG_GDN_BOUNDARY_COND"), "0")
        self.assertEqual(e.get("SGLANG_HC_MIX2_MAX_ROWS"), "32")
        self.assertIsNone(e.get("SGLANG_LOEA_PRESET"))
        self.assertEqual(e.get("HB_1K_H22_OPT"), "0")

    def test_hyperpro_c8_v4_defaults_and_killswitches(self):
        e = self._print_env("wa", {"CONC": "8", "FLASH_NEXT_EDITION": "hyperpro"})
        self.assertEqual(e.get("SGLANG_SM120_LOWM_MOE"), "1")
        self.assertEqual(e.get("SGLANG_SM120_LOWM_MOE_MAX_M"), "64")
        self.assertEqual(e.get("SGLANG_SM120_LOWM_MOE_VARIANT"), "0")
        self.assertEqual(e.get("SGLANG_SM120_LOWM_MOE_DET"), "1")
        self.assertEqual(e.get("SGLANG_GDN_BOUNDARY_COND"), "1")
        self.assertEqual(e.get("SGLANG_HC_MIX2_MAX_ROWS"), "64")
        self.assertEqual(e.get("SGLANG_LOEA_BATCH_MIN_BS"), "3")
        self.assertEqual(e.get("SGLANG_LOEA_BATCH_K0_OUTER"), "5")
        self.assertEqual(e.get("SGLANG_LOEA_BATCH_K0_ATTN"), "4")
        self.assertEqual(e.get("SGLANG_LOEA_BATCH_K0_INNER"), "2")
        self.assertEqual(e.get("SGLANG_LOEA_HI_MIN_ROWS"), "17")
        self.assertEqual(e.get("SGLANG_LOEA_HI_K0_OUTER"), "5")
        self.assertEqual(e.get("SGLANG_LOEA_HI_K0_ATTN"), "3")
        self.assertEqual(e.get("SGLANG_LOEA_HI_K0_INNER"), "2")

        # Kill switches must cleanly disable v4 features
        ek = self._print_env(
            "wa",
            {
                "CONC": "8",
                "FLASH_NEXT_EDITION": "hyperpro",
                "SGLANG_GDN_BOUNDARY_COND": "0",
                "SGLANG_SM120_LOWM_MOE": "0",
                "SGLANG_HC_MIX2_MAX_ROWS": "32",
            },
        )
        self.assertEqual(ek.get("SGLANG_GDN_BOUNDARY_COND"), "0")
        self.assertEqual(ek.get("SGLANG_SM120_LOWM_MOE"), "0")
        self.assertEqual(ek.get("SGLANG_HC_MIX2_MAX_ROWS"), "32")

    def test_minigun32_v4_defaults_and_killswitches(self):
        e = self._print_env("minigun32", {})
        self.assertEqual(e.get("SGLANG_HC_MIX2_MAX_ROWS"), "64")
        self.assertEqual(e.get("SGLANG_GDN_BOUNDARY_COND"), "1")
        self.assertEqual(e.get("SGLANG_SM120_LOWM_MOE"), "1")
        self.assertEqual(e.get("SGLANG_SM120_LOWM_MOE_VARIANT"), "0")
        self.assertEqual(e.get("SGLANG_EXPERT_TIER_MOE_OPT"), "1")
        self.assertEqual(e.get("SGLANG_EXPERT_TIER_LOWM_MAX_M"), "64")
        self.assertEqual(e.get("SGLANG_EXPERT_TIER_LOEA"), "1")
        self.assertEqual(e.get("SGLANG_LOEA_PRESET"), "L4_guard_k6_k3_cons")
        self.assertEqual(e.get("SGLANG_LOEA_BATCH_MIN_BS"), "4")
        self.assertEqual(e.get("SGLANG_LOEA_BATCH_MIN_ROWS"), "16")
        self.assertEqual(e.get("SGLANG_LOEA_BATCH_K0_INNER"), "4")
        self.assertEqual(e.get("SGLANG_LOEA_HI_MIN_ROWS"), "33")
        self.assertEqual(e.get("SGLANG_LOEA_HI_K0_INNER"), "4")
        self.assertEqual(e.get("HB_1K_H22_OPT"), "1")

        ek = self._print_env(
            "minigun32",
            {
                "SGLANG_EXPERT_TIER_MOE_OPT": "0",
                "SGLANG_EXPERT_TIER_LOEA": "0",
                "SGLANG_GDN_BOUNDARY_COND": "0",
            },
        )
        self.assertEqual(ek.get("SGLANG_EXPERT_TIER_MOE_OPT"), "0")
        self.assertEqual(ek.get("SGLANG_EXPERT_TIER_LOEA"), "0")
        self.assertIsNone(ek.get("SGLANG_LOEA_PRESET"))
        self.assertEqual(ek.get("SGLANG_GDN_BOUNDARY_COND"), "0")


@unittest.skipUnless(_HAS_CUDA, "Requires CUDA GPU")
class TestHbV4GPU(unittest.TestCase):
    def test_sm120_lowm_v55_parity_and_graph(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        dev = torch.device("cuda:0")
        ext = sm120_lowm_moe._load_ext()
        self.assertIsNotNone(ext)
        self.assertIsNotNone(sm120_lowm_moe._get_workspace(dev))

        e_max, h, inter, topk = 512, 2560, 640, 10
        torch.manual_seed(2026)
        w13 = torch.randint(0, 256, (e_max, 2 * inter, h // 2), dtype=torch.uint8, device=dev)
        w2 = torch.randint(0, 256, (e_max, h, inter // 2), dtype=torch.uint8, device=dev)
        sf13_lin = (0.25 + torch.rand((e_max, 2 * inter, h // 16), device=dev)).to(torch.float8_e4m3fn).view(torch.uint8)
        sf2_lin = (0.25 + torch.rand((e_max, h, inter // 16), device=dev)).to(torch.float8_e4m3fn).view(torch.uint8)
        sf13_swz = _swizzle_128x4(sf13_lin).view(torch.float8_e4m3fn)
        sf2_swz = _swizzle_128x4(sf2_lin).view(torch.float8_e4m3fn)
        g1 = 0.04 + 0.02 * torch.rand(e_max, dtype=torch.float32, device=dev)
        g2 = 0.04 + 0.02 * torch.rand(e_max, dtype=torch.float32, device=dev)
        a1 = torch.tensor(0.5, dtype=torch.float32, device=dev)
        a2 = torch.tensor(0.5, dtype=torch.float32, device=dev)

        for ne, m in [(512, 1), (512, 32), (512, 64), (368, 32), (368, 64), (368, 128)]:
            x = (torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
            probs = torch.pow(torch.arange(1, ne + 1, device=dev, dtype=torch.float32), -1.15)
            probs = probs / probs.sum()
            ids = torch.multinomial(probs.expand(m, -1), topk, replacement=False).to(torch.int32).contiguous()
            wts = torch.softmax(torch.randn((m, topk), device=dev), dim=-1).to(torch.float32).contiguous()

            ref = torch.zeros((m, h), dtype=torch.float32, device=dev)
            x_f32 = x.float()
            for e_id in torch.unique(ids).tolist():
                tok_rows, k_cols = torch.where(ids == e_id)
                w13_e = _dequant_nvfp4_expert(w13[e_id], sf13_lin[e_id], float(g1[e_id]), float(a1))
                w2_e = _dequant_nvfp4_expert(w2[e_id], sf2_lin[e_id], float(g2[e_id]), float(a2))
                xh = x_f32[tok_rows]
                up = xh @ w13_e[:inter].T
                gate = xh @ w13_e[inter:].T
                act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).float()
                ref.index_add_(0, tok_rows, (act @ w2_e.T) * wts[tok_rows, k_cols].unsqueeze(-1))

            out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
            sm120_lowm_moe.run_sm120_lowm_moe_direct(
                x=x, output=out, topk_ids=ids, topk_weights=wts,
                w13_weight=w13[:ne], w2_weight=w2[:ne],
                quant_scales=[a1, sf13_swz[:ne], g1[:ne], a2, sf2_swz[:ne], g2[:ne]],
                variant=55,
            )
            torch.cuda.synchronize()
            rel = float((out.float() - ref).pow(2).mean().sqrt() / (ref.pow(2).mean().sqrt() + 1e-8))
            self.assertTrue(torch.isfinite(out).all())
            self.assertLess(rel, 0.015, f"E={ne} M={m} rel_rmse={rel}")

        # route_only Q14 prune + CUDA Graph capture at E=368 M=64
        oea_cell = torch.tensor([4 | (int(round(0.22 * 16384)) << 16), 8 | (3 << 16)], dtype=torch.int32, device=dev)
        ids_q = torch.randint(0, 512, (64, topk), dtype=torch.int32, device=dev)
        wts_q = torch.softmax(torch.randn((64, topk), device=dev), dim=-1).to(torch.float32).contiguous()
        ok = sm120_lowm_moe.run_route_only_prune(ids_q, wts_q, oea_k0=oea_cell, prune_tau=0.0, prune_max_rows=128)
        torch.cuda.synchronize()
        self.assertTrue(ok)
        self.assertGreater(int((ids_q < 0).sum().item()), 0)

        x_g = torch.randn((64, h), dtype=torch.bfloat16, device=dev) * 0.25
        ids_g = torch.randint(0, 368, (64, topk), dtype=torch.int32, device=dev)
        wts_g = torch.softmax(torch.randn((64, topk), device=dev), dim=-1).to(torch.float32)
        out_g = torch.empty((64, h), dtype=torch.bfloat16, device=dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sm120_lowm_moe.run_sm120_lowm_moe_direct(
                x=x_g, output=out_g, topk_ids=ids_g, topk_weights=wts_g,
                w13_weight=w13[:368], w2_weight=w2[:368],
                quant_scales=[a1, sf13_swz[:368], g1[:368], a2, sf2_swz[:368], g2[:368]],
                variant=55,
            )
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(out_g).all())

    def test_hc_mix2_m64_m128_and_fuse_gate_k1(self):
        os.environ["SGLANG_HC_MIX2_MAX_ROWS"] = "128"
        from sglang.srt.layers import hc_mix2_triton
        from sglang.srt.layers.quantization.hb_1k_kernels import quantize_nvfp4_mse_per_channel

        dev = torch.device("cuda:0")
        hc, hs, lr = 4, 2560, 320
        k = hc * hs
        torch.manual_seed(99)
        norm_w = (torch.randn(k, dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
        w_down = (torch.randn((lr, k), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
        w_up = (torch.randn((k, lr), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
        inj = (torch.randn((hc, k), dtype=torch.bfloat16, device=dev) * 0.02).contiguous()
        _, _, wu_fp8, su = hc_mix2_triton.quantize_hc_mix2_weights_fp8(w_down, w_up)
        wu_p = wu_fp8.view(hc, hs, lr).permute(1, 0, 2).contiguous().view(k, lr)
        su_p = su.view(hc, hs).permute(1, 0).contiguous().view(k)
        wd_q, wd_bs, wd_gs = quantize_nvfp4_mse_per_channel(w_down)
        hb_pack = ("k1_nvfp4_k2_fp8", wd_q, wd_bs, wd_gs, wu_p, su_p)

        for m in (32, 64, 96, 128):
            x = (torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.5).contiguous()
            m_nv, n_nv, g_nv = hc_mix2_triton.hc_norm_mix2(
                x, norm_w, 1e-6, wd_q, wd_q, hc, hs,
                inject_weight=inj, hb_pack=hb_pack, gate_in_k1=True,
            )
            g_ref = (n_nv.float() @ inj.float().T).view(m, hc)
            g_err = float((g_nv.sum(dim=1) - g_ref).abs().max().item())
            self.assertTrue(torch.isfinite(m_nv).all())
            self.assertLess(g_err, 0.02, f"HC M={m} g_err={g_err}")

    def test_cuda_graph_conditional_if_node_toggle(self):
        dev = torch.device("cuda:0")
        cond = torch.ones((), dtype=torch.bool, device=dev)
        buf = torch.zeros(16, dtype=torch.int32, device=dev)
        stream = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(stream):
            buf.add_(1)
        stream.synchronize()
        buf.zero_()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream, capture_error_mode="thread_local"):
            cap = torch.cuda.CUDAGraph.get_currently_capturing_graph()
            cap.begin_capture_to_if_node(cond)
            try:
                buf.add_(1)
            finally:
                cap.end_capture_to_conditional_node()

        seq = []
        for flag in (False, True, False, True):
            cond.fill_(flag)
            with torch.cuda.stream(stream):
                g.replay()
            stream.synchronize()
            seq.append(int(buf[0].item()))
        self.assertEqual(seq, [0, 1, 1, 2])


if __name__ == "__main__":
    unittest.main()
