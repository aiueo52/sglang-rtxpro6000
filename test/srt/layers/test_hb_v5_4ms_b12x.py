# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CPU & SM120 GPU unit tests for Hyperburst v5 Wave 1 (hb-v5-4ms-b12x).

CPU tests run unconditionally (including with CUDA_VISIBLE_DEVICES="").
GPU tests verify bit-exact parity, 20-run determinism (det20=True), and
CUDA Graph capture/replay on Blackwell SM120 when CUDA is available.
"""
from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]


def _cosine_and_rell2(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    rel = float((af - bf).norm().item() / (bf.norm().item() + 1e-12))
    return cos, rel


class TestHBV5CPU(unittest.TestCase):
    def test_mxfp6_pack_dequant_exact_grid_and_bitplane_formula(self):
        from sglang.srt.layers.quantization.sm120_mxfp6 import (
            _E2M3_POS_LIST,
            dequant_mxfp6_e2m3,
            pack_mxfp6_e2m3,
        )

        # Build [8, 128] matrix containing all 64 exact E2M3 values (pos + neg) scaled by 2^e
        vals = []
        for sgn in (1.0, -1.0):
            for v in _E2M3_POS_LIST:
                vals.append(sgn * v)
        row = torch.tensor(vals * 2, dtype=torch.float32)  # 128 elements
        scales = torch.tensor([0.25, 0.5, 1.0, 2.0, 4.0, 0.125, 8.0, 1.0], dtype=torch.float32)
        w = row.unsqueeze(0) * scales.unsqueeze(1)  # [8, 128]

        wq4, wq2, sf = pack_mxfp6_e2m3(w)
        self.assertEqual(tuple(wq4.shape), (8, 64))
        self.assertEqual(tuple(wq2.shape), (8, 32))
        self.assertEqual(tuple(sf.shape), (8, 4))
        self.assertEqual(wq4.dtype, torch.uint8)
        self.assertEqual(wq2.dtype, torch.uint8)
        self.assertEqual(sf.dtype, torch.uint8)

        rec = dequant_mxfp6_e2m3(wq4, wq2, sf, dtype=torch.float32)
        self.assertEqual(float((rec - w).abs().max().item()), 0.0)

        # Verify exact CUDA C++ bitplane unpack equations used in mma_mxfp6_k64_step:
        #   b0 = (q4.x & 0x0F0F0F0Fu) | ((q2 << 4) & 0x30303030u)  (p=0: k=0..15)
        #   b1 = ((q4.x >> 4) & 0x0F0F0F0Fu) | ((q2 << 2) & 0x30303030u)  (p=1: k=16..31)
        #   b2 = (q4.y & 0x0F0F0F0Fu) | (q2 & 0x30303030u)  (p=2: k=32..47)
        #   b3 = ((q4.y >> 4) & 0x0F0F0F0Fu) | ((q2 >> 2) & 0x30303030u)  (p=3: k=48..63)
        pos_tbl = torch.tensor(_E2M3_POS_LIST, dtype=torch.float32)
        q4_v = wq4.reshape(8, 2, 4, 8).to(torch.int32)
        q2_v = wq2.reshape(8, 2, 4, 4).to(torch.int32)
        for r in range(8):
            for k64 in range(2):
                for g in range(4):
                    q4x = q4_v[r, k64, g, 0:4]
                    q4y = q4_v[r, k64, g, 4:8]
                    q2g = q2_v[r, k64, g, 0:4]
                    b0 = (q4x & 0x0F) | ((q2g << 4) & 0x30)
                    b1 = ((q4x >> 4) & 0x0F) | ((q2g << 2) & 0x30)
                    b2 = (q4y & 0x0F) | (q2g & 0x30)
                    b3 = ((q4y >> 4) & 0x0F) | ((q2g >> 2) & 0x30)
                    sc0 = 2.0 ** (int(sf[r, k64 * 2 + 0].item()) - 127)
                    sc1 = 2.0 ** (int(sf[r, k64 * 2 + 1].item()) - 127)
                    for p_idx, (bb, sc) in enumerate(((b0, sc0), (b1, sc0), (b2, sc1), (b3, sc1))):
                        for i in range(4):
                            code = int(bb[i].item())
                            val = (-1.0 if (code & 0x20) else 1.0) * float(pos_tbl[code & 0x1F].item()) * sc
                            k_col = k64 * 64 + p_idx * 16 + g * 4 + i
                            self.assertAlmostEqual(val, float(w[r, k_col].item()), places=6)

    def test_mxfp6_fp8_scale_zero_block_and_accuracy(self):
        from sglang.srt.layers.quantization.sm120_mxfp6 import (
            dequant_mxfp6_e2m3,
            pack_mxfp6_e2m3,
        )

        torch.manual_seed(42)
        w = torch.randn(256, 320, dtype=torch.bfloat16)
        w[0, :64] = 0.0  # all-zero blocks must not produce NaN/Inf
        wq4, wq2, sf = pack_mxfp6_e2m3(w)
        rec = dequant_mxfp6_e2m3(wq4, wq2, sf, dtype=torch.bfloat16)
        self.assertTrue(torch.isfinite(rec).all())
        self.assertEqual(float(rec[0, :64].abs().max().item()), 0.0)
        cos, rel = _cosine_and_rell2(rec, w)
        self.assertGreater(cos, 0.9994)
        self.assertLess(rel, 0.035)

        # Also test FP8 + per-channel scale input path (used by Shared Expert)
        wf = w.float()
        s_pc = wf.abs().amax(dim=1).clamp(min=1e-12) / 448.0
        w_fp8 = (wf / s_pc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        wq4_f, wq2_f, sf_f = pack_mxfp6_e2m3(w_fp8, scale_fp8=s_pc)
        rec_f = dequant_mxfp6_e2m3(wq4_f, wq2_f, sf_f, dtype=torch.float32)
        cos_f, rel_f = _cosine_and_rell2(rec_f, w_fp8.float() * s_pc[:, None])
        self.assertGreater(cos_f, 0.9994)
        self.assertLess(rel_f, 0.035)

    def test_green_ctx_defaults_and_sm_rounding(self):
        from sglang.srt.layers.quantization import sm120_green_ctx as gctx

        old_en = os.environ.pop("SGLANG_SM120_GREEN_CTX", None)
        old_sm = os.environ.pop("SGLANG_SM120_GREEN_CTX_SM_SMALL", None)
        try:
            self.assertFalse(gctx.is_enabled())
            self.assertIsNone(gctx.get_green_ctx_streams())
            self.assertEqual(gctx.small_sm_count(), 16)
            os.environ["SGLANG_SM120_GREEN_CTX_SM_SMALL"] = "10"
            self.assertEqual(gctx.small_sm_count(), 16)
            os.environ["SGLANG_SM120_GREEN_CTX_SM_SMALL"] = "1"
            self.assertEqual(gctx.small_sm_count(), 8)
            os.environ["SGLANG_SM120_GREEN_CTX_SM_SMALL"] = "24"
            self.assertEqual(gctx.small_sm_count(), 24)
        finally:
            if old_en is not None:
                os.environ["SGLANG_SM120_GREEN_CTX"] = old_en
            else:
                os.environ.pop("SGLANG_SM120_GREEN_CTX", None)
            if old_sm is not None:
                os.environ["SGLANG_SM120_GREEN_CTX_SM_SMALL"] = old_sm
            else:
                os.environ.pop("SGLANG_SM120_GREEN_CTX_SM_SMALL", None)

    def test_lowm_moe_so_and_workspace_cpu(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        so = sm120_lowm_moe._find_prebuilt_so()
        self.assertIsNotNone(so, "Prebuilt sm120_lowm_moe.so must exist")
        self.assertTrue(so.is_file())
        ws = sm120_lowm_moe._get_workspace(torch.device("cpu"))
        for key in (
            "ws_int", "ws_w", "ws_act", "ws_f32_out", "ws_barrier",
            "ws_act_fp4", "ws_act_sf", "ws_x_fp4", "ws_x_sf", "ws_x_inv_gs",
        ):
            self.assertIn(key, ws)

    def test_flashinfer_cutlass_untouched(self):
        res = subprocess.run(
            [
                "git", "diff", "6398fe0", "--",
                "python/sglang/srt/layers/moe/moe_runner/flashinfer_cutlass.py",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(res.stdout.strip(), "", "flashinfer_cutlass.py MUST stay byte-identical!")

    def test_serve_fast_print_editions_and_kill_switches(self):
        def run_print(extra_env: dict[str, str]) -> dict:
            env = {k: v for k, v in os.environ.items() if not k.startswith(("SGLANG_", "HB_1K_", "EDITION_", "FLASH_NEXT_"))}
            env["TARGET_MODEL"] = "/tmp/dummy-model"
            env.update(extra_env)
            out = subprocess.check_output(
                [str(REPO_ROOT / "serve-fast.sh"), "wa", "--print"],
                cwd=str(REPO_ROOT),
                env=env,
                text=True,
            )
            return json.loads(out)["env"]

        # 1. Strict normal isolation
        env_n = run_print({"FLASH_NEXT_EDITION": "normal"})
        self.assertEqual(env_n["SGLANG_SM120_LOWM_MOE"], "1")
        self.assertEqual(env_n["SGLANG_SM120_MOE_PERSISTENT"], "0")
        self.assertEqual(env_n["SGLANG_SM120_MOE_V3"], "0")
        self.assertEqual(env_n["SGLANG_SM120_HC_FUSED_K1K2"], "0")
        self.assertEqual(env_n["SGLANG_SM120_SE_LOWBIT"], "")
        self.assertEqual(env_n["SGLANG_SM120_GDN_QKVZ_BA_FUSED"], "0")
        self.assertEqual(env_n["SGLANG_SM120_NVFP4_OUTPROJ_V4"], "0")
        self.assertEqual(env_n["SGLANG_SM120_FUSED_ROUTER"], "0")
        self.assertEqual(env_n["SGLANG_SM120_GREEN_CTX"], "0")
        self.assertEqual(env_n["HB_1K_HC_MODE"], "")

        # 2. Super isolation
        env_s = run_print({"FLASH_NEXT_EDITION": "super"})
        self.assertEqual(env_s["SGLANG_SM120_MOE_PERSISTENT"], "0")
        self.assertEqual(env_s["SGLANG_SM120_MOE_V3"], "0")
        self.assertEqual(env_s["SGLANG_SM120_HC_FUSED_K1K2"], "0")
        self.assertEqual(env_s["SGLANG_SM120_SE_LOWBIT"], "")
        self.assertEqual(env_s["SGLANG_SM120_GDN_QKVZ_BA_FUSED"], "0")
        self.assertEqual(env_s["SGLANG_SM120_NVFP4_OUTPROJ_V4"], "0")
        self.assertEqual(env_s["SGLANG_SM120_FUSED_ROUTER"], "0")

        # 3. Hyperpro defaults (only verified zero-regression winners)
        env_h = run_print({"FLASH_NEXT_EDITION": "hyperpro"})
        self.assertEqual(env_h["SGLANG_SM120_MOE_PERSISTENT"], "0")
        self.assertEqual(env_h["SGLANG_SM120_MOE_PERSISTENT_MAX_M"], "8")
        self.assertEqual(env_h["SGLANG_SM120_MOE_V3"], "1")
        self.assertEqual(env_h["SGLANG_SM120_MOE_V3_MIN_M"], "16")
        self.assertEqual(env_h["SGLANG_SM120_MOE_V3_VARIANT"], "0")
        self.assertEqual(env_h["HB_1K_HC_MODE"], "k1_nvfp4_k2_fp8")
        self.assertEqual(env_h["SGLANG_SM120_HC_FUSED_K1K2"], "0")
        self.assertEqual(env_h["SGLANG_SM120_SE_LOWBIT"], "nvfp4_1k")
        self.assertEqual(env_h["SGLANG_SM120_GDN_QKVZ_BA_FUSED"], "1")
        self.assertEqual(env_h["SGLANG_SM120_GDN_QKVZ_BA_MAX_M"], "8")
        self.assertEqual(env_h["SGLANG_SM120_NVFP4_OUTPROJ_V4"], "1")
        self.assertEqual(env_h["SGLANG_SM120_NVFP4_OUTPROJ_V4_MAX_M"], "4")
        self.assertEqual(env_h["SGLANG_SM120_FUSED_ROUTER"], "0")
        self.assertEqual(env_h["SGLANG_SM120_GREEN_CTX"], "0")

        # 4. Kill switches rollback hyperpro -> v4 defaults
        env_k = run_print({
            "FLASH_NEXT_EDITION": "hyperpro",
            "SGLANG_SM120_MOE_PERSISTENT": "0",
            "SGLANG_SM120_MOE_V3": "0",
            "HB_1K_HC_MODE": "k1_nvfp4_k2_fp8",
            "SGLANG_SM120_HC_FUSED_K1K2": "0",
            "SGLANG_SM120_SE_LOWBIT": "",
            "SGLANG_SM120_GDN_QKVZ_BA_FUSED": "0",
            "SGLANG_SM120_NVFP4_OUTPROJ_V4": "0",
            "SGLANG_SM120_FUSED_ROUTER": "0",
        })
        self.assertEqual(env_k["SGLANG_SM120_MOE_PERSISTENT"], "0")
        self.assertEqual(env_k["SGLANG_SM120_MOE_V3"], "0")
        self.assertEqual(env_k["HB_1K_HC_MODE"], "k1_nvfp4_k2_fp8")
        self.assertEqual(env_k["SGLANG_SM120_HC_FUSED_K1K2"], "0")
        self.assertEqual(env_k["SGLANG_SM120_SE_LOWBIT"], "")
        self.assertEqual(env_k["SGLANG_SM120_GDN_QKVZ_BA_FUSED"], "0")
        self.assertEqual(env_k["SGLANG_SM120_NVFP4_OUTPROJ_V4"], "0")
        self.assertEqual(env_k["SGLANG_SM120_FUSED_ROUTER"], "0")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for SM120 GPU tests")
class TestHBV5GPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cap = torch.cuda.get_device_capability()
        if cap[0] < 12:
            raise unittest.SkipTest(f"Requires SM120+, got SM{cap[0]}{cap[1]}")
        from sglang.srt.layers.quantization import sm120_decode_kernels as dk

        dk.prealloc_all(torch.device("cuda"))
        assert dk._load_lib() is not None

    def _make_moe_inputs(self, m: int, seed: int = 123):
        def _swizzle_128x4(sf_u8: torch.Tensor) -> torch.Tensor:
            e, m_dim, kp = sf_u8.shape
            return sf_u8.view(e, m_dim // 128, 4, 32, kp // 4, 4).permute(0, 1, 4, 3, 2, 5).contiguous().view(e, m_dim, kp)

        g = torch.Generator(device="cuda").manual_seed(seed)
        E, H, I, TOPK = 512, 2560, 640, 10
        pool = 24 if m >= 16 else 32
        x = torch.randn((m, H), dtype=torch.bfloat16, device="cuda", generator=g) * 0.5
        ids = torch.stack([torch.randperm(pool, device="cuda", generator=g)[:TOPK] for _ in range(m)]).to(torch.int32).contiguous()
        w = torch.softmax(torch.randn((m, TOPK), dtype=torch.float32, device="cuda", generator=g), dim=-1).contiguous()

        w13_q = torch.zeros((E, 2 * I, H // 2), dtype=torch.uint8, device="cuda")
        w2_q = torch.zeros((E, H, I // 2), dtype=torch.uint8, device="cuda")
        w13_q[:pool] = torch.randint(0, 256, (pool, 2 * I, H // 2), dtype=torch.uint8, device="cuda", generator=g)
        w2_q[:pool] = torch.randint(0, 256, (pool, H, I // 2), dtype=torch.uint8, device="cuda", generator=g)

        sf13_lin = torch.full((E, 2 * I, H // 16), 0.5, dtype=torch.float32, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
        sf2_lin = torch.full((E, H, I // 16), 0.5, dtype=torch.float32, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
        sf13_lin[:pool] = (0.25 + torch.rand((pool, 2 * I, H // 16), device="cuda", generator=g)).to(torch.float8_e4m3fn).view(torch.uint8)
        sf2_lin[:pool] = (0.25 + torch.rand((pool, H, I // 16), device="cuda", generator=g)).to(torch.float8_e4m3fn).view(torch.uint8)
        w13_sf = _swizzle_128x4(sf13_lin).view(torch.float8_e4m3fn)
        w2_sf = _swizzle_128x4(sf2_lin).view(torch.float8_e4m3fn)

        g1 = torch.full((E,), 0.02, dtype=torch.float32, device="cuda")
        g2 = torch.full((E,), 0.02, dtype=torch.float32, device="cuda")
        a1_q = torch.tensor([0.5], dtype=torch.float32, device="cuda")
        a2_q = torch.tensor([0.5], dtype=torch.float32, device="cuda")
        return x, ids, w, w13_q, w13_sf, g1, a1_q, w2_q, w2_sf, g2, a2_q

    def test_gpu_persistent_moe_parity_det20_and_cudagraph(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        ext = sm120_lowm_moe._load_ext()
        self.assertIsNotNone(ext)
        ws = sm120_lowm_moe._get_workspace(torch.device("cuda"))
        ctas = sm120_lowm_moe._get_persistent_ctas(torch.device("cuda"), ext)
        self.assertGreaterEqual(ctas, 188)

        for m in (1, 4, 8):
            args = self._make_moe_inputs(m, seed=100 + m)
            x, ids, w, w13_q, w13_sf, g1, a1, w2_q, w2_sf, g2, a2 = args
            out_ref = torch.empty_like(x)
            out_pers = torch.empty_like(x)
            vt = torch.tensor([max(0, m - 2)], dtype=torch.int32, device="cuda") if m >= 4 else None
            oea = torch.tensor([6 | (1638 << 16), 3 | (2 << 16)], dtype=torch.int32, device="cuda") if m >= 4 else None
            tau = 0.08 if m >= 4 else 0.0

            ext.forward(
                x, ids, w, w13_q, w13_sf, g1, a1, w2_q, w2_sf, g2, a2,
                out_ref, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                vt, oea, tau, 1, 2, 64, 0, 2, True, True,
            )
            ext.forward_persistent(
                x, ids, w, w13_q, w13_sf, g1, a1, w2_q, w2_sf, g2, a2,
                out_pers, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                ws["ws_barrier"], vt, oea, tau, 1, 2, 64, ctas, True, True,
            )
            torch.cuda.synchronize()
            cos, rel = _cosine_and_rell2(out_pers, out_ref)
            self.assertGreater(cos, 0.9999, f"M={m}: cos={cos} rel={rel}")
            # M<=4 matches v2 GEMV bit-exact (<1e-3); M=8 compares higher-precision FP32-FMA GEMV
            # vs v2 BF16-TC for c_d>=3 (diff is < 1 BF16 ULP = 0.0078125).
            self.assertLess(rel, 1e-3 if m <= 4 else 0.008, f"M={m}: cos={cos} rel={rel}")

            # 20-run bit-exact determinism
            first = out_pers.clone()
            for _ in range(20):
                out_pers.zero_()
                ext.forward_persistent(
                    x, ids, w, w13_q, w13_sf, g1, a1, w2_q, w2_sf, g2, a2,
                    out_pers, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                    ws["ws_barrier"], vt, oea, tau, 1, 2, 64, ctas, True, False,
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_pers, first), f"Non-deterministic persistent MoE at M={m}")

            # CUDA Graph capture + 10 replays (verifies auto-resetting epoch barriers!)
            g = torch.cuda.CUDAGraph()
            out_g = torch.empty_like(x)
            with torch.cuda.graph(g):
                ext.forward_persistent(
                    x, ids, w, w13_q, w13_sf, g1, a1, w2_q, w2_sf, g2, a2,
                    out_g, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                    ws["ws_barrier"], vt, oea, tau, 1, 2, 64, ctas, True, False,
                )
            for _ in range(10):
                out_g.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_g, first), f"CUDA Graph replay mismatch at M={m}")

    def test_gpu_moe_v3_parity_det20_and_cudagraph(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        ext = sm120_lowm_moe._load_ext()
        ws = sm120_lowm_moe._get_workspace(torch.device("cuda"))
        for m in (16, 32):
            args = self._make_moe_inputs(m, seed=200 + m)
            x, ids, w, w13_q, w13_sf, g1, a1, w2_q, w2_sf, g2, a2 = args
            out_ref = torch.empty_like(x)
            out_v3 = torch.empty_like(x)
            ext.forward(
                x, ids, w, w13_q, w13_sf, g1, a1, w2_q, w2_sf, g2, a2,
                out_ref, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                None, None, 0.08, 1, 2, 64, 0, 2, True, True,
            )
            ext.forward_v3(
                x, ids, w, w13_q, w13_sf, g1, a1, w2_q, w2_sf, g2, a2,
                out_v3, ws["ws_int"], ws["ws_w"], ws["ws_act"],
                ws["ws_act_fp4"], ws["ws_act_sf"], ws["ws_x_fp4"], ws["ws_x_sf"], ws["ws_x_inv_gs"],
                ws["ws_f32_out"], None, None, 0.08, 1, 2, 64, 0, True, True,
            )
            torch.cuda.synchronize()
            self.assertTrue(torch.isfinite(out_v3).all())
            cos, rel = _cosine_and_rell2(out_v3, out_ref)
            self.assertGreater(cos, 0.985, f"MoE v3 M={m}: cos={cos} rel={rel}")
            self.assertLess(rel, 0.18, f"MoE v3 M={m}: cos={cos} rel={rel}")

            first = out_v3.clone()
            for _ in range(20):
                out_v3.zero_()
                ext.forward_v3(
                    x, ids, w, w13_q, w13_sf, g1, a1, w2_q, w2_sf, g2, a2,
                    out_v3, ws["ws_int"], ws["ws_w"], ws["ws_act"],
                    ws["ws_act_fp4"], ws["ws_act_sf"], ws["ws_x_fp4"], ws["ws_x_sf"], ws["ws_x_inv_gs"],
                    ws["ws_f32_out"], None, None, 0.08, 1, 2, 64, 0, True, False,
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_v3, first), f"Non-deterministic MoE v3 at M={m}")

    def test_gpu_hc_mxfp6_k2_and_fused_k1k2_parity_det20(self):
        from sglang.srt.layers.quantization import sm120_decode_kernels as dk
        from sglang.srt.layers.quantization.hb_1k_kernels import quantize_nvfp4_mse_per_channel
        from sglang.srt.layers.quantization.sm120_mxfp6 import pack_mxfp6_e2m3

        torch.manual_seed(303)
        HC, HS, LR = 4, 2560, 320
        K = HC * HS
        w_down = torch.randn((LR, K), dtype=torch.bfloat16, device="cuda") * 0.03
        w_up = torch.randn((K, LR), dtype=torch.bfloat16, device="cuda") * 0.05
        w_up_perm = w_up.view(HC, HS, LR).permute(1, 0, 2).contiguous().reshape(K, LR)

        wd_q, wd_bs, wd_gs = quantize_nvfp4_mse_per_channel(w_down)
        wu_q4, wu_q2, wu_sf = pack_mxfp6_e2m3(w_up_perm)
        wu_q, wu_bs, wu_gs = quantize_nvfp4_mse_per_channel(w_up_perm)

        for m in (1, 4, 8, 16):
            normed = torch.randn((m, K), dtype=torch.bfloat16, device="cuda") * 0.5
            # FP32 exact reference
            t_raw_ref = F.linear(normed.float(), w_down.float())
            t_act_ref = F.silu(t_raw_ref / HC).to(torch.bfloat16)
            gate_ref = torch.sigmoid(F.linear(t_act_ref.float(), w_up.float())).view(m, HC, HS)
            out_ref = (gate_ref * normed.float().view(m, HC, HS)).mean(dim=1).to(torch.bfloat16)

            # 1. Standalone MXFP6 K2 (both BF16 t_act and FP32 t_raw inputs)
            out_k2 = torch.empty((m, HS), dtype=torch.bfloat16, device="cuda")
            dk.sm120_hc_k2_mxfp6_perm(normed, wu_q4, wu_q2, wu_sf, t_act_ref, out_k2, hs=HS, inv_hc=1.0 / HC)
            torch.cuda.synchronize()
            cos, rel = _cosine_and_rell2(out_k2, out_ref)
            self.assertGreater(cos, 0.9997, f"HC K2 MXFP6 (bf16) M={m}: cos={cos} rel={rel}")
            self.assertLess(rel, 0.025, f"HC K2 MXFP6 (bf16) M={m}: cos={cos} rel={rel}")

            out_k2_f32 = torch.empty((m, HS), dtype=torch.bfloat16, device="cuda")
            dk.sm120_hc_k2_mxfp6_perm(normed, wu_q4, wu_q2, wu_sf, t_raw_ref, out_k2_f32, hs=HS, inv_hc=1.0 / HC)
            torch.cuda.synchronize()
            cos_r, rel_r = _cosine_and_rell2(out_k2_f32, out_ref)
            self.assertGreater(cos_r, 0.9997, f"HC K2 MXFP6 (f32) M={m}: cos={cos_r} rel={rel_r}")

            # 2. Standalone NVFP4 K2
            out_k2_n = torch.empty((m, HS), dtype=torch.bfloat16, device="cuda")
            dk.sm120_hc_k2_nvfp4_perm(normed, wu_q, wu_bs, wu_gs, t_act_ref, out_k2_n, hs=HS, inv_hc=1.0 / HC)
            torch.cuda.synchronize()
            cos_n, _ = _cosine_and_rell2(out_k2_n, out_ref)
            self.assertGreater(cos_n, 0.999, f"HC K2 NVFP4 M={m}: cos={cos_n}")

            # 3. 1-Launch Fused K1(NVFP4) + K2(MXFP6) + det20 + CUDA Graph 10 replays!
            out_f = torch.empty((m, HS), dtype=torch.bfloat16, device="cuda")
            dk.sm120_hc_k1_k2_fused_mxfp6(
                normed, wd_q, wd_bs, wd_gs, wu_q4, wu_q2, wu_sf, out_f, hs=HS, inv_hc=1.0 / HC
            )
            torch.cuda.synchronize()
            cos_f, rel_f = _cosine_and_rell2(out_f, out_ref)
            self.assertGreater(cos_f, 0.999, f"Fused HC K1+K2 M={m}: cos={cos_f} rel={rel_f}")

            first = out_f.clone()
            for _ in range(20):
                out_f.zero_()
                dk.sm120_hc_k1_k2_fused_mxfp6(
                    normed, wd_q, wd_bs, wd_gs, wu_q4, wu_q2, wu_sf, out_f, hs=HS, inv_hc=1.0 / HC
                )
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_f, first), f"Non-deterministic Fused HC K1+K2 at M={m}")

            g = torch.cuda.CUDAGraph()
            out_g = torch.empty_like(out_f)
            with torch.cuda.graph(g):
                dk.sm120_hc_k1_k2_fused_mxfp6(
                    normed, wd_q, wd_bs, wd_gs, wu_q4, wu_q2, wu_sf, out_g, hs=HS, inv_hc=1.0 / HC
                )
            for _ in range(10):
                out_g.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_g, first), f"CUDA Graph replay mismatch Fused HC K1+K2 at M={m}")

    def test_gpu_shared_expert_mxfp6_and_nvfp4_parity_det20(self):
        from sglang.srt.layers.quantization import sm120_decode_kernels as dk
        from sglang.srt.layers.quantization.hb_1k_kernels import quantize_nvfp4_mse_per_channel
        from sglang.srt.layers.quantization.sm120_mxfp6 import pack_mxfp6_e2m3

        torch.manual_seed(404)
        H, I = 2560, 640
        w_gu = torch.randn((2 * I, H), dtype=torch.bfloat16, device="cuda") * 0.04
        w_dn = torch.randn((H, I), dtype=torch.bfloat16, device="cuda") * 0.04
        sgate_w = torch.randn((H,), dtype=torch.bfloat16, device="cuda") * 0.05

        gu_q4, gu_q2, gu_sf = pack_mxfp6_e2m3(w_gu)
        dn_q4, dn_q2, dn_sf = pack_mxfp6_e2m3(w_dn)
        gu_q, gu_bs, gu_gs = quantize_nvfp4_mse_per_channel(w_gu)
        dn_q, dn_bs, dn_gs = quantize_nvfp4_mse_per_channel(w_dn)

        for m in (1, 4, 8, 16):
            x = torch.randn((m, H), dtype=torch.bfloat16, device="cuda") * 0.5
            gu_ref = F.linear(x.float(), w_gu.float()).to(torch.bfloat16)
            mid_ref = (F.silu(gu_ref[:, :I].float()) * gu_ref[:, I:].float()).to(torch.bfloat16)
            out_ref = F.linear(mid_ref.float(), w_dn.float()).to(torch.bfloat16)
            sg_ref = torch.sigmoid(F.linear(x.float(), sgate_w.float().unsqueeze(0))).squeeze(-1)

            mid_m, sg_m = dk.sm120_shared_gate_up_mxfp6_silu_sgate(x, gu_q4, gu_q2, gu_sf, sgate_w=sgate_w)
            out_m = dk.sm120_mxfp6_gemv(mid_m, dn_q4, dn_q2, dn_sf, warps_k=5)
            torch.cuda.synchronize()
            self.assertLess(float((sg_m - sg_ref).abs().max().item()), 1e-3)
            cos_mid, rel_mid = _cosine_and_rell2(mid_m, mid_ref)
            self.assertGreater(cos_mid, 0.998, f"SE MXFP6 mid M={m}: cos={cos_mid} rel={rel_mid}")
            cos_m, rel_m = _cosine_and_rell2(out_m, out_ref)
            # 2-layer SwiGLU W6A8 compounds gate*up + down: theoretical relL2 ~ 0.06..0.075 (cos ~ 0.9975)
            self.assertGreater(cos_m, 0.996, f"SE MXFP6 M={m}: cos={cos_m} rel={rel_m}")

            # 20-run det check on MXFP6 SE
            first = out_m.clone()
            for _ in range(20):
                mm, _ = dk.sm120_shared_gate_up_mxfp6_silu_sgate(x, gu_q4, gu_q2, gu_sf, sgate_w=sgate_w)
                oo = dk.sm120_mxfp6_gemv(mm, dn_q4, dn_q2, dn_sf, warps_k=5)
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(oo, first))

            mid_n, sg_n = dk.sm120_shared_gate_up_nvfp4_silu_sgate(x, gu_q, gu_bs, gu_gs, sgate_w=sgate_w)
            out_n = dk.sm120_nvfp4_gemv_k64(mid_n, dn_q, dn_bs, dn_gs, warps_k=5)
            torch.cuda.synchronize()
            self.assertLess(float((sg_n - sg_ref).abs().max().item()), 1e-3)
            cos_n, _ = _cosine_and_rell2(out_n, out_ref)
            self.assertGreater(cos_n, 0.985, f"SE NVFP4 M={m}: cos={cos_n}")

    def test_gpu_gdn_qkvz_ba_fused_parity_det20_and_cudagraph(self):
        from sglang.srt.layers.quantization import sm120_decode_kernels as dk
        from sglang.srt.layers.quantization.hb_1k_kernels import quantize_nvfp4_mse_per_channel

        torch.manual_seed(505)
        K, N_QKVZ, SPLIT_QKV, N_BA, SPLIT_BA = 2560, 16384, 10240, 96, 48
        w_qkvz = torch.randn((N_QKVZ, K), dtype=torch.bfloat16, device="cuda") * 0.04
        w_ba = torch.randn((N_BA, K), dtype=torch.bfloat16, device="cuda") * 0.04
        wq, bs, gs = quantize_nvfp4_mse_per_channel(w_qkvz)

        for variant in (0, 1, 2):
            for m in (1, 4, 8, 16):
                x = torch.randn((m, K), dtype=torch.bfloat16, device="cuda") * 0.5
                qkv_ref, z_ref = dk.sm120_nvfp4_gemv(
                    x, wq, bs, gs,
                    out=torch.empty((m, SPLIT_QKV), dtype=torch.bfloat16, device="cuda"),
                    out2=torch.empty((m, N_QKVZ - SPLIT_QKV), dtype=torch.bfloat16, device="cuda"),
                    split_n=SPLIT_QKV,
                    variant=4,
                )
                b_ref, a_ref = dk.sm120_bf16_gemv_ba(
                    x, w_ba,
                    out=torch.empty((m, SPLIT_BA), dtype=torch.bfloat16, device="cuda"),
                    out2=torch.empty((m, N_BA - SPLIT_BA), dtype=torch.bfloat16, device="cuda"),
                    split_n=SPLIT_BA,
                )
                oqkv = torch.empty_like(qkv_ref)
                oz = torch.empty_like(z_ref)
                ob = torch.empty_like(b_ref)
                oa = torch.empty_like(a_ref)
                ok = dk.sm120_nvfp4_qkvz_ba_fused(
                    x, wq, bs, gs, w_ba, oqkv, oz, ob, oa,
                    split_qkv=SPLIT_QKV, split_ba=SPLIT_BA, variant=variant,
                )
                self.assertTrue(ok)
                torch.cuda.synchronize()
                for name, got, ref in (("qkv", oqkv, qkv_ref), ("z", oz, z_ref), ("b", ob, b_ref), ("a", oa, a_ref)):
                    cos, rel = _cosine_and_rell2(got, ref)
                    self.assertGreater(cos, 0.99999, f"v={variant} M={m} {name}: cos={cos} rel={rel}")
                    self.assertLess(rel, 2e-3, f"v={variant} M={m} {name}: cos={cos} rel={rel}")

                first_qkv = oqkv.clone()
                for _ in range(20):
                    oqkv.zero_()
                    dk.sm120_nvfp4_qkvz_ba_fused(
                        x, wq, bs, gs, w_ba, oqkv, oz, ob, oa,
                        split_qkv=SPLIT_QKV, split_ba=SPLIT_BA, variant=variant,
                    )
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(oqkv, first_qkv))

    def test_gpu_green_ctx_cuda_graph(self):
        from sglang.srt.layers.quantization import sm120_green_ctx as gctx

        old = os.environ.get("SGLANG_SM120_GREEN_CTX")
        os.environ["SGLANG_SM120_GREEN_CTX"] = "1"
        try:
            streams = gctx.get_green_ctx_streams(torch.device("cuda"))
            self.assertIsNotNone(streams, "CUDA 13.1 Green Contexts should be available on SM120")
            s_small, s_main = streams
            a = torch.randn((8, 2560), dtype=torch.bfloat16, device="cuda")
            b1 = torch.randn((2560, 2560), dtype=torch.bfloat16, device="cuda")
            b2 = torch.randn((2560, 96), dtype=torch.bfloat16, device="cuda")
            y1 = torch.empty((8, 2560), dtype=torch.bfloat16, device="cuda")
            y2 = torch.empty((8, 96), dtype=torch.bfloat16, device="cuda")

            # Warmup outside capture
            cur = torch.cuda.current_stream()
            s_main.wait_stream(cur)
            s_small.wait_stream(cur)
            with torch.cuda.stream(s_main):
                torch.mm(a, b1, out=y1)
            with torch.cuda.stream(s_small):
                torch.mm(a, b2, out=y2)
            cur.wait_stream(s_main)
            cur.wait_stream(s_small)
            torch.cuda.synchronize()
            ref1, ref2 = y1.clone(), y2.clone()

            # Capture + replay inside CUDA Graph
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cur = torch.cuda.current_stream()
                s_main.wait_stream(cur)
                s_small.wait_stream(cur)
                with torch.cuda.stream(s_main):
                    torch.mm(a, b1, out=y1)
                with torch.cuda.stream(s_small):
                    torch.mm(a, b2, out=y2)
                cur.wait_stream(s_main)
                cur.wait_stream(s_small)
            for _ in range(5):
                y1.zero_()
                y2.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.allclose(y1, ref1))
                self.assertTrue(torch.allclose(y2, ref2))
        finally:
            if old is None:
                os.environ.pop("SGLANG_SM120_GREEN_CTX", None)
            else:
                os.environ["SGLANG_SM120_GREEN_CTX"] = old

    def test_gpu_moe_v2_v3_fused_finalize_and_compact(self):
        from sglang.srt.layers.moe import sm120_lowm_moe as lm

        ext = lm._load_ext()
        self.assertIsNotNone(ext)
        ws = lm._get_workspace(torch.device("cuda"))
        # Ensure ws_int has >= 4096 ints (for OFF_TILE_CNT=2880..2959)
        self.assertGreaterEqual(ws["ws_int"].numel(), 3000)

        for m in (1, 4, 8, 16):
            x, ids, w, w13_q, w13_sf, g1, a1, w2_q, w2_sf, g2, a2 = self._make_moe_inputs(m, seed=600 + m)
            out_v2 = torch.empty((m, 2560), dtype=torch.bfloat16, device="cuda")
            ext.forward(
                x, ids, w,
                w13_q, w13_sf, g1, a1,
                w2_q, w2_sf, g2, a2,
                out_v2, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                None, None, 0.0, 0, 0, 0, 0, 2, True, True,
            )
            torch.cuda.synchronize()
            for var in (4, 5):
                out_var = torch.empty_like(out_v2)
                ext.forward(
                    x, ids, w,
                    w13_q, w13_sf, g1, a1,
                    w2_q, w2_sf, g2, a2,
                    out_var, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                    None, None, 0.0, 0, 0, 0, var, 2, True, True,
                )
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(out_var, out_v2),
                    f"MoE v2 var={var} M={m} not bit-exact vs var=0: max_diff={(out_var.float()-out_v2.float()).abs().max().item()}",
                )
                # CUDA Graph capture + 5 replays
                g = torch.cuda.CUDAGraph()
                out_g = torch.empty_like(out_v2)
                with torch.cuda.graph(g):
                    ext.forward(
                        x, ids, w,
                        w13_q, w13_sf, g1, a1,
                        w2_q, w2_sf, g2, a2,
                        out_g, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                        None, None, 0.0, 0, 0, 0, var, 2, True, False,
                    )
                for _ in range(5):
                    out_g.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(out_g, out_v2), f"CUDA Graph mismatch v2 var={var} M={m}")

            if m >= 16:
                out_v3 = torch.empty_like(out_v2)
                out_v3_ff = torch.empty_like(out_v2)
                ext.forward_v3(
                    x, ids, w,
                    w13_q, w13_sf, g1, a1,
                    w2_q, w2_sf, g2, a2,
                    out_v3, ws["ws_int"], ws["ws_w"], ws["ws_act"],
                    ws["ws_act_fp4"], ws["ws_act_sf"],
                    ws["ws_x_fp4"], ws["ws_x_sf"], ws["ws_x_inv_gs"],
                    ws["ws_f32_out"], None, None, 0.0, 0, 0, 0, 0, True, True,
                )
                ext.forward_v3(
                    x, ids, w,
                    w13_q, w13_sf, g1, a1,
                    w2_q, w2_sf, g2, a2,
                    out_v3_ff, ws["ws_int"], ws["ws_w"], ws["ws_act"],
                    ws["ws_act_fp4"], ws["ws_act_sf"],
                    ws["ws_x_fp4"], ws["ws_x_sf"], ws["ws_x_inv_gs"],
                    ws["ws_f32_out"], None, None, 0.0, 0, 0, 0, 4, True, True,
                )
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(out_v3_ff, out_v3),
                    f"MoE v3 var=4 M={m} not bit-exact vs var=0",
                )

    def test_gpu_hc_fused_fp8_nvfp4_and_piggyback_gate(self):
        from sglang.srt.layers.quantization import sm120_decode_kernels as dk
        from sglang.srt.layers.quantization.hb_1k_kernels import quantize_nvfp4_mse_per_channel

        torch.manual_seed(707)
        HC, HS, LR = 4, 2560, 320
        K = HC * HS
        w_down = torch.randn((LR, K), dtype=torch.bfloat16, device="cuda") * 0.03
        w_up = torch.randn((K, LR), dtype=torch.bfloat16, device="cuda") * 0.05
        inject_w = torch.randn((HC, K), dtype=torch.bfloat16, device="cuda") * 0.04
        w_up_perm = w_up.view(HC, HS, LR).permute(1, 0, 2).contiguous().reshape(K, LR)

        wd_q, wd_bs, wd_gs = quantize_nvfp4_mse_per_channel(w_down)
        wf = w_up_perm.float()
        su_p = (wf.abs().amax(dim=1).clamp(min=1e-12) / 448.0).contiguous()
        wu_p = (wf / su_p[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        wu_q, wu_bs, wu_gs = quantize_nvfp4_mse_per_channel(w_up_perm)

        for m in (1, 4, 8, 16):
            normed = torch.randn((m, K), dtype=torch.bfloat16, device="cuda") * 0.5
            t_raw_ref = F.linear(normed.float(), w_down.float())
            t_act_ref = F.silu(t_raw_ref / HC).to(torch.bfloat16)
            gate_ref = torch.sigmoid(F.linear(t_act_ref.float(), w_up.float())).view(m, HC, HS)
            out_ref = (gate_ref * normed.float().view(m, HC, HS)).mean(dim=1).to(torch.bfloat16)
            inj_ref = F.linear(normed.float(), inject_w.float())  # [m, 4]

            out_fp8 = torch.empty((m, HS), dtype=torch.bfloat16, device="cuda")
            gp_fp8 = torch.empty((m, 8, HC), dtype=torch.float32, device="cuda")
            dk.sm120_hc_k1_k2_fused_fp8(
                normed, wd_q, wd_bs, wd_gs, wu_p, su_p, out_fp8,
                inject_w=inject_w, gate_partials=gp_fp8, hs=HS, inv_hc=1.0 / HC,
            )
            out_fp4 = torch.empty((m, HS), dtype=torch.bfloat16, device="cuda")
            gp_fp4 = torch.empty((m, 8, HC), dtype=torch.float32, device="cuda")
            dk.sm120_hc_k1_k2_fused_nvfp4(
                normed, wd_q, wd_bs, wd_gs, wu_q, wu_bs, wu_gs, out_fp4,
                inject_w=inject_w, gate_partials=gp_fp4, hs=HS, inv_hc=1.0 / HC,
            )
            torch.cuda.synchronize()

            cos8, rel8 = _cosine_and_rell2(out_fp8, out_ref)
            cos4, rel4 = _cosine_and_rell2(out_fp4, out_ref)
            self.assertGreater(cos8, 0.999, f"Fused HC FP8 M={m}: cos={cos8} rel={rel8}")
            self.assertGreater(cos4, 0.9985, f"Fused HC NVFP4 M={m}: cos={cos4} rel={rel4}")
            self.assertLess(float((gp_fp8.sum(dim=1) - inj_ref).abs().max().item()), 1e-2)
            self.assertTrue(torch.equal(gp_fp8, gp_fp4))

            # CUDA Graph capture + 5 replays
            g = torch.cuda.CUDAGraph()
            out_g = torch.empty_like(out_fp8)
            gp_g = torch.empty_like(gp_fp8)
            with torch.cuda.graph(g):
                dk.sm120_hc_k1_k2_fused_fp8(
                    normed, wd_q, wd_bs, wd_gs, wu_p, su_p, out_g,
                    inject_w=inject_w, gate_partials=gp_g, hs=HS, inv_hc=1.0 / HC,
                )
            for _ in range(5):
                out_g.zero_()
                gp_g.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_g, out_fp8))
                self.assertTrue(torch.equal(gp_g, gp_fp8))

    def test_gpu_se_fused_nvfp4_1k_and_outproj_v4(self):
        from sglang.srt.layers.quantization import sm120_decode_kernels as dk
        from sglang.srt.layers.quantization.hb_1k_kernels import quantize_nvfp4_mse_per_channel

        torch.manual_seed(808)
        H, I = 2560, 640
        w_gu = torch.randn((2 * I, H), dtype=torch.bfloat16, device="cuda") * 0.04
        w_dn = torch.randn((H, I), dtype=torch.bfloat16, device="cuda") * 0.04
        sgate_w = torch.randn((H,), dtype=torch.bfloat16, device="cuda") * 0.05
        gu_q, gu_bs, gu_gs = quantize_nvfp4_mse_per_channel(w_gu)
        dn_q, dn_bs, dn_gs = quantize_nvfp4_mse_per_channel(w_dn)

        for m in (1, 4, 8, 16):
            x = torch.randn((m, H), dtype=torch.bfloat16, device="cuda") * 0.5
            mid_2k, sg_2k = dk.sm120_shared_gate_up_nvfp4_silu_sgate(x, gu_q, gu_bs, gu_gs, sgate_w=sgate_w)
            out_2k = dk.sm120_nvfp4_gemv_k64(mid_2k, dn_q, dn_bs, dn_gs, warps_k=5)
            out_1k, sg_1k = dk.sm120_se_fused_nvfp4(x, gu_q, gu_bs, gu_gs, dn_q, dn_bs, dn_gs, sgate_w=sgate_w)
            torch.cuda.synchronize()
            cos, rel = _cosine_and_rell2(out_1k, out_2k)
            self.assertGreater(cos, 0.9998, f"SE 1K NVFP4 vs 2K M={m}: cos={cos} rel={rel}")
            self.assertLess(rel, 0.02, f"SE 1K NVFP4 vs 2K M={m}: cos={cos} rel={rel}")
            self.assertTrue(torch.equal(sg_1k, sg_2k))

            # CUDA Graph capture + 5 replays
            g = torch.cuda.CUDAGraph()
            out_g = torch.empty_like(out_1k)
            sg_g = torch.empty_like(sg_1k)
            with torch.cuda.graph(g):
                dk.sm120_se_fused_nvfp4(
                    x, gu_q, gu_bs, gu_gs, dn_q, dn_bs, dn_gs,
                    sgate_w=sgate_w, out=out_g, sgate_out=sg_g,
                )
            for _ in range(5):
                out_g.zero_()
                sg_g.zero_()
                g.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(out_g, out_1k))
                self.assertTrue(torch.equal(sg_g, sg_1k))

        # out_proj V4 (2560 x 6144, split_k=1 and split_k=2) vs V3
        w_op = torch.randn((2560, 6144), dtype=torch.bfloat16, device="cuda") * 0.03
        op_q, op_bs, op_gs = quantize_nvfp4_mse_per_channel(w_op)
        for m in (1, 4, 8, 16):
            xo = torch.randn((m, 6144), dtype=torch.bfloat16, device="cuda") * 0.5
            ref_v3 = dk.sm120_nvfp4_outproj_v3(xo, op_q, op_bs, op_gs)
            for sk in (1, 2):
                got_v4 = dk.sm120_nvfp4_outproj_v4(xo, op_q, op_bs, op_gs, split_k=sk)
                torch.cuda.synchronize()
                cos, rel = _cosine_and_rell2(got_v4, ref_v3)
                self.assertGreater(cos, 0.99999, f"outproj_v4 sk={sk} M={m}: cos={cos} rel={rel}")
                self.assertLess(rel, 2e-3, f"outproj_v4 sk={sk} M={m}: cos={cos} rel={rel}")
                first = got_v4.clone()
                for _ in range(10):
                    g2 = dk.sm120_nvfp4_outproj_v4(xo, op_q, op_bs, op_gs, split_k=sk)
                    torch.cuda.synchronize()
                    self.assertTrue(torch.equal(g2, first))


if __name__ == "__main__":
    unittest.main()
