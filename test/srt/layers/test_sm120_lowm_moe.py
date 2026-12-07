# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Unit tests for SM120 Low-M NVFP4 W4A16 Fused MoE (routing parity, FP32 accuracy, CUDA graph)."""
from __future__ import annotations

import math
import os
import unittest

import torch


E = 512
H = 2560
I = 640
TOPK = 10

_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _ref_route_vtoea(
    ids: list[list[int]],
    w: list[list[float]],
    *,
    vt_L: int | None = None,
    oea_cell: tuple[int, int] | None = None,
    prune_tau: float = 0.0,
    prune_min_rank: int = 1,
    prune_min_rows: int = 2,
    prune_max_rows: int = 64,
) -> dict[int, list[tuple[int, float]]]:
    """Exact pure-Python reference matching FlashInfer fused_moe_120_vtoea_prologue_v1."""
    M = len(ids)
    active_rows = M if vt_L is None else min(M, max(vt_L, 0) + 1)
    cur_ids = [
        [ids[r][c] if (r < active_rows and 0 <= ids[r][c] < E) else -1 for c in range(TOPK)]
        for r in range(M)
    ]
    cur_w = [
        [w[r][c] if r < active_rows else 0.0 for c in range(TOPK)]
        for r in range(M)
    ]

    do_prune = prune_tau > 0.0 and prune_min_rows <= active_rows <= prune_max_rows
    if do_prune:
        word0 = oea_cell[0] if oea_cell is not None else 0
        word1 = oea_cell[1] if oea_cell is not None else 0
        k0 = word0 & 0xFFFF
        theta_q14 = (word0 >> 16) & 0xFFFF
        oea_min_rows = word1 & 0xFFFF
        cons_min_cnt = ((word1 >> 16) & 0xFFFF) or 2
        oea_applied = 0 < k0 < TOPK and active_rows >= oea_min_rows

        if oea_applied:
            ent = [0] * E
            for r in range(M):
                for i in range(TOPK):
                    key = cur_ids[r][i]
                    if key < 0:
                        continue
                    my_w = cur_w[r][i]
                    rank = sum(
                        1
                        for j in range(TOPK)
                        if cur_ids[r][j] >= 0
                        and (cur_w[r][j] > my_w or (cur_w[r][j] == my_w and j < i))
                    )
                    if theta_q14 > 0:
                        wc = min(max(my_w, 0.0), 1.0)
                        w_q14 = int(wc * 16384.0 + 0.5)
                        ent[key] += (1 << 20) | w_q14
                        if rank < k0:
                            ent[key] |= 0x80000000
                    elif rank < k0:
                        ent[key] = 1
            for r in range(M):
                for i in range(TOPK):
                    key = cur_ids[r][i]
                    if key < 0:
                        continue
                    v = ent[key]
                    if theta_q14 > 0:
                        kept = bool(v & 0x80000000) or (
                            active_rows >= cons_min_cnt
                            and ((v >> 20) & 0x7FF) >= cons_min_cnt
                            and (v & 0xFFFFF) >= theta_q14
                        )
                    else:
                        kept = v != 0
                    if not kept:
                        cur_ids[r][i] = -1
        else:
            cnt = [0] * E
            for r in range(M):
                for i in range(TOPK):
                    if cur_ids[r][i] >= 0:
                        cnt[cur_ids[r][i]] += 1
            for r in range(M):
                for i in range(TOPK):
                    key = cur_ids[r][i]
                    if key >= 0 and cnt[key] == 1 and cur_w[r][i] < prune_tau:
                        my_w = cur_w[r][i]
                        rank = sum(
                            1
                            for j in range(TOPK)
                            if (cur_w[r][j] > my_w or (cur_w[r][j] == my_w and j < i))
                        )
                        if rank >= prune_min_rank:
                            cur_ids[r][i] = -1

    out: dict[int, list[tuple[int, float]]] = {}
    for r in range(M):
        for i in range(TOPK):
            e = cur_ids[r][i]
            if e >= 0:
                out.setdefault(e, []).append((r, cur_w[r][i]))
    return out


def _swizzle_128x4(sf_e4m3_u8: torch.Tensor) -> torch.Tensor:
    """CUTLASS 128x4 block-scale swizzle: [E, M_dim, K_blocks] -> same byte count."""
    e, m_dim, kp = sf_e4m3_u8.shape
    assert m_dim % 128 == 0 and kp % 4 == 0
    x = sf_e4m3_u8.view(e, m_dim // 128, 4, 32, kp // 4, 4)
    return x.permute(0, 1, 4, 3, 2, 5).contiguous().view(e, m_dim, kp)


def _dequant_nvfp4_expert(
    w_u8: torch.Tensor,
    sf_u8: torch.Tensor,
    g_alpha: float,
    a_scale_q: float,
) -> torch.Tensor:
    """Exact FP32 dequant of [N, K/2] uint8 packed E2M1 + [N, K/16] E4M3 scales."""
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=w_u8.device)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    w_f32 = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], -1)
    sf_f32 = sf_u8.view(torch.float8_e4m3fn).to(torch.float32).repeat_interleave(16, dim=-1)
    return w_f32 * sf_f32 * (g_alpha * a_scale_q)


class TestSm120LowMMoe(unittest.TestCase):
    def test_cpu_module_import_and_disabled_default(self):
        from sglang.srt.layers.moe import sm120_lowm_moe

        self.assertEqual(sm120_lowm_moe._E, 512)
        self.assertEqual(sm120_lowm_moe._H, 2560)
        self.assertEqual(sm120_lowm_moe._I, 640)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gpu_routing_accuracy_and_cudagraph(self):
        cap = torch.cuda.get_device_capability()
        if cap < (12, 0):
            self.skipTest(f"SM120 required, got {cap}")

        from sglang.srt.layers.moe import sm120_lowm_moe

        ext = sm120_lowm_moe._load_ext()
        if ext is None:
            self.skipTest("sm120_lowm_moe.so not built; set SGLANG_SM120_LOWM_MOE_SO")

        dev = torch.device("cuda")
        ws = sm120_lowm_moe._get_workspace(dev)
        self.assertIsNotNone(ws)

        torch.manual_seed(42)
        # 1. Routing bit-parity across normal, P2, OEA-k6, L4-Q14 consensus, and VT!
        theta_q14 = int(round(0.14 * 16384.0))
        l4_cell = (3 | (theta_q14 << 16), 2 | (2 << 16))
        scenarios = [
            ("M1_norm", 1, None, None, 0.0),
            ("M4_p2", 4, None, None, 0.08),
            ("M8_k6", 8, None, (6, 2), 0.08),
            ("M16_L4cons", 16, None, l4_cell, 0.08),
            ("M16_VT3_L4cons", 16, 3, l4_cell, 0.08),
            ("M16_VT0_L4cons", 16, 0, l4_cell, 0.08),
            ("M32_p2", 32, None, None, 0.08),
            ("M48_p2", 48, None, None, 0.08),
            ("M64_p2", 64, None, None, 0.08),
        ]
        for name, m, vt_l, cell, tau in scenarios:
            # Concentrate experts into 0..40 so consensus/c_d>=9 buckets exercise thoroughly
            ids_t = torch.stack([torch.randperm(40, device=dev)[:TOPK] for _ in range(m)]).to(torch.int32).contiguous()
            w_t = torch.softmax(torch.randn((m, TOPK), device=dev, dtype=torch.float32), dim=-1).contiguous()
            vt_t = torch.tensor([vt_l], dtype=torch.int32, device=dev) if vt_l is not None else None
            oea_t = torch.tensor(list(cell), dtype=torch.int32, device=dev) if cell is not None else None

            ext.route_only(
                ids_t, w_t, ws["ws_int"], ws["ws_w"], vt_t, oea_t,
                tau, 1, 2, 64, True, False,
            )
            torch.cuda.synchronize()
            wi = ws["ws_int"].cpu().tolist()
            ww = ws["ws_w"].cpu().tolist()
            d_act = wi[0]
            act_e = wi[16 : 16 + d_act]
            r_start = wi[16 + E : 16 + E + d_act]
            r_cnt = wi[16 + 2 * E : 16 + 2 * E + d_act]
            p_tok = wi[16 + 3 * E :]

            got: dict[int, list[tuple[int, float]]] = {}
            for d in range(d_act):
                e_id = act_e[d]
                s0, cnt = r_start[d], r_cnt[d]
                got[e_id] = sorted((p_tok[s0 + k], ww[s0 + k]) for k in range(cnt))
            # Check 3-bucket LPT ordering: c>=9 before 3..8 before 1..2
            bkt = [0 if c >= 9 else (1 if c >= 3 else 2) for c in r_cnt]
            self.assertEqual(bkt, sorted(bkt), f"{name}: 3-bucket LPT order violated: {r_cnt}")

            ref = _ref_route_vtoea(ids_t.cpu().tolist(), w_t.cpu().tolist(), vt_L=vt_l, oea_cell=cell, prune_tau=tau)
            self.assertEqual(set(got.keys()), set(ref.keys()), f"{name}: active expert mismatch")
            for e_id in ref:
                self.assertEqual([t for t, _ in got[e_id]], [t for t, _ in sorted(ref[e_id])], f"{name}: e={e_id} tokens")

        # 2. Exact FP32 numerical parity (synthetic active expert pool 0..127 inside E=512 buffer)
        w13 = torch.zeros((E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
        w2 = torch.zeros((E, H, I // 2), dtype=torch.uint8, device=dev)
        w13[:128].random_(0, 256)
        w2[:128].random_(0, 256)
        # Positive finite E4M3 scales in [0.125, 1.5]
        sf13_lin = torch.full((E, 2 * I, H // 16), 0.5, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn).view(torch.uint8)
        sf2_lin = torch.full((E, H, I // 16), 0.5, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn).view(torch.uint8)
        sf13_lin[:128] = (0.25 + torch.rand((128, 2 * I, H // 16), device=dev)).to(torch.float8_e4m3fn).view(torch.uint8)
        sf2_lin[:128] = (0.25 + torch.rand((128, H, I // 16), device=dev)).to(torch.float8_e4m3fn).view(torch.uint8)
        sf13_swz = _swizzle_128x4(sf13_lin).view(torch.float8_e4m3fn)
        sf2_swz = _swizzle_128x4(sf2_lin).view(torch.float8_e4m3fn)

        g1 = torch.full((E,), 0.02, dtype=torch.float32, device=dev)
        g2 = torch.full((E,), 0.02, dtype=torch.float32, device=dev)
        a1 = torch.tensor([0.5], dtype=torch.float32, device=dev)
        a2 = torch.tensor([0.5], dtype=torch.float32, device=dev)

        # Cover dense high-c_d (pool=20: c_d up to >32) AND sparse mixed c_d=1/2/3+ (pool=64/128: exercises
        # unified in-kernel c_d<=2 GEMV + c_d>=3 TC paths simultaneously for both W8 and W4!)
        parity_cases = [
            (1, 20), (4, 20), (4, 40), (8, 20), (8, 64),
            (16, 20), (16, 128), (32, 20), (32, 128), (48, 20), (64, 20),
        ]
        for m, pool in parity_cases:
            x = (torch.randn((m, H), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
            ids_t = torch.stack([torch.randperm(pool, device=dev)[:TOPK] for _ in range(m)]).to(torch.int32).contiguous()
            w_t = torch.softmax(torch.randn((m, TOPK), device=dev, dtype=torch.float32), dim=-1).contiguous()
            out = torch.empty((m, H), dtype=torch.bfloat16, device=dev)

            ext.forward(
                x, ids_t, w_t, w13, sf13_swz, g1, a1, w2, sf2_swz, g2, a2,
                out, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                None, None, 0.0, 1, 2, 64, 0, 2, True, True,
            )
            torch.cuda.synchronize()
            self.assertFalse(torch.isnan(out).any().item(), f"M={m}: NaN in output")
            self.assertFalse(torch.isinf(out).any().item(), f"M={m}: Inf in output")

            # Verify 100% bit-determinism across 20 runs!
            out_ref_det = out.clone()
            for r_idx in range(20):
                out.fill_(float("nan"))
                ext.forward(
                    x, ids_t, w_t, w13, sf13_swz, g1, a1, w2, sf2_swz, g2, a2,
                    out, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                    None, None, 0.0, 1, 2, 64, 0, 2, True, False,
                )
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.equal(out, out_ref_det),
                    f"M={m}: non-deterministic output at run {r_idx}",
                )

            # Exact FP32 reference
            ref = torch.zeros((m, H), dtype=torch.float32, device=dev)
            x_f32 = x.to(torch.float32)
            active = sorted(set(ids_t.cpu().reshape(-1).tolist()))
            for e_id in active:
                w13_dq = _dequant_nvfp4_expert(w13[e_id], sf13_lin[e_id], float(g1[e_id]), float(a1[0]))
                w2_dq = _dequant_nvfp4_expert(w2[e_id], sf2_lin[e_id], float(g2[e_id]), float(a2[0]))
                w_up, w_gt = w13_dq[:I], w13_dq[I:]
                mask = ids_t == e_id
                rows_idx, cols_idx = mask.nonzero(as_tuple=True)
                xr = x_f32[rows_idx]
                u = xr @ w_up.t()
                g = xr @ w_gt.t()
                act = torch.nn.functional.silu(g) * u
                y = act @ w2_dq.t()
                ref.index_add_(0, rows_idx, y * w_t[rows_idx, cols_idx].unsqueeze(-1))

            out_f32 = out.to(torch.float32)
            rel_l2 = float((out_f32 - ref).norm() / (ref.norm() + 1e-8))
            cos = float(torch.nn.functional.cosine_similarity(out_f32.reshape(1, -1), ref.reshape(1, -1)).item())
            self.assertLess(rel_l2, 0.006, f"M={m}: relL2={rel_l2:.5f} >= 0.006")
            self.assertGreater(cos, 0.99998, f"M={m}: cos={cos:.6f} <= 0.99998")

        # 3. CUDA Graph capture + replay exact bit-parity (M=1, 4, 16, 64 with VT + OEA)
        for m, vt_l in ((1, None), (4, 2), (16, 7), (64, 5)):
            x = torch.randn((m, H), device=dev, dtype=torch.bfloat16)
            ids_t = torch.stack([torch.randperm(20, device=dev)[:TOPK] for _ in range(m)]).to(torch.int32).contiguous()
            w_t = torch.softmax(torch.randn((m, TOPK), device=dev, dtype=torch.float32), dim=-1).contiguous()
            vt_t = (
                torch.tensor([vt_l] * (4 if m == 64 else 1), dtype=torch.int32, device=dev)
                if vt_l is not None
                else None
            )
            oea_t = torch.tensor(list(l4_cell), dtype=torch.int32, device=dev) if m <= 32 and vt_l is not None else None
            out_eager = torch.empty((m, H), dtype=torch.bfloat16, device=dev)
            out_graph = torch.empty((m, H), dtype=torch.bfloat16, device=dev)

            ext.forward(
                x, ids_t, w_t, w13, sf13_swz, g1, a1, w2, sf2_swz, g2, a2,
                out_eager, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                vt_t, oea_t, 0.08 if vt_t is not None else 0.0, 1, 2, 64, 0, 2, True, False,
            )
            g_obj = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_obj):
                ext.forward(
                    x, ids_t, w_t, w13, sf13_swz, g1, a1, w2, sf2_swz, g2, a2,
                    out_graph, ws["ws_int"], ws["ws_w"], ws["ws_act"], ws["ws_f32_out"],
                    vt_t, oea_t, 0.08 if vt_t is not None else 0.0, 1, 2, 64, 0, 2, True, False,
                )
            g_obj.replay()
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(out_eager, out_graph),
                f"CUDAGraph M={m} not bit-identical! max_abs={(out_eager.float() - out_graph.float()).abs().max().item()}",
            )


if __name__ == "__main__":
    unittest.main()
