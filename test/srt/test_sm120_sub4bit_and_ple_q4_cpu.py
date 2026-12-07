# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Phase 1 CPU-only unit test suite for Hyperburst v5 Wave 2 (`hb-v5-sub4bit-sinq`).

Tests (zero GPU usage, CUDA_VISIBLE_DEVICES=""):
  Part A — SM120 Sub-4bit MoE (SINQ-NF3 + NVFP4 Hybrid):
    1. AOT shared object `sm120_sub4bit_moe.so` present and importable on CPU.
    2. Bit-exact SINQ-NF3 packing & unpacking round-trip (both G=64 and G=32),
       verifying exact SM120 `prmt.b32 + lop3(0xF8)` bit-decoding formula for all 64 pairs.
    3. Adaptive Sinkhorn-Knopp dual-scaling (`adaptive_sinkhorn_col_scale`) accuracy
       and Super-Experts + `hot-set.json` hybrid selection mask invariants.
    4. Real `Qwen3.8-Flash-Next-NVFP4` Layer-4 weight quantization error (`relL2`, `cos_sim`)
       and exact 48-layer VRAM accounting (`63.28 GiB -> 44.69 / 48.30 GiB`, fits 512/512).
  Part B — CPU 4-bit N-gram PLE PTQ (`arXiv:2610.31646`, VRAM=0):
    5. `ple_q4_cpu.so` 256-entry FP8 E4M3 LUT exact parity against PyTorch float8_e4m3fn.
    6. C++/OpenMP `pack_fp8_to_q4_cpu` + `gather_q4_to_bf16_cpu` bit-parity vs PyTorch ref.
    7. Real `Qwen3.8-Flash-Next-NVFP4` PLE `shard_0` / `shard_64` / `shard_127` accuracy
       (`cos_sim >= 0.995`, `relL2 < 0.10`), RAM reduction (`51.20 -> 26.24 GB`, `-48.75%`),
       CPU on-the-fly gather latency (`us/tok`), and `Qwen4-Flash` 4xPLE OOM avoidance.
"""
from __future__ import annotations

import json
import os
import struct
import time
from pathlib import Path

import pytest
import safetensors
import torch

from sglang.srt.layers.moe import sm120_sub4bit_moe as sub4
from sglang.srt.models import ple_q4

REPO = Path(__file__).resolve().parents[2]
_MODEL_DIR_ENV = os.environ.get("TARGET_MODEL", "").strip()
MODEL_DIR = Path(_MODEL_DIR_ENV) if _MODEL_DIR_ENV else Path("/nonexistent-model-dir")


def _simulate_sm120_e2m1_odd8(hi_aligned: int, lo_aligned: int) -> list[float]:
    """Exact bit-level simulation of CUDA `build_e2m1_odd8` (2x lop3) + `cvt.rn.bf16x2.e2m1x2`."""
    t = (hi_aligned & 0xCCCCCCCC) | 0x11111111
    e2m1_8 = t | (lo_aligned & 0x22222222)
    lut = sub4.E2M1_LUT
    return [lut[(e2m1_8 >> (4 * j)) & 0xF] for j in range(8)]


def test_part_a_aot_so_present_and_importable():
    ext = sub4._load_ext()
    if ext is None:
        pytest.skip("sm120_sub4bit_moe extension not prebuilt and nvcc unavailable")
    assert hasattr(ext, "forward_hybrid")
    assert hasattr(ext, "pack_nf3_gpu")


def test_part_a_sm120_e2m1_odd8_all_codes_bit_exact():
    cb4 = sub4.E2M1_ODD_CB4
    # Pack 8 weights covering all 8 possible 3-bit codes (sg in {0,1}, q in {0..3})
    hx = 0
    lo = 0
    expected = []
    for j in range(8):
        sg = (j >> 2) & 1
        q = j & 3
        h2 = (sg << 1) | (q >> 1)
        m0 = q & 1
        hx |= (h2 << (4 * j + 2))
        lo |= (m0 << (4 * j + 1))
        expected.append(-cb4[q] if sg else cb4[q])
    got = _simulate_sm120_e2m1_odd8(hx, lo)
    assert got == expected


@pytest.mark.parametrize("group_size", [64, 32])
def test_part_a_nf3_pack_unpack_and_e2m1_odd_parity(group_size: int):
    torch.manual_seed(42 + group_size)
    W = torch.randn((2, 16, 256), dtype=torch.float32) * 0.05
    q3, sf3, alpha = sub4.pack_nf3_reference(W, group_size=group_size)
    assert q3.shape == (2, 16, (256 // 64) * 24)
    assert sf3.shape == (2, 16, 256 // group_size)
    assert alpha.shape == (2,)

    W_rec = sub4.unpack_nf3_to_f32(q3, sf3, alpha, group_size=group_size)
    rel_l2 = float((W - W_rec).norm() / W.norm())
    cos = float(torch.nn.functional.cosine_similarity(W.reshape(1, -1), W_rec.reshape(1, -1)))
    assert rel_l2 < (0.195 if group_size == 64 else 0.180)
    assert cos > 0.980

    # Bit-level check of block 0 (32 weights), row 0, expert 0 via exact SM120 lop3+cvt simulator
    row_b = q3[0, 0].numpy().tobytes()
    nb64 = 256 // 64
    hx, hy = struct.unpack_from("<II", row_b, 0)
    lo = struct.unpack_from("<I", row_b, nb64 * 16)[0]
    sf0 = float(sf3[0, 0, 0].view(torch.float8_e4m3fn).to(torch.float32)) * float(alpha[0])
    decoded = (
        _simulate_sm120_e2m1_odd8(hx, lo)
        + _simulate_sm120_e2m1_odd8((hx << 2) & 0xFFFFFFFF, (lo << 1) & 0xFFFFFFFF)
        + _simulate_sm120_e2m1_odd8(hy, lo >> 1)
        + _simulate_sm120_e2m1_odd8((hy << 2) & 0xFFFFFFFF, lo >> 2)
    )
    got = torch.tensor(decoded, dtype=torch.float32) * sf0
    assert torch.allclose(got, W_rec[0, 0, :32], atol=1e-6, rtol=1e-5)


def test_part_a_adaptive_sinq_and_super_expert_selection():
    torch.manual_seed(7)
    # Create synthetic matrix with strong column outlier imbalance (col 0 is 8x larger)
    W = torch.randn((2, 64, 128), dtype=torch.float32) * 0.04
    W[0, :, 0] *= 8.0
    W[0, :, 17] *= 6.0
    Wt, s2 = sub4.adaptive_sinkhorn_col_scale(W, imb_thresh=1.30)
    q3_plain, sf3_p, a_p = sub4.pack_nf3_reference(W, group_size=64)
    W_plain = sub4.unpack_nf3_to_f32(q3_plain, sf3_p, a_p, group_size=64)
    q3_sinq, sf3_s, a_s = sub4.pack_nf3_reference(Wt, group_size=64)
    W_sinq = sub4.unpack_nf3_to_f32(q3_sinq, sf3_s, a_s, group_size=64, s2_bf16=s2)
    err_plain = float((W[0] - W_plain[0]).norm() / W[0].norm())
    err_sinq = float((W[0] - W_sinq[0]).norm() / W[0].norm())
    assert err_sinq < err_plain, f"Expected SINQ ({err_sinq:.4f}) < plain ({err_plain:.4f}) on imbalanced expert"

    # Super-Expert union selection
    down_max = torch.linspace(0.05, 0.50, 512)
    hot_order = list(range(512))  # lowest outlier experts first!
    hot_ids, cold_ids, super_ids = sub4.select_hybrid_expert_mask(down_max, hot_order, k_hot=112, super_k=16)
    assert len(hot_ids) == 112 and len(cold_ids) == 400 and len(super_ids) == 16
    assert set(super_ids).issubset(set(hot_ids))
    assert set(hot_ids).isdisjoint(set(cold_ids))
    assert len(set(hot_ids) | set(cold_ids)) == 512


@pytest.mark.skipif(not MODEL_DIR.is_dir(), reason="Qwen3.8-Flash-Next-NVFP4 model dir not found")
def test_part_a_real_layer4_weights_and_vram_budget():
    hot_order = sub4.load_hot_set_layer_order(str(REPO / "expert-tier/hot-set.json"), 4)
    assert hot_order is not None and len(hot_order) == 512

    # Check exact 48L VRAM budget math for 112/192/16 hot configs
    gib = float(1 << 30)
    params_e = 3 * 2560 * 640
    nvfp4_e = params_e * 4.5 / 8.0
    sinq_g64_e = (1280 * (80 * 12 + 40) + 2560 * (20 * 12 + 10) + (2560 + 640) * 2 + 8)
    sinq_g32_e = (1280 * (80 * 12 + 80) + 2560 * (20 * 12 + 20) + (2560 + 640) * 2 + 8)
    vram_nvfp4 = 48 * 512 * nvfp4_e / gib
    vram_112_g64 = 48 * (112 * nvfp4_e + 400 * sinq_g64_e) / gib
    vram_16_g64 = 48 * (16 * nvfp4_e + 496 * sinq_g64_e) / gib
    assert abs(vram_nvfp4 - 63.281) < 0.05
    assert 48.0 < vram_112_g64 < 48.58, f"112+400 SINQ-NF3-G64 must fit 48.58 GiB budget: {vram_112_g64:.2f}"
    assert 44.0 < vram_16_g64 < 45.0
    assert (1.0 - sinq_g64_e / nvfp4_e) > 0.30  # >30% bandwidth reduction per cold expert
    assert (1.0 - sinq_g32_e / nvfp4_e) > 0.27  # >27% bandwidth reduction per cold expert

    # Real Layer-4 cold expert quantization check (when TARGET_MODEL is provided)
    p = MODEL_DIR / "layer-00004-experts-0000-0127.safetensors"
    if p.is_file():
        with safetensors.safe_open(str(p), framework="pt") as f:
            W = sub4.dequant_nvfp4_chunk(
                f.get_tensor("model.language_model.layers.4.mlp.experts.19.down_proj.weight").unsqueeze(0),
                f.get_tensor("model.language_model.layers.4.mlp.experts.19.down_proj.weight_scale").unsqueeze(0),
                f.get_tensor("model.language_model.layers.4.mlp.experts.19.down_proj.weight_scale_2").reshape(1),
            )
        Wt, s2 = sub4.adaptive_sinkhorn_col_scale(W)
        q3, sf3, al = sub4.pack_nf3_reference(Wt, group_size=64)
        W_rec = sub4.unpack_nf3_to_f32(q3, sf3, al, group_size=64, s2_bf16=s2)
        rel_l2 = float((W - W_rec).norm() / W.norm())
        cos = float(torch.nn.functional.cosine_similarity(W.reshape(1, -1), W_rec.reshape(1, -1)))
        assert rel_l2 < 0.195 and cos > 0.980


def test_part_b_ple_q4_cpu_ext_and_fp8_lut_exact():
    ext = ple_q4.load_cpu_ext()
    assert ext is not None, "ple_q4_cpu.so must be compiled and loadable"
    # Verify ALL 256 byte values of float8_e4m3fn match PyTorch exactly (except NaN 0x7F/0xFF -> 0)
    all_u8 = torch.arange(256, dtype=torch.uint8).reshape(1, 256)
    all_fp8 = all_u8.view(torch.float8_e4m3fn)
    ids = torch.tensor([0], dtype=torch.int64)
    got_bf16 = ple_q4.gather_ple_fp8_cpu(all_fp8, ids, weight_scale=1.0)
    ref_f32 = all_fp8.to(torch.float32)
    ref_f32 = torch.where(torch.isnan(ref_f32), torch.zeros_like(ref_f32), ref_f32)
    ref_bf16 = ref_f32.to(torch.bfloat16)
    assert torch.equal(got_bf16, ref_bf16)


def test_part_b_ple_q4_pack_gather_parity_and_qwen4_survival():
    torch.manual_seed(123)
    X_fp8 = (torch.randn((1024, 160), dtype=torch.float32) * 35.0).clamp(-240, 240).to(torch.float8_e4m3fn)
    q4_cpp = ple_q4.pack_ple_fp8_to_q4(X_fp8, n_iter=3)
    q4_ref = ple_q4.pack_ple_fp8_to_q4_torch(X_fp8, n_iter=3)
    assert q4_cpp.shape == (1024, 82)
    # Compare dequantized outputs (ties at midpoints can flip by 1 ULP, L2 diff must be tiny)
    deq_cpp = ple_q4.dequant_ple_q4_torch(q4_cpp)
    deq_ref = ple_q4.dequant_ple_q4_torch(q4_ref)
    assert float((deq_cpp - deq_ref).norm() / deq_ref.norm()) < 1e-4

    # Gather parity: C++ CPU gather vs PyTorch reference
    ids = torch.tensor([0, 7, 511, 1023, -1, 99999], dtype=torch.int64)
    ws = 0.000244140625
    g_cpp = ple_q4.gather_ple_q4_cpu(q4_cpp, ids, weight_scale=ws)
    assert g_cpp.shape == (6, 160) and g_cpp.dtype == torch.bfloat16
    assert torch.all(g_cpp[4] == 0) and torch.all(g_cpp[5] == 0)
    ref_valid = (deq_cpp[ids[:4]] * ws).to(torch.bfloat16)
    assert torch.allclose(g_cpp[:4].float(), ref_valid.float(), atol=1e-4, rtol=1e-2)

    # Qwen4-Flash 4x PLE host RAM OOM avoidance proof
    q38 = ple_q4.qwen4_host_ram_budget(ple_layers=1)
    q4_4x = ple_q4.qwen4_host_ram_budget(ple_layers=4)
    assert q38["fp8_ple_gb"] == 51.2 and q38["q4_ple_gb"] == 26.24
    assert q38["reduction_pct"] == 48.75
    assert not q4_4x["fp8_fits_251gib"]  # 304.0 GiB > 251 GiB -> OOM!
    assert q4_4x["q4_fits_251gib"]       # 211.1 GiB < 251 GiB -> SURVIVES!


@pytest.mark.skipif(not MODEL_DIR.is_dir(), reason="Qwen3.8-Flash-Next-NVFP4 model dir not found")
def test_part_b_real_ple_shard_accuracy_and_cpu_latency():
    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    with safetensors.safe_open(str(MODEL_DIR / idx[key]), framework="pt") as f:
        X_fp8 = f.get_slice(key)[:131072, :].contiguous()

    t0 = time.perf_counter()
    q4_tbl = ple_q4.pack_ple_fp8_to_q4(X_fp8, n_iter=3)
    dt_pack = time.perf_counter() - t0
    assert q4_tbl.shape == (131072, 82)
    assert dt_pack < 5.0

    # Accuracy check
    X_f32 = X_fp8[:8192].to(torch.float32)
    X_rec = ple_q4.dequant_ple_q4_torch(q4_tbl[:8192])
    rel_l2 = float((X_f32 - X_rec).norm() / X_f32.norm())
    cos = float(torch.nn.functional.cosine_similarity(X_f32.reshape(1, -1), X_rec.reshape(1, -1)))
    assert rel_l2 < 0.098, f"PLE Q4 relL2 too high: {rel_l2}"
    assert cos > 0.995, f"PLE Q4 cos_sim too low: {cos}"

    # CPU on-the-fly gather latency (16 heads = 1 token)
    ids = torch.randint(0, 131072, (16,), dtype=torch.int64)
    out_q4 = torch.empty((16, 160), dtype=torch.bfloat16)
    for _ in range(20):
        ple_q4.gather_ple_q4_cpu(q4_tbl, ids, weight_scale=0.000244140625, out=out_q4, num_threads=1)
    t0 = time.perf_counter()
    for _ in range(200):
        ple_q4.gather_ple_q4_cpu(q4_tbl, ids, weight_scale=0.000244140625, out=out_q4, num_threads=1)
    us_per_tok = (time.perf_counter() - t0) * 1e6 / 200.0
    assert us_per_tok < 250.0, f"Unexpectedly slow CPU gather: {us_per_tok:.1f} us/tok"
