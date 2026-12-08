# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""100% CPU unit & reference-parity test suite for Hyperburst v6 ReplaySSM v2."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from sglang.srt.layers.attention.linear.kernels.gdn_replayssm_v2 import (
    _SO_PATH,
    block_forward_sub_tmat_cpu,
    gdn_sequential_ref_fp32,
    is_replayssm_v2_enabled,
    k_deinterleave_fp8_cpu,
    k_interleave_fp8_cpu,
    load_sm120_replayssm_v2_ext,
    quantize_state_fp8_per_row_cpu,
    recombine_bf16_i16_to_fp32_cpu,
    replayssm_v2_config,
    replayssm_v2_multistep_cpu,
    split_fp32_to_bf16_i16_cpu,
    sw128_off_cpu,
)


def test_kill_switch_defaults():
    old = os.environ.pop("SGLANG_GDN_REPLAYSSM_V2", None)
    try:
        assert not is_replayssm_v2_enabled(), "Must default OFF (0)"
        cfg = replayssm_v2_config()
        assert cfg["enabled"] is False
        assert cfg["flush_steps"] == 8
        assert cfg["fp32_resync"] is True
        assert cfg["async_commit"] is True

        os.environ["SGLANG_GDN_REPLAYSSM_V2"] = "1"
        assert is_replayssm_v2_enabled() is True
    finally:
        if old is None:
            os.environ.pop("SGLANG_GDN_REPLAYSSM_V2", None)
        else:
            os.environ["SGLANG_GDN_REPLAYSSM_V2"] = old


def test_extension_loads_and_zero_spill_sass():
    expected_syms = (
        "verify",
        "commit_plan",
        "flush_all_layers",
        "sync_fp8_all_layers",
        "bind_slots",
        "invalidate_slots",
    )
    cu_src = (
        REPO_ROOT / "python/sglang/srt/layers/attention/linear/csrc/sm120_replayssm_v2.cu"
    ).read_text(encoding="utf-8")
    for fn in expected_syms:
        assert f'"{fn}"' in cu_src, f"Missing pybind export {fn} in sm120_replayssm_v2.cu"

    if not _SO_PATH.is_file():
        return
    ext = load_sm120_replayssm_v2_ext(auto_build=False)
    for fn in expected_syms:
        assert hasattr(ext, fn), f"Missing exported symbol {fn}"

    cuobjdump = shutil.which("cuobjdump") or str(
        Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin" / "cuobjdump"
    )
    if not os.path.exists(cuobjdump):
        return
    res_out = subprocess.check_output(
        [cuobjdump, "--dump-resource-usage", str(_SO_PATH)], text=True
    )
    cur = None
    seen_le8 = 0
    seen_flush = 0
    for line in res_out.splitlines():
        if "Function " in line:
            cur = line.split("Function ")[1].strip().rstrip(":")
        elif cur and "REG:" in line:
            stk = int(re.search(r"STACK:(\d+)", line).group(1))
            loc = int(re.search(r"LOCAL:(\d+)", line).group(1))
            smem = int(re.search(r"SHARED:(\d+)", line).group(1))
            assert stk == 0 and loc == 0, f"Stack/local spill in {cur}: {line}"
            if "verify_le8_kernel" in cur and "ELi1E" in cur:
                assert smem <= 25600, f"verify_le8 NV=1 SMEM {smem} breaks 4 CTAs/SM"
                seen_le8 += 1
            if "flush_all_layers_kernel" in cur:
                assert smem <= 20480, f"flush_all_layers SMEM {smem} breaks 5 CTAs/SM"
                seen_flush += 1
    assert seen_le8 >= 6 and seen_flush == 2

    sass_out = subprocess.check_output(
        [cuobjdump, "--dump-sass", str(_SO_PATH)], text=True
    )
    for op in ("LDL", "STL"):
        matches = re.findall(rf"\s{op}(?:\.[A-Z0-9]+)?\s", sass_out)
        assert len(matches) == 0, f"Found {len(matches)} {op} spill instructions in SASS!"


def test_split_fp32_zero_ulp():
    torch.manual_seed(42)
    x = torch.cat(
        [
            torch.randn(100000, dtype=torch.float32),
            torch.tensor(
                [0.0, -0.0, 1.0, -1.0, 1e-30, -1e-30, 1e10, -1e10, 3.1415927, 65504.0],
                dtype=torch.float32,
            ),
        ]
    )
    hi, lo = split_fp32_to_bf16_i16_cpu(x)
    rec = recombine_bf16_i16_to_fp32_cpu(hi, lo)
    assert torch.equal(rec.view(torch.int32), x.view(torch.int32)), (
        f"Split-FP32 not 0-ULP! max diff={(rec - x).abs().max().item()}"
    )


def test_k_interleave_and_mma_b_fragment_mapping():
    # Verify exact bijection AND exact alignment with ldmatrix.m8n8 + mma.m16n8k16 B-fragment
    logical = torch.arange(128, dtype=torch.uint8).unsqueeze(0)  # [1, 128]
    inter = k_interleave_fp8_cpu(logical)
    back = k_deinterleave_fp8_cpu(inter)
    assert torch.equal(back, logical)

    # Simulate quantize_and_store_fp8_row __shfl_xor_sync(..., 1) across 16 lanes (8 bytes/lane)
    lane_out = torch.zeros(128, dtype=torch.uint8)
    for lk in range(16):
        lo32 = [lk * 8 + i for i in range(4)]
        hi32 = [lk * 8 + 4 + i for i in range(4)]
        peer = lk ^ 1
        peer_lo = [peer * 8 + i for i in range(4)]
        peer_hi = [peer * 8 + 4 + i for i in range(4)]
        is_odd = (lk & 1) != 0
        recv = peer_hi if is_odd else peer_lo
        a32 = recv if is_odd else lo32
        b32 = hi32 if is_odd else recv
        w0 = [a32[0], a32[1], b32[0], b32[1]]
        w1 = [a32[2], a32[3], b32[2], b32[3]]
        for i, v in enumerate(w0 + w1):
            lane_out[lk * 8 + i] = v
    assert torch.equal(lane_out.unsqueeze(0), inter), "Warp shuffle mismatch vs CPU interleave!"

    # Verify MMA B-fragment unpacking for every ka in 0..7 and tid_in_group in 0..3:
    # ldmatrix delivers 4 bytes at offset (ka*16 + tid*4 .. +3) to register bp
    # low 16b -> b0 = (k_{ka*16 + 2*tid}, k_{ka*16 + 2*tid + 1})
    # high 16b -> b1 = (k_{ka*16 + 2*tid + 8}, k_{ka*16 + 2*tid + 9})
    row = inter[0].tolist()
    for ka in range(8):
        for tid in range(4):
            off = ka * 16 + tid * 4
            assert row[off + 0] == ka * 16 + 2 * tid
            assert row[off + 1] == ka * 16 + 2 * tid + 1
            assert row[off + 2] == ka * 16 + 2 * tid + 8
            assert row[off + 3] == ka * 16 + 2 * tid + 9


def test_sw128_bijection_and_bank_conflict_free():
    for row_bytes in (128, 256):
        n_chunks = row_bytes // 16
        seen = set()
        for row in range(16):
            for c in range(n_chunks):
                off = sw128_off_cpu(row, c * 16, row_bytes)
                assert 0 <= off < 16 * row_bytes
                assert off % 16 == 0
                seen.add(off)
        assert len(seen) == 16 * n_chunks, f"SW128 not a bijection for row_bytes={row_bytes}"

        # Bank-conflict-free check for ldmatrix (8 rows x 16B = 32 banks touched per column!)
        for c in range(n_chunks):
            banks = set()
            for r in range(8):
                off = sw128_off_cpu(r, c * 16, row_bytes)
                b0 = (off // 4) % 32
                for k in range(4):
                    banks.add((b0 + k) % 32)
            assert len(banks) == 32, f"Bank conflict detected at row_bytes={row_bytes}, c={c}"


def test_block_forward_sub_tmat_normal_and_adversarial():
    torch.manual_seed(123)
    for T in (1, 2, 4, 8, 12, 16, 24, 32):
        # 1. Normal random keys & gates
        k = torch.randn(T, 128)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        g = -torch.rand(T) * 0.5
        G = torch.cumsum(g, dim=0)
        beta = torch.sigmoid(torch.randn(T))
        idx = torch.arange(T)
        strict = idx[:, None] > idx[None, :]
        E = torch.where(strict, torch.exp(torch.where(strict, G[:, None] - G[None, :], torch.zeros(T, T))), torch.zeros(T, T))
        neg_l = -beta[:, None] * E * (k @ k.T)
        t_got = block_forward_sub_tmat_cpu(neg_l, beta)
        I = torch.eye(T)
        t_ref = torch.linalg.solve(I - neg_l, torch.diag(beta))
        err = (t_got - t_ref).abs().max().item()
        assert err < 1e-5, f"Normal T={T} forward-sub error {err}"

        # 2. Adversarial: IDENTICAL keys k_i = k_0, beta = 1.0, g = 0.0 (worst-case condition!)
        k0 = torch.randn(1, 128)
        k0 = k0 / k0.norm()
        k_adv = k0.expand(T, 128).contiguous()
        beta_adv = torch.ones(T)
        neg_l_adv = -torch.tril(k_adv @ k_adv.T, diagonal=-1)
        t_got_adv = block_forward_sub_tmat_cpu(neg_l_adv, beta_adv)
        t_ref_adv = torch.linalg.solve(I - neg_l_adv, torch.eye(T))
        err_adv = (t_got_adv - t_ref_adv).abs().max().item()
        assert err_adv < 1e-5, f"Adversarial T={T} forward-sub error {err_adv}"


def test_multistep_replayssm_v2_cpu_parity():
    torch.manual_seed(777)
    H, HV, K, V = 2, 6, 128, 128
    scale = K**-0.5
    A_log = torch.randn(HV) * 0.3 - 1.5
    dt_bias = torch.randn(HV) * 0.2
    h_init_bf16 = (torch.randn(HV, V, K) * 0.1).to(torch.bfloat16)

    # 36 steps across mixed adaptive widths T in {2, 4, 8, 16, 32} + radix track points!
    widths = [2, 4, 8, 4, 2, 16, 4, 2, 8, 32, 4, 2] * 3
    steps_data = []
    acc_q, acc_k, acc_v, acc_a, acc_b = [], [], [], [], []
    track_ref_steps = {}
    cum_tok = 0
    for si, T in enumerate(widths):
        q = (torch.randn(T, H, K) * 0.5).to(torch.bfloat16)
        k = (torch.randn(T, H, K) * 0.5).to(torch.bfloat16)
        v = (torch.randn(T, HV, V) * 0.5).to(torch.bfloat16)
        a = torch.randn(T, HV) * 0.5
        b = torch.randn(T, HV) * 0.5
        acc_step = (si * 7) % T
        track_step = (acc_step // 2) if (si in (5, 19, 31)) else -1
        steps_data.append(
            {
                "q": q,
                "k": k,
                "v": v,
                "a": a,
                "b": b,
                "accepted_steps": acc_step,
                "track_step": track_step,
            }
        )
        accept_len = acc_step + 1
        if track_step >= 0:
            track_ref_steps[si] = cum_tok + track_step + 1
        cum_tok += accept_len
        acc_q.append(q[:accept_len])
        acc_k.append(k[:accept_len])
        acc_v.append(v[:accept_len])
        acc_a.append(a[:accept_len])
        acc_b.append(b[:accept_len])

    # Run ReplaySSM v2 CPU reference
    outs_v2, h_final_v2, tracked_v2 = replayssm_v2_multistep_cpu(
        steps_data,
        A_log,
        dt_bias,
        h_init_bf16,
        scale,
        flush_steps=8,
        flush_tok=24,
        fp32_resync=True,
    )

    # Exact FP32 sequential ground truth over all accepted tokens
    all_q = torch.cat(acc_q, dim=0)
    all_k = torch.cat(acc_k, dim=0)
    all_v = torch.cat(acc_v, dim=0)
    all_a = torch.cat(acc_a, dim=0)
    all_b = torch.cat(acc_b, dim=0)
    _, h_final_ref = gdn_sequential_ref_fp32(
        all_q, all_k, all_v, all_a, all_b, A_log, dt_bias, h_init_bf16.to(torch.float32), scale
    )

    state_max_err = (h_final_v2 - h_final_ref).abs().max().item()
    assert state_max_err < 1e-5, f"Multi-step state max_err={state_max_err} >= 1e-5!"

    # Verify every radix boundary snapshot matches exact FP32 state cast to BF16
    for si, tok_end in track_ref_steps.items():
        assert si in tracked_v2
        _, h_ref_snap = gdn_sequential_ref_fp32(
            all_q[:tok_end],
            all_k[:tok_end],
            all_v[:tok_end],
            all_a[:tok_end],
            all_b[:tok_end],
            A_log,
            dt_bias,
            h_init_bf16.to(torch.float32),
            scale,
        )
        snap_err = (tracked_v2[si].to(torch.float32) - h_ref_snap.to(torch.bfloat16).to(torch.float32)).abs().max().item()
        assert snap_err <= 2e-2, f"Track snapshot step {si} err={snap_err}"

    # Verify per-step output quality on every verify step (including rejected draft positions!)
    h_cur = h_init_bf16.to(torch.float32).clone()
    max_rel_l2 = 0.0
    for si, sd in enumerate(steps_data):
        out_ref, _ = gdn_sequential_ref_fp32(
            sd["q"], sd["k"], sd["v"], sd["a"], sd["b"], A_log, dt_bias, h_cur, scale
        )
        out_got = outs_v2[si].to(torch.float32)
        rel = (out_got - out_ref).norm().item() / (out_ref.norm().item() + 1e-6)
        max_rel_l2 = max(max_rel_l2, rel)
        acc_len = sd["accepted_steps"] + 1
        _, h_cur = gdn_sequential_ref_fp32(
            sd["q"][:acc_len],
            sd["k"][:acc_len],
            sd["v"][:acc_len],
            sd["a"][:acc_len],
            sd["b"][:acc_len],
            A_log,
            dt_bias,
            h_cur,
            scale,
        )
    assert max_rel_l2 < 0.035, f"Verify output rel_l2={max_rel_l2} too high!"
    print(
        f"[multistep_cpu] {len(steps_data)} steps ({cum_tok} accepted toks): "
        f"state_max_err={state_max_err:.3e} (<1e-5), max_out_rel_l2={max_rel_l2:.5f}"
    )


def test_hbm_traffic_accounting():
    # Qwen3.5-35B-A3B: NL=36, H=16, HV=48, K=V=128
    NL, H, HV, K, V = 36, 16, 48, 128, 128
    # Baseline FlashInfer WY (54 MiB BF16 read) + Async RecoverSSM (54 MiB read + 54 MiB write)
    # at c=32, T=2
    T = 2
    qkv_bytes = NL * T * (H * K + H * K + HV * V) * 2
    out_bytes = NL * T * HV * V * 2
    bf16_state = NL * HV * V * K * 2  # 54 MiB
    fp8_state = NL * HV * V * K * 1  # 27 MiB
    base_total = (bf16_state + qkv_bytes + out_bytes) + (2 * bf16_state)
    # ReplaySSM v2: FP8 state read (27 MiB) + avg ring read (m_avg=7) + ring write (T=2) + K=8 split-FP32 flush (1/8)
    ring_w = NL * T * (H * K + HV * V + HV * V) * 2
    ring_r = NL * 7 * (H * K + HV * V) * 2
    flush_bytes = (
        2 * bf16_state + 2 * bf16_state + fp8_state + NL * 14 * (H * K + HV * V) * 2
    ) / 8.0
    v2_total = fp8_state + qkv_bytes + out_bytes + ring_r + ring_w + flush_bytes
    reduction = 1.0 - (v2_total / base_total)
    assert reduction > 0.55, f"Expected >55% HBM reduction, got {reduction*100:.1f}%"
    print(
        f"[hbm_accounting] c=32 T=2: base={base_total/1048576:.1f} MiB/req vs "
        f"v2={v2_total/1048576:.1f} MiB/req ({-reduction*100:.1f}%)"
    )


def test_serve_fast_print_smoke(tmp_path: Path | None = None):
    import json
    import tempfile

    td = None
    if tmp_path is None:
        td = tempfile.TemporaryDirectory()
        model_dir = td.name
    else:
        model_dir = str(tmp_path)
    try:
        for mode, extra in (("wa", {"FLASH_NEXT_EDITION": "hyperpro"}), ("minigun32", {})):
            for val in ("0", "1"):
                env = dict(os.environ)
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["TARGET_MODEL"] = model_dir
                env.update(extra)
                if val == "1":
                    env["SGLANG_GDN_REPLAYSSM_V2"] = "1"
                else:
                    env.pop("SGLANG_GDN_REPLAYSSM_V2", None)
                out = subprocess.check_output(
                    ["bash", str(REPO_ROOT / "serve-fast.sh"), mode, "--print"],
                    env=env,
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
                payload = json.loads(out)
                argv = payload["argv"]
                p_env = payload["env"]
                assert "--gdn-mtp-cache-mode" in argv
                assert argv[argv.index("--gdn-mtp-cache-mode") + 1] == "none"
                if val == "1":
                    assert p_env.get("SGLANG_GDN_REPLAYSSM_V2") == "1"
                else:
                    assert p_env.get("SGLANG_GDN_REPLAYSSM_V2", "0") == "0"

        # Strict normal isolation: dirty SGLANG_GDN_REPLAYSSM_V2=1 must NOT leak into normal.
        env_nm = dict(os.environ)
        env_nm["CUDA_VISIBLE_DEVICES"] = ""
        env_nm["TARGET_MODEL"] = model_dir
        env_nm["FLASH_NEXT_EDITION"] = "normal"
        env_nm["SGLANG_GDN_REPLAYSSM_V2"] = "1"
        out_nm = subprocess.check_output(
            ["bash", str(REPO_ROOT / "serve-fast.sh"), "wa", "--print"],
            env=env_nm,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        assert json.loads(out_nm)["env"].get("SGLANG_GDN_REPLAYSSM_V2", "0") == "0"
    finally:
        if td is not None:
            td.cleanup()


if __name__ == "__main__":
    tests = [
        test_kill_switch_defaults,
        test_extension_loads_and_zero_spill_sass,
        test_split_fp32_zero_ulp,
        test_k_interleave_and_mma_b_fragment_mapping,
        test_sw128_bijection_and_bank_conflict_free,
        test_block_forward_sub_tmat_normal_and_adversarial,
        test_multistep_replayssm_v2_cpu_parity,
        test_hbm_traffic_accounting,
        test_serve_fast_print_smoke,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} CPU TESTS PASSED!")
