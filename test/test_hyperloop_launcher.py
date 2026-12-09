# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CPU unit tests for the hyperloop edition launcher, packed MXFP4 KV config, and Looped runtime."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SERVE_FAST = REPO / "serve-fast.sh"


def _run_print(extra_env: dict[str, str], profile: str = "wa") -> dict:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "TARGET_MODEL": "/tmp/fake-model",
        "PYTHON": sys.executable,
    }
    env.update(extra_env)
    proc = subprocess.run(
        ["bash", str(SERVE_FAST), profile, "--print"],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_normal_edition_leaves_loop_and_mxfp4_off():
    out = _run_print({"FLASH_NEXT_EDITION": "normal", "CONC": "4"})
    env = out["env"]
    assert env["FLASH_NEXT_EDITION"] == "normal"
    assert env["SGLANG_OEA_K0"] == "0"
    assert env["SGLANG_GDN_QKVZ_NVFP4"] == "0"
    assert env["SGLANG_MOE_PRUNE_SINGLETON_TAU"] == "0"
    assert env["SGLANG_HC_PREFILL_FUSED"] == "bf16"
    assert env["SGLANG_SM120_LOWM_MOE"] == "1"
    assert env["SGLANG_SM120_LOWM_MOE_DET"] == "1"
    assert env["SGLANG_SM120_MOE_V3"] == "0"
    assert env["SGLANG_SM120_SHARED_EXPERT_CUDA"] == "0"
    assert env["SGLANG_SM120_SE_LOWBIT"] == ""
    assert env["SGLANG_SM120_GDN_QKVZ_BA_FUSED"] == "0"
    assert env["SGLANG_SM120_NVFP4_OUTPROJ_V4"] == "0"
    assert env["SGLANG_GDN_BOUNDARY_COND"] == "0"
    assert env["SGLANG_THINK_GUARD"] == "0"
    assert env["SGLANG_HYBRID_PLD"] == "1"
    assert env["SGLANG_HYBRID_PLD_W32"] == "1"
    assert env["SGLANG_HYBRID_PLD_V2"] == "0"
    assert env["SGLANG_GDN_TREE_WY"] == "0"
    assert env["SGLANG_GDN_REPLAYSSM_V2"] == "0"
    assert env["SGLANG_HB_BENCH_V2_HOOKS"] == "0"
    assert env["HB_1K_RHT_CUDA"] == "0"
    assert "SGLANG_LOEA_PRESET" not in env
    assert "SGLANG_QSA_PACKED_MXFP4" not in env
    assert "SGLANG_LOOPED_NUM_PASSES" not in env
    assert "SGLANG_LOOPED_CKPT" not in env


def test_hyperpro_v5_edition_defaults():
    out = _run_print({"FLASH_NEXT_EDITION": "hyperpro", "CONC": "4"})
    env = out["env"]
    assert env["FLASH_NEXT_EDITION"] == "hyperpro"
    assert env["SGLANG_DENSE_NVFP4"] == "d4_rht"
    assert env["SGLANG_LMHEAD_H22"] == "nvfp4"
    assert env["SGLANG_LOEA_PRESET"] == "L4_guard_k6_k3_cons"
    assert env["SGLANG_LOEA_BATCH_PRESET"] == "L4_guard_k6_k3_cons"
    assert env["SGLANG_LOEA_BATCH_MIN_BS"] == "3"
    assert env["SGLANG_OEA_K0"] == "0"
    assert env["SGLANG_SM120_LOWM_MOE"] == "1"
    assert env["SGLANG_SM120_LOWM_MOE_MAX_M"] == "64"
    assert env["SGLANG_SM120_LOWM_MOE_DET"] == "1"
    assert env["SGLANG_SM120_MOE_V3"] == "1"
    assert env["SGLANG_SM120_SE_LOWBIT"] == "nvfp4_1k"
    assert env["SGLANG_SM120_GDN_QKVZ_BA_FUSED"] == "1"
    assert env["SGLANG_SM120_NVFP4_OUTPROJ_V4"] == "1"
    assert env["SGLANG_HYBRID_PLD"] == "1"
    assert env["SGLANG_HYBRID_PLD_W32"] == "1"
    assert env["SGLANG_HYBRID_PLD_V2"] == "1"
    assert env["SGLANG_HYBRID_PLD_V2_TMPL"] == "1"
    assert env["SGLANG_HYBRID_PLD_V2_TMPL_W32"] == "0"
    assert env["SGLANG_GDN_TREE_WY"] == "0"
    assert env["SGLANG_GDN_REPLAYSSM_V2"] == "0"
    assert env["SGLANG_HB_BENCH_V2_HOOKS"] == "0"
    assert env["SGLANG_SM120_DRAFT_FAST"] == "1"
    assert env["SGLANG_DL_WHILE"] == "1"
    assert env["SGLANG_THINK_GUARD"] == "0"
    assert env["HB_1K_RHT_CUDA"] == "1"
    assert env["HB_1K_MTP_FC_MODE"] == "fp8"
    assert env["HB_1K_HC_MODE"] == "k1_nvfp4_k2_fp8"
    assert env["SGLANG_ADAPTIVE_STEP_A"] == "5.0"
    assert env["SGLANG_ADAPTIVE_STEP_B"] == "0.25"


def test_hyperpro_hb_stable_toolcall_preset(tmp_path):
    out = _run_print(
        {
            "FLASH_NEXT_EDITION": "hyperpro",
            "HB_STABLE_TOOLCALL": "1",
            "CONC": "4",
            "XDG_CACHE_HOME": str(tmp_path / "xdg-cache"),
        }
    )
    env = out["env"]
    assert env["FLASH_NEXT_EDITION"] == "hyperpro"
    assert env["HB_STABLE_TOOLCALL"] == "1"
    assert env["SGLANG_OEA_K0"] == "0"
    assert "SGLANG_LOEA_PRESET" not in env
    assert env["SGLANG_MOE_PRUNE_SINGLETON_TAU"] == "0"
    assert env["SGLANG_DENSE_NVFP4"] == ""
    assert env["SGLANG_HC_PREFILL_FUSED"] == "bf16"
    # Safe SM120 speedups remain enabled
    assert env["SGLANG_SM120_MOE_V3"] == "1"
    assert env["SGLANG_LMHEAD_H22"] == "nvfp4"
    assert env["SGLANG_SM120_SE_LOWBIT"] == "nvfp4_1k"
    assert env["HB_1K_HC_MODE"] == "k1_nvfp4_k2_fp8"
    assert env["SGLANG_SM120_GDN_QKVZ_BA_FUSED"] == "1"
    assert env["SGLANG_SM120_NVFP4_OUTPROJ_V4"] == "1"
    assert env["SGLANG_HYBRID_PLD_V2"] == "1"
    # Switches cleanly to VT stack & isolated VT cache dirs under $CACHE_BASE
    assert env["PYTHONPATH"].startswith(str(REPO / "flashinfer-vt:"))
    expected_base = str(tmp_path / "xdg-cache" / "flash-next-fast" / "hyperpro")
    assert env["SGLANG_CACHE_DIR"] == f"{expected_base}/sglang-vt"
    assert env["FLASHINFER_WORKSPACE_BASE"] == f"{expected_base}/workspace-vt"


def test_minigun32_profile_defaults():
    out = _run_print({}, profile="minigun32")
    env = out["env"]
    assert env["CONC"] == "32"
    assert env["SGLANG_EXPERT_TIER_K"] == "368"
    assert env["SGLANG_EXPERT_TIER_SOURCE"] == "pinned"
    assert env["SGLANG_EXPERT_TIER_BULK"] == "1"
    assert env["SGLANG_EXPERT_TIER_MOE_OPT"] == "1"
    assert env["SGLANG_EXPERT_TIER_LOEA"] == "1"
    assert env["SGLANG_SM120_LOWM_MOE"] == "1"
    assert env["SGLANG_SM120_MOE_V3"] == "0"
    assert env["SGLANG_GDN_BOUNDARY_COND"] == "1"
    assert env["SGLANG_HC_MIX2_MAX_ROWS"] == "64"
    assert env["SGLANG_QSA_PACKED_MXFP4"] == "1"
    assert "SGLANG_HYBRID_PLD" not in env
    idx = out["argv"].index("--max-total-tokens")
    assert out["argv"][idx + 1] == "1703936"


def test_hyperloop_default_synth_preset(tmp_path):
    out = _run_print(
        {
            "FLASH_NEXT_EDITION": "hyperloop",
            "CONC": "4",
            "LOOP_ADAPTER_DIR": str(tmp_path),
        }
    )
    env = out["env"]
    assert env["FLASH_NEXT_EDITION"] == "hyperloop"
    assert env["SGLANG_QSA_PACKED_MXFP4"] == "0"
    assert env["SGLANG_GDN_QKVZ_NVFP4"] == "0"
    assert env["SGLANG_OEA_K0"] == "0"
    assert env["SGLANG_LOEA_PRESET"] == "L1_guard_p2_k4"
    assert env["SGLANG_DENSE_NVFP4"] == "d4_rht"
    assert env["SGLANG_LMHEAD_H22"] == "nvfp4"
    assert env["SGLANG_SM120_LOWM_MOE"] == "1"
    assert env["SGLANG_SM120_MOE_V3"] == "0"
    assert env["SGLANG_SM120_SHARED_EXPERT_CUDA"] == "0"
    assert env["SGLANG_SM120_SE_LOWBIT"] == ""
    assert env["SGLANG_SM120_GDN_QKVZ_BA_FUSED"] == "1"
    assert env["SGLANG_SM120_NVFP4_OUTPROJ_V4"] == "1"
    assert env["SGLANG_HYBRID_PLD"] == "1"
    assert env["SGLANG_HYBRID_PLD_W32"] == "1"
    assert env["SGLANG_HYBRID_PLD_V2"] == "1"
    assert env["SGLANG_HICACHE_PREPIN_REGISTER_UNIT"] == "557056"
    assert env["SGLANG_THINK_GUARD"] == "1"
    assert env["SGLANG_THINK_GUARD_DRY"] == "1"
    assert env["SGLANG_THINK_GUARD_DRY_SCOPE"] == "all"
    assert env["SGLANG_THINK_GUARD_DRY_WINDOW"] == "4096"
    assert env["SGLANG_THINK_GUARD_DRY_ALLOW"] == "12"
    assert env["SGLANG_THINK_GUARD_DRY_MIN_OCC"] == "2"
    assert env["SGLANG_THINK_GUARD_DRY_LONG_BYPASS"] == "24"
    assert env["SGLANG_THINK_GUARD_DRY_SEED_PROMPT"] == "0"
    assert env["SGLANG_THINK_GUARD_DRY_RESET_ON_THINK_END"] == "1"
    assert env["HB_1K_RHT_CUDA"] == "1"
    assert env["SGLANG_MOE_PRUNE_SINGLETON_TAU"] == "0"
    assert env["SGLANG_LOOPED_NUM_PASSES"] == "2"
    assert env["SGLANG_LOOPED_CD_OMEGA"] == "0.0"
    assert env["SGLANG_ADAPTIVE_STEP_A"] == "6.8"
    assert env["SGLANG_ADAPTIVE_STEP_B"] == "0.33"
    assert env["SGLANG_LOOPED_CKPT"] == str(tmp_path / "synth" / "adapter.safetensors")
    assert env["PYTHONPATH"].startswith(str(REPO / "flashinfer-vtoea"))

    # Caller kill-switch cleanly disables ThinkGuard on hyperloop
    out_off = _run_print(
        {
            "FLASH_NEXT_EDITION": "hyperloop",
            "CONC": "4",
            "LOOP_ADAPTER_DIR": str(tmp_path),
            "SGLANG_THINK_GUARD": "0",
        }
    )
    assert out_off["env"]["SGLANG_THINK_GUARD"] == "0"


@pytest.mark.parametrize(
    "preset,expected_passes,expected_step_a",
    [
        ("synth", "2", "6.8"),
        ("rlvr2", "3", "9.0"),
        ("s1b2k", "3", "9.0"),
    ],
)
def test_hyperloop_presets_and_c8_adaptive_tables(
    tmp_path, preset, expected_passes, expected_step_a
):
    out = _run_print(
        {
            "FLASH_NEXT_EDITION": "hyperloop",
            "CONC": "8",
            "LOOP_PRESET": preset,
            "LOOP_ADAPTER_DIR": str(tmp_path),
        }
    )
    env = out["env"]
    assert env["SGLANG_LOOPED_NUM_PASSES"] == expected_passes
    assert env["SGLANG_ADAPTIVE_STEP_A"] == expected_step_a
    assert env["SGLANG_QSA_PACKED_MXFP4"] == "1"
    assert env["SGLANG_LOOPED_CKPT"] == str(tmp_path / preset / "adapter.safetensors")
    expected_cfg = f"w16_c8_loop_t{expected_passes}.json"
    assert env["ADAPTIVE_CONFIG"].endswith(expected_cfg)


def test_looped_module_layer_expansion_and_rht_guard():
    sys.path.insert(0, str(REPO / "python"))
    import torch
    from sglang.srt.models.qwen4_exp_looped import (
        SlicedLoRALinear,
        expand_layers_block_type,
    )

    base_types = ["linear_attention" if i % 4 != 3 else "attention" for i in range(48)]
    old = os.environ.get("SGLANG_LOOPED_NUM_PASSES")
    try:
        os.environ["SGLANG_LOOPED_NUM_PASSES"] = "2"
        exp2 = expand_layers_block_type(base_types)
        assert len(exp2) == 64
        assert sum(1 for x in exp2 if x == "attention") == 16
        os.environ["SGLANG_LOOPED_NUM_PASSES"] = "3"
        exp3 = expand_layers_block_type(base_types)
        assert len(exp3) == 80
        assert sum(1 for x in exp3 if x == "attention") == 20
    finally:
        if old is None:
            os.environ.pop("SGLANG_LOOPED_NUM_PASSES", None)
        else:
            os.environ["SGLANG_LOOPED_NUM_PASSES"] = old

    base = torch.nn.Linear(16, 16, bias=False)
    base._rht_signs_256 = torch.ones(16)
    base.quant_method = object()
    wrapped = SlicedLoRALinear(base, [(0, 16, torch.zeros(16, 4), torch.zeros(4, 16))])
    assert getattr(wrapped, "_rht_signs_256", None) is None
    assert getattr(wrapped, "quant_method", None) is None
    assert getattr(wrapped, "_has_loop_lora", False) is True
