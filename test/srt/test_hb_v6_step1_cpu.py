# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CPU unit tests for Hyperburst v6 speculative drafting & PLD v2:
  1.1 Opt-in FIFO-optimized 32K draft vocab map wiring
  1.2 Draft Temperature & Confidence Calibration
  1.3 Lossless PLD v2 ThinkTmpl extrapolation
  1.4 serve-fast.sh --print toggles & strict normal isolation
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from sglang.srt.speculative.dl_policy import (
    DraftState,
    calibrate_confidence,
    draft_conf_cal_gammas,
    draft_recur_rs_params,
    draft_temp_cal_enabled,
    reference,
    update_state,
)
from sglang.srt.speculative.hybrid_pld import (
    DEFAULT_DIGIT_IDS,
    HybridPLDHostLearner,
    TMPL_LOOKAHEAD,
    hybrid_pld_config,
)

REPO = Path(__file__).resolve().parents[2]
PUBLIC_MAP_32K = REPO / "tokenmaps" / "public_32768.pt"


def test_public_vocab_map_integrity():
    assert PUBLIC_MAP_32K.is_file(), f"Missing public map: {PUBLIC_MAP_32K}"
    m_pub = torch.load(PUBLIC_MAP_32K, map_location="cpu", weights_only=True)
    if isinstance(m_pub, torch.Tensor):
        m_pub = m_pub.tolist()
    assert isinstance(m_pub, list)
    assert len(m_pub) == 32768
    assert min(m_pub) >= 0
    assert max(m_pub) < 248320
    assert len(set(m_pub)) == 32768


def test_draft_temp_cal_kill_switch_identity():
    env_off = {"SGLANG_DRAFT_TEMP_CAL": "0"}
    assert not draft_temp_cal_enabled(env_off)
    assert draft_conf_cal_gammas(env_off) == (1.0, 1.0)
    assert draft_recur_rs_params(0.7, 0.9, env_off) == (0.7, 0.9)

    # Bit-identical DL reference when gamma0 == gamma_recur == 1.0
    confs = [0.75, 0.68, 0.65, 0.62, 0.90, 0.95, 0.98]
    assert reference(confs, 0.20) == reference(confs, 0.20, gamma0=1.0, gamma_recur=1.0)
    for p in (0.0, 0.25, 0.5, 0.73, 0.99, 1.0):
        assert calibrate_confidence(p, 0, 1.0, 1.0) == p
        assert calibrate_confidence(p, 3, 1.0, 1.0) == p


def test_draft_temp_cal_corrects_overconfidence_preserves_code():
    env_on = {"SGLANG_DRAFT_TEMP_CAL": "1"}
    assert draft_temp_cal_enabled(env_on)
    g0, gr = draft_conf_cal_gammas(env_on)
    assert g0 == pytest.approx(1.20)
    assert gr == pytest.approx(1.35)
    ts_r, oh_r = draft_recur_rs_params(0.7, 0.9, env_on)
    assert ts_r == pytest.approx(1.0)
    assert oh_r == pytest.approx(0.95)

    # Overconfident prose-en chain (raw prod=0.734*0.688*0.651*0.631=0.207 >= 0.20)
    # should early-stop at length 3 under calibrated survival (true survival ~0.121)
    prose_confs = [0.734, 0.688, 0.651, 0.631, 0.647, 0.659, 0.660]
    raw_res = reference(prose_confs, 0.20, gamma0=1.0, gamma_recur=1.0)
    cal_res = reference(prose_confs, 0.20, gamma0=g0, gamma_recur=gr)
    assert raw_res.length == 4
    assert cal_res.length < raw_res.length

    # High-confidence code-edit chain (p ~ 0.985) stays full length!
    code_confs = [0.985] * 15
    assert reference(code_confs, 0.30, gamma0=g0, gamma_recur=gr).length == 15

    # Boundary & NaN safety
    s0 = DraftState(1.0, 0, True)
    assert not update_state(s0, float("nan"), 0, 7, 0.20, gamma0=g0, gamma_recur=gr).active
    assert calibrate_confidence(0.0, 1, g0, gr) == 0.0
    assert calibrate_confidence(1.0, 1, g0, gr) == 1.0

    # Custom env overrides
    env_custom = {
        "SGLANG_DRAFT_TEMP_CAL": "1",
        "SGLANG_DRAFT_CONF_CAL_GAMMA0": "1.10",
        "SGLANG_DRAFT_CONF_CAL_GAMMA_RECUR": "1.50",
        "SGLANG_DRAFT_TEMP_SCALE_RECUR": "1.15",
        "SGLANG_DRAFT_ONEHOT_ABOVE_RECUR": "0.97",
    }
    assert draft_conf_cal_gammas(env_custom) == (pytest.approx(1.10), pytest.approx(1.50))
    assert draft_recur_rs_params(0.7, 0.9, env_custom) == (pytest.approx(1.15), pytest.approx(0.97))


def test_pld_v2_think_tmpl_extrapolation_and_zero_false_trigger():
    # Config kill-switch defaults
    cfg_off = hybrid_pld_config({"SGLANG_HYBRID_PLD": "1", "SGLANG_HYBRID_PLD_V2": "0"})
    assert cfg_off["v2_enabled"] is False
    assert cfg_off["v2_tmpl"] is False
    assert cfg_off["v2_tmpl_w32"] is False

    cfg_on = hybrid_pld_config({"SGLANG_HYBRID_PLD": "1", "SGLANG_HYBRID_PLD_V2": "1"})
    assert cfg_on["v2_enabled"] is True
    assert cfg_on["v2_tmpl"] is True
    assert cfg_on["v2_tmpl_w32"] is False  # W32 for ThinkTmpl MUST stay OFF by default

    # Arithmetic progression template: "Step 1: ok\nStep 2: ok\nStep 3: ok\n"
    d = DEFAULT_DIGIT_IDS
    STEP, COLON_OK_NL = 500, 501
    seq = []
    for n in (1, 2, 3):
        seq += [STEP, d[n], COLON_OK_NL]
    # Add prefix padding so len >= 24
    prefix = [600 + i for i in range(18)]
    learner = HybridPLDHostLearner(
        prompt_ids=[1, 2, 3, 4],
        vocab_size=248320,
        enable_think_tmpl=True,
    )
    learner.observe_committed(prefix + seq)
    assert learner.tmpl_draft is not None and len(learner.tmpl_draft) >= 12
    # Expect Step 4: ok\n Step 5: ok\n Step 6: ok\n ...
    expected_head = [STEP, d[4], COLON_OK_NL, STEP, d[5], COLON_OK_NL, STEP, d[6], COLON_OK_NL]
    assert learner.tmpl_draft[: len(expected_head)] == expected_head
    assert len(learner.tmpl_draft) == TMPL_LOOKAHEAD

    # Multi-digit carry progression: 8 -> 9 -> 10 -> 11
    learner2 = HybridPLDHostLearner(
        prompt_ids=[1, 2, 3, 4],
        vocab_size=248320,
        enable_think_tmpl=True,
    )
    seq2 = []
    for n in (7, 8, 9):
        seq2 += [STEP, d[n], COLON_OK_NL]
    learner2.observe_committed(prefix + seq2)
    assert learner2.tmpl_draft[:8] == [STEP, d[1], d[0], COLON_OK_NL, STEP, d[1], d[1], COLON_OK_NL]

    # Cyclic 2-period progression: 0, 1, 0, 1 -> 0, 1
    learner3 = HybridPLDHostLearner(
        prompt_ids=[1, 2, 3, 4],
        vocab_size=248320,
        enable_think_tmpl=True,
    )
    seq3 = []
    for n in (0, 1, 0, 1):
        seq3 += [STEP, d[n], COLON_OK_NL]
    learner3.observe_committed(prefix + seq3)
    assert learner3.tmpl_draft[:6] == [STEP, d[0], COLON_OK_NL, STEP, d[1], COLON_OK_NL]

    # Non-repeating prose token stream MUST have 0 false triggers
    prose_toks = [1000 + (i * 37 + (i // 3) * 13) % 5000 for i in range(200)]
    learner_prose = HybridPLDHostLearner(
        prompt_ids=[1, 2, 3, 4],
        vocab_size=248320,
        enable_think_tmpl=True,
    )
    triggers = 0
    for start in range(0, len(prose_toks), 4):
        learner_prose.observe_committed(prose_toks[start : start + 4])
        if learner_prose.tmpl_draft:
            triggers += 1
    assert triggers == 0, f"Unexpected false triggers on prose: {triggers}"


def _serve_print(edition: str, tmp_path: Path, extra_env: dict[str, str]) -> dict:
    model_dir = tmp_path / f"model-{edition}"
    model_dir.mkdir(exist_ok=True)
    xdg_cache = tmp_path / "xdg-cache"
    xdg_cache.mkdir(exist_ok=True)
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(tmp_path),
        "XDG_CACHE_HOME": str(xdg_cache),
        "FLASH_NEXT_EDITION": edition,
        "CONC": "4",
        "FLASH_NEXT_HICACHE_GB": "32",
        "DISPLAY_RESERVE_GB": "0",
        "WA_MEM_FRACTION": "0.945",
        "MAX_TOTAL_TOKENS": "278528",
        "PORT": "8001",
        "TARGET_MODEL": str(model_dir),
    }
    env.update(extra_env)
    out = subprocess.check_output(
        ["bash", str(REPO / "serve-fast.sh"), "wa", "--print"],
        env=env,
        text=True,
        stderr=subprocess.DEVNULL,
    )
    return json.loads(out)


def test_serve_fast_step1_toggles_and_normal_isolation(tmp_path: Path):
    # hyperpro default: ThinkTmpl ON (=1), FIFO-32K & TempCal OFF (=0, opt-in)
    base = _serve_print("hyperpro", tmp_path, {})
    assert base["env"]["SGLANG_DRAFT_FIFO_OPT_VOCAB"] == "0"
    assert base["env"]["SGLANG_DRAFT_TEMP_CAL"] == "0"
    assert base["env"]["SGLANG_HYBRID_PLD_V2"] == "1"
    assert base["env"]["SGLANG_HYBRID_PLD_V2_TMPL"] == "1"
    assert base["env"]["SGLANG_HYBRID_PLD_V2_TMPL_W32"] == "0"
    assert "tokenmaps/public_32768.pt" in base["argv"]

    # Kill-switch cleanly disables ThinkTmpl
    off = _serve_print("hyperpro", tmp_path, {"SGLANG_HYBRID_PLD_V2": "0"})
    assert off["env"]["SGLANG_HYBRID_PLD_V2"] == "0"

    # Toggling FIFO-32K with a user-provided map switches --speculative-token-map cleanly
    custom_fifo = tmp_path / "custom_fifo_32768.pt"
    custom_fifo.write_bytes(b"")
    fifo = _serve_print(
        "hyperpro",
        tmp_path,
        {
            "SGLANG_DRAFT_FIFO_OPT_VOCAB": "1",
            "SGLANG_DRAFT_FIFO_OPT_VOCAB_PATH": str(custom_fifo),
        },
    )
    assert fifo["env"]["SGLANG_DRAFT_FIFO_OPT_VOCAB"] == "1"
    assert str(custom_fifo) in fifo["argv"]

    # Toggling Draft Calibration, ThinkTmpl, and TreeWY/LumoTree/Graft switches
    s1 = _serve_print(
        "hyperpro",
        tmp_path,
        {
            "SGLANG_DRAFT_FIFO_OPT_VOCAB": "1",
            "SGLANG_DRAFT_FIFO_OPT_VOCAB_PATH": str(custom_fifo),
            "SGLANG_DRAFT_TEMP_CAL": "1",
            "SGLANG_HYBRID_PLD_V2": "1",
            "SGLANG_GDN_TREE_WY": "1",
            "SGLANG_LUMOTREE_PLE": "1",
            "SGLANG_GRAFT_HYBRID_TREE": "1",
        },
    )
    assert s1["env"]["SGLANG_DRAFT_TEMP_CAL"] == "1"
    assert s1["env"]["SGLANG_HYBRID_PLD_V2"] == "1"
    assert s1["env"]["SGLANG_HYBRID_PLD_V2_TMPL"] == "1"
    assert s1["env"]["SGLANG_HYBRID_PLD_V2_TMPL_W32"] == "0"
    assert s1["env"]["SGLANG_GDN_TREE_WY"] == "1"
    assert s1["env"]["SGLANG_LUMOTREE_PLE"] == "1"
    assert s1["env"]["SGLANG_GRAFT_HYBRID_TREE"] == "1"

    # Strict normal isolation: zero lossy kernels, all Step 1 & Step 2 switches OFF,
    # cache strictly under XDG_CACHE_HOME/flash-next-fast/normal
    norm = _serve_print("normal", tmp_path, {})
    assert norm["env"].get("SGLANG_OEA_K0") == "0"
    assert "SGLANG_LOEA_PRESET" not in norm["env"]
    assert norm["env"]["SGLANG_MOE_PRUNE_SINGLETON_TAU"] == "0"
    assert norm["env"]["SGLANG_DENSE_NVFP4"] == ""
    assert norm["env"]["SGLANG_LMHEAD_H22"] == ""
    assert norm["env"]["SGLANG_DRAFT_FIFO_OPT_VOCAB"] == "0"
    assert norm["env"]["SGLANG_DRAFT_TEMP_CAL"] == "0"
    assert norm["env"]["SGLANG_HYBRID_PLD_V2"] == "0"
    assert norm["env"]["SGLANG_GDN_TREE_WY"] == "0"
    assert norm["env"]["SGLANG_LUMOTREE_PLE"] == "0"
    assert norm["env"]["SGLANG_GRAFT_HYBRID_TREE"] == "0"
    expected_cache = str(tmp_path / "xdg-cache" / "flash-next-fast" / "normal")
    for k in ("TRITON_CACHE_DIR", "SGLANG_JIT_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE", "SGLANG_CACHE_DIR"):
        if k in norm["env"]:
            assert norm["env"][k].startswith(expected_cache), f"Cache mismatch in {k}: {norm['env'][k]}"


def test_sm120_draft_fast_cal_signatures_present():
    src = (
        REPO / "python" / "sglang" / "srt" / "speculative" / "csrc" / "sm120_draft_fast.cu"
    ).read_text(encoding="utf-8")
    assert "run_reset_chain_while_m1" in src
    assert "run_draft_finalize_while_m1" in src
    assert "conf_gamma0" in src
    assert "conf_gamma_recur" in src
