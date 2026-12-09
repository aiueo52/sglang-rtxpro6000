# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""CPU unit tests for hb-v5-think-guard:
  1. Real SGLang bug fixes: eagle_utils::eagle_sample custom_logit_processor wiring
     and Qwen3/Qwen3.8/Qwen4 dynamic thinking token ID resolution (248068/248069).
  2. ThinkGuard-CUSUM + Confidence-Gated NoWait + DRY-Spec (CPU reference,
     non-thinking bit-exact identity, <think> boundary transitions, per-request opt-in).
  3. ASC-Think (5 KB/layer BF16 steering vector calibration, KL trust region,
     <think>-masked injection with non-thinking bit-exactness).
  4. serve-fast.sh wa --print default normal-tier preservation check.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from sglang.srt.layers.sampler import apply_custom_logit_processor
from sglang.srt.sampling.custom_logit_processor import (
    DisallowedTokensLogitsProcessor,
    Qwen38ThinkingBudgetLogitProcessor,
    Qwen3ThinkingBudgetLogitProcessor,
)
from sglang.srt.speculative.asc_think import (
    ASCThinkManager,
    apply_asc_steering_cpu,
    build_think_token_mask_1d,
    compute_asc_steering_vector,
    compute_kl_trust_region_alpha,
)
from sglang.srt.speculative.think_guard import (
    DRY_MODE_ALL,
    DRY_MODE_OFF,
    DRY_MODE_THINK_ONLY,
    HARD_FORCE_LOGIT,
    QWEN38_REFLECTION_TOKEN_IDS,
    ThinkGuardConfig,
    ThinkGuardCPUController,
    ThinkGuardReqState,
    batch_requests_think_guard,
    open_thinking_state_from_ids,
    parse_req_think_guard_config,
    resolve_thinking_token_ids,
    think_guard_config_from_env,
)


def _make_req(
    origin_input_ids,
    output_ids=(),
    *,
    vocab_size=248320,
    think_start_token_id=None,
    think_end_token_id=None,
    newline_token_id=None,
    custom_params=None,
    req_pool_idx=0,
    rid="req-0",
):
    return SimpleNamespace(
        rid=rid,
        req_pool_idx=req_pool_idx,
        origin_input_ids=list(origin_input_ids),
        output_ids=list(output_ids),
        vocab_size=vocab_size,
        think_start_token_id=think_start_token_id,
        think_end_token_id=think_end_token_id,
        newline_token_id=newline_token_id,
        sampling_params=SimpleNamespace(custom_params=custom_params),
    )


# ---------------------------------------------------------------------------
# 1. Dynamic Thinking Token ID Resolution & ThinkingBudgetLogitProcessor Fixes
# ---------------------------------------------------------------------------


def test_resolve_thinking_token_ids_tokenizer_and_config():
    # (a) Live tokenizer with custom IDs (e.g. future Qwen4/custom model)
    class MockTok:
        unk_token_id = 0

        def convert_tokens_to_ids(self, tok):
            return {"<think>": 300001, "</think>": 300002}.get(tok, 0)

        def encode(self, text, add_special_tokens=False):
            return {"\n": [10]}.get(text, [99])

    assert resolve_thinking_token_ids(tokenizer=MockTok()) == (300001, 300002, 10)

    # (b) Qwen3.8 / Qwen4 model_config without tokenizer
    mc_q38 = SimpleNamespace(
        vocab_size=248320,
        hf_config=SimpleNamespace(model_type="qwen4_exp"),
        think_start_id=None,
        think_end_id=None,
        think_end_ids=None,
        newline_token_id=None,
    )
    assert resolve_thinking_token_ids(model_config=mc_q38) == (248068, 248069, 198)

    # (c) Legacy Qwen3 model_config (151K vocab)
    mc_q3 = SimpleNamespace(
        vocab_size=151936,
        hf_config=SimpleNamespace(model_type="qwen3"),
        think_start_id=None,
        think_end_id=None,
        think_end_ids=None,
        newline_token_id=None,
    )
    assert resolve_thinking_token_ids(model_config=mc_q3) == (151667, 151668, 198)


def test_resolve_thinking_token_ids_real_qwen38_tokenizer():
    model_dir_str = os.environ.get("TARGET_MODEL", "").strip()
    model_dir = Path(model_dir_str) if model_dir_str else None
    if model_dir is None or not model_dir.exists():
        pytest.skip("Set TARGET_MODEL to a local Qwen3.8-Flash-Next model directory")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    assert resolve_thinking_token_ids(tokenizer=tok) == (248068, 248069, 198)


def test_qwen3_thinking_budget_processor_qwen38_and_legacy_and_dill():
    # Verify dill serialization round-trip works for both classes
    proc_str = Qwen3ThinkingBudgetLogitProcessor.to_str()
    proc = Qwen3ThinkingBudgetLogitProcessor.from_str(proc_str)
    proc38 = Qwen38ThinkingBudgetLogitProcessor.from_str(
        Qwen38ThinkingBudgetLogitProcessor.to_str()
    )

    # Qwen3.8 (248320 vocab, <think>=248068, </think>=248069)
    req_q38 = _make_req(
        origin_input_ids=[10, 248068, 198],
        output_ids=[100, 101, 102, 103],  # 5 tokens after <think>
        vocab_size=248320,
    )
    logits = torch.zeros((1, 248320), dtype=torch.float32)
    out = proc(logits.clone(), [{"thinking_budget": 5, "__req__": req_q38}])
    assert out[0, 198].item() == 0.0
    assert torch.isneginf(out[0, 248069])

    # Next step after newline -> forces 248069 (NOT legacy 151668!)
    req_q38.output_ids.append(198)
    out2 = proc(logits.clone(), [{"thinking_budget": 5, "__req__": req_q38}])
    assert out2[0, 248069].item() == 0.0
    assert torch.isneginf(out2[0, 151668])

    # Explicit Qwen38 processor matches identically
    out3 = proc38(logits.clone(), [{"thinking_budget": 5, "__req__": req_q38}])
    assert torch.equal(out2, out3)

    # Legacy Qwen3 (151936 vocab, <think>=151667, </think>=151668) still works
    req_q3 = _make_req(
        origin_input_ids=[10, 151667, 198],
        output_ids=[100, 101, 198],
        vocab_size=151936,
    )
    logits_q3 = torch.zeros((1, 151936), dtype=torch.float32)
    out_q3 = proc(logits_q3.clone(), [{"thinking_budget": 3, "__req__": req_q3}])
    assert out_q3[0, 151668].item() == 0.0
    assert torch.isneginf(out_q3[0, 198])

    # Tokenizer-resolved attributes on Req override defaults cleanly
    req_custom = _make_req(
        origin_input_ids=[5, 42, 7],
        output_ids=[11, 12, 7],
        vocab_size=500,
        think_start_token_id=42,
        think_end_token_id=43,
        newline_token_id=7,
    )
    logits_c = torch.zeros((1, 500), dtype=torch.float32)
    out_c = proc(logits_c.clone(), [{"thinking_budget": 3, "__req__": req_custom}])
    assert out_c[0, 43].item() == 0.0
    assert torch.isneginf(out_c[0, 7])


def test_apply_custom_logit_processor_speculative_multirow_and_no_double_close():
    # bs=2, W=5 speculative verify rows -> logits shape [10, V]
    # Req 0: in <think>, 2 tokens after <think>, budget=3 -> row 0 untouched, row 1 forces \n,
    #        row 2 forces </think> (248069), rows 3 & 4 UNTOUCHED (no duplicate </think>!)
    # Req 1: NOT in <think> (already closed) -> rows 5..9 completely untouched!
    V = 248320
    req0 = _make_req(
        origin_input_ids=[1, 248068, 198],
        output_ids=[500],  # 2 tokens after <think>
        vocab_size=V,
        think_start_token_id=248068,
        think_end_token_id=248069,
        newline_token_id=198,
    )
    req1 = _make_req(
        origin_input_ids=[1, 248068, 271, 248069, 271],
        output_ids=[600, 601],
        vocab_size=V,
        think_start_token_id=248068,
        think_end_token_id=248069,
        newline_token_id=198,
    )
    proc = Qwen3ThinkingBudgetLogitProcessor()
    p0 = {"thinking_budget": 3, "__req__": req0}
    p1 = {"thinking_budget": 3, "__req__": req1}

    class FakeSamplingInfo:
        def __init__(self):
            self.has_custom_logit_processor = True
            self.custom_params = [p0, p1]
            self.custom_logit_processor = {0: (proc, torch.tensor([True, True]))}

        def __len__(self):
            return 2

    logits = torch.ones((10, V), dtype=torch.float32) * 1.25
    orig = logits.clone()
    apply_custom_logit_processor(logits, FakeSamplingInfo(), num_tokens_in_batch=5)

    # Req 0 row 0 (cur_n=2 < 3): untouched
    assert torch.equal(logits[0], orig[0])
    # Req 0 row 1 (cur_n=3 >= 3, last!=nl): forces 198
    assert logits[1, 198].item() == 0.0 and torch.isneginf(logits[1, 248069])
    # Req 0 row 2 (last==nl): forces 248069
    assert logits[2, 248069].item() == 0.0 and torch.isneginf(logits[2, 198])
    # Req 0 rows 3, 4 (already closed!): bit-identical!
    assert torch.equal(logits[3], orig[3])
    assert torch.equal(logits[4], orig[4])
    # Req 1 rows 5..9 (not in <think>): bit-identical!
    assert torch.equal(logits[5:10], orig[5:10])


def test_eagle_sample_connects_custom_logit_processor(monkeypatch):
    """Verify real SGLang bug fix: eagle_utils.eagle_sample invokes custom_logit_processor."""
    from sglang.srt.speculative import eagle_utils

    # Force CPU greedy verify path in eagle_sample without needing CUDA
    monkeypatch.setattr(eagle_utils, "_is_cpu", True)
    monkeypatch.setattr(eagle_utils, "_is_hip", False)

    def _fake_verify_tree_greedy(
        *,
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        target_predict,
        topk,
    ):
        bs, W = target_predict.shape
        for b in range(bs):
            accept = 0
            for j in range(W):
                row = b * W + j
                pred = int(target_predict[b, j].item())
                predicts[row] = pred
                accept_index[b, j] = row
                if j + 1 < W and pred == int(candidates[b, j + 1].item()):
                    accept += 1
                else:
                    break
            accept_token_num[b] = accept
        return predicts, accept_index, accept_token_num

    monkeypatch.setattr(eagle_utils, "verify_tree_greedy_func", _fake_verify_tree_greedy)

    V = 248320
    req = _make_req(
        origin_input_ids=[1, 248068, 198],
        output_ids=[50, 51, 198],  # 4 tokens after <think>, last is \n
        vocab_size=V,
        think_start_token_id=248068,
        think_end_token_id=248069,
        newline_token_id=198,
    )
    proc = Qwen3ThinkingBudgetLogitProcessor()
    p0 = {"thinking_budget": 4, "__req__": req}

    class FakeSamplingInfo:
        has_custom_logit_processor = True
        acc_additive_penalties = None
        acc_scaling_penalties = None
        logit_bias = None
        is_all_greedy = True
        custom_params = [p0]
        custom_logit_processor = {0: (proc, torch.tensor([True]))}

        def __len__(self):
            return 1

    # Draft proposes token 999 at all positions; raw logits strongly favor 999
    W = 4
    logits = torch.full((W, V), -5.0, dtype=torch.float32)
    logits[:, 999] = 10.0

    batch = SimpleNamespace(
        device="cpu",
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        seq_lens=torch.tensor([7], dtype=torch.int32),
        sampling_info=FakeSamplingInfo(),
    )
    verify_input = SimpleNamespace(
        draft_token_num=W,
        draft_token=torch.tensor([198, 999, 999, 999], dtype=torch.int32),
        max_tree_depth=W,
        tree_topk=1,
        retrieve_index=torch.arange(W, dtype=torch.int64).unsqueeze(0),
        retrieve_next_token=torch.tensor([[1, 2, 3, -1]], dtype=torch.int64),
        retrieve_next_sibling=torch.full((1, W), -1, dtype=torch.int64),
        vt_lens=None,
    )
    logits_output = SimpleNamespace(next_token_logits=logits)

    predict, accept_lens, accept_index = eagle_utils.eagle_sample(
        verify_input, batch, logits_output
    )
    # Row 0 MUST have forced </think> (248069), overriding 999!
    assert int(predict[0].item()) == 248069
    assert int(accept_lens[0].item()) == 1
    # Rows 1..3 remained untouched (999 still has logit 10.0, no duplicate </think>)
    assert int(torch.argmax(logits[1]).item()) == 999


# ---------------------------------------------------------------------------
# 2. ThinkGuard-CUSUM + DRY-Spec: Bit-Identity, Boundaries, Loops
# ---------------------------------------------------------------------------


def test_dry_reset_on_think_end_protects_answer_code_while_catching_post_think_loops():
    """DRY all-scope resets history on </think> so planned code isn't penalized,
    while still catching long-range verbatim scene loops after </think>."""
    from sglang.srt.speculative.think_guard import (
        DRY_MODE_ALL,
        ThinkGuardCPUController,
        ThinkGuardConfig,
    )

    cfg = ThinkGuardConfig(
        enabled=True,
        dry_mode=DRY_MODE_ALL,
        dry_window=4096,
        dry_allowed_length=12,
        dry_min_occurrences=2,
        dry_long_bypass=24,
        dry_seed_prompt=False,
        dry_reset_on_think_end=True,
    )
    ctrl = ThinkGuardCPUController(cfg)
    st = ctrl.init_from_prompt([1, cfg.think_start_id], [])

    # Model drafts a 30-token code block twice inside <think>
    code_blk = list(range(1000, 1030))
    for t in code_blk + [777] + code_blk:
        ctrl.observe_committed_token(st, t, 0.5)
    assert len(st.history) > 50

    # Emit </think>: DRY ring MUST reset
    ctrl.observe_committed_token(st, cfg.think_end_id, 0.5)
    assert st.in_think is False
    assert st.history == []

    # Now emit the exact same 30-token code block in the final answer: ZERO DRY penalty!
    for idx, t in enumerate(code_blk):
        pen = ctrl.compute_dry_penalties(st.history)
        assert pen == {}, f"Unexpected DRY penalty on final answer token {idx}: {pen}"
        ctrl.observe_committed_token(st, t, 0.5)

    # Also test mid-verify-block transition across </think>
    st2 = ctrl.init_from_prompt([1, cfg.think_start_id], [])
    for t in code_blk + [777] + code_blk:
        ctrl.observe_committed_token(st2, t, 0.5)
    cands = [code_blk[-1], cfg.think_end_id] + code_blk[:14]
    logits = torch.zeros((len(cands), 2000), dtype=torch.float32)
    ctrl.apply_verify_block_cpu(logits, st2, cands)
    # Every post-</think> row must remain bit-exact zero (no false DRY penalty)
    assert torch.all(logits[1:] == 0.0)

    # Finally, verify a post-</think> 6K-novel-style scene loop (>=24 tokens, distance 1200) IS caught!
    st3 = ctrl.init_from_prompt([1, cfg.think_start_id, cfg.think_end_id], [])
    scene = list(range(5000, 5030))
    filler = [6000 + (i % 900) for i in range(1200)]
    for t in scene + filler + scene[:24]:
        ctrl.observe_committed_token(st3, t, 0.5)
    pen3 = ctrl.compute_dry_penalties(st3.history)
    assert 5024 in pen3 and pen3[5024] >= 100.0, f"Expected post-</think> scene loop penalty, got {pen3}"


def test_default_env_disabled_preserves_normal_tier_bit_exactness():
    cfg = think_guard_config_from_env({})
    assert cfg.enabled is False
    assert cfg.draft_mask_enabled is False

    # Even inside <think>, disabled config produces bit-identical logits
    ctrl = ThinkGuardCPUController(cfg)
    st = ctrl.init_from_prompt([10, 248068, 198], output_ids=[100] * 3000)
    st.in_confidence_region = True
    logits = torch.randn((4, 248320), dtype=torch.bfloat16)
    orig = logits.clone()
    ctrl.apply_verify_block_cpu(logits, st, [198, 13784, 100, 100])
    assert torch.equal(logits, orig)


def test_non_thinking_bit_exact_identity_even_when_thinkguard_enabled():
    """With SGLANG_THINK_GUARD=1 (default dry_scope=think_only), non-thinking prompts
    and post-</think> answer tokens MUST be 100% bit-identical (diff == 0.0)."""
    cfg = ThinkGuardConfig(
        enabled=True,
        min_think_tokens=4,
        cusum_h=0.5,
        max_think_budget=10,
        dry_mode=DRY_MODE_THINK_ONLY,
    )
    ctrl = ThinkGuardCPUController(cfg)

    # Qwen3.8 chat_template.jinja with enable_thinking=False ends in <think>\n\n</think>\n\n
    prompt_nothink = [9419, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271]
    st = ctrl.init_from_prompt(prompt_nothink)
    assert not st.in_think
    assert st.think_tokens == 0

    # Feed 30 tokens including repeated loop phrase & reflection tokens & newlines
    loop = [5001, 5002, 5003, 5004, 13784, 198]
    for tok in loop * 5:
        ctrl.observe_committed_token(st, tok, entropy_nats=0.01)
    assert not st.in_think
    assert not st.in_confidence_region

    logits = torch.randn((6, 248320), dtype=torch.bfloat16)
    orig = logits.clone()
    ctrl.apply_verify_block_cpu(logits, st, [198, 5001, 5002, 5003, 5004, 13784])
    assert torch.equal(logits, orig)


def test_think_boundary_transitions_mid_verify_block():
    """Test exact <think> -> </think> transition INSIDE a single speculative verify block."""
    cfg = ThinkGuardConfig(
        enabled=True,
        min_think_tokens=10,
        cusum_h=1.5,
        mu_ref=0.45,
        drift_k=0.05,
        max_think_budget=2048,
        reflection_bias=-8.0,
        end_think_boost=3.5,
        dry_mode=DRY_MODE_THINK_ONLY,
    )
    ctrl = ThinkGuardCPUController(cfg)

    # Prompt ends with <think>\n (Qwen3.8 enable_thinking=True template)
    st = ctrl.init_from_prompt([9419, 248045, 74455, 198, 248068, 198])
    assert st.in_think is True
    assert st.think_tokens == 1
    assert st.last_tok == 198

    # Phase 1: High-entropy exploration -> MUST NOT enter confidence region
    for i in range(15):
        ctrl.observe_committed_token(st, 1000 + i, entropy_nats=1.2)
    assert not st.in_confidence_region

    # Phase 2: Low-entropy convergence -> crosses cusum_h=1.5
    for i in range(6):
        ctrl.observe_committed_token(st, 2000 + i, entropy_nats=0.05)
    assert st.in_confidence_region is True

    # Now verify block crosses </think> mid-block:
    # candidates = [prev_bonus=2005, 198 (\n), 248069 (</think>), 3001, 3002]
    # Row 0 (after 2005, in_think): Wait biased -8.0, </think> NOT boosted (last!=nl)
    # Row 1 (after 198, in_think): Wait biased -8.0 AND </think> boosted +3.5
    # Row 2 (after 248069, OUT of think!): 100% BIT-IDENTICAL!
    # Row 3, 4 (answer tokens, OUT of think!): 100% BIT-IDENTICAL!
    V = 248320
    logits = torch.zeros((5, V), dtype=torch.float32)
    orig = logits.clone()
    cands = [2005, 198, 248069, 3001, 3002]
    ctrl.apply_verify_block_cpu(logits, st, cands)

    assert logits[0, 13784].item() == pytest.approx(-8.0)
    assert logits[0, 248069].item() == pytest.approx(0.0)

    assert logits[1, 13784].item() == pytest.approx(-8.0)
    assert logits[1, 248069].item() == pytest.approx(3.5)

    assert torch.equal(logits[2], orig[2])
    assert torch.equal(logits[3], orig[3])
    assert torch.equal(logits[4], orig[4])

    # Also check paragraph-break token 271 ("\n\n") boosts </think> cleanly
    logits_dnl = torch.zeros((2, V), dtype=torch.float32)
    ctrl.apply_verify_block_cpu(logits_dnl, st, [2005, 271])
    assert logits_dnl[0, 248069].item() == pytest.approx(0.0)
    assert logits_dnl[1, 248069].item() == pytest.approx(3.5)

    # Commit 248069 -> state cleanly exits <think>
    ctrl.observe_committed_token(st, 198, 0.05)
    ctrl.observe_committed_token(st, 248069, 0.05)
    assert st.in_think is False
    assert st.in_confidence_region is False


def test_thinkguard_hard_budget_mid_block_no_double_close():
    cfg = ThinkGuardConfig(enabled=True, max_think_budget=5, dry_mode=DRY_MODE_OFF)
    ctrl = ThinkGuardCPUController(cfg)
    st = ctrl.init_from_prompt([1, 248068])
    for i in range(4):
        ctrl.observe_committed_token(st, 3000 + i, 0.9)
    assert st.think_tokens == 4

    # Verify block: candidates = [3003, 3004, 198, 248069, 4000]
    # Row 0: think_tokens=4 < 5 -> untouched
    # Row 1: after 3004, think_tokens=5 >= 5, last!=nl -> forces 198
    # Row 2: after 198, think_tokens=6 >= 5, last==nl -> forces 248069
    # Row 3: after 248069, in_think=False -> untouched!
    # Row 4: after 4000, in_think=False -> untouched!
    logits = torch.zeros((5, 248320), dtype=torch.float32)
    orig = logits.clone()
    ctrl.apply_verify_block_cpu(logits, st, [3003, 3004, 198, 248069, 4000])
    assert torch.equal(logits[0], orig[0])
    assert logits[1, 198].item() == pytest.approx(HARD_FORCE_LOGIT)
    assert logits[2, 248069].item() == pytest.approx(HARD_FORCE_LOGIT)
    assert torch.equal(logits[3], orig[3])
    assert torch.equal(logits[4], orig[4])


def test_dry_spec_breaks_j148_japanese_loops_and_protects_code_edit():
    cfg = ThinkGuardConfig(
        enabled=True,
        dry_mode=DRY_MODE_ALL,
        dry_allowed_length=3,
        dry_min_occurrences=1,
        dry_break_newline=True,
        dry_multiplier=0.8,
        dry_base=1.75,
    )
    ctrl = ThinkGuardCPUController(cfg)

    # 1. Japanese periodic loop (e.g. 「……」「……あの、……」 or その週、もう一度、通った。)
    phrase = [8001, 8002, 8003, 8004, 8005]
    st_loop = ThinkGuardReqState(in_think=False, last_tok=8004, history=phrase * 3 + phrase[:4])
    logits = torch.zeros((1, 20000), dtype=torch.float32)
    ctrl.apply_verify_block_cpu(logits, st_loop, [8004])
    assert logits[0, 8005].item() < -100.0
    assert logits[0, 9000].item() == 0.0

    # 2. Mid-verify-block speculative loop detection (row 2 repeats inside same verify block)
    base_hist = [8001, 8002, 8003, 8004, 8005, 8001]
    st_mid = ThinkGuardReqState(in_think=False, last_tok=8001, history=list(base_hist))
    logits_mid = torch.zeros((4, 20000), dtype=torch.float32)
    # candidates = [8001, 8002, 8003, 8004]:
    # row 0 ends with [8001] (mlen=1 < 3) -> 0
    # row 1 ends with [8001, 8002] (mlen=2 < 3) -> 0
    # row 2 ends with [8001, 8002, 8003] (mlen=3 >= 3) -> penalizes 8004!
    # row 3 ends with [8001, 8002, 8003, 8004] (mlen=4 >= 3) -> penalizes 8005!
    ctrl.apply_verify_block_cpu(logits_mid, st_mid, [8001, 8002, 8003, 8004])
    assert logits_mid[0, 8002].item() == 0.0
    assert logits_mid[1, 8003].item() == 0.0
    assert logits_mid[2, 8004].item() == pytest.approx(-0.8)
    assert logits_mid[3, 8005].item() == pytest.approx(-0.8 * 1.75)

    # 3. code-edit-02 structured Python dict list: newline breaker protects line starts when enabled
    line1 = [198, 7001, 7002, 7003, 7004, 7005]
    line2 = [198, 7001, 7002]
    st_code = ThinkGuardReqState(in_think=False, last_tok=7002, history=line1 + line2)
    logits_code = torch.zeros((1, 20000), dtype=torch.float32)
    ctrl.apply_verify_block_cpu(logits_code, st_code, [7002])
    assert logits_code[0, 7003].item() == 0.0


def test_dry_spec_defaults_protect_math_and_break_ja_paragraph_loops():
    # Default config: calibrated Qwen3.8 defaults (dry_allowed_length=10,
    # dry_min_occurrences=2, dry_break_newline=False, draft_mask_enabled=False).
    env_cfg = think_guard_config_from_env({"SGLANG_THINK_GUARD": "1"})
    assert env_cfg.mu_ref == pytest.approx(0.33)
    assert env_cfg.cusum_h == pytest.approx(3.0)
    assert env_cfg.max_think_budget == 1280
    assert env_cfg.dry_allowed_length == 10
    assert env_cfg.dry_min_occurrences == 2
    assert env_cfg.dry_break_newline is False
    assert env_cfg.draft_mask_enabled is False

    cfg = ThinkGuardConfig(enabled=True, dry_mode=DRY_MODE_ALL)
    ctrl = ThinkGuardCPUController(cfg)

    # 1. Single repeat of a 10-token arithmetic equation ("34 - 23 = 11") -> ZERO penalty!
    eq = [301, 302, 303, 304, 305, 306, 307, 308, 309, 310]
    filler = [901, 902, 903, 904]
    st_math = ThinkGuardReqState(in_think=True, last_tok=309, history=eq + filler + eq[:9])
    logits_m = torch.zeros((1, 248320), dtype=torch.float32)
    ctrl.apply_verify_block_cpu(logits_m, st_math, [309])
    assert logits_m[0, 310].item() == 0.0

    # 2. Periodic Japanese newline-delimited loop ("\n\n俺は、滑る。" x 4) -> SHATTERED!
    ja_para = [271, 8101, 8102, 8103, 8104, 8105, 8106]  # 7 tokens including \n\n (271)
    st_ja = ThinkGuardReqState(
        in_think=False, last_tok=8105, history=ja_para * 3 + ja_para[:6]
    )
    logits_ja = torch.zeros((1, 248320), dtype=torch.float32)
    ctrl.apply_verify_block_cpu(logits_ja, st_ja, [8105])
    assert logits_ja[0, 8106].item() < -5.0
    assert logits_ja[0, 9000].item() == 0.0

    # 3. </think> (248069) is NEVER penalized by DRY even if repeated in history
    end_loop = [8201, 8202, 8203, 8204, 8205, 8206, 8207, 8208, 248069]
    st_end = ThinkGuardReqState(
        in_think=True, last_tok=8208, history=end_loop * 3 + end_loop[:8]
    )
    logits_e = torch.zeros((1, 248320), dtype=torch.float32)
    ctrl.apply_verify_block_cpu(logits_e, st_end, [8208])
    assert logits_e[0, 248069].item() == 0.0


def test_shannon_entropy_nan_safe_with_neg_inf():
    # Uniform over 4 valid tokens with remaining entries -inf -> ln(4) ~= 1.38629
    logits = torch.full((2, 16), float("-inf"), dtype=torch.float32)
    logits[0, :4] = 0.0
    logits[1, 0] = 25.0
    logits[1, 1:4] = 0.0
    h = ThinkGuardCPUController.shannon_entropy_from_logits(logits)
    assert torch.isfinite(h).all()
    assert h[0].item() == pytest.approx(1.386294, abs=1e-4)
    assert h[1].item() < 1e-4


def test_per_request_opt_in_and_opt_out():
    base_off = ThinkGuardConfig(enabled=False, cusum_h=4.5, dry_mode=DRY_MODE_THINK_ONLY)
    assert parse_req_think_guard_config(base_off, None).enabled is False
    assert parse_req_think_guard_config(base_off, {"think_guard": True}).enabled is True
    ov = parse_req_think_guard_config(
        base_off,
        {"think_guard": {"enabled": True, "cusum_h": 3.0, "dry_scope": "all"}},
    )
    assert ov.enabled is True and ov.cusum_h == 3.0 and ov.dry_mode == DRY_MODE_ALL

    base_on = ThinkGuardConfig(enabled=True)
    assert parse_req_think_guard_config(base_on, {"think_guard": False}).enabled is False

    batch_off = SimpleNamespace(reqs=[_make_req([1, 2], custom_params=None)])
    batch_on = SimpleNamespace(reqs=[_make_req([1, 2], custom_params={"think_guard": True})])
    assert batch_requests_think_guard(batch_off) is False
    assert batch_requests_think_guard(batch_on) is True


# ---------------------------------------------------------------------------
# 3. ASC-Think: 5 KB/Layer Calibration, KL Trust Region, <think>-Masked Steering
# ---------------------------------------------------------------------------


def test_asc_think_vector_size_kl_and_bit_exact_non_think(tmp_path):
    H = 2560
    concise = torch.randn((32, H), dtype=torch.float32) + 0.5
    verbose = torch.randn((48, H), dtype=torch.float32) - 0.5
    vec, meta = compute_asc_steering_vector(concise, verbose, dtype=torch.bfloat16)
    assert vec.shape == (H,)
    assert vec.dtype == torch.bfloat16
    assert meta["nbytes"] == 5120  # Exact 5.0 KB/layer!

    # KL trust-region selection
    base_logits = torch.randn((8, 64))
    steered = {
        0.0: base_logits,
        0.25: base_logits + 0.05 * torch.randn_like(base_logits),
        0.50: base_logits + 0.10 * torch.randn_like(base_logits),
        2.00: base_logits + 3.00 * torch.randn_like(base_logits),
    }
    best_a, kl_map = compute_kl_trust_region_alpha(base_logits, steered, eps_kl=0.05)
    assert kl_map[0.0] == pytest.approx(0.0, abs=1e-6)
    assert kl_map[2.00] > 0.05
    assert 0.0 <= best_a < 2.00

    # Save / load round-trip via ASCThinkManager
    vec_file = tmp_path / "asc_vectors.pt"
    mgr = ASCThinkManager(
        device="cpu",
        req_pool_size=8,
        hidden_size=H,
        calib_out_path=str(vec_file),
    )
    # Simulate forward-only calibration on 2 requests (concise + verbose)
    req_c = _make_req([1, 248068, 10, 11, 248069, 99], custom_params={"asc_calib_group": "concise"})
    req_v = _make_req(
        [1, 248068, 20, 21, 22, 23, 248069, 99],
        custom_params={"asc_calib_group": "verbose", "asc_calib_save": True},
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_idle=lambda: False,
            is_extend=lambda: True,
            is_target_verify=lambda: False,
            is_decode=lambda: False,
        ),
        reqs=[req_c, req_v],
        extend_lens=[6, 8],
    )
    h_fake = torch.zeros((14, H), dtype=torch.bfloat16)
    h_fake[2:4] = 2.0   # concise <think> tokens
    h_fake[8:12] = -1.0  # verbose <think> tokens
    h_fake[5] = 999.0    # answer token outside <think> MUST be ignored!
    h_fake[13] = -999.0  # answer token outside <think> MUST be ignored!
    with mgr.extend_calib_context(batch):
        mgr.maybe_steer_or_calib(27, h_fake, batch)

    assert vec_file.exists()
    loaded = torch.load(str(vec_file), map_location="cpu", weights_only=False)
    assert 27 in loaded["layers"]
    assert loaded["layers"][27].numel() * loaded["layers"][27].element_size() == 5120
    # mean(concise=2.0) - mean(verbose=-1.0) == +3.0 (uncontaminated by +/-999 outside <think>!)
    assert torch.allclose(loaded["layers"][27].float(), torch.full((H,), 3.0), atol=1e-2)

    # Test <think>-masked injection with mid-block </think> boundary & non-thinking req
    pool_in_think = torch.tensor([1, 0, 0, 0], dtype=torch.int32)
    pool_alpha = torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float32)
    req_pool_indices = torch.tensor([0, 1], dtype=torch.int32)
    # bs=2, W=4 -> 8 rows
    # Req 0 (in_think=1): [t0, t1, 248069, ans0] -> rows 0, 1 steered; rows 2, 3 BIT-IDENTICAL!
    # Req 1 (in_think=0): [a0, a1, a2, a3] -> rows 4..7 BIT-IDENTICAL!
    input_ids = torch.tensor([100, 101, 248069, 300, 400, 401, 402, 403], dtype=torch.int32)
    h_in = torch.randn((8, H), dtype=torch.bfloat16)
    h_orig = h_in.clone()
    v_test = torch.ones((H,), dtype=torch.bfloat16) * 2.0
    apply_asc_steering_cpu(
        h_in, v_test, input_ids, req_pool_indices, pool_in_think, pool_alpha
    )
    # Rows 0, 1 shifted by +0.5 * 2.0 = +1.0
    assert torch.allclose(h_in[0].float(), h_orig[0].float() + 1.0, atol=2e-2)
    assert torch.allclose(h_in[1].float(), h_orig[1].float() + 1.0, atol=2e-2)
    # Rows 2, 3 (post-</think>) and 4..7 (non-thinking) are 100% BIT-IDENTICAL!
    assert torch.equal(h_in[2:8], h_orig[2:8])


def test_build_think_token_mask_1d():
    ids = [10, 248068, 100, 101, 248069, 200, 201]
    assert build_think_token_mask_1d(ids) == [False, False, True, True, False, False, False]
    # Already open from cached prefix
    assert build_think_token_mask_1d([100, 248069, 200], initial_in_think=True) == [True, False, False]


# ---------------------------------------------------------------------------
# 4. serve-fast.sh wa --print Verification
# ---------------------------------------------------------------------------


def test_serve_fast_wa_print_defaults_and_opt_in():
    script = str(REPO_ROOT / "serve-fast.sh")
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_THINK_GUARD")}
    base_env["TARGET_MODEL"] = "/tmp/dummy-model"

    # Strict normal tier: SGLANG_THINK_GUARD defaults to "0"
    res_norm = subprocess.run(
        ["bash", script, "wa", "--print"],
        env={**base_env, "FLASH_NEXT_EDITION": "normal"},
        capture_output=True,
        text=True,
        check=True,
    )
    cfg_norm = json.loads(res_norm.stdout)
    assert cfg_norm["env"]["FLASH_NEXT_EDITION"] == "normal"
    assert cfg_norm["env"]["SGLANG_THINK_GUARD"] == "0"

    # hyperpro tier: SGLANG_THINK_GUARD defaults to "0"
    res_hp = subprocess.run(
        ["bash", script, "wa", "--print"],
        env={**base_env, "FLASH_NEXT_EDITION": "hyperpro"},
        capture_output=True,
        text=True,
        check=True,
    )
    cfg_hp = json.loads(res_hp.stdout)
    assert cfg_hp["env"]["FLASH_NEXT_EDITION"] == "hyperpro"
    assert cfg_hp["env"]["SGLANG_THINK_GUARD"] == "0"

    # Explicit opt-in propagates cleanly
    res_on = subprocess.run(
        ["bash", script, "wa", "--print"],
        env={**base_env, "FLASH_NEXT_EDITION": "normal", "SGLANG_THINK_GUARD": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    cfg_on = json.loads(res_on.stdout)
    assert cfg_on["env"]["SGLANG_THINK_GUARD"] == "1"


# ---------------------------------------------------------------------------
# 5. GPU Kernel Parity & SM120 Microbenchmark (Runs on GPU; skipped on CPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_gpu_triton_thinkguard_and_asc_parity_and_latency(tmp_path):
    from sglang.srt.speculative.think_guard import ThinkGuardGPUEngine

    device = torch.device("cuda:0")
    V = 248320
    H = 2560

    cfg = ThinkGuardConfig(
        enabled=True,
        min_think_tokens=4,
        cusum_h=1.0,
        mu_ref=0.45,
        drift_k=0.05,
        max_think_budget=2048,
        reflection_bias=-8.0,
        end_think_boost=3.5,
        dry_mode=DRY_MODE_THINK_ONLY,
        draft_mask_enabled=True,
    )
    hot_map = torch.arange(32768, dtype=torch.int32, device=device)
    eng = ThinkGuardGPUEngine(
        device=device,
        vocab_size=V,
        req_pool_size=16,
        max_slots=8,
        cfg=cfg,
        hot_token_id=hot_map,
    )

    # Seed 2 concurrent requests:
    #   req 0 (pidx=0): thinking open (<think>\n)
    #   req 1 (pidx=1): non-thinking (<think>\n\n</think>\n\n)
    req_think = _make_req([1, 248068, 198], req_pool_idx=0, rid="r0")
    req_nothink = _make_req([1, 248068, 271, 248069, 271], req_pool_idx=1, rid="r1")
    prefill_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        reqs=[req_think, req_nothink],
        chunked_req=None,
    )
    eng.seed_prefill(prefill_batch, torch.tensor([1000, 2000], dtype=torch.int32, device=device))
    torch.cuda.synchronize()
    assert int(eng.pool_in_think[0].item()) == 1
    assert int(eng.pool_in_think[1].item()) == 0

    # 1. Verify GPU split-V Shannon entropy matches CPU oracle (including -inf)
    W = 6
    bs = 2
    logits = torch.randn((bs * W, V), dtype=torch.bfloat16, device=device) * 0.5
    # Make req 0 accepted rows sharp (low entropy -> triggers CUSUM after 4 tokens)
    logits[0:W, :] = -10.0
    logits[0:W, 5000] = 15.0  # H ~= 0.0
    logits[0, 100:200] = float("-inf")  # test -inf NaN-safety!

    decode_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int32, device=device),
    )
    predict = torch.tensor(
        [5001, 5002, 5003, 5004, 5005, 5006, 6001, 6002, 6003, 6004, 6005, 6006],
        dtype=torch.int32,
        device=device,
    )
    accept_index = torch.arange(bs * W, dtype=torch.int32, device=device).reshape(bs, W)
    accept_lens = torch.tensor([4, 4], dtype=torch.int32, device=device)
    eng.observe_verify_gpu(logits, decode_batch, predict, accept_index, accept_lens)
    torch.cuda.synchronize()
    # 3 tokens >= min_think=4 accumulate ~3 * (0.45 - 0.0 - 0.05) = 1.20 >= cusum_h=1.0
    assert eng.slot_cusum_s[0].item() == pytest.approx(1.2, abs=5e-3)
    assert int(eng.pool_in_conf[0].item()) == 1
    assert int(eng.pool_in_conf[1].item()) == 0

    # 2. Verify apply_verify_bias:
    #   req 0 crosses </think> mid-block: [5004, 198, 248069, 7001, 7002, 7003]
    #     row 0: Wait biased -8.0, </think> untouched
    #     row 1: Wait biased -8.0, </think> boosted +3.5
    #     rows 2..5 (post-</think>): BIT-IDENTICAL!
    #   req 1 (non-thinking): ALL rows 6..11 BIT-IDENTICAL!
    logits2 = torch.randn((bs * W, V), dtype=torch.bfloat16, device=device)
    orig2 = logits2.clone()
    cands = torch.tensor(
        [[5004, 198, 248069, 7001, 7002, 7003], [6004, 198, 13784, 6001, 6002, 6003]],
        dtype=torch.int32,
        device=device,
    )
    vinput = SimpleNamespace(draft_token_num=W, draft_token=cands.reshape(-1))
    eng.apply_verify_bias(logits2, decode_batch, vinput)
    torch.cuda.synchronize()

    assert (logits2[0, 13784] - orig2[0, 13784]).float().item() == pytest.approx(-8.0, abs=0.1)
    assert (logits2[0, 248069] - orig2[0, 248069]).float().item() == pytest.approx(0.0, abs=1e-4)
    assert (logits2[1, 13784] - orig2[1, 13784]).float().item() == pytest.approx(-8.0, abs=0.1)
    assert (logits2[1, 248069] - orig2[1, 248069]).float().item() == pytest.approx(3.5, abs=0.1)
    assert torch.equal(logits2[2:6], orig2[2:6])
    assert torch.equal(logits2[6:12], orig2[6:12])

    # 3. Verify GPU DRY-Spec breaks newline-delimited periodic loop (dry_mode=ALL on req 2)
    #    AND leaves single math-equation repeat completely untouched!
    req_dry = _make_req(
        [1, 248068, 271, 248069, 271],
        output_ids=[271, 8001, 8002, 8003, 8004, 8005] * 4 + [271, 8001, 8002, 8003],
        custom_params={"think_guard": {"enabled": True, "dry_scope": "all"}},
        req_pool_idx=2,
        rid="r2",
    )
    eng.seed_prefill(
        SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            reqs=[req_dry],
            chunked_req=None,
        ),
        torch.tensor([8004], dtype=torch.int32, device=device),
    )
    logits_dry = torch.zeros((1, V), dtype=torch.bfloat16, device=device)
    eng.apply_verify_bias(
        logits_dry,
        SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            req_pool_indices=torch.tensor([2], dtype=torch.int32, device=device),
        ),
        SimpleNamespace(draft_token_num=1, draft_token=torch.tensor([8004], dtype=torch.int32, device=device)),
    )
    torch.cuda.synchronize()
    assert float(logits_dry[0, 8005].item()) < -100.0
    assert float(logits_dry[0, 9000].item()) == 0.0

    # Verify single 10-token math repeat gets 0.0 penalty on GPU under default dry_min_occurrences=2
    eq = [301, 302, 303, 304, 305, 306, 307, 308, 309, 310]
    req_math = _make_req(
        [1, 248068, 198],
        output_ids=eq + [901, 902, 903] + eq[:8],
        custom_params={"think_guard": {"enabled": True, "dry_scope": "think_only"}},
        req_pool_idx=3,
        rid="r3",
    )
    eng.seed_prefill(
        SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            reqs=[req_math],
            chunked_req=None,
        ),
        torch.tensor([309], dtype=torch.int32, device=device),
    )
    logits_math = torch.zeros((1, V), dtype=torch.bfloat16, device=device)
    eng.apply_verify_bias(
        logits_math,
        SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            req_pool_indices=torch.tensor([3], dtype=torch.int32, device=device),
        ),
        SimpleNamespace(draft_token_num=1, draft_token=torch.tensor([309], dtype=torch.int32, device=device)),
    )
    torch.cuda.synchronize()
    assert float(logits_math[0, 310].item()) == 0.0

    # 4. Verify GPU ASC-Think parity & non-thinking bit-exactness
    vec_path = tmp_path / "asc_gpu.pt"
    torch.save(
        {
            "version": 1,
            "hidden_size": H,
            "think_start_id": 248068,
            "think_end_id": 248069,
            "default_alpha": 0.5,
            "layers": {27: torch.ones((H,), dtype=torch.bfloat16) * 2.0},
        },
        str(vec_path),
    )
    asc = ASCThinkManager(
        device=device,
        req_pool_size=16,
        hidden_size=H,
        vec_path=str(vec_path),
        pool_in_think=eng.pool_in_think,
    )
    asc.pool_asc_alpha[0] = 0.5
    asc.pool_asc_alpha[1] = 0.5
    h_gpu = torch.randn((bs * W, H), dtype=torch.bfloat16, device=device)
    h_ref = h_gpu.clone()
    fb = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_idle=lambda: False,
            is_extend=lambda: False,
            is_target_verify=lambda: True,
            is_decode=lambda: False,
        ),
        input_ids=cands.reshape(-1),
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int32, device=device),
    )
    asc.maybe_steer_or_calib(27, h_gpu, fb)
    torch.cuda.synchronize()
    assert torch.allclose(h_gpu[0:2].float(), h_ref[0:2].float() + 1.0, atol=2e-2)
    assert torch.equal(h_gpu[2:12], h_ref[2:12])

    # 5. Latency microbenchmark (bs=1, W=6, acc=4, V=248320, H=2560)
    # Capture inside CUDA Graph to measure pure SM120 GPU kernel time (without
    # Python Triton dispatch bubbles), plus verify zero-launch non-think fast skip!
    b1_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        req_pool_indices=torch.tensor([0], dtype=torch.int32, device=device),
    )
    b1_cands = torch.tensor([5004, 5005, 5006, 5007, 5008, 5009], dtype=torch.int32, device=device)
    b1_vinput = SimpleNamespace(draft_token_num=W, draft_token=b1_cands)
    b1_logits = torch.randn((W, V), dtype=torch.bfloat16, device=device)
    b1_pred = b1_cands.clone()
    b1_acc_idx = torch.arange(W, dtype=torch.int32, device=device).unsqueeze(0)
    b1_acc_len = torch.tensor([4], dtype=torch.int32, device=device)
    # Put slot 0 in active CUSUM monitoring window (worst-case entropy pass active!)
    eng.slot_in_conf[0] = 0
    eng.slot_cusum_h[0] = 1e9  # keep active across benchmark iters
    eng.slot_think_toks[0] = 200
    for _ in range(20):
        eng.apply_verify_bias(b1_logits, b1_batch, b1_vinput)
        eng.observe_verify_gpu(b1_logits, b1_batch, b1_pred, b1_acc_idx, b1_acc_len)
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    iters = 200

    # Pure GPU execution time via CUDA Graph replay (20 steps per replay x 10 replays)
    g_active = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_active):
        for _ in range(20):
            eng.apply_verify_bias(b1_logits, b1_batch, b1_vinput)
            eng.observe_verify_gpu(b1_logits, b1_batch, b1_pred, b1_acc_idx, b1_acc_len)
    torch.cuda.synchronize()
    t0.record()
    for _ in range(10):
        g_active.replay()
    t1.record()
    torch.cuda.synchronize()
    us_active_gpu = (t0.elapsed_time(t1) * 1000.0) / 200.0

    # Pure GPU execution time for ASC-Think 3 layers inside CUDA Graph (matches target graph!)
    asc_b1_h = torch.randn((W, H), dtype=torch.bfloat16, device=device)
    asc_b1_fb = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_idle=lambda: False,
            is_extend=lambda: False,
            is_target_verify=lambda: True,
            is_decode=lambda: False,
        ),
        input_ids=b1_cands,
        req_pool_indices=torch.tensor([0], dtype=torch.int32, device=device),
    )
    for _ in range(20):
        asc.maybe_steer_or_calib(27, asc_b1_h, asc_b1_fb)
    torch.cuda.synchronize()
    g_asc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_asc):
        for _ in range(20):
            for _l in range(3):
                asc.maybe_steer_or_calib(27, asc_b1_h, asc_b1_fb)
    torch.cuda.synchronize()
    t0.record()
    for _ in range(10):
        g_asc.replay()
    t1.record()
    torch.cuda.synchronize()
    us_asc_3l_gpu = (t0.elapsed_time(t1) * 1000.0) / 200.0

    # Verify non-thinking-only batch takes 0.00 us (zero GPU launches via fast-skip!)
    eng_nt = ThinkGuardGPUEngine(
        device=device, vocab_size=V, req_pool_size=16, max_slots=8, cfg=cfg
    )
    eng_nt.seed_prefill(
        SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            reqs=[_make_req([1, 248068, 271, 248069, 271], req_pool_idx=1, rid="nt0")],
            chunked_req=None,
        ),
        torch.tensor([2000], dtype=torch.int32, device=device),
    )
    assert eng_nt.has_active_slots is False
    nt_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        req_pool_indices=torch.tensor([1], dtype=torch.int32, device=device),
    )
    torch.cuda.synchronize()
    t0.record()
    for _ in range(iters):
        eng_nt.apply_verify_bias(b1_logits, nt_batch, b1_vinput)
        eng_nt.observe_verify_gpu(b1_logits, nt_batch, b1_pred, b1_acc_idx, b1_acc_len)
    t1.record()
    torch.cuda.synchronize()
    us_nt_bias = (t0.elapsed_time(t1) * 1000.0) / iters

    print(
        f"[GPU microbench] ThinkGuard active-entropy GPU={us_active_gpu:.2f} us/step | "
        f"non-think bias fast-skip={us_nt_bias:.2f} us/step | ASC-Think(3L) GPU={us_asc_3l_gpu:.2f} us/step"
    )
    assert us_active_gpu < 25.0
    assert us_nt_bias < 5.0
    assert us_asc_3l_gpu < 15.0
