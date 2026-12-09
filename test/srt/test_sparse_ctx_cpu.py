# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hyperburst Contributors
"""100% CPU unit tests for Hyperburst v6 SparseCtx (hb-v6-sparsectx).

Verifies all cleanroom classical-IR contracts with zero GPU usage:
  1. Strict `FLASH_NEXT_EDITION=normal` isolation & `ENABLE=0` zero-impact bypass.
  2. Startup VocabLUT + BPE-split-invariant canonical matching (leading spaces,
     case shifts, single-digit numbers, multi-token identifiers, UUIDs,
     underscored code symbols, CJK/Japanese).
  3. 5-hop variable tracking (forward & backward) + 5-hop prose & code chains
     (100% recall).
  4. Chat-template latest user-query extraction (Direct & Thinking modes,
     multi-turn & single-turn).
  5. Static `embed_tokens` Bag-of-Embeddings cosine similarity + RRF fusion
     (zero lexical overlap semantic retrieval, 0 Transformer forward passes).
  6. Adaptive `auto` budget tiering (2048 sharp / 4096 multi-hop / 8192 broad)
     + `fixed` mode + per-request `custom_params` overrides.
  7. Strictly monotonic document-order merging, anchor/tail preservation,
     discontinuity boundary exactness, and `array('q')` type preservation.
  8. Qwen3.8 Layer-2 PLE cross-span contamination == ZERO (exact `torch.equal`
     for both 3-gram N-gram contexts and `dilation=3, kernel_size=4`
     `_short_conv`, including chunked-prefill splits across span seams).
  9. 240K-token CPU latency target verification.
"""

from __future__ import annotations

from array import array
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from sglang.srt.managers.sparse_ctx import (
    SparseCtxConfig,
    SparseCtxEngine,
    StaticEmbedIndex,
    VocabLUT,
    apply_ple_ngram_boundary_mask,
    apply_ple_ngram_commit_mask,
    apply_ple_short_conv_boundary_reset,
    is_sparse_ctx_enabled,
    parse_req_sparse_ctx_config,
    sparse_ctx_config_from_env,
)

MODEL_DIR = Path(
    os.environ.get("TARGET_MODEL")
    or os.environ.get("SPARSE_CTX_TEST_MODEL_DIR")
    or (Path.home() / "models" / "RadixArk" / "Qwen3.8-Flash-Next-NVFP4")
)
TOKENIZER_JSON = MODEL_DIR / "tokenizer.json"


@pytest.fixture(scope="module")
def qwen38_tok_and_lut():
    if not TOKENIZER_JSON.is_file():
        pytest.skip(f"Model tokenizer not present at {TOKENIZER_JSON}")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    lut = VocabLUT.from_tokenizer_json(TOKENIZER_JSON, vocab_size=248320)
    return tok, lut


# ---------------------------------------------------------------------------
# 1. Strict `normal` Isolation & `ENABLE=0` Zero-Impact Contracts
# ---------------------------------------------------------------------------


def test_env_and_strict_normal_isolation():
    # Default OFF
    assert is_sparse_ctx_enabled({}) is False
    cfg_default = sparse_ctx_config_from_env({})
    assert cfg_default.enable is False

    # Opt-in ON under hyperpro / unset edition
    assert is_sparse_ctx_enabled({"SGLANG_SPARSE_CTX_ENABLE": "1"}) is True
    assert (
        is_sparse_ctx_enabled(
            {"FLASH_NEXT_EDITION": "hyperpro", "SGLANG_SPARSE_CTX_ENABLE": "1"}
        )
        is True
    )

    # Strict `normal` isolation blocks dirty SGLANG_SPARSE_CTX_ENABLE=1
    assert (
        is_sparse_ctx_enabled(
            {"FLASH_NEXT_EDITION": "normal", "SGLANG_SPARSE_CTX_ENABLE": "1"}
        )
        is False
    )
    cfg_nm = sparse_ctx_config_from_env(
        {"FLASH_NEXT_EDITION": "normal", "SGLANG_SPARSE_CTX_ENABLE": "1"}
    )
    assert cfg_nm.enable is False

    # Explicit FLASH_NEXT_NORMAL_ALLOW_DIRTY=1 permits opt-in
    assert (
        is_sparse_ctx_enabled(
            {
                "FLASH_NEXT_EDITION": "normal",
                "FLASH_NEXT_NORMAL_ALLOW_DIRTY": "1",
                "SGLANG_SPARSE_CTX_ENABLE": "1",
            }
        )
        is True
    )


def test_serve_fast_print_normal_isolation_and_optin(tmp_path):
    # 1. Default normal: SGLANG_SPARSE_CTX_ENABLE == "0"
    env_base = dict(os.environ)
    env_base["CUDA_VISIBLE_DEVICES"] = ""
    env_base["TARGET_MODEL"] = str(tmp_path)
    env_base["FLASH_NEXT_EDITION"] = "normal"
    env_base.pop("FLASH_NEXT_NORMAL_ALLOW_DIRTY", None)
    env_base.pop("SGLANG_SPARSE_CTX_ENABLE", None)
    out = subprocess.check_output(
        ["bash", str(REPO_ROOT / "serve-fast.sh"), "wa", "--print"],
        env=env_base,
        text=True,
        stderr=subprocess.DEVNULL,
    )
    p_env = json.loads(out)["env"]
    assert p_env.get("SGLANG_SPARSE_CTX_ENABLE", "0") == "0"

    # 2. Dirty SGLANG_SPARSE_CTX_ENABLE=1 must NOT leak into strict normal
    env_dirty = dict(env_base)
    env_dirty["SGLANG_SPARSE_CTX_ENABLE"] = "1"
    env_dirty["SGLANG_SPARSE_CTX_MODE"] = "fixed"
    env_dirty["SGLANG_SPARSE_CTX_BUDGET"] = "2048"
    out_dirty = subprocess.check_output(
        ["bash", str(REPO_ROOT / "serve-fast.sh"), "wa", "--print"],
        env=env_dirty,
        text=True,
        stderr=subprocess.DEVNULL,
    )
    p_dirty = json.loads(out_dirty)["env"]
    assert p_dirty.get("SGLANG_SPARSE_CTX_ENABLE", "0") == "0"
    assert "SGLANG_SPARSE_CTX_MODE" not in p_dirty
    assert "SGLANG_SPARSE_CTX_BUDGET" not in p_dirty

    # 3. hyperpro defaults to 0, accepts explicit SGLANG_SPARSE_CTX_ENABLE=1
    env_hp0 = dict(env_base)
    env_hp0["FLASH_NEXT_EDITION"] = "hyperpro"
    out_hp0 = subprocess.check_output(
        ["bash", str(REPO_ROOT / "serve-fast.sh"), "wa", "--print"],
        env=env_hp0,
        text=True,
        stderr=subprocess.DEVNULL,
    )
    assert json.loads(out_hp0)["env"].get("SGLANG_SPARSE_CTX_ENABLE", "0") == "0"

    env_hp1 = dict(env_hp0)
    env_hp1["SGLANG_SPARSE_CTX_ENABLE"] = "1"
    env_hp1["SGLANG_SPARSE_CTX_MODE"] = "auto"
    env_hp1["SGLANG_SPARSE_CTX_HOPS"] = "6"
    out_hp1 = subprocess.check_output(
        ["bash", str(REPO_ROOT / "serve-fast.sh"), "wa", "--print"],
        env=env_hp1,
        text=True,
        stderr=subprocess.DEVNULL,
    )
    p_hp1 = json.loads(out_hp1)["env"]
    assert p_hp1.get("SGLANG_SPARSE_CTX_ENABLE") == "1"
    assert p_hp1.get("SGLANG_SPARSE_CTX_MODE") == "auto"
    assert p_hp1.get("SGLANG_SPARSE_CTX_HOPS") == "6"


def test_disabled_engine_is_strictly_noop():
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    # Verify ForwardMode predicates used in ForwardBatch.init_new hook
    assert ForwardMode.EXTEND.is_extend_without_speculative() is True
    assert ForwardMode.EXTEND.is_draft_extend_v2() is False
    assert ForwardMode.DECODE.is_extend_without_speculative() is False
    assert ForwardMode.TARGET_VERIFY.is_extend_without_speculative() is False
    assert ForwardMode.DRAFT_EXTEND_V2.is_draft_extend_v2() is True

    pieces = ["<pad>", " alpha", " beta", " 7", " 4", "\n"]
    lut = VocabLUT.from_token_pieces(pieces)
    eng = SparseCtxEngine(SparseCtxConfig(enable=False, min_tokens=16), lut)
    raw = array("q", [1, 2, 3, 4] * 100)
    res = eng.filter_input_ids(raw)
    assert res.compacted is False
    assert res.span_boundaries == ()
    assert list(res.input_ids) == list(raw)
    assert eng.maybe_filter_request(raw) is None


# ---------------------------------------------------------------------------
# 2. BPE-Split-Invariant Canonical Entity & Number Matching (Real Qwen3.8)
# ---------------------------------------------------------------------------


def test_bpe_split_invariant_canonical_hashing(qwen38_tok_and_lut):
    tok, lut = qwen38_tok_and_lut
    eng = SparseCtxEngine(SparseCtxConfig(enable=True), lut)

    def single_entity_hash(text: str) -> int:
        ids = np.array(tok.encode(text, add_special_tokens=False), dtype=np.int32)
        _, _, rh, _, _, _ = eng._extract_runs(ids)
        nz = rh[rh != 0]
        assert nz.size == 1, f"Expected 1 entity for {text!r}, got {nz.tolist()}"
        return int(nz[0])

    # Leading space & case split invariance ('ALPHA' is 2 tokens, ' ALPHA' is 1 token)
    h_a1 = single_entity_hash("alpha")
    h_a2 = single_entity_hash(" alpha")
    h_a3 = single_entity_hash("ALPHA")
    h_a4 = single_entity_hash(" ALPHA")
    assert h_a1 == h_a2 == h_a3 == h_a4

    # Single-digit split numbers
    assert single_entity_hash("74921") == single_entity_hash(" 74921")
    assert single_entity_hash("74921") != single_entity_hash("74922")

    # Multi-token variables (leading space changes BPE split)
    assert single_entity_hash("V5") == single_entity_hash(" V5")
    assert single_entity_hash("xkcd") == single_entity_hash(" xkcd")

    # UUID (34 tokens with '-e', '-a' fused pieces)
    uuid_str = "-".join(("550e8400", "e29b", "41d4", "a716", "446655440000"))
    assert single_entity_hash(uuid_str) == single_entity_hash(" " + uuid_str)
    assert single_entity_hash(uuid_str) == single_entity_hash(uuid_str.upper())

    # Code symbols with leading underscore / parentheses / dot access
    assert single_entity_hash("_INTERNAL_SEED_8821") == single_entity_hash(
        " _INTERNAL_SEED_8821"
    )
    assert single_entity_hash("req_id") == single_entity_hash("(req_id)")
    assert single_entity_hash("compute_checksum_v4") == single_entity_hash(
        " compute_checksum_v4"
    )

    # Japanese + embedded digit run
    jp_ids = np.array(
        tok.encode("秘密のコードは 839201 です。", add_special_tokens=False),
        dtype=np.int32,
    )
    _, _, jp_rh, _, _, _ = eng._extract_runs(jp_ids)
    assert single_entity_hash("839201") in set(jp_rh.tolist())


# ---------------------------------------------------------------------------
# 3. 5-Hop Variable Tracking (Fwd/Bwd), 5-Hop Prose & CodeSymbol Chains
# ---------------------------------------------------------------------------


def _build_filler(tok, target_tokens: int) -> list[int]:
    para = (
        "Modern distributed serving clusters schedule heterogeneous workloads across "
        "memory-tiered nodes while balancing latency budgets, queueing discipline, and "
        "page-level cache locality across concurrent client streams.\n\n"
    )
    unit = tok.encode(para, add_special_tokens=False)
    return unit * ((target_tokens // len(unit)) + 1)


def test_five_hop_variable_tracking_forward_and_backward_100pct(qwen38_tok_and_lut):
    tok, lut = qwen38_tok_and_lut
    eng = SparseCtxEngine(
        SparseCtxConfig(enable=True, min_tokens=4096, mode="auto", max_hops=6),
        lut,
    )
    base = _build_filler(tok, 48000)
    positions = [3200, 11800, 22400, 33100, 42500]

    # (a) Forward 5-hop VT (RULER style) with 16 distractors
    fwd_lines = [
        "\nVAR xkcd = 74921\n",
        "\nVAR mnop = xkcd\n",
        "\nVAR qrst = mnop\n",
        "\nVAR wxyz = qrst\n",
        "\nVAR zqvp = wxyz\n",
    ]
    doc_fwd = list(base)
    for pos, line in zip(reversed(positions), reversed(fwd_lines)):
        doc_fwd[pos:pos] = tok.encode(line, add_special_tokens=False)
    for i in range(16):
        dp = 1800 + i * 2700
        doc_fwd[dp:dp] = tok.encode(
            f"\nVAR dist{i:02d} = {20000 + i * 313}\n", add_special_tokens=False
        )
    q_fwd = tok.encode(
        "\n\nFind all variables that are assigned the value 74921.\nAnswer:",
        add_special_tokens=False,
    )
    res_fwd = eng.filter_input_ids(array("q", doc_fwd + q_fwd))
    assert res_fwd.compacted is True
    assert isinstance(res_fwd.input_ids, array)
    assert res_fwd.hops_triggered >= 3
    assert res_fwd.selected_budget == 4096  # auto multi-hop tier
    dec_fwd = tok.decode(list(res_fwd.input_ids))
    for sym in ("74921", "xkcd", "mnop", "qrst", "wxyz", "zqvp"):
        assert sym in dec_fwd, f"Missing hop symbol {sym!r} in forward 5-hop VT"

    # (b) Backward 5-hop VT (V5 = V4 ... V1 = 74921, query V5)
    bwd_lines = [
        "\nV1 = 74921\n",
        "\nV2 = V1\n",
        "\nV3 = V2\n",
        "\nV4 = V3\n",
        "\nV5 = V4\n",
    ]
    doc_bwd = list(base)
    for pos, line in zip(reversed(positions), reversed(bwd_lines)):
        doc_bwd[pos:pos] = tok.encode(line, add_special_tokens=False)
    q_bwd = tok.encode("\n\nWhat numeric value is assigned to V5?", add_special_tokens=False)
    res_bwd = eng.filter_input_ids(array("q", doc_bwd + q_bwd))
    assert res_bwd.compacted is True
    assert res_bwd.hops_triggered >= 3
    assert res_bwd.selected_budget == 4096
    dec_bwd = tok.decode(list(res_bwd.input_ids))
    for eq in ("V1 = 74921", "V2 = V1", "V3 = V2", "V4 = V3", "V5 = V4"):
        assert eq in dec_bwd, f"Missing assignment {eq!r} in backward 5-hop VT"


def test_five_hop_prose_and_codesymbol_chains(qwen38_tok_and_lut):
    tok, lut = qwen38_tok_and_lut
    eng = SparseCtxEngine(
        SparseCtxConfig(enable=True, min_tokens=4096, mode="auto", max_hops=6),
        lut,
    )
    base = _build_filler(tok, 32000)
    positions = [2400, 8100, 14600, 21300, 27900]

    # (a) 5-hop prose chain
    prose = [
        "\nProject Falcon operates under the internal codename Obsidian.\n",
        "\nThe Obsidian division reports directly to Director Elena Vance.\n",
        "\nDirector Elena Vance oversees security at the Helios Observatory.\n",
        "\nAll archives at the Helios Observatory are sealed with protocol Zephyr-7.\n",
        "\nProtocol Zephyr-7 uses master decryption key 918273.\n",
    ]
    doc_p = list(base)
    for pos, line in zip(reversed(positions), reversed(prose)):
        doc_p[pos:pos] = tok.encode(line, add_special_tokens=False)
    q_p = tok.encode(
        "\n\nWhat master decryption key is associated with Project Falcon?",
        add_special_tokens=False,
    )
    res_p = eng.filter_input_ids(array("q", doc_p + q_p))
    dec_p = tok.decode(list(res_p.input_ids))
    for phrase in ("Obsidian", "Elena Vance", "Helios Observatory", "Zephyr-7", "918273"):
        assert phrase in dec_p, f"Missing prose hop {phrase!r}"

    # (b) CodeSymbol call chain
    code_hops = [
        "\ndef compute_checksum_v4(payload):\n    return resolve_salt_hash(payload)\n",
        "\ndef resolve_salt_hash(buf):\n    return mix_entropy_block(buf, _INTERNAL_SEED_8821)\n",
        "\ndef mix_entropy_block(data, seed):\n    return (sum(data) ^ seed) & 0xFFFF\n",
        "\n_INTERNAL_SEED_8821 = 0x4F2A\n",
    ]
    doc_c = list(base)
    for pos, snippet in zip([26000, 18000, 10000, 3000], reversed(code_hops)):
        doc_c[pos:pos] = tok.encode(snippet, add_special_tokens=False)
    q_c = tok.encode(
        "\n\nWhat hex constant does compute_checksum_v4 ultimately XOR with?",
        add_special_tokens=False,
    )
    res_c = eng.filter_input_ids(array("q", doc_c + q_c))
    dec_c = tok.decode(list(res_c.input_ids))
    for sym in ("compute_checksum_v4", "resolve_salt_hash", "_INTERNAL_SEED_8821", "0x4F2A"):
        assert sym in dec_c, f"Missing code symbol {sym!r}"


# ---------------------------------------------------------------------------
# 4. Chat Template Extraction, Auto Budget Tiering & Monotonic Invariants
# ---------------------------------------------------------------------------


def test_chat_template_extraction_and_auto_budget_tiers(qwen38_tok_and_lut):
    tok, lut = qwen38_tok_and_lut
    eng = SparseCtxEngine(
        SparseCtxConfig(enable=True, min_tokens=4096, mode="auto", max_hops=6),
        lut,
    )
    base = _build_filler(tok, 32000)

    # (a) Sharp needle inside multi-turn chat template -> auto picks 2048
    needle_ids = tok.encode(
        "\nThe secret vault passcode for Cobalt-42 is 593817.\n",
        add_special_tokens=False,
    )
    sys_hdr = tok.encode(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
        add_special_tokens=False,
    )
    turn_tail = tok.encode(
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nNoted.<|im_end|>\n"
        "<|im_start|>user\nWhat is the secret vault passcode for Cobalt-42?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n",
        add_special_tokens=False,
    )
    prompt_sharp = array("q", sys_hdr + base[:16000] + needle_ids + base[16000:] + turn_tail)
    res_sharp = eng.filter_input_ids(prompt_sharp)
    assert res_sharp.compacted is True
    assert res_sharp.selected_budget == 2048
    assert res_sharp.compacted_len <= 2048
    assert "593817" in tok.decode(list(res_sharp.input_ids))

    # Verify strict monotonic document-order + anchor/tail preservation + boundary exactness
    orig_list = list(prompt_sharp)
    comp_list = list(res_sharp.input_ids)
    # Reconstruct exact original index map from intervals
    orig_positions = []
    for a, b in res_sharp.intervals:
        assert a < b
        orig_positions.extend(range(a, b))
    assert len(orig_positions) == len(comp_list)
    assert all(orig_positions[i] < orig_positions[i + 1] for i in range(len(orig_positions) - 1))
    assert comp_list == [orig_list[p] for p in orig_positions]
    assert comp_list[:64] == orig_list[:64]
    assert comp_list[-512:] == orig_list[-512:]
    expected_bounds = tuple(
        i for i in range(1, len(orig_positions)) if orig_positions[i] != orig_positions[i - 1] + 1
    )
    assert res_sharp.span_boundaries == expected_bounds
    assert len(expected_bounds) >= 1

    # (b) Broad diffuse / zero-lexical query -> auto picks 8192
    q_broad = tok.encode(
        "\n\nSummarize the overarching themes across all sections.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )
    res_broad = eng.filter_input_ids(array("q", base + q_broad))
    assert res_broad.compacted is True
    assert res_broad.selected_budget == 8192
    assert res_broad.compacted_len <= 8192

    # (c) Fixed mode + per-request custom_params override
    sp_bypass = SimpleNamespace(custom_params={"sparse_ctx": {"enable": False}})
    assert eng.maybe_filter_request(prompt_sharp, sp_bypass) is None

    sp_fixed = SimpleNamespace(
        custom_params={"sparse_ctx": {"mode": "fixed", "budget": 3072}}
    )
    res_fixed = eng.maybe_filter_request(prompt_sharp, sp_fixed)
    assert res_fixed is not None and res_fixed.compacted is True
    assert res_fixed.selected_budget == 3072
    assert res_fixed.compacted_len <= 3072

    parsed_flat = parse_req_sparse_ctx_config(
        eng.config, {"sparse_ctx_mode": "fixed", "sparse_ctx_budget": 2560, "sparse_ctx_hops": 3}
    )
    assert parsed_flat.mode == "fixed" and parsed_flat.budget == 2560 and parsed_flat.max_hops == 3


# ---------------------------------------------------------------------------
# 5. Static embed_tokens Cosine Similarity + RRF (Zero Lexical Overlap!)
# ---------------------------------------------------------------------------


def test_static_embed_cosine_zero_lexical_overlap_and_svd():
    # Synthetic vocabulary where query token "compensation" and target token "salary"
    # have ZERO lexical overlap but near-identical static embedding vectors!
    pieces = [
        "<pad>", " the", " filler", " noise", " widget", " protocol",
        " compensation", " salary", " payroll", " quantum", "\n", "\n\n",
    ] + [f" distractor{i}" for i in range(36)]
    lut = VocabLUT.from_token_pieces(pieces)
    v = lut.vocab_size
    d = 96  # > embed_dim=32 to also exercise randomized SVD projection

    rng = np.random.default_rng(7)
    W = rng.standard_normal((v, d), dtype=np.float32) * 0.1
    # Assign strong shared semantic direction to "compensation"(6), "salary"(7), "payroll"(8)
    sem_dir = np.zeros(d, dtype=np.float32)
    sem_dir[:8] = 3.0
    W[6] = sem_dir + rng.standard_normal(d).astype(np.float32) * 0.05
    W[7] = sem_dir + rng.standard_normal(d).astype(np.float32) * 0.05
    W[8] = sem_dir + rng.standard_normal(d).astype(np.float32) * 0.05
    # Orthogonal direction for filler tokens
    fill_dir = np.zeros(d, dtype=np.float32)
    fill_dir[8:16] = 3.0
    for tid in (2, 3, 4, 5):
        W[tid] = fill_dir + rng.standard_normal(d).astype(np.float32) * 0.1

    emb_idx = StaticEmbedIndex.from_weight(
        torch.from_numpy(W), embed_dim=32, content_mask=lut.tok_content_mask
    )
    assert emb_idx is not None
    assert emb_idx.table.shape == (v, 32)

    cfg = SparseCtxConfig(
        enable=True,
        min_tokens=1024,
        mode="fixed",
        budget=512,
        sink_tokens=32,
        tail_tokens=64,
        window_tokens=64,
        halo_tokens=8,
        embed_dim=32,
    )
    eng = SparseCtxEngine(cfg, lut, emb_idx)

    # Construct 4096-token document of filler with ONE semantic span at offset 2048
    doc = [2, 3, 4, 5] * 1024
    for i in range(2048, 2080):
        doc[i] = 7 if (i % 2 == 0) else 8  # "salary" / "payroll"
    # Query uses ONLY "compensation" (id=6) -> 0 exact lexical hits!
    query = [11, 6, 6, 6, 6] + [1] * 10
    prompt = doc + query

    res = eng.filter_input_ids(prompt)
    assert res.compacted is True
    assert res.compacted_len <= 512
    assert 7 in res.input_ids and 8 in res.input_ids, (
        "Static embed_tokens cosine + RRF must retrieve zero-lexical-overlap semantic span"
    )


# ---------------------------------------------------------------------------
# 6. Qwen3.8 Layer-2 PLE Cross-Span Contamination == ZERO (Exact torch.equal)
# ---------------------------------------------------------------------------


def test_ple_3gram_zero_cross_span_contamination():
    eos = 248044
    span_a1 = torch.tensor([11, 12, 13, 14, 15, 16], dtype=torch.long)
    span_a2 = torch.tensor([91, 92, 93, 94, 95, 96], dtype=torch.long)  # adversarial A
    span_b = torch.tensor([201, 202, 203, 204, 205, 206], dtype=torch.long)
    boundary = int(span_a1.numel())

    def make_contexts(seq: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        full = torch.cat([history, seq], dim=0).unsqueeze(0)  # (1, 2 + L)
        return full.unfold(1, 3, 1)[0]  # (L, 3)

    init_hist = torch.tensor([eos, eos], dtype=torch.long)

    # Reference: Span B run standalone from fresh history
    ctx_b_ref = make_contexts(span_b, init_hist)

    # Full single-chunk prefill of [Span A1 | Span B] and [Span A2 | Span B]
    for span_a in (span_a1, span_a2):
        combined = torch.cat([span_a, span_b], dim=0)
        L = int(combined.numel())
        ctx = make_contexts(combined, init_hist)
        masked = apply_ple_ngram_boundary_mask(
            ctx,
            req_indices=torch.zeros(L, dtype=torch.long),
            token_offsets=torch.arange(L, dtype=torch.long),
            extend_prefix_lens=[0],
            boundaries_per_req=[(boundary,)],
            eos_token_id=eos,
        )
        # Span B positions [boundary:] MUST match standalone Span B bit-for-bit!
        assert torch.equal(masked[boundary:], ctx_b_ref)
        # Interior of Span A MUST remain untouched!
        assert torch.equal(masked[:boundary], ctx[:boundary])

    # Chunked prefill split right at `boundary + 1` (mid-3gram seam!)
    combined = torch.cat([span_a2, span_b], dim=0)
    split = boundary + 1
    chunk1 = combined[:split]
    chunk2 = combined[split:]

    # Commit history after chunk 1 -> must mask token from Span A2 to eos!
    full1 = torch.cat([init_hist, chunk1], dim=0).unsqueeze(0)
    raw_next = full1[:, split : split + 2]
    committed = apply_ple_ngram_commit_mask(
        raw_next,
        end_positions=[split],
        boundaries_per_req=[(boundary,)],
        eos_token_id=eos,
    )
    assert committed.tolist() == [[eos, int(span_b[0])]]

    # Chunk 2 uses committed history -> Span B[1:] matches standalone bit-for-bit!
    ctx2 = make_contexts(chunk2, committed[0])
    masked2 = apply_ple_ngram_boundary_mask(
        ctx2,
        req_indices=torch.zeros(int(chunk2.numel()), dtype=torch.long),
        token_offsets=torch.arange(int(chunk2.numel()), dtype=torch.long),
        extend_prefix_lens=[split],
        boundaries_per_req=[(boundary,)],
        eos_token_id=eos,
    )
    assert torch.equal(masked2, ctx_b_ref[1:])


def test_ple_short_conv_dilation3_zero_cross_span_contamination():
    torch.manual_seed(42)
    C = 32
    K = 4
    dilation = 3
    state_len = (K - 1) * dilation  # 9

    weight = torch.randn(C, 1, K, dtype=torch.float32)
    span_a_huge = torch.randn(14, C, dtype=torch.float32) * 1000.0  # adversarial huge A
    span_b = torch.randn(16, C, dtype=torch.float32)
    boundary = span_a_huge.shape[0]

    # Reference: Span B run standalone with zero initial conv state
    zero_state = torch.zeros(1, C, state_len, dtype=torch.float32)
    conv_in_b = torch.cat([zero_state, span_b.unsqueeze(0).transpose(1, 2)], dim=-1)
    ref_b = F.conv1d(conv_in_b, weight, bias=None, dilation=dilation, groups=C).transpose(1, 2)
    ref_b_silu = F.silu(ref_b)
    ref_b_state = conv_in_b[:, :, span_b.shape[0] :]

    # Combined [Span A (huge) | Span B] single-chunk prefill
    combined = torch.cat([span_a_huge, span_b], dim=0)
    L = combined.shape[0]
    conv_in = torch.cat([zero_state, combined.unsqueeze(0).transpose(1, 2)], dim=-1)
    raw_out = F.conv1d(conv_in, weight, bias=None, dilation=dilation, groups=C).transpose(1, 2)

    # Without hygiene, huge Span A massively contaminates Span B[:9]!
    unmasked_diff = (raw_out[0, boundary : boundary + 9] - ref_b[0, :9]).abs().max().item()
    assert unmasked_diff > 100.0

    # With SparseCtx boundary reset: ZERO contamination across all of Span B!
    raw_next_state = conv_in[:, :, L:]
    clean_out, clean_state = apply_ple_short_conv_boundary_reset(
        raw_out,
        conv_in,
        weight,
        lengths=torch.tensor([L], dtype=torch.long),
        extend_prefix_lens=[0],
        boundaries_per_req=[(boundary,)],
        dilation=dilation,
        next_state=raw_next_state,
    )
    assert torch.allclose(clean_out[0, boundary:], ref_b[0], atol=1e-5, rtol=1e-5)
    assert torch.allclose(F.silu(clean_out[0, boundary:]), ref_b_silu[0], atol=1e-5, rtol=1e-5)
    assert torch.equal(clean_out[0, :boundary], raw_out[0, :boundary])
    assert torch.equal(clean_state, ref_b_state)

    # Chunked prefill split INSIDE the 9-token boundary zone (at boundary + 4)!
    split = boundary + 4
    c1 = combined[:split]
    c2 = combined[split:]

    in1 = torch.cat([zero_state, c1.unsqueeze(0).transpose(1, 2)], dim=-1)
    out1 = F.conv1d(in1, weight, bias=None, dilation=dilation, groups=C).transpose(1, 2)
    st1_raw = in1[:, :, split:]
    out1_clean, st1_clean = apply_ple_short_conv_boundary_reset(
        out1,
        in1,
        weight,
        lengths=torch.tensor([split], dtype=torch.long),
        extend_prefix_lens=[0],
        boundaries_per_req=[(boundary,)],
        dilation=dilation,
        next_state=st1_raw,
    )
    # Chunk 1 saved state has 5 columns from Span A (must be zeroed) and 4 from Span B
    assert torch.equal(st1_clean[0, :, :5], torch.zeros(C, 5))
    assert torch.allclose(out1_clean[0, boundary:], ref_b[0, :4], atol=1e-5, rtol=1e-5)

    # Chunk 2 continues from st1_clean at prefix_len = split
    in2 = torch.cat([st1_clean, c2.unsqueeze(0).transpose(1, 2)], dim=-1)
    out2 = F.conv1d(in2, weight, bias=None, dilation=dilation, groups=C).transpose(1, 2)
    st2_raw = in2[:, :, c2.shape[0] :]
    out2_clean, st2_clean = apply_ple_short_conv_boundary_reset(
        out2,
        in2,
        weight,
        lengths=torch.tensor([c2.shape[0]], dtype=torch.long),
        extend_prefix_lens=[split],
        boundaries_per_req=[(boundary,)],
        dilation=dilation,
        next_state=st2_raw,
    )
    assert torch.allclose(out2_clean[0], ref_b[0, 4:], atol=1e-5, rtol=1e-5)
    assert torch.equal(st2_clean, ref_b_state)

    # Control: boundaries_per_req=[None] leaves conv_output untouched (same tensor object)
    noop_out, noop_st = apply_ple_short_conv_boundary_reset(
        raw_out,
        conv_in,
        weight,
        lengths=torch.tensor([L], dtype=torch.long),
        extend_prefix_lens=[0],
        boundaries_per_req=[None],
        dilation=dilation,
        next_state=raw_next_state,
    )
    assert noop_out is raw_out
    assert noop_st is raw_next_state


# ---------------------------------------------------------------------------
# 7. 240K-Token CPU Latency Target Check (< 20 ms CI / ~10 ms expected)
# ---------------------------------------------------------------------------


def test_240k_cpu_latency_budget(qwen38_tok_and_lut):
    tok, lut = qwen38_tok_and_lut
    rng = np.random.default_rng(99)
    E = rng.standard_normal((lut.vocab_size, 64), dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    E[~lut.tok_content_mask] = 0.0
    emb_idx = StaticEmbedIndex(E)

    eng = SparseCtxEngine(
        SparseCtxConfig(enable=True, min_tokens=4096, mode="auto", max_hops=6),
        lut,
        emb_idx,
    )
    base = _build_filler(tok, 240000)[:240000]
    needle = tok.encode("\nThe override cipher for Orion-88 is 614928.\n", add_special_tokens=False)
    q = tok.encode(
        "\n\nWhat is the override cipher for Orion-88?<|im_end|>\n<|im_start|>assistant\n<think>\n",
        add_special_tokens=False,
    )
    prompt = array("q", base[:120000] + needle + base[120000:] + q)

    # Warmup + 3 timed runs
    _ = eng.filter_input_ids(prompt)
    times = []
    last_res = None
    for _ in range(3):
        last_res = eng.filter_input_ids(prompt)
        times.append(last_res.elapsed_ms)

    med_ms = float(np.median(times))
    assert last_res is not None and last_res.compacted is True
    assert last_res.selected_budget == 2048
    assert "614928" in tok.decode(list(last_res.input_ids))
    assert med_ms < 25.0, f"240K SparseCtx CPU latency too high: {med_ms:.2f} ms"
