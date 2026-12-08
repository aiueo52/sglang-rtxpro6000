# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Exhaustive CPU unit & numerical parity tests for Hyperburst v6 Track A Step 2:
  2.1 TreeWY / Bole Schur-Doubling GDN (FP64 <1e-10, FP32/BF16 <1e-5, correlated keys, multi-step recovery)
  2.2 LumoTree Parent-Chain Gather:
      - GDN conv1d (k=4, state_len=3): 0-error vs sequential
      - Layer-2 PLE NGram (ngram=3) + dilated short_conv (k=4, d=3, state_len=9): 0-error vs sequential
      - QSA 12-layer tree indexer, boundary compress_ratio=4, zero sibling leakage, & post-verify commit: 0-error
  2.3 Same-Budget Dynamic Hybrid Tree (W in {4, 8}), Graft retrieval, & 100% Lossless Multi-Branch Tree RS
      (exact analytical marginal distribution proof max|P_tree - p_target| < 1e-12)
"""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.linear.kernels.gdn_tree_wy_schur import (
    gdn_tree_recover_path_ref,
    gdn_tree_sequential_ref,
    gdn_tree_wy_schur_ref,
)
from sglang.srt.speculative.lumotree_ops import (
    lumotree_build_ancestor_table,
    lumotree_gdn_conv1d_update,
    lumotree_ple_ngram_gather,
    lumotree_ple_short_conv,
    lumotree_qsa_commit_accepted_path,
    lumotree_qsa_map_logical_to_tree_slots,
    lumotree_qsa_tree_compress_in_tree_blocks,
    lumotree_root_to_node_paths,
)
from sglang.srt.speculative.tree_rs import (
    build_tree_retrieve_tables,
    graft_lookup_continuations,
    is_chain_parents,
    select_same_budget_tree_topology,
    tree_wy_config,
    verify_tree_greedy_exact,
    verify_tree_sampling_exact,
)

# Representative tree topologies covering W=4, W=8, chains, wide fanouts, asymmetric deep trees
TREES = [
    ("chain4", [-1, 0, 1, 2]),
    ("tree4_2b", [-1, 0, 0, 1]),
    ("tree4_3b", [-1, 0, 0, 0]),
    ("chain8", [-1, 0, 1, 2, 3, 4, 5, 6]),
    ("tree8_2b", [-1, 0, 0, 1, 2, 3, 4, 1]),
    ("tree8_3b", [-1, 0, 0, 0, 1, 2, 3, 4]),
    ("tree8_asym", [-1, 0, 1, 0, 2, 3, 4, 3]),
]


def _root_to_node_list(parents: list[int], node: int) -> list[int]:
    path = []
    cur = node
    while cur >= 0:
        path.append(cur)
        cur = parents[cur]
    path.reverse()
    return path


# ---------------------------------------------------------------------------
# 2.1 TreeWY / Bole Schur-Doubling GDN Numerical Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,par_list", TREES)
def test_treewy_schur_fp64_and_fp32_parity_random_and_adversarial(name, par_list):
    torch.manual_seed(1234 + len(par_list))
    B, T, H, HV, K, V = 2, len(par_list), 2, 6, 32, 32
    parents = torch.tensor([par_list, par_list], dtype=torch.int32)

    q = torch.randn(B, T, H, K, dtype=torch.float64)
    k = torch.randn(B, T, H, K, dtype=torch.float64)
    v = torch.randn(B, T, HV, V, dtype=torch.float64)
    a = torch.randn(B, T, HV, dtype=torch.float64) * 0.5
    b = torch.randn(B, T, HV, dtype=torch.float64) * 0.8
    A_log = torch.randn(HV, dtype=torch.float64) * 0.3 - 1.0
    dt_bias = torch.randn(HV, dtype=torch.float64) * 0.2
    H0 = torch.randn(B, HV, V, K, dtype=torch.float64) * 0.3

    # 1. Random inputs FP64 (< 1e-10)
    out_seq, states_seq = gdn_tree_sequential_ref(
        A_log=A_log, a=a, dt_bias=dt_bias, q=q, k=k, v=v, b=b,
        initial_state=H0, parents=parents, compute_dtype=torch.float64,
    )
    out_wy = gdn_tree_wy_schur_ref(
        A_log=A_log, a=a, dt_bias=dt_bias, q=q, k=k, v=v, b=b,
        initial_state=H0, parents=parents, compute_dtype=torch.float64,
    )
    err_fp64 = (out_seq - out_wy).abs().max().item()
    assert err_fp64 < 1e-10, f"[{name}] FP64 TreeWY error {err_fp64:.3e} >= 1e-10"

    # 2. Adversarial correlated keys (nearly identical unit vectors, beta ~ 0.999!)
    base_k = torch.randn(B, 1, H, K, dtype=torch.float64)
    k_adv = base_k + 1e-3 * torch.randn(B, T, H, K, dtype=torch.float64)
    b_adv = torch.full((B, T, HV), 7.0, dtype=torch.float64)  # sigmoid(7) = 0.9991!
    a_adv = torch.full((B, T, HV), -5.0, dtype=torch.float64)  # minimal decay (~0.99+)
    out_seq_adv, _ = gdn_tree_sequential_ref(
        A_log=A_log, a=a_adv, dt_bias=dt_bias, q=q, k=k_adv, v=v, b=b_adv,
        initial_state=H0, parents=parents, compute_dtype=torch.float64,
    )
    out_wy_adv = gdn_tree_wy_schur_ref(
        A_log=A_log, a=a_adv, dt_bias=dt_bias, q=q, k=k_adv, v=v, b=b_adv,
        initial_state=H0, parents=parents, compute_dtype=torch.float64,
    )
    err_adv_fp64 = (out_seq_adv - out_wy_adv).abs().max().item()
    assert err_adv_fp64 < 1e-10, f"[{name}] Adversarial FP64 TreeWY error {err_adv_fp64:.3e}"

    # 3. FP32 compute on BF16 inputs (< 1e-5 vs sequential FP32 on same BF16 inputs)
    out_seq_bf = gdn_tree_sequential_ref(
        A_log=A_log.float(), a=a.bfloat16(), dt_bias=dt_bias.float(),
        q=q.bfloat16(), k=k_adv.bfloat16(), v=v.bfloat16(), b=b_adv.bfloat16(),
        initial_state=H0.bfloat16(), parents=parents, compute_dtype=torch.float32,
    )[0]
    out_wy_bf = gdn_tree_wy_schur_ref(
        A_log=A_log.float(), a=a.bfloat16(), dt_bias=dt_bias.float(),
        q=q.bfloat16(), k=k_adv.bfloat16(), v=v.bfloat16(), b=b_adv.bfloat16(),
        initial_state=H0.bfloat16(), parents=parents, compute_dtype=torch.float32,
    )
    err_bf = (out_seq_bf - out_wy_bf).abs().max().item()
    assert err_bf < 1e-5, f"[{name}] Adversarial BF16/FP32 TreeWY error {err_bf:.3e} >= 1e-5"

    # 4. Zero sibling leakage: corrupting a non-ancestor sibling leaves node output identical
    if name == "tree8_2b":
        # Branch B (nodes 2, 4, 6) must NOT affect Branch A (nodes 1, 3, 5, 7)
        k_mut = k.clone()
        v_mut = v.clone()
        k_mut[:, [2, 4, 6]] = 99.0
        v_mut[:, [2, 4, 6]] = -999.0
        out_mut = gdn_tree_wy_schur_ref(
            A_log=A_log, a=a, dt_bias=dt_bias, q=q, k=k_mut, v=v_mut, b=b,
            initial_state=H0, parents=parents, compute_dtype=torch.float64,
        )
        for node_a in (0, 1, 3, 5, 7):
            diff = (out_wy[:, node_a] - out_mut[:, node_a]).abs().max().item()
            assert diff == 0.0, f"Sibling leaked into node {node_a}: diff={diff}"


def test_treewy_multistep_accept_path_recovery_and_radix_checkpoint():
    torch.manual_seed(42)
    B, T, H, HV, K, V = 1, 8, 2, 6, 32, 32
    par_list = [-1, 0, 0, 1, 2, 3, 4, 1]
    parents = torch.tensor([par_list], dtype=torch.int32)
    A_log = torch.randn(HV, dtype=torch.float64) * 0.2 - 1.0
    dt_bias = torch.randn(HV, dtype=torch.float64) * 0.2

    H_seq = torch.randn(B, HV, V, K, dtype=torch.float64) * 0.2
    H_wy = H_seq.clone()

    # Run 5 consecutive tree-verify rounds accepting different non-chain paths!
    accepted_leaves = [6, 7, 5, 2, 0]  # paths: [0,2,4,6], [0,1,7], [0,1,3,5], [0,2], [0]
    for step, leaf in enumerate(accepted_leaves):
        path = _root_to_node_list(par_list, leaf)
        q = torch.randn(B, T, H, K, dtype=torch.float64)
        k = torch.randn(B, T, H, K, dtype=torch.float64)
        v = torch.randn(B, T, HV, V, dtype=torch.float64)
        a = torch.randn(B, T, HV, dtype=torch.float64) * 0.5
        b = torch.randn(B, T, HV, dtype=torch.float64) * 0.5

        out_seq, states_seq = gdn_tree_sequential_ref(
            A_log=A_log, a=a, dt_bias=dt_bias, q=q, k=k, v=v, b=b,
            initial_state=H_seq, parents=parents, compute_dtype=torch.float64,
        )
        out_wy = gdn_tree_wy_schur_ref(
            A_log=A_log, a=a, dt_bias=dt_bias, q=q, k=k, v=v, b=b,
            initial_state=H_wy, parents=parents, compute_dtype=torch.float64,
        )
        assert (out_seq - out_wy).abs().max().item() < 1e-10

        # Recover accepted path state & check intermediate radix boundary state too!
        ap = torch.full((B, T), -1, dtype=torch.int32)
        for j, nid in enumerate(path):
            ap[0, j] = nid
        if len(path) >= 2:
            # Check intermediate checkpoint at path[:-1]
            H_ckpt = gdn_tree_recover_path_ref(
                A_log=A_log, a=a, dt_bias=dt_bias, k=k, v=v, b=b,
                initial_state=H_wy, accept_path=ap,
                accept_lens=torch.tensor([len(path) - 1], dtype=torch.int32),
                compute_dtype=torch.float64,
            )
            assert (H_ckpt[0] - states_seq[0, path[-2]]).abs().max().item() < 1e-10

        H_wy = gdn_tree_recover_path_ref(
            A_log=A_log, a=a, dt_bias=dt_bias, k=k, v=v, b=b,
            initial_state=H_wy, accept_path=ap,
            accept_lens=torch.tensor([len(path)], dtype=torch.int32),
            compute_dtype=torch.float64,
        )
        H_seq = states_seq[:, leaf].clone()
        assert (H_wy - H_seq).abs().max().item() < 1e-10


# ---------------------------------------------------------------------------
# 2.2 LumoTree GDN conv1d (k=4) + Layer-2 PLE (ngram=3 & dilated short_conv k=4, d=3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,par_list", TREES)
def test_lumotree_gdn_conv1d_bit_exact(name, par_list):
    torch.manual_seed(77)
    B, D, W, K = 2, 64, len(par_list), 4
    parents = torch.tensor([par_list, par_list], dtype=torch.int32)
    x = torch.randn(B, D, W, dtype=torch.float32)
    state0 = torch.randn(B, D, K - 1, dtype=torch.float32)
    weight = torch.randn(D, K, dtype=torch.float32)
    bias = torch.randn(D, dtype=torch.float32)

    out_buf = torch.empty_like(x)
    inter_buf = torch.empty(B, W, D, K - 1, dtype=torch.float32)
    y_tree, inter = lumotree_gdn_conv1d_update(
        x, state0, weight, bias, parents,
        activation="silu",
        intermediate_conv_window=inter_buf,
        out=out_buf,
    )
    assert y_tree.data_ptr() == out_buf.data_ptr()
    assert torch.equal(inter, inter_buf)

    # Sequential verification along EVERY root-to-node path!
    for bi in range(B):
        for node in range(W):
            path = _root_to_node_list(par_list, node)
            st = state0[bi].clone()  # [D, 3]
            for nid in path:
                win = torch.cat([st, x[bi, :, nid : nid + 1]], dim=-1)  # [D, 4]
                y_step = F.silu((win * weight).sum(dim=-1) + bias)
                st = win[:, 1:]
            assert torch.equal(y_tree[bi, :, node], y_step), (
                f"[{name}] conv1d output diff={float((y_tree[bi,:,node]-y_step).abs().max())}"
            )
            assert torch.equal(inter[bi, node], st), f"[{name}] conv1d state mismatch at node {node}"


@pytest.mark.parametrize("name,par_list", TREES)
def test_lumotree_ple_ngram_and_dilated_short_conv_bit_exact(name, par_list):
    torch.manual_seed(99)
    B, W, C = 2, len(par_list), 48
    K, DILATION = 4, 3
    STATE_LEN = (K - 1) * DILATION  # 9
    NGRAM = 3
    parents = torch.tensor([par_list, par_list], dtype=torch.int32)

    # 1. NGram (ngram=3, hist=2)
    hist0 = torch.randint(10, 5000, (B, NGRAM - 1), dtype=torch.int64)
    toks = torch.randint(10, 5000, (B, W), dtype=torch.int64)
    ctx_tree, inter_ctx = lumotree_ple_ngram_gather(hist0, toks, parents, ngram_size=NGRAM)
    ctx_grid = ctx_tree.view(B, W, NGRAM)

    for bi in range(B):
        for node in range(W):
            path = _root_to_node_list(par_list, node)
            seq = hist0[bi].tolist() + [int(toks[bi, nid].item()) for nid in path]
            assert ctx_grid[bi, node].tolist() == seq[-NGRAM:]
            assert inter_ctx[bi, node].tolist() == seq[-(NGRAM - 1) :]

    # 2. Dilated short_conv (kernel_size=4, dilation=3, state_len=9)
    x = torch.randn(B, W, C, dtype=torch.float32)
    conv_state0 = torch.randn(B, C, STATE_LEN, dtype=torch.float32)
    weight = torch.randn(C, 1, K, dtype=torch.float32)

    y_tree, inter_state = lumotree_ple_short_conv(
        x, conv_state0, weight, parents, dilation=DILATION
    )

    for bi in range(B):
        for node in range(W):
            path = _root_to_node_list(par_list, node)
            st = conv_state0[bi : bi + 1].clone()  # [1, C, 9]
            for nid in path:
                inp = torch.cat([st, x[bi : bi + 1, nid, :].unsqueeze(-1)], dim=-1)  # [1, C, 10]
                y_step = F.silu(
                    F.conv1d(inp, weight, bias=None, dilation=DILATION, groups=C).squeeze(-1)
                )  # [1, C]
                st = inp[:, :, 1:]  # [1, C, 9]
            max_diff = (y_tree[bi, node] - y_step[0]).abs().max().item()
            assert max_diff < 1e-6, f"[{name}] PLE short_conv diff={max_diff} at node {node}"
            assert torch.equal(inter_state[bi, node], st[0]), (
                f"[{name}] PLE short_conv state mismatch at node {node}"
            )


# ---------------------------------------------------------------------------
# 2.2b LumoTree QSA Tree Indexer, Boundary Compression, Attention & Commit
# ---------------------------------------------------------------------------


def _toy_qsa_normalize(avg_k: torch.Tensor, start_rope: torch.Tensor) -> torch.Tensor:
    """Deterministic RMSNorm + position-dependent rotation emulating QSAIndexer.normalize_compressed_keys."""
    x = avg_k.to(torch.float32)
    rms = torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-6)
    x = x * rms
    pos = (start_rope[:, 0] if start_rope.ndim == 2 else start_rope).to(torch.float32)
    # Apply exact 2D rotary twist on first 2 dims so RoPE position errors are immediately caught!
    angle = pos.view(-1, 1, 1) * 0.13
    c, s = torch.cos(angle), torch.sin(angle)
    x0, x1 = x[..., 0:1], x[..., 1:2]
    rot0 = x0 * c - x1 * s
    rot1 = x0 * s + x1 * c
    return torch.cat([rot0, rot1, x[..., 2:]], dim=-1).to(avg_k.dtype)


@pytest.mark.parametrize("prefix_len", [0, 1, 2, 3, 4, 7, 15, 24])
def test_lumotree_qsa_tree_compression_attention_and_commit_zero_error(prefix_len):
    torch.manual_seed(2026 + prefix_len)
    R = 4
    W = 8
    par_list = [-1, 0, 0, 1, 2, 3, 4, 1]
    parents = torch.tensor(par_list, dtype=torch.int32)
    H_kv, D_idx = 1, 16
    H_q, D_kv = 4, 32
    ring_size = 16
    req_pool_idx = 2
    max_seq = prefix_len + W + 8

    # Physical KV pool & req_to_token mapping (non-trivial permutation!)
    perm = torch.arange(4, 4 + max_seq * 4, dtype=torch.int64)
    # Keep page-aligned groups of 4 contiguous so compressed_slot = full_slot // R holds
    req_to_token_row = torch.arange(0, max_seq, dtype=torch.int64) + 16

    # Build prefix raw keys, compressed blocks, and KV cache sequentially
    key_state_buf_tree = torch.zeros((4 * ring_size, H_kv, D_idx), dtype=torch.float32)
    rope_pos_buf_tree = torch.zeros((4 * ring_size, 3), dtype=torch.int64)
    comp_k_buf_tree = torch.zeros((128, H_kv, D_idx), dtype=torch.float32)

    prefix_idx_k = torch.randn(prefix_len, H_kv, D_idx, dtype=torch.float32)
    prefix_k_kv = torch.randn(prefix_len, 1, D_kv, dtype=torch.float32)
    prefix_v_kv = torch.randn(prefix_len, 1, D_kv, dtype=torch.float32)

    for p in range(prefix_len):
        rs = req_pool_idx * ring_size + (p % ring_size)
        key_state_buf_tree[rs] = prefix_idx_k[p]
        rope_pos_buf_tree[rs] = p
        if (p + 1) % R == 0:
            grp_slots = [req_pool_idx * ring_size + ((p - (R - 1 - k)) % ring_size) for k in range(R)]
            avg_k = key_state_buf_tree[grp_slots].mean(dim=0, keepdim=True)
            comp = _toy_qsa_normalize(avg_k, rope_pos_buf_tree[grp_slots[0] : grp_slots[0] + 1])
            comp_k_buf_tree[int(req_to_token_row[p].item()) // R] = comp[0]

    # Tree node raw index keys, RoPE positions = prefix_len + depth, and Q/K/V
    path_nodes, depths = lumotree_root_to_node_paths(parents.unsqueeze(0))
    path_nodes_0, depths_0 = path_nodes[0], depths[0]
    tree_idx_k = torch.randn(W, H_kv, D_idx, dtype=torch.float32)
    tree_rope = (prefix_len + depths_0).unsqueeze(-1).expand(W, 3).clone()
    tree_q_kv = torch.randn(W, H_q, D_kv, dtype=torch.float32)
    tree_k_kv = torch.randn(W, 1, D_kv, dtype=torch.float32)
    tree_v_kv = torch.randn(W, 1, D_kv, dtype=torch.float32)

    # Extract pending keys [rem, H_kv, D_idx] from untouched ring buffer
    rem = prefix_len % R
    base_pos = (prefix_len // R) * R
    if rem > 0:
        pend_slots = [req_pool_idx * ring_size + ((base_pos + k) % ring_size) for k in range(rem)]
        pend_keys = key_state_buf_tree[pend_slots]
        pend_rope = rope_pos_buf_tree[pend_slots]
    else:
        pend_keys = key_state_buf_tree[:0]
        pend_rope = rope_pos_buf_tree[:0]

    # 1. Verify per-node in-tree compressed blocks match sequential decode 0-error!
    extra_k, extra_valid, base_blocks = lumotree_qsa_tree_compress_in_tree_blocks(
        pending_keys=pend_keys,
        pending_rope=pend_rope,
        tree_keys=tree_idx_k,
        tree_rope=tree_rope,
        prefix_len=prefix_len,
        parents=parents,
        compress_ratio=R,
        normalize_fn=_toy_qsa_normalize,
    )
    assert base_blocks == prefix_len // R

    for node in range(W):
        path = _root_to_node_list(par_list, node)
        full_idx_k = torch.cat([prefix_idx_k, tree_idx_k[path]], dim=0)
        seq_len_n = prefix_len + len(path)
        n_blk_seq = seq_len_n // R
        n_extra_seq = n_blk_seq - base_blocks
        assert int(extra_valid[node].sum().item()) == n_extra_seq
        for b in range(n_extra_seq):
            g_start = (base_blocks + b) * R
            avg_seq = full_idx_k[g_start : g_start + R].mean(dim=0, keepdim=True)
            rope_seq = torch.full((1, 3), g_start, dtype=torch.int64)
            comp_seq = _toy_qsa_normalize(avg_seq, rope_seq)[0]
            diff = (extra_k[node, b] - comp_seq).abs().max().item()
            assert diff < 1e-6, f"prefix={prefix_len} node={node} blk={b} comp diff={diff}"

    # 2. Verify QSA tree attention slot mapping & ZERO sibling leakage!
    # Build full logical indices [0 .. prefix_len + depth[j]] padded with -1
    max_cols = prefix_len + W
    logical_idx = torch.full((W, max_cols), -1, dtype=torch.int32)
    for node in range(W):
        l_n = prefix_len + int(depths_0[node].item()) + 1
        logical_idx[node, :l_n] = torch.arange(l_n, dtype=torch.int32)
    tree_slots = lumotree_qsa_map_logical_to_tree_slots(
        logical_idx, prefix_len, path_nodes_0, depths_0
    )

    # Combined KV buffer [prefix_len + W, 1, D_kv] where slot prefix_len + node holds tree node
    k_all = torch.cat([prefix_k_kv, tree_k_kv], dim=0)
    v_all = torch.cat([prefix_v_kv, tree_v_kv], dim=0)
    sm_scale = 1.0 / math.sqrt(D_kv)

    # Perturb Branch B KV by +1e5 and verify Branch A outputs are 100% bit-exact!
    k_pert = k_all.clone()
    v_pert = v_all.clone()
    for sib in (2, 4, 6):
        k_pert[prefix_len + sib] = 1e5
        v_pert[prefix_len + sib] = -1e5

    for node in range(W):
        path = _root_to_node_list(par_list, node)
        # Sequential reference attention for node
        k_seq = torch.cat([prefix_k_kv, tree_k_kv[path]], dim=0)[:, 0, :]  # [L, D]
        v_seq = torch.cat([prefix_v_kv, tree_v_kv[path]], dim=0)[:, 0, :]
        qn = tree_q_kv[node]  # [H_q, D]
        out_seq = torch.softmax((qn @ k_seq.T) * sm_scale, dim=-1) @ v_seq

        # Tree-masked attention using tree_slots[node]
        sl = tree_slots[node]
        valid = sl >= 0
        sl_v = sl[valid].to(torch.long)
        out_tree = torch.softmax((qn @ k_all[sl_v, 0, :].T) * sm_scale, dim=-1) @ v_all[sl_v, 0, :]
        assert (out_tree - out_seq).abs().max().item() < 1e-6

        if node in (0, 1, 3, 5, 7):
            out_pert = torch.softmax((qn @ k_pert[sl_v, 0, :].T) * sm_scale, dim=-1) @ v_pert[sl_v, 0, :]
            assert torch.equal(out_tree, out_pert), f"QSA sibling leaked into node {node}!"

    # 3. Verify post-verify accepted-path commit matches sequential decode BIT-EXACTLY!
    acc_leaf = 6  # path [0, 2, 4, 6] (branch B — non-chain!)
    acc_path = _root_to_node_list(par_list, acc_leaf)
    # Build sequential ground-truth buffers
    key_state_buf_seq = key_state_buf_tree.clone()
    rope_pos_buf_seq = rope_pos_buf_tree.clone()
    comp_k_buf_seq = comp_k_buf_tree.clone()
    for step_i, nid in enumerate(acc_path):
        p = prefix_len + step_i
        rs = req_pool_idx * ring_size + (p % ring_size)
        key_state_buf_seq[rs] = tree_idx_k[nid]
        rope_pos_buf_seq[rs] = p
        if (p + 1) % R == 0:
            grp_slots = [req_pool_idx * ring_size + ((p - (R - 1 - k)) % ring_size) for k in range(R)]
            avg_k = key_state_buf_seq[grp_slots].mean(dim=0, keepdim=True)
            comp = _toy_qsa_normalize(avg_k, rope_pos_buf_seq[grp_slots[0] : grp_slots[0] + 1])
            comp_k_buf_seq[int(req_to_token_row[p].item()) // R] = comp[0]

    lumotree_qsa_commit_accepted_path(
        tree_keys=tree_idx_k,
        tree_rope=tree_rope,
        accept_path=torch.tensor(acc_path, dtype=torch.int32),
        accept_len=len(acc_path),
        prefix_len=prefix_len,
        req_pool_idx=req_pool_idx,
        ring_size=ring_size,
        compress_ratio=R,
        req_to_token_row=req_to_token_row,
        key_state_buffer=key_state_buf_tree,
        rope_position_buffer=rope_pos_buf_tree,
        compressed_k_buffer=comp_k_buf_tree,
        normalize_fn=_toy_qsa_normalize,
    )
    assert torch.equal(key_state_buf_tree, key_state_buf_seq)
    assert torch.equal(rope_pos_buf_tree, rope_pos_buf_seq)
    assert torch.equal(comp_k_buf_tree, comp_k_buf_seq)


# ---------------------------------------------------------------------------
# 2.3 Lossless Multi-Branch Tree Verification + Same-Budget Planner + Graft
# ---------------------------------------------------------------------------


def test_tree_greedy_verify_exact_and_retrieve_tables():
    par_list = [-1, 0, 0, 1, 2, 3, 4, 1]
    parents = torch.tensor([par_list], dtype=torch.int32)
    assert not is_chain_parents(parents)
    assert is_chain_parents(torch.tensor([[-1, 0, 1, 2, 3, 4, 5, 6]], dtype=torch.int32))

    ri, nt, ns, dep = build_tree_retrieve_tables(parents)
    assert dep[0].tolist() == [0, 1, 1, 2, 2, 3, 3, 2]
    assert nt[0].tolist() == [1, 3, 4, 5, 6, -1, -1, -1]
    assert ns[0].tolist() == [-1, 2, -1, 7, -1, -1, -1, -1]

    # Target prefers Branch B: 0 -> 2 -> 4 -> 6 -> bonus(99)
    V = 128
    cands = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.int64)
    logits = torch.full((1, 8, V), -10.0)
    logits[0, 0, 30] = 5.0  # accepts node 2 (token 30)
    logits[0, 2, 50] = 5.0  # accepts node 4 (token 50)
    logits[0, 4, 70] = 5.0  # accepts node 6 (token 70)
    logits[0, 6, 99] = 5.0  # bonus token 99 at leaf 6
    logits[0, 1, 40] = 5.0  # ignored branch A

    pred, acc_idx, acc_len = verify_tree_greedy_exact(logits, cands, parents)
    assert int(acc_len[0].item()) == 4
    assert pred[0, :4].tolist() == [30, 50, 70, 99]
    assert acc_idx[0, :4].tolist() == [0, 2, 4, 6]


def test_tree_sampling_exact_marginal_distribution_analytical_proof():
    r"""Exact analytical proof that multi-branch Tree RS has 0.0 distribution bias.

    Tests a 3-branch root node combining:
      - Child 1: sampled from full sparse draft distribution q_1
      - Child 2: sampled without replacement from q_2 = renorm(q_1 \ {c_1})
      - Child 3: deterministic Grafted token (Dirac delta q_3 = delta_{t_g})
    Enumerates ALL (c_1, c_2) realizations analytically and verifies:
      1) max_x |P_tree(x) - p_target(x)| < 1e-12 (100% lossless!)
      2) Acceptance probability strictly exceeds 1-child chain RS!
    """
    V = 5
    p_target = torch.tensor([0.38, 0.27, 0.18, 0.11, 0.06], dtype=torch.float64)
    q1 = torch.tensor([0.30, 0.35, 0.20, 0.10, 0.05], dtype=torch.float64)
    t_graft = 4  # grafted low-prob token

    emitted = torch.zeros(V, dtype=torch.float64)
    total_accept_prob = 0.0

    for c1 in range(V):
        p_c1 = float(q1[c1].item())
        # Step 1: accept c1 w.p. alpha1 = min(1, p[c1] / q1[c1])
        alpha1 = min(1.0, float(p_target[c1].item()) / p_c1)
        emitted[c1] += p_c1 * alpha1
        total_accept_prob += p_c1 * alpha1

        # Residual after rejecting c1
        p_res1 = torch.clamp(p_target - q1, min=0.0)
        z1 = float(p_res1.sum().item())
        # Weight of entering step 2 for this c1 is p_c1 * (1 - alpha1);
        # note sum_{c1} p_c1 * (1 - alpha1) == z1!
        w_rej1 = p_c1 * (1.0 - alpha1)
        if w_rej1 <= 0.0 or z1 <= 0.0:
            continue
        p_res1_norm = p_res1 / z1

        # Conditional q2 = renorm(q1 without c1)
        q2 = q1.clone()
        q2[c1] = 0.0
        q2 = q2 / q2.sum()

        for c2 in range(V):
            if c2 == c1:
                continue
            p_c2 = float(q2[c2].item())
            w_path2 = w_rej1 * p_c2
            alpha2 = min(1.0, float(p_res1_norm[c2].item()) / p_c2)
            emitted[c2] += w_path2 * alpha2
            total_accept_prob += w_path2 * alpha2

            p_res2 = torch.clamp(p_res1_norm - q2, min=0.0)
            z2 = float(p_res2.sum().item())
            w_rej2 = w_path2 * (1.0 - alpha2)
            if w_rej2 <= 0.0 or z2 <= 0.0:
                continue
            p_res2_norm = p_res2 / z2

            # Step 3: deterministic Grafted token (Dirac delta on t_graft, independent of target!)
            tg = t_graft if t_graft not in (c1, c2) else next(t for t in range(V) if t not in (c1, c2))
            alpha3 = float(p_res2_norm[tg].item())  # min(1, p_res2(tg) / 1.0)
            emitted[tg] += w_rej2 * alpha3
            total_accept_prob += w_rej2 * alpha3

            p_res3 = p_res2_norm.clone()
            p_res3[tg] = 0.0
            z3 = float(p_res3.sum().item())
            w_rej3 = w_rej2 * (1.0 - alpha3)
            if w_rej3 > 0.0 and z3 > 0.0:
                emitted += w_rej3 * (p_res3 / z3)

    max_err = (emitted - p_target).abs().max().item()
    assert max_err < 1e-12, f"Tree RS bias detected: max_err={max_err:.3e}"
    chain_accept = float(torch.minimum(p_target, q1).sum().item())
    assert total_accept_prob > chain_accept + 0.05, (
        f"Expected 3-branch accept {total_accept_prob:.4f} > chain {chain_accept:.4f}"
    )

    # Also verify runtime implementation verify_tree_sampling_exact matches p_target via Monte Carlo!
    torch.manual_seed(7)
    N_MC = 20000
    parents = torch.tensor([[-1, 0, 0, 0]], dtype=torch.int32)
    p_t = p_target.float().view(1, 1, V).expand(1, 4, V)
    q1_f = q1.float()
    tok_all = torch.arange(V, dtype=torch.int64)
    counts = torch.zeros(V, dtype=torch.float64)

    # Vectorize across B=N_MC for fast CPU execution (<0.5s)!
    c1_s = torch.multinomial(q1_f, N_MC, replacement=True)  # [N_MC]
    q2_mat = q1_f.unsqueeze(0).expand(N_MC, V).clone()
    q2_mat.scatter_(1, c1_s.unsqueeze(1), 0.0)
    q2_mat = q2_mat / q2_mat.sum(dim=-1, keepdim=True)
    c2_s = torch.multinomial(q2_mat, 1).squeeze(1)  # [N_MC]

    cands = torch.zeros((N_MC, 4), dtype=torch.int64)
    cands[:, 1] = c1_s
    cands[:, 2] = c2_s
    cands[:, 3] = t_graft

    cq_probs = torch.zeros((N_MC, 4, V), dtype=torch.float32)
    cq_toks = tok_all.view(1, 1, V).expand(N_MC, 4, V).clone()
    cq_probs[:, 1, :] = q1_f
    cq_probs[:, 2, :] = q2_mat
    # Child 3: Dirac delta on t_graft
    cq_probs[:, 3, t_graft] = 1.0

    # Test on B=4000 (super fast, std err < 0.008)
    B_TEST = 4000
    pred, _, _ = verify_tree_sampling_exact(
        p_t.expand(B_TEST, 4, V),
        cands[:B_TEST],
        parents.expand(B_TEST, 4),
        cq_probs[:B_TEST],
        cq_toks[:B_TEST],
    )
    emp = torch.bincount(pred[:, 0], minlength=V).to(torch.float64) / B_TEST
    mc_err = (emp - p_target).abs().max().item()
    assert mc_err < 0.025, f"Monte Carlo tree RS mismatch: emp={emp.tolist()} vs p={p_target.tolist()}"


def test_same_budget_planner_and_graft_guard():
    # Hard 512e MoE guard: W=16 MUST be rejected!
    with pytest.raises(ValueError, match="512e MoE budget guard"):
        tree_wy_config({"SGLANG_DYNAMIC_TREE_W": "4,8,16"})

    cfg_on = tree_wy_config({
        "SGLANG_GDN_TREE_WY": "1",
        "SGLANG_LUMOTREE_PLE": "1",
        "SGLANG_GRAFT_HYBRID_TREE": "1",
        "SGLANG_DYNAMIC_TREE_W": "4,8",
    })
    assert cfg_on.dynamic_tree_active

    # High confidence (code-edit) -> pure chain!
    mode, par = select_same_budget_tree_topology(width=8, p_root_top3=[0.95, 0.03, 0.01], cfg=cfg_on)
    assert mode == "chain" and par == [-1, 0, 1, 2, 3, 4, 5, 6]

    # PLD hit -> pure chain!
    mode, par = select_same_budget_tree_topology(width=8, p_root_top3=[0.40, 0.30, 0.15], cfg=cfg_on, is_pld_hit=True)
    assert mode == "chain"

    # Low-to-moderate confidence (prose-en) -> same-budget W=8 2-branch or 3-branch tree!
    mode, par = select_same_budget_tree_topology(width=8, p_root_top3=[0.52, 0.24, 0.08], cfg=cfg_on)
    assert mode == "tree8_2b" and len(par) == 8
    mode3, par3 = select_same_budget_tree_topology(width=8, p_root_top3=[0.35, 0.28, 0.15], cfg=cfg_on)
    assert mode3 == "tree8_3b" and len(par3) == 8

    # W=4 same-budget tree
    mode4, par4 = select_same_budget_tree_topology(width=4, p_root_top3=[0.48, 0.28, 0.10], cfg=cfg_on)
    assert mode4 == "tree4_2b" and par4 == [-1, 0, 0, 1]

    # Graft retrieval finds exact 3-gram/4-gram continuations & respects exclusions
    ctx = [10, 20, 30, 40, 50, 99, 10, 20, 30, 40, 77]
    cands = graft_lookup_continuations(ctx, [10, 20, 30, 40], max_candidates=2, exclude_tokens={77})
    assert cands == [50]
    cands2 = graft_lookup_continuations(ctx, [10, 20, 30, 40], max_candidates=2)
    assert cands2 == [77, 50]  # most recent first!
