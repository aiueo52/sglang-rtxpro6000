# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CPU unit tests for Hyperburst v6 Step 2 lumotree_triton helpers."""

from __future__ import annotations

import torch

from sglang.srt.speculative.lumotree_triton import (
    lumotree_move_accept_kv_cache,
    plan_spine_fork_leaves,
    verify_tree_sampling_strict_gpu,
)
from sglang.srt.speculative.tree_rs import build_tree_retrieve_tables


def test_verify_tree_sampling_strict_exact_marginal_and_dominance():
    """Monte Carlo verification: exact marginal p AND strictly higher acceptance than chain RS."""
    torch.manual_seed(2026)
    # 3-branch tree: root 0 -> {1, 2, 3}
    parents = torch.tensor([[-1, 0, 0, 0]], dtype=torch.int32)
    _, r_next, r_sib, _ = build_tree_retrieve_tables(parents)

    # Target distribution p over 6 tokens (including token ID 0 edge case!)
    p = torch.tensor([0.35, 0.30, 0.15, 0.10, 0.06, 0.04], dtype=torch.float32)
    # Overconfident draft distribution q_1 (ThinkingCap-like overconfidence on token 0)
    q1 = torch.tensor([0.65, 0.15, 0.10, 0.05, 0.03, 0.02], dtype=torch.float32)
    ids = torch.arange(6, dtype=torch.int64)

    n_trials = 25000
    emitted_counts = torch.zeros(6, dtype=torch.float64)
    tree_accepts = 0
    chain_accepts = 0

    # Pre-draw primary draft tokens x_1 ~ q_1
    x1_draws = torch.multinomial(q1, num_samples=n_trials, replacement=True).tolist()
    u_all = torch.rand((n_trials, 4), dtype=torch.float32)
    u_fin = torch.rand((n_trials,), dtype=torch.float32)

    target_probs = p.view(1, 1, 6).expand(1, 4, 6).contiguous()
    target_index = ids.view(1, 1, 6).expand(1, 4, 6).contiguous()
    primary_q_probs = torch.zeros((1, 4, 6), dtype=torch.float32)
    primary_q_probs[0, 0] = q1
    primary_q_tokens = ids.view(1, 1, 6).expand(1, 4, 6).contiguous()

    # Theoretical chain acceptance = sum_y min(p(y), q1(y))
    theo_chain_acc = float(torch.minimum(p, q1).sum().item())

    for t in range(n_trials):
        x1 = x1_draws[t]
        # Distinct backup siblings: highest-prob tokens excluding x1
        alts = [tok for tok in (0, 1, 2, 3, 4, 5) if tok != x1]
        cand = torch.tensor([[0, x1, alts[0], alts[1]]], dtype=torch.int64)
        pred, acc_idx, num_corr = verify_tree_sampling_strict_gpu(
            candidates=cand,
            retrieve_next_token=r_next,
            retrieve_next_sibling=r_sib,
            target_probs=target_probs,
            target_index=target_index,
            primary_q_probs=primary_q_probs,
            primary_q_tokens=primary_q_tokens,
            uniform_samples=u_all[t : t + 1],
            uniform_final=u_fin[t : t + 1],
            max_tree_depth=4,
        )
        emitted_tok = int(pred[0].item())
        emitted_counts[emitted_tok] += 1.0
        if int(num_corr[0].item()) >= 1:
            tree_accepts += 1
            if int(acc_idx[0, 1].item()) == 1:
                chain_accepts += 1

    emp_dist = emitted_counts / n_trials
    tv = 0.5 * float((emp_dist - p.double()).abs().sum().item())
    assert tv < 0.012, f"TV distance {tv:.5f} too high! emp={emp_dist.tolist()}, p={p.tolist()}"

    emp_tree_acc = tree_accepts / n_trials
    emp_chain_acc = chain_accepts / n_trials
    assert abs(emp_chain_acc - theo_chain_acc) < 0.015
    assert emp_tree_acc > emp_chain_acc + 0.15, (
        f"Expected multi-branch tree RS ({emp_tree_acc:.3f}) to strictly beat "
        f"chain RS ({emp_chain_acc:.3f})"
    )


def test_verify_tree_sampling_token_zero_bonus_not_resampled():
    """Ensure token ID 0 sampled at a leaf is preserved (not confused with empty buffer)."""
    parents = torch.tensor([[-1, 0]], dtype=torch.int32)
    _, r_next, r_sib, _ = build_tree_retrieve_tables(parents)
    cand = torch.tensor([[5, 1]], dtype=torch.int64)
    # At root 0: token 1 has prob 1.0 -> accepted. At leaf 1: token 0 has prob 1.0 -> bonus 0!
    tp = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype=torch.float32)
    ti = torch.tensor([[[1, 2], [0, 2]]], dtype=torch.int64)
    qp = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]], dtype=torch.float32)
    qt = torch.tensor([[[1, 2], [0, 0]]], dtype=torch.int64)
    pred, acc_idx, num_corr = verify_tree_sampling_strict_gpu(
        candidates=cand,
        retrieve_next_token=r_next,
        retrieve_next_sibling=r_sib,
        target_probs=tp,
        target_index=ti,
        primary_q_probs=qp,
        primary_q_tokens=qt,
        uniform_samples=torch.tensor([[0.5, 0.5]]),
        uniform_final=torch.tensor([0.5]),
        max_tree_depth=3,
    )
    assert int(num_corr[0].item()) == 1
    assert acc_idx[0, :2].tolist() == [0, 1]
    assert int(pred[0].item()) == 1
    assert int(pred[1].item()) == 0


def test_lumotree_move_accept_kv_cache_overlapping_topological_path():
    """Verify ascending topological KV compaction has zero read-after-write hazards."""
    class DummyPool:
        def __init__(self):
            self.k_buffer = [torch.arange(64 * 4, dtype=torch.float32).view(64, 2, 2)]
            self.v_buffer = [torch.arange(1000, 1000 + 64 * 4, dtype=torch.float32).view(64, 2, 2)]

    pool = DummyPool()
    orig_k = pool.k_buffer[0].clone()
    orig_v = pool.v_buffer[0].clone()

    # Prefix P=10, slots [20, 21, 22, 23] assigned to tree nodes [0, 1, 2, 3].
    req_to_token = torch.zeros((2, 32), dtype=torch.int32)
    req_to_token[1, 10:14] = torch.tensor([20, 21, 22, 23], dtype=torch.int32)
    out_cache_loc = torch.tensor([20, 21, 22, 23], dtype=torch.int64)
    # Overlapping path: accept_index = [0, 2, 3, -1] (2->1 and 3->2 overlap on slot 22!)
    accept_index = torch.tensor([[0, 2, 3, -1]], dtype=torch.int32)
    accept_lens = torch.tensor([3], dtype=torch.int32)

    lumotree_move_accept_kv_cache(
        kv_pool=pool,
        req_to_token=req_to_token,
        req_pool_indices=torch.tensor([1], dtype=torch.int32),
        prefix_len=torch.tensor([10], dtype=torch.int32),
        out_cache_loc=out_cache_loc,
        accept_index=accept_index,
        accept_lens=accept_lens,
        W=4,
    )
    assert torch.equal(pool.k_buffer[0][20], orig_k[20])
    assert torch.equal(pool.k_buffer[0][21], orig_k[22])
    assert torch.equal(pool.k_buffer[0][22], orig_k[23])
    assert torch.equal(pool.v_buffer[0][20], orig_v[20])
    assert torch.equal(pool.v_buffer[0][21], orig_v[22])
    assert torch.equal(pool.v_buffer[0][22], orig_v[23])


def test_plan_spine_fork_leaves_and_graft():
    # High confidence -> zero branching (pure chain)
    leaves, graft = plan_spine_fork_leaves(
        step_k=0, remaining_slots=6, primary_token=10, p1=0.85,
        alt_candidates=[(20, 0.10), (30, 0.03)],
    )
    assert leaves == [] and graft == []

    # Low root confidence -> 2 backup leaves
    leaves, graft = plan_spine_fork_leaves(
        step_k=0, remaining_slots=6, primary_token=10, p1=0.38,
        alt_candidates=[(20, 0.25), (30, 0.15)],
    )
    assert leaves == [20, 30] and graft == []

    # Pruned alt (< 6%) replaced by Graft 2-token continuation at root
    leaves, graft = plan_spine_fork_leaves(
        step_k=0, remaining_slots=6, primary_token=10, p1=0.40,
        alt_candidates=[(20, 0.18), (30, 0.03)],
        graft_tokens=[99, 100],
    )
    assert leaves == [20] and graft == [99, 100]

    # Distinctness invariant: graft matching primary or leaf is skipped
    leaves, graft = plan_spine_fork_leaves(
        step_k=0, remaining_slots=6, primary_token=10, p1=0.40,
        alt_candidates=[(20, 0.18)],
        graft_tokens=[10, 100],
    )
    assert leaves == [20] and graft == []
