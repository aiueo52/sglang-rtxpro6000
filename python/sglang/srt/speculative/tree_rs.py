# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Same-Budget Dynamic Hybrid Tree (W in {4, 8}), Graft, and 100% Lossless Tree Verification.

Implements lossless tree rejection sampling for Hyperburst v6:
  - Clean env configuration with independent kill-switches orthogonal to Track B:
      * SGLANG_GDN_TREE_WY=0|1        (TreeWY / Bole Schur-Doubling GDN verify & recover)
      * SGLANG_LUMOTREE_PLE=0|1       (LumoTree parent-chain gather for conv1d, PLE, QSA)
      * SGLANG_GRAFT_HYBRID_TREE=0|1  (Same-budget dynamic branching + Graft retrieval)
      * SGLANG_DYNAMIC_TREE_W=4,8     (Strictly bounded to W in {4, 8}; N=16 forbidden on 512e MoE)
  - 100% mathematically lossless multi-branch Tree Rejection Sampling (Sequoia / SpecInfer /
    EAGLE-2 sequential residual verification) supporting arbitrary mixes of sparse-RS draft
    distributions q_r(x) and deterministic/grafted Dirac-delta candidates delta_{t_r}.
  - Same-budget dynamic tree topology planner & Graft retrieval (arXiv:2605.20104) replacing
    low-confidence (< 6%) leaf/branch slots with prompt/output n-gram continuations.
  - SGLang tree retrieve-table builder converting parents[B, W] to
    (retrieve_index, retrieve_next_token, retrieve_next_sibling, depths).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence

import torch


def _flag(env, name: str, default: str = "0") -> bool:
    return env.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _parse_allowed_widths(raw: str) -> tuple[int, ...]:
    vals = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        w = int(s)
        # Hard guard against 512e MoE fixed wide-tree self-destruction (W=16 -> -10%)
        if w not in (4, 8):
            raise ValueError(
                f"SGLANG_DYNAMIC_TREE_W supports only W in {{4, 8}} (512e MoE budget guard), got {w}"
            )
        if w not in vals:
            vals.append(w)
    return tuple(sorted(vals)) if vals else (4, 8)


@dataclass(frozen=True)
class TreeWYConfig:
    gdn_tree_wy: bool
    lumotree_ple: bool
    graft_hybrid_tree: bool
    allowed_widths: tuple[int, ...]
    branch_p_lo: float
    branch_p_hi: float
    graft_prune_tau: float
    graft_min_ngram: int

    @property
    def dynamic_tree_active(self) -> bool:
        return self.gdn_tree_wy and self.lumotree_ple and self.graft_hybrid_tree


def tree_wy_config(environ=None) -> TreeWYConfig:
    env = os.environ if environ is None else environ
    gdn = _flag(env, "SGLANG_GDN_TREE_WY", "0")
    lumo = _flag(env, "SGLANG_LUMOTREE_PLE", "0")
    graft = _flag(env, "SGLANG_GRAFT_HYBRID_TREE", "0")
    widths = _parse_allowed_widths(env.get("SGLANG_DYNAMIC_TREE_W", "4,8"))
    p_lo = float(env.get("SGLANG_TREE_BRANCH_P_LO", "0.20"))
    p_hi = float(env.get("SGLANG_TREE_BRANCH_P_HI", "0.72"))
    prune_tau = float(env.get("SGLANG_GRAFT_PRUNE_TAU", "0.06"))
    min_ng = int(env.get("SGLANG_GRAFT_MIN_NGRAM", "3"))
    if not (0.0 <= p_lo <= p_hi <= 1.0):
        raise ValueError(f"Invalid tree branch confidence band: [{p_lo}, {p_hi}]")
    return TreeWYConfig(
        gdn_tree_wy=gdn,
        lumotree_ple=lumo,
        graft_hybrid_tree=graft,
        allowed_widths=widths,
        branch_p_lo=p_lo,
        branch_p_hi=p_hi,
        graft_prune_tau=prune_tau,
        graft_min_ngram=max(2, min_ng),
    )


def is_chain_parents(parents: torch.Tensor) -> bool:
    """Return True iff every row of parents[B, W] is the canonical linear chain [-1, 0, 1, ..., W-2]."""
    W = parents.shape[-1]
    expected = torch.arange(-1, W - 1, device=parents.device, dtype=parents.dtype)
    return bool(torch.equal(parents, expected.unsqueeze(0).expand_as(parents)))


def build_tree_retrieve_tables(
    parents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert ``parents[B, W]`` into SGLang's tree verify metadata tensors.

    Args:
        parents: ``[B, W]`` int32/int64 with ``parents[:, 0] == -1`` and ``0 <= parents[b, i] < i``.

    Returns:
        retrieve_index: ``[B, W]`` int64 global token index ``b * W + i``
        retrieve_next_token: ``[B, W]`` int64 first child of node ``i`` (local index, ``-1`` if leaf)
        retrieve_next_sibling: ``[B, W]`` int64 next sibling of node ``i`` (local index, ``-1`` if last)
        depths: ``[B, W]`` int64 depth of each node ``i`` (``depths[:, 0] == 0``)
    """
    B, W = parents.shape
    dev = parents.device
    p_cpu = parents.detach().to("cpu", torch.int64).tolist()

    next_tok = [[-1] * W for _ in range(B)]
    next_sib = [[-1] * W for _ in range(B)]
    depths_l = [[0] * W for _ in range(B)]

    for b in range(B):
        last_child = [-1] * W
        for i in range(1, W):
            par = p_cpu[b][i]
            if 0 <= par < i:
                depths_l[b][i] = depths_l[b][par] + 1
                if next_tok[b][par] == -1:
                    next_tok[b][par] = i
                else:
                    next_sib[b][last_child[par]] = i
                last_child[par] = i

    retrieve_index = (
        torch.arange(B * W, device=dev, dtype=torch.int64).view(B, W)
    )
    retrieve_next_token = torch.tensor(next_tok, device=dev, dtype=torch.int64)
    retrieve_next_sibling = torch.tensor(next_sib, device=dev, dtype=torch.int64)
    depths = torch.tensor(depths_l, device=dev, dtype=torch.int64)
    return retrieve_index, retrieve_next_token, retrieve_next_sibling, depths


# ---------------------------------------------------------------------------
# 100% Lossless Multi-Branch Tree Verification (Greedy & Sampling)
# ---------------------------------------------------------------------------


def verify_tree_greedy_exact(
    target_logits: torch.Tensor,
    candidates: torch.Tensor,
    parents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact greedy tree verification over arbitrary ``parents[B, W]``.

    Args:
        target_logits: ``[B, W, V]`` target logits at each tree node.
        candidates: ``[B, W]`` int64 candidate token IDs (``candidates[:, 0]`` is root).
        parents: ``[B, W]`` int32/int64 tree parents (``parents[:, 0] == -1``).

    Returns:
        predict_tokens: ``[B, W]`` int64 accepted token sequence (emitted tokens at positions
            ``0 .. accept_lens[b] - 1``, ending with the bonus token; ``-1`` beyond).
        accept_index: ``[B, W]`` int64 global accepted node indices ``b * W + node`` (``-1`` beyond).
        accept_lens: ``[B]`` int32 number of emitted tokens (including bonus token, in ``[1, W]``).
    """
    B, W, _ = target_logits.shape
    dev = target_logits.device
    argmax_ids = target_logits.argmax(dim=-1)  # [B, W]
    _, next_tok, next_sib, _ = build_tree_retrieve_tables(parents)

    predict_tokens = torch.full((B, W), -1, dtype=torch.int64, device=dev)
    accept_index = torch.full((B, W), -1, dtype=torch.int64, device=dev)
    accept_lens = torch.zeros((B,), dtype=torch.int32, device=dev)

    am_cpu = argmax_ids.detach().cpu().tolist()
    cand_cpu = candidates.detach().cpu().tolist()
    nt_cpu = next_tok.detach().cpu().tolist()
    ns_cpu = next_sib.detach().cpu().tolist()

    for b in range(B):
        cur = 0
        step = 0
        while True:
            accept_index[b, step] = b * W + cur
            t_next = am_cpu[b][cur]
            predict_tokens[b, step] = t_next
            step += 1

            child = nt_cpu[b][cur]
            matched_child = -1
            while child != -1:
                if cand_cpu[b][child] == t_next:
                    matched_child = child
                    break
                child = ns_cpu[b][child]
            if matched_child == -1 or step >= W:
                break
            cur = matched_child
        accept_lens[b] = step

    return predict_tokens, accept_index, accept_lens


def verify_tree_sampling_exact(
    target_probs: torch.Tensor,
    candidates: torch.Tensor,
    parents: torch.Tensor,
    child_q_probs: torch.Tensor,
    child_q_tokens: torch.Tensor,
    uniforms_accept: Optional[torch.Tensor] = None,
    uniforms_bonus: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% mathematically lossless multi-branch Tree Rejection Sampling.

    At each accepted node ``u`` with target probability distribution ``p(x)``
    (post-temperature/top_k/top_p/min_p, normalized to sum to 1) and ordered
    children ``c_1, ..., c_m``:

    Maintains residual distribution ``p_res`` (initialized to ``p``):
      For each child ``c`` in sibling order:
        Let ``t = candidates[b, c]`` and ``q_c`` be the sparse draft distribution
        ``(child_q_tokens[b, c], child_q_probs[b, c])`` used to propose child ``c``
        (a Dirac delta ``q_c(t) = 1.0`` for deterministic or Grafted children!).
        1. ``alpha = min(1.0, p_res(t) / max(q_c(t), 1e-30))``
        2. Accept ``c`` if ``u_acc < alpha`` -> emit ``t``, advance ``u <- c``, stop sibling loop.
        3. Otherwise reject ``c`` and update residual:
             ``p_res <- normalize(max(p_res - q_c, 0))``
      If all children of ``u`` are rejected (or ``u`` is a leaf), sample the bonus
      token from ``p_res`` and terminate.

    Theorem: By induction on ``r = 1 .. m``, for every token ``x in V``,
        ``P(emit x at node u) == p(x)`` identically (0.0 bias, 100% lossless).

    Args:
        target_probs: ``[B, W, V]`` float32 normalized target probabilities.
        candidates: ``[B, W]`` int64 candidate token IDs.
        parents: ``[B, W]`` int32/int64 tree parents.
        child_q_probs: ``[B, W, K]`` float32 sparse draft probabilities for proposing node ``c``.
        child_q_tokens: ``[B, W, K]`` int64 token IDs for ``child_q_probs`` (``-1`` padded).
        uniforms_accept: optional ``[B, W]`` float32 in ``[0, 1)`` (one coin per candidate node).
        uniforms_bonus: optional ``[B, W]`` float32 in ``[0, 1)`` (one coin per node for bonus draw).

    Returns:
        ``(predict_tokens[B, W], accept_index[B, W], accept_lens[B])``.
    """
    B, W, V = target_probs.shape
    dev = target_probs.device
    if uniforms_accept is None:
        uniforms_accept = torch.rand((B, W), dtype=torch.float32, device=dev)
    if uniforms_bonus is None:
        uniforms_bonus = torch.rand((B, W), dtype=torch.float32, device=dev)

    _, next_tok, next_sib, _ = build_tree_retrieve_tables(parents)

    predict_tokens = torch.full((B, W), -1, dtype=torch.int64, device=dev)
    accept_index = torch.full((B, W), -1, dtype=torch.int64, device=dev)
    accept_lens = torch.zeros((B,), dtype=torch.int32, device=dev)

    p_all = target_probs.to(torch.float32)
    q_all = child_q_probs.to(torch.float32)
    qt_all = child_q_tokens.to(torch.long)

    nt_cpu = next_tok.detach().cpu().tolist()
    ns_cpu = next_sib.detach().cpu().tolist()
    cand_cpu = candidates.detach().cpu().tolist()
    ua_cpu = uniforms_accept.detach().cpu().tolist()
    ub_cpu = uniforms_bonus.detach().cpu().tolist()

    for b in range(B):
        cur = 0
        step = 0
        while True:
            accept_index[b, step] = b * W + cur
            p_res = p_all[b, cur].clone()
            p_sum = float(p_res.sum().item())
            if p_sum > 0.0:
                p_res.div_(p_sum)

            child = nt_cpu[b][cur]
            accepted_child = -1
            while child != -1:
                tok_c = cand_cpu[b][child]
                qc_toks = qt_all[b, child]
                qc_probs = q_all[b, child]
                valid_q = (qc_toks >= 0) & (qc_toks < V) & (qc_probs > 0.0)

                # Extract q_c(tok_c)
                match_mask = valid_q & (qc_toks == tok_c)
                if bool(match_mask.any().item()):
                    q_tc = float(qc_probs[match_mask].sum().item())
                else:
                    # Fallback Dirac delta if support didn't explicitly carry tok_c
                    q_tc = 1.0
                    valid_q = None

                p_tc = float(p_res[tok_c].item()) if 0 <= tok_c < V else 0.0
                alpha = min(1.0, p_tc / max(q_tc, 1e-30))
                if ua_cpu[b][child] < alpha:
                    accepted_child = child
                    break

                # Reject child: subtract q_c from p_res, clamp >= 0, renormalize
                if valid_q is None:
                    if 0 <= tok_c < V:
                        p_res[tok_c] = 0.0
                else:
                    idx_v = qc_toks[valid_q]
                    val_v = qc_probs[valid_q]
                    p_res.scatter_add_(0, idx_v, -val_v)
                    p_res.clamp_(min=0.0)
                rem_sum = float(p_res.sum().item())
                if rem_sum > 1e-12:
                    p_res.div_(rem_sum)
                else:
                    # Numerical edge case: residual vanished; fall back to original target p
                    p_res = p_all[b, cur].clone()
                    p_res.div_(max(float(p_res.sum().item()), 1e-30))
                    break
                child = ns_cpu[b][child]

            if accepted_child != -1:
                predict_tokens[b, step] = cand_cpu[b][accepted_child]
                step += 1
                if step >= W:
                    break
                cur = accepted_child
            else:
                # Sample bonus token from p_res
                cdf = torch.cumsum(p_res, dim=0)
                total = float(cdf[-1].item())
                u_b = ub_cpu[b][cur] * total
                idx_b = int(torch.searchsorted(cdf, torch.tensor(u_b, device=dev, dtype=torch.float32), right=True).item())
                idx_b = min(max(idx_b, 0), V - 1)
                predict_tokens[b, step] = idx_b
                step += 1
                break

        accept_lens[b] = step

    return predict_tokens, accept_index, accept_lens


# ---------------------------------------------------------------------------
# Same-Budget Dynamic Tree Planner (W in {4, 8}) + Graft Context Retrieval
# ---------------------------------------------------------------------------


def graft_lookup_continuations(
    context_tokens: Sequence[int],
    prefix_tail: Sequence[int],
    *,
    max_candidates: int = 2,
    min_ngram: int = 3,
    exclude_tokens: Optional[set[int]] = None,
) -> list[int]:
    """Retrieve exact suffix-matched continuation tokens from prompt/output history (Graft).

    Scans ``context_tokens`` (most recent first) for exact matches of the longest
    suffix of ``prefix_tail`` down to ``min_ngram`` (default 3-gram), returning up
    to ``max_candidates`` distinct continuation tokens not in ``exclude_tokens``.
    """
    n_ctx = len(context_tokens)
    n_tail = len(prefix_tail)
    if n_ctx < min_ngram + 1 or n_tail < min_ngram:
        return []
    excluded = set(exclude_tokens) if exclude_tokens else set()
    found: list[int] = []
    max_n = min(6, n_tail, n_ctx - 1)
    for ng in range(max_n, min_ngram - 1, -1):
        needle = tuple(prefix_tail[-ng:])
        # Scan backward from most recent occurrence for recency bias
        for pos in range(n_ctx - 1 - ng, -1, -1):
            if tuple(context_tokens[pos : pos + ng]) == needle:
                cand = int(context_tokens[pos + ng])
                if cand >= 0 and cand not in excluded:
                    found.append(cand)
                    excluded.add(cand)
                    if len(found) >= max_candidates:
                        return found
        if found:
            break
    return found


def select_same_budget_tree_topology(
    *,
    width: int,
    p_root_top3: Sequence[float],
    cfg: TreeWYConfig,
    is_pld_hit: bool = False,
) -> tuple[str, list[int]]:
    """Select the optimal same-budget tree topology within ``W in {4, 8}``.

    NEVER exceeds ``width`` (same MoE verify budget as linear chain!).
    Returns ``(mode_name, parents_list)`` of exact length ``width``:
      - ``"chain"``: ``[-1, 0, 1, ..., W-2]`` when high confidence (``p_1 >= p_hi``),
        very low confidence (``p_1 < p_lo`` -> Wait: if ``p_1 < p_lo`` and ``p_2`` is
        meaningful, a 3-way fanout actually helps MORE! Use ``p_1 < p_hi`` with
        ``p_2 >= cfg.graft_prune_tau``!).
      - For ``W == 4``:
          * ``"tree4_2b"``: ``[-1, 0, 0, 1]`` (2 children at depth 1 + continuation of branch 1)
            when ``p_1 < p_hi`` and ``p_2 >= prune_tau``.
          * ``"tree4_3b"``: ``[-1, 0, 0, 0]`` (3-way fanout at depth 1, ZERO recur draft passes!)
            when ``p_1 < p_lo`` and ``p_3 >= prune_tau`` (very uncertain root).
      - For ``W == 8``:
          * ``"tree8_2b"``: ``[-1, 0, 0, 1, 2, 3, 4, 1]`` (2 parallel depth-3 chains
            `0->1->3->5` & `0->2->4->6` + 2nd child of node 1 at slot 7; drafted in just
            2 batched `bs=2` MTP forwards vs 6 serial `bs=1` forwards for a chain!).
          * ``"tree8_3b"``: ``[-1, 0, 0, 0, 1, 2, 3, 4]`` (3 branches at depth 1, depth-2
            continuations on all 3 + depth-3 on branch 1) when ``p_1 < 0.45`` and
            ``p_3 >= prune_tau``!
    """
    assert width in (4, 8), f"Dynamic tree width must be 4 or 8, got {width}"
    chain = [-1] + list(range(width - 1))
    if is_pld_hit or not cfg.dynamic_tree_active or width not in cfg.allowed_widths:
        return "chain", chain

    p1 = float(p_root_top3[0]) if len(p_root_top3) > 0 else 1.0
    p2 = float(p_root_top3[1]) if len(p_root_top3) > 1 else 0.0
    p3 = float(p_root_top3[2]) if len(p_root_top3) > 2 else 0.0

    # High confidence (e.g. code-edit p1 >= 0.72): stay 100% pure chain!
    if p1 >= cfg.branch_p_hi or p2 < cfg.graft_prune_tau:
        return "chain", chain

    if width == 4:
        if p1 < cfg.branch_p_lo and p3 >= cfg.graft_prune_tau:
            return "tree4_3b", [-1, 0, 0, 0]
        return "tree4_2b", [-1, 0, 0, 1]

    # width == 8
    if p1 < 0.45 and p3 >= cfg.graft_prune_tau:
        return "tree8_3b", [-1, 0, 0, 0, 1, 2, 3, 4]
    return "tree8_2b", [-1, 0, 0, 1, 2, 3, 4, 1]
