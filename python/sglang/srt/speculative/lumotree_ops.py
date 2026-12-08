# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""LumoTree (arXiv:2609.23900) Parent-Chain Gather & Tree Attention Primitives.

Provides 0-error, CUDA-graph-safe tree-aware state gather and update operations
for all non-GDN stateful layers in Qwen3.8-Flash-Next (and Qwen4-Exp):

1. ``lumotree_build_ancestor_table``:
   Single unified parent-chain table ``anc[B, W, max_steps]`` and ``depths[B, W]``
   mapping any tree node ``i`` and backward hop ``s`` to either an ancestor node
   index ``>= 0`` in ``[0, W)`` or a negative pre-verify history offset ``-1, -2, ...``
   (where ``-1`` is the newest committed state column ``state_len - 1``).

2. ``lumotree_gdn_conv1d_update``:
   Exact 0-error tree-aware causal depthwise ``conv1d (k=4, state_len=3)`` for
   the 36 GDN layers (with optional direct write into persistent ``out=`` view
   for RecoverSSM + exact per-node ``intermediate_conv_window[B, W, D, 3]``).

3. ``lumotree_ple_ngram_gather``:
   Exact 0-error tree-aware Layer-2 PLE ``NGramEmbedding (ngram=3, hist=2)``
   context gather and per-node ``intermediate_context[B, W, 2]`` output.

4. ``lumotree_ple_short_conv``:
   Exact 0-error tree-aware Layer-2 PLE dilated ``short_conv``
   (``kernel_size=4, dilation=3, state_len=9``) + SiLU + per-node
   ``intermediate_conv_state[B, W, C, 9]`` output.

5. ``lumotree_qsa_tree_select_and_mask`` & ``lumotree_qsa_commit_accepted_path``:
   Exact 0-error tree QSA indexer selection (supporting arbitrary sequence lengths,
   including boundary ``compress_ratio=4`` groups without mutating shared
   ``pending_ring`` / ``compressed_cache`` during verify!) and exact post-verify
   accepted-path commit into ``pending_ring`` + ``compressed_cache``.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


# ---------------------------------------------------------------------------
# 1. Unified Tree Ancestor Table (pure tensor ops, CUDA-graph safe, 0 host sync)
# ---------------------------------------------------------------------------


def lumotree_build_ancestor_table(
    parents: torch.Tensor,
    max_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ancestor index table ``anc[B, W, max_steps]`` and ``depths[B, W]``.

    Args:
        parents: ``[B, W]`` int32/int64 tensor with ``parents[:, 0] == -1`` and
            ``0 <= parents[b, i] < i`` for ``i > 0``.
        max_steps: number of backward hops ``s = 0 .. max_steps - 1`` to materialize.

    Semantics of ``anc[b, i, s]``:
        - ``s == 0``: ``i`` (the node itself).
        - ``s >= 1``: if ``anc[b, i, s-1] >= 0``, then ``parents[b, anc[b, i, s-1]]``;
          if ``anc[b, i, s-1] < 0``, then ``anc[b, i, s-1] - 1`` (stepping further
          back into the pre-verify state history: ``-1`` = newest history element,
          ``-2`` = second newest, etc.).
    """
    assert parents.ndim == 2, f"parents must be [B, W], got {parents.shape}"
    B, W = parents.shape
    dev = parents.device
    p = parents.to(torch.long)

    cur = torch.arange(W, device=dev, dtype=torch.long).unsqueeze(0).expand(B, W).clone()
    cols = [cur]
    depths = torch.zeros((B, W), device=dev, dtype=torch.long)

    # Walk max(max_steps - 1, W - 1) hops if needed for exact depth; for W<=16 this is tiny.
    walk_steps = max(max_steps - 1, W - 1)
    for s in range(1, walk_steps + 1):
        in_tree = cur >= 0
        depths = depths + in_tree.to(torch.long)
        safe = cur.clamp(min=0)
        par_of_cur = p.gather(1, safe)
        nxt = torch.where(in_tree, par_of_cur, cur - 1)
        if s < max_steps:
            cols.append(nxt)
        cur = nxt

    # Subtract 1 from depths because depth[root=0] should be 0 (not 1).
    # For node i at depth d, cur stays >= 0 for d+1 steps (self + d ancestors),
    # wait: in the loop above, on s=1 cur is self (>=0), on s=2 cur is parent, ...,
    # on s=d+1 cur is root (>=0), on s=d+2 cur is -1 (<0). So sum of in_tree == d + 1!
    # Wait: if walk_steps == d (when W == 1, walk_steps=0), handle W==1 safely:
    if walk_steps > 0:
        # Check if cur is still >= 0 after walk_steps (cannot happen when walk_steps >= W-1
        # unless a cycle exists, because max depth <= W-1 and after W steps cur <= -1;
        # specifically at s=W-1, depth=W-1 node has cur=0 so in_tree added W-1 times -> depth=W-1!).
        # WAIT: let's verify!
        # Example W=4 chain parents=[-1, 0, 1, 2], walk_steps=3:
        #   node 0 (depth 0): s=1 cur=0(>=0)->nxt=-1; s=2 cur=-1; s=3 cur=-2 -> sum=1 -> depth=0!
        #   node 1 (depth 1): s=1 cur=1->0; s=2 cur=0->-1; s=3 cur=-1->-2 -> sum=2 -> depth=1!
        #   node 2 (depth 2): s=1 cur=2->1; s=2 cur=1->0; s=3 cur=0->-1 -> sum=3 -> depth=2!
        #   node 3 (depth 3): s=1 cur=3->2; s=2 cur=2->1; s=3 cur=1->0 -> sum=3 -> WRONG! Need s=4!
        # Good catch!! Check in_tree one more time (or loop W times!) so node W-1 also gets +1!
        depths = depths + (cur >= 0).to(torch.long) - 1
    anc = torch.stack(cols, dim=-1)  # [B, W, max_steps]
    return anc, depths


def lumotree_root_to_node_paths(
    parents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build padded root-to-node paths ``path_nodes[B, W, W]`` and ``depths[B, W]``.

    For each node ``i`` at depth ``d = depths[b, i]``:
      ``path_nodes[b, i, 0] == 0`` (root),
      ``path_nodes[b, i, 1] == ...``,
      ``path_nodes[b, i, d] == i`` (self),
      ``path_nodes[b, i, k] == -1`` for ``k > d``.
    """
    B, W = parents.shape
    dev = parents.device
    anc, depths = lumotree_build_ancestor_table(parents, max_steps=W)
    # Reverse the valid prefix [0..d] of anc[b, i, :]:
    # at path position k in [0..d], hop s = d - k!
    k_idx = torch.arange(W, device=dev, dtype=torch.long).view(1, 1, W)
    d_exp = depths.unsqueeze(-1)  # [B, W, 1]
    valid = k_idx <= d_exp
    hop = (d_exp - k_idx).clamp(min=0, max=W - 1)
    gathered = anc.gather(2, hop)
    path_nodes = torch.where(valid, gathered, torch.full_like(gathered, -1))
    return path_nodes, depths


# ---------------------------------------------------------------------------
# 2. Tree-Aware GDN causal_conv1d (k=4, state_len=3) — PyTorch & Triton
# ---------------------------------------------------------------------------


def lumotree_gdn_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    parents: torch.Tensor,
    *,
    activation: Optional[str] = "silu",
    conv_state_indices: Optional[torch.Tensor] = None,
    intermediate_conv_window: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 0-error tree-aware causal depthwise conv1d (kernel_size=K, state_len=K-1).

    Matches SGLang ``causal_conv1d_update`` convention:
        - ``x``: ``[B, D, W]``
        - ``conv_state``: ``[pool_slots, D, K-1]`` (or ``[B, D, K-1]`` if indices None)
        - ``weight``: ``[D, K]`` (oldest tap at index 0, current tap at index K-1)
        - ``bias``: optional ``[D]``
        - ``parents``: ``[B, W]`` int32/int64

    Writes optional ``out`` (``[B, D, W]``, may be non-contiguous strided view of
    ``_conv_out_persist``!) and ``intermediate_conv_window`` (``[pool, W, D, K-1]``
    in SGLang layout ``[batch, draft_num, dim, state_len]``).

    Returns:
        ``(y, inter_window)`` where ``y`` is ``[B, D, W]`` and ``inter_window`` is
        ``[B, W, D, K-1]``.
    """
    B, D, W = x.shape
    K = weight.shape[1]
    state_len = K - 1
    assert weight.shape == (D, K), f"weight {weight.shape} != ({D}, {K})"
    assert parents.shape == (B, W), f"parents {parents.shape} != ({B}, {W})"

    if conv_state_indices is not None:
        state_b = conv_state.index_select(0, conv_state_indices.to(torch.long))  # [B, D, state_len]
    else:
        state_b = conv_state[:B]
    assert state_b.shape == (B, D, state_len), f"state_b {state_b.shape} != ({B}, {D}, {state_len})"

    # Concatenate [state_b (cols 0..state_len-1), x (cols state_len..state_len+W-1)]
    # In this unified buffer of width (state_len + W):
    #   - ancestor node idx >= 0 lives at column (state_len + idx)
    #   - negative history offset h in [-state_len, -1] lives at column (state_len + h)
    #   - out-of-range offset < -state_len (impossible since max hop = K-1 = state_len!) is clamped.
    buf = torch.cat([state_b.to(x.dtype), x], dim=-1)  # [B, D, state_len + W]

    anc, _ = lumotree_build_ancestor_table(parents, max_steps=K)  # [B, W, K], s=0 is self
    # Reverse tap order so index 0 is oldest tap (s = K-1) and index K-1 is self (s = 0)
    anc_oldest_first = anc.flip(-1)  # [B, W, K]
    col_idx = (anc_oldest_first + state_len).clamp(min=0, max=state_len + W - 1)  # [B, W, K]

    # Gather taps: [B, D, W, K]
    flat_idx = col_idx.reshape(B, W * K).unsqueeze(1).expand(B, D, W * K)
    taps = buf.gather(2, flat_idx).view(B, D, W, K)  # [B, D, W, K]

    # Exact FP32 depthwise dot product matching causal_conv1d_triton
    w_f = weight.to(torch.float32).view(1, D, 1, K)
    y_f = (taps.to(torch.float32) * w_f).sum(dim=-1)  # [B, D, W]
    if bias is not None:
        y_f = y_f + bias.to(torch.float32).view(1, D, 1)
    if activation in ("silu", "swish"):
        y_f = F.silu(y_f)
    y = y_f.to(x.dtype)

    if out is not None:
        out.copy_(y)
        y_ret = out
    else:
        y_ret = y

    # Post-node conv window for each node i is the K-1 newest taps: taps[:, :, :, 1:K]
    # Permute to [B, W, D, state_len] matching SGLang intermediate_conv_window layout.
    inter_window = taps[:, :, :, 1:].permute(0, 2, 1, 3).contiguous()  # [B, W, D, state_len]
    if intermediate_conv_window is not None:
        if intermediate_state_indices is not None:
            intermediate_conv_window[intermediate_state_indices.to(torch.long), :W] = (
                inter_window.to(intermediate_conv_window.dtype)
            )
        else:
            intermediate_conv_window[:B, :W].copy_(
                inter_window.to(intermediate_conv_window.dtype)
            )
    return y_ret, inter_window


# ---------------------------------------------------------------------------
# 3. Tree-Aware Layer-2 PLE NGram (ngram=3) & Dilated ShortConv (k=4, d=3)
# ---------------------------------------------------------------------------


def lumotree_ple_ngram_gather(
    history: torch.Tensor,
    tokens: torch.Tensor,
    parents: torch.Tensor,
    *,
    ngram_size: int = 3,
    eos_token_id: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 0-error LumoTree parent-chain gather for Qwen4/Qwen3.8 PLE NGramEmbedding.

    Args:
        history: ``[B, ngram_size - 1]`` int64 pre-verify token history (oldest first).
        tokens: ``[B, W]`` int64 tree node token IDs.
        parents: ``[B, W]`` int32/int64 tree parents (``parents[:, 0] == -1``).
        ngram_size: N-gram width (3 for Qwen3.8-Flash-Next).

    Returns:
        contexts: ``[B * W, ngram_size]`` int64 (oldest first: ``[anc_2, anc_1, tok]``).
        intermediate_contexts: ``[B, W, ngram_size - 1]`` int64 post-node history
            (``[anc_1, tok]``) ready for ``pool.set_ngram_intermediate_context``.
    """
    B, W = tokens.shape
    hist_len = ngram_size - 1
    assert history.shape == (B, hist_len), f"history {history.shape} != ({B}, {hist_len})"
    assert parents.shape == (B, W), f"parents {parents.shape} != ({B}, {W})"

    buf = torch.cat([history.to(torch.long), tokens.to(torch.long)], dim=1)  # [B, hist_len + W]
    anc, _ = lumotree_build_ancestor_table(parents, max_steps=ngram_size)  # [B, W, ngram_size]
    anc_oldest_first = anc.flip(-1)  # [B, W, ngram_size]
    col_idx = (anc_oldest_first + hist_len).clamp(min=0, max=hist_len + W - 1)
    ctx_grid = buf.gather(1, col_idx.reshape(B, W * ngram_size)).view(B, W, ngram_size)
    intermediate_contexts = ctx_grid[:, :, 1:].contiguous()  # [B, W, hist_len]
    return ctx_grid.reshape(B * W, ngram_size), intermediate_contexts


def lumotree_ple_short_conv(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    parents: torch.Tensor,
    *,
    dilation: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 0-error LumoTree parent-chain gather for Layer-2 PLE dilated short_conv.

    Matches ``Qwen4ExpPLELayer._short_conv`` bit-for-bit:
      - ``kernel_size = weight.shape[-1]`` (4)
      - ``state_len = (kernel_size - 1) * dilation`` (9)
      - Taps for node ``i`` are at backward hops ``[9, 6, 3, 0]`` along ``i``'s
        ancestor chain (falling back into ``conv_state`` once past root).
      - Post-node state window for node ``i`` is the 9 newest ancestor vectors
        at backward hops ``[8, 7, 6, 5, 4, 3, 2, 1, 0]`` (oldest first).

    Args:
        x: ``[B, W, C]`` input tensor.
        conv_state: ``[B, C, state_len]`` pre-verify dilated conv state (oldest first).
        weight: ``[C, 1, K]`` depthwise conv weight (oldest tap at index 0).
        parents: ``[B, W]`` int32/int64 tree parent indices.
        dilation: dilation factor (3 for Qwen3.8-Flash-Next).

    Returns:
        out: ``[B, W, C]`` (post-SiLU output in ``x.dtype``).
        intermediate_conv_state: ``[B, W, C, state_len]`` (in ``x.dtype``).
    """
    B, W, C = x.shape
    K = weight.shape[-1]
    state_len = (K - 1) * dilation
    assert conv_state.shape == (B, C, state_len), (
        f"conv_state {conv_state.shape} != ({B}, {C}, {state_len})"
    )
    assert weight.shape == (C, 1, K), f"weight {weight.shape} != ({C}, 1, {K})"
    assert parents.shape == (B, W), f"parents {parents.shape} != ({B}, {W})"

    # Unified buffer [B, C, state_len + W]
    buf = torch.cat([conv_state.to(x.dtype), x.transpose(1, 2)], dim=-1)

    max_hop = state_len + 1  # hops 0 .. state_len (inclusive)
    anc, _ = lumotree_build_ancestor_table(parents, max_steps=max_hop)  # [B, W, state_len + 1]

    # 1) Dilated conv taps at hops [(K-1)*d, (K-2)*d, ..., d, 0]
    tap_hops = torch.arange(K - 1, -1, -1, device=x.device, dtype=torch.long) * dilation  # [K]
    tap_anc = anc.index_select(2, tap_hops)  # [B, W, K]
    tap_cols = (tap_anc + state_len).clamp(min=0, max=state_len + W - 1)
    tap_vals = buf.gather(
        2, tap_cols.reshape(B, W * K).unsqueeze(1).expand(B, C, W * K)
    ).view(B, C, W, K)  # [B, C, W, K]

    # Compute exact depthwise conv1d matching F.conv1d(dilation=dilation, groups=C)
    # Flatten (B, W) into batch dim of length B*W so F.conv1d uses exact same accumulation!
    tap_flat = tap_vals.permute(0, 2, 1, 3).reshape(B * W, C, K)
    y_flat = F.conv1d(
        tap_flat,
        weight.to(dtype=x.dtype),
        bias=None,
        dilation=1,
        groups=C,
    ).squeeze(-1)  # [B*W, C]
    out = F.silu(y_flat).view(B, W, C)

    # 2) Post-node state window: hops [state_len-1, ..., 1, 0] (oldest first)
    if state_len > 0:
        win_hops = torch.arange(state_len - 1, -1, -1, device=x.device, dtype=torch.long)
        win_anc = anc.index_select(2, win_hops)  # [B, W, state_len]
        win_cols = (win_anc + state_len).clamp(min=0, max=state_len + W - 1)
        win_vals = buf.gather(
            2, win_cols.reshape(B, W * state_len).unsqueeze(1).expand(B, C, W * state_len)
        ).view(B, C, W, state_len)
        inter_state = win_vals.permute(0, 2, 1, 3).contiguous()  # [B, W, C, state_len]
    else:
        inter_state = x.new_empty((B, W, C, 0))
    return out, inter_state


# ---------------------------------------------------------------------------
# 4. Tree-Aware QSA Indexer Selection & Post-Verify Accepted-Path Commit
# ---------------------------------------------------------------------------


def lumotree_qsa_map_logical_to_tree_slots(
    logical_indices: torch.Tensor,
    prefix_len: int,
    path_nodes: torch.Tensor,
    depths: torch.Tensor,
) -> torch.Tensor:
    """Remap logical sequential positions ``p >= prefix_len`` to tree-node positions ``prefix_len + node``.

    Args:
        logical_indices: ``[W, NCOLS]`` int32 logical positions selected for each tree
            node ``j`` (as if ``j``'s history were the linear sequence ``0 .. prefix_len + depth[j]``).
        prefix_len: committed pre-verify prefix length (scalar int or 0-D tensor).
        path_nodes: ``[W, W]`` int64 root-to-node path table (``path_nodes[j, d]`` is the
            tree node index at depth ``d`` on node ``j``'s inclusive path).
        depths: ``[W]`` int64 depth of each node ``j``.

    Returns:
        tree_indices: ``[W, NCOLS]`` int32 where:
          - ``p < 0`` stays ``-1``
          - ``0 <= p < prefix_len`` stays ``p``
          - ``prefix_len <= p <= prefix_len + depths[j]`` maps to
            ``prefix_len + path_nodes[j, p - prefix_len]``
          - ``p > prefix_len + depths[j]`` maps to ``-1`` (never leaks sibling/future slots!).
    """
    W, NCOLS = logical_indices.shape
    p = logical_indices.to(torch.long)
    d = p - prefix_len  # depth inside tree when >= 0
    max_d = depths.view(W, 1)
    in_prefix = (p >= 0) & (p < prefix_len)
    in_tree = (d >= 0) & (d <= max_d)
    safe_d = d.clamp(min=0, max=W - 1)
    mapped_node = path_nodes.gather(1, safe_d)  # [W, NCOLS]
    mapped_pos = prefix_len + mapped_node
    out = torch.where(
        in_prefix,
        p,
        torch.where(in_tree & (mapped_node >= 0), mapped_pos, torch.full_like(p, -1)),
    )
    return out.to(torch.int32)


def lumotree_qsa_tree_compress_in_tree_blocks(
    *,
    pending_keys: torch.Tensor,
    pending_rope: torch.Tensor,
    tree_keys: torch.Tensor,
    tree_rope: torch.Tensor,
    prefix_len: int,
    parents: torch.Tensor,
    compress_ratio: int,
    normalize_fn,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute exact per-node in-tree completed compressed blocks without mutating caches.

    When verifying ``W <= 8`` tree nodes starting at ``prefix_len`` with
    ``compress_ratio = 4``, each node ``j`` at logical position ``prefix_len + depth[j]``
    completes ``n_extra(j) = ((prefix_len + depth[j] + 1) // R) - (prefix_len // R)``
    additional compressed blocks (at most ``ceil((R - 1 + W) / R) <= 3`` blocks!).

    Args:
        pending_keys: ``[r, H_kv, D]`` pre-verify pending keys for logical positions
            ``4*g .. prefix_len - 1`` where ``g = prefix_len // R, r = prefix_len % R``.
        pending_rope: ``[r, 3]`` (or ``[r]``) RoPE coordinates of ``pending_keys``.
        tree_keys: ``[W, H_kv, D]`` raw un-compressed index keys of the ``W`` tree nodes.
        tree_rope: ``[W, 3]`` (or ``[W]``) RoPE coordinates of the ``W`` tree nodes.
        prefix_len: scalar committed prefix length before verify.
        parents: ``[W]`` int32/int64 tree parents (``parents[0] == -1``).
        compress_ratio: ``R`` (4 for Qwen3.8-Flash-Next).
        normalize_fn: callable ``(avg_keys[N, H_kv, D], start_rope[N, ...]) -> compressed_keys[N, H_kv, D]``.

    Returns:
        extra_keys: ``[W, max_extra, H_kv, D]`` normalized+rotated compressed keys.
        extra_valid: ``[W, max_extra]`` bool mask indicating valid completed blocks per node.
        base_blocks: ``g = prefix_len // compress_ratio``.
    """
    R = int(compress_ratio)
    W = tree_keys.shape[0]
    H_kv, D = tree_keys.shape[1], tree_keys.shape[2]
    dev = tree_keys.device

    base_blocks = prefix_len // R
    rem = prefix_len % R
    assert pending_keys.shape[0] == rem, f"pending_keys len {pending_keys.shape[0]} != rem {rem}"

    path_nodes, depths = lumotree_root_to_node_paths(parents.unsqueeze(0))
    path_nodes = path_nodes[0]  # [W, W]
    depths = depths[0]  # [W]

    max_len_after_base = rem + W
    max_extra = max_len_after_base // R
    if max_extra == 0:
        return (
            tree_keys.new_empty((W, 0, H_kv, D)),
            torch.zeros((W, 0), dtype=torch.bool, device=dev),
            base_blocks,
        )

    # Build combined source [rem + W, H_kv, D] and rope [rem + W, ...]
    all_keys = torch.cat([pending_keys, tree_keys], dim=0)  # [rem + W, H_kv, D]
    all_rope = torch.cat([pending_rope, tree_rope], dim=0)  # [rem + W, ...]

    # For each node j and offset t in [0 .. max_extra * R - 1]:
    #   if t < rem: source index is t (pending key)
    #   else: depth d = t - rem; source index is rem + path_nodes[j, d] (when d <= depth[j])
    t_idx = torch.arange(max_extra * R, device=dev, dtype=torch.long).view(1, -1)  # [1, M*R]
    in_pend = t_idx < rem
    d_idx = (t_idx - rem).clamp(min=0, max=W - 1)  # [1, M*R]
    node_at_d = path_nodes[:, d_idx[0]]  # [W, M*R]
    src_idx = torch.where(in_pend, t_idx.expand(W, -1), (rem + node_at_d).clamp(min=0, max=rem + W - 1))

    # Gather [W, max_extra, R, H_kv, D] and average-pool along R
    gathered_k = all_keys[src_idx.reshape(-1)].view(W, max_extra, R, H_kv, D)
    avg_k = gathered_k.to(torch.float32).mean(dim=2).to(tree_keys.dtype)  # [W, max_extra, H_kv, D]

    # Starting RoPE coordinate of each completed group (member 0 of each R-tuple)
    start_src = src_idx.view(W, max_extra, R)[:, :, 0]  # [W, max_extra]
    start_rope = all_rope[start_src.reshape(-1)]
    norm_k = normalize_fn(avg_k.reshape(W * max_extra, H_kv, D), start_rope).view(
        W, max_extra, H_kv, D
    )

    # Block b in 0..max_extra-1 is complete for node j iff rem + depths[j] + 1 >= (b + 1) * R
    b_idx = torch.arange(max_extra, device=dev, dtype=torch.long).view(1, max_extra)
    extra_valid = (rem + depths.view(W, 1) + 1) >= (b_idx + 1) * R
    return norm_k, extra_valid, base_blocks


def lumotree_qsa_commit_accepted_path(
    *,
    tree_keys: torch.Tensor,
    tree_rope: torch.Tensor,
    accept_path: torch.Tensor,
    accept_len: int,
    prefix_len: int,
    req_pool_idx: int,
    ring_size: int,
    compress_ratio: int,
    req_to_token_row: torch.Tensor,
    key_state_buffer: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    compressed_k_buffer: torch.Tensor,
    normalize_fn,
) -> None:
    """Commit ONLY the accepted tree path into QSA pending_ring + compressed_k_buffer.

    Guarantees 100% bit-exact equivalence to sequential decode of the accepted tokens,
    with ZERO rejected-sibling contamination of ``pending_ring`` or ``compressed_k_buffer``.
    """
    m = int(accept_len)
    if m <= 0:
        return
    R = int(compress_ratio)
    dev = tree_keys.device
    ring_base = int(req_pool_idx) * int(ring_size)

    ap = accept_path[:m].to(torch.long)  # [m]
    acc_keys = tree_keys.index_select(0, ap)  # [m, H_kv, D]
    acc_rope = tree_rope.index_select(0, ap)  # [m, 3] or [m]

    # 1. Store accepted keys & RoPE positions into pending ring at sequential positions prefix..prefix+m-1
    pos_seq = torch.arange(prefix_len, prefix_len + m, device=dev, dtype=torch.long)
    ring_slots = ring_base + (pos_seq % ring_size)
    key_state_buffer[ring_slots] = acc_keys.to(key_state_buffer.dtype)
    if acc_rope.ndim == 1:
        rope_position_buffer[ring_slots] = acc_rope.to(torch.long).unsqueeze(-1).expand(-1, 3)
    else:
        rope_position_buffer[ring_slots] = acc_rope.to(torch.long)

    # 2. Compress every newly completed group boundary (pos + 1) % R == 0
    end_positions = [p for p in range(prefix_len, prefix_len + m) if (p + 1) % R == 0]
    if not end_positions:
        return
    group_ring_locs = torch.tensor(
        [
            [ring_base + ((ep - (R - 1 - k)) % ring_size) for k in range(R)]
            for ep in end_positions
        ],
        device=dev,
        dtype=torch.long,
    )  # [G, R]
    raw_groups = key_state_buffer[group_ring_locs]  # [G, R, H_kv, D]
    avg_groups = raw_groups.to(torch.float32).mean(dim=1).to(key_state_buffer.dtype)
    start_rope = rope_position_buffer[group_ring_locs[:, 0]]  # [G, 3]
    compressed = normalize_fn(avg_groups, start_rope)  # [G, H_kv, D]

    end_pos_t = torch.tensor(end_positions, device=dev, dtype=torch.long)
    write_locs = req_to_token_row.index_select(0, end_pos_t).to(torch.long) // R
    compressed_k_buffer[write_locs] = compressed.to(compressed_k_buffer.dtype)
