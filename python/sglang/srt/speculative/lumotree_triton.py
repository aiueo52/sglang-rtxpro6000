# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""SM120 Triton kernels for Hyperburst v6 Step 2 (LumoTree GDN conv1d, PLE, QSA Tree, Tree RS).

All kernels operate on arbitrary tree topologies of budget ``W <= 8`` (``B = 1``)
with fixed-address CUDA-graph-safe buffers and zero per-node GDN state snapshots.
"""

from __future__ import annotations

import functools
import math
import os
from typing import FrozenSet, Optional, Tuple

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 0. Step 2 Feature Flags (orthogonal env switches; all default OFF on normal)
# ---------------------------------------------------------------------------


def _env_bool(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in (
        "",
        "0",
        "false",
        "off",
        "none",
    )


def gdn_tree_wy_enabled() -> bool:
    return _env_bool("SGLANG_GDN_TREE_WY", "0")


def lumotree_ple_enabled() -> bool:
    return _env_bool("SGLANG_LUMOTREE_PLE", "0")


def graft_hybrid_tree_enabled() -> bool:
    # Safety guard: dynamic multi-branch tree drafting requires tree-aware GDN + PLE + QSA verify!
    return (
        _env_bool("SGLANG_GRAFT_HYBRID_TREE", "0")
        and gdn_tree_wy_enabled()
        and lumotree_ple_enabled()
    )


@functools.lru_cache(maxsize=4)
def _parse_dynamic_tree_widths(raw: str) -> FrozenSet[int]:
    out = set()
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        v = int(s)
        if 2 <= v <= 8:
            out.add(v)
    return frozenset(out)


def dynamic_tree_widths() -> FrozenSet[int]:
    return _parse_dynamic_tree_widths(os.environ.get("SGLANG_DYNAMIC_TREE_W", "4,8"))


def tree_branch_p_hi() -> float:
    return float(os.environ.get("SGLANG_TREE_BRANCH_P_HI", "0.58"))


def graft_prune_tau() -> float:
    return float(os.environ.get("SGLANG_GRAFT_PRUNE_TAU", "0.06"))


def is_lumotree_verify_width(bs: int, W: int) -> bool:
    return (
        bs == 1
        and W in dynamic_tree_widths()
        and (gdn_tree_wy_enabled() or lumotree_ple_enabled())
    )


# ---------------------------------------------------------------------------
# 1. Single-CTA Tree Metadata Builder (shared across GDN, PLE, and QSA)
# ---------------------------------------------------------------------------


@triton.jit
def _lumotree_build_metadata_kernel(
    parents_ptr,          # [W] int32, parents[0] == -1, parents[j] < j for j > 0
    prefix_len_ptr,       # [1] int32 (seq_lens[0] before verify)
    req_pool_idx_ptr,     # [1] int32 (req_pool_indices[0])
    # Outputs (fixed-address graph buffers)
    depths_ptr,           # [W] int32
    paths_ptr,            # [W, W] int32 (-1 padded)
    anc_k3_ptr,           # [W, 3] int32 (3 strict ancestors: [p3, p2, p1], <0 -> state_len + anc)
    anc_ple9_ptr,         # [W, 9] int32 (9 strict ancestors: [p9..p1], <0 -> 9 + anc)
    positions_ptr,        # [W] int32 (prefix + depth[j])
    seq_lens_ptr,         # [W] int32 (prefix + depth[j] + 1)
    attn_seq_lens_ptr,    # [W] int32 (prefix + W) -- safe upper bound for remapped tree slots
    prefix_comp_lens_ptr, # [W] int32 (prefix // RATIO)
    eff_comp_lens_ptr,    # [W] int32 ((prefix + depth[j] + 1) // RATIO)
    extra_group_locs_ptr, # [W * 2, RATIO] int32 (indices into 16-slot scratch: 0..3 prefix tail, 4..4+W-1 tree)
    extra_valid_ptr,      # [W, 2] int32 (0/1)
    prefix_tail_ring_ptr, # [RATIO] int32 (ring slots for prefix tail [4*g + 0..RATIO-1])
    stride_paths: tl.constexpr,
    W: tl.constexpr,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
):
    # Single-program serial builder over tiny W <= 8 (costs ~1 us, zero host sync).
    P = tl.load(prefix_len_ptr).to(tl.int32)
    req = tl.load(req_pool_idx_ptr).to(tl.int32)
    g = P // RATIO
    r = P - g * RATIO  # P % RATIO in [0, RATIO-1]
    base_pos = g * RATIO

    for m in tl.static_range(RATIO):
        p_m = tl.maximum(base_pos + m, 0)
        slot = req * RING + (p_m % RING)
        tl.store(prefix_tail_ring_ptr + m, slot)

    # First pass: depths and root-to-node paths (topological order j = 0..W-1).
    for j in range(W):
        p = tl.load(parents_ptr + j)
        if j == 0 or p < 0:
            d = 0
            tl.store(depths_ptr + j, 0)
            tl.store(paths_ptr + j * stride_paths + 0, j)
            for k in range(1, W):
                tl.store(paths_ptr + j * stride_paths + k, -1)
        else:
            pd = tl.load(depths_ptr + p)
            d = pd + 1
            tl.store(depths_ptr + j, d)
            for k in range(W):
                val = tl.load(paths_ptr + p * stride_paths + k)
                val = tl.where(k == d, j, val)
                tl.store(paths_ptr + j * stride_paths + k, val)

        tl.store(positions_ptr + j, P + d)
        tl.store(seq_lens_ptr + j, P + d + 1)
        tl.store(attn_seq_lens_ptr + j, P + W)
        tl.store(prefix_comp_lens_ptr + j, g)
        eff_b = (P + d + 1) // RATIO
        tl.store(eff_comp_lens_ptr + j, eff_b)

        # Build 3 strict ancestors [p3, p2, p1] for GDN conv1d (k=4, state_len=3)
        cur = p
        hist_step = 0
        for s in range(3):
            # Fill from right to left: col = 2 - s
            col = 2 - s
            if cur >= 0:
                tl.store(anc_k3_ptr + j * 3 + col, cur)
                cur = tl.load(parents_ptr + cur)
            else:
                hist_step += 1
                tl.store(anc_k3_ptr + j * 3 + col, -hist_step)

        # Build 9 strict ancestors [p9..p1] for PLE short_conv (k=4, d=3, state_len=9)
        cur9 = p
        hist9 = 0
        for s in range(9):
            col9 = 8 - s
            if cur9 >= 0:
                tl.store(anc_ple9_ptr + j * 9 + col9, cur9)
                cur9 = tl.load(parents_ptr + cur9)
            else:
                hist9 += 1
                tl.store(anc_ple9_ptr + j * 9 + col9, -hist9)

        # Extra compressed QSA blocks b in {0, 1}
        n_extra = eff_b - g
        for b in tl.static_range(2):
            is_v = 1 if b < n_extra else 0
            tl.store(extra_valid_ptr + j * 2 + b, is_v)
            blk_start = (g + b) * RATIO
            row_idx = j * 2 + b
            for m in tl.static_range(RATIO):
                tok_pos = blk_start + m
                if is_v == 1:
                    if tok_pos < P:
                        # Prefix tail slot m (relative to base_pos = 4*g)
                        src_slot = tok_pos - base_pos
                    else:
                        u = tl.load(paths_ptr + j * stride_paths + (tok_pos - P))
                        u = tl.maximum(u, 0)
                        src_slot = RATIO + u
                else:
                    src_slot = 0
                tl.store(extra_group_locs_ptr + row_idx * RATIO + m, src_slot)


class LumoTreeVerifyWorkspace:
    """Fixed-address CUDA-graph-safe buffers for ``bs=1, W<=8`` tree verify."""

    def __init__(
        self,
        *,
        max_w: int = 8,
        compress_ratio: int = 4,
        ring_size: int = 16,
        qsa_layer_ids: Tuple[int, ...] = (),
        qsa_index_head_dim: int = 128,
        qsa_state_dtype: torch.dtype = torch.bfloat16,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        self.max_w = int(max_w)
        self.compress_ratio = int(compress_ratio)
        self.ring_size = int(ring_size)
        self.device = device
        W = self.max_w
        R = self.compress_ratio

        self.parents = torch.arange(-1, W - 1, dtype=torch.int32, device=device)
        self.depths = torch.arange(0, W, dtype=torch.int32, device=device)
        self.paths = torch.full((W, W), -1, dtype=torch.int32, device=device)
        self.anc_k3 = torch.zeros((W, 3), dtype=torch.int32, device=device)
        self.anc_ple9 = torch.zeros((W, 9), dtype=torch.int32, device=device)
        self.positions = torch.zeros((W,), dtype=torch.int32, device=device)
        self.seq_lens = torch.ones((W,), dtype=torch.int32, device=device)
        self.attn_seq_lens = torch.full((W,), W, dtype=torch.int32, device=device)
        self.prefix_comp_lens = torch.zeros((W,), dtype=torch.int32, device=device)
        self.eff_comp_lens = torch.zeros((W,), dtype=torch.int32, device=device)
        self.extra_group_locs = torch.zeros((W * 2, R), dtype=torch.int32, device=device)
        self.extra_valid = torch.zeros((W, 2), dtype=torch.int32, device=device)
        self.prefix_tail_ring = torch.zeros((R,), dtype=torch.int32, device=device)

        # QSA per-layer tiny scratch: [R + W] slots (0..R-1 prefix tail, R..R+W-1 tree nodes)
        self.qsa_layer_slots = {int(lid): idx for idx, lid in enumerate(sorted(qsa_layer_ids))}
        n_qsa = max(1, len(self.qsa_layer_slots))
        scratch_slots = R + W
        self.qsa_tree_k_scratch = torch.zeros(
            (n_qsa, scratch_slots, qsa_index_head_dim),
            dtype=qsa_state_dtype,
            device=device,
        )
        self.qsa_tree_rope_scratch = torch.zeros(
            (scratch_slots, 3),
            dtype=torch.int64,
            device=device,
        )
        self.qsa_tree_comp_k_scratch = torch.zeros(
            (W * 2, qsa_index_head_dim),
            dtype=qsa_state_dtype,
            device=device,
        )
        self.qsa_node_cache_locs = torch.arange(
            R, R + W, dtype=torch.int64, device=device
        )
        self.qsa_extra_write_locs = torch.arange(
            0, W * 2, dtype=torch.int32, device=device
        )
        self.prefix_len_buf = torch.zeros((1,), dtype=torch.int32, device=device)
        self.req_pool_idx_buf = torch.zeros((1,), dtype=torch.int32, device=device)
        self.active_w: int = 0
        self.qsa_indexers: dict = {}
        # Pre-allocated fixed-address buffers for CUDA-graphed 0-sync side-stream QSA commit
        self.commit_accept_index = torch.zeros((W,), dtype=torch.int32, device=device)
        self.commit_accept_len = torch.ones((1,), dtype=torch.int32, device=device)
        self.commit_prefix_len = torch.zeros((1,), dtype=torch.int32, device=device)
        self.commit_req_pool_idx = torch.zeros((1,), dtype=torch.int32, device=device)
        self.commit_src_slots = torch.full((W,), -1, dtype=torch.int32, device=device)
        self.commit_dst_ring = torch.zeros((W,), dtype=torch.int32, device=device)
        self.commit_comp_group_locs = torch.zeros((2, R), dtype=torch.int32, device=device)
        self.commit_comp_write_locs = torch.zeros((2,), dtype=torch.int32, device=device)
        self._commit_ring_ptrs: Optional[torch.Tensor] = None
        self._commit_ring_key: Optional[tuple] = None
        self._commit_ring_stride: int = 0
        self._commit_graphs: dict = {}

    def stage_qsa_commit_inputs(
        self,
        *,
        req_pool_indices: torch.Tensor,
        prefix_len: torch.Tensor,
        accept_index: torch.Tensor,
        accept_lens: torch.Tensor,
        W: int,
    ) -> None:
        """Copy the 4 tiny commit inputs into fixed-address buffers on the caller stream."""
        w_copy = min(int(W), int(accept_index.shape[1]), self.max_w)
        try:
            from sglang.srt.model_executor.cuda_graph_buffer_registry import (
                _grouped_foreach_copy_,
            )

            _grouped_foreach_copy_(
                [
                    self.commit_accept_index[:w_copy],
                    self.commit_accept_len,
                    self.commit_prefix_len,
                    self.commit_req_pool_idx,
                ],
                [
                    accept_index[0, :w_copy],
                    accept_lens[:1],
                    prefix_len[:1],
                    req_pool_indices[:1],
                ],
            )
        except Exception:
            self.commit_accept_index[:w_copy].copy_(accept_index[0, :w_copy])
            self.commit_accept_len.copy_(accept_lens[:1])
            self.commit_prefix_len.copy_(prefix_len[:1])
            self.commit_req_pool_idx.copy_(req_pool_indices[:1])

    def register_qsa_indexer(self, indexer) -> int:
        lid = int(indexer.layer_id)
        if lid not in self.qsa_indexers:
            self.qsa_indexers[lid] = indexer
        return self.qsa_layer_slots[lid]

    def build_metadata(
        self,
        tree_parents: torch.Tensor,  # [W] or [1, W] int32
        prefix_len: torch.Tensor,    # [1] int32/int64
        req_pool_idx: torch.Tensor,  # [1] int32/int64
        W: int,
    ) -> None:
        assert W <= self.max_w, f"W={W} exceeds max_w={self.max_w}"
        p_flat = tree_parents.reshape(-1)
        if p_flat.data_ptr() != self.parents.data_ptr():
            self.parents[:W].copy_(p_flat[:W])
        self.prefix_len_buf[:1].copy_(prefix_len[:1])
        self.req_pool_idx_buf[:1].copy_(req_pool_idx[:1])
        self.active_w = int(W)
        _lumotree_build_metadata_kernel[(1,)](
            self.parents,
            self.prefix_len_buf,
            self.req_pool_idx_buf,
            self.depths,
            self.paths,
            self.anc_k3,
            self.anc_ple9,
            self.positions,
            self.seq_lens,
            self.attn_seq_lens,
            self.prefix_comp_lens,
            self.eff_comp_lens,
            self.extra_group_locs,
            self.extra_valid,
            self.prefix_tail_ring,
            stride_paths=self.paths.stride(0),
            W=W,
            RATIO=self.compress_ratio,
            RING=self.ring_size,
            num_warps=1,
        )


# ---------------------------------------------------------------------------
# 2. Fused SM120 Triton GDN Tree conv1d (k=4, state_len=3)
# ---------------------------------------------------------------------------


@triton.jit
def _lumotree_gdn_conv1d_kernel(
    x_ptr,             # [W, D] bf16/fp16 (token-major)
    conv_state_ptr,    # [pool_size, D, 3] bf16/fp16 (read-only!)
    cache_idx_ptr,     # [1] int32 (physical mamba slot)
    weight_ptr,        # [D, 4] bf16/fp16
    bias_ptr,          # [D] bf16/fp16 (dummy if not HAS_BIAS)
    anc_k3_ptr,        # [W, 3] int32 ([p3, p2, p1], <0 -> 3 + anc in conv_state)
    out_ptr,           # [W, D] bf16/fp16 (token-major, writes directly to _conv_out_persist[0])
    out_state_ptr,     # [W, D, 3] bf16/fp16 (non-overlapping per-node post-conv states)
    stride_xw,
    stride_cs_slot,
    stride_cs_d,
    stride_cs_k,
    stride_wd,
    stride_wk,
    stride_ow,
    stride_os_w,
    stride_os_d,
    stride_os_k,
    D,
    W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = offs_d < D

    slot = tl.load(cache_idx_ptr).to(tl.int64)
    # Guard against padding slot < 0
    valid_slot = slot >= 0
    safe_slot = tl.where(valid_slot, slot, 0)

    # Load weights [BLOCK_D] for taps 0, 1, 2, 3
    w0 = tl.load(weight_ptr + offs_d * stride_wd + 0 * stride_wk, mask=dmask, other=0.0).to(tl.float32)
    w1 = tl.load(weight_ptr + offs_d * stride_wd + 1 * stride_wk, mask=dmask, other=0.0).to(tl.float32)
    w2 = tl.load(weight_ptr + offs_d * stride_wd + 2 * stride_wk, mask=dmask, other=0.0).to(tl.float32)
    w3 = tl.load(weight_ptr + offs_d * stride_wd + 3 * stride_wk, mask=dmask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(bias_ptr + offs_d, mask=dmask, other=0.0).to(tl.float32)
    else:
        b = tl.zeros([BLOCK_D], dtype=tl.float32)

    # Load pre-tree conv state [BLOCK_D] for taps 0, 1, 2
    cs_base = conv_state_ptr + safe_slot * stride_cs_slot + offs_d * stride_cs_d
    s0 = tl.load(cs_base + 0 * stride_cs_k, mask=dmask & valid_slot, other=0.0).to(tl.float32)
    s1 = tl.load(cs_base + 1 * stride_cs_k, mask=dmask & valid_slot, other=0.0).to(tl.float32)
    s2 = tl.load(cs_base + 2 * stride_cs_k, mask=dmask & valid_slot, other=0.0).to(tl.float32)

    for j in range(W):
        a0 = tl.load(anc_k3_ptr + j * 3 + 0)
        a1 = tl.load(anc_k3_ptr + j * 3 + 1)
        a2 = tl.load(anc_k3_ptr + j * 3 + 2)

        # Tap 0 (3 steps before j)
        if a0 >= 0:
            t0 = tl.load(x_ptr + a0 * stride_xw + offs_d, mask=dmask, other=0.0).to(tl.float32)
        else:
            idx0 = 3 + a0  # 0, 1, or 2
            t0 = tl.where(idx0 == 0, s0, tl.where(idx0 == 1, s1, s2))

        # Tap 1 (2 steps before j)
        if a1 >= 0:
            t1 = tl.load(x_ptr + a1 * stride_xw + offs_d, mask=dmask, other=0.0).to(tl.float32)
        else:
            idx1 = 3 + a1
            t1 = tl.where(idx1 == 0, s0, tl.where(idx1 == 1, s1, s2))

        # Tap 2 (1 step before j)
        if a2 >= 0:
            t2 = tl.load(x_ptr + a2 * stride_xw + offs_d, mask=dmask, other=0.0).to(tl.float32)
        else:
            idx2 = 3 + a2
            t2 = tl.where(idx2 == 0, s0, tl.where(idx2 == 1, s1, s2))

        # Tap 3 (node j itself)
        t3 = tl.load(x_ptr + j * stride_xw + offs_d, mask=dmask, other=0.0).to(tl.float32)

        acc = t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3 + b
        if SILU:
            acc = acc * tl.sigmoid(acc)

        tl.store(out_ptr + j * stride_ow + offs_d, acc.to(out_ptr.dtype.element_ty), mask=dmask)

        # Post-node conv state is [t1, t2, t3]
        os_base = out_state_ptr + j * stride_os_w + offs_d * stride_os_d
        tl.store(os_base + 0 * stride_os_k, t1.to(out_state_ptr.dtype.element_ty), mask=dmask)
        tl.store(os_base + 1 * stride_os_k, t2.to(out_state_ptr.dtype.element_ty), mask=dmask)
        tl.store(os_base + 2 * stride_os_k, t3.to(out_state_ptr.dtype.element_ty), mask=dmask)


def lumotree_gdn_conv1d_triton(
    x: torch.Tensor,           # [W, D] bf16/fp16
    conv_states: torch.Tensor, # [pool_size, D, 3]
    cache_indices: torch.Tensor,  # [1] int32
    weight: torch.Tensor,      # [D, 4] or [D, 1, 4]
    bias: Optional[torch.Tensor],
    anc_k3: torch.Tensor,      # [W, 3] int32
    out: torch.Tensor,         # [W, D]
    out_state: torch.Tensor,   # [W, D, 3]
    activation: Optional[str] = "silu",
) -> torch.Tensor:
    W, D = x.shape
    w2d = weight.squeeze(1) if weight.ndim == 3 else weight
    assert w2d.shape == (D, 4), f"Expected weight [D, 4], got {tuple(w2d.shape)}"
    silu = activation in ("silu", "swish")
    has_bias = bias is not None
    b_arg = bias if has_bias else x[0]
    BLOCK_D = 64
    grid = (triton.cdiv(D, BLOCK_D),)
    _lumotree_gdn_conv1d_kernel[grid](
        x,
        conv_states,
        cache_indices,
        w2d,
        b_arg,
        anc_k3,
        out,
        out_state,
        x.stride(0),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        w2d.stride(0),
        w2d.stride(1),
        out.stride(0),
        out_state.stride(0),
        out_state.stride(1),
        out_state.stride(2),
        D,
        W=W,
        HAS_BIAS=has_bias,
        SILU=silu,
        BLOCK_D=BLOCK_D,
        num_warps=2,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Fused SM120 Triton PLE Dilated Short Conv (k=4, d=3, state_len=9)
# ---------------------------------------------------------------------------


@triton.jit
def _lumotree_ple_short_conv_kernel(
    x_ptr,           # [W, C] bf16/fp16
    state_ptr,       # [pool_size, C, 9] bf16/fp16 (read-only)
    state_idx_ptr,   # [1] int64/int32
    weight_ptr,      # [C, 4] bf16/fp16
    anc_ple9_ptr,    # [W, 9] int32 ([p9..p1], <0 -> 9 + anc in state)
    out_ptr,         # [W, C] bf16/fp16 (post-SiLU!)
    out_state_ptr,   # [W, C, 9] bf16/fp16 (per-node intermediate_conv_state)
    stride_xw,
    stride_s_slot,
    stride_s_c,
    stride_s_k,
    stride_wc,
    stride_wk,
    stride_ow,
    stride_os_w,
    stride_os_c,
    stride_os_k,
    C,
    W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = offs_c < C

    slot = tl.load(state_idx_ptr).to(tl.int64)
    valid_slot = slot >= 0
    safe_slot = tl.where(valid_slot, slot, 0)

    w0 = tl.load(weight_ptr + offs_c * stride_wc + 0 * stride_wk, mask=cmask, other=0.0).to(tl.float32)
    w1 = tl.load(weight_ptr + offs_c * stride_wc + 1 * stride_wk, mask=cmask, other=0.0).to(tl.float32)
    w2 = tl.load(weight_ptr + offs_c * stride_wc + 2 * stride_wk, mask=cmask, other=0.0).to(tl.float32)
    w3 = tl.load(weight_ptr + offs_c * stride_wc + 3 * stride_wk, mask=cmask, other=0.0).to(tl.float32)

    s_base = state_ptr + safe_slot * stride_s_slot + offs_c * stride_s_c

    for j in range(W):
        # Dilated k=4, d=3 taps are at offsets (-9, -6, -3, 0) -> anc_ple9 cols (0, 3, 6) + x[j].
        a0 = tl.load(anc_ple9_ptr + j * 9 + 0)
        a3 = tl.load(anc_ple9_ptr + j * 9 + 3)
        a6 = tl.load(anc_ple9_ptr + j * 9 + 6)

        if a0 >= 0:
            t0 = tl.load(x_ptr + a0 * stride_xw + offs_c, mask=cmask, other=0.0).to(tl.float32)
        else:
            t0 = tl.load(s_base + (9 + a0) * stride_s_k, mask=cmask & valid_slot, other=0.0).to(tl.float32)

        if a3 >= 0:
            t1 = tl.load(x_ptr + a3 * stride_xw + offs_c, mask=cmask, other=0.0).to(tl.float32)
        else:
            t1 = tl.load(s_base + (9 + a3) * stride_s_k, mask=cmask & valid_slot, other=0.0).to(tl.float32)

        if a6 >= 0:
            t2 = tl.load(x_ptr + a6 * stride_xw + offs_c, mask=cmask, other=0.0).to(tl.float32)
        else:
            t2 = tl.load(s_base + (9 + a6) * stride_s_k, mask=cmask & valid_slot, other=0.0).to(tl.float32)

        t3 = tl.load(x_ptr + j * stride_xw + offs_c, mask=cmask, other=0.0).to(tl.float32)

        acc = t0 * w0 + t1 * w1 + t2 * w2 + t3 * w3
        acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + j * stride_ow + offs_c, acc.to(out_ptr.dtype.element_ty), mask=cmask)

        # Store 9-tap post-node conv state: [anc[1], anc[2], ..., anc[8], x[j]]
        os_base = out_state_ptr + j * stride_os_w + offs_c * stride_os_c
        for s in tl.static_range(8):
            a_s = tl.load(anc_ple9_ptr + j * 9 + (s + 1))
            if a_s >= 0:
                val = tl.load(x_ptr + a_s * stride_xw + offs_c, mask=cmask, other=0.0)
            else:
                val = tl.load(s_base + (9 + a_s) * stride_s_k, mask=cmask & valid_slot, other=0.0)
            tl.store(os_base + s * stride_os_k, val.to(out_state_ptr.dtype.element_ty), mask=cmask)
        tl.store(os_base + 8 * stride_os_k, t3.to(out_state_ptr.dtype.element_ty), mask=cmask)


def lumotree_ple_short_conv_triton(
    x: torch.Tensor,          # [W, C]
    conv_state: torch.Tensor, # [pool_size, C, 9]
    state_indices: torch.Tensor,  # [1]
    weight: torch.Tensor,     # [C, 1, 4] or [C, 4]
    anc_ple9: torch.Tensor,   # [W, 9] int32
    intermediate_out: Optional[torch.Tensor] = None,  # [W, C, 9]
) -> torch.Tensor:
    W, C = x.shape
    w2d = weight.squeeze(1) if weight.ndim == 3 else weight
    assert w2d.shape == (C, 4), f"Expected PLE conv weight [C, 4], got {tuple(w2d.shape)}"
    out = torch.empty_like(x)
    if intermediate_out is None:
        intermediate_out = torch.empty((W, C, 9), dtype=conv_state.dtype, device=x.device)
    BLOCK_C = 128
    _lumotree_ple_short_conv_kernel[(triton.cdiv(C, BLOCK_C),)](
        x,
        conv_state,
        state_indices,
        w2d,
        anc_ple9,
        out,
        intermediate_out,
        x.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        w2d.stride(0),
        w2d.stride(1),
        out.stride(0),
        intermediate_out.stride(0),
        intermediate_out.stride(1),
        intermediate_out.stride(2),
        C,
        W=W,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 4. QSA Zero-Error Tree Indexer & TopK Remap Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _lumotree_qsa_copy_prefix_tail_kernel(
    ring_k_ptr,       # [ring_total, D] bf16
    ring_rope_ptr,    # [ring_total, 3] int64
    tail_slots_ptr,   # [RATIO] int32
    scratch_k_ptr,    # [R + W, D] bf16
    scratch_rope_ptr, # [R + W, 3] int64
    stride_rk,
    stride_sk,
    COPY_ROPE: tl.constexpr,
    RATIO: tl.constexpr,
    D: tl.constexpr,
):
    m = tl.program_id(0)
    slot = tl.load(tail_slots_ptr + m).to(tl.int64)
    offs_d = tl.arange(0, D)
    k_val = tl.load(ring_k_ptr + slot * stride_rk + offs_d)
    tl.store(scratch_k_ptr + m * stride_sk + offs_d, k_val)
    if COPY_ROPE:
        for a in tl.static_range(3):
            rp = tl.load(ring_rope_ptr + slot * 3 + a)
            tl.store(scratch_rope_ptr + m * 3 + a, rp)


@triton.jit
def _lumotree_qsa_score_extra_blocks_kernel(
    q_ptr,           # [W, H_pad, D] bf16
    comp_k_ptr,      # [W * 2, D] bf16 (produced by qsa_index_k_compress_store)
    logits_ptr,      # [W, max_model_len] fp32
    prefix_g_ptr,    # [W] int32 (prefix // RATIO)
    extra_valid_ptr, # [W, 2] int32
    stride_qw,
    stride_qh,
    stride_ck,
    stride_lw,
    inv_scale,
    max_keys,
    HEADS: tl.constexpr,
    HEADS_PAD: tl.constexpr,
    D: tl.constexpr,
    SKIP_LE_TOPK: tl.constexpr = 0,
):
    j = tl.program_id(0)
    g = tl.load(prefix_g_ptr + j)
    if SKIP_LE_TOPK > 0:
        if g + 2 <= SKIP_LE_TOPK:
            return
    offs_h = tl.arange(0, HEADS_PAD)
    offs_d = tl.arange(0, D)
    q = tl.load(
        q_ptr + j * stride_qw + offs_h[:, None] * stride_qh + offs_d[None, :],
        mask=offs_h[:, None] < HEADS,
        other=0.0,
    ).to(tl.float32)

    for b in tl.static_range(2):
        is_v = tl.load(extra_valid_ptr + j * 2 + b)
        col = g + b
        if (is_v != 0) & (col >= 0) & (col < max_keys):
            k = tl.load(comp_k_ptr + (j * 2 + b) * stride_ck + offs_d).to(tl.float32)
            dots = tl.sum(q * k[None, :], axis=1)
            dots = tl.where(offs_h < HEADS, tl.maximum(dots, 0.0), 0.0)
            score = tl.sum(dots, axis=0) * inv_scale
            tl.store(logits_ptr + j * stride_lw + col, score)


@triton.jit
def _lumotree_qsa_remap_topk_kernel(
    topk_ptr,       # [W, NCOLS] int32 (in-place remap)
    paths_ptr,      # [W, max_w] int32
    depths_ptr,     # [W] int32
    prefix_len_ptr, # [1] int32
    stride_tw,
    stride_pw,
    W: tl.constexpr,
    NCOLS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    j = tl.program_id(0)
    blk = tl.program_id(1)
    cols = blk * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = cols < NCOLS

    P = tl.load(prefix_len_ptr)
    d = tl.load(depths_ptr + j)
    pos = tl.load(topk_ptr + j * stride_tw + cols, mask=cmask, other=-1)

    in_tree = (pos >= P) & (pos <= P + d)
    rel = tl.where(in_tree, pos - P, 0)
    node_u = tl.load(paths_ptr + j * stride_pw + rel, mask=in_tree & cmask, other=-1)
    remapped = tl.where(
        pos < 0,
        -1,
        tl.where(
            pos < P,
            pos,
            tl.where(in_tree & (node_u >= 0), P + node_u, -1),
        ),
    )
    tl.store(topk_ptr + j * stride_tw + cols, remapped, mask=cmask)


def lumotree_qsa_copy_prefix_tail(
    ring_k: torch.Tensor,        # [slots, D]
    ring_rope: torch.Tensor,     # [slots, 3]
    tail_slots: torch.Tensor,    # [RATIO]
    scratch_k: torch.Tensor,     # [R + W, D]
    scratch_rope: torch.Tensor,  # [R + W, 3]
    copy_rope: bool,
    ratio: int = 4,
) -> None:
    D = scratch_k.shape[-1]
    _lumotree_qsa_copy_prefix_tail_kernel[(ratio,)](
        ring_k.view(ring_k.shape[0], D),
        ring_rope,
        tail_slots,
        scratch_k,
        scratch_rope,
        ring_k.view(ring_k.shape[0], D).stride(0),
        scratch_k.stride(0),
        COPY_ROPE=copy_rope,
        RATIO=ratio,
        D=D,
        num_warps=2,
    )


def lumotree_qsa_score_extra_blocks(
    q: torch.Tensor,           # [W, H_pad, D]
    comp_k: torch.Tensor,      # [W * 2, D]
    logits: torch.Tensor,      # [W, max_model_len]
    prefix_g: torch.Tensor,    # [W] int32
    extra_valid: torch.Tensor, # [W, 2] int32
    num_real_heads: int,
    score_scale: Optional[float] = None,
    skip_le_topk: int = 0,
) -> None:
    W = q.shape[0]
    D = q.shape[2]
    heads_pad = max(16, triton.next_power_of_2(num_real_heads))
    inv_scale = 1.0 / float(score_scale or math.sqrt(D))
    _lumotree_qsa_score_extra_blocks_kernel[(W,)](
        q,
        comp_k,
        logits,
        prefix_g,
        extra_valid,
        q.stride(0),
        q.stride(1),
        comp_k.stride(0),
        logits.stride(0),
        inv_scale,
        logits.shape[1],
        HEADS=num_real_heads,
        HEADS_PAD=heads_pad,
        D=D,
        SKIP_LE_TOPK=int(skip_le_topk),
        num_warps=4,
    )


def lumotree_qsa_remap_topk(
    topk_indices: torch.Tensor, # [W, NCOLS] int32 (mutated in-place)
    paths: torch.Tensor,        # [W, W] int32
    depths: torch.Tensor,       # [W] int32
    prefix_len: torch.Tensor,   # [1] int32
    W: int,
) -> torch.Tensor:
    NCOLS = topk_indices.shape[1]
    BLOCK_C = 1024
    grid = (W, triton.cdiv(NCOLS, BLOCK_C))
    _lumotree_qsa_remap_topk_kernel[grid](
        topk_indices,
        paths,
        depths,
        prefix_len,
        topk_indices.stride(0),
        paths.stride(0),
        W=W,
        NCOLS=NCOLS,
        BLOCK_C=BLOCK_C,
        num_warps=8,
    )
    return topk_indices


@triton.jit
def _lumotree_qsa_commit_plan_kernel(
    accept_index_ptr,  # [max_depth] int32
    accept_len_ptr,    # [1] int32
    prefix_len_ptr,    # [1] int32 (pre-verify seq_len)
    req_pool_idx_ptr,  # [1] int32
    req_to_token_ptr,  # [max_reqs, max_ctx] int32
    req_to_token_stride,
    # Outputs
    src_scratch_slots_ptr, # [W] int32 (RATIO + u, or -1 if skipped)
    dst_ring_slots_ptr,    # [W] int32 (req * RING + (P + t) % RING)
    comp_group_locs_ptr,   # [2, RATIO] int32 (scratch slots in [0, RATIO + W) of up to 2 completed groups)
    comp_write_locs_ptr,   # [2] int32 (compressed_k_buffer slots; 0 if inactive -> reserved slot 0)
    W: tl.constexpr,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
):
    acc_len = tl.load(accept_len_ptr)
    P = tl.load(prefix_len_ptr)
    req = tl.load(req_pool_idx_ptr).to(tl.int64)
    base_pos = (P // RATIO) * RATIO
    ring_start = tl.maximum(acc_len - RING, 0)
    n_comp = 0

    for b in tl.static_range(2):
        tl.store(comp_write_locs_ptr + b, 0)
        for m in tl.static_range(RATIO):
            tl.store(comp_group_locs_ptr + b * RATIO + m, 0)

    for t in range(W):
        if t < acc_len:
            u = tl.load(accept_index_ptr + t)
            pos = P + t
            if t >= ring_start:
                rslot = (req * RING + (pos % RING)).to(tl.int32)
                tl.store(src_scratch_slots_ptr + t, RATIO + u)
                tl.store(dst_ring_slots_ptr + t, rslot)
            else:
                tl.store(src_scratch_slots_ptr + t, -1)
                tl.store(dst_ring_slots_ptr + t, 0)
            if ((pos + 1) % RATIO == 0) & (n_comp < 2):
                kv_slot = tl.load(req_to_token_ptr + req * req_to_token_stride + pos).to(tl.int32)
                wloc = kv_slot // RATIO
                tl.store(comp_write_locs_ptr + n_comp, wloc)
                for m in tl.static_range(RATIO):
                    mp = pos - (RATIO - 1 - m)
                    if mp < P:
                        mslot = mp - base_pos
                    else:
                        mu = tl.load(accept_index_ptr + (mp - P))
                        mslot = RATIO + tl.maximum(mu, 0)
                    tl.store(comp_group_locs_ptr + n_comp * RATIO + m, mslot)
                n_comp += 1
        else:
            tl.store(src_scratch_slots_ptr + t, -1)
            tl.store(dst_ring_slots_ptr + t, 0)


@triton.jit
def _lumotree_qsa_commit_ring_copy_kernel(
    scratch_k_ptr,     # [R + W, D]
    scratch_rope_ptr,  # [R + W, 3]
    src_slots_ptr,     # [W] int32 (-1 skip)
    dst_ring_ptr,      # [W] int32
    ring_k_ptr,        # [ring_total, D]
    ring_rope_ptr,     # [ring_total, 3]
    stride_sk,
    stride_rk,
    COPY_ROPE: tl.constexpr,
    D: tl.constexpr,
):
    t = tl.program_id(0)
    src = tl.load(src_slots_ptr + t)
    if src < 0:
        return
    dst = tl.load(dst_ring_ptr + t).to(tl.int64)
    offs_d = tl.arange(0, D)
    val = tl.load(scratch_k_ptr + src.to(tl.int64) * stride_sk + offs_d)
    tl.store(ring_k_ptr + dst * stride_rk + offs_d, val)
    if COPY_ROPE:
        for a in tl.static_range(3):
            rp = tl.load(scratch_rope_ptr + src.to(tl.int64) * 3 + a)
            tl.store(ring_rope_ptr + dst * 3 + a, rp)


@triton.jit
def _lumotree_qsa_commit_ring_copy_all_layers_kernel(
    scratch_k_ptr,     # [N_QSA, R + W, D] as int16
    scratch_rope_ptr,  # [R + W, 3] int64
    src_slots_ptr,     # [W] int32 (-1 skip)
    dst_ring_ptr,      # [W] int32
    ring_k_ptrs_ptr,   # [N_QSA] int64 device pointers to each layer's ring_k (as int16)
    ring_rope_ptr,     # [ring_total, 3] int64
    stride_sl,         # scratch_k layer stride in int16 elements
    stride_sk,         # scratch_k row stride in int16 elements
    stride_rk,         # ring_k row stride in int16 elements
    D_WORDS: tl.constexpr,
):
    lid = tl.program_id(0)
    t = tl.program_id(1)
    src = tl.load(src_slots_ptr + t)
    if src < 0:
        return
    dst = tl.load(dst_ring_ptr + t).to(tl.int64)
    src64 = src.to(tl.int64)
    ring_k_ptr = tl.load(ring_k_ptrs_ptr + lid).to(tl.pointer_type(tl.int16))
    offs = tl.arange(0, D_WORDS)
    val = tl.load(scratch_k_ptr + lid.to(tl.int64) * stride_sl + src64 * stride_sk + offs)
    tl.store(ring_k_ptr + dst * stride_rk + offs, val)
    if lid == 0:
        for a in tl.static_range(3):
            rp = tl.load(scratch_rope_ptr + src64 * 3 + a)
            tl.store(ring_rope_ptr + dst * 3 + a, rp)


def lumotree_qsa_commit_accepted_path(
    *,
    ws: LumoTreeVerifyWorkspace,
    qsa_indexers: list,
    pool,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,  # [1]
    prefix_len: torch.Tensor,        # [1] pre-verify seq_len
    accept_index: torch.Tensor,      # [1, max_depth]
    accept_lens: torch.Tensor,       # [1]
    W: int,
    inputs_staged: bool = False,
    use_cuda_graph: bool = False,
    graph_stream: Optional[torch.cuda.Stream] = None,
) -> None:
    """Commit ONLY the accepted tree path into QSA pending ring & compressed K cache.

    Uses pre-allocated fixed-address buffers, a single all-layers ring-copy launch, and
    an optional per-width CUDA graph so the entire 12-layer QSA commit runs in 1 async
    replay on ``_recovery_stream`` (~0 us critical-path overhead on the main stream).
    """
    R = ws.compress_ratio
    if not inputs_staged:
        ws.stage_qsa_commit_inputs(
            req_pool_indices=req_pool_indices,
            prefix_len=prefix_len,
            accept_index=accept_index,
            accept_lens=accept_lens,
            W=W,
        )

    D = ws.qsa_tree_k_scratch.shape[-1]
    ordered_indexers = sorted(qsa_indexers, key=lambda ix: ws.qsa_layer_slots[int(ix.layer_id)])
    n_qsa = len(ordered_indexers)
    slots_contiguous = (
        n_qsa > 0
        and ws.qsa_tree_k_scratch.element_size() == 2
        and all(
            ws.qsa_layer_slots[int(ix.layer_id)] == i
            for i, ix in enumerate(ordered_indexers)
        )
    )
    if slots_contiguous:
        ring_bufs = [
            pool.get_qsa_key_state_buffer(ix.layer_id).view(-1, D)
            for ix in ordered_indexers
        ]
        rkey = tuple(int(b.data_ptr()) for b in ring_bufs)
        stride0 = int(ring_bufs[0].stride(0))
        if all(int(b.stride(0)) == stride0 and b.element_size() == 2 for b in ring_bufs):
            if ws._commit_ring_key != rkey:
                with torch.inference_mode(False):
                    ws._commit_ring_ptrs = torch.tensor(
                        list(rkey), dtype=torch.int64, device=ws.device
                    )
                ws._commit_ring_key = rkey
                ws._commit_ring_stride = stride0
        else:
            slots_contiguous = False

    def _run_commit_body() -> None:
        _lumotree_qsa_commit_plan_kernel[(1,)](
            ws.commit_accept_index,
            ws.commit_accept_len,
            ws.commit_prefix_len,
            ws.commit_req_pool_idx,
            req_to_token,
            req_to_token.stride(0),
            ws.commit_src_slots,
            ws.commit_dst_ring,
            ws.commit_comp_group_locs,
            ws.commit_comp_write_locs,
            W=W,
            RATIO=R,
            RING=ws.ring_size,
            num_warps=1,
        )
        if slots_contiguous and ws._commit_ring_ptrs is not None:
            sk_i16 = ws.qsa_tree_k_scratch.view(torch.int16)
            _lumotree_qsa_commit_ring_copy_all_layers_kernel[(n_qsa, W)](
                sk_i16,
                ws.qsa_tree_rope_scratch,
                ws.commit_src_slots,
                ws.commit_dst_ring,
                ws._commit_ring_ptrs,
                pool.qsa_rope_position_buffer,
                sk_i16.stride(0),
                sk_i16.stride(1),
                ws._commit_ring_stride,
                D_WORDS=D,
                num_warps=2,
            )
        else:
            for idx_i, indexer in enumerate(ordered_indexers):
                slot = ws.qsa_layer_slots[int(indexer.layer_id)]
                ring_k = pool.get_qsa_key_state_buffer(indexer.layer_id)
                ring_k_2d = ring_k.view(ring_k.shape[0], D)
                _lumotree_qsa_commit_ring_copy_kernel[(W,)](
                    ws.qsa_tree_k_scratch[slot],
                    ws.qsa_tree_rope_scratch,
                    ws.commit_src_slots,
                    ws.commit_dst_ring,
                    ring_k_2d,
                    pool.qsa_rope_position_buffer,
                    ws.qsa_tree_k_scratch[slot].stride(0),
                    ring_k_2d.stride(0),
                    COPY_ROPE=(idx_i == 0),
                    D=D,
                    num_warps=2,
                )
        for indexer in ordered_indexers:
            slot = ws.qsa_layer_slots[int(indexer.layer_id)]
            # Compress up to 2 completed groups directly from scratch (immune to RING < W;
            # inactive entries write reserved slot 0).
            if indexer._use_fused_compress(pool):
                indexer._fused_compress_store(
                    pool,
                    ws.commit_comp_group_locs,
                    ws.commit_comp_write_locs,
                    source_keys=ws.qsa_tree_k_scratch[slot],
                    source_rope=ws.qsa_tree_rope_scratch,
                )
            else:
                from sglang.srt.layers.attention.qsa.kernel import average_pool_qsa_keys

                key_groups = ws.qsa_tree_k_scratch[slot][
                    ws.commit_comp_group_locs.long()
                ].unsqueeze(2)
                pooled = average_pool_qsa_keys(key_groups)
                rope_pos = indexer._rope_from_matrix(
                    ws.qsa_tree_rope_scratch[ws.commit_comp_group_locs[:, 0].long()]
                )
                normed = indexer.normalize_compressed_keys(pooled, rope_pos)
                pool.set_qsa_compressed_k_buffer(
                    indexer.layer_id, ws.commit_comp_write_locs.long(), normed
                )

    if (
        use_cuda_graph
        and n_qsa > 0
        and prefix_len.is_cuda
        and not torch.cuda.is_current_stream_capturing()
        and all(ix._use_fused_compress(pool) for ix in ordered_indexers)
    ):
        gkey = (
            int(W),
            n_qsa,
            int(req_to_token.data_ptr()),
            int(ordered_indexers[0].rotary_emb.cos_sin_cache.data_ptr()),
            ws._commit_ring_key,
        )
        g = ws._commit_graphs.get(gkey)
        if g is not None:
            g.replay()
            return
        # First call for this width: execute live commit eagerly to warm-compile all
        # kernels AND commit this step, then capture a graph (capture only records,
        # never re-executes) for 1-replay zero-overhead execution on all future steps.
        _run_commit_body()
        try:
            cap_stream = graph_stream or torch.cuda.current_stream()
            cap_stream.synchronize()
            g_new = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                g_new,
                stream=cap_stream,
                capture_error_mode="thread_local",
            ):
                _run_commit_body()
            ws._commit_graphs[gkey] = g_new
        except Exception:
            pass
        return

    _run_commit_body()


# ---------------------------------------------------------------------------
# 5. Strictly-Dominating 100% Lossless Multi-Branch Tree RS (bs=1, W<=8)
# ---------------------------------------------------------------------------


@triton.jit
def _verify_tree_sampling_strict_sparse_kernel(
    cand_ptr,          # [W] int64
    next_tok_ptr,      # [W] int32
    next_sib_ptr,      # [W] int32
    tp_ptr,            # [W, KP] fp32
    ti_ptr,            # [W, KP] int64
    qp_ptr,            # [W, KQ] fp32
    qt_ptr,            # [W, KQ] int64
    u_coins_ptr,       # [W] fp32
    u_final_ptr,       # [1] fp32
    # Outputs
    predict_ptr,       # [W] int32
    accept_index_ptr,  # [MAX_DEPTH] int32
    accept_num_ptr,    # [1] int32
    W: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    KP: tl.constexpr,
    KP_PAD: tl.constexpr,
    KQ: tl.constexpr,
    KQ_PAD: tl.constexpr,
):
    """Zero-sync 1-CTA Triton implementation of strictly-dominating multi-branch Tree RS."""
    offs_p = tl.arange(0, KP_PAD)
    pmask = offs_p < KP
    offs_q = tl.arange(0, KQ_PAD)
    qmask = offs_q < KQ

    for j in range(W):
        tl.store(predict_ptr + j, 0)
    for k in range(MAX_DEPTH):
        tl.store(accept_index_ptr + k, 0 if k == 0 else -1)

    u_final = tl.load(u_final_ptr)
    cur = 0
    step = 0
    done = 0

    for _ in range(MAX_DEPTH):
        if done == 0:
            p_vals = tl.load(tp_ptr + cur * KP + offs_p, mask=pmask, other=0.0)
            p_ids = tl.load(ti_ptr + cur * KP + offs_p, mask=pmask, other=-1)
            orig_p = p_vals
            first_ch = tl.load(next_tok_ptr + cur)

            if (first_ch < 0) | (step >= MAX_DEPTH - 1):
                z = tl.sum(p_vals, axis=0)
                p_norm = tl.where(
                    z > 1e-12, p_vals / tl.maximum(z, 1e-12), tl.where(offs_p == 0, 1.0, 0.0)
                )
                cdf = tl.cumsum(p_norm, axis=0)
                hit = (cdf > u_final) & (p_norm > 0.0) & pmask
                fk = tl.min(tl.where(hit, offs_p, KP_PAD), axis=0)
                lk = tl.max(tl.where((p_norm > 0.0) & pmask, offs_p, 0), axis=0)
                pk = tl.where(fk < KP_PAD, fk, lk)
                bonus = tl.sum(tl.where(offs_p == pk, p_ids, 0), axis=0)
                tl.store(predict_ptr + cur, bonus.to(tl.int32))
                done = 1
            else:
                q_row_p = tl.load(qp_ptr + cur * KQ + offs_q, mask=qmask, other=0.0)
                q_row_t = tl.load(qt_ptr + cur * KQ + offs_q, mask=qmask, other=-1)
                q_sum = tl.sum(q_row_p, axis=0)

                ch = first_ch
                ci = 0
                acc_ch = -1
                while (ch >= 0) & (acc_ch < 0) & (ci < W):
                    tok = tl.load(cand_ptr + ch)
                    u = tl.load(u_coins_ptr + ch)
                    match_p = (p_ids == tok) & pmask
                    p_tok = tl.sum(tl.where(match_p, p_vals, 0.0), axis=0)

                    used_q = 0
                    if (ci == 0) & (q_sum > 0.0):
                        q_tok = tl.sum(tl.where((q_row_t == tok) & qmask, q_row_p, 0.0), axis=0)
                        if q_tok > 1e-12:
                            used_q = 1
                            acc_prob = tl.minimum(1.0, p_tok / q_tok)
                            if u < acc_prob:
                                acc_ch = ch
                            else:
                                # Subtract q_1 from p_vals: p' = norm(max(0, p - q_1))
                                q_on_p = tl.zeros([KP_PAD], dtype=tl.float32)
                                for qi in tl.static_range(KQ):
                                    qt_i = tl.load(qt_ptr + cur * KQ + qi)
                                    qp_i = tl.load(qp_ptr + cur * KQ + qi)
                                    q_on_p = tl.where((p_ids == qt_i) & pmask, q_on_p + qp_i, q_on_p)
                                res = tl.maximum(p_vals - q_on_p, 0.0)
                                zr = tl.sum(res, axis=0)
                                zp = tl.maximum(tl.sum(p_vals, axis=0), 1e-12)
                                p_vals = tl.where(zr > 1e-12, res / tl.maximum(zr, 1e-12), p_vals / zp)

                    if used_q == 0:
                        acc_prob = tl.minimum(1.0, tl.maximum(0.0, p_tok))
                        if u < acc_prob:
                            acc_ch = ch
                        else:
                            p_next = tl.where(match_p, 0.0, p_vals)
                            zn = tl.sum(p_next, axis=0)
                            zo = tl.maximum(tl.sum(orig_p, axis=0), 1e-12)
                            p_vals = tl.where(zn > 1e-12, p_next / tl.maximum(zn, 1e-12), orig_p / zo)

                    ch = tl.load(next_sib_ptr + ch)
                    ci += 1

                if acc_ch >= 0:
                    acc_tok = tl.load(cand_ptr + acc_ch)
                    tl.store(predict_ptr + cur, acc_tok.to(tl.int32))
                    step += 1
                    tl.store(accept_index_ptr + step, acc_ch.to(tl.int32))
                    cur = acc_ch
                else:
                    z = tl.sum(p_vals, axis=0)
                    p_norm = tl.where(
                        z > 1e-12, p_vals / tl.maximum(z, 1e-12), tl.where(offs_p == 0, 1.0, 0.0)
                    )
                    cdf = tl.cumsum(p_norm, axis=0)
                    hit = (cdf > u_final) & (p_norm > 0.0) & pmask
                    fk = tl.min(tl.where(hit, offs_p, KP_PAD), axis=0)
                    lk = tl.max(tl.where((p_norm > 0.0) & pmask, offs_p, 0), axis=0)
                    pk = tl.where(fk < KP_PAD, fk, lk)
                    bonus = tl.sum(tl.where(offs_p == pk, p_ids, 0), axis=0)
                    tl.store(predict_ptr + cur, bonus.to(tl.int32))
                    done = 1

    tl.store(accept_num_ptr, step.to(tl.int32))


@triton.jit
def _verify_tree_sampling_strict_dense_kernel(
    cand_ptr,          # [W] int64
    next_tok_ptr,      # [W] int32
    next_sib_ptr,      # [W] int32
    tp_ptr,            # [W, V] fp32 (dense target probs)
    qp_ptr,            # [W, KQ] fp32
    qt_ptr,            # [W, KQ] int64
    u_coins_ptr,       # [W] fp32
    u_final_ptr,       # [1] fp32
    predict_ptr,       # [W] int32
    accept_index_ptr,  # [MAX_DEPTH] int32
    accept_num_ptr,    # [1] int32
    VOCAB,
    stride_tpw,
    W: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    KQ: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Zero-sync 1-CTA Triton strict Tree RS on dense target_probs [1, W, V] (e.g. BetterBench T=0.7)."""
    for j in range(W):
        tl.store(predict_ptr + j, 0)
    for k in range(MAX_DEPTH):
        tl.store(accept_index_ptr + k, 0 if k == 0 else -1)

    u_final = tl.load(u_final_ptr)
    v_range = tl.arange(0, BLOCK_V)
    cur = 0
    step = 0
    done = 0

    for _ in range(MAX_DEPTH):
        if done == 0:
            row_base = tp_ptr + cur.to(tl.int64) * stride_tpw
            first_ch = tl.load(next_tok_ptr + cur)

            # Track residual state without mutating tp_ptr:
            # use_q_sub = 1 => subtract q_1 from p; rej0..rej3 => zero out rejected sibling tokens.
            use_q_sub = 0
            z_cur = tl.full([], 1.0, tl.float32)
            rej0 = tl.full([], -1, tl.int64)
            rej1 = tl.full([], -1, tl.int64)
            rej2 = tl.full([], -1, tl.int64)
            rej3 = tl.full([], -1, tl.int64)
            n_rej = 0

            acc_ch = -1
            if (first_ch >= 0) & (step < MAX_DEPTH - 1):
                q_sum = tl.full([], 0.0, tl.float32)
                for qi in tl.static_range(KQ):
                    q_sum += tl.load(qp_ptr + cur * KQ + qi)

                ch = first_ch
                ci = 0
                while (ch >= 0) & (acc_ch < 0) & (ci < W):
                    tok = tl.load(cand_ptr + ch).to(tl.int64)
                    u = tl.load(u_coins_ptr + ch)
                    p_raw = tl.load(
                        row_base + tl.where((tok >= 0) & (tok < VOCAB), tok, 0),
                        mask=(tok >= 0) & (tok < VOCAB),
                        other=0.0,
                    )

                    if (ci == 0) & (q_sum > 0.0):
                        q_tok = tl.full([], 0.0, tl.float32)
                        for qi in tl.static_range(KQ):
                            qt_i = tl.load(qt_ptr + cur * KQ + qi)
                            qp_i = tl.load(qp_ptr + cur * KQ + qi)
                            q_tok += tl.where(qt_i == tok, qp_i, 0.0)
                        if q_tok > 1e-12:
                            if u < tl.minimum(1.0, p_raw / q_tok):
                                acc_ch = ch
                            else:
                                # Compute z_cur = sum_v max(0, p(v) - q_1(v)) once
                                z_acc = tl.full([], 0.0, tl.float32)
                                for v0 in range(0, VOCAB, BLOCK_V):
                                    vo = v0 + v_range
                                    vm = vo < VOCAB
                                    pv = tl.load(row_base + vo, mask=vm, other=0.0)
                                    qv = tl.zeros([BLOCK_V], dtype=tl.float32)
                                    for qi in tl.static_range(KQ):
                                        qt_i = tl.load(qt_ptr + cur * KQ + qi)
                                        qp_i = tl.load(qp_ptr + cur * KQ + qi)
                                        qv = tl.where(vo == qt_i, qv + qp_i, qv)
                                    z_acc += tl.sum(tl.maximum(pv - qv, 0.0), axis=0)
                                if z_acc > 1e-12:
                                    use_q_sub = 1
                                    z_cur = z_acc
                                else:
                                    use_q_sub = 0
                                    z_cur = tl.full([], 1.0, tl.float32)
                        else:
                            # Point-mass fallback for child 0
                            if u < tl.minimum(1.0, tl.maximum(0.0, p_raw)):
                                acc_ch = ch
                            else:
                                if z_cur - p_raw > 1e-12:
                                    rej0 = tok
                                    n_rej = 1
                                    z_cur = z_cur - p_raw
                    else:
                        # Backup sibling: compute current unnormalized residual r(tok)
                        is_dup = (tok == rej0) | (tok == rej1) | (tok == rej2) | (tok == rej3)
                        if is_dup:
                            r_tok = tl.full([], 0.0, tl.float32)
                        else:
                            if use_q_sub == 1:
                                q_tok = tl.full([], 0.0, tl.float32)
                                for qi in tl.static_range(KQ):
                                    qt_i = tl.load(qt_ptr + cur * KQ + qi)
                                    qp_i = tl.load(qp_ptr + cur * KQ + qi)
                                    q_tok += tl.where(qt_i == tok, qp_i, 0.0)
                                r_tok = tl.maximum(p_raw - q_tok, 0.0)
                            else:
                                r_tok = p_raw
                        p_eff = r_tok / tl.maximum(z_cur, 1e-12)
                        if u < tl.minimum(1.0, tl.maximum(0.0, p_eff)):
                            acc_ch = ch
                        else:
                            if z_cur - r_tok > 1e-12:
                                if n_rej == 0:
                                    rej0 = tok
                                elif n_rej == 1:
                                    rej1 = tok
                                elif n_rej == 2:
                                    rej2 = tok
                                else:
                                    rej3 = tok
                                n_rej += 1
                                z_cur = z_cur - r_tok
                            else:
                                use_q_sub = 0
                                rej0 = tl.full([], -1, tl.int64)
                                rej1 = tl.full([], -1, tl.int64)
                                rej2 = tl.full([], -1, tl.int64)
                                rej3 = tl.full([], -1, tl.int64)
                                n_rej = 0
                                z_cur = tl.full([], 1.0, tl.float32)

                    ch = tl.load(next_sib_ptr + ch)
                    ci += 1

            if acc_ch >= 0:
                acc_tok = tl.load(cand_ptr + acc_ch)
                tl.store(predict_ptr + cur, acc_tok.to(tl.int32))
                step += 1
                tl.store(accept_index_ptr + step, acc_ch.to(tl.int32))
                cur = acc_ch
            else:
                # Sample bonus token from current residual r(v) / z_cur in 1 vectorized scan
                target_u = u_final * z_cur
                running = tl.full([], 0.0, tl.float32)
                picked = tl.full([], -1, tl.int32)
                last_nz = tl.full([], 0, tl.int32)
                for v0 in range(0, VOCAB, BLOCK_V):
                    if picked < 0:
                        vo = v0 + v_range
                        vm = vo < VOCAB
                        rv = tl.load(row_base + vo, mask=vm, other=0.0)
                        if use_q_sub == 1:
                            qv = tl.zeros([BLOCK_V], dtype=tl.float32)
                            for qi in tl.static_range(KQ):
                                qt_i = tl.load(qt_ptr + cur * KQ + qi)
                                qp_i = tl.load(qp_ptr + cur * KQ + qi)
                                qv = tl.where(vo == qt_i, qv + qp_i, qv)
                            rv = tl.maximum(rv - qv, 0.0)
                        if n_rej > 0:
                            rm = (vo == rej0) | (vo == rej1) | (vo == rej2) | (vo == rej3)
                            rv = tl.where(rm, 0.0, rv)
                        rv = tl.where(vm, rv, 0.0)
                        blk_sum = tl.sum(rv, axis=0)
                        nz_max = tl.max(tl.where(rv > 0.0, vo, -1), axis=0)
                        last_nz = tl.where(nz_max >= 0, nz_max, last_nz)
                        if running + blk_sum > target_u:
                            bcdf = running + tl.cumsum(rv, axis=0)
                            hit = (bcdf > target_u) & (rv > 0.0) & vm
                            fv = tl.min(tl.where(hit, vo, VOCAB), axis=0)
                            picked = tl.where(fv < VOCAB, fv, picked)
                        running += blk_sum
                bonus = tl.where(picked >= 0, picked, last_nz)
                tl.store(predict_ptr + cur, bonus.to(tl.int32))
                done = 1

    tl.store(accept_num_ptr, step.to(tl.int32))


def verify_tree_sampling_strict_dense_gpu(
    *,
    candidates: torch.Tensor,            # [1, W] int64/int32
    retrieve_next_token: torch.Tensor,   # [1, W] int64/int32
    retrieve_next_sibling: torch.Tensor, # [1, W] int64/int32
    target_probs: torch.Tensor,          # [1, W, V] fp32
    primary_q_probs: torch.Tensor,       # [1, W, Kq] fp32
    primary_q_tokens: torch.Tensor,      # [1, W, Kq] int64
    uniform_samples: torch.Tensor,       # [1, W] fp32
    uniform_final: torch.Tensor,         # [1] fp32
    max_tree_depth: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync CUDA strict multi-branch Tree RS for dense target_probs [1, W, V]."""
    device = candidates.device
    W = int(candidates.shape[1])
    V = int(target_probs.shape[-1])
    KQ = int(primary_q_probs.shape[-1])
    predict = torch.empty((W,), dtype=torch.int32, device=device)
    accept_index = torch.empty((1, max_tree_depth), dtype=torch.int32, device=device)
    num_correct = torch.empty((1,), dtype=torch.int32, device=device)
    tp2 = target_probs[0].contiguous()
    _verify_tree_sampling_strict_dense_kernel[(1,)](
        candidates[0].to(torch.int64).contiguous(),
        retrieve_next_token[0].to(torch.int32).contiguous(),
        retrieve_next_sibling[0].to(torch.int32).contiguous(),
        tp2,
        primary_q_probs[0].to(torch.float32).contiguous(),
        primary_q_tokens[0].to(torch.int64).contiguous(),
        uniform_samples[0].to(torch.float32).contiguous(),
        uniform_final[:1].to(torch.float32).contiguous(),
        predict,
        accept_index[0],
        num_correct,
        V,
        tp2.stride(0),
        W=W,
        MAX_DEPTH=max_tree_depth,
        KQ=KQ,
        BLOCK_V=1024,
        num_warps=8,
    )
    return predict, accept_index, num_correct


def verify_tree_sampling_strict_gpu(
    *,
    candidates: torch.Tensor,          # [1, W] int64/int32
    retrieve_next_token: torch.Tensor, # [1, W] int32
    retrieve_next_sibling: torch.Tensor,  # [1, W] int32
    target_probs: torch.Tensor,        # [1, W, Kp] float32 (sparse top-Kp target distribution)
    target_index: torch.Tensor,        # [1, W, Kp] int64/int32
    primary_q_probs: torch.Tensor,     # [1, W, Kq] float32 (proposal q_1 for first child of node u; 0 if leaf/point-mass)
    primary_q_tokens: torch.Tensor,    # [1, W, Kq] int64/int32
    uniform_samples: torch.Tensor,     # [1, W] float32 in [0, 1)
    uniform_final: torch.Tensor,       # [1] float32 in [0, 1)
    max_tree_depth: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% lossless multi-branch rejection sampling on sparse target support (bs=1, W<=8).

    Uses the 0-sync 1-CTA Triton kernel on CUDA and pure-PyTorch reference on CPU.
    """
    device = candidates.device
    W = int(candidates.shape[1])
    if device.type == "cuda":
        KP = int(target_probs.shape[-1])
        KQ = int(primary_q_probs.shape[-1])
        KP_PAD = max(16, triton.next_power_of_2(KP))
        KQ_PAD = max(16, triton.next_power_of_2(KQ))
        predict = torch.empty((W,), dtype=torch.int32, device=device)
        accept_index = torch.empty((1, max_tree_depth), dtype=torch.int32, device=device)
        num_correct = torch.empty((1,), dtype=torch.int32, device=device)
        _verify_tree_sampling_strict_sparse_kernel[(1,)](
            candidates[0].to(torch.int64).contiguous(),
            retrieve_next_token[0].to(torch.int32).contiguous(),
            retrieve_next_sibling[0].to(torch.int32).contiguous(),
            target_probs[0].to(torch.float32).contiguous(),
            target_index[0].to(torch.int64).contiguous(),
            primary_q_probs[0].to(torch.float32).contiguous(),
            primary_q_tokens[0].to(torch.int64).contiguous(),
            uniform_samples[0].to(torch.float32).contiguous(),
            uniform_final[:1].to(torch.float32).contiguous(),
            predict,
            accept_index[0],
            num_correct,
            W=W,
            MAX_DEPTH=max_tree_depth,
            KP=KP,
            KP_PAD=KP_PAD,
            KQ=KQ,
            KQ_PAD=KQ_PAD,
            num_warps=4,
        )
        return predict, accept_index, num_correct

    cand = candidates[0].detach().cpu().tolist()
    next_tok = retrieve_next_token[0].detach().cpu().tolist()
    next_sib = retrieve_next_sibling[0].detach().cpu().tolist()
    u_coins = uniform_samples[0].detach().cpu().tolist()
    u_final = float(uniform_final[0].detach().cpu().item())

    # Move tiny [W, Kp] / [W, Kq] (<= 4 KB total for W<=8) once to CPU to avoid per-node GPU syncs.
    tp_all = target_probs[0].detach().float().cpu()    # [W, Kp]
    ti_all = target_index[0].detach().long().cpu()     # [W, Kp]
    qp_all = primary_q_probs[0].detach().float().cpu() # [W, Kq]
    qt_all = primary_q_tokens[0].detach().long().cpu() # [W, Kq]

    predict_cpu = [0] * W
    accept_path = [0]
    cur = 0
    step = 0
    bonus_sampled = False

    def _sample_from_sparse(probs_1d: torch.Tensor, ids_1d: torch.Tensor, u: float) -> int:
        z = float(probs_1d.sum().item())
        if z <= 1e-12:
            return int(ids_1d[0].item())
        p_norm = probs_1d / z
        cdf = torch.cumsum(p_norm, dim=0)
        cdf[-1] = 1.0
        idx = int(torch.searchsorted(cdf, torch.tensor(u, dtype=torch.float32)).clamp(max=ids_1d.numel() - 1).item())
        return int(ids_1d[idx].item())

    while step < max_tree_depth - 1:
        child = next_tok[cur]
        if child < 0:
            break

        children = []
        c = child
        while c >= 0 and len(children) < W:
            children.append(c)
            c = next_sib[c]

        p_vals = tp_all[cur].clone()
        p_ids = ti_all[cur]
        q_row_p = qp_all[cur]
        q_row_t = qt_all[cur]

        accepted_child = -1
        for ci_idx, ch in enumerate(children):
            tok = int(cand[ch])
            match_p = p_ids == tok
            p_tok = float(p_vals[match_p].sum().item()) if bool(match_p.any()) else 0.0

            if ci_idx == 0 and float(q_row_p.sum().item()) > 0.0:
                match_q = q_row_t == tok
                q_tok = float(q_row_p[match_q].sum().item()) if bool(match_q.any()) else 0.0
                if q_tok > 0.0:
                    acc_prob = min(1.0, p_tok / q_tok)
                    if u_coins[ch] < acc_prob:
                        accepted_child = ch
                        break
                    q_on_p = (
                        (p_ids[:, None] == q_row_t[None, :]).float() * q_row_p[None, :]
                    ).sum(dim=1)
                    res = torch.clamp(p_vals - q_on_p, min=0.0)
                    z = float(res.sum().item())
                    if z > 1e-12:
                        p_vals = res / z
                    else:
                        p_vals = p_vals / p_vals.sum().clamp_min(1e-12)
                    continue

            # Point-mass proposal delta_{tok} against current residual p_vals:
            acc_prob = min(1.0, max(0.0, p_tok))
            if u_coins[ch] < acc_prob:
                accepted_child = ch
                break
            if bool(match_p.any()):
                p_vals = torch.where(match_p, torch.zeros_like(p_vals), p_vals)
                z = float(p_vals.sum().item())
                if z > 1e-12:
                    p_vals = p_vals / z
                else:
                    p_vals = tp_all[cur].clone()
                    p_vals = p_vals / p_vals.sum().clamp_min(1e-12)

        if accepted_child >= 0:
            predict_cpu[cur] = int(cand[accepted_child])
            cur = accepted_child
            accept_path.append(cur)
            step += 1
        else:
            predict_cpu[cur] = _sample_from_sparse(p_vals, p_ids, u_final)
            bonus_sampled = True
            break

    if not bonus_sampled:
        predict_cpu[cur] = _sample_from_sparse(tp_all[cur], ti_all[cur], u_final)

    predict = torch.tensor(predict_cpu, dtype=torch.int32, device=device)
    accept_index_cpu = [-1] * max_tree_depth
    for k, node_id in enumerate(accept_path):
        accept_index_cpu[k] = node_id
    accept_index = torch.tensor([accept_index_cpu], dtype=torch.int32, device=device)
    num_correct = torch.tensor([len(accept_path) - 1], dtype=torch.int32, device=device)
    return predict, accept_index, num_correct


# ---------------------------------------------------------------------------
# 6. Race-Free Topological KV Compaction Across All Full-Attn Layers
# ---------------------------------------------------------------------------


@triton.jit
def _lumotree_move_kv_serial_kernel(
    buf_ptrs_ptr,       # [2 * num_layers] int64 device pointers (k0..kL-1, v0..vL-1)
    req_to_token_ptr,   # [max_reqs, max_ctx] int32
    req_pool_idx_ptr,   # [1] int32/int64
    prefix_len_ptr,     # [1] int32/int64 (pre-verify seq_len)
    out_cache_loc_ptr,  # [W] int64
    accept_index_ptr,   # [max_depth] int32
    accept_len_ptr,     # [1] int32
    req_to_token_stride,
    row_stride_bytes: tl.constexpr,
    row_bytes: tl.constexpr,
    BLOCK_B: tl.constexpr,
    MAX_STEPS: tl.constexpr,
):
    buf_idx = tl.program_id(0)
    base_ptr = tl.load(buf_ptrs_ptr + buf_idx).to(tl.pointer_type(tl.uint8))
    req = tl.load(req_pool_idx_ptr).to(tl.int64)
    P = tl.load(prefix_len_ptr).to(tl.int64)
    acc_len = tl.load(accept_len_ptr).to(tl.int32)
    offs = tl.arange(0, BLOCK_B)

    # Topological order guarantees accept_index[t] >= t, so ascending t is
    # strictly hazard-free (every src slot is read before any overwrite).
    for t in range(MAX_STEPS):
        if t < acc_len:
            u = tl.load(accept_index_ptr + t).to(tl.int64)
            if u != t and u >= 0:
                src_slot = tl.load(out_cache_loc_ptr + u).to(tl.int64)
                tgt_slot = tl.load(
                    req_to_token_ptr + req * req_to_token_stride + (P + t)
                ).to(tl.int64)
                if src_slot != tgt_slot:
                    for b0 in range(0, row_bytes, BLOCK_B):
                        idx = b0 + offs
                        m = idx < row_bytes
                        v = tl.load(base_ptr + src_slot * row_stride_bytes + idx, mask=m)
                        tl.store(base_ptr + tgt_slot * row_stride_bytes + idx, v, mask=m)


def lumotree_move_accept_kv_cache(
    *,
    kv_pool,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,  # [1]
    prefix_len: torch.Tensor,        # [1] pre-verify seq_len
    out_cache_loc: torch.Tensor,     # [W]
    accept_index: torch.Tensor,      # [1, max_depth]
    accept_lens: torch.Tensor,       # [1]
    W: int,
) -> None:
    """Race-free topological KV compaction for ``bs=1, W<=8`` tree verify.

    Copies accepted tree nodes' K/V entries into their contiguous target
    ``req_to_token[req, P + t]`` slots in a single multi-layer Triton launch,
    independent of ``enable_kv_cache_copy`` and free of overlap races.
    """
    full_pool = getattr(kv_pool, "full_kv_pool", kv_pool)
    raw_k = getattr(full_pool, "k_buffer", None)
    raw_v = getattr(full_pool, "v_buffer", None)
    if not raw_k or not raw_v:
        return
    k_bufs = [b for b in raw_k if b is not None and b.numel() > 0]
    v_bufs = [b for b in raw_v if b is not None and b.numel() > 0]
    if not k_bufs or not v_bufs:
        return
    # Cache pointer table on full_pool (buffer addresses are static).
    ptrs = getattr(full_pool, "_lumotree_kv_ptrs", None)
    if ptrs is None:
        all_bufs = list(k_bufs) + list(v_bufs)
        ptrs = torch.tensor(
            [int(b.data_ptr()) for b in all_bufs],
            dtype=torch.int64,
            device=k_bufs[0].device,
        )
        full_pool._lumotree_kv_ptrs = ptrs
    row_bytes = int(k_bufs[0][0].numel() * k_bufs[0].element_size())
    row_stride_bytes = int(k_bufs[0].stride(0) * k_bufs[0].element_size())
    assert k_bufs[0][0].is_contiguous(), "lumotree_move_accept_kv_cache expects contiguous per-token KV rows"
    if not k_bufs[0].is_cuda:
        # CPU fallback
        req = int(req_pool_indices[0].item())
        P = int(prefix_len[0].item())
        acc_len = int(accept_lens[0].item())
        for t in range(acc_len):
            u = int(accept_index[0, t].item())
            if u != t and u >= 0:
                src = int(out_cache_loc[u].item())
                tgt = int(req_to_token[req, P + t].item())
                if src != tgt:
                    for kb, vb in zip(k_bufs, v_bufs):
                        kb[tgt].copy_(kb[src])
                        vb[tgt].copy_(vb[src])
        return

    BLOCK_B = min(1024, triton.next_power_of_2(row_bytes))
    _lumotree_move_kv_serial_kernel[(ptrs.numel(),)](
        ptrs,
        req_to_token,
        req_pool_indices[:1],
        prefix_len[:1],
        out_cache_loc,
        accept_index[0].contiguous(),
        accept_lens[:1].to(torch.int32),
        req_to_token.stride(0),
        row_stride_bytes=row_stride_bytes,
        row_bytes=row_bytes,
        BLOCK_B=BLOCK_B,
        MAX_STEPS=W,
        num_warps=4,
    )


# ---------------------------------------------------------------------------
# 7. Same-Budget Dynamic Spine-Fork (Caterpillar) Tree + Graft Planner
# ---------------------------------------------------------------------------


def plan_spine_fork_leaves(
    *,
    step_k: int,
    remaining_slots: int,
    primary_token: int,
    p1: float,
    alt_candidates: list[tuple[int, float]],
    graft_tokens: Optional[list[int]] = None,
    branch_p_hi: float = 0.72,
    prune_tau: float = 0.06,
) -> Tuple[list[int], list[int]]:
    """Decide backup leaf tokens (and optional Graft chain) to attach at spine step ``step_k``.

    Called after placing the primary child ``c_1`` of the current spine node
    (so ``remaining_slots`` is the budget left *after* placing ``c_1``).

    Returns ``(leaf_tokens, graft_chain_tokens)`` where:
      - ``leaf_tokens``: 0, 1, or 2 direct leaf children attached to the current spine node.
      - ``graft_chain_tokens``: optional multi-token Graft continuation attached to the
        current spine node as ``spine -> g_0 -> g_1 ...`` (zero MTP forwards!).
    All returned tokens are guaranteed distinct from ``primary_token`` and from each other,
    and ``len(leaf_tokens) + len(graft_chain_tokens) <= remaining_slots``.
    """
    if remaining_slots <= 0 or p1 >= branch_p_hi:
        return [], []

    used = {int(primary_token)}
    leaves: list[int] = []
    graft_chain: list[int] = []

    # Filter distinct alternative candidates above prune_tau
    valid_alts = []
    for tok, prob in alt_candidates:
        ti = int(tok)
        if ti not in used and float(prob) >= prune_tau:
            valid_alts.append((ti, float(prob)))

    # At root (step_k == 0), branching has maximum leverage (discount factor 1.0).
    # At deeper spine steps (step_k >= 1), attach at most 1 leaf when p1 is uncertain.
    max_leaves = 2 if (step_k == 0 and p1 < 0.45) else 1
    # If only 1 slot remains after c_1, attach a leaf iff p_alt beats continuing c_1
    # (which also saves 1 MTP forward pass!).
    if remaining_slots == 1:
        if valid_alts and (step_k == 0 or valid_alts[0][1] >= max(prune_tau, p1 * 0.40)):
            leaves.append(valid_alts[0][0])
            used.add(valid_alts[0][0])
            return leaves, []
        if graft_tokens:
            g0 = int(graft_tokens[0])
            if g0 not in used:
                return [g0], []
        return [], []

    for tok, prob in valid_alts:
        if len(leaves) >= max_leaves or len(leaves) >= remaining_slots:
            break
        if len(leaves) == 1 and prob < max(prune_tau, 0.08):
            break
        leaves.append(tok)
        used.add(tok)

    # Graft (arXiv:2605.20104): if fewer than max_leaves passed prune_tau and
    # prompt/output history offers a matching continuation distinct from placed
    # children, graft up to 2 tokens along that retrieved branch at 0 MTP cost.
    slots_left = remaining_slots - len(leaves)
    if graft_tokens and slots_left > 0 and len(leaves) < max_leaves:
        g0 = int(graft_tokens[0])
        if g0 not in used:
            graft_chain.append(g0)
            used.add(g0)
            if len(graft_tokens) >= 2 and slots_left >= 2 and step_k == 0:
                graft_chain.append(int(graft_tokens[1]))

    return leaves, graft_chain


# ---------------------------------------------------------------------------
# 8. 100% GPU Zero-Sync Dynamic Spine-Fork + Graft Tree Drafting Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _lumotree_logit_keys(vals, indices):
    bits = vals.to(tl.uint32, bitcast=True)
    ordered = tl.where(bits & 0x80000000 != 0, bits ^ 0xFFFFFFFF, bits ^ 0x80000000)
    return ((ordered.to(tl.int64) - 0x80000000) << 32) | (0xFFFFFFFF - indices)


@triton.jit
def _lumotree_extract_top4_from_partials_kernel(
    logits_ptr,      # [V] bf16/fp16/fp32
    pkeys_ptr,       # [n_blk] int64 (block-max encoded keys from hb_partials / blockmax)
    pmax_ptr,        # [n_blk] fp32
    psum_ptr,        # [n_blk] fp32
    hot_tokens_ptr,  # [V] int64 (dummy if not HAS_MAP)
    out_toks_ptr,    # [4] int64 (target vocab IDs)
    out_probs_ptr,   # [4] fp32 (raw untempered softmax probs)
    VOCAB: tl.constexpr,
    N_BLK: tl.constexpr,
    N_BLK_PAD: tl.constexpr,
    CTA_BN: tl.constexpr,
    HAS_MAP: tl.constexpr,
):
    """Extract exact global top-4 (target_token, raw_prob) in ~2.5 us using 4-block pruning."""
    MIN_I64: tl.constexpr = -9223372036854775807 - 1
    boffs = tl.arange(0, N_BLK_PAD)
    bmask = boffs < N_BLK

    pmax = tl.load(pmax_ptr + boffs, mask=bmask, other=-float("inf"))
    psum = tl.load(psum_ptr + boffs, mask=bmask, other=0.0)
    gmax = tl.max(pmax, axis=0)
    z_sum = tl.sum(tl.where(pmax == -float("inf"), 0.0, psum * tl.exp(pmax - gmax)), axis=0)
    inv_z = 1.0 / tl.maximum(z_sum, 1e-30)

    keys = tl.load(pkeys_ptr + boffs, mask=bmask, other=MIN_I64)
    top_blks = tl.topk(x=keys, k=4)
    valid_blk = top_blks > MIN_I64
    blk_ids = (0xFFFFFFFF - (top_blks & 0xFFFFFFFF)) // CTA_BN
    safe_blk = tl.where(valid_blk, blk_ids, 0)

    sub_offs = tl.arange(0, CTA_BN)
    cand_idx_2d = safe_blk[:, None] * CTA_BN + sub_offs[None, :]
    cand_mask_2d = valid_blk[:, None] & (cand_idx_2d < VOCAB)
    cand_idx = tl.reshape(cand_idx_2d, (4 * CTA_BN,))
    cand_mask = tl.reshape(cand_mask_2d, (4 * CTA_BN,))
    cand_vals = tl.load(logits_ptr + cand_idx, mask=cand_mask, other=-float("inf")).to(tl.float32)
    cand_keys = _lumotree_logit_keys(cand_vals, cand_idx.to(tl.int64))
    cand_keys = tl.where(cand_mask, cand_keys, MIN_I64)

    best4 = tl.topk(x=cand_keys, k=4)
    idx4 = 0xFFFFFFFF - (best4 & 0xFFFFFFFF)
    ord4 = ((best4 >> 32) + 0x80000000).to(tl.uint32)
    bits4 = tl.where(ord4 & 0x80000000 != 0, ord4 ^ 0x80000000, ord4 ^ 0xFFFFFFFF)
    vals4 = bits4.to(tl.float32, bitcast=True)
    probs4 = tl.exp(vals4 - gmax) * inv_z

    if HAS_MAP:
        toks4 = tl.load(hot_tokens_ptr + idx4)
    else:
        toks4 = idx4

    r4 = tl.arange(0, 4)
    tl.store(out_toks_ptr + r4, toks4.to(tl.int64))
    tl.store(out_probs_ptr + r4, probs4)


def lumotree_extract_top4_from_partials(
    logits: torch.Tensor,         # [1, V]
    pkeys: torch.Tensor,          # [1, n_blk] int64
    pmax: torch.Tensor,           # [1, n_blk] fp32
    psum: torch.Tensor,           # [1, n_blk] fp32
    hot_token_id: Optional[torch.Tensor],
    out_toks: torch.Tensor,       # [4] int64
    out_probs: torch.Tensor,      # [4] fp32
    cta_bn: int,
) -> None:
    vocab = logits.shape[-1]
    n_blk = pkeys.shape[-1]
    n_blk_pad = max(16, triton.next_power_of_2(n_blk))
    has_map = hot_token_id is not None
    _lumotree_extract_top4_from_partials_kernel[(1,)](
        logits.reshape(-1),
        pkeys.reshape(-1),
        pmax.reshape(-1),
        psum.reshape(-1),
        hot_token_id if has_map else out_toks,
        out_toks,
        out_probs,
        VOCAB=vocab,
        N_BLK=n_blk,
        N_BLK_PAD=n_blk_pad,
        CTA_BN=cta_bn,
        HAS_MAP=has_map,
        num_warps=4,
    )


@triton.jit
def _lumotree_graft_lookup_gpu_kernel(
    req_pool_idx_ptr,   # [1] int32/int64
    pool_to_slot_ptr,   # [max_pool] int32
    last_used_ptr,      # [max_slots] int32
    hist_buf_ptr,       # [max_slots, max_hist] int32
    hist_len_ptr,       # [max_slots] int32
    prompt_buf_ptr,     # [max_slots, max_prompt] int32
    prompt_len_ptr,     # [max_slots] int32
    primary_tok_ptr,    # [1] int64
    out_graft_toks_ptr, # [2] int64
    out_graft_cnt_ptr,  # [1] int32
    out_pld_hit_ptr,    # [1] int32
    hist_stride,
    prompt_stride,
    MAX_SCAN: tl.constexpr,
):
    """Single-CTA GPU 2-gram context search in recent output + prompt for Graft (arXiv:2605.20104)."""
    tl.store(out_graft_cnt_ptr, 0)
    tl.store(out_graft_toks_ptr + 0, 0)
    tl.store(out_graft_toks_ptr + 1, 0)
    tl.store(out_pld_hit_ptr, 0)

    pidx = tl.load(req_pool_idx_ptr).to(tl.int64)
    slot = tl.load(pool_to_slot_ptr + pidx).to(tl.int64)
    if slot < 0:
        return

    pld_used = tl.load(last_used_ptr + slot)
    tl.store(out_pld_hit_ptr, tl.where(pld_used != 0, 1, 0))
    if pld_used != 0:
        return

    hlen = tl.load(hist_len_ptr + slot)
    if hlen < 2:
        return

    h_base = hist_buf_ptr + slot * hist_stride
    cur_t = tl.load(h_base + (hlen - 1))
    prev_t = tl.load(h_base + (hlen - 2))
    prim = tl.load(primary_tok_ptr).to(tl.int32)

    # 1. Scan recent output history backwards (up to MAX_SCAN tokens) for a 2-gram match
    # whose continuation differs from primary_tok.
    found = 0
    g0 = 0
    g1 = 0
    scan_end = hlen - 2
    scan_start = tl.maximum(1, scan_end - MAX_SCAN)
    pos = scan_end - 1
    while (pos >= scan_start) & (found == 0):
        t_cur = tl.load(h_base + pos)
        t_prev = tl.load(h_base + (pos - 1))
        if (t_cur == cur_t) & (t_prev == prev_t):
            nxt = tl.load(h_base + (pos + 1))
            if (nxt != prim) & (nxt >= 0):
                g0 = nxt
                found = 1
                if pos + 2 < hlen:
                    nxt2 = tl.load(h_base + (pos + 2))
                    if nxt2 >= 0:
                        g1 = nxt2
                        found = 2
        pos -= 1

    # 2. Fallback: scan prompt tail (up to MAX_SCAN tokens) if not found in output.
    if found == 0:
        plen = tl.load(prompt_len_ptr + slot)
        if plen >= 3:
            p_base = prompt_buf_ptr + slot * prompt_stride
            p_end = plen - 1
            p_start = tl.maximum(1, p_end - MAX_SCAN)
            ppos = p_end - 1
            while (ppos >= p_start) & (found == 0):
                t_cur = tl.load(p_base + ppos)
                t_prev = tl.load(p_base + (ppos - 1))
                if (t_cur == cur_t) & (t_prev == prev_t):
                    nxt = tl.load(p_base + (ppos + 1))
                    if (nxt != prim) & (nxt >= 0):
                        g0 = nxt
                        found = 1
                        if ppos + 2 < plen:
                            nxt2 = tl.load(p_base + (ppos + 2))
                            if nxt2 >= 0:
                                g1 = nxt2
                                found = 2
                ppos -= 1

    tl.store(out_graft_cnt_ptr, found)
    tl.store(out_graft_toks_ptr + 0, g0.to(tl.int64))
    tl.store(out_graft_toks_ptr + 1, g1.to(tl.int64))


@triton.jit
def _lumotree_draft_init_kernel(
    bonus_tok_ptr,        # [1] int32/int64
    primary_tok0_ptr,     # [1] int64 (draft_tokens_topk1[0, 0])
    p0_ptr,               # [1] fp32 (vt_conf_buf[0, 0])
    root_top4_toks_ptr,   # [4] int64
    root_top4_probs_ptr,  # [4] fp32
    spec_q_probs_ptr,     # [K] fp32 (spec_info.draft_support_probs[0])
    spec_q_toks_ptr,      # [K] int64 (spec_info.draft_support_tokens[0])
    graft_toks_ptr,       # [2] int64
    graft_cnt_ptr,        # [1] int32
    pld_last_used_ptr,    # [1] int32 (0 if no PLD hit; pass dummy 0 if no PLD)
    # Mutable DL/WHILE control buffers
    dl_predicate_ptr,     # [1] bool
    # Mutable Tree draft state buffers
    tree_mode_ptr,        # [1] int32 (0=chain, 1=spine-fork tree)
    tree_next_slot_ptr,   # [1] int32
    tree_spine_node_ptr,  # [1] int32
    tree_parents_ptr,     # [W] int32
    tree_tokens_ptr,      # [W] int64
    tree_q_probs_ptr,     # [W, K] fp32
    tree_q_toks_ptr,      # [W, K] int64
    branch_p_hi,
    prune_tau,
    W: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Initialize GPU dynamic spine-fork + Graft tree state before CUDA WHILE loop."""
    koffs = tl.arange(0, K_PAD)
    kmask = koffs < K

    # Zero tree_q_probs across all W rows so leaf/backup rows have q_1 = 0 (delta_x).
    for j in range(W):
        tl.store(tree_q_probs_ptr + j * K + koffs, 0.0, mask=kmask)
        tl.store(tree_q_toks_ptr + j * K + koffs, 0, mask=kmask)

    bonus = tl.load(bonus_tok_ptr).to(tl.int64)
    prim0 = tl.load(primary_tok0_ptr).to(tl.int64)
    p0 = tl.load(p0_ptr)
    pld_hit = tl.load(pld_last_used_ptr) != 0
    has_root_top4 = tl.load(root_top4_probs_ptr + 0) > 0.0

    if pld_hit | (p0 >= branch_p_hi) | (~has_root_top4):
        # High confidence or PLD hit: stay on exact v5 chain mode!
        tl.store(tree_mode_ptr, 0)
        tl.store(tree_next_slot_ptr, W)
        tl.store(tree_spine_node_ptr, 1)
        for j in range(W):
            tl.store(tree_parents_ptr + j, j - 1)
        return

    # Dynamic Spine-Fork + Graft Tree Mode (budget W)
    tl.store(tree_mode_ptr, 1)
    tl.store(tree_parents_ptr + 0, -1)
    tl.store(tree_tokens_ptr + 0, bonus)

    # Primary child 1 of root 0
    tl.store(tree_parents_ptr + 1, 0)
    tl.store(tree_tokens_ptr + 1, prim0)
    qp0 = tl.load(spec_q_probs_ptr + koffs, mask=kmask, other=0.0)
    qt0 = tl.load(spec_q_toks_ptr + koffs, mask=kmask, other=0)
    tl.store(tree_q_probs_ptr + 0 * K + koffs, qp0, mask=kmask)
    tl.store(tree_q_toks_ptr + 0 * K + koffs, qt0, mask=kmask)

    next_slot = 2
    leaves_added = 0
    leaf0_tok = tl.full([], -1, tl.int64)
    leaf1_tok = tl.full([], -1, tl.int64)
    max_leaves = tl.where(p0 < 0.42, 2, 1)

    # Scan root_top4 for distinct backup leaves above prune_tau
    for r in range(4):
        if (leaves_added < max_leaves) & (next_slot < W):
            rtok = tl.load(root_top4_toks_ptr + r)
            rprob = tl.load(root_top4_probs_ptr + r)
            thresh = tl.where(leaves_added == 0, prune_tau, tl.maximum(prune_tau, 0.10))
            is_dup = (rtok == prim0) | (rtok == leaf0_tok) | (rtok == leaf1_tok)
            if (rtok >= 0) & (~is_dup) & (rprob >= thresh):
                tl.store(tree_parents_ptr + next_slot, 0)
                tl.store(tree_tokens_ptr + next_slot, rtok)
                if leaves_added == 0:
                    leaf0_tok = rtok
                else:
                    leaf1_tok = rtok
                leaves_added += 1
                next_slot += 1

    # Graft (arXiv:2605.20104): fill pruned/unused backup slot at root from context match
    gcnt = tl.load(graft_cnt_ptr)
    if (gcnt > 0) & (leaves_added < max_leaves) & (next_slot < W):
        g0 = tl.load(graft_toks_ptr + 0)
        is_dup_g = (g0 == prim0) | (g0 == leaf0_tok) | (g0 == leaf1_tok)
        if ~is_dup_g:
            g0_slot = next_slot
            tl.store(tree_parents_ptr + g0_slot, 0)
            tl.store(tree_tokens_ptr + g0_slot, g0)
            next_slot += 1
            if (gcnt >= 2) & (next_slot < W):
                g1 = tl.load(graft_toks_ptr + 1)
                tl.store(tree_parents_ptr + next_slot, g0_slot)
                tl.store(tree_tokens_ptr + next_slot, g1)
                next_slot += 1

    tl.store(tree_next_slot_ptr, next_slot)
    tl.store(tree_spine_node_ptr, 1)

    # Terminate WHILE loop immediately if all W slots are already filled (e.g. tree4_3b -> 0 MTP fwds!)
    if next_slot >= W:
        tl.store(dl_predicate_ptr, False)


@triton.jit
def _lumotree_draft_step_kernel(
    step_iter_ptr,        # [1] int32 (while_iter AFTER finalize incremented it -> column == iter)
    draft_tokens_ptr,     # [W - 1] int64 (draft_tokens_topk1[0])
    vt_conf_ptr,          # [W - 1] fp32 (vt_conf_buf[0])
    draft_q_probs_ptr,    # [W - 1, K] fp32 (draft_support_probs[0])
    draft_q_toks_ptr,     # [W - 1, K] int64 (draft_support_tokens[0])
    step_top4_toks_ptr,   # [4] int64
    step_top4_probs_ptr,  # [4] fp32
    dl_predicate_ptr,     # [1] bool
    tree_mode_ptr,        # [1] int32
    tree_next_slot_ptr,   # [1] int32
    tree_spine_node_ptr,  # [1] int32
    tree_parents_ptr,     # [W] int32
    tree_tokens_ptr,      # [W] int64
    tree_q_probs_ptr,     # [W, K] fp32
    tree_q_toks_ptr,      # [W, K] int64
    branch_p_hi,
    prune_tau,
    W: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Consume one MTP WHILE iteration along the spine and optionally attach 1 backup leaf."""
    if tl.load(tree_mode_ptr) == 0:
        return

    next_slot = tl.load(tree_next_slot_ptr)
    if next_slot >= W:
        tl.store(dl_predicate_ptr, False)
        return

    col = tl.load(step_iter_ptr)  # run_draft_finalize_while_m1 writes column = iter_before + 1 == iter_after
    spine = tl.load(tree_spine_node_ptr)
    prim = tl.load(draft_tokens_ptr + col)
    p1 = tl.load(vt_conf_ptr + col)

    # Place primary child of `spine`
    c_next = next_slot
    tl.store(tree_parents_ptr + c_next, spine)
    tl.store(tree_tokens_ptr + c_next, prim)

    koffs = tl.arange(0, K_PAD)
    kmask = koffs < K
    qp = tl.load(draft_q_probs_ptr + col * K + koffs, mask=kmask, other=0.0)
    qt = tl.load(draft_q_toks_ptr + col * K + koffs, mask=kmask, other=0)
    tl.store(tree_q_probs_ptr + spine * K + koffs, qp, mask=kmask)
    tl.store(tree_q_toks_ptr + spine * K + koffs, qt, mask=kmask)
    next_slot += 1

    # Optionally attach 1 distinct backup leaf to `spine` only when genuinely uncertain
    # and the alternative carries substantial mass (preserves full spine depth on high-acc runs).
    deep_p_hi = tl.minimum(branch_p_hi, 0.50)
    if (next_slot < W) & (p1 < deep_p_hi):
        rem_after = W - next_slot
        base_deep = tl.maximum(prune_tau, 0.12)
        thresh = tl.where(rem_after >= 2, base_deep, tl.maximum(base_deep, p1 * 0.45))
        added = 0
        for r in range(4):
            if added == 0:
                rtok = tl.load(step_top4_toks_ptr + r)
                rprob = tl.load(step_top4_probs_ptr + r)
                if (rtok >= 0) & (rtok != prim) & (rprob >= thresh):
                    tl.store(tree_parents_ptr + next_slot, spine)
                    tl.store(tree_tokens_ptr + next_slot, rtok)
                    next_slot += 1
                    added = 1

    tl.store(tree_next_slot_ptr, next_slot)
    tl.store(tree_spine_node_ptr, c_next)
    if next_slot >= W:
        tl.store(dl_predicate_ptr, False)


@triton.jit
def _lumotree_build_retrieve_tables_kernel(
    tree_mode_ptr,       # [1] int32
    tree_next_slot_ptr,  # [1] int32
    dl_lengths_ptr,      # [1] int32 (in chain mode: active draft count in [0, W-1])
    bonus_tok_ptr,       # [1] int32/int64
    draft_tokens_ptr,    # [W - 1] int64 (chain mode draft tokens)
    draft_q_probs_ptr,   # [W - 1, K] fp32 (chain mode q)
    draft_q_toks_ptr,    # [W - 1, K] int64 (chain mode q)
    seq_len_ptr,         # [1] int32/int64 (prefix_len)
    # In/out tree buffers
    tree_parents_ptr,    # [W] int32
    tree_tokens_ptr,     # [W] int64
    tree_q_probs_ptr,    # [W, K] fp32
    tree_q_toks_ptr,     # [W, K] int64
    # Output EagleVerifyInput tables
    retrieve_index_ptr,        # [W] int64
    retrieve_next_token_ptr,   # [W] int64
    retrieve_next_sibling_ptr, # [W] int64
    positions_ptr,             # [W] int64
    W: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
):
    """Assemble retrieve tables + positions + unified verify buffers in 1 CTA (~1.5 us)."""
    mode = tl.load(tree_mode_ptr)
    P = tl.load(seq_len_ptr).to(tl.int64)
    koffs = tl.arange(0, K_PAD)
    kmask = koffs < K

    if mode == 0:
        # Chain mode: populate unified buffers from chain draft outputs
        bonus = tl.load(bonus_tok_ptr).to(tl.int64)
        tl.store(tree_tokens_ptr + 0, bonus)
        tl.store(tree_parents_ptr + 0, -1)
        for j in range(1, W):
            tl.store(tree_tokens_ptr + j, tl.load(draft_tokens_ptr + (j - 1)))
            tl.store(tree_parents_ptr + j, j - 1)
        for j in range(W - 1):
            qp = tl.load(draft_q_probs_ptr + j * K + koffs, mask=kmask, other=0.0)
            qt = tl.load(draft_q_toks_ptr + j * K + koffs, mask=kmask, other=0)
            tl.store(tree_q_probs_ptr + j * K + koffs, qp, mask=kmask)
            tl.store(tree_q_toks_ptr + j * K + koffs, qt, mask=kmask)
        # Respect DL length cap in retrieve_next_token (exact match to _cap_vt_chain_edges)
        dl_len = tl.load(dl_lengths_ptr)
        active_edges = tl.minimum(tl.maximum(dl_len, 0), W - 1)
        for j in range(W):
            tl.store(retrieve_index_ptr + j, j)
            tl.store(retrieve_next_token_ptr + j, tl.where(j < active_edges, j + 1, -1))
            tl.store(retrieve_next_sibling_ptr + j, -1)
            tl.store(positions_ptr + j, P + j)
        return

    # Dynamic Spine-Fork + Graft Tree Mode
    valid_n = tl.minimum(tl.maximum(tl.load(tree_next_slot_ptr), 1), W)
    # CRITICAL: target verify shares dl_lengths as _vt_lengths (vt_live = dl_lengths[0] + 1).
    # In tree mode, all nodes [0 .. valid_n - 1] are active tree nodes (including backup
    # branches placed by init_tree / step_tree), so update dl_lengths to valid_n - 1 so
    # VT MaskTail / sm120_lowm_moe computes every active node and skips only unused pad slots.
    tl.store(dl_lengths_ptr, valid_n - 1)

    # Pad any unfilled trailing slots (if DL stopped early) with harmless dummy root child
    # while leaving them unlinked in retrieve_next_token/sibling.
    bonus = tl.load(tree_tokens_ptr + 0)
    for j in range(W):
        if j >= valid_n:
            tl.store(tree_parents_ptr + j, 0)
            tl.store(tree_tokens_ptr + j, bonus)
        tl.store(retrieve_index_ptr + j, j)
        tl.store(retrieve_next_token_ptr + j, -1)
        tl.store(retrieve_next_sibling_ptr + j, -1)

    # Link children in ascending node order (primary child first, then backup siblings).
    # Also compute depths -> positions = P + depth.
    tl.store(positions_ptr + 0, P)
    for j in range(1, W):
        p = tl.load(tree_parents_ptr + j)
        p_pos = tl.load(positions_ptr + p)
        tl.store(positions_ptr + j, p_pos + 1)
        if j < valid_n:
            first_ch = tl.load(retrieve_next_token_ptr + p)
            if first_ch < 0:
                tl.store(retrieve_next_token_ptr + p, j)
            else:
                cur = first_ch
                nxt = tl.load(retrieve_next_sibling_ptr + cur)
                while nxt >= 0:
                    cur = nxt
                    nxt = tl.load(retrieve_next_sibling_ptr + cur)
                tl.store(retrieve_next_sibling_ptr + cur, j)


class LumoTreeDraftWorkspace:
    """Fixed-address GPU buffers for zero-sync dynamic spine-fork + Graft drafting (W <= 8)."""

    def __init__(self, *, W: int, support_k: int, device: torch.device) -> None:
        self.W = int(W)
        self.support_k = int(support_k)
        self.device = device
        self.tree_mode = torch.zeros((1,), dtype=torch.int32, device=device)
        self.tree_next_slot = torch.zeros((1,), dtype=torch.int32, device=device)
        self.tree_spine_node = torch.zeros((1,), dtype=torch.int32, device=device)
        self.tree_parents = torch.arange(-1, W - 1, dtype=torch.int32, device=device)
        self.tree_tokens = torch.zeros((W,), dtype=torch.int64, device=device)
        self.tree_q_probs = torch.zeros((W, support_k), dtype=torch.float32, device=device)
        self.tree_q_toks = torch.zeros((W, support_k), dtype=torch.int64, device=device)
        self.step_top4_toks = torch.zeros((4,), dtype=torch.int64, device=device)
        self.step_top4_probs = torch.zeros((4,), dtype=torch.float32, device=device)
        self.graft_toks = torch.zeros((2,), dtype=torch.int64, device=device)
        self.graft_cnt = torch.zeros((1,), dtype=torch.int32, device=device)
        self.pld_hit = torch.zeros((1,), dtype=torch.int32, device=device)
        self.retrieve_index = torch.arange(W, dtype=torch.int64, device=device)
        self.retrieve_next_token = torch.full((W,), -1, dtype=torch.int64, device=device)
        self.retrieve_next_sibling = torch.full((W,), -1, dtype=torch.int64, device=device)
        self.positions = torch.zeros((W,), dtype=torch.int64, device=device)
        self._zero_i32 = torch.zeros((1,), dtype=torch.int32, device=device)
        self.dummy_custom_mask = torch.ones((1,), dtype=torch.bool, device=device)

    def lookup_graft(self, pld_engine, req_pool_indices: torch.Tensor, primary_tok: torch.Tensor) -> None:
        if pld_engine is None:
            self.graft_cnt.zero_()
            self.pld_hit.zero_()
            return
        _lumotree_graft_lookup_gpu_kernel[(1,)](
            req_pool_indices[:1],
            pld_engine.pool_to_slot,
            pld_engine.last_used,
            pld_engine.hist_buf,
            pld_engine.hist_len,
            pld_engine.prompt_buf,
            pld_engine.prompt_len,
            primary_tok.reshape(-1),
            self.graft_toks,
            self.graft_cnt,
            self.pld_hit,
            pld_engine.hist_buf.stride(0),
            pld_engine.prompt_buf.stride(0),
            MAX_SCAN=256,
            num_warps=1,
        )

    def init_tree(
        self,
        *,
        bonus_tok: torch.Tensor,
        primary_tok0: torch.Tensor,
        p0: torch.Tensor,
        root_top4_toks: torch.Tensor,
        root_top4_probs: torch.Tensor,
        spec_q_probs: torch.Tensor,
        spec_q_toks: torch.Tensor,
        dl_predicate: torch.Tensor,
        branch_p_hi: float,
        prune_tau: float,
    ) -> None:
        K = self.support_k
        K_PAD = max(16, triton.next_power_of_2(K))
        _lumotree_draft_init_kernel[(1,)](
            bonus_tok.reshape(-1),
            primary_tok0.reshape(-1),
            p0.reshape(-1),
            root_top4_toks.reshape(-1),
            root_top4_probs.reshape(-1),
            spec_q_probs.reshape(-1),
            spec_q_toks.reshape(-1),
            self.graft_toks,
            self.graft_cnt,
            self.pld_hit,
            dl_predicate.reshape(-1),
            self.tree_mode,
            self.tree_next_slot,
            self.tree_spine_node,
            self.tree_parents,
            self.tree_tokens,
            self.tree_q_probs,
            self.tree_q_toks,
            float(branch_p_hi),
            float(prune_tau),
            W=self.W,
            K=K,
            K_PAD=K_PAD,
            num_warps=1,
        )

    def step_tree(
        self,
        *,
        while_iter: torch.Tensor,
        draft_tokens_topk1: torch.Tensor,
        vt_conf_buf: torch.Tensor,
        draft_support_probs: torch.Tensor,
        draft_support_tokens: torch.Tensor,
        dl_predicate: torch.Tensor,
        branch_p_hi: float,
        prune_tau: float,
    ) -> None:
        K = self.support_k
        K_PAD = max(16, triton.next_power_of_2(K))
        _lumotree_draft_step_kernel[(1,)](
            while_iter.reshape(-1),
            draft_tokens_topk1[0],
            vt_conf_buf[0],
            draft_support_probs[0],
            draft_support_tokens[0],
            self.step_top4_toks,
            self.step_top4_probs,
            dl_predicate.reshape(-1),
            self.tree_mode,
            self.tree_next_slot,
            self.tree_spine_node,
            self.tree_parents,
            self.tree_tokens,
            self.tree_q_probs,
            self.tree_q_toks,
            float(branch_p_hi),
            float(prune_tau),
            W=self.W,
            K=K,
            K_PAD=K_PAD,
            num_warps=1,
        )

    def build_retrieve_tables(
        self,
        *,
        dl_lengths: torch.Tensor,
        bonus_tok: torch.Tensor,
        draft_tokens_topk1: torch.Tensor,
        draft_support_probs: torch.Tensor,
        draft_support_tokens: torch.Tensor,
        seq_len: torch.Tensor,
    ) -> None:
        K = self.support_k
        K_PAD = max(16, triton.next_power_of_2(K))
        _lumotree_build_retrieve_tables_kernel[(1,)](
            self.tree_mode,
            self.tree_next_slot,
            dl_lengths.reshape(-1),
            bonus_tok.reshape(-1),
            draft_tokens_topk1[0],
            draft_support_probs[0],
            draft_support_tokens[0],
            seq_len.reshape(-1),
            self.tree_parents,
            self.tree_tokens,
            self.tree_q_probs,
            self.tree_q_toks,
            self.retrieve_index,
            self.retrieve_next_token,
            self.retrieve_next_sibling,
            self.positions,
            W=self.W,
            K=K,
            K_PAD=K_PAD,
            num_warps=1,
        )



