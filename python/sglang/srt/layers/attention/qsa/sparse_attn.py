# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

"""Validated sparse GQA operators migrated from the QSA reference branch."""

import os
from typing import Optional

import torch
import triton
import triton.language as tl

_H20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (1024, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
_L20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
_SM120_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    # Note: num_stages=3 with BLOCK_N=64 on BF16 K/V (HEAD_DIM=256) needs 141,312 B SMEM
    # (> SM120 101,376 B limit), crashing multi-batch short prefill (total_q>512, max_seq<=512)
    # on CONC=8 / minigun32. num_stages=2 fits comfortably (~74 KB) while keeping BLOCK_N=64.
    (float("inf"), (64, 4, 2)),
]


def _qsa_prefill_opt_enabled() -> bool:
    return os.environ.get("SGLANG_QSA_PREFILL_OPT", "1").strip().lower() not in (
        "",
        "0",
        "false",
        "off",
        "none",
    )


# The CPU interpreter has no device to name, and its low-precision dot is
# unreliable (bf16 operands are multiplied as raw uint16 encodings).
_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def _qsa_prefill_fp8_mode() -> str:
    """SM120 split-D coalesced QSA prefill mode (`bf16` [default] | `bf16pv` | `fp8` | `off`).

    - `bf16` (default): exact BF16 Q@K^T & P@V with coalesced FP8 KV cache loads
      (cos=1.000000, lossless on 48K/250K 5-hop needle VT, ~670 us/layer faster than uncoalesced).
    - `bf16pv`: FP8 Q@K^T (per-head q_amax, native FP8 K) + exact BF16 P@V (BN=32 nw=2 ns=2).
    - `fp8`: FP8 Q@K^T + FP8 P@V (opt-in maximum speed).
    - `off`: legacy uncoalesced paged BF16 kernel.
    """
    raw = os.environ.get("SGLANG_QSA_PREFILL_FP8", "bf16").strip().lower()
    if raw in ("", "0", "false", "off", "none"):
        return "off"
    if raw in ("bf16", "bf16_exact", "exact"):
        return "bf16"
    if raw in ("fp8", "fp8_both", "both"):
        return "fp8"
    return "bf16pv"


def _get_best_config(total_q: int):
    if (
        not _INTERPRET
        and _qsa_prefill_opt_enabled()
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 12
    ):
        table = _SM120_CONFIGS
    else:
        device_name = "" if _INTERPRET else torch.cuda.get_device_name(0)
        table = _H20_CONFIGS if "H20" in device_name else _L20_CONFIGS
    return next(cfg for limit, cfg in table if total_q <= limit)


@triton.jit
def _sparse_gqa_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_seqlens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DENSE_CAUSAL: tl.constexpr = False,
):
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    seq_start = tl.load(cu_seqlens + batch).to(tl.int64)
    seq_end = tl.load(cu_seqlens + batch + 1).to(tl.int64)
    query_relative = tl.program_id(0).to(tl.int64)
    query = seq_start + query_relative
    if query >= seq_end:
        return

    if DENSE_CAUSAL:
        row_topk = query_relative + 1
        row_limit = ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    else:
        row_topk = tl.minimum(topk, query_relative + 1)
        row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q
        + query * sq_m
        + (head_start + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + seq_start * sk_n + group * sk_h
    v_base = v + seq_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        if DENSE_CAUSAL:
            valid = current < row_topk
            token = tl.where(valid, current, 0)
        else:
            token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
            valid = token >= 0
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        ).to(q_values.dtype)
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        ).to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (head_start + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    dense_causal = indices.shape[-1] == 0
    _sparse_gqa_prefill[(max_seqlen_k, (cu_seqlens.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_seqlens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        DENSE_CAUSAL=dense_causal,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_chunk_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    topk,
    req_to_token,
    req_pool_indices,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    sr_b: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGED: tl.constexpr,
    F32_DOT: tl.constexpr,
    DENSE_CAUSAL: tl.constexpr = False,
):
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    if not PAGED:
        k_start = tl.load(cu_k + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    if DENSE_CAUSAL:
        row_topk = visible
        row_limit = ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    else:
        row_topk = tl.minimum(topk, visible)
        row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + query * sq_m
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    if PAGED:
        # k/v are the KV pool itself; top-k entries are logical positions of
        # this request, resolved to pool slots through its req_to_token row.
        req = tl.load(req_pool_indices + batch).to(tl.int64)
        slot_row = req_to_token + req * sr_b
        k_base = k + group * sk_h
        v_base = v + group * sv_h
    else:
        k_base = k + k_start * sk_n + group * sk_h
        v_base = v + k_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        if DENSE_CAUSAL:
            valid_causal = current < visible
            token = tl.where(valid_causal, current, 0)
        else:
            token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        if PAGED:
            # Bounded by kv_len too, so a stray index never walks req_to_token
            # past this request; slot * row stride overflows int32 past ~4M slots.
            if DENSE_CAUSAL:
                valid = (current < visible) & (current < kv_len)
            else:
                valid = (token >= 0) & (token < kv_len)
            slot = tl.load(slot_row + token, mask=valid, other=0).to(tl.int64)
            keys = tl.load(
                k_base + slot[None, :] * sk_n + offs_d[:, None] * sk_d,
                mask=valid[None, :],
                other=0.0,
            ).to(q_values.dtype)
            values = tl.load(
                v_base + slot[:, None] * sv_n + offs_d[None, :] * sv_d,
                mask=valid[:, None],
                other=0.0,
            ).to(q_values.dtype)
        else:
            valid = (current < visible) if DENSE_CAUSAL else (token >= 0)
            keys = tl.load(
                k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
                mask=valid[None, :],
                other=0.0,
            ).to(q_values.dtype)
            values = tl.load(
                v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
                mask=valid[:, None],
                other=0.0,
            ).to(q_values.dtype)
        if F32_DOT:
            qk = tl.dot(
                q_values.to(tl.float32), keys.to(tl.float32), input_precision="ieee"
            )
        else:
            qk = tl.dot(q_values, keys)
        scores = tl.where(valid[None, :], qk, -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        if F32_DOT:
            accumulator = tl.dot(
                probabilities.to(values.dtype).to(tl.float32),
                values.to(tl.float32),
                accumulator * alpha[:, None],
                input_precision="ieee",
            )
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype), values, accumulator * alpha[:, None]
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_fwd_interface_triton_ck(
    q,
    k,
    v,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    req_to_token: Optional[torch.Tensor] = None,
    req_pool_indices: Optional[torch.Tensor] = None,
):
    """Chunk prefill over each request's full context.

    Packed (default): k/v hold every request's [0, kv_lens[b]) K/V back to back
    from cu_k[b], and indices are positions within that segment.

    Paged (req_to_token and req_pool_indices given): k/v are the KV pool
    [slots, kv heads, D] read in place, indices are the request's logical
    positions resolved as req_to_token[req_pool_indices[b], position]; cu_k is
    unused and may be None. Same loads and arithmetic order as packed, so the
    output is bitwise identical.
    """
    paged = req_to_token is not None
    if paged:
        if req_pool_indices is None:
            raise ValueError("paged chunk prefill needs req_pool_indices")
        if k.dim() != 3 or v.dim() != 3:
            raise ValueError("paged chunk prefill needs a [slots, heads, dim] KV pool")
    else:
        k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    dense_causal = indices.shape[-1] == 0
    _sparse_gqa_chunk_prefill[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        # Unused pointers get a live int32 tensor rather than None.
        cu_q if paged else cu_k,
        kv_lens,
        scale,
        indices.shape[-1],
        req_to_token if paged else cu_q,
        req_pool_indices if paged else cu_q,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        req_to_token.stride(0) if paged else 0,
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        PAGED=paged,
        F32_DOT=_INTERPRET,
        DENSE_CAUSAL=dense_causal,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _fa2_valid_counts(
    seq_lens,
    indices,
    counts,
    topk: tl.constexpr,
    stride_i: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_TOPK)
    length = tl.load(seq_lens + row)
    positions = tl.load(
        indices + row * stride_i + cols,
        mask=cols < topk,
        other=-1,
    )
    valid = (positions >= 0) & (positions < length)
    tl.store(counts + row, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit
def _fa2_prefix_sum(counts, cu_k, batch, BLOCK_B: tl.constexpr):
    rows = tl.arange(0, BLOCK_B)
    valid_rows = rows < batch
    row_counts = tl.load(counts + rows, mask=valid_rows, other=0)
    tl.store(cu_k, 0)
    tl.store(cu_k + rows + 1, tl.cumsum(row_counts, 0), mask=valid_rows)


def qwen_sparse_fa2_cu_seqlens_triton(
    seq_lens, indices, counts, cu_k, batch, topk, block_b: Optional[int] = None
):
    block_b = block_b or triton.next_power_of_2(batch)
    # Count one request per program. The previous implementation formed a
    # [next_power_of_2(topk), next_power_of_2(batch)] tensor in one program;
    # topk=2051 and batch=512 therefore exceeded Triton's 1M-element limit.
    _fa2_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )
    # Prefix sum is only over the batch dimension and remains a small 1-D
    # tensor, including during CUDA graph capture.
    _fa2_prefix_sum[(1,)](
        counts,
        cu_k,
        batch,
        BLOCK_B=block_b,
        num_warps=8,
    )


@triton.jit
def _compact_kv(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    )
    src = slots[:, None] * heads * dim + head * dim + dims[None, :]
    dst = (pack_start + cols)[:, None] * heads * dim + head * dim + dims[None, :]
    mask = valid[:, None] & (dims[None, :] < dim)
    tl.store(out_k + dst, tl.load(k + src, mask=mask, other=0.0), mask=mask)
    tl.store(out_v + dst, tl.load(v + src, mask=mask, other=0.0), mask=mask)


def qwen_sparse_valid_counts_triton(seq_lens, indices, counts, batch, topk):
    """Valid-count pass alone, for consumers that need per-row lengths but
    not the packed cu_seqlens prefix sum (trtllm paged decode packs rows at
    a fixed page-aligned stride instead)."""
    _fa2_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )


def qwen_sparse_kv_extraction_compact_triton(
    k, v, req_to_token, req_indices, indices, seq_lens, cu_k, out_k, out_v, batch, topk
):
    _, heads, dim = k.shape
    block_topk = 16
    _compact_kv[(batch, heads, triton.cdiv(topk, block_topk))](
        k,
        v,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        out_k,
        out_v,
        topk,
        heads,
        dim,
        req_to_token.stride(0),
        indices.stride(0),
        BLOCK_TOPK=block_topk,
        BLOCK_D=triton.next_power_of_2(dim),
        num_warps=8,
    )


@triton.jit
def _sparse_gqa_chunk_prefill_paged(
    q,
    k_buf,
    v_buf,
    out,
    indices,
    req_to_token,
    req_pool_indices,
    cu_q,
    kv_lens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    srt_b: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DENSE_CAUSAL: tl.constexpr = False,
):
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    req_idx = tl.load(req_pool_indices + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    if DENSE_CAUSAL:
        row_topk = visible
        row_limit = ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    else:
        row_topk = tl.minimum(topk, visible)
        row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + query * sq_m
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k_buf + group * sk_h
    v_base = v_buf + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    rt_row = req_to_token + req_idx * srt_b
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        if DENSE_CAUSAL:
            valid = current < visible
            token = tl.where(valid, current, 0)
        else:
            token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
            valid = token >= 0
        phys = tl.load(rt_row + token.to(tl.int64), mask=valid, other=0).to(tl.int64)
        keys = tl.load(
            k_base + phys[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        ).to(q_values.dtype)
        values = tl.load(
            v_base + phys[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        ).to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


@triton.jit
def _sparse_gqa_prefill_paged_splitd_fp8(
    q,
    k_buf,
    v_buf,
    out,
    indices,
    req_to_token,
    req_pool_indices,
    cu_q,
    kv_lens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    srt_b: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    Q_FP8: tl.constexpr = True,
    PV_FP8: tl.constexpr = True,
    DENSE_CAUSAL: tl.constexpr = False,
):
    """SM120 Split-D coalesced paged sparse/dense GQA prefill (reads FP8 KV cache natively)."""
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return

    req_idx = tl.load(req_pool_indices + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    if DENSE_CAUSAL:
        row_topk = visible
        row_limit = ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    else:
        row_topk = tl.minimum(topk, visible)
        row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)

    offs_h = tl.arange(0, BLOCK_M)
    h_mask = offs_h < GROUP_SIZE
    offs_d0 = tl.arange(0, HALF_D)
    offs_d1 = HALF_D + offs_d0
    q_dtype = q.dtype.element_ty

    q_base = q + query * sq_m + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
    sm_log2 = scale * 1.4426950408
    if Q_FP8:
        q0_f = tl.load(
            q_base + offs_d0[None, :] * sq_d, mask=h_mask[:, None], other=0.0
        ).to(tl.float32)
        q1_f = tl.load(
            q_base + offs_d1[None, :] * sq_d, mask=h_mask[:, None], other=0.0
        ).to(tl.float32)
        q0_s = q0_f * sm_log2
        q1_s = q1_f * sm_log2
        # Per-head dynamic E4M3 quantization (zero inter-head scale crushing)
        q_amax = tl.maximum(
            tl.max(tl.abs(q0_s), axis=1), tl.max(tl.abs(q1_s), axis=1)
        )
        q_amax = tl.maximum(q_amax, 1e-12)
        q_scale_inv = 448.0 / q_amax
        q_scale = q_amax * (1.0 / 448.0)
        q0 = (q0_s * q_scale_inv[:, None]).to(tl.float8e4nv)
        q1 = (q1_s * q_scale_inv[:, None]).to(tl.float8e4nv)
    else:
        q0 = (
            tl.load(q_base + offs_d0[None, :] * sq_d, mask=h_mask[:, None], other=0.0)
            * sm_log2
        ).to(q_dtype)
        q1 = (
            tl.load(q_base + offs_d1[None, :] * sq_d, mask=h_mask[:, None], other=0.0)
            * sm_log2
        ).to(q_dtype)

    k_base = k_buf + group * sk_h
    v_base = v_buf + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    rt_row = req_to_token + req_idx * srt_b

    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    acc0 = tl.zeros([BLOCK_M, HALF_D], tl.float32)
    acc1 = tl.zeros([BLOCK_M, HALF_D], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)

    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        if DENSE_CAUSAL:
            valid = current < visible
            token = tl.where(valid, current, 0)
        else:
            token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
            valid = token >= 0
        phys = tl.load(rt_row + token.to(tl.int64), mask=valid, other=0).to(tl.int64)

        k0 = tl.load(
            k_base + phys[:, None] * sk_n + offs_d0[None, :] * sk_d,
            mask=valid[:, None],
            other=0.0,
        )
        k1 = tl.load(
            k_base + phys[:, None] * sk_n + offs_d1[None, :] * sk_d,
            mask=valid[:, None],
            other=0.0,
        )
        if Q_FP8:
            qk = tl.dot(q0, tl.trans(k0))
            qk = tl.dot(q1, tl.trans(k1), qk)
            scores = tl.where(valid[None, :], qk * q_scale[:, None], -float("inf"))
        else:
            qk = tl.dot(q0, tl.trans(k0.to(q_dtype)))
            qk = tl.dot(q1, tl.trans(k1.to(q_dtype)), qk)
            scores = tl.where(valid[None, :], qk, -float("inf"))

        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probs = tl.math.exp2(scores - next_max[:, None])

        v0 = tl.load(
            v_base + phys[:, None] * sv_n + offs_d0[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        v1 = tl.load(
            v_base + phys[:, None] * sv_n + offs_d1[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        if PV_FP8:
            p_fp8 = (probs * 448.0).to(tl.float8e4nv)
            acc0 = tl.dot(p_fp8, v0, acc0 * alpha[:, None])
            acc1 = tl.dot(p_fp8, v1, acc1 * alpha[:, None])
        else:
            p_bf = probs.to(q_dtype)
            acc0 = tl.dot(p_bf, v0.to(q_dtype), acc0 * alpha[:, None])
            acc1 = tl.dot(p_bf, v1.to(q_dtype), acc1 * alpha[:, None])

        normalizer = normalizer * alpha + tl.sum(probs, 1)
        max_value = next_max

    inv_l = ((1.0 / 448.0) if PV_FP8 else 1.0) / normalizer[:, None]
    out_base = out + query * so_m + (group * GROUP_SIZE + offs_h[:, None]) * so_h
    tl.store(
        out_base + offs_d0[None, :] * so_d,
        (acc0 * inv_l).to(q_dtype),
        mask=h_mask[:, None],
    )
    tl.store(
        out_base + offs_d1[None, :] * so_d,
        (acc1 * inv_l).to(q_dtype),
        mask=h_mask[:, None],
    )


def sparse_gqa_fwd_interface_triton_paged(
    q,
    k_buf,
    v_buf,
    indices,
    req_to_token,
    req_pool_indices,
    cu_q,
    kv_lens,
    scale,
    max_q: Optional[int] = None,
    fp8_mode: Optional[str] = None,
):
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_buf.shape[1]
    group_size = num_q_heads // num_kv_heads
    if max_q is None:
        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    out = torch.empty_like(q)
    if max_q == 0 or total_q == 0:
        return out
    block_m = max(16, triton.next_power_of_2(group_size))
    dense_causal = indices.shape[-1] == 0
    mode = _qsa_prefill_fp8_mode() if fp8_mode is None else fp8_mode
    use_splitd_fp8 = (
        mode != "off"
        and k_buf.dtype == torch.float8_e4m3fn
        and v_buf.dtype == torch.float8_e4m3fn
        and head_dim % 2 == 0
        and triton.next_power_of_2(head_dim // 2) == head_dim // 2
        and q.is_cuda
        and torch.cuda.get_device_capability(q.device)[0] >= 12
        and q.stride(2) == 1
        and k_buf.stride(2) == 1
        and v_buf.stride(2) == 1
    )
    if use_splitd_fp8:
        q_fp8 = mode in ("bf16pv", "fp8")
        pv_fp8 = mode == "fp8"
        if mode == "bf16pv":
            bn, nw, ns = 32, 2, 2
        else:
            # Both exact `bf16` (5,273 us) and `fp8` (~3,400 us) peak at BN=64, nw=2, ns=1 on SM120.
            bn, nw, ns = 64, 2, 1
        _sparse_gqa_prefill_paged_splitd_fp8[
            (max_q, (cu_q.shape[0] - 1) * num_kv_heads)
        ](
            q,
            k_buf,
            v_buf,
            out,
            indices,
            req_to_token,
            req_pool_indices,
            cu_q,
            kv_lens,
            scale,
            indices.shape[-1],
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k_buf.stride(0),
            k_buf.stride(1),
            k_buf.stride(2),
            v_buf.stride(0),
            v_buf.stride(1),
            v_buf.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            indices.stride(0),
            indices.stride(1) if indices.ndim == 3 else 0,
            indices.stride(2) if indices.ndim == 3 else indices.stride(1),
            req_to_token.stride(0),
            NUM_KV_HEADS=num_kv_heads,
            GROUP_SIZE=group_size,
            BLOCK_M=block_m,
            BLOCK_N=bn,
            HEAD_DIM=head_dim,
            HALF_D=head_dim // 2,
            Q_FP8=q_fp8,
            PV_FP8=pv_fp8,
            DENSE_CAUSAL=dense_causal,
            num_warps=nw,
            num_stages=ns,
        )
        return out

    block_n, warps, stages = _get_best_config(total_q)
    _sparse_gqa_chunk_prefill_paged[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k_buf,
        v_buf,
        out,
        indices,
        req_to_token,
        req_pool_indices,
        cu_q,
        kv_lens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_buf.stride(0),
        k_buf.stride(1),
        k_buf.stride(2),
        v_buf.stride(0),
        v_buf.stride(1),
        v_buf.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        req_to_token.stride(0),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        DENSE_CAUSAL=dense_causal,
        num_warps=warps,
        num_stages=stages,
    )
    return out


__all__ = [
    "qwen_sparse_fa2_cu_seqlens_triton",
    "qwen_sparse_valid_counts_triton",
    "qwen_sparse_kv_extraction_compact_triton",
    "sparse_gqa_fwd_interface_triton",
    "sparse_gqa_fwd_interface_triton_ck",
    "sparse_gqa_fwd_interface_triton_paged",
]
