# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.
# The opt-in request-relative prefill logits and key splitting (SGLANG_QSA_RELATIVE_PREFILL,
# default 0) are backported from jpezzulli/sglang-rtxpro6000 commit d4703ed (Apache-2.0).
# Key-split absolute prefill (SGLANG_QSA_MQA_KSPLIT=1, bit-identical logits) added for flash-next-fast.

"""Weight-free TileLang MQA operators for the simple QSA indexer.

The CUDA kernels are reduced versions of the previously validated Qwen MQA
kernels: the per-head weight input and all unrelated feature branches are
removed. Torch implementations are kept as the only fallback and reference.
"""

import logging
import math
import os
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.common import get_device_core_count

logger = logging.getLogger(__name__)
_HB_1K_QSA_OPT = os.environ.get("HB_1K_QSA_OPT", "0") == "1"
_HB_1K_QSA_LOGGED = False

try:
    import flashinfer.comm  # noqa: F401
except ImportError:
    pass

try:
    import tilelang
    from tilelang import language as T

    HAS_TILELANG = True
except ImportError:
    tilelang = None
    T = None
    HAS_TILELANG = False


_PB_TRIM2 = os.environ.get("HBMTP_PB_TRIM2", "0") == "1"
_QSA_MQA_REUSE_LOGITS = os.environ.get("SGLANG_QSA_MQA_REUSE_LOGITS", "1") == "1"
_QSA_MQA_TRITON = os.environ.get("SGLANG_QSA_MQA_TRITON", "1") == "1"
_QSA_MQA_TRITON_BK = int(os.environ.get("SGLANG_QSA_MQA_TRITON_BK", "64"))
_QSA_MQA_TRITON_SPLITS = int(os.environ.get("SGLANG_QSA_MQA_TRITON_SPLITS", "128"))
_QSA_MQA_TRITON_WARPS = int(os.environ.get("SGLANG_QSA_MQA_TRITON_WARPS", "4"))
_DECODE_LOGITS_BUF: dict[tuple, torch.Tensor] = {}
_LOGGED_REUSE_LOGITS = False
_LOGGED_TRITON_MQA = False

import triton
import triton.language as tl
from sglang.kernels.triton_pdl import PDL, pdl_trigger, pdl_wait


@triton.jit
def _triton_qsa_mqa_decode_kernel(
    q_ptr,
    k_ptr,
    pt_ptr,
    ctx_ptr,
    logits_ptr,
    vt_ptr,
    stride_qb,
    stride_qh,
    stride_kp,
    stride_kt,
    stride_ptb,
    stride_lb,
    inv_scale,
    max_keys,
    HEADS: tl.constexpr,
    HEADS_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HAS_VT: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    bx = tl.program_id(0)
    sp = tl.program_id(1)
    pdl_wait(USE_PDL)
    if HAS_VT:
        vtl = tl.maximum(tl.load(vt_ptr), 0)
        if bx > vtl:
            pdl_trigger(USE_PDL)
            return
    ctx = tl.maximum(tl.minimum(tl.load(ctx_ptr + bx), max_keys), 0)
    n_blocks = (ctx + BLOCK_K - 1) // BLOCK_K
    if sp >= n_blocks:
        pdl_trigger(USE_PDL)
        return
    offs_h = tl.arange(0, HEADS_PAD)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr + bx * stride_qb + offs_h[:, None] * stride_qh + offs_d[None, :],
        mask=offs_h[:, None] < HEADS,
        other=0.0,
    )
    q_t = tl.trans(q)
    offs_k = tl.arange(0, BLOCK_K)
    PAGES_PER_BLK: tl.constexpr = BLOCK_K // PAGE_SIZE
    if PAGES_PER_BLK == 1:
        for blk in range(sp, n_blocks, NUM_SPLITS):
            pos = blk * BLOCK_K + offs_k
            valid = pos < ctx
            p_idx = tl.maximum(tl.load(pt_ptr + bx * stride_ptb + blk), 0).to(tl.int64)
            k = tl.load(
                k_ptr + p_idx * stride_kp + offs_k[:, None] * stride_kt + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            scores = tl.dot(k, q_t, out_dtype=tl.float32)
            out = tl.sum(tl.maximum(scores, 0.0), axis=1) * inv_scale
            tl.store(logits_ptr + bx * stride_lb + pos, out, mask=valid)
    else:
        sub_p = offs_k // PAGE_SIZE
        in_p = offs_k % PAGE_SIZE
        for blk in range(sp, n_blocks, NUM_SPLITS):
            pos = blk * BLOCK_K + offs_k
            valid = pos < ctx
            p_idx = tl.maximum(
                tl.load(
                    pt_ptr + bx * stride_ptb + blk * PAGES_PER_BLK + sub_p,
                    mask=valid,
                    other=0,
                ),
                0,
            ).to(tl.int64)
            k = tl.load(
                k_ptr + p_idx[:, None] * stride_kp + in_p[:, None] * stride_kt + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            scores = tl.dot(k, q_t, out_dtype=tl.float32)
            out = tl.sum(tl.maximum(scores, 0.0), axis=1) * inv_scale
            tl.store(logits_ptr + bx * stride_lb + pos, out, mask=valid)
    pdl_trigger(USE_PDL)


def _get_decode_logits_buf(rows: int, max_model_len: int, device: torch.device) -> torch.Tensor:
    key = (device, max_model_len)
    buf = _DECODE_LOGITS_BUF.get(key)
    capturing = torch.cuda.is_current_stream_capturing()
    if buf is not None and buf.shape[0] >= rows:
        return buf[:rows, :max_model_len]
    if capturing or max_model_len < 1024 or (key not in _DECODE_LOGITS_BUF and len(_DECODE_LOGITS_BUF) >= 4):
        return torch.full((rows, max_model_len), -float("inf"), dtype=torch.float32, device=device)
    cap_rows = max(64, rows)
    buf = torch.full((cap_rows, max_model_len), -float("inf"), dtype=torch.float32, device=device)
    _DECODE_LOGITS_BUF[key] = buf
    global _LOGGED_REUSE_LOGITS
    if not _LOGGED_REUSE_LOGITS:
        _LOGGED_REUSE_LOGITS = True
        logger.info(
            "[hb-normal-exact] QSA MQA reused -inf logits buffer active (cap_rows=%d, max_model_len=%d)",
            cap_rows,
            max_model_len,
        )
    return buf[:rows, :max_model_len]


def _validate_q(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {q.shape}")


def _validate_k(k: torch.Tensor) -> None:
    if k.ndim != 3 or k.shape[1] != 1 or k.shape[2] <= 0:
        raise ValueError(f"QSA MQA requires k [tokens, 1, head_dim], got {k.shape}")


def torch_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for packed, variable-length prefill MQA."""

    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    scores = torch.einsum("mhd,nd->mnh", q.float(), k[:, 0].float())
    logits = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    columns = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
    valid = (columns >= row_starts.to(q.device).reshape(-1, 1)) & (
        columns < row_ends.to(q.device).reshape(-1, 1)
    )
    return logits.masked_fill(~valid, -float("inf"))


def _validate_decode_inputs(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
) -> None:
    _validate_q(q)
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError(
            "QSA decode cache must be [pages, page_size, 1, head_dim], "
            f"got {tuple(k_cache.shape)}"
        )
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if page_table.ndim != 2 or page_table.shape[0] != q.shape[0]:
        raise ValueError("QSA decode page table must have one row per query")
    if context_lens.numel() != q.shape[0]:
        raise ValueError("QSA decode context lengths must have one entry per query")


def torch_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Torch reference for variable-length paged decode MQA."""

    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    batch = q.shape[0]
    page_size = k_cache.shape[1]
    total = page_table.shape[1] * page_size
    gathered = k_cache[page_table.long().clamp_min(0).reshape(-1), :, 0].reshape(
        batch, total, q.shape[-1]
    )
    scores = torch.einsum("bhd,bnd->bnh", q.float(), gathered.float())
    scores = torch.relu(scores).sum(dim=-1) / (score_scale or math.sqrt(q.shape[-1]))
    positions = torch.arange(total, device=q.device).unsqueeze(0)
    scores.masked_fill_(
        positions >= context_lens.to(q.device).reshape(-1, 1), -float("inf")
    )
    logits = torch.full(
        (batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
    )
    copy_len = min(total, max_model_len)
    if copy_len:
        logits[:, :copy_len] = scores[:, :copy_len]
    return logits


def _qsa_mqa_prefill_key_splits(
    rows: int,
    keys: int,
    block_q: int = 32,
    block_n: int = 64,
    sm_count: int = 188,
    waves: int = 4,
) -> int:
    """Target ``waves`` CTAs per SM using power-of-two JIT variants.

    Per-row-block bounds remain device-side. Shorter row-block intervals can
    therefore have empty splits; no host readback of Starts/Ends is needed.
    Round the target up and the global key tile cap down to powers of two.
    The fallback SM count is only a planning value for CPU-only callers.
    """
    if rows < 0 or keys < 0:
        raise ValueError("rows and keys must be nonnegative")
    if min(block_q, block_n, sm_count, waves) <= 0:
        raise ValueError("tile sizes, sm_count and waves must be positive")
    row_blocks = max(1, (rows + block_q - 1) // block_q)
    key_blocks = max(1, (keys + block_n - 1) // block_n)
    target = max(1, (sm_count * waves + row_blocks - 1) // row_blocks)
    rounded_target = 1 << (target - 1).bit_length()
    rounded_cap = 1 << (key_blocks.bit_length() - 1)
    return min(rounded_target, rounded_cap)


if HAS_TILELANG:

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
    ):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(rows, block_q), threads=threads) as bx:
                q_shared = T.alloc_shared([block_q * heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))

                T.copy(Q[row_base * heads, 0], q_shared)
                for ni in T.Pipelined(
                    T.ceildiv(end_max - start_min, block_n), num_stages=num_stages
                ):
                    T.copy(K[start_min + ni * block_n, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        Logits[row_base + qi, start_min + ni * block_n + n] = reduced[
                            n, qi
                        ]

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_ksplit_kernel(
        heads: int,
        head_dim: int,
        key_splits: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
    ):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(
                T.ceildiv(rows, block_q), key_splits, threads=threads
            ) as (bx, key_split):
                q_shared = T.alloc_shared([block_q * heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))

                T.copy(Q[row_base * heads, 0], q_shared)
                # Partition original tile ordinals, keeping the same tile origin
                # even for unaligned start_min and a partial final tile.
                num_blocks = T.ceildiv(end_max - start_min, block_n)
                ni_begin = num_blocks * key_split // key_splits
                ni_end = num_blocks * (key_split + 1) // key_splits
                # Loop from 0 like the legacy kernel; the (start, stop)
                # form gave wrong logits on GPU when a split owned a single tile.
                for nj in T.Pipelined(ni_end - ni_begin, num_stages=num_stages):
                    ni = ni_begin + nj
                    T.copy(K[start_min + ni * block_n, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        Logits[row_base + qi, start_min + ni * block_n + n] = reduced[
                            n, qi
                        ]

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def _tilelang_qsa_mqa_prefill_relative_kernel(
        heads: int,
        head_dim: int,
        block_n: int = 64,
        block_q: int = 32,
        num_stages: int = 3,
        threads: int = 512,
        key_splits: int = 1,
    ):
        """The packed prefill kernel with request-relative columns: row r's score
        for key ``Starts[r] + j`` lands in ``Logits[r, j]``, so the workspace is
        [rows, longest request] instead of [rows, all keys of the batch]. A
        second grid dimension splits each row block's key range, which keeps the
        grid full when few rows are scored.
        """
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")
        width = T.dynamic("width")

        @T.prim_func
        def kernel(
            Q: T.Tensor([rows * heads, head_dim], T.bfloat16),  # type: ignore
            K: T.Tensor([keys, head_dim], T.bfloat16),  # type: ignore
            Logits: T.Tensor([rows, width], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(T.ceildiv(rows, block_q), key_splits, threads=threads) as (
                bx,
                by,
            ):
                q_shared = T.alloc_shared([block_q * heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_n, head_dim], T.bfloat16)
                scores = T.alloc_fragment([block_n, block_q * heads], T.float32)
                scores_3d = T.reshape(scores, (block_n, block_q, heads))
                reduced = T.alloc_fragment([block_n, block_q], T.float32)
                row_base = bx * block_q
                start_min = T.alloc_var(T.int32)
                end_max = T.alloc_var(T.int32)
                start_min = 2147483647
                end_max = -2147483648
                for qi in T.serial(block_q):
                    start_min = T.min(start_min, T.min(Starts[row_base + qi], keys))
                    end_max = T.max(end_max, T.min(Ends[row_base + qi], keys))
                num_tiles = T.ceildiv(end_max - start_min, block_n)
                tiles_per_split = T.ceildiv(num_tiles, key_splits)
                tile_begin = by * tiles_per_split
                tile_count = T.max(T.min(num_tiles - tile_begin, tiles_per_split), 0)

                T.copy(Q[row_base * heads, 0], q_shared)
                for ti in T.Pipelined(tile_count, num_stages=num_stages):
                    key_base = start_min + (tile_begin + ti) * block_n
                    T.copy(K[key_base, 0], k_shared)
                    T.gemm(
                        k_shared,
                        q_shared,
                        scores,
                        transpose_B=True,
                        clear_accum=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for n, qi, head in T.Parallel(block_n, block_q, heads):
                        scores_3d[n, qi, head] = T.max(scores_3d[n, qi, head], 0.0)
                    T.reduce_sum(scores_3d, reduced, dim=-1, clear=True)
                    for qi, n in T.Parallel(block_q, block_n):
                        column = key_base + n - Starts[row_base + qi]
                        # A row block can straddle requests; keep each row to
                        # its own window.
                        if column >= 0:
                            if column < width:
                                Logits[row_base + qi, column] = reduced[n, qi]

        return kernel

    @tilelang.jit
    def _tilelang_qsa_mqa_mask_kernel(threads: int = 512, block_k: int = 4096):
        rows = T.dynamic("rows")
        keys = T.dynamic("keys")

        @T.prim_func
        def kernel(
            Logits: T.Tensor([rows, keys], T.float32),  # type: ignore
            Starts: T.Tensor([rows], T.int32),  # type: ignore
            Ends: T.Tensor([rows], T.int32),  # type: ignore
        ):
            with T.Kernel(rows, threads=threads) as bx:
                tx = T.thread_binding(0, threads, thread="threadIdx.x")
                for block in T.Pipelined(T.ceildiv(keys, block_k)):
                    for item in T.serial(block_k // threads):
                        column = block * block_k + item * threads + tx
                        if column < Starts[bx] or column >= Ends[bx]:
                            Logits[bx, column] = -T.infinity(T.float32)

        return kernel

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        groups_per_cta: int = 1,
        num_stages: int = 3,
        threads: int = 128,
        skip_dead: bool = False,
        has_vt: bool = False,
    ):
        # The validated MMA layout wants 64 GEMM rows; pages narrower than
        # that (full_page // ratio compressed views) are packed in sub-page
        # quadrants of one 64-row tile.
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        sub_pages = GROUP // page_size
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], T.bfloat16),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
            PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([batch], T.int32),  # type: ignore
            Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
            VtLens: T.Tensor([1], T.int32),  # type: ignore
            Scale: T.float32,
        ):
            with T.Kernel(
                batch,
                T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta),
                threads=threads,
            ) as (bx, group_block):
                q_shared = T.alloc_shared([heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
                scores = T.alloc_fragment([GROUP, heads], T.float32)
                reduced = T.alloc_fragment([GROUP], T.float32)
                row_live = (not has_vt) or (bx <= T.max(VtLens[0], 0))
                if row_live:
                    if not skip_dead:
                        T.copy(Q[bx, 0, :, :], q_shared)
                    context_len = ContextLens[bx]
                    if not skip_dead or group_block * groups_per_cta * GROUP < context_len:
                        if skip_dead:
                            T.copy(Q[bx, 0, :, :], q_shared)
                        for gi in T.Pipelined(groups_per_cta, num_stages=num_stages):
                            group = group_block * groups_per_cta + gi
                            if group * GROUP < context_len:
                                # Python-level unroll: sub_pages is a compile-time
                                # constant and TileLang's pipeliner rejects dynamic
                                # inner loops around shared-memory copies.
                                for sp in range(sub_pages):
                                    if (group * sub_pages + sp) * page_size < context_len:
                                        T.copy(
                                            KCache[
                                                PageTable[bx, group * sub_pages + sp],
                                                :,
                                                0,
                                                :,
                                            ],
                                            k_shared[sp * page_size : (sp + 1) * page_size, :],
                                        )
                                T.gemm(
                                    k_shared,
                                    q_shared,
                                    scores,
                                    transpose_B=True,
                                    clear_accum=True,
                                    policy=T.GemmWarpPolicy.FullCol,
                                )
                                for token, head in T.Parallel(GROUP, heads):
                                    scores[token, head] = T.max(scores[token, head], 0.0)
                                T.reduce_sum(scores, reduced, dim=1, clear=True)
                                for token in T.Parallel(GROUP):
                                    position = group * GROUP + token
                                    if position < context_len:
                                        Logits[bx, position] = reduced[token] / Scale

        return kernel


    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        }
    )
    def _tilelang_qsa_mqa_decode_persistent_kernel(
        heads: int,
        head_dim: int,
        page_size: int = 64,
        k_ctas: int = 16,
        num_stages: int = 3,
        threads: int = 128,
        has_vt: bool = False,
    ):
        """Persistent strided-K TensorCore QSA decode scorer.

        Launches (batch, k_ctas) CTAs (e.g. 256 instead of 16,384), exits
        immediately when context_len <= skip_le_topk (where fast_topk runs
        naive_topk without reading logits), and loads Q[bx] once per CTA while
        keeping full SM120 TensorCore MMA throughput across 4K-256K contexts.
        """
        GROUP = 64
        assert GROUP % page_size == 0, page_size
        sub_pages = GROUP // page_size
        batch = T.dynamic("batch")
        pages = T.dynamic("pages")
        max_pages = T.dynamic("max_pages")
        max_model_len = T.dynamic("max_model_len")

        @T.prim_func
        def kernel(
            Q: T.Tensor([batch, 1, heads, head_dim], T.bfloat16),  # type: ignore
            KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
            PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
            ContextLens: T.Tensor([batch], T.int32),  # type: ignore
            Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
            VtLens: T.Tensor([1], T.int32),  # type: ignore
            SkipLeTopk: T.int32,
            Scale: T.float32,
        ):
            with T.Kernel(batch, k_ctas, threads=threads) as (bx, k_cta):
                q_shared = T.alloc_shared([heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([GROUP, head_dim], T.bfloat16)
                scores = T.alloc_fragment([GROUP, heads], T.float32)
                reduced = T.alloc_fragment([GROUP], T.float32)
                row_live = (not has_vt) or (bx <= T.max(VtLens[0], 0))
                if row_live:
                    context_len = ContextLens[bx]
                    if context_len > SkipLeTopk:
                        eff_len = T.min(context_len, max_model_len)
                        num_groups = T.ceildiv(eff_len, GROUP)
                        if k_cta < num_groups:
                            T.copy(Q[bx, 0, :, :], q_shared)
                            iters = T.ceildiv(num_groups - k_cta, k_ctas)
                            for gi in T.Pipelined(iters, num_stages=num_stages):
                                group = k_cta + gi * k_ctas
                                for sp in range(sub_pages):
                                    if (group * sub_pages + sp) * page_size < eff_len:
                                        T.copy(
                                            KCache[
                                                PageTable[bx, group * sub_pages + sp],
                                                :,
                                                0,
                                                :,
                                            ],
                                            k_shared[sp * page_size : (sp + 1) * page_size, :],
                                        )
                                T.gemm(
                                    k_shared,
                                    q_shared,
                                    scores,
                                    transpose_B=True,
                                    clear_accum=True,
                                    policy=T.GemmWarpPolicy.FullCol,
                                )
                                for token, head in T.Parallel(GROUP, heads):
                                    scores[token, head] = T.max(scores[token, head], 0.0)
                                T.reduce_sum(scores, reduced, dim=1, clear=True)
                                for token in T.Parallel(GROUP):
                                    if group * GROUP + token < eff_len:
                                        Logits[bx, group * GROUP + token] = reduced[token] / Scale

        return kernel


def tilelang_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
    for_topk_only: bool = False,
) -> torch.Tensor:
    """Validated TileLang packed prefill kernel with weights removed."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    if not rows or not keys:
        logits = torch.zeros((rows, keys), dtype=torch.float32, device=q.device)
        return logits.masked_fill_(
            torch.ones_like(logits, dtype=torch.bool), -float("inf")
        )
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    padding = (-rows) % block_q
    padded_rows = rows + padding
    # When feeding fast_topk directly, only [starts[r], ends[r]) is ever read.
    # Scaling q by an exact power of 2 near 1/score_scale shifts only the BF16
    # exponent (0 mantissa rounding -> exact rank order!) while keeping logits
    # in the same FP16 coarse-bin range for fast_topk's Stage-1 histogram.
    if for_topk_only:
        logits = torch.empty((padded_rows, keys), dtype=torch.float32, device=q.device)
        scale_val = score_scale or math.sqrt(head_dim)
        inv_pow2 = math.ldexp(1.0, -int(round(math.log2(scale_val))))
        q_padded = (q.to(torch.bfloat16) * inv_pow2).contiguous()
    else:
        logits = torch.zeros((padded_rows, keys), dtype=torch.float32, device=q.device)
        q_padded = q.to(torch.bfloat16).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    if envs.SGLANG_QSA_MQA_KSPLIT.get() == "1":
        sm_count = (
            torch.cuda.get_device_properties(q.device).multi_processor_count
            if q.is_cuda
            else 188
        )
        key_splits = _qsa_mqa_prefill_key_splits(
            padded_rows, keys, block_q=block_q, sm_count=sm_count
        )
        _tilelang_qsa_mqa_prefill_ksplit_kernel(
            heads=heads, head_dim=head_dim, block_q=block_q, key_splits=key_splits
        )(
            q_padded.reshape(-1, head_dim),
            k[:, 0].to(torch.bfloat16).contiguous(),
            logits,
            starts,
            ends,
        )
    else:
        _tilelang_qsa_mqa_prefill_kernel(heads=heads, head_dim=head_dim, block_q=block_q)(
            q_padded.reshape(-1, head_dim),
            k[:, 0].to(torch.bfloat16).contiguous(),
            logits,
            starts,
            ends,
        )
    # A leading-dimension slice that retains every column is already
    # contiguous, so do not copy this large matrix again when removing padding.
    logits = logits[:rows]
    if not for_topk_only:
        logits.div_(score_scale or math.sqrt(head_dim))
        _tilelang_qsa_mqa_mask_kernel()(logits, starts[:rows], ends[:rows])
    return logits


# Key-split levels for the relative prefill kernel; few levels bound the
# TileLang specializations.
_PREFILL_KEY_SPLIT_LEVELS = (1, 2, 4, 8, 16, 32, 64)


def _prefill_key_splits(row_blocks: int, width: int, block_n: int, device) -> int:
    """Enough key splits for about two CTAs per SM, never more than the tiles."""
    wanted = -(-2 * get_device_core_count(device.index or 0) // max(row_blocks, 1))
    max_useful = max(1, -(-width // block_n))
    for level in _PREFILL_KEY_SPLIT_LEVELS:
        if level >= wanted or level >= max_useful:
            return level
    return _PREFILL_KEY_SPLIT_LEVELS[-1]


def torch_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Reference for the request-relative layout: ``out[r, j]`` is row r's
    score for key ``row_starts[r] + j`` for ``j < row_ends[r] - row_starts[r]``,
    and -inf elsewhere.
    """
    rows, keys = q.shape[0], k.shape[0]
    width = max(int(width), 1)
    # The absolute reference validates the operands (shape, head dimension,
    # empty ranges), so an empty key set is checked exactly like a full one.
    full = torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)
    if not keys:
        # It has no column to gather here: every width column is outside every
        # row's window, matching the TileLang layout helper's shape and dtype.
        # (The indexer short-circuits empty compressed keys, so this only
        # guards direct callers of the reference.)
        return torch.full(
            (rows, width), -float("inf"), dtype=torch.float32, device=q.device
        )
    columns = row_starts.to(q.device).long().reshape(-1, 1) + torch.arange(
        width, device=q.device
    )
    valid = columns < row_ends.to(q.device).long().reshape(-1, 1)
    gathered = full.gather(1, columns.clamp(max=max(k.shape[0] - 1, 0)))
    return gathered.masked_fill(~valid, -float("inf"))


def tilelang_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Packed prefill scoring into request-relative columns.

    Returns fp32 [rows, width] where ``[r, :row_ends[r] - row_starts[r]]`` holds
    the same values ``tilelang_qsa_mqa_prefill`` puts at
    ``[r, row_starts[r]:row_ends[r]]``. Columns past a row's length are left
    undefined: callers must read only each row's own section (the fast top-k
    reads ``[start, start + length)``). ``width`` must cover the longest row
    and comes from host lengths, so no device sync is needed to size it.
    """

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_q(q)
    _validate_k(k)
    rows, keys = q.shape[0], k.shape[0]
    width = max(int(width), 1)
    if not rows or not keys:
        return torch.full(
            (rows, width), -float("inf"), dtype=torch.float32, device=q.device
        )
    heads, head_dim = q.shape[1:]
    block_q = max(1, 128 // heads)
    block_n = 64
    padding = (-rows) % block_q
    padded_rows = rows + padding
    logits = torch.empty((padded_rows, width), dtype=torch.float32, device=q.device)
    q_padded = q.to(torch.bfloat16).contiguous()
    starts = row_starts.to(device=q.device, dtype=torch.int32).contiguous()
    ends = row_ends.to(device=q.device, dtype=torch.int32).contiguous()
    if padding:
        q_padded = torch.cat([q_padded, q_padded.new_zeros(padding, heads, head_dim)])
        starts = torch.cat([starts, starts[-1:].expand(padding)])
        ends = torch.cat([ends, ends[-1:].expand(padding)])

    _tilelang_qsa_mqa_prefill_relative_kernel(
        heads=heads,
        head_dim=head_dim,
        block_n=block_n,
        block_q=block_q,
        key_splits=_prefill_key_splits(
            padded_rows // block_q, width, block_n, q.device
        ),
    )(
        q_padded.reshape(-1, head_dim),
        k[:, 0].to(torch.bfloat16).contiguous(),
        logits,
        starts,
        ends,
    )
    # A leading-dimension slice that retains every column is already
    # contiguous, so do not copy this large matrix again when removing padding.
    logits = logits[:rows]
    logits.div_(score_scale or math.sqrt(head_dim))
    return logits


def qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Request-relative prefill scoring; see ``tilelang_qsa_mqa_prefill_relative``."""
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill_relative(
            q, k, row_starts, row_ends, width, score_scale
        )
    return torch_qsa_mqa_prefill_relative(
        q, k, row_starts, row_ends, width, score_scale
    )


def tilelang_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    vt_lens: Optional[torch.Tensor] = None,
    *,
    skip_fill: bool = False,
    skip_le_topk: int = 0,
    persistent_k_ctas: int = 0,
) -> torch.Tensor:
    """Validated TileLang paged decode kernel with weights removed."""

    if not HAS_TILELANG:
        raise RuntimeError("TileLang is unavailable")
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    page_size = int(k_cache.shape[1])
    if page_size < 8 or 64 % page_size != 0:
        raise ValueError(
            "TileLang QSA decode requires a compressed page size of "
            f"8/16/32/64 (64-row GEMM sub-page packing), got {page_size}"
        )
    if not q.shape[0] or not max_model_len:
        return torch.empty((q.shape[0], max_model_len), dtype=torch.float32, device=q.device)
    if skip_fill:
        logits = torch.empty(
            (q.shape[0], max_model_len),
            dtype=torch.float32,
            device=q.device,
        )
    elif _QSA_MQA_REUSE_LOGITS:
        logits = _get_decode_logits_buf(q.shape[0], max_model_len, q.device)
    else:
        logits = torch.full(
            (q.shape[0], max_model_len),
            -float("inf"),
            dtype=torch.float32,
            device=q.device,
        )
    if persistent_k_ctas == 0 and _QSA_MQA_TRITON and q.is_cuda:
        q_bf16 = q.to(torch.bfloat16).contiguous()
        k_bf16 = k_cache.to(torch.bfloat16).contiguous()
        pt_i32 = page_table.to(device=q.device, dtype=torch.int32).contiguous()
        ctx_i32 = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
        vt_arg = vt_lens if vt_lens is not None else ctx_i32[:1]
        query_heads, head_dim = q_bf16.shape[1:]
        heads_pad = max(16, triton.next_power_of_2(query_heads))
        block_k = max(page_size, _QSA_MQA_TRITON_BK)
        if block_k % page_size != 0:
            block_k = page_size
        num_splits = _QSA_MQA_TRITON_SPLITS
        inv_scale = 1.0 / float(score_scale or math.sqrt(head_dim))
        max_keys = min(int(max_model_len), int(pt_i32.shape[1]) * page_size)
        global _LOGGED_TRITON_MQA
        if not _LOGGED_TRITON_MQA:
            _LOGGED_TRITON_MQA = True
            logger.info(
                "[hb-normal-exact] QSA MQA Triton persistent decode active (BK=%d, splits=%d, warps=%d, page_size=%d, heads=%d)",
                block_k,
                num_splits,
                _QSA_MQA_TRITON_WARPS,
                page_size,
                query_heads,
            )
        _triton_qsa_mqa_decode_kernel[(q_bf16.shape[0], num_splits)](
            q_bf16,
            k_bf16,
            pt_i32,
            ctx_i32,
            logits,
            vt_arg,
            q_bf16.stride(0),
            q_bf16.stride(1),
            k_bf16.stride(0),
            k_bf16.stride(1),
            pt_i32.stride(0),
            logits.stride(0),
            inv_scale,
            max_keys,
            HEADS=query_heads,
            HEADS_PAD=heads_pad,
            HEAD_DIM=head_dim,
            PAGE_SIZE=page_size,
            BLOCK_K=block_k,
            NUM_SPLITS=num_splits,
            HAS_VT=vt_lens is not None,
            USE_PDL=PDL,
            launch_pdl=PDL,
            num_warps=_QSA_MQA_TRITON_WARPS,
        )
        return logits
    # The validated MMA layout requires N (the Q-head dimension) to be a
    # multiple of eight. Zero-padding preserves the weight-free head sum.
    query_heads, head_dim = q.shape[1:]
    kernel_heads = max(8, ((query_heads + 7) // 8) * 8)
    q_kernel = q.to(torch.bfloat16)
    if kernel_heads != query_heads:
        q_kernel = torch.cat(
            [
                q_kernel,
                q_kernel.new_zeros(q.shape[0], kernel_heads - query_heads, head_dim),
            ],
            dim=1,
        )
    ctx_i32 = context_lens.to(device=q.device, dtype=torch.int32).contiguous()
    vt_arg = vt_lens if vt_lens is not None else ctx_i32[:1]
    k_bf16 = k_cache if (k_cache.dtype == torch.bfloat16 and k_cache.is_contiguous()) else k_cache.to(torch.bfloat16).contiguous()
    pt_i32 = page_table if (page_table.dtype == torch.int32 and page_table.is_contiguous()) else page_table.to(device=q.device, dtype=torch.int32).contiguous()
    if persistent_k_ctas > 0:
        _tilelang_qsa_mqa_decode_persistent_kernel(
            heads=kernel_heads,
            head_dim=head_dim,
            page_size=page_size,
            k_ctas=persistent_k_ctas,
            has_vt=vt_lens is not None,
        )(
            q_kernel.unsqueeze(1).contiguous(),
            k_bf16,
            pt_i32,
            ctx_i32,
            logits,
            vt_arg,
            int(skip_le_topk),
            float(score_scale or math.sqrt(head_dim)),
        )
    else:
        _tilelang_qsa_mqa_decode_kernel(
            heads=kernel_heads, head_dim=head_dim, page_size=page_size,
            skip_dead=_PB_TRIM2,
            has_vt=vt_lens is not None,
        )(
            q_kernel.unsqueeze(1).contiguous(),
            k_bf16,
            pt_i32,
            ctx_i32,
            logits,
            vt_arg,
            float(score_scale or math.sqrt(head_dim)),
        )
    return logits


def qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
    for_topk_only: bool = False,
) -> torch.Tensor:
    if q.is_cuda and HAS_TILELANG:
        return tilelang_qsa_mqa_prefill(
            q, k, row_starts, row_ends, score_scale, for_topk_only=for_topk_only
        )
    return torch_qsa_mqa_prefill(q, k, row_starts, row_ends, score_scale)


def qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    vt_lens: Optional[torch.Tensor] = None,
    *,
    skip_fill: bool = False,
    skip_le_topk: int = 0,
    num_real_heads: Optional[int] = None,
) -> torch.Tensor:
    global _HB_1K_QSA_LOGGED
    if q.is_cuda and (_QSA_MQA_TRITON or HAS_TILELANG):
        if _HB_1K_QSA_OPT and HAS_TILELANG:
            batch = int(q.shape[0])
            k_ctas = 32 if batch >= 2 else 128
            if not _HB_1K_QSA_LOGGED:
                _HB_1K_QSA_LOGGED = True
                logger.info(
                    "[hb-1k-kernel] QSA persistent-K TensorCore MQA decode active "
                    "(k_ctas=%d, skip_fill=%s, skip_le_topk=%d)",
                    k_ctas,
                    skip_fill,
                    skip_le_topk,
                )
            return tilelang_qsa_mqa_decode(
                q, k_cache, page_table, context_lens, max_model_len, score_scale,
                vt_lens=vt_lens,
                skip_fill=skip_fill,
                skip_le_topk=skip_le_topk,
                persistent_k_ctas=k_ctas,
            )
        return tilelang_qsa_mqa_decode(
            q, k_cache, page_table, context_lens, max_model_len, score_scale,
            vt_lens=vt_lens,
        )
    return torch_qsa_mqa_decode(
        q, k_cache, page_table, context_lens, max_model_len, score_scale
    )


__all__ = [
    "HAS_TILELANG",
    "qsa_mqa_decode",
    "qsa_mqa_prefill",
    "qsa_mqa_prefill_relative",
    "tilelang_qsa_mqa_decode",
    "tilelang_qsa_mqa_prefill",
    "tilelang_qsa_mqa_prefill_relative",
    "torch_qsa_mqa_decode",
    "torch_qsa_mqa_prefill",
    "torch_qsa_mqa_prefill_relative",
]
