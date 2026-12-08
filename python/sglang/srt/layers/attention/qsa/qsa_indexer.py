# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.
# The opt-in request-relative prefill logits and key splitting (SGLANG_QSA_RELATIVE_PREFILL,
# default 0) are backported from jpezzulli/sglang-rtxpro6000 commit d4703ed (Apache-2.0).

"""QSA indexer for Qwen4-Exp checkpoints."""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)
_MQA_FAST_TOPK_LOGGED = False
_HB_1K_QSA_OPT = os.environ.get("HB_1K_QSA_OPT", "0") == "1"
_QSA_INDEX_QK_GEMV = os.environ.get("SGLANG_QSA_INDEX_QK_GEMV", "1") == "1"
_QSA_SHORT_DENSE_BYPASS = os.environ.get("SGLANG_QSA_SHORT_DENSE_BYPASS", "1") == "1"
_LOGGED_INDEX_QK_GEMV = False
_LOGGED_SHORT_DENSE_BYPASS = False

from sglang.srt.layers.attention.qsa.kernel import (
    average_pool_qsa_keys,
    expand_qsa_block_indices,
    qsa_fast_topk,
)
from sglang.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_pending_ring_slots,
    build_rope_position_matrix,
)
from sglang.srt.layers.attention.qsa.mqa import (
    HAS_TILELANG,
    qsa_mqa_decode,
    qsa_mqa_prefill,
    qsa_mqa_prefill_relative,
)
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.srt.layers.utils import MultiPlatformOp
from sglang.srt.model_executor.runner import get_is_capture_mode

# Bound the dominant FP32 [query_rows, compressed_keys] prefill workspace.
# Top-k is row-independent, so large scheduler chunks can be scored in smaller
# row tiles without changing the selected blocks.
_QSA_PREFILL_LOGITS_BUDGET_BYTES = 128 * 1024 * 1024


def _qsa_prefill_row_chunk_size(rows: int, keys: int, heads: int) -> int:
    if rows <= 0 or keys <= 0:
        return max(rows, 1)
    block_q = max(1, 128 // heads)
    bytes_per_row = keys * torch.float32.itemsize
    max_padded_rows = max(block_q, _QSA_PREFILL_LOGITS_BUDGET_BYTES // bytes_per_row)
    max_padded_rows = max(block_q, max_padded_rows // block_q * block_q)
    return min(rows, max_padded_rows)


def _prefill_max_row_keys(indexer_metadata, forward_batch) -> Optional[int]:
    """The longest request's compressed-block count, from host lengths only.

    The width of request-relative prefill logits. Uses the backend's prefill
    length tuple when it set one, else the scheduler's ``seq_lens_cpu`` (padding
    entries only raise the bound). ``None`` when neither exists: reading the
    device lengths would sync the host. Ported from upstream
    ``QSAIndexerMetadata.prefill_max_row_keys`` (#45791); kept beside its only
    caller because stable's metadata struct carries no host length tuple.
    """
    lengths = getattr(indexer_metadata, "prefill_sequence_lengths_cpu", None)
    if lengths is None:
        lengths = getattr(forward_batch, "seq_lens_cpu", None)
    if lengths is None or len(lengths) == 0:
        return None
    if isinstance(lengths, torch.Tensor):
        return int(lengths.max()) // indexer_metadata.compress_ratio
    return max(int(length) for length in lengths) // indexer_metadata.compress_ratio


class QSAIndexer(MultiPlatformOp):
    """Config-driven fused-QK, weight-free sparse-attention indexer."""

    def __init__(
        self,
        config,
        layer_id: int,
        quant_config=None,
        prefix: str = "",
        rotary_emb=None,
    ) -> None:
        self._validate_config(config)
        super().__init__()
        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.block_topk = self.token_topk // self.compress_ratio
        if rotary_emb is None:
            raise ValueError("QSAIndexer must reuse its Qwen4-Exp attention RoPE")
        self.rotary_emb = rotary_emb
        if not 0 < self.rotary_emb.rotary_dim <= self.index_head_dim:
            raise ValueError(
                "Qwen4-Exp attention RoPE rotary_dim must fit the QSA index head: "
                f"{self.rotary_emb.rotary_dim=} {self.index_head_dim=}"
            )
        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self._rope_axis_map_cache = None
        self._row_starts_zeros_cache = None

    def _get_row_starts_zeros(self, rows: int, device) -> torch.Tensor | None:
        cache = self._row_starts_zeros_cache
        if cache is not None and cache.device == device and cache.numel() >= rows:
            return cache[:rows]
        if torch.cuda.is_current_stream_capturing():
            return None
        cap = max(4096, rows)
        cache = torch.zeros(cap, dtype=torch.int32, device=device)
        self._row_starts_zeros_cache = cache
        return cache[:rows]

    @staticmethod
    def _validate_config(config) -> None:
        names = (
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
        )
        missing = [name for name in names if getattr(config, name, None) is None]
        if missing:
            raise ValueError(f"QSA config is missing required fields: {missing}")
        values = {name: int(getattr(config, name)) for name in names}
        if any(value <= 0 for value in values.values()):
            raise ValueError(f"QSA config values must be positive: {values}")
        if values["indexer_compress_ratio"] < 2:
            # DP token-padding rows carry logical length 1, which must never
            # reach a compression boundary; ratio >= 2 guarantees that.
            raise ValueError(
                "QSA requires indexer_compress_ratio >= 2, got "
                f"{values['indexer_compress_ratio']}"
            )
        if values["indexer_kv_heads"] != 1:
            raise ValueError("the QSA MQA operators require indexer_kv_heads=1")
        if values["indexer_budget"] % values["indexer_compress_ratio"] != 0:
            raise ValueError(
                "indexer_budget must be divisible by indexer_compress_ratio"
            )
        block_topk = values["indexer_budget"] // values["indexer_compress_ratio"]
        if block_topk not in (512, 2048):
            raise ValueError(
                "fast_topk_v2 requires indexer_budget / indexer_compress_ratio "
                f"to be 512 or 2048, got {block_topk}"
            )

    def _use_fused_prep(self, tensor: torch.Tensor) -> bool:
        """Whether the fused indexer-prep kernels support this configuration."""
        return (
            tensor.is_cuda
            and tensor.dtype in (torch.bfloat16, torch.float16)
            and self.index_head_dim in (64, 128, 256)
            and self.rotary_emb.rotary_dim % 2 == 0
            and not getattr(self.rotary_emb, "mrope_interleaved_glm", False)
            and len(getattr(self.rotary_emb, "mrope_section", None) or ()) in (0, 3)
            and getattr(self.rotary_emb, "cos_sin_cache", None) is not None
            and self.rotary_emb.cos_sin_cache.is_cuda
            and self.rotary_emb.cos_sin_cache.dtype == torch.float32
        )

    def _rope_axis_map(self, device) -> torch.Tensor:
        """Per-pair position-axis selector reproducing the MRoPE composition.

        Pair index i reads cos/sin of position axis ``axis_map[i]``: all zero
        for plain RoPE; Qwen interleaved MRoPE takes axes 1/2 at pair indices
        1/2 mod 3 within their sections; sectioned MRoPE maps section ranges.
        """
        cache = self._rope_axis_map_cache
        if cache is not None and cache.device == device:
            return cache
        half = self.rotary_emb.rotary_dim // 2
        section = getattr(self.rotary_emb, "mrope_section", None) or None
        axis_map = torch.zeros(half, dtype=torch.int32)
        if section is not None:
            s0, s1, s2 = (int(v) for v in section)
            if getattr(self.rotary_emb, "mrope_interleaved", False):
                pair = torch.arange(half, dtype=torch.int32)
                axis_map[((pair % 3) == 1) & (pair < s1 * 3)] = 1
                axis_map[((pair % 3) == 2) & (pair < s2 * 3)] = 2
            else:
                axis_map[s0 : s0 + s1] = 1
                axis_map[s0 + s1 :] = 2
        self._rope_axis_map_cache = axis_map.to(device)
        if _HB_1K_QSA_OPT and self._row_starts_zeros_cache is None and not torch.cuda.is_current_stream_capturing():
            self._row_starts_zeros_cache = torch.zeros(4096, dtype=torch.int32, device=device)
        return self._rope_axis_map_cache

    def _maybe_ensure_cos_sin_cache(
        self, positions: torch.Tensor, forward_batch=None
    ) -> None:
        if get_is_capture_mode() or not hasattr(
            self.rotary_emb, "_ensure_cos_sin_cache_length"
        ):
            return
        cache = getattr(self.rotary_emb, "cos_sin_cache", None)
        cache_len = cache.shape[0] if cache is not None else 0
        if forward_batch is not None and cache_len > 0:
            mm_inputs = getattr(forward_batch, "mm_inputs", None)
            has_mm = bool(mm_inputs) and any(m is not None for m in mm_inputs)
            if not has_mm:
                seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
                if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
                    max_len = (
                        int(seq_lens_cpu.max())
                        if isinstance(seq_lens_cpu, torch.Tensor)
                        else max(int(x) for x in seq_lens_cpu)
                    )
                    if max_len <= cache_len:
                        return
        self.rotary_emb._ensure_cos_sin_cache_length(int(positions.max().item()))

    def project_qk(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        pool=None,
        cache_loc: torch.Tensor | None = None,
        q_heads_padded: int | None = None,
        forward_batch=None,
        extend_cache: dict | None = None,
        key_state_buffer_override: torch.Tensor | None = None,
        rope_position_buffer_override: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        weight = getattr(self.index_qk_proj, "weight", None)
        bias = getattr(self.index_qk_proj, "bias", None)
        if (
            _QSA_INDEX_QK_GEMV
            and weight is not None
            and bias is None
            and hidden_states.is_cuda
            and hidden_states.dim() == 2
            and 1 <= hidden_states.shape[0] <= 16
            and hidden_states.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and weight.is_contiguous()
            and weight.shape[1] == hidden_states.shape[1]
            and weight.shape[1] % 128 == 0
            and weight.shape[0] % 32 == 0
        ):
            from sglang.srt.layers.quantization.w8a16_gemv import (
                bf16_gemv,
                scratch_slot as _gemv_scratch_slot,
            )

            global _LOGGED_INDEX_QK_GEMV
            if not _LOGGED_INDEX_QK_GEMV and not torch.cuda.is_current_stream_capturing():
                _LOGGED_INDEX_QK_GEMV = True
                logger.info(
                    "[hb-normal-exact] QSA index_qk_proj via bf16_gemv active (M=%d, N=%d, K=%d)",
                    hidden_states.shape[0],
                    weight.shape[0],
                    weight.shape[1],
                )
            with _gemv_scratch_slot(1):
                qk = bf16_gemv(hidden_states, weight)
        else:
            qk, _ = self.index_qk_proj(hidden_states)
        token_k = qk[:, self.index_n_heads * self.index_head_dim :].reshape(
            -1, self.index_kv_heads, self.index_head_dim
        )
        if (
            pool is not None
            and cache_loc is not None
            and qk.shape[0] > 0
            and self._use_fused_prep(qk)
        ):
            from sglang.kernels.ops.attention.qsa_indexer import (
                qsa_index_q_norm_rope_store,
            )

            self._maybe_ensure_cos_sin_cache(positions, forward_batch=forward_batch)
            key_state_buffer = (
                key_state_buffer_override
                if key_state_buffer_override is not None
                else pool.get_qsa_key_state_buffer(self.layer_id)
            )
            rope_pos_buffer = (
                rope_position_buffer_override
                if rope_position_buffer_override is not None
                else pool.qsa_rope_position_buffer
            )
            if extend_cache is not None:
                pos_key = ("pos_i64", positions.data_ptr(), positions.shape)
                pos_i64 = extend_cache.get(pos_key)
                if pos_i64 is None:
                    pos_i64 = positions.long()
                    extend_cache[pos_key] = pos_i64
                loc_key = ("cloc_i64", cache_loc.data_ptr(), qk.shape[0])
                cloc_i64 = extend_cache.get(loc_key)
                if cloc_i64 is None:
                    cloc_i64 = cache_loc[: qk.shape[0]].long()
                    extend_cache[loc_key] = cloc_i64
            else:
                pos_i64 = positions.long()
                cloc_i64 = cache_loc[: qk.shape[0]].long()
            q = qsa_index_q_norm_rope_store(
                qk,
                pos_i64,
                self.rotary_emb.cos_sin_cache,
                self._rope_axis_map(qk.device),
                self.q_layernorm.weight.data,
                cloc_i64,
                key_state_buffer.view(key_state_buffer.shape[0], -1),
                rope_pos_buffer,
                self.index_n_heads,
                self.rotary_emb.rotary_dim,
                self.q_layernorm.variance_epsilon,
                self.rotary_emb.is_neox_style,
                q_heads_padded=q_heads_padded,
            )
            return q, token_k, True
        q_raw = qk[:, : self.index_n_heads * self.index_head_dim]
        q = self.q_layernorm(q_raw.reshape(-1, self.index_head_dim)).reshape(
            -1, self.index_n_heads, self.index_head_dim
        )
        q = self.apply_rope(positions, q)
        return q, token_k, False

    def normalize_compressed_keys(
        self, compressed_keys: torch.Tensor, block_positions: torch.Tensor
    ) -> torch.Tensor:
        normalized = self.k_layernorm(
            compressed_keys.reshape(-1, self.index_head_dim)
        ).reshape(-1, self.index_kv_heads, self.index_head_dim)
        return self.apply_rope(block_positions, normalized)

    def _use_fused_compress(self, pool) -> bool:
        return getattr(
            pool, "qsa_rope_position_buffer", None
        ) is not None and self._use_fused_prep(
            pool.get_qsa_key_state_buffer(self.layer_id)
        )

    def _fused_compress_store(
        self,
        pool,
        group_locs: torch.Tensor,
        write_locs: torch.Tensor,
        source_keys: torch.Tensor | None = None,
        source_rope: torch.Tensor | None = None,
        compressed_buffer_override: torch.Tensor | None = None,
    ) -> None:
        """Fused mean -> gemma norm -> MRoPE -> compressed-cache store.

        The member source defaults to the pending ring; extend forwards pass
        this forward's packed keys/rope instead (members are chunk-local).
        """
        from sglang.kernels.ops.attention.qsa_indexer import (
            qsa_index_k_compress_store,
        )

        if source_keys is None:
            source_keys = pool.get_qsa_key_state_buffer(self.layer_id)
        if source_rope is None:
            source_rope = pool.qsa_rope_position_buffer
        compressed_buffer = (
            compressed_buffer_override
            if compressed_buffer_override is not None
            else pool.get_qsa_compressed_k_buffer(self.layer_id)
        )
        qsa_index_k_compress_store(
            source_keys.reshape(source_keys.shape[0], -1)
            .contiguous()
            .to(pool.index_state_dtype),
            group_locs.to(torch.int32),
            source_rope,
            self.rotary_emb.cos_sin_cache,
            self._rope_axis_map(source_keys.device),
            self.k_layernorm.weight.data,
            write_locs.to(torch.int32),
            compressed_buffer.view(compressed_buffer.shape[0], -1),
            self.compress_ratio,
            self.rotary_emb.rotary_dim,
            self.k_layernorm.variance_epsilon,
            self.rotary_emb.is_neox_style,
        )

    def _pending_ring_slots(
        self, metadata, logical_positions: torch.Tensor, is_extend: bool
    ) -> torch.Tensor:
        return build_pending_ring_slots(
            token_to_batch_idx=metadata.token_to_batch_idx,
            req_pool_indices=metadata.req_pool_indices,
            sequence_lengths=metadata.sequence_lengths,
            logical_positions=logical_positions,
            compress_ratio=self.compress_ratio,
            ring_size=metadata.ring_size or self.compress_ratio,
            is_extend=is_extend,
        )

    def _group_ring_slots(
        self, metadata, group_end_positions: torch.Tensor, sequence_ids: torch.Tensor
    ) -> torch.Tensor:
        return build_group_ring_slots(
            req_pool_indices=metadata.req_pool_indices,
            group_end_positions=group_end_positions,
            sequence_ids=sequence_ids,
            compress_ratio=self.compress_ratio,
            ring_size=metadata.ring_size or self.compress_ratio,
        )

    def update_key_state_and_compress(
        self,
        token_k: torch.Tensor,
        logical_positions: torch.Tensor,
        rope_positions: torch.Tensor,
        metadata,
        state_slots: torch.Tensor | None = None,
        state_stored: bool = False,
    ) -> None:
        """Store the pending-group ring and compress each completed group."""

        pool = metadata.token_to_kv_pool
        is_extend = metadata.compress_member_rows is not None
        if not state_stored:
            if state_slots is None:
                state_slots = self._pending_ring_slots(
                    metadata, logical_positions, is_extend
                )
            pool.set_qsa_key_state_buffer(
                self.layer_id, state_slots[: token_k.shape[0]], token_k
            )
            pool.set_qsa_rope_position_buffer(
                state_slots[: token_k.shape[0]], rope_positions
            )

        if metadata.is_cuda_graph:
            self._compress_decode_cuda_graph(metadata)
            return

        if metadata.write_locs is None:
            raise RuntimeError(
                "QSA metadata is missing the precomputed write plan; the "
                "sparse-attention backend derives it from the batch lengths"
            )
        if metadata.write_locs.numel() == 0:
            return
        compressed_locs = metadata.write_locs
        use_fused = self._use_fused_compress(pool)
        if is_extend:
            # Extend chunks are group-aligned, so every member of every
            # planned group is a token of THIS forward: source the members
            # from the packed chunk tensors directly (no cache round trip).
            cache = getattr(metadata, "extend_cache", None)
            if use_fused and cache is not None:
                gl_key = "extend_group_locs_i32"
                group_locs = cache.get(gl_key)
                if group_locs is None:
                    member_rows_i32 = metadata.compress_member_rows.to(torch.int32)
                    group_locs = member_rows_i32[:, None] + torch.arange(
                        self.compress_ratio,
                        device=member_rows_i32.device,
                        dtype=torch.int32,
                    )
                    cache[gl_key] = group_locs
                wl_key = "write_locs_i32"
                wl_i32 = cache.get(wl_key)
                if wl_i32 is None:
                    wl_i32 = compressed_locs.to(torch.int32)
                    cache[wl_key] = wl_i32
                compressed_locs = wl_i32
            else:
                member_rows = metadata.compress_member_rows.long()
                group_locs = member_rows[:, None] + torch.arange(
                    self.compress_ratio, device=member_rows.device, dtype=torch.long
                )
            source_keys = token_k
            source_rope = metadata.extend_rope_matrix
            if source_rope is None:
                source_rope = build_rope_position_matrix(
                    rope_positions, token_k.shape[0]
                )
        else:
            # Paged eager rows (speculative fallback) complete at most one
            # group each; its members are exactly the pending ring window.
            group_end_positions = metadata.compress_group_positions.long()
            group_locs = metadata.compress_group_ring_locs
            if group_locs is None:
                group_locs = self._group_ring_slots(
                    metadata,
                    group_end_positions,
                    metadata.compress_sequence_ids.long(),
                )
            source_keys = pool.get_qsa_key_state_buffer(self.layer_id)
            source_rope = pool.qsa_rope_position_buffer
        if use_fused:
            self._fused_compress_store(
                pool,
                group_locs,
                compressed_locs,
                source_keys=source_keys,
                source_rope=source_rope,
            )
            return
        key_groups = source_keys[group_locs]
        pooled = average_pool_qsa_keys(key_groups)
        compressed_rope_positions = self._rope_from_matrix(
            source_rope[group_locs[:, 0]]
        )
        normalized = self.normalize_compressed_keys(pooled, compressed_rope_positions)
        pool.set_qsa_compressed_k_buffer(self.layer_id, compressed_locs, normalized)

    def _compress_decode_cuda_graph(self, metadata) -> None:
        """Run a fixed-shape compression step; non-boundaries write slot zero.

        Member slots come from ``metadata.graph_ring_group_locs``, a static
        buffer refreshed before every replay alongside the other graph
        buffers (triton prologue, or the host fallback refresh).
        """

        if metadata.graph_write_locs is None or metadata.graph_ring_group_locs is None:
            raise RuntimeError("QSA CUDA graph compression metadata is incomplete")
        pool = metadata.token_to_kv_pool
        group_locs = metadata.graph_ring_group_locs
        if self._use_fused_compress(pool):
            self._fused_compress_store(
                pool,
                group_locs,
                metadata.graph_write_locs,
            )
            return
        key_groups = pool.get_qsa_key_state_buffer(self.layer_id)[group_locs]
        compressed = average_pool_qsa_keys(key_groups)
        compressed_rope_positions = self._rope_from_matrix(
            pool.qsa_rope_position_buffer[group_locs[:, 0]]
        )
        compressed = self.normalize_compressed_keys(
            compressed, compressed_rope_positions
        )
        pool.set_qsa_compressed_k_buffer(
            self.layer_id, metadata.graph_write_locs, compressed.contiguous()
        )

    def _rope_from_matrix(self, positions: torch.Tensor) -> torch.Tensor:
        """[n, 3] slot coordinates -> the layout apply_rope expects."""
        positions = positions.transpose(0, 1)
        if not getattr(self.rotary_emb, "mrope_section", None):
            return positions[0]
        return positions

    def apply_rope(self, positions: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.numel() == 0:
            return tensor
        positions = positions.long()
        num_positions = (
            positions.shape[-1] if positions.ndim == 2 else positions.numel()
        )
        if num_positions != tensor.shape[0]:
            raise ValueError("QSA RoPE positions must match the token dimension")
        if not get_is_capture_mode() and hasattr(
            self.rotary_emb, "_ensure_cos_sin_cache_length"
        ):
            self.rotary_emb._ensure_cos_sin_cache_length(int(positions.max().item()))

        # Let the exact Qwen4-Exp RoPE instance compose regular or three-axis
        # multimodal positions.  Its public cache view repeats cos/sin to the
        # full rotary width; apply_rotary_emb consumes one half.
        self.rotary_emb.get_cos_sin_with_position(positions)
        rotary_dim = self.rotary_emb.rotary_dim
        half_rotary_dim = rotary_dim // 2
        cos = self.rotary_emb.position_cos.reshape(num_positions, -1)[
            :, :half_rotary_dim
        ]
        sin = self.rotary_emb.position_sin.reshape(num_positions, -1)[
            :, :half_rotary_dim
        ]
        rotated = apply_rotary_emb(
            tensor[..., :rotary_dim],
            cos,
            sin,
            self.rotary_emb.is_neox_style,
        )
        return torch.cat([rotated, tensor[..., rotary_dim:]], dim=-1)

    def select_prefill_tokens(
        self,
        q: torch.Tensor,
        compressed_keys: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths_for_rows: torch.Tensor,
        max_row_keys: Optional[int] = None,
    ) -> torch.Tensor:
        rows = q.shape[0]
        output = torch.empty(
            (rows, self.token_topk + self.compress_ratio - 1),
            dtype=torch.int32,
            device=q.device,
        )
        if rows == 0:
            return output

        relative = (
            os.environ.get("SGLANG_QSA_RELATIVE_PREFILL", "0") == "1"
            and max_row_keys is not None and max_row_keys > 0
            and q.is_cuda and HAS_TILELANG
        )
        if relative and not getattr(self, "_relative_prefill_reported", False):
            import logging
            logging.getLogger(__name__).warning("QSA_RELATIVE_PREFILL_ACTIVE")
            self._relative_prefill_reported = True
        row_chunk_size = _qsa_prefill_row_chunk_size(
            rows, max_row_keys if relative else compressed_keys.shape[0], q.shape[1]
        )
        fast_topk_logits = (
            q.is_cuda
            and self.block_topk == 512
            and os.environ.get("SGLANG_QSA_PREFILL_OPT", "1").strip().lower()
            not in ("", "0", "false", "off", "none")
        )
        global _MQA_FAST_TOPK_LOGGED
        if fast_topk_logits and not _MQA_FAST_TOPK_LOGGED:
            _MQA_FAST_TOPK_LOGGED = True
            logger.info(
                "[hb-prefill-fast] QSA_MQA_PREFILL_FAST_TOPK active: rows=%d keys=%d",
                rows, compressed_keys.shape[0],
            )
        for row_start in range(0, rows, row_chunk_size):
            row_end = min(row_start + row_chunk_size, rows)
            chunk_slice = slice(row_start, row_end)
            if compressed_keys.shape[0] == 0:
                block_indices = torch.full(
                    (row_end - row_start, self.block_topk),
                    -1,
                    dtype=torch.int32,
                    device=q.device,
                )
                logits = None
            else:
                chunk_starts = row_starts[chunk_slice]
                if relative:
                    logits = qsa_mqa_prefill_relative(
                        q[chunk_slice], compressed_keys, chunk_starts,
                        row_ends[chunk_slice], max_row_keys,
                    )
                    topk_starts = torch.zeros_like(chunk_starts)
                    topk_ends = row_ends[chunk_slice] - chunk_starts
                else:
                    logits = qsa_mqa_prefill(
                        q[chunk_slice],
                        compressed_keys,
                        chunk_starts,
                        row_ends[chunk_slice],
                        for_topk_only=fast_topk_logits,
                    )
                    topk_starts = chunk_starts
                    topk_ends = row_ends[chunk_slice]
                block_indices = qsa_fast_topk(
                    logits,
                    topk_starts,
                    topk_ends,
                    topk=self.block_topk,
                )
            selected = expand_qsa_block_indices(
                block_indices,
                query_positions[chunk_slice],
                sequence_lengths_for_rows[chunk_slice],
                compress_ratio=self.compress_ratio,
                token_topk=self.token_topk,
            )
            output[chunk_slice].copy_(selected)
            del logits, block_indices, selected
        return output

    def select_decode_tokens(
        self,
        q: torch.Tensor,
        compressed_cache: torch.Tensor,
        compressed_page_table: torch.Tensor,
        compressed_lengths: torch.Tensor,
        max_model_len: int,
        query_positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        vt_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        use_fast_qsa = _HB_1K_QSA_OPT and q.is_cuda and self.block_topk == 512
        logits = qsa_mqa_decode(
            q,
            compressed_cache,
            compressed_page_table,
            compressed_lengths,
            max_model_len,
            vt_lens=vt_lens,
            skip_fill=use_fast_qsa,
            skip_le_topk=self.block_topk if use_fast_qsa else 0,
            num_real_heads=self.index_n_heads if use_fast_qsa else None,
        )
        if logits.is_cuda and self.block_topk == 512:
            # Decode rows start at zero, so lengths are the compressed lengths
            # themselves; calling the JIT kernel directly skips the zeros_like
            # fill + subtract of the generic path.
            from sglang.kernels.ops.elementwise.fast_topk import fast_topk

            row_starts = (
                self._get_row_starts_zeros(q.shape[0], q.device)
                if use_fast_qsa
                else None
            )
            block_indices = fast_topk(
                logits,
                compressed_lengths.to(torch.int32),
                topk=self.block_topk,
                row_starts=row_starts,
            )
        else:
            row_starts = torch.zeros_like(compressed_lengths, dtype=torch.int32)
            block_indices = qsa_fast_topk(
                logits, row_starts, compressed_lengths, topk=self.block_topk
            )
        return expand_qsa_block_indices(
            block_indices,
            query_positions,
            sequence_lengths,
            compress_ratio=self.compress_ratio,
            token_topk=self.token_topk,
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        indexer_metadata,
        allow_short_dense_bypass: bool = False,
    ) -> torch.Tensor:
        forward_mode = forward_batch.forward_mode
        is_target_verify = getattr(forward_mode, "is_target_verify", lambda: False)()
        is_draft_extend = getattr(forward_mode, "is_draft_extend_v2", lambda: False)()
        if forward_mode.is_decode() or is_target_verify or is_draft_extend:
            # EAGLE/MTP may advance the model's RoPE coordinate independently
            # from the physical paged-KV position.  Compression and sparse
            # selection must use the latter; otherwise a draft step can index
            # token_slot_table[:, seq_len] one past the valid range.
            logical_positions = indexer_metadata.decode_logical_positions
            if logical_positions is None:
                logical_positions = indexer_metadata.get_seqlens_expanded() - 1
        else:
            logical_positions = getattr(forward_batch, "positions", None)
            if logical_positions is None:
                logical_positions = positions[0] if positions.ndim == 2 else positions
            logical_positions = logical_positions.flatten()
        # DP MAX_LEN padding adds token rows without assigning them to a
        # request. token_to_batch_idx is the source of truth for semantic rows.
        num_valid_tokens = indexer_metadata.get_token_to_batch_idx().numel()
        if logical_positions.numel() < num_valid_tokens:
            raise ValueError(
                "QSA logical positions are shorter than the request mapping: "
                f"positions={logical_positions.numel()}, mapping={num_valid_tokens}"
            )
        if hidden_states.shape[0] < num_valid_tokens:
            raise ValueError(
                "QSA hidden states are shorter than the request mapping: "
                f"hidden={hidden_states.shape[0]}, mapping={num_valid_tokens}"
            )
        position_tokens = (
            positions.shape[-1] if positions.ndim == 2 else positions.numel()
        )
        if position_tokens < num_valid_tokens:
            raise ValueError(
                "QSA RoPE positions are shorter than the request mapping: "
                f"positions={position_tokens}, mapping={num_valid_tokens}"
            )

        logical_positions = logical_positions[:num_valid_tokens]
        hidden_states = hidden_states[:num_valid_tokens]
        positions = (
            positions[:, :num_valid_tokens]
            if positions.ndim == 2
            else positions[:num_valid_tokens]
        )
        # Hyperburst v6 Step 2: 0-error LumoTree QSA tree indexer (bs=1, W in {4, 8}).
        # Zero mutation of live pending_ring / compressed_k_buffer during verify; only
        # the accepted path is committed post-verify by lumotree_qsa_commit_accepted_path.
        if is_target_verify and forward_batch.batch_size == 1:
            from sglang.srt.model_executor.forward_context import get_attn_backend
            from sglang.srt.speculative.lumotree_triton import (
                dynamic_tree_widths,
                lumotree_ple_enabled,
            )

            _ws = getattr(get_attn_backend(), "_lumotree_ws", None)
            if (
                _ws is not None
                and lumotree_ple_enabled()
                and num_valid_tokens in dynamic_tree_widths()
                and self.block_topk == 512
                and self.compress_ratio == _ws.compress_ratio
            ):
                from sglang.kernels.ops.elementwise.fast_topk import fast_topk
                from sglang.srt.speculative.lumotree_triton import (
                    lumotree_qsa_copy_prefix_tail,
                    lumotree_qsa_remap_topk,
                    lumotree_qsa_score_extra_blocks,
                )

                W = num_valid_tokens
                slot = _ws.register_qsa_indexer(self)
                pool = indexer_metadata.token_to_kv_pool
                ring_k = pool.get_qsa_key_state_buffer(self.layer_id)
                lumotree_qsa_copy_prefix_tail(
                    ring_k,
                    pool.qsa_rope_position_buffer,
                    _ws.prefix_tail_ring,
                    _ws.qsa_tree_k_scratch[slot],
                    _ws.qsa_tree_rope_scratch,
                    copy_rope=(slot == 0),
                )
                q_heads_padded = ((self.index_n_heads + 7) // 8) * 8
                q, token_k, state_stored = self.project_qk(
                    hidden_states,
                    positions,
                    pool=pool,
                    cache_loc=_ws.qsa_node_cache_locs[:W],
                    q_heads_padded=q_heads_padded,
                    forward_batch=forward_batch,
                    key_state_buffer_override=_ws.qsa_tree_k_scratch[slot],
                    rope_position_buffer_override=_ws.qsa_tree_rope_scratch,
                )
                if not state_stored:
                    _ws.qsa_tree_k_scratch[slot, _ws.compress_ratio : _ws.compress_ratio + W].copy_(
                        token_k.squeeze(1).to(_ws.qsa_tree_k_scratch.dtype)
                    )
                    if slot == 0:
                        _ws.qsa_tree_rope_scratch[_ws.compress_ratio : _ws.compress_ratio + W].copy_(
                            build_rope_position_matrix(positions, W)
                        )
                if self._use_fused_compress(pool):
                    self._fused_compress_store(
                        pool,
                        _ws.extra_group_locs[: 2 * W],
                        _ws.qsa_extra_write_locs[: 2 * W],
                        source_keys=_ws.qsa_tree_k_scratch[slot],
                        source_rope=_ws.qsa_tree_rope_scratch,
                        compressed_buffer_override=_ws.qsa_tree_comp_k_scratch[: 2 * W],
                    )
                else:
                    key_groups = _ws.qsa_tree_k_scratch[slot][
                        _ws.extra_group_locs[: 2 * W].long()
                    ].unsqueeze(2)
                    pooled = average_pool_qsa_keys(key_groups)
                    rope_pos = self._rope_from_matrix(
                        _ws.qsa_tree_rope_scratch[_ws.extra_group_locs[: 2 * W, 0].long()]
                    )
                    normed = self.normalize_compressed_keys(pooled, rope_pos)
                    _ws.qsa_tree_comp_k_scratch[: 2 * W].copy_(
                        normed.squeeze(1).to(_ws.qsa_tree_comp_k_scratch.dtype)
                    )
                compressed_cache, page_table, _, max_model_len = (
                    indexer_metadata.get_decode_mqa_inputs(self.layer_id)
                )
                use_fast_qsa = _HB_1K_QSA_OPT and q.is_cuda
                logits = qsa_mqa_decode(
                    q,
                    compressed_cache,
                    page_table,
                    _ws.prefix_comp_lens[:W],
                    max_model_len,
                    vt_lens=None,
                    skip_fill=use_fast_qsa,
                    skip_le_topk=(self.block_topk - 2) if use_fast_qsa else 0,
                    num_real_heads=self.index_n_heads if use_fast_qsa else None,
                )
                lumotree_qsa_score_extra_blocks(
                    q,
                    _ws.qsa_tree_comp_k_scratch[: 2 * W],
                    logits,
                    _ws.prefix_comp_lens[:W],
                    _ws.extra_valid[:W],
                    num_real_heads=self.index_n_heads,
                    skip_le_topk=self.block_topk if use_fast_qsa else 0,
                )
                row_starts = (
                    self._get_row_starts_zeros(W, q.device) if use_fast_qsa else None
                )
                block_indices = fast_topk(
                    logits,
                    _ws.eff_comp_lens[:W],
                    topk=self.block_topk,
                    row_starts=row_starts,
                )
                topk_raw = expand_qsa_block_indices(
                    block_indices,
                    _ws.positions[:W],
                    _ws.seq_lens[:W],
                    compress_ratio=self.compress_ratio,
                    token_topk=self.token_topk,
                )
                return lumotree_qsa_remap_topk(
                    topk_raw,
                    _ws.paths[:W],
                    _ws.depths[:W],
                    _ws.prefix_len_buf,
                    W=W,
                )

        state_slots = indexer_metadata.pending_ring_slots
        if state_slots is None:
            state_slots = self._pending_ring_slots(
                indexer_metadata,
                logical_positions,
                indexer_metadata.compress_member_rows is not None,
            )
        q, token_k, state_stored = self.project_qk(
            hidden_states,
            positions,
            pool=indexer_metadata.token_to_kv_pool,
            cache_loc=state_slots,
            q_heads_padded=(
                # The tilelang decode MQA requires a query-head multiple of 8;
                # writing the zero padding from the fused prep kernel avoids a
                # separate fill + cat per layer.
                ((self.index_n_heads + 7) // 8) * 8
                if (forward_mode.is_decode() or is_target_verify or is_draft_extend)
                else None
            ),
            forward_batch=forward_batch,
            extend_cache=getattr(indexer_metadata, "extend_cache", None),
        )
        self.update_key_state_and_compress(
            token_k,
            logical_positions,
            positions,
            indexer_metadata,
            state_slots=state_slots,
            state_stored=state_stored,
        )
        if forward_mode.is_decode() or is_target_verify or is_draft_extend:
            compressed_cache, page_table, compressed_lengths, max_model_len = (
                indexer_metadata.get_decode_mqa_inputs(self.layer_id)
            )
            compact_anchor = getattr(forward_batch, "_hb_compact_anchor", None)
            if (
                compact_anchor is not None
                and is_draft_extend
                and q.shape[0] == getattr(forward_batch, "_hb_compact_orig_n", -1)
            ):
                q = q.index_select(0, compact_anchor)
                page_table = page_table.index_select(0, compact_anchor)
                compressed_lengths = compressed_lengths.index_select(0, compact_anchor)
                logical_positions = logical_positions.index_select(0, compact_anchor)
                seq_lens_i32 = indexer_metadata.get_seqlens_int32().index_select(
                    0, compact_anchor
                )
                return self.select_decode_tokens(
                    q,
                    compressed_cache,
                    page_table,
                    compressed_lengths,
                    max_model_len,
                    logical_positions,
                    seq_lens_i32,
                    vt_lens=None,
                )
            from sglang.srt.speculative.vt_kernels import dense_verify_lengths

            vt_lens = dense_verify_lengths(forward_batch, q.shape[0], q.device)
            return self.select_decode_tokens(
                q,
                compressed_cache,
                page_table,
                compressed_lengths,
                max_model_len,
                logical_positions,
                indexer_metadata.get_seqlens_int32(),
                vt_lens=vt_lens,
            )

        # Short-sequence exact dense causal bypass: when max(seq_len) <= token_topk (2048),
        # every causal token [0..pos] is selected unconditionally. Key states and compressed
        # blocks were already updated above so subsequent decode/verify steps stay bit-identical.
        if (
            _QSA_SHORT_DENSE_BYPASS
            and allow_short_dense_bypass
            and q.is_cuda
            and not getattr(forward_batch, "enable_return_indexer_topk", False)
        ):
            seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
                max_seq_len = (
                    int(seq_lens_cpu.max())
                    if isinstance(seq_lens_cpu, torch.Tensor)
                    else max(int(x) for x in seq_lens_cpu)
                )
                if max_seq_len <= self.token_topk:
                    global _LOGGED_SHORT_DENSE_BYPASS
                    if not _LOGGED_SHORT_DENSE_BYPASS:
                        _LOGGED_SHORT_DENSE_BYPASS = True
                        logger.info(
                            "[hb-v4-prefill] QSA_SHORT_DENSE_BYPASS active: max_seq=%d <= token_topk=%d",
                            max_seq_len,
                            self.token_topk,
                        )
                    return torch.empty(
                        (num_valid_tokens, 0), dtype=torch.int32, device=q.device
                    )

        compressed_keys, row_starts, row_ends, sequence_lengths = (
            indexer_metadata.get_prefill_mqa_inputs(self.layer_id, logical_positions)
        )
        query_sequence_ids = indexer_metadata.get_token_to_batch_idx()
        row_sequence_lengths = sequence_lengths.index_select(
            0, query_sequence_ids.long()
        )
        return self.select_prefill_tokens(
            q,
            compressed_keys,
            row_starts,
            row_ends,
            logical_positions,
            row_sequence_lengths,
            **({"max_row_keys": _prefill_max_row_keys(indexer_metadata, forward_batch)}
               if os.environ.get("SGLANG_QSA_RELATIVE_PREFILL", "0") == "1" else {}),
        )


__all__ = [
    "QSAIndexer",
]
