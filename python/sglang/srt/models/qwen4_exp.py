# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

"""Inference-only Qwen4-Exp (text + VL) on the Qwen3.5 backbone."""

import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, nullcontext
from functools import partial
from itertools import islice
from threading import Lock
from typing import Any, Iterable, Optional, Set, Tuple

import msgspec
import sympy
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

_HB_1K_DRAFT_MISC_FUSED = os.environ.get("HB_1K_DRAFT_MISC_FUSED", "0") == "1"
from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig
from sglang.srt.distributed import get_tp_group, tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.speculative.asc_think import get_asc_think_manager
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.communicator import get_attn_tp_context
from sglang.srt.layers.dp_attention import (
    attn_tp_all_gather,
    attn_tp_all_reduce,
    dp_gather_replicate,
    dp_scatter,
    get_attention_dp_size,
    get_dp_global_num_tokens,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_allocation_symmetric,
    is_dp_attention_enabled,
)
from sglang.srt.layers.hc_prefill_triton import HC_PREFILL_MIN_M
from sglang.srt.layers.hyperconnection import (
    _HC_FUSED,
    GatedResidual,
    HyperConnectionConfig,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe import get_moe_a2a_backend, should_use_dp_reduce_scatterv
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.modelopt_quant import (
    qwen4_exp_dense_fp8_quant_config,
)
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.forward_context import (
    forward_batch_context,
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_5 import (
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5GatedDeltaNet,
    Qwen3_5LinearDecoderLayer,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.vt_policy import validate_environment
from sglang.srt.utils import logger

_VT_TAU = validate_environment()
_QSA_EARLY_KV_STORE = os.environ.get("SGLANG_QSA_EARLY_KV_STORE", "1") == "1"
_QSA_HIGH_PRIO_ALT = os.environ.get("SGLANG_QSA_HIGH_PRIO_ALT", "1") == "1"
_QSA_HI_STREAMS: dict[int, torch.cuda.Stream] = {}
_LOGGED_QSA_EARLY_KV = False
_LOGGED_QSA_HI_ALT = False


def _get_qsa_hi_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _QSA_HI_STREAMS.get(idx)
    if s is None:
        s = torch.cuda.Stream(device=device, priority=-1)
        _QSA_HI_STREAMS[idx] = s
        global _LOGGED_QSA_HI_ALT
        if not _LOGGED_QSA_HI_ALT:
            _LOGGED_QSA_HI_ALT = True
            logger.info("[hb-normal-exact] QSA high-priority alt_stream active (priority=-1)")
    return s


class _ExpertMapIndex:
    _pattern = re.compile(r"experts\.(\d+)\.(gate_proj|down_proj|up_proj)\.")

    def __init__(self, mappings):
        self.mappings = mappings
        self.by_weight_name = {}
        for mapping in mappings:
            self.by_weight_name.setdefault(mapping[1], mapping)

    def find(self, name):
        matches = set(self._pattern.findall(name))
        if len(matches) == 1:
            expert_id, projection = matches.pop()
            mapping = self.by_weight_name.get(f"experts.{expert_id}.{projection}.")
            if mapping is not None:
                return mapping
        return next((mapping for mapping in self.mappings if mapping[1] in name), None)

    def candidates(self, name):
        first = self.find(name)
        if first is not None:
            yield first
            # A rejected match must resume at the next mapping in scan order.
            yield from islice(self.mappings, self.mappings.index(first) + 1, None)


def _copy_ple_rows_threaded(dst, src, pool, num_threads):
    num_rows = dst.shape[0]
    num_chunks = min(num_threads, num_rows)
    futures = []
    for chunk in range(num_chunks):
        start = chunk * num_rows // num_chunks
        end = (chunk + 1) * num_rows // num_chunks
        futures.append(pool.submit(dst[start:end].copy_, src[start:end]))
    wait(futures)
    for future in futures:
        future.result()


# Decode/verify-sized batches only: at prefill sizes both chains are compute
# bound and serializing them on one stream is faster than contending.
_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024
_HC_MIX2_MAX_ROWS = min(128, max(16, int(os.environ.get("SGLANG_HC_MIX2_MAX_ROWS", "16"))))

# PLE side-stream and full-row verify switches.  Inert unless the process starts with
# SGLANG_RND_PLE_SIDE=1; with it unset every path below is the unmodified one
# (same kernels in the same order).  SGLANG_RND_PLE_SIDE_PARTS picks the halves
# for an arm split (default "ab"):
#   "a": the token-only PLE work runs on the PLE prefetch stream beside layer 0;
#   "b": full-row target verify drops the PLE identities (see rows_full).
_RND_PLE_SWITCH = os.environ.get("SGLANG_RND_PLE_SIDE") == "1"
_RND_PLE_PARTS = (
    os.environ.get("SGLANG_RND_PLE_SIDE_PARTS", "ab") if _RND_PLE_SWITCH else ""
)
_RND_PLE_A = "a" in _RND_PLE_PARTS
_RND_PLE_B = "b" in _RND_PLE_PARTS


def rnd_set_ple_parts(parts: str) -> None:
    """Switch the PLE halves inside one process (in-process A/B tests).

    Applies to forwards run, and graphs captured, after the call; graphs that
    were captured before keep the path they recorded."""
    global _RND_PLE_PARTS, _RND_PLE_A, _RND_PLE_B
    _RND_PLE_PARTS = parts
    _RND_PLE_A = "a" in parts
    _RND_PLE_B = "b" in parts


def _rnd_record_stream(tensors, stream) -> None:
    """Made on one stream and used on another: tell the caching allocator.

    Same rule as start_prefetch and the QSA indexer overlap."""
    for tensor in tensors:
        if tensor is not None and tensor.is_cuda:
            tensor.record_stream(stream)


def _rnd_tensors(value) -> list:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [t for item in value for t in _rnd_tensors(item)]
    return []


def _rnd_digest(tensors) -> str:
    """64-bit digest of dtype, shape and bytes (test switch only; syncs)."""
    digest = hashlib.blake2b(digest_size=8)
    for tensor in tensors:
        if tensor is None:
            digest.update(b"none;")
            continue
        tensor = tensor.detach()
        digest.update(f"{tensor.dtype}{tuple(tensor.shape)};".encode())
        if tensor.numel():
            flat = tensor.contiguous().reshape(-1).view(torch.uint8)
            digest.update(flat.cpu().numpy().tobytes())
    return digest.hexdigest()


class _RndPleTest:
    """PLE test switch: SGLANG_RND_PLE_TEST=<jsonl path> (eager only).

    Every target-verify forward runs once per arm on the same inputs: "" (the
    reference), "a", "b", "ab", then "" again (the control).  A verify forward
    rewrites only per-step buffers (KV at out_cache_loc, the intermediate
    states), so a rerun sees the same inputs.

    The production forward is not bit-reproducible against itself (HC mix
    split-K partials and the MoE finalize add with float atomics), so the PLE
    layer's input is pinned: the reference stores it and every later run
    starts the PLE layer from that copy.  The token part (key_normed, value),
    the n-gram commit and the PLE output then have the same inputs in every
    run and must match bit for bit; the hidden after the PLE layer, the final
    HC hidden, the logits and the greedy accept lengths still carry the
    other layers' noise, which the control measures (max |x - ref|).

    An arm that differs on a pinned part or on the accept lengths is run
    again, then the reference again (last, so the returned output and the
    cache writes are the reference's): the repeat tells a systematic
    difference from noise.  One JSON line per verify forward, numbers and
    booleans only.  Other modes run once."""

    ARMS = ("", "a", "b", "ab", "")
    NAMES = ("ref", "a", "b", "ab", "ctrl")
    CONFIRM = frozenset(("kv", "commit", "ple", "accept"))

    def __init__(self, path: str) -> None:
        self.path = path
        self.count = 0
        self.kept = None
        self.pinned = None
        self.notes = {}

    @staticmethod
    def _flat(values) -> list:
        tensors = []
        for value in values:
            if isinstance(value, _PendingHCCombine):
                for item in (
                    value.block_output,
                    value.residuals,
                    value.shared_output,
                    value.shared_gate,
                ):
                    tensors += _rnd_tensors(item)
            else:
                tensors += _rnd_tensors(value)
        return tensors

    def keep(self, name: str, *values) -> None:
        if self.kept is None:
            return
        self.kept[name] = [tensor.detach().clone() for tensor in self._flat(values)]

    def note(self, **values) -> None:
        """Which path the PLE layer took in this run (side stream, full rows)."""
        if self.kept is not None:
            self.notes.update({k: bool(v) for k, v in values.items()})

    def pin(self, *values) -> None:
        """The PLE layer's input: stored by the reference, copied into later runs."""
        if self.kept is None:
            return
        tensors = self._flat(values)
        if self.pinned is None:
            self.pinned = [tensor.detach().clone() for tensor in tensors]
            return
        if [(t.shape, t.dtype) for t in tensors] != [
            (p.shape, p.dtype) for p in self.pinned
        ]:
            raise RuntimeError("PLE test switch: the PLE layer input changed between arms")
        for tensor, saved in zip(tensors, self.pinned):
            tensor.copy_(saved)

    @staticmethod
    def _accept(logits, forward_batch, width):
        if logits is None or width is None:
            return None
        rows = logits.shape[0] // width
        if rows * width != logits.shape[0]:
            return None
        predicted = logits.argmax(dim=-1).reshape(rows, width)
        drafts = forward_batch.input_ids.reshape(-1)[: rows * width].reshape(rows, width)
        matched = (predicted[:, :-1] == drafts[:, 1:]).to(torch.int64)
        return matched.cumprod(dim=1).sum(dim=1).tolist()

    def _once(self, call, parts, forward_batch, width):
        rnd_set_ple_parts(parts)
        self.kept = {}
        self.notes = {}
        output = call()
        kept, self.kept = self.kept, None
        logits = getattr(output, "next_token_logits", None)
        kept["hc"] = [
            t.detach().clone() for t in _rnd_tensors(getattr(output, "hidden_states", None))
        ]
        kept["logits"] = [] if logits is None else [logits.detach().clone()]
        digests = {name: _rnd_digest(values) for name, values in kept.items()}
        record = (digests, self._accept(logits, forward_batch, width))
        return output, kept, record, dict(self.notes)

    @staticmethod
    def _differ(first, second) -> list:
        differ = sorted(k for k in first[0] if second[0].get(k) != first[0][k])
        return differ + (["accept"] if first[1] != second[1] else [])

    @staticmethod
    def _maxabs(reference, kept, differ) -> dict:
        out = {}
        for name in differ:
            if name == "accept":
                continue
            pairs = list(zip(reference.get(name, []), kept.get(name, [])))
            if len(reference.get(name, [])) != len(kept.get(name, [])) or any(
                r.shape != k.shape for r, k in pairs
            ):
                out[name] = None
                continue
            out[name] = max(
                (float((k.float() - r.float()).abs().max()) for r, k in pairs if r.numel()),
                default=0.0,
            )
        return out

    def run(self, call, forward_batch):
        if forward_batch is None or not _get_ple_forward_mode(forward_batch).is_target_verify():
            return call()
        width = int(forward_batch.spec_info.draft_token_num)
        saved = _RND_PLE_PARTS
        self.pinned = None
        try:
            output, ref_kept, reference, notes = self._once(call, "", forward_batch, width)
            line = {
                "i": self.count,
                "mode": "TARGET_VERIFY",
                "width": width,
                "tokens": int(forward_batch.input_ids.numel()),
                "kept": sorted(reference[0]),
                "accept": reference[1],
                "rows_full": notes.get("rows_full"),
                "side": notes.get("side"),
            }
            records = {}
            for name, parts in zip(self.NAMES[1:], self.ARMS[1:]):
                output, kept, record, notes = self._once(call, parts, forward_batch, width)
                differ = self._differ(reference, record)
                line[name] = {
                    "same": not differ,
                    "differ": differ,
                    "maxabs": self._maxabs(ref_kept, kept, differ),
                    "side": notes.get("side"),
                }
                records[name] = (parts, record)
                del kept
            again = [
                name for name in ("a", "b", "ab") if self.CONFIRM & set(line[name]["differ"])
            ]
            for name in again:
                parts, record = records[name]
                _, _, repeat, _ = self._once(call, parts, forward_batch, width)
                line[name]["repeat_same"] = not self._differ(record, repeat)
            if again:
                output, _, repeat, _ = self._once(call, "", forward_batch, width)
                line["ref_repeat_same"] = not self._differ(reference, repeat)
        finally:
            self.kept = None
            self.pinned = None
            rnd_set_ple_parts(saved)
        self.count += 1
        with open(self.path, "a") as stream:
            stream.write(json.dumps(line, sort_keys=True) + "\n")
        return output


_RND_PLE_TEST = (
    _RndPleTest(os.environ["SGLANG_RND_PLE_TEST"])
    if os.environ.get("SGLANG_RND_PLE_TEST")
    else None
)


def _get_ple_forward_mode(forward_batch: ForwardBatch) -> ForwardMode:
    if forward_batch._original_forward_mode is not None:
        return forward_batch._original_forward_mode
    return forward_batch.forward_mode


def _get_processed_token_count(
    forward_batch: ForwardBatch, physical_tokens: int
) -> int:
    processed_tokens = forward_batch.num_token_non_padded_cpu
    if processed_tokens is None and forward_batch.extend_seq_lens_cpu is not None:
        processed_tokens = sum(forward_batch.extend_seq_lens_cpu)
    if processed_tokens is None:
        return physical_tokens
    processed_tokens = int(processed_tokens)
    if not 0 <= processed_tokens <= physical_tokens:
        raise RuntimeError(
            f"invalid PLE token counts: {processed_tokens=}, {physical_tokens=}"
        )
    return processed_tokens


class _PLEBatch(msgspec.Struct, frozen=True):
    mode: ForwardMode
    use_decode_fast_path: bool
    physical_tokens: int
    processed_tokens: int
    lengths: torch.Tensor
    row_width: int
    req_indices: torch.Tensor
    token_offsets: torch.Tensor
    valid_tokens: torch.Tensor
    state_indices: torch.Tensor
    ngram_context: Optional[torch.Tensor]
    ngram_eos_token_id: Optional[int]
    # PLE full-row verify: True only for target verify whose `lengths` is the constant
    # row_width (the torch.full branch of _prepare_ple_batch).  Then every token
    # is valid and (req_indices, token_offsets) is the row-major walk of the
    # (rows, row_width) grid; _ple_rows_full_holds checks this on the tensors.
    rows_full: bool = False
    # Hyperburst v6: LumoTree parent-chain gather for PLE NGram & short_conv.
    lumotree_ws: Optional[Any] = None
    tree_ngram_windows: Optional[torch.Tensor] = None
    tree_ngram_inter: Optional[torch.Tensor] = None
    # Hyperburst v6 SparseCtx: per-request span discontinuity boundaries (EXTEND only; None when off).
    sparse_ctx_boundaries: Optional[Tuple[Optional[Tuple[int, ...]], ...]] = None
    sparse_ctx_prefix_lens: Optional[Tuple[int, ...]] = None


def _prepare_ple_batch(
    input_ids: torch.Tensor,
    forward_batch: ForwardBatch,
    *,
    ngram_size: Optional[int],
    ngram_eos_token_id: Optional[int],
) -> Optional[_PLEBatch]:
    """Prepare the token layout and the shared N-gram history once per forward."""

    if forward_batch.tbo_parent_token_range is not None:
        raise NotImplementedError("Qwen4 PLE is not compatible with two-batch overlap")
    spec_algorithm = forward_batch.spec_algorithm
    if spec_algorithm is not None and spec_algorithm.is_ngram():
        raise NotImplementedError("Qwen4 PLE does not support NGRAM speculation")
    if (
        forward_batch.spec_info is not None
        and getattr(forward_batch.spec_info, "topk", 1) != 1
    ):
        raise NotImplementedError("Qwen4 PLE speculative decoding supports only topk=1")

    mode = _get_ple_forward_mode(forward_batch)
    get_req_to_token_pool().ple_window_cache = None
    if mode.is_idle():
        return None
    use_decode_fast_path = (
        envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get() and mode.is_decode()
    )

    if input_ids.dim() > 1:
        input_ids = input_ids.reshape(-1)
    physical_tokens = input_ids.shape[0]
    processed_tokens = _get_processed_token_count(forward_batch, physical_tokens)
    tokens = input_ids[:processed_tokens]
    positions = torch.arange(processed_tokens, device=tokens.device, dtype=torch.long)

    rows_full = False
    if mode.is_target_verify():
        assert forward_batch.spec_info is not None
        row_width = int(forward_batch.spec_info.draft_token_num)
        if row_width <= 0 or processed_tokens % row_width != 0:
            raise RuntimeError(
                "target verify rows must contain complete draft strides: "
                f"{processed_tokens=} {row_width=}"
            )
        sequence_count = processed_tokens // row_width
        # Eager verify can carry a valid length smaller than its fixed row
        # stride.  Ignore the synthetic one-token lengths created when DP
        # attention temporarily rewrites verify as EXTEND.
        rows_full = not (
            forward_batch.forward_mode.is_target_verify()
            and forward_batch.extend_seq_lens is not None
        )
        lengths = (
            torch.full(
                (sequence_count,),
                row_width,
                dtype=torch.long,
                device=tokens.device,
            )
            if rows_full
            else forward_batch.extend_seq_lens[:sequence_count].long()
        )
        if lengths.shape[0] != sequence_count:
            raise RuntimeError(
                "target verify length metadata does not match its fixed rows: "
                f"{lengths.shape[0]=} {sequence_count=}"
            )
        req_indices = torch.div(positions, row_width, rounding_mode="floor")
        token_offsets = positions - req_indices * row_width
    elif mode.is_decode():
        lengths = torch.ones(processed_tokens, dtype=torch.long, device=tokens.device)
        row_width = 1
        req_indices = positions
        token_offsets = torch.zeros_like(positions)
    else:
        if forward_batch.extend_seq_lens is None:
            raise RuntimeError(f"PLE requires sequence lengths in {mode!r}")
        lengths = forward_batch.extend_seq_lens.long()
        extend_seq_lens_cpu = forward_batch.extend_seq_lens_cpu
        row_width = (
            max(extend_seq_lens_cpu, default=0)
            if extend_seq_lens_cpu is not None
            else processed_tokens
        )
        query_start_loc = torch.cat(
            [lengths.new_zeros(1), torch.cumsum(lengths, dim=0)]
        )
        sequence_count = lengths.shape[0]
        req_indices = torch.searchsorted(query_start_loc, positions, right=True) - 1
        if processed_tokens:
            req_indices = req_indices.clamp(min=0, max=sequence_count - 1)
        token_offsets = positions - query_start_loc.index_select(0, req_indices)

    sequence_count = lengths.shape[0]
    if use_decode_fast_path:
        # Decode has one real token position per row.  Retain explicit tensors for
        # the common PLE batch contract without launching an index-select solely
        # to prove that every token offset (zero) is below every length (one).
        valid_tokens = torch.ones(
            processed_tokens, dtype=torch.bool, device=tokens.device
        )
    else:
        valid_tokens = token_offsets < lengths.index_select(0, req_indices)

    state_indices = (
        get_req_to_token_pool()
        .get_mamba_indices(forward_batch.req_pool_indices[:sequence_count])
        .long()
    )

    # CUDA graph padding uses request slot 0, which may belong to a real request.
    # Map padded sequences to the state pools' reserved dummy slot instead.
    out_cache_loc = forward_batch.out_cache_loc
    if use_decode_fast_path:
        if out_cache_loc is not None:
            state_indices = torch.where(
                out_cache_loc[:sequence_count].ne(0),
                state_indices,
                torch.zeros_like(state_indices),
            )
    else:
        valid = lengths.ne(0)
        if out_cache_loc is not None and mode.is_decode():
            valid = valid & out_cache_loc[:sequence_count].ne(0)
        elif out_cache_loc is not None and mode.is_target_verify():
            valid = valid & out_cache_loc[:processed_tokens].reshape(
                sequence_count, row_width
            ).ne(0).any(dim=1)
        state_indices = torch.where(
            valid, state_indices, torch.zeros_like(state_indices)
        )

    lumotree_ws = None
    tree_ngram_windows = None
    tree_ngram_inter = None
    if mode.is_target_verify() and sequence_count == 1:
        _backend = get_attn_backend()
        _ws = getattr(_backend, "_lumotree_ws", None)
        if _ws is not None:
            from sglang.srt.speculative.lumotree_triton import (
                dynamic_tree_widths,
                lumotree_ple_enabled,
            )

            if lumotree_ple_enabled() and row_width in dynamic_tree_widths():
                lumotree_ws = _ws

    ngram_context = None
    if ngram_size is not None:
        assert ngram_eos_token_id is not None
        if use_decode_fast_path:
            # For decode, rows and tokens are one-to-one and valid_tokens is all
            # true.  The view is exactly the tensor the fill/where/index-put chain
            # would materialize.
            padded = tokens.unsqueeze(1)
        elif _RND_PLE_B and rows_full:
            # PLE full-row verify: all tokens valid, row-major walk -> the fill/where/
            # index-put chain below materializes exactly this view.
            padded = tokens.reshape(sequence_count, row_width)
        else:
            padded = tokens.new_full((sequence_count, row_width), ngram_eos_token_id)
            if processed_tokens:
                padded[req_indices, token_offsets] = torch.where(
                    valid_tokens,
                    tokens,
                    tokens.new_full((), ngram_eos_token_id),
                )
        history = get_req_to_token_pool().get_ngram_context(state_indices)
        if history.shape[1] != ngram_size - 1:
            raise RuntimeError(
                "Qwen4 PLE N-gram cache has the wrong context width: "
                f"{history.shape[1]=} {ngram_size=}"
            )
        ngram_context = torch.cat([history, padded], dim=1)
        if lumotree_ws is not None and ngram_size == 3 and processed_tokens == row_width:
            # Exact LumoTree parent-chain gather for 3-gram context [anc_2, anc_1, tok]
            # using precomputed ws.anc_k3[:W, 1:3] (0 CPU sync, CUDA-graph & side-stream safe).
            anc2 = lumotree_ws.anc_k3[:row_width, 1:3].to(torch.long)
            self_idx = torch.arange(
                row_width, device=tokens.device, dtype=torch.long
            ).unsqueeze(1)
            cols = (torch.cat([anc2, self_idx], dim=1) + 2).clamp(
                min=0, max=2 + row_width - 1
            )
            tree_ngram_windows = (
                ngram_context[0].index_select(0, cols.reshape(-1)).view(row_width, 3)
            )
            tree_ngram_inter = tree_ngram_windows[:, 1:].unsqueeze(0).contiguous()

    sc_boundaries = None
    sc_prefix_lens = None
    if (
        not mode.is_decode()
        and not mode.is_target_verify()
        and getattr(forward_batch, "sparse_ctx_boundaries", None) is not None
    ):
        sc_boundaries = tuple(forward_batch.sparse_ctx_boundaries[:sequence_count])
        if forward_batch.extend_prefix_lens_cpu is not None:
            sc_prefix_lens = tuple(
                int(x) for x in forward_batch.extend_prefix_lens_cpu[:sequence_count]
            )
        elif forward_batch.extend_prefix_lens is not None:
            sc_prefix_lens = tuple(
                int(x) for x in forward_batch.extend_prefix_lens[:sequence_count].tolist()
            )
        else:
            sc_prefix_lens = (0,) * sequence_count

    return _PLEBatch(
        mode=mode,
        use_decode_fast_path=use_decode_fast_path,
        physical_tokens=physical_tokens,
        processed_tokens=processed_tokens,
        lengths=lengths,
        row_width=row_width,
        req_indices=req_indices,
        token_offsets=token_offsets,
        valid_tokens=valid_tokens,
        state_indices=state_indices,
        ngram_context=ngram_context,
        ngram_eos_token_id=ngram_eos_token_id,
        rows_full=rows_full,
        lumotree_ws=lumotree_ws,
        tree_ngram_windows=tree_ngram_windows,
        tree_ngram_inter=tree_ngram_inter,
        sparse_ctx_boundaries=sc_boundaries,
        sparse_ctx_prefix_lens=sc_prefix_lens,
    )


def _ple_rows_full_holds(batch: _PLEBatch) -> bool:
    """Check on the tensors what the PLE (B) shortcuts assume (syncs; tests
    and debugging only, never on the hot path)."""
    if not batch.rows_full or not batch.mode.is_target_verify():
        return False
    rows = batch.lengths.shape[0]
    width = batch.row_width
    if batch.processed_tokens != rows * width:
        return False
    walk = torch.arange(
        batch.processed_tokens, device=batch.req_indices.device, dtype=torch.long
    )
    return bool(
        torch.equal(batch.lengths, torch.full_like(batch.lengths, width))
        and bool(batch.valid_tokens.all())
        and torch.equal(batch.req_indices, walk // width)
        and torch.equal(batch.token_offsets, walk % width)
    )


def _commit_ple_batch(batch: Optional[_PLEBatch], forward_batch: ForwardBatch) -> None:
    """Commit the shared N-gram history after every PLE layer consumed it."""

    if batch is None or batch.ngram_context is None or not batch.processed_tokens:
        return

    pool = get_req_to_token_pool()
    context = batch.ngram_context
    context_len = context.shape[1] - batch.row_width
    if batch.mode.is_target_verify():
        if batch.tree_ngram_inter is not None:
            pool.set_ngram_intermediate_context(batch.tree_ngram_inter)
            return
        step_contexts = context.unfold(1, context_len, 1)[:, 1:]
        if _RND_PLE_B and batch.rows_full:
            # PLE full-row verify: every step is valid, so the where keeps step_contexts
            # (set_intermediate_context copies it either way).
            if _RND_PLE_TEST is not None:
                _RND_PLE_TEST.keep("commit", step_contexts)
            pool.set_ngram_intermediate_context(step_contexts)
            return
        valid_steps = batch.valid_tokens.reshape(
            batch.lengths.shape[0], batch.row_width
        )
        intermediate_context = torch.where(
            valid_steps.unsqueeze(-1),
            step_contexts,
            torch.full_like(step_contexts, batch.ngram_eos_token_id),
        )
        if _RND_PLE_TEST is not None:
            _RND_PLE_TEST.keep("commit", intermediate_context)
        pool.set_ngram_intermediate_context(intermediate_context)
        return

    if batch.use_decode_fast_path:
        # Decode advances every two-token history by exactly one column.  Slicing
        # preserves the int64 values while avoiding arange + gather launches.
        next_context = context[:, batch.row_width :]
        pool.set_ngram_context(batch.state_indices, next_context)
        track = _ple_track_targets(forward_batch, batch)
        if track is not None:
            track_indices, _ = track
            pool.set_ngram_context(track_indices, next_context)
        return

    context_cols = torch.arange(context_len, device=context.device, dtype=torch.long)
    next_context = context.gather(
        1, batch.lengths.unsqueeze(1) + context_cols.unsqueeze(0)
    )
    if batch.sparse_ctx_boundaries is not None:
        from sglang.srt.managers.sparse_ctx import apply_ple_ngram_commit_mask

        prefix_lens = batch.sparse_ctx_prefix_lens or (0,) * batch.lengths.shape[0]
        end_positions = [
            int(p) + int(l) for p, l in zip(prefix_lens, batch.lengths.tolist())
        ]
        next_context = apply_ple_ngram_commit_mask(
            next_context,
            end_positions,
            batch.sparse_ctx_boundaries,
            int(batch.ngram_eos_token_id),
        )
    pool.set_ngram_context(batch.state_indices, next_context)

    track = _ple_track_targets(forward_batch, batch)
    if track is not None:
        track_indices, track_offsets = track
        track_ctx = context.gather(
            1, track_offsets.unsqueeze(1) + context_cols.unsqueeze(0)
        )
        if batch.sparse_ctx_boundaries is not None:
            from sglang.srt.managers.sparse_ctx import apply_ple_ngram_commit_mask

            prefix_lens = batch.sparse_ctx_prefix_lens or (0,) * batch.lengths.shape[0]
            track_end_pos = [
                int(p) + int(o) for p, o in zip(prefix_lens, track_offsets.tolist())
            ]
            track_ctx = apply_ple_ngram_commit_mask(
                track_ctx,
                track_end_pos,
                batch.sparse_ctx_boundaries,
                int(batch.ngram_eos_token_id),
            )
        pool.set_ngram_context(track_indices, track_ctx)


def _ple_track_targets(
    forward_batch: ForwardBatch, batch: _PLEBatch
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Destination slots and gather offsets for the extra-buffer track snapshot.

    With extra_buffer it is the ping-pong track slot — not the request's working
    slot — that `cache_{un,}finished_req` hand to the radix tree, so a side state
    that only writes the working slot gets cached with whatever the track slot's
    previous owner left behind.

    Both PLE side states are laid out `[incoming_state | this chunk's tokens]`, so
    the boundary value is the state's own gather at a smaller offset; callers differ
    only in tensor rank, hence returning offsets rather than doing the gather.
    Masked-off rows route to reserved slot 0 instead of being compacted, so there is
    no host sync and no data-dependent shape and this stays CUDA-graph capturable.

    None when tracking is inactive or its metadata is absent.
    """
    track_indices = forward_batch.mamba_track_indices
    track_mask = forward_batch.mamba_track_mask
    if track_indices is None or track_mask is None:
        return None

    rows = batch.lengths.shape[0]
    track_indices = track_indices[:rows]
    dst = torch.where(track_mask[:rows], track_indices, torch.zeros_like(track_indices))

    if batch.mode.is_decode():
        # One token per step, so the boundary offset is the current one. Decode never
        # carries mamba_track_seqlens, so this path must not consult it.
        return dst, batch.lengths

    aligned = forward_batch.mamba_track_aligned_lens()
    if aligned is None:
        return None

    return dst, aligned[:rows].clamp(min=0).minimum(batch.lengths)


def _pad_token_rows(x: torch.Tensor, total_tokens: int) -> torch.Tensor:
    if x.shape[0] == total_tokens:
        return x
    out = x.new_zeros((total_tokens, *x.shape[1:]))
    out[: x.shape[0]] = x
    return out


def _use_attn_tp_ngram() -> bool:
    return is_dp_attention_enabled() and envs.SGLANG_USE_ATTN_TP_NGRAM.get()


class Qwen4ExpPLEGroupedNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        group_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.eps = eps
        self.group_size = group_size
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(x, self.weight, self._jit_group_size, self.eps)
        compute_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
        else:
            group_shape = x_float.shape[:-1] + (-1, self.group_size)
            variance = x_float.reshape(group_shape).pow(2).mean(dim=-1, keepdim=True)
            variance = variance.expand(group_shape).reshape_as(x_float)
        x_norm = x_float * torch.rsqrt(variance + self.eps)
        weight = self.weight.float() + 1.0
        return (x_norm * weight).to(compute_dtype)


class Qwen4ExpNGramEmbedding(nn.Module):
    _MASK64 = (1 << 64) - 1
    _SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
    _SPLITMIX_M1 = 0xBF58476D1CE4E5B9
    _SPLITMIX_M2 = 0x94D049BB133111EB
    _PRIME_1 = 10007

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        embedding_dim: int,
        ple_layer_index: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.ngram_embed_dim = int(embedding_dim)
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = int(ple_layer_index)
        self.unigram_vocab_size = int(config.vocab_size)
        if self.ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {self.ngram_size}")
        if self.heads_per_ngram <= 0:
            raise ValueError(f"heads_per_ngram must be > 0, got {self.heads_per_ngram}")
        if self.ngram_embed_dim % self.ngram_heads != 0:
            raise ValueError(
                "ple_embed_dim must be divisible by total ngram heads: "
                f"{self.ngram_embed_dim} % {self.ngram_heads} != 0"
            )
        self.ngram_vocab_size_base = int(config.ngram_vocab_size_base)
        if self.ngram_vocab_size_base <= 0:
            raise ValueError("ngram_vocab_size_base must be > 0")
        self.make_ngram_vocab_size_divisible_by = int(
            config.make_ngram_vocab_size_divisible_by
        )
        self.head_dim_per_ngram = self.ngram_embed_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.enable_ple_fusion = envs.SGLANG_ENABLE_QWEN4_PLE_FUSION.get()

        self.register_buffer(
            "layer_multipliers",
            self._build_layer_multipliers(self.ngram_size),
            persistent=True,
        )
        head_vocab_sizes, head_offsets, total_vocab_size = (
            self._build_head_vocab_and_offsets()
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(head_vocab_sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(head_offsets, dtype=torch.long),
            persistent=True,
        )
        padded_vocab_size = (
            (total_vocab_size + self.make_ngram_vocab_size_divisible_by - 1)
            // self.make_ngram_vocab_size_divisible_by
        ) * self.make_ngram_vocab_size_divisible_by
        self.use_attn_tp_ngram = _use_attn_tp_ngram()
        self.gather_dp_tokens = (
            is_dp_attention_enabled()
            and get_attention_dp_size() > 1
            and not self.use_attn_tp_ngram
        )
        _ple_meta_init = bool(getattr(config, "ple_offload_embedding", False)) and (
            os.environ.get("SGLANG_PLE_META_INIT", "1") != "0"
            or os.environ.get("SGLANG_RND_PLE_META", "0") == "1"
        )
        with (torch.device("meta") if _ple_meta_init else nullcontext()):
            self.ngram_embedding = VocabParallelEmbedding(
                padded_vocab_size,
                self.head_dim_per_ngram,
                params_dtype=(
                    torch.float8_e4m3fn
                    if (quant_config is not None and quant_config.get_name() == "fp8")
                    or getattr(config, "ple_embedding_dtype", None) == "float8_e4m3fn"
                    else torch.bfloat16
                ),
                output_dtype=torch.bfloat16,
                use_attn_tp_group=self.use_attn_tp_ngram,
            )
        self.ngram_embedding.register_buffer(
            "weight_scale", torch.ones(1, dtype=torch.bfloat16), persistent=True
        )

    @classmethod
    def _splitmix64(cls, x: int) -> int:
        x = (x + cls._SPLITMIX_GAMMA) & cls._MASK64
        x = ((x ^ (x >> 30)) * cls._SPLITMIX_M1) & cls._MASK64
        x = ((x ^ (x >> 27)) * cls._SPLITMIX_M2) & cls._MASK64
        return (x ^ (x >> 31)) & cls._MASK64

    def _build_layer_multipliers(self, size: int) -> torch.Tensor:
        seed = int(getattr(self.config, "seed", 1234))
        max_long = (1 << 63) - 1
        m_max = max_long // max(self.unigram_vocab_size, 1)
        half_bound = max(1, m_max // 2)
        values = []
        base_seed = seed + self._PRIME_1 * self.ple_layer_index
        for idx in range(size):
            x0 = (base_seed + self._SPLITMIX_GAMMA * (idx + 1)) & self._MASK64
            mixed = self._splitmix64(x0)
            values.append(int(2 * (mixed % half_bound) + 1))
        return torch.tensor(values, dtype=torch.long)

    @staticmethod
    def _find_nth_prime_after(start: int, n: int) -> int:
        prime = int(start)
        for _ in range(n):
            prime = int(sympy.nextprime(prime))
        return prime

    def _build_head_vocab_and_offsets(self):
        sizes = []
        offsets = []
        total = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = self._find_nth_prime_after(
                self.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            sizes.append(size)
            offsets.append(total)
            total += size
        return sizes, offsets, total

    def _embed_ngram_ids(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        lookup_ids, semantic_tokens = self._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        embeddings = self.ngram_embedding(lookup_ids)
        embeddings = embeddings * self.ngram_embedding.weight_scale
        return self._finish_embedding_lookup(
            embeddings, semantic_tokens, forward_batch, physical_tokens
        )

    def _prepare_embedding_lookup(
        self,
        ngram_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> Tuple[torch.Tensor, int]:
        semantic_tokens = ngram_ids.shape[0]
        if not self.gather_dp_tokens:
            return ngram_ids, semantic_tokens

        padded_ngram_ids = _pad_token_rows(ngram_ids, physical_tokens)
        global_tokens = forward_batch.global_dp_buffer_len
        if global_tokens is None:
            raise RuntimeError(
                "global-TP Qwen4 N-gram lookup under DP attention requires a "
                "DP token layout; set SGLANG_USE_ATTN_TP_NGRAM=1 to shard the "
                "table within each attention-TP group"
            )

        global_ngram_ids = ngram_ids.new_empty((global_tokens, *ngram_ids.shape[1:]))
        dp_gather_replicate(
            global_ngram_ids, padded_ngram_ids.contiguous(), forward_batch
        )
        return global_ngram_ids, semantic_tokens

    def _finish_embedding_lookup(
        self,
        embeddings: torch.Tensor,
        semantic_tokens: int,
        forward_batch: ForwardBatch,
        physical_tokens: int,
    ) -> torch.Tensor:
        if not self.gather_dp_tokens:
            return embeddings
        local_embeddings = embeddings.new_empty(
            (physical_tokens, *embeddings.shape[1:])
        )
        dp_scatter(local_embeddings, embeddings.contiguous(), forward_batch)
        return local_embeddings[:semantic_tokens]

    def _hash_contexts(
        self, contexts: torch.Tensor, *, decode_sized: bool = False
    ) -> torch.Tensor:
        contexts = contexts.to(torch.long)
        if self.enable_ple_fusion and decode_sized:
            from sglang.kernels.ops.qwen4_ple import (
                can_fuse_qwen4_ngram_hash,
                fused_qwen4_ngram_hash,
            )

            if can_fuse_qwen4_ngram_hash(
                contexts,
                self.layer_multipliers,
                self.ngram_heads_vocab_sizes,
                self.ngram_heads_offsets,
            ):
                return fused_qwen4_ngram_hash(
                    contexts,
                    self.layer_multipliers,
                    self.ngram_heads_vocab_sizes,
                    self.ngram_heads_offsets,
                    self.eos_token_id,
                )

        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[1] is contexts and cached[2] is not None:
            shifted_tokens = cached[2]
            assert len(shifted_tokens) == self.ngram_size
        else:
            shifted_tokens = [contexts]
            for shift in range(1, self.ngram_size):
                shifted_tokens.append(self._shift_right_ignore_eos(contexts, shift))
            if cached is not None and cached[1] is contexts:
                pool.ple_window_cache = (cached[0], contexts, shifted_tokens)

        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            ngram_idx = ngram - 2
            start_idx = ngram_idx * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mix = shifted_tokens[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mix = torch.bitwise_xor(
                    mix, shifted_tokens[pos] * self.layer_multipliers[pos]
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(
                mix[:, -1:].unsqueeze(-1), head_vocab_sizes.view(1, 1, -1)
            )
            ngram_ids = ngram_ids + head_offsets.view(1, 1, -1)
            blocks.append(ngram_ids[:, 0])
        return torch.cat(blocks, dim=-1)

    def _shift_right_ignore_eos(self, tensor: torch.Tensor, n: int) -> torch.Tensor:
        if n == 0:
            return tensor
        batch_size, seq_len = tensor.shape
        idx = torch.arange(seq_len, device=tensor.device, dtype=torch.long)
        eos_mask = tensor == self.eos_token_id
        eos_pos = torch.where(eos_mask, idx, -1)
        prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat(
            [eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]],
            dim=1,
        )
        segment_start = prev_eos + 1
        pos_in_segment = idx.unsqueeze(0) - segment_start
        src_idx = idx - n
        gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
        shifted = tensor.gather(dim=1, index=gather_idx)
        valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
        return torch.where(valid_mask, shifted, tensor.new_full((), self.eos_token_id))

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if not self.gather_dp_tokens:
            return
        input_ids = forward_batch.input_ids.reshape(-1)
        dummy_ids = input_ids.new_zeros((input_ids.shape[0], self.ngram_heads))
        self._embed_ngram_ids(dummy_ids, forward_batch, input_ids.shape[0])

    def forward(
        self,
        batch: _PLEBatch,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        ngram_ids = self.compute_ngram_ids(batch)
        embeddings = self._embed_ngram_ids(
            ngram_ids, forward_batch, batch.physical_tokens
        )
        return embeddings.flatten(start_dim=-2)

    def compute_ngram_ids(self, batch: _PLEBatch) -> torch.Tensor:
        assert batch.ngram_context is not None
        pool = get_req_to_token_pool()
        cached = pool.ple_window_cache
        if cached is not None and cached[0] is batch:
            contexts = cached[1]
        else:
            if batch.tree_ngram_windows is not None:
                contexts = batch.tree_ngram_windows
            elif batch.use_decode_fast_path:
                contexts = batch.ngram_context
            else:
                contexts = batch.ngram_context.unfold(1, self.ngram_size, 1)[
                    batch.req_indices, batch.token_offsets
                ]
            contexts = contexts.to(torch.long)
            if batch.sparse_ctx_boundaries is not None:
                from sglang.srt.managers.sparse_ctx import apply_ple_ngram_boundary_mask

                contexts = apply_ple_ngram_boundary_mask(
                    contexts,
                    batch.req_indices,
                    batch.token_offsets,
                    batch.sparse_ctx_prefix_lens or (),
                    batch.sparse_ctx_boundaries,
                    int(batch.ngram_eos_token_id),
                )
            pool.ple_window_cache = (batch, contexts, None)
        return self._hash_contexts(
            contexts,
            decode_sized=batch.mode.is_decode() or batch.mode.is_target_verify(),
        )


@triton.jit
def _gather_ple_embedding_from_pinned_kernel(
    weight_ptr,
    ids_ptr,
    output_ptr,
    embedding_dim,
    tp_vocab_start,
    tp_vocab_end,
    is_fp8: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row_id = tl.program_id(0)
    global_idx = tl.load(ids_ptr + row_id)
    in_range = (global_idx >= tp_vocab_start) & (global_idx < tp_vocab_end)
    local_idx = tl.where(in_range, global_idx - tp_vocab_start, 0)
    offsets = tl.arange(0, BLOCK_D)
    mask = offsets < embedding_dim
    if is_fp8:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    else:
        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))
    values = tl.load(
        weight_ptr + local_idx * embedding_dim + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.bfloat16)
    tl.store(
        output_ptr + row_id * embedding_dim + offsets,
        tl.where(in_range, values, 0.0),
        mask=mask,
    )


class Qwen4ExpPinnedHostEmbedding(VocabParallelEmbedding):
    """PLE table read directly from pinned host memory.

    The table stays in its checkpoint storage dtype (fp8 with a per-tensor
    weight_scale for fp8 checkpoints, bf16 otherwise); gathers emit bf16.
    """

    _COPIED_ATTRIBUTES = (
        "quant_config",
        "enable_tp",
        "use_attn_tp_group",
        "tp_size",
        "num_embeddings",
        "org_vocab_size",
        "padding_size",
        "num_added_embeddings",
        "use_presharded_weights",
        "org_vocab_size_padded",
        "num_embeddings_padded",
        "shard_indices",
        "embedding_dim",
        "num_embeddings_per_partition",
        "num_org_embeddings_per_partition",
        "num_added_embeddings_per_partition",
    )

    def __init__(
        self,
        embedding: VocabParallelEmbedding,
        num_sync_shards=None,
        cuda_device: Optional[torch.device] = None,
    ) -> None:
        nn.Module.__init__(self)
        if not isinstance(embedding.quant_method, UnquantizedEmbeddingMethod):
            raise NotImplementedError(
                "PLE embedding offload requires an unquantized embedding table"
            )
        if embedding.weight.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError(
                "PLE embedding offload requires bfloat16 or fp8 weights, got "
                f"{embedding.weight.dtype}"
            )
        if embedding.num_added_embeddings:
            raise NotImplementedError(
                "PLE embedding offload does not support added vocabulary rows"
            )
        for name in self._COPIED_ATTRIBUTES:
            setattr(self, name, getattr(embedding, name))
        # The unquantized CUDA post-load hook is a no-op. Exclude this CPU-only
        # table so the generic loader does not stage it back to GPU unnecessarily.
        self.quant_method = None

        source_weight = embedding.weight
        target_cuda_device = (
            cuda_device if cuda_device is not None else source_weight.device
        )
        self._host_weight_pin = None
        self._ple_early = None
        host_alloc = os.environ.get("SGLANG_PLE_HOST_ALLOC", "")
        async_pin = os.environ.get("SGLANG_PLE_HOST_ALLOC_ASYNC") == "1"
        shape, dtype = source_weight.shape, source_weight.dtype
        from sglang.srt.models.ple_q4 import is_ple_q4_enabled, ple_q4_row_bytes

        self._is_ple_q4 = is_ple_q4_enabled() and (dtype == torch.float8_e4m3fn)
        if self._is_ple_q4:
            shape = (shape[0], ple_q4_row_bytes(self.embedding_dim))
            dtype = torch.uint8
            logger.info(
                "[ple-q4] 4-bit Lloyd-Max PLE enabled: %s uint8 (%.2f GB vs %.2f GB FP8, -48.8%% RAM, 0 VRAM)",
                tuple(shape),
                shape[0] * shape[1] / 1e9,
                shape[0] * self.embedding_dim / 1e9,
            )
        if not host_alloc:
            allocate = partial(
                self._alloc_torch_pinned_weight,
                shape,
                dtype,
                cuda_device=target_cuda_device if async_pin else None,
            )
        elif host_alloc in ("mmap", "mmap_thp", "anon", "anon_thp"):
            from sglang.srt.mem_cache.pool_host.common import alloc_registered_mmap

            use_thp = host_alloc.endswith("_thp")
            if (
                not use_thp
                and self._is_ple_q4
                and host_alloc == "anon"
                and os.environ.get("SGLANG_FAST_FRONT") == "1"
            ):
                # Default 0: under Linux THP defrag=[madvise], MADV_HUGEPAGE on 26.2 GB
                # triggers synchronous direct compaction (48 s stall) even when fragmented
                # MemFree exceeds table size. Opt-in via SGLANG_PLE_Q4_THP=1 (or =auto
                # which only enables under non-blocking defrag=[never]/[defer]).
                _q4_thp = os.environ.get("SGLANG_PLE_Q4_THP", "0").strip().lower()
                if _q4_thp in ("1", "true", "yes", "on"):
                    use_thp = True
                elif _q4_thp == "auto":
                    try:
                        defrag = ""
                        try:
                            with open("/sys/kernel/mm/transparent_hugepage/defrag", "r", encoding="utf-8") as _df:
                                defrag = _df.read()
                        except OSError:
                            pass
                        if "[never]" in defrag or "[defer]" in defrag:
                            use_thp = True
                    except Exception:
                        pass
            allocate = partial(
                alloc_registered_mmap,
                shape,
                dtype,
                thp=use_thp,
                private=host_alloc.startswith("anon"),
                cuda_device=target_cuda_device,
                release_gil=async_pin,
            )
            if os.environ.get("SGLANG_PLE_EARLY_READ") == "1" and not self._is_ple_q4:
                from sglang.srt.model_loader import ple_early

                allocate, self._ple_early = ple_early.wrap_allocate(
                    allocate,
                    shape=shape,
                    dtype=dtype,
                    org_vocab_size=self.org_vocab_size,
                    num_sync_shards=num_sync_shards,
                    tp_start=self.shard_indices.org_vocab_start_index,
                    tp_end=self.shard_indices.org_vocab_end_index,
                    cuda_device=target_cuda_device,
                    release_gil=async_pin,
                )
        else:
            raise ValueError(f"Invalid SGLANG_PLE_HOST_ALLOC={host_alloc!r}")
        if async_pin:
            from sglang.srt.mem_cache.pool_host.common import HostPinTask

            self._host_weight_pin_lock = Lock()
            self._host_weight_pin = HostPinTask("ple-pin", allocate)
            # Only expose metadata to the loader until the first row write.
            weight = torch.empty(shape, dtype=dtype, device="meta")
        else:
            weight = allocate()
        cpu_weight = nn.Parameter(weight, requires_grad=False)
        for name, value in vars(source_weight).items():
            setattr(cpu_weight, name, value)
        cpu_weight.weight_loader = self.weight_loader
        self.register_parameter("weight", cpu_weight)
        # The scale is tiny; keep it with the model instead of offloading it
        # with the table.
        self.register_buffer("weight_scale", embedding.weight_scale, persistent=True)
        del embedding.weight
        self._block_d = triton.next_power_of_2(self.embedding_dim)

    @staticmethod
    def _alloc_torch_pinned_weight(shape, dtype, *, cuda_device=None) -> torch.Tensor:
        started = time.perf_counter()
        device_context = (
            torch.cuda.device(cuda_device) if cuda_device is not None else nullcontext()
        )
        with device_context:
            weight = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        logger.info(
            "PLE host table torch pin: bytes=%d in %.3fs",
            weight.numel() * weight.element_size(),
            time.perf_counter() - started,
        )
        return weight

    def _wait_for_host_weight(self) -> torch.Tensor:
        if self._host_weight_pin is not None:
            with self._host_weight_pin_lock:
                if self._host_weight_pin is not None:
                    buffer, waited, duration = self._host_weight_pin.join()
                    weight = nn.Parameter(buffer, requires_grad=False)
                    vars(weight).update(vars(self.weight))
                    self.weight = weight
                    self._host_weight_pin = None
                    logger.info(
                        "PLE host weight wait: %.3fs (background %.3fs)", waited, duration
                    )
        return self.weight

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if param.is_meta:
            param = self._wait_for_host_weight()
        super().weight_loader(param, loaded_weight)

    def allocate_output(
        self, shape: Tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        allocation_context = nullcontext()
        if self.tp_size > 1:
            allocation_context = use_symmetric_memory(
                get_tp_group(), disabled=not is_allocation_symmetric()
            )
        with allocation_context, torch.inference_mode(False):
            # The gather kernel emits bf16 rows regardless of the table dtype.
            return torch.empty(shape, dtype=torch.bfloat16, device=device)

    def gather(
        self, input_ids: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        expected_shape = (*input_ids.shape, self.embedding_dim)
        if out is None:
            output = self.allocate_output(expected_shape, input_ids.device)
        else:
            if tuple(out.shape) != expected_shape:
                raise ValueError(
                    f"invalid PLE prefetch output shape: {tuple(out.shape)} != "
                    f"{expected_shape}"
                )
            if out.dtype != torch.bfloat16 or out.device != input_ids.device:
                raise ValueError(
                    "PLE prefetch output must be bfloat16 on the id device"
                )
            output = out

        flat_ids = input_ids.reshape(-1).long()
        if flat_ids.numel():
            weight = self._wait_for_host_weight()
            if getattr(self, "_is_ple_q4", False):
                from sglang.srt.models.ple_q4 import gather_ple_q4_pinned_gpu

                gather_ple_q4_pinned_gpu(
                    weight,
                    input_ids,
                    embedding_dim=self.embedding_dim,
                    tp_vocab_start=self.shard_indices.org_vocab_start_index,
                    tp_vocab_end=self.shard_indices.org_vocab_end_index,
                    out=output,
                )
            else:
                _gather_ple_embedding_from_pinned_kernel[(flat_ids.numel(),)](
                    weight.data_ptr(),
                    flat_ids,
                    output,
                    embedding_dim=self.embedding_dim,
                    tp_vocab_start=self.shard_indices.org_vocab_start_index,
                    tp_vocab_end=self.shard_indices.org_vocab_end_index,
                    is_fp8=weight.dtype == torch.float8_e4m3fn,
                    BLOCK_D=self._block_d,
                )
        return output

    def reduce(self, output: torch.Tensor) -> torch.Tensor:
        if self.tp_size > 1 and not get_attn_tp_context().input_scattered:
            if self.use_attn_tp_group:
                return attn_tp_all_reduce(output)
            return tensor_model_parallel_all_reduce(output)
        return output

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.reduce(self.gather(input_ids))


class Qwen4ExpPLELayer(nn.Module):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        layer_id: Optional[int] = None,
        ple_layer_index: int = 0,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.ple_embed_dim = config.ple_embed_dim
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.hc_count = config.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config,
            self.ple_embed_dim,
            ple_layer_index=ple_layer_index,
            quant_config=quant_config,
        )
        if config.ple_offload_embedding:
            num_sync_shards = None
            if os.environ.get("SGLANG_PLE_EARLY_READ") == "1":
                # Both the decoder and the weight loader receive the text config.
                text_config = getattr(config, "text_config", config)
                num_sync_shards = int(
                    getattr(
                        text_config,
                        "split_ngram_parts",
                        getattr(config, "split_ngram_parts", 512),
                    )
                )
            self.ple_embedding.ngram_embedding = Qwen4ExpPinnedHostEmbedding(
                self.ple_embedding.ngram_embedding,
                num_sync_shards=num_sync_shards,
                cuda_device=self.ple_embedding.layer_multipliers.device,
            )
        self.short_conv_dilation = self.ple_embedding.ngram_size
        self.short_conv_state_len = (
            self.conv_kernel_size - 1
        ) * self.short_conv_dilation
        self.conv_channels = self.hc_hidden_size
        self.key_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.conv_channels,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.key_proj",
        )
        self.value_proj = ReplicatedLinear(
            self.ple_embed_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.value_proj",
        )
        norm_hidden = self.hc_hidden_size
        norm_group = self.hidden_size
        self.norm_key = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_query = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.norm_conv = Qwen4ExpPLEGroupedNorm(
            norm_hidden,
            eps=config.rms_norm_eps,
            group_size=norm_group,
        )
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_channels,
            out_channels=self.conv_channels,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_channels,
            padding=(self.conv_kernel_size - 1) * self.short_conv_dilation,
            dilation=self.short_conv_dilation,
            bias=False,
        )
        nn.init.zeros_(self.conv1d.weight)
        self._prefetch_stream = (
            torch.cuda.Stream() if config.ple_offload_embedding else None
        )
        self._graph_prefetch_buffers = {}
        self._eager_prefetch_buffer = None
        self._prefetch_state = None
        # PLE side-stream: (key_normed, value) made on _prefetch_stream, not joined yet.
        self._rnd_side_state = None

    def _apply_ple_norm(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        y = norm(x.flatten(-2, -1))
        return y.unflatten(-1, (self.hc_count, self.hidden_size))

    def _short_conv(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return x
        pool = get_req_to_token_pool()
        conv_state = pool.short_conv_layer_cache(self.layer_id)

        if (
            batch.mode.is_target_verify()
            and batch.lumotree_ws is not None
            and batch.processed_tokens == batch.row_width
            and self.short_conv_dilation == 3
            and self.short_conv_state_len == 9
        ):
            from sglang.srt.speculative.lumotree_triton import (
                lumotree_ple_short_conv_triton,
            )

            w = batch.row_width
            intermediate_cache = pool.short_conv_layer_intermediate_cache(self.layer_id)
            inter_out = (
                intermediate_cache[0, :w]
                if intermediate_cache is not None
                else x.new_empty((w, self.conv_channels, 9), dtype=conv_state.dtype)
            )
            return lumotree_ple_short_conv_triton(
                x.view(w, self.conv_channels),
                conv_state,
                batch.state_indices[:1],
                self.conv1d.weight,
                batch.lumotree_ws.anc_ple9[:w],
                inter_out,
            )

        if batch.use_decode_fast_path:
            # Preserve the native depthwise-convolution and SiLU implementations;
            # only remove decode identities around them.  With row_width=1 the
            # padded/transpose path is exactly x.unsqueeze(-1), and every state
            # boundary is the contiguous one-column shift below.
            from sglang.kernels.ops.qwen4_ple import (
                can_fuse_qwen4_short_conv_state,
                fused_qwen4_short_conv_state,
            )

            fused_state = can_fuse_qwen4_short_conv_state(
                conv_state, batch.state_indices, x
            )
            if fused_state:
                conv_input = fused_qwen4_short_conv_state(
                    conv_state, batch.state_indices, x
                )
            else:
                state = conv_state.index_select(0, batch.state_indices).to(
                    dtype=x.dtype
                )
                conv_input = torch.cat([state, x.unsqueeze(-1)], dim=-1)
            conv_output = F.conv1d(
                conv_input,
                self.conv1d.weight.to(dtype=x.dtype),
                bias=None,
                dilation=self.short_conv_dilation,
                groups=self.conv_channels,
            ).squeeze(-1)
            next_state = conv_input[:, :, batch.row_width :]
            if not fused_state:
                conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, _ = track
                conv_state[track_indices] = next_state.to(dtype=conv_state.dtype)
            return F.silu(conv_output)

        state = conv_state.index_select(0, batch.state_indices).to(dtype=x.dtype)
        # PLE full-row verify: full rows -> x is already the padded row grid.
        rnd_full = _RND_PLE_B and batch.rows_full
        if rnd_full:
            padded_seq = x.reshape(
                batch.lengths.shape[0], batch.row_width, self.conv_channels
            )
        else:
            padded_seq = x.new_zeros(
                (batch.lengths.shape[0], batch.row_width, self.conv_channels)
            )
            padded_seq[batch.req_indices, batch.token_offsets] = x
        conv_input = torch.cat([state, padded_seq.transpose(1, 2)], dim=-1)
        conv_output = F.conv1d(
            conv_input,
            self.conv1d.weight.to(dtype=x.dtype),
            bias=None,
            dilation=self.short_conv_dilation,
            groups=self.conv_channels,
        ).transpose(1, 2)

        if batch.mode.is_target_verify():
            intermediate_cache = pool.short_conv_layer_intermediate_cache(self.layer_id)
            if intermediate_cache is not None:
                if self.short_conv_state_len:
                    intermediate_state = conv_input.unfold(
                        2, self.short_conv_state_len, 1
                    )[:, :, 1 : batch.row_width + 1].permute(0, 2, 1, 3)
                    if not rnd_full:
                        # (B) lets the copy_ below do this repack directly.
                        intermediate_state = intermediate_state.contiguous()
                else:
                    intermediate_state = x.new_empty(
                        (
                            batch.lengths.shape[0],
                            batch.row_width,
                            self.conv_channels,
                            0,
                        )
                    )
                if not rnd_full:
                    # (B): every step is valid, so this where keeps the state.
                    valid_steps = batch.valid_tokens.reshape(
                        batch.lengths.shape[0], batch.row_width, 1, 1
                    )
                    intermediate_state = torch.where(
                        valid_steps,
                        intermediate_state,
                        torch.zeros_like(intermediate_state),
                    )
                intermediate_cache[: batch.lengths.shape[0], : batch.row_width].copy_(
                    intermediate_state.to(dtype=intermediate_cache.dtype)
                )
        else:
            state_cols = torch.arange(
                self.short_conv_state_len, device=x.device, dtype=torch.long
            )

            def _gather_at(offsets: torch.Tensor) -> torch.Tensor:
                return conv_input.gather(
                    2,
                    (offsets.unsqueeze(1) + state_cols.unsqueeze(0))
                    .unsqueeze(1)
                    .expand(-1, self.conv_channels, -1),
                )

            next_state = _gather_at(batch.lengths)
            if batch.sparse_ctx_boundaries is not None:
                from sglang.srt.managers.sparse_ctx import (
                    apply_ple_short_conv_boundary_reset,
                )

                conv_output, next_state = apply_ple_short_conv_boundary_reset(
                    conv_output,
                    conv_input,
                    self.conv1d.weight,
                    batch.lengths,
                    batch.sparse_ctx_prefix_lens or (),
                    batch.sparse_ctx_boundaries,
                    dilation=self.short_conv_dilation,
                    next_state=next_state,
                )
            conv_state[batch.state_indices] = next_state.to(dtype=conv_state.dtype)

            # Same boundary mamba uses, into the slot the radix tree reads.
            track = _ple_track_targets(forward_batch, batch)
            if track is not None:
                track_indices, track_offsets = track
                track_state = _gather_at(track_offsets)
                if batch.sparse_ctx_boundaries is not None:
                    from sglang.srt.managers.sparse_ctx import (
                        _segment_ids_for_positions,
                    )

                    prefix_lens = batch.sparse_ctx_prefix_lens or (0,) * batch.lengths.shape[0]
                    for r_idx, b_list in enumerate(batch.sparse_ctx_boundaries):
                        if not b_list or r_idx >= track_state.shape[0]:
                            continue
                        t_off = int(track_offsets[r_idx].item())
                        if t_off <= 0:
                            continue
                        end_p = int(prefix_lens[r_idx]) + t_off
                        t_pos = torch.arange(
                            end_p - self.short_conv_state_len,
                            end_p,
                            device=track_state.device,
                            dtype=torch.long,
                        )
                        t_seg = _segment_ids_for_positions(t_pos, b_list)
                        bad = t_seg != t_seg[-1]
                        if bool(bad.any()):
                            track_state[r_idx, :, bad] = 0
                conv_state[track_indices] = track_state.to(dtype=conv_state.dtype)

        if rnd_full:
            # PLE full-row verify: the row-major walk of (rows, row_width) is a reshape.
            return F.silu(
                conv_output.reshape(batch.processed_tokens, self.conv_channels)
            )
        return F.silu(conv_output[batch.req_indices, batch.token_offsets])

    def forward_idle(self, forward_batch: ForwardBatch) -> None:
        if self._prefetch_state is not None:
            self._consume_prefetched_embeddings(forward_batch)
        else:
            self.ple_embedding.forward_idle(forward_batch)

    def _allocate_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        offloaded_embedding = self.ple_embedding.ngram_embedding
        return offloaded_embedding.allocate_output(
            (lookup_tokens, self.ple_embed_dim), lookup_ids.device
        )

    def _get_prefetch_buffer(
        self, lookup_tokens: int, lookup_ids: torch.Tensor
    ) -> torch.Tensor:
        if get_is_capture_mode():
            buffer = self._graph_prefetch_buffers.get(lookup_tokens)
            if buffer is None:
                buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
                self._graph_prefetch_buffers[lookup_tokens] = buffer
            return buffer

        buffer = self._eager_prefetch_buffer
        if buffer is None or buffer.shape[0] < lookup_tokens:
            buffer = self._allocate_prefetch_buffer(lookup_tokens, lookup_ids)
            self._eager_prefetch_buffer = buffer
        return buffer[:lookup_tokens]

    def start_prefetch(
        self,
        batch: Optional[_PLEBatch],
        forward_batch: ForwardBatch,
    ) -> None:
        """Gather PLE rows via UVA while the preceding decoder layer runs."""
        if self._prefetch_stream is None:
            return
        if self._prefetch_state is not None:
            raise RuntimeError("PLE prefetch state was not consumed before reuse")
        if batch is None:
            if not self.ple_embedding.gather_dp_tokens:
                return
            physical_tokens = forward_batch.input_ids.numel()
            ngram_ids = forward_batch.input_ids.new_zeros(
                (physical_tokens, self.ple_embedding.ngram_heads)
            )
        else:
            physical_tokens = batch.physical_tokens
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)

        lookup_ids, semantic_tokens = self.ple_embedding._prepare_embedding_lookup(
            ngram_ids, forward_batch, physical_tokens
        )
        lookup_tokens = lookup_ids.shape[0]
        if lookup_tokens == 0:
            return
        prefetched = self._get_prefetch_buffer(lookup_tokens, lookup_ids)
        output_view = prefetched.view(lookup_tokens, self.ple_embedding.ngram_heads, -1)
        offloaded_embedding = self.ple_embedding.ngram_embedding

        stream = self._prefetch_stream
        stream.wait_stream(torch.cuda.current_stream())
        lookup_ids.record_stream(stream)
        with torch.cuda.stream(stream):
            offloaded_embedding.gather(lookup_ids, out=output_view)
        self._prefetch_state = prefetched, semantic_tokens, physical_tokens

    def _consume_prefetched_embeddings(
        self, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if self._prefetch_state is None:
            raise RuntimeError("PLE prefetch state is missing")
        embeddings, semantic_tokens, physical_tokens = self._prefetch_state
        torch.cuda.current_stream().wait_stream(self._prefetch_stream)
        embeddings = self.ple_embedding.ngram_embedding.reduce(embeddings)
        embeddings = embeddings * self.ple_embedding.ngram_embedding.weight_scale
        embeddings = self.ple_embedding._finish_embedding_lookup(
            embeddings,
            semantic_tokens,
            forward_batch,
            physical_tokens,
        )
        self._prefetch_state = None
        return embeddings

    def rnd_start_side(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        ngram_size: Optional[int],
        ngram_eos_token_id: Optional[int],
    ) -> _PLEBatch:
        """PLE (A): fork the token-only PLE work onto _prefetch_stream.

        The calls are the serial path's own (_prepare_ple_batch, the n-gram
        hash, the UVA gather, then reduce, scale, key/value projections and
        norm_key from forward), in the same order, on the side stream.  The
        fork is a wait on the current stream like start_prefetch, so the side
        reads the n-gram history only after everything queued before it;
        forward() joins right before the first consumer."""
        if self._prefetch_state is not None or self._rnd_side_state is not None:
            raise RuntimeError("PLE prefetch state was not consumed before reuse")
        main = torch.cuda.current_stream()
        side = self._prefetch_stream
        side.wait_stream(main)
        _rnd_record_stream(
            (
                input_ids,
                forward_batch.req_pool_indices,
                forward_batch.out_cache_loc,
                forward_batch.extend_seq_lens,
            ),
            side,
        )
        from sglang.srt.layers.quantization.w8a16_gemv import (
            scratch_slot as _gemv_scratch_slot,
        )

        with torch.cuda.stream(side), _gemv_scratch_slot(2):
            batch = _prepare_ple_batch(
                input_ids,
                forward_batch,
                ngram_size=ngram_size,
                ngram_eos_token_id=ngram_eos_token_id,
            )
            if batch is None or not batch.processed_tokens:
                raise RuntimeError("PLE side path needs a non-empty PLE batch")
            ngram_ids = self.ple_embedding.compute_ngram_ids(batch)
            lookup_ids, semantic_tokens = self.ple_embedding._prepare_embedding_lookup(
                ngram_ids, forward_batch, batch.physical_tokens
            )
            lookup_tokens = lookup_ids.shape[0]
            prefetched = self._get_prefetch_buffer(lookup_tokens, lookup_ids)
            output_view = prefetched.view(
                lookup_tokens, self.ple_embedding.ngram_heads, -1
            )
            offloaded_embedding = self.ple_embedding.ngram_embedding
            offloaded_embedding.gather(lookup_ids, out=output_view)
            embeddings = offloaded_embedding.reduce(prefetched)
            embeddings = embeddings * offloaded_embedding.weight_scale
            embeddings = self.ple_embedding._finish_embedding_lookup(
                embeddings,
                semantic_tokens,
                forward_batch,
                batch.physical_tokens,
            )
            key, _ = self.key_proj(embeddings)
            value, _ = self.value_proj(embeddings)
            key = key.reshape(batch.processed_tokens, self.hc_count, self.hidden_size)
            key_normed = self._apply_ple_norm(self.norm_key, key)
        self._rnd_side_state = (key_normed, value)
        return batch

    def _rnd_join_side(self, batch: _PLEBatch, token_count: int):
        key_normed, value = self._rnd_side_state
        self._rnd_side_state = None
        if key_normed.shape[0] != token_count:
            raise RuntimeError(
                "PLE side rows do not match the PLE query: "
                f"{key_normed.shape[0]=} {token_count=}"
            )
        main = torch.cuda.current_stream()
        main.wait_stream(self._prefetch_stream)
        _rnd_record_stream(
            (
                key_normed,
                value,
                batch.lengths,
                batch.req_indices,
                batch.token_offsets,
                batch.valid_tokens,
                batch.state_indices,
                batch.ngram_context,
                batch.tree_ngram_windows,
                batch.tree_ngram_inter,
            ),
            main,
        )
        return key_normed, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        batch: _PLEBatch,
    ) -> torch.Tensor:
        hidden_states = hidden_states[: batch.processed_tokens]
        # PLE side-stream: key_normed/value are being made on _prefetch_stream.
        rnd_side = self._rnd_side_state is not None
        if not rnd_side:
            if self._prefetch_state is not None:
                embeddings = self._consume_prefetched_embeddings(forward_batch)
            else:
                embeddings = self.ple_embedding(batch, forward_batch)
            key, _ = self.key_proj(embeddings)
            value, _ = self.value_proj(embeddings)
        token_count = hidden_states.shape[0]
        hidden_size = self.hidden_size
        hc_count = self.hc_count
        if hidden_states.shape[-1] != hc_count * hidden_size:
            raise RuntimeError(
                "PLE hidden size does not match its hyper-connection layout: "
                f"expected {hc_count * hidden_size}, got {hidden_states.shape[-1]}"
            )
        if not rnd_side:
            key = key.reshape(token_count, hc_count, hidden_size)
        query = hidden_states.reshape(token_count, hc_count, hidden_size)
        if not rnd_side:
            key_normed = self._apply_ple_norm(self.norm_key, key)
        query_normed = self._apply_ple_norm(self.norm_query, query)
        if rnd_side:
            # Join right before the first use of the side results.
            key_normed, value = self._rnd_join_side(batch, token_count)
        if _RND_PLE_TEST is not None:
            _RND_PLE_TEST.keep("kv", key_normed, value)
            _RND_PLE_TEST.note(side=rnd_side, rows_full=batch.rows_full)
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True)
        gate = gate / math.sqrt(hidden_size)
        fused_gate_value = False
        if batch.use_decode_fast_path:
            from sglang.kernels.ops.qwen4_ple import (
                can_fuse_qwen4_gate_value,
                fused_qwen4_gate_value,
            )

            fused_gate_value = can_fuse_qwen4_gate_value(gate, value)
        if fused_gate_value:
            gated_value = fused_qwen4_gate_value(gate, value)
        else:
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gate = torch.sigmoid(gate)
            gated_value = gate * value.unsqueeze(-2)
        gated_value_normed = self._apply_ple_norm(self.norm_conv, gated_value)
        gated_value = gated_value.flatten(-2)
        gated_value_normed = gated_value_normed.flatten(-2)
        conv_output = self._short_conv(
            gated_value_normed,
            forward_batch,
            batch,
        )
        output = gated_value + conv_output
        if not batch.use_decode_fast_path and not (_RND_PLE_B and batch.rows_full):
            output = torch.where(
                batch.valid_tokens.unsqueeze(-1),
                output,
                torch.zeros_like(output),
            )
        output = _pad_token_rows(output, batch.physical_tokens)
        if _RND_PLE_TEST is not None:
            _RND_PLE_TEST.keep("ple", output)
        return output


class _PendingHCCombine:
    """A layer's HC combine that has not been launched yet.

    H2 (`SGLANG_HC_LAYER_APPLY_FUSED`): the MoE boundary's apply is the only
    thing standing between layer L's block output and layer L+1's HC mix, and
    the mix's K0 already owns exactly the row slice the apply writes. So the
    combine travels across the model loop in place of the hidden states and is
    launched as that K0's prologue. Every path that needs the residual as a
    real tensor calls `materialize()` instead.
    """

    __slots__ = ("hc", "block_output", "residuals", "shared_output", "shared_gate")

    def __init__(self, hc, block_output, residuals, shared_output, shared_gate):
        self.hc = hc
        self.block_output = block_output
        self.residuals = residuals
        self.shared_output = shared_output
        self.shared_gate = shared_gate

    def materialize(self) -> torch.Tensor:
        return self.hc.combine(
            self.block_output,
            self.residuals,
            self.shared_output,
            self.shared_gate,
        )


class Qwen4ExpLayerExtensionMixin:
    def _init_qwen4_exp_layer_extensions(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.ple = None

        for attr_name in (
            "input_layernorm",
            "post_attention_layernorm",
            "layer_communicator",
        ):
            if hasattr(self, attr_name):
                delattr(self, attr_name)

        if (layer_id + 1) in config.ple_layer_ids:
            ple_layer_ids_sorted = sorted(set(config.ple_layer_ids))
            ple_layer_index = {
                abs_id: index for index, abs_id in enumerate(ple_layer_ids_sorted)
            }[layer_id + 1]
            # PLE is a sibling of the attn block (self.ple), so strip the block-type
            # segment like the dense mlp; else quant prefix misses ckpt skip-list → NaN.
            ple_prefix = prefix.replace(".linear_attn", "").replace(".self_attn", "")
            self.ple = Qwen4ExpPLELayer(
                config,
                quant_config=quant_config,
                prefix=f"{ple_prefix}.ple" if ple_prefix else "ple",
                layer_id=layer_id,
                ple_layer_index=ple_layer_index,
            )

        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        layer_prefix = prefix.replace(".linear_attn", "").replace(
            ".self_attn", ""
        )
        attn_hc_prefix = (
            f"{layer_prefix}.attn_hyper_connection"
            if layer_prefix
            else "attn_hyper_connection"
        )
        mlp_hc_prefix = (
            f"{layer_prefix}.mlp_hyper_connection"
            if layer_prefix
            else "mlp_hyper_connection"
        )
        # H2: may this layer's MoE combine be deferred into the next layer's
        # attention mix? The next layer has to exist and must not run a PLE --
        # the PLE query reads the combined residual, so the apply cannot move
        # past it. (The draft backbone is one layer, so it never defers.)
        next_layer_id = layer_id + 1
        self._hc_defer_to_next_layer = (
            next_layer_id < int(config.num_hidden_layers)
            and (next_layer_id + 1) not in config.ple_layer_ids
        ) or (
            _HB_1K_DRAFT_MISC_FUSED
            and next_layer_id == int(config.num_hidden_layers)
        )

        self.attn_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
            quant_config=qwen4_exp_dense_fp8_quant_config(
                quant_config,
                f"{attn_hc_prefix}.input_mix_weight_down",
                "hyper_connection",
            ),
            prefix=attn_hc_prefix,
        )
        self.mlp_hyper_connection = GatedResidual(
            hc_config,
            use_mix=True,
            use_combine=True,
            quant_config=qwen4_exp_dense_fp8_quant_config(
                quant_config,
                f"{mlp_hc_prefix}.input_mix_weight_down",
                "hyper_connection",
            ),
            prefix=mlp_hc_prefix,
        )

    def _prepare_qwen4_exp_attn(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        *,
        ple_batch: Optional[_PLEBatch],
        gate_stream: Optional[torch.cuda.Stream] = None,
    ):
        """`gate_stream` goes to the attention HC mix; the block must join it."""
        if isinstance(hidden_states, _PendingHCCombine):
            pending = hidden_states
            if self.ple is None:
                # H2: the deferred apply becomes this mix's K0 prologue.
                # `combine_then_mix` falls back to combine + mix for any shape
                # the fused prologue cannot serve.
                return pending.hc.combine_then_mix(
                    pending.block_output,
                    pending.residuals,
                    self.attn_hyper_connection,
                    shared_output=pending.shared_output,
                    shared_gate=pending.shared_gate,
                    fused_attr="_layer_apply_fused",
                    gate_stream=gate_stream,
                )
            # The PLE reads the combined residual as its query, so it has to
            # exist before the mix; `_hc_defer_to_next_layer` keeps the
            # previous layer off this path, and this is the safety net.
            hidden_states = pending.materialize()

        hc_dim = self.hc_count * self.hidden_size
        if hidden_states.shape[-1] != hc_dim:
            assert hidden_states.shape[-1] == self.hidden_size
            hidden_states = torch.cat(
                [hidden_states for _ in range(self.hc_count)], dim=-1
            )

        if self.ple is not None:
            if ple_batch is None:
                if not _get_ple_forward_mode(forward_batch).is_idle():
                    raise RuntimeError(
                        "non-idle Qwen4 PLE forward is missing its batch"
                    )
                self.ple.forward_idle(forward_batch)
            else:
                ple_query = (
                    hidden_states if residual is None else hidden_states + residual
                )
                hidden_states = hidden_states + self.ple(
                    ple_query, forward_batch, ple_batch
                )

        hidden_states, residual = self.attn_hyper_connection.mix(
            hidden_states, gate_stream=gate_stream
        )
        return hidden_states, residual

    def _mlp_gate_stream(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> Optional[torch.cuda.Stream]:
        """Side stream for the MLP combine gate, joined by `self.mlp` dual-stream path."""
        if not envs.SGLANG_HC_SIDE_GATE_ALL.get():
            return None
        if forward_batch.forward_mode.is_idle() or not self.config.num_experts:
            return None
        alt_stream = getattr(self.mlp, "alt_stream", None)
        if alt_stream is None or not get_is_capture_mode() or torch.compiler.is_compiling():
            return None
        if get_moe_a2a_backend().is_deepep() or get_moe_a2a_backend().is_mori():
            return None
        if self._qwen4_exp_use_dp_moe_gather() or self._qwen4_exp_use_attn_tp_a2a_scatter():
            return None
        num_tokens = hidden_states.shape[0]
        if not (0 < num_tokens <= _HC_MIX2_MAX_ROWS):
            return None
        return alt_stream

    def _prepare_qwen4_exp_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        bo_scale: Optional[torch.Tensor] = None,
    ):
        if isinstance(hidden_states, tuple):
            hidden_states, bo_scale = hidden_states
        gate_stream = self._mlp_gate_stream(hidden_states, forward_batch)
        if (
            _HC_FUSED
            or getattr(self.attn_hyper_connection, "_apply_mix_fused", False)
            or getattr(self.attn_hyper_connection, "_prefill_w_down_inj", None) is not None
        ) and get_parallel().attn_tp_size == 1:
            # `combine_then_mix` falls back to combine + mix when neither
            # fusion applies to this shape.
            return self.attn_hyper_connection.combine_then_mix(
                hidden_states,
                residual,
                self.mlp_hyper_connection,
                gate_stream=gate_stream,
                bo_scale=bo_scale,
            )
        if bo_scale is not None:
            hidden_states.mul_(bo_scale.to(hidden_states.dtype)[:, None])
            bo_scale = None
        if not forward_batch.forward_mode.is_idle():
            hidden_states = attn_tp_all_reduce(hidden_states)
        hidden_states = self.attn_hyper_connection.combine(hidden_states, residual)
        hidden_states, residual = self.mlp_hyper_connection.mix(
            hidden_states, gate_stream=gate_stream
        )
        return hidden_states, residual

    def _qwen4_exp_use_dp_moe_gather(self) -> bool:
        return get_attention_dp_size() > 1 and get_moe_a2a_backend().is_none()

    def _qwen4_exp_use_attn_tp_a2a_scatter(self) -> bool:
        return get_parallel().attn_tp_size > 1 and not get_moe_a2a_backend().is_none()

    def _run_qwen4_exp_mlp(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if not self.config.num_experts:
            return self.mlp(hidden_states)

        use_dp_moe_gather = self._qwen4_exp_use_dp_moe_gather()
        use_attn_tp_a2a_scatter = self._qwen4_exp_use_attn_tp_a2a_scatter()

        if use_dp_moe_gather:
            hidden_states, local_hidden_states = (
                get_global_dp_buffer(get_tp_group()),
                hidden_states,
            )
            dp_gather_replicate(hidden_states, local_hidden_states, forward_batch)
        elif hidden_states.shape[0] == 0 and get_moe_a2a_backend().is_none():
            # Only safe to short-circuit an empty batch when the MoE holds no collective;
            # under deepep an idle DP rank must still join dispatch/combine or peers hang.
            return hidden_states

        attn_tp_chunks = None
        if use_attn_tp_a2a_scatter:
            attn_tp_size = get_parallel().attn_tp_size
            attn_tp_chunks = list(hidden_states.tensor_split(attn_tp_size))
            hidden_states = attn_tp_chunks[get_parallel().attn_tp_rank].contiguous()

        if (
            _VT_TAU > 0
            and forward_batch.forward_mode.is_target_verify()
            and forward_batch.batch_size == 1
        ):
            from sglang.srt.speculative.vt_kernels import verify_moe_context

            with verify_moe_context(forward_batch, hidden_states.shape[0], hidden_states.device):
                hidden_states = self.mlp(hidden_states, forward_batch)
        else:
            hidden_states = self.mlp(hidden_states, forward_batch)

        if use_dp_moe_gather:
            hidden_states, global_hidden_states = (
                get_local_dp_buffer(get_tp_group()),
                hidden_states,
            )
            if should_use_dp_reduce_scatterv():
                get_tp_group().reduce_scatterv(
                    global_hidden_states,
                    output=hidden_states,
                    sizes=get_dp_global_num_tokens(),
                )
            else:
                dp_scatter(hidden_states, global_hidden_states, forward_batch)
        elif use_attn_tp_a2a_scatter:
            assert attn_tp_chunks is not None
            gathered = [torch.empty_like(t) for t in attn_tp_chunks]
            attn_tp_all_gather(gathered, hidden_states.contiguous())
            hidden_states = torch.cat(gathered)

        return hidden_states

    def _postprocess_qwen4_exp_layer(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ):
        # R6: when the MoE deferred its shared-expert join, hand it to the HC
        # apply so `routed + gate * shared` and the residual update are one
        # kernel. `_pending_shared_join` is reset by every MoE forward.
        pending = getattr(self.mlp, "_pending_shared_join", None)
        shared_output, shared_gate = pending if pending is not None else (None, None)
        hc = self.mlp_hyper_connection
        if (
            self._hc_defer_to_next_layer
            and get_parallel().attn_tp_size == 1
            and residual is not None
            and len(residual) > 2
            and residual[2] is not None
            and (
                (
                    getattr(hc, "_layer_apply_fused", False)
                    and residual[2].dim() != 2
                    and 0 < hidden_states.shape[0] <= _HC_MIX2_MAX_ROWS
                )
                or (
                    residual[2].dim() == 2
                    and hidden_states.shape[0] >= HC_PREFILL_MIN_M
                    and not get_is_capture_mode()
                    and not torch.cuda.is_current_stream_capturing()
                )
            )
        ):
            # H2: hand the combine to the next layer's mix instead of
            # launching it. Nothing between here and that mix reads the
            # residual (`_hc_defer_to_next_layer` excludes the PLE layer and
            # the last layer, and the aux-hidden-state capture is inert for
            # this model), so the apply can be its K0 prologue.
            return (
                _PendingHCCombine(
                    hc, hidden_states, residual, shared_output, shared_gate
                ),
                None,
            )
        hidden_states = hc.combine(
            hidden_states, residual, shared_output, shared_gate
        )
        return hidden_states, None


class Qwen4ExpLinearDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5LinearDecoderLayer
):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__(config, layer_id, quant_config, prefix, alt_stream, is_nextn)
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def _attn_gate_stream(
        self, hidden_states, forward_batch: ForwardBatch
    ) -> Optional[torch.cuda.Stream]:
        """Side stream for the attention combine gate, joined by `linear_attn`."""
        if forward_batch.forward_mode.is_idle():
            return None
        if isinstance(hidden_states, _PendingHCCombine):
            num_tokens = hidden_states.block_output.shape[0]
        else:
            num_tokens = hidden_states.shape[0]
        return self.linear_attn.front_gate_stream(num_tokens)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        **kwargs,
    ):
        forward_batch = kwargs.get("forward_batch", None)

        hidden_states, residual = self._prepare_qwen4_exp_attn(
            hidden_states,
            residual,
            forward_batch,
            ple_batch=kwargs.get("ple_batch"),
            gate_stream=self._attn_gate_stream(hidden_states, forward_batch),
        )

        if not forward_batch.forward_mode.is_idle():
            defer_out = (
                get_parallel().attn_tp_size == 1
                and not get_is_capture_mode()
                and not torch.cuda.is_current_stream_capturing()
                and hidden_states.shape[0] >= max(HC_PREFILL_MIN_M, _HC_MIX2_MAX_ROWS + 1)
            )
            hidden_states = self.linear_attn(
                hidden_states,
                forward_batch,
                return_deferred_scale=defer_out,
            )

        hidden_states, residual = self._prepare_qwen4_exp_mlp(
            hidden_states, residual, forward_batch
        )
        hidden_states = self._run_qwen4_exp_mlp(hidden_states, forward_batch)
        return self._postprocess_qwen4_exp_layer(hidden_states, residual, forward_batch)


class Qwen4ExpAttentionDecoderLayer(
    Qwen4ExpLayerExtensionMixin, Qwen3_5AttentionDecoderLayer
):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
        is_nextn: bool = False,
    ) -> None:
        config.attn_output_gate = True
        super().__init__(config, layer_id, quant_config, prefix, alt_stream, is_nextn)
        self._is_nextn = bool(is_nextn)
        from sglang.srt.layers.attention.qsa.config import is_qwen_qsa
        from sglang.srt.layers.attention.qsa.glue import build_qsa_indexer

        self.is_qsa = is_qwen_qsa(config)
        if self.is_qsa:
            self.indexer = build_qsa_indexer(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.indexer" if prefix else "indexer",
                rotary_emb=self.rotary_emb,
            )
        self._init_qwen4_exp_layer_extensions(config, layer_id, quant_config, prefix)

    def _compute_qsa_topk_indices(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        deferred_copies=None,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.qsa.glue import (
            get_qsa_indexer_metadata,
            resolve_qsa_sparse_backend,
        )

        backend = get_attn_backend()
        sparse_backend = resolve_qsa_sparse_backend(backend)
        should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
        if should_reuse is not None and should_reuse(forward_batch):
            # MTP decode steps reuse the draft-extend's target-aligned
            # selection; the indexer never runs inside the decode graph.
            return sparse_backend.lookup_mtp_sparse_indices(
                forward_batch, self.layer_id
            )
        indexer_metadata = get_qsa_indexer_metadata(
            backend, self.layer_id, forward_batch
        )
        should_capture = getattr(
            sparse_backend, "should_capture_mtp_sparse_indices", None
        )
        capture_active = bool(
            should_capture is not None and should_capture(forward_batch)
        )
        topk_indices = self.indexer(
            hidden_states,
            positions,
            forward_batch,
            indexer_metadata,
            allow_short_dense_bypass=not capture_active,
        )
        if capture_active:
            if deferred_copies is not None:
                side = torch.cuda.current_stream()
                # Record after the indexer but before the anchor/copy kernels.
                deferred_copies[side] = side.record_event()
                spec = forward_batch.spec_info
                _rnd_record_stream((forward_batch.req_pool_indices,
                                    getattr(forward_batch, "extend_seq_lens", None),
                                    getattr(spec, "extend_seq_lens_tensor", None),
                                    getattr(spec, "num_accept_tokens", None),
                                    indexer_metadata.sequence_lengths, indexer_metadata.token_to_batch_idx), side)
            sparse_backend.capture_mtp_sparse_indices(
                topk_indices, forward_batch, self.layer_id, metadata=indexer_metadata
            )
        return topk_indices

    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        return_deferred_scale: bool = False,
    ) -> torch.Tensor:
        overlap_indexer = (
            self.is_qsa
            and self.alt_stream is not None
            and get_is_capture_mode()
            and hidden_states.shape[0] < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD
        )
        attention_kwargs = {}
        qsa_stream = (
            _get_qsa_hi_stream(hidden_states.device)
            if (_QSA_HIGH_PRIO_ALT and overlap_indexer and hidden_states.is_cuda)
            else self.alt_stream
        )
        zero_kernel_lookup = False
        if overlap_indexer:
            # The indexer chain reads only hidden_states/positions and writes
            # QSA-private pool buffers, so it runs concurrently with the main
            # qkv projection + norm/rope chain.
            current_stream = torch.cuda.current_stream()
            pending = getattr(forward_batch, "_pb_qsa_copies", None)
            from sglang.srt.layers.attention.qsa.glue import resolve_qsa_sparse_backend

            sparse_backend = resolve_qsa_sparse_backend(get_attn_backend())
            should_reuse = getattr(sparse_backend, "should_reuse_mtp_sparse_indices", None)
            mtp_state = getattr(sparse_backend, "_mtp_shared_sparse_indices", None)
            if (
                should_reuse is not None
                and should_reuse(forward_batch)
                and mtp_state is not None
                and getattr(mtp_state, "packed_indices", None) is not None
            ):
                # 0-kernel MTP pre-packed lookup: do NOT stall qsa_stream (which may
                # already be running attn_hyper_connection's combine gate) behind main!
                zero_kernel_lookup = True
                topk_indices = sparse_backend.lookup_mtp_sparse_indices(
                    forward_batch, self.layer_id
                )
            else:
                qsa_stream.wait_stream(current_stream)
                if pending is not None:
                    pending[qsa_stream] = None
                    _rnd_record_stream((hidden_states, positions), qsa_stream)
                from sglang.srt.layers.quantization.w8a16_gemv import (
                    scratch_slot as _gemv_scratch_slot,
                )

                with torch.cuda.stream(qsa_stream), _gemv_scratch_slot(1):
                    topk_indices = self._compute_qsa_topk_indices(
                        hidden_states, positions, forward_batch, pending
                    )

        q, k, v, gate = self._prepare_qkv_gate(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )

        save_kv_cache = True
        kv_pool = (
            get_token_to_kv_pool()
            if (
                _QSA_EARLY_KV_STORE
                and overlap_indexer
                and not forward_batch.forward_mode.is_idle()
                and forward_batch.out_cache_loc is not None
            )
            else None
        )
        if (
            kv_pool is not None
            and k is not None
            and v is not None
            and not getattr(kv_pool, "_packed_mxfp4_active", False)
            and not getattr(kv_pool, "_fakequant_active", False)
        ):
            global _LOGGED_QSA_EARLY_KV
            if not _LOGGED_QSA_EARLY_KV:
                _LOGGED_QSA_EARLY_KV = True
                logger.info("[hb-normal-exact] QSA early fp8_kv_store before alt_stream sync active")
            kv_pool.set_kv_buffer(
                self.attn,
                forward_batch.out_cache_loc,
                k.view(-1, self.attn.tp_k_head_num, self.attn.qk_head_dim),
                v.view(-1, self.attn.tp_v_head_num, self.attn.v_head_dim),
            )
            save_kv_cache = False

        if overlap_indexer:
            ready = pending[qsa_stream] if pending is not None else None
            if ready is not None:
                current_stream.wait_event(ready)
            elif not zero_kernel_lookup:
                current_stream.wait_stream(qsa_stream)
            elif torch.cuda.is_current_stream_capturing():
                # zero_kernel_lookup did not fork qsa_stream itself; only join
                # qsa_stream if an earlier op (e.g. attn_hyper_connection._side_gate)
                # actually enlisted qsa_stream into this capture. Joining an
                # uncaptured stream inside a CUDA 13 WHILE child graph creates an
                # orphan external event wait node that crashes cuGraphInstantiate.
                with torch.cuda.stream(qsa_stream):
                    qsa_capturing = torch.cuda.is_current_stream_capturing()
                if qsa_capturing:
                    current_stream.wait_stream(qsa_stream)
            else:
                current_stream.wait_stream(qsa_stream)
            # Allocated on qsa_stream (unless 0-kernel lookup), consumed by attention on main.
            if not zero_kernel_lookup:
                topk_indices.record_stream(current_stream)
            attention_kwargs["topk_indices"] = topk_indices
        elif self.is_qsa:
            attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                hidden_states, positions, forward_batch
            )

        compact_anchor = getattr(forward_batch, "_hb_compact_anchor", None)
        if compact_anchor is not None and q.shape[0] == getattr(
            forward_batch, "_hb_compact_orig_n", -1
        ):
            # Ensure all N=bs*W rows are committed to the draft KV cache BEFORE
            # pruning compute to the bs accepted anchor rows (100% exact KV state).
            if save_kv_cache and not forward_batch.forward_mode.is_idle():
                pool_now = get_token_to_kv_pool()
                if pool_now is not None and forward_batch.out_cache_loc is not None:
                    pool_now.set_kv_buffer(
                        self.attn,
                        forward_batch.out_cache_loc,
                        k.view(-1, self.attn.tp_k_head_num, self.attn.qk_head_dim),
                        v.view(-1, self.attn.tp_v_head_num, self.attn.v_head_dim),
                    )
                    save_kv_cache = False
            q = q.index_select(0, compact_anchor)
            k = k.index_select(0, compact_anchor)
            v = v.index_select(0, compact_anchor)
            if gate is not None:
                gate = gate.index_select(0, compact_anchor)

        attn_output = self.attn(
            q, k, v, forward_batch, save_kv_cache=save_kv_cache, **attention_kwargs
        )
        o_base = getattr(self.o_proj, "base", self.o_proj)
        o_has_lora = getattr(self.o_proj, "_has_loop_lora", False)
        o_rht_signs = getattr(o_base, "_rht_signs_256", None)
        if (
            gate is not None
            and o_rht_signs is not None
            and attn_output.is_cuda
            and getattr(o_base, "tp_size", 1) == 1
            and not getattr(o_base, "use_decode_attn_tp", False)
            and hasattr(o_base.quant_method, "apply_pre_rotated")
        ):
            from sglang.srt.layers.quantization.rht_4bit_gemv import (
                fused_sigmoid_mul_rht256,
            )

            if o_has_lora:
                # Single-launch dual-output: `x_rot` gets RHT-256(sigmoid(gate)*attn)
                # while `attn_output` gets unrotated `sigmoid(gate)*attn` for LoRA A.
                x_rot = fused_sigmoid_mul_rht256(
                    attn_output,
                    gate,
                    o_rht_signs,
                    inplace=False,
                    gated_out=attn_output,
                )
                out = o_base.quant_method.apply_pre_rotated(
                    o_base, x_rot, o_base.bias
                )
                return self.o_proj.apply_lora_inplace_(attn_output, out)
            attn_output = fused_sigmoid_mul_rht256(
                attn_output, gate, o_rht_signs, inplace=True
            )
            if return_deferred_scale and hasattr(
                o_base.quant_method, "apply_pre_rotated_deferred_scale"
            ):
                return o_base.quant_method.apply_pre_rotated_deferred_scale(
                    o_base, attn_output, o_base.bias
                )
            return o_base.quant_method.apply_pre_rotated(
                o_base, attn_output, o_base.bias
            )
        if (
            _HB_1K_DRAFT_MISC_FUSED
            and gate is not None
            and o_rht_signs is None
            and not o_has_lora
            and attn_output.is_cuda
            and getattr(o_base, "tp_size", 1) == 1
            and not getattr(o_base, "use_decode_attn_tp", False)
            and hasattr(o_base.quant_method, "apply_sigmoid_gated")
        ):
            fused_out = o_base.quant_method.apply_sigmoid_gated(
                o_base, attn_output, gate, o_base.bias
            )
            if fused_out is not None:
                return fused_out
        if gate is not None:
            if attn_output.is_cuda:
                # The strided 3D gate view feeds the kernel directly, so the
                # gate reshape copy disappears along with the sigmoid + mul.
                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
            else:
                gate = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
                attn_output = attn_output * torch.sigmoid(gate)
        output, _ = self.o_proj(attn_output)
        return output

    def _attn_gate_stream(
        self,
        hidden_states,
        forward_batch: ForwardBatch,
    ) -> Optional[torch.cuda.Stream]:
        """Side stream for the full-attention combine gate, joined by `overlap_indexer`."""
        if not envs.SGLANG_HC_SIDE_GATE_ALL.get():
            return None
        if forward_batch.forward_mode.is_idle():
            return None
        if not (self.is_qsa and self.alt_stream is not None and get_is_capture_mode()):
            return None
        if isinstance(hidden_states, _PendingHCCombine):
            num_tokens = hidden_states.block_output.shape[0]
        else:
            num_tokens = hidden_states.shape[0]
        if not (0 < num_tokens <= _HC_MIX2_MAX_ROWS and num_tokens < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD):
            return None
        if _QSA_HIGH_PRIO_ALT:
            t = hidden_states.block_output if isinstance(hidden_states, _PendingHCCombine) else hidden_states
            if t.is_cuda:
                return _get_qsa_hi_stream(t.device)
        return self.alt_stream

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
        **kwargs: Any,
    ):
        hidden_states, residual = self._prepare_qwen4_exp_attn(
            hidden_states,
            residual,
            forward_batch,
            ple_batch=kwargs.get("ple_batch"),
            gate_stream=self._attn_gate_stream(hidden_states, forward_batch),
        )
        if not self._is_nextn:
            asc_mgr = get_asc_think_manager()
            if asc_mgr is not None:
                asc_mgr.maybe_steer_or_calib(self.layer_id, hidden_states, forward_batch)

        if not forward_batch.forward_mode.is_idle():
            defer_out = (
                get_parallel().attn_tp_size == 1
                and not get_is_capture_mode()
                and not torch.cuda.is_current_stream_capturing()
                and getattr(forward_batch, "_hb_compact_anchor", None) is None
                and hidden_states.shape[0] >= max(HC_PREFILL_MIN_M, _HC_MIX2_MAX_ROWS + 1)
            )
            hidden_states = self.self_attention(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                return_deferred_scale=defer_out,
            )
            compact_anchor = getattr(forward_batch, "_hb_compact_anchor", None)
            if compact_anchor is not None:
                orig_n = getattr(forward_batch, "_hb_compact_orig_n", -1)
                if isinstance(residual, tuple):
                    residual = tuple(
                        r.index_select(0, compact_anchor)
                        if isinstance(r, torch.Tensor) and r.shape[0] == orig_n
                        else r
                        for r in residual
                    )
                elif isinstance(residual, torch.Tensor) and residual.shape[0] == orig_n:
                    residual = residual.index_select(0, compact_anchor)

        hidden_states, residual = self._prepare_qwen4_exp_mlp(
            hidden_states, residual, forward_batch
        )
        hidden_states = self._run_qwen4_exp_mlp(hidden_states, forward_batch)
        return self._postprocess_qwen4_exp_layer(hidden_states, residual, forward_batch)


ALL_DECODER_LAYER_TYPES = {
    "attention": Qwen4ExpAttentionDecoderLayer,
    "full_attention": Qwen4ExpAttentionDecoderLayer,
    "linear_attention": Qwen4ExpLinearDecoderLayer,
}


class Qwen4ExpModel(Qwen3_5ForCausalLM):
    decoder_layer_types = ALL_DECODER_LAYER_TYPES

    def _build_embed_tokens(self, config: Qwen4ExpTextConfig) -> nn.Module:
        return VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            org_num_embeddings=config.vocab_size,
            use_attn_tp_group=is_dp_attention_enabled(),
        )

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        is_nextn: bool = False,
    ) -> None:
        if _VT_TAU > 0:
            from sglang.srt.layers.moe.utils import get_moe_runner_backend

            if (
                get_parallel().tp_size != 1
                or get_parallel().pp_size != 1
                or get_parallel().attn_dp_size != 1
                or not get_moe_a2a_backend().is_none()
                or not get_moe_runner_backend().is_flashinfer_cutlass()
                or quant_config is None
                or quant_config.get_name() not in ("modelopt_fp4", "modelopt_mixed")
            ):
                raise ValueError("VT requires single-GPU Qwen4-Exp NVFP4 FlashInfer CUTLASS")
        super().__init__(config, quant_config, prefix, is_nextn)
        if _VT_TAU > 0:
            from sglang.srt.speculative.vt_kernels import length_buffer

            # Allocate before capture: an initialization fill inside the target
            # graph would otherwise reset the runtime cap on every replay.
            self._vt_lengths = length_buffer(self.embed_tokens.weight.device)
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.has_ple = bool(config.ple_layer_ids)
        self.ple_ngram_size = int(config.ngram_size) if self.has_ple else None
        self.ple_ngram_eos_token_id = (
            int(config.eos_token_id) if self.ple_ngram_size is not None else None
        )
        if hasattr(self, "norm"):
            delattr(self, "norm")
        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            params_dtype=torch.bfloat16,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            hc_per_branch_norm=True,
        )
        mixer_prefix = (
            f"{prefix}.hyper_connection_mixer"
            if prefix
            else "hyper_connection_mixer"
        )
        self.hyper_connection_mixer = GatedResidual(
            hc_config,
            use_combine=False,
            quant_config=qwen4_exp_dense_fp8_quant_config(
                quant_config,
                f"{mixer_prefix}.input_mix_weight_down",
                "hyper_connection",
            ),
            prefix=mixer_prefix,
        )
        # PLE side-stream: the PLE layer that may run its token-only work on its own
        # prefetch stream (a 1-tuple so nn.Module does not register it twice).
        self._rnd_ple_side = (self._rnd_find_ple_side_layer(),)
        self._loop_runtime = None
        if is_nextn:
            for _m in self.modules():
                _m._hb_is_draft = True
        else:
            self._rnd_ple_side_log()

    def init_looped_adapters(self):
        from sglang.srt.models.qwen4_exp_looped import (
            attach_looped_adapters_to_qwen4_model,
        )

        return attach_looped_adapters_to_qwen4_model(self)

    def _rnd_ple_side_status(self):
        """(layer, index, reason): the single PLE layer right after start_layer
        on a plain layout, or (None, None, why not).

        Its prefetch is started before start_layer, i.e. at the top of the
        forward, so moving the fork there keeps every other layer unchanged."""
        if not self.has_ple:
            return None, None, "the model has no PLE layer"
        found = [
            (index, self.layers[index].ple)
            for index in range(self.start_layer, self.end_layer)
            if getattr(self.layers[index], "ple", None) is not None
        ]
        if len(found) != 1:
            return None, None, f"{len(found)} PLE layers on this rank, needs 1"
        index, ple = found[0]
        embedding = ple.ple_embedding
        if index != self.start_layer + 1:
            return None, index, f"PLE layer {index} is not start_layer + 1"
        if ple._prefetch_stream is None:
            return None, index, "no PLE prefetch stream (ple_offload_embedding off)"
        if embedding.gather_dp_tokens:
            return None, index, "the PLE table gathers DP tokens"
        tp_size = getattr(embedding.ngram_embedding, "tp_size", 1)
        if tp_size != 1:
            return None, index, f"the PLE table is split over tp_size={tp_size}"
        return ple, index, ""

    def _rnd_find_ple_side_layer(self) -> Optional["Qwen4ExpPLELayer"]:
        return self._rnd_ple_side_status()[0]

    def _rnd_ple_side_log(self) -> None:
        """One startup line when SGLANG_RND_PLE_SIDE=1 (and for the test switch);
        nothing otherwise."""
        if _RND_PLE_SWITCH:
            ple, index, reason = self._rnd_ple_side_status()
            if not (_RND_PLE_A or _RND_PLE_B):
                logger.info(
                    "PLE side stream: off (SGLANG_RND_PLE_SIDE_PARTS=%r names no part)",
                    _RND_PLE_PARTS,
                )
            elif ple is not None:
                logger.info(
                    "PLE side stream: on (parts=%s, layer=%d)", _RND_PLE_PARTS, index
                )
            else:
                if _RND_PLE_B:
                    reason += "; only the full-row verify shortcuts (b) apply"
                logger.info("PLE side stream: off (%s)", reason)
        if _RND_PLE_TEST is not None:
            ple, index, reason = self._rnd_ple_side_status()
            logger.info(
                "PLE test switch: on (A/B of every verify forward, side layer=%s)",
                index if ple is not None else f"none: {reason}",
            )

    def _rnd_ple_side_for(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional["Qwen4ExpPLELayer"]:
        """PLE (A) for this forward: decode/verify-sized, non-empty batches."""
        if not _RND_PLE_A:
            return None
        ple = self._rnd_ple_side[0]
        if ple is None:
            return None
        mode = _get_ple_forward_mode(forward_batch)
        if not (mode.is_decode() or mode.is_target_verify()):
            return None
        physical_tokens = input_ids.numel()
        if not 0 < physical_tokens < _QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD:
            return None
        if _get_processed_token_count(forward_batch, physical_tokens) == 0:
            return None
        return ple

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._loop_runtime is not None:
            return self._loop_runtime.run_forward(
                self,
                input_ids,
                positions,
                forward_batch,
                inputs_embeds=inputs_embeds,
            )
        from sglang.srt.model_executor.forward_context import forward_batch_context

        with forward_batch_context(forward_batch):
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_tokens(input_ids)

            ple_side = self._rnd_ple_side_for(input_ids, forward_batch)
            if ple_side is not None:
                ple_batch = ple_side.rnd_start_side(
                    input_ids,
                    forward_batch,
                    ngram_size=self.ple_ngram_size,
                    ngram_eos_token_id=self.ple_ngram_eos_token_id,
                )
            else:
                ple_batch = (
                    _prepare_ple_batch(
                        input_ids,
                        forward_batch,
                        ngram_size=self.ple_ngram_size,
                        ngram_eos_token_id=self.ple_ngram_eos_token_id,
                    )
                    if self.has_ple
                    else None
                )
            residual = None
            aux_hidden_states = []
            try:
                for i in range(self.start_layer, self.end_layer):
                    layer = self.layers[i]
                    if i + 1 < self.end_layer:
                        next_ple = getattr(self.layers[i + 1], "ple", None)
                        if next_ple is not None and next_ple is not ple_side:
                            next_ple.start_prefetch(ple_batch, forward_batch)
                    if _RND_PLE_TEST is not None and getattr(layer, "ple", None) is not None:
                        _RND_PLE_TEST.pin(hidden_states, residual)
                    with get_global_expert_distribution_recorder().with_current_layer(i):
                        hidden_states, residual = layer(
                            positions=positions,
                            hidden_states=hidden_states,
                            residual=residual,
                            forward_batch=forward_batch,
                            ple_batch=ple_batch,
                            captured_last_layer_outputs=(
                                aux_hidden_states
                                if getattr(layer, "_is_layer_to_capture", False)
                                else None
                            ),
                        )
                    if _RND_PLE_TEST is not None and getattr(layer, "ple", None) is not None:
                        _RND_PLE_TEST.keep("h1", hidden_states, residual)
            except BaseException:
                for _lyr in self.layers[self.start_layer : self.end_layer]:
                    _ple = getattr(_lyr, "ple", None)
                    if _ple is not None:
                        _ple._prefetch_state = None
                        _ple._rnd_side_state = None
                raise

            if ple_side is not None and ple_side._rnd_side_state is not None:
                raise RuntimeError("PLE side stream was forked but never joined")
            _commit_ple_batch(ple_batch, forward_batch)

            if (
                _HB_1K_DRAFT_MISC_FUSED
                and isinstance(hidden_states, _PendingHCCombine)
                and isinstance(self.hyper_connection_mixer, GatedResidual)
            ):
                hidden_states, hc_hidden_states = (
                    hidden_states.hc.combine_then_final_mix(
                        hidden_states.block_output,
                        hidden_states.residuals,
                        self.hyper_connection_mixer,
                        hidden_states.shared_output,
                        hidden_states.shared_gate,
                    )
                )
            else:
                if isinstance(hidden_states, _PendingHCCombine):
                    # Safety net: the last executed layer has nothing to fuse into
                    # (and `hc_hidden_states` below is read bitwise by the MTP head).
                    hidden_states = hidden_states.materialize()

                hc_hidden_states = hidden_states
                hidden_states, _ = self.hyper_connection_mixer.mix(hidden_states)
            asc_mgr = get_asc_think_manager()
            if asc_mgr is not None:
                asc_mgr.maybe_steer_or_calib("final", hidden_states, forward_batch)
            if not forward_batch.forward_mode.is_idle():
                return hidden_states, hc_hidden_states

            if len(aux_hidden_states) == 0:
                return hidden_states
            return hidden_states, aux_hidden_states


class Qwen4ExpVLModel(Qwen4ExpModel):
    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix)
        self.last_hc_hidden_states = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        pp_proxy_tensors: Optional[Any] = None,
        input_deepstack_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.last_hc_hidden_states = None
        # mm routine passes input_ids=None; PLE needs the real ids.
        if input_ids is None:
            input_ids = forward_batch.input_ids
        model_output = super().forward(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            inputs_embeds=input_embeds,
        )
        if isinstance(model_output, tuple):
            hidden_states, self.last_hc_hidden_states = model_output
            return hidden_states
        return model_output


class Qwen4ExpForConditionalGeneration(Qwen3VLForConditionalGeneration):
    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping
    hf_to_sglang_mapper = None

    @classmethod
    def mtp_draft_prefetch_filter(cls):
        from sglang.srt.models.qwen4_exp_mtp import mtp_draft_prefetch_filter

        return mtp_draft_prefetch_filter()

    def __init__(
        self,
        config: Qwen4ExpConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        language_model_cls=Qwen4ExpVLModel,
    ) -> None:
        super().__init__(config, quant_config, prefix, language_model_cls)
        rope_config = getattr(self.config, "rope_parameters", None) or getattr(
            self.config, "rope_scaling", {}
        )
        self.is_mrope_enabled = (
            "mrope_section" in rope_config and not self.language_model_only
        )
        self.deepstack_visual_indexes = (
            self.visual.deepstack_visual_indexes if self.visual is not None else []
        )

    def init_looped_adapters(self):
        return self.model.init_looped_adapters()

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        from sglang.srt.layers.moe import oea_prologue

        forward_batch = kwargs.get("forward_batch", args[2] if len(args) > 2 else None)
        # OEA: target-verify MoE calls of this forward may pass the k0/min_rows cell (oea_prologue).
        with forward_batch_context(forward_batch), oea_prologue.target_forward_context(
            forward_batch
        ):
            if _RND_PLE_TEST is not None:
                return _RND_PLE_TEST.run(
                    lambda: self._rnd_forward_once(*args, **kwargs), forward_batch
                )
            output = super().forward(*args, **kwargs)
        hc_hidden_states = self.model.last_hc_hidden_states
        self.model.last_hc_hidden_states = None
        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):
            output.hidden_states = hc_hidden_states
        return output

    def _rnd_forward_once(self, *args, **kwargs):
        # PLE verification test switch: the body of forward above, once.
        output = super().forward(*args, **kwargs)
        hc_hidden_states = self.model.last_hc_hidden_states
        self.model.last_hc_hidden_states = None
        if hc_hidden_states is not None and isinstance(output, LogitsProcessorOutput):
            output.hidden_states = hc_hidden_states
        return output

    def _load_qwen4_exp_ple_buffer(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        buffers: dict,
        loaded_buffers: Set[str],
    ) -> bool:
        if ".ple.ple_embedding." not in name:
            return False
        buffer_name = name.rsplit(".", 1)[-1]
        if buffer_name.startswith("hashstats_"):
            return True
        if buffer_name == "token_lookup":
            return True
        if buffer_name not in {
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
            "weight_scale",
        }:
            return False
        buffer = buffers.get(name)
        if buffer is None:
            return False
        if buffer.shape != loaded_weight.shape:
            raise ValueError(
                f"Shape mismatch for {name}: expected {tuple(buffer.shape)}, "
                f"got {tuple(loaded_weight.shape)}"
            )
        buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
        loaded_buffers.add(name)
        return True

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        ple_copy_threads = envs.SGLANG_PLE_COPY_THREADS.get()
        with ExitStack() as load_context:
            return self._load_weights(weights, ple_copy_threads, load_context)

    @staticmethod
    def _stacked_weight_mapping():
        return [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
            # qwen4 checkpoints are qwen3.5 format (head-first in_proj). These merge head-first
            # into the fused in_proj_qkvz/in_proj_ba, which is correct because the linear-attn
            # layer uses Qwen3_5GatedDeltaNet (head-first forward), not qwen3-next's group-first.
            ("in_proj_qkvz.", "in_proj_qkv.", (0, 1, 2)),
            ("in_proj_qkvz.", "in_proj_z.", 3),
            ("in_proj_ba.", "in_proj_b.", 0),
            ("in_proj_ba.", "in_proj_a.", 1),
        ]

    def _expert_weight_mappings(self):
        num_experts = getattr(self.config, "num_experts", None)
        expert_params_mapping = (
            FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=num_experts,
            )
            if num_experts is not None
            else []
        )
        fused_expert_params_mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]
        ignore_suffixes = (
            ".bias",
            "_bias",
            ".k_scale",
            "_k_scale",
            ".v_scale",
            "_v_scale",
            ".weight_scale_inv",
            "_weight_scale_inv",
            ".input_scale_inv",
            "_input_scale_inv",
            "_weight_scale",
            "_input_scale",
        )
        return expert_params_mapping, fused_expert_params_mapping, ignore_suffixes

    @staticmethod
    def _normalize_load_weight_name(name):
        if "language_model" in name:
            name = name.replace("model.language_model.", "model.")
        if ".self_attn." in name:
            name = name.replace(".self_attn", "")
        if name.endswith(".k_proj.k_scale"):
            return name.replace(".k_proj.k_scale", ".attn.k_scale")
        if name.endswith(".v_proj.v_scale"):
            return name.replace(".v_proj.v_scale", ".attn.v_scale")
        return name

    @staticmethod
    def _is_fused_expert_checkpoint_weight(name):
        return "experts.gate_up_proj" in name or "experts.down_proj" in name

    def _bulk_expert_weight_router(self, params):
        """Resolve pre-tensor expert routing, including fused checkpoint matches."""
        expert_mapping, fused_mapping, ignore_suffixes = self._expert_weight_mappings()
        # The index preserves mapping order, even for ambiguous names. Use it
        # for planning regardless of how the normal loader searches the list.
        index = _ExpertMapIndex(expert_mapping)
        stacked = self._stacked_weight_mapping()

        def route(name):
            if (
                "experts." not in name
                or "rotary_emb.inv_freq" in name
                or "mtp" in name
                or "visual" in name
                or self.config.encoder_only
            ):
                return None
            name = self._normalize_load_weight_name(name)
            layer_id = get_layer_id(name)
            if layer_id is not None and not self.start_layer <= layer_id < self.end_layer:
                return None
            # The earlier stacked loop cannot claim ordinary mlp.experts keys.
            if "mlp.experts" not in name and any(
                source in name and name.replace(source, target) in params
                for target, source, _ in stacked
            ):
                return None
            fused = self._is_fused_expert_checkpoint_weight(name)
            mappings = fused_mapping if fused else index.candidates(name)
            for target, source, expert_id, shard_id in mappings:
                if source not in name:
                    continue
                mapped = name.replace(source, target)
                if not fused and mapped.endswith(ignore_suffixes) and mapped not in params:
                    continue
                return mapped, expert_id, shard_id, fused
            return None

        return route

    def ple_early_requests(self):
        requests = [
            mod.ngram_embedding._ple_early
            for mod in self.modules()
            if isinstance(mod, Qwen4ExpNGramEmbedding)
            and isinstance(mod.ngram_embedding, Qwen4ExpPinnedHostEmbedding)
        ]
        return requests if requests and all(req is not None for req in requests) else None

    def wait_for_ple_host_weights(self) -> None:
        """Join any in-flight pinned host PLE memfd registration before CUDA graph capture."""
        for mod in self.modules():
            if isinstance(mod, Qwen4ExpNGramEmbedding) and isinstance(
                mod.ngram_embedding, Qwen4ExpPinnedHostEmbedding
            ):
                mod.ngram_embedding._wait_for_host_weight()

    def make_deferred_ple_copier(self):
        # Snapshot PLE modules on the model's load thread.
        from sglang.srt.model_loader import ple_defer

        ple_modules = {
            name: mod
            for name, mod in self.named_modules()
            if isinstance(mod, Qwen4ExpNGramEmbedding)
        }
        if not ple_modules or any(
            not isinstance(mod.ngram_embedding, Qwen4ExpPinnedHostEmbedding)
            for mod in ple_modules.values()
        ):
            return None
        text_config = getattr(self.config, "text_config", self.config)
        num_sync_shards = int(
            getattr(
                text_config,
                "split_ngram_parts",
                getattr(self.config, "split_ngram_parts", 512),
            )
        )
        copy = ple_defer.make_row_copier(
            ple_modules,
            num_sync_shards,
            normalize=self._normalize_load_weight_name,
            copy_threads=envs.SGLANG_PLE_COPY_THREADS.get(),
        )

        def tables():
            return [
                mod.ngram_embedding._wait_for_host_weight().data
                for mod in ple_modules.values()
            ]

        return copy, tables

    def _load_weights(self, weights, ple_copy_threads, load_context):
        stacked_params_mapping = self._stacked_weight_mapping()
        num_experts = getattr(self.config, "num_experts", None)
        expert_params_mapping, fused_expert_params_mapping, ignore_suffixes = (
            self._expert_weight_mappings()
        )
        expert_map_index = (
            _ExpertMapIndex(expert_params_mapping)
            if envs.SGLANG_EXPERT_MAP_INDEX.get()
            else None
        )

        def load_fused_expert_weights(
            name: str,
            params_dict: dict,
            loaded_weight: torch.Tensor,
            shard_id: str,
            num_experts: int,
        ) -> bool:
            if name not in params_dict:
                return False
            param = params_dict[name]
            weight_loader = param.weight_loader
            for expert_id in range(num_experts):
                weight_loader(
                    param,
                    loaded_weight[expert_id],
                    name,
                    shard_id,
                    expert_id,
                )
            return True

        ple_copy_pool = None

        def copy_ple_rows_to_tp_embedding(
            emb, loaded_weight: torch.Tensor, row_start: int, row_end: int
        ) -> None:
            nonlocal ple_copy_pool
            tp_start = emb.shard_indices.org_vocab_start_index
            tp_end = emb.shard_indices.org_vocab_end_index
            ov_start = max(row_start, tp_start)
            ov_end = min(row_end, tp_end)
            if ov_start < ov_end:
                local_start = ov_start - tp_start
                src_start = ov_start - row_start
                n_rows = ov_end - ov_start
                weight = (
                    emb._wait_for_host_weight()
                    if isinstance(emb, Qwen4ExpPinnedHostEmbedding)
                    else emb.weight
                )
                if getattr(emb, "_is_ple_q4", False):
                    from sglang.srt.models.ple_q4 import pack_ple_fp8_to_q4

                    pack_ple_fp8_to_q4(
                        loaded_weight[src_start : src_start + n_rows],
                        dst_q4=weight.data[local_start : local_start + n_rows],
                    )
                    return
                if (
                    ple_copy_threads >= 2
                    and weight.device.type == "cpu"
                    and loaded_weight.device == weight.device
                    and loaded_weight.dtype == weight.dtype
                ):
                    if ple_copy_pool is None:
                        ple_copy_pool = load_context.enter_context(
                            ThreadPoolExecutor(max_workers=ple_copy_threads)
                        )
                    _copy_ple_rows_threaded(
                        weight.data[local_start : local_start + n_rows],
                        loaded_weight[src_start : src_start + n_rows],
                        ple_copy_pool,
                        ple_copy_threads,
                    )
                    return
                weight.data[local_start : local_start + n_rows].copy_(
                    loaded_weight[src_start : src_start + n_rows].to(
                        device=weight.device, dtype=weight.dtype
                    )
                )

        def load_qwen4_exp_ple_shard(name: str, loaded_weight: torch.Tensor) -> bool:
            if ".ngram_embedding.shard_" not in name:
                return False
            match = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", name)
            if not match:
                return False
            shard_idx = int(match.group(1))
            mod_prefix = name[: name.index(".ngram_embedding.shard_")]
            ple_mod = ple_modules.get(mod_prefix)
            if ple_mod is None:
                return False
            emb = ple_mod.ngram_embedding
            if (
                not getattr(emb, "_is_ple_q4", False)
                and loaded_weight.dtype == torch.float8_e4m3fn
                and emb.weight.dtype != torch.float8_e4m3fn
            ):
                if isinstance(emb, Qwen4ExpPinnedHostEmbedding):
                    # offload gathers from pinned host memory; a swapped-in
                    # pageable tensor would fault in the Triton kernel.
                    raise ValueError(
                        "fp8 PLE auto-switch is unsupported with "
                        "ple_offload_embedding; set "
                        'text_config.ple_embedding_dtype="float8_e4m3fn" instead'
                    )
                logger.info(
                    "PLE embedding switched to fp8 storage: %s (%s)",
                    mod_prefix,
                    tuple(emb.weight.data.shape),
                )
                old_weight_data = emb.weight.data
                # StartupWeightLoadManager enforces tensor identity/dtype; this
                # swap breaks that contract if the model is ever enrolled.
                emb.weight = torch.nn.Parameter(
                    torch.empty_like(old_weight_data, dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                del old_weight_data
                # params_dict was snapshotted before the loop; drop the stale
                # entry or it pins the old bf16 storage until load end.
                params_dict.pop(f"{mod_prefix}.ngram_embedding.weight", None)
                torch.cuda.empty_cache()
            if (
                emb.weight.dtype == torch.float8_e4m3fn
                and loaded_weight.dtype != torch.float8_e4m3fn
            ):
                if not getattr(load_qwen4_exp_ple_shard, "_warned_downcast", False):
                    load_qwen4_exp_ple_shard._warned_downcast = True
                    logger.warning(
                        "PLE checkpoint shards are %s but the embedding storage "
                        "is fp8 (ple_embedding_dtype / fp8 quant config); "
                        "downcasting is lossy",
                        loaded_weight.dtype,
                    )
            shard_size = (
                emb.org_vocab_size + ple_num_sync_shards - 1
            ) // ple_num_sync_shards
            shard_start = shard_idx * shard_size
            actual_rows = loaded_weight.shape[0]
            shard_end = shard_start + actual_rows
            copy_ple_rows_to_tp_embedding(emb, loaded_weight, shard_start, shard_end)
            loaded_shard_params.add(f"{mod_prefix}.ngram_embedding.weight")
            return True

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        buffers = dict(self.named_buffers())

        ple_modules = {
            mod_name: mod
            for mod_name, mod in self.named_modules()
            if isinstance(mod, Qwen4ExpNGramEmbedding)
        }
        text_config = getattr(self.config, "text_config", self.config)
        ple_num_sync_shards = int(
            getattr(
                text_config,
                "split_ngram_parts",
                getattr(self.config, "split_ngram_parts", 512),
            )
        )
        loaded_params: Set[str] = set()
        loaded_buffers: Set[str] = set()
        loaded_shard_params: Set[str] = set()
        skipped_visual_count = 0

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if "mtp" in name:
                continue
            if "visual" in name and self.language_model_only:
                skipped_visual_count += 1
                continue
            name = self._normalize_load_weight_name(name)

            if self._load_qwen4_exp_ple_buffer(
                name, loaded_weight, buffers, loaded_buffers
            ):
                continue
            if load_qwen4_exp_ple_shard(name, loaded_weight):
                continue
            if ".ple.ple_embedding.ngram_embedding." in name and name.endswith(
                ".weight"
            ):
                raise ValueError(
                    f"unsupported PLE weight layout (expected shard_N shards): {name}"
                )

            if (
                self.config.tie_word_embeddings
                and self.pp_group.is_last_rank
                and "model.embed_tokens.weight" in name
                and "lm_head.weight" in params_dict
            ):
                lm_head_param = params_dict["lm_head.weight"]
                weight_loader = getattr(
                    lm_head_param, "weight_loader", default_weight_loader
                )
                weight_loader(lm_head_param, loaded_weight)

            layer_id = get_layer_id(name)
            if layer_id is not None and (
                layer_id < self.start_layer or layer_id >= self.end_layer
            ):
                continue

            is_fused_expert = self._is_fused_expert_checkpoint_weight(name)

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if "visual" in name or "mlp.experts" in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                if (
                    mapped_name.endswith(ignore_suffixes)
                    and mapped_name not in params_dict
                ):
                    continue
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                param.weight_loader(param, loaded_weight, shard_id)
                name = mapped_name
                break
            else:
                is_expert_weight = False
                if is_fused_expert:
                    current_expert_params_mapping = fused_expert_params_mapping
                elif expert_map_index is not None:
                    current_expert_params_mapping = expert_map_index.candidates(name)
                else:
                    current_expert_params_mapping = expert_params_mapping
                for mapping in current_expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    if "visual" in name or self.config.encoder_only:
                        continue
                    is_expert_weight = True
                    mapped_name = name.replace(weight_name, param_name)
                    if is_fused_expert:
                        if "experts.gate_up_proj" in name:
                            gate_weight, up_weight = loaded_weight.chunk(2, dim=-2)
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                gate_weight,
                                "w1",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                up_weight,
                                "w3",
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                        else:
                            if not load_fused_expert_weights(
                                mapped_name,
                                params_dict,
                                loaded_weight,
                                shard_id,
                                num_experts,
                            ):
                                raise KeyError(f"Parameter {mapped_name} not found")
                    else:
                        if (
                            mapped_name.endswith(ignore_suffixes)
                            and mapped_name not in params_dict
                        ):
                            continue
                        param = params_dict[mapped_name]
                        weight_loader = param.weight_loader
                        weight_loader(
                            param,
                            loaded_weight,
                            mapped_name,
                            shard_id=shard_id,
                            expert_id=expert_id,
                        )
                    name = mapped_name
                    break
                else:
                    if is_expert_weight:
                        continue
                    if "visual" in name:
                        name = name.replace("attn.qkv.", "attn.qkv_proj.")
                        name = name.replace("model.visual.", "visual.")
                    if name.endswith(ignore_suffixes) and name not in params_dict:
                        continue
                    if name.endswith("_scale") and name not in params_dict:
                        assert (
                            abs(loaded_weight.item() - 1.0) < 1e-6
                        ), f"Expected 1.0, got {loaded_weight.item()} in skipped {name}"
                        continue
                    if name in params_dict:
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(
                            "Parameter %s not found while loading Qwen4-Exp VL weights",
                            name,
                        )
                        continue
            loaded_params.add(name)

        loaded_params.update(loaded_buffers)
        loaded_params.update(loaded_shard_params)

        if skipped_visual_count > 0:
            logger.info(
                f"[language_model_only] Qwen4 load_weights: skipped "
                f"{skipped_visual_count} visual weights"
            )

        for module in self.modules():
            if isinstance(module, Qwen3_5GatedDeltaNet):
                module.finalize_fused_in_proj()

        return loaded_params

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        text_config = getattr(config, "text_config", config)
        if getattr(text_config, "num_experts", None) is None:
            return None
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.num_experts,
            num_groups=None,
        )


EntryClass = [Qwen4ExpForConditionalGeneration]
