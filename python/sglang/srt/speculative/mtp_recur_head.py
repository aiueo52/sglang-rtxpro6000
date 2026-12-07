# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Load-time, draft-only recurrent MTP head and strict DECODE dispatch."""

import copy
import logging
import os

import torch
from torch import nn

logger = logging.getLogger(__name__)
_HB_1K_DRAFT_HEAD_FUSED = os.environ.get("HB_1K_DRAFT_HEAD_FUSED", "0") == "1"


def is_recur_head_mode(mode) -> bool:
    # ForwardMode.is_decode is equality with DECODE, not decode-or-idle.
    return mode.is_decode()


def validate_recur_token_map(token_map, *, vocab_size, first_head_rows, min_rows=1):
    """Return CPU int64 real-token IDs without silently converting bad IDs."""
    if isinstance(token_map, (list, tuple)):
        if not all(type(token) is int for token in token_map):
            raise ValueError("recurrent token map must contain integer IDs, not bools/floats")
        token_map = torch.tensor(token_map, dtype=torch.int64, device="cpu")
    if (
        not isinstance(token_map, torch.Tensor)
        or token_map.layout != torch.strided
        or token_map.device.type != "cpu"
        or token_map.dtype not in (torch.int32, torch.int64)
        or token_map.dim() != 1
    ):
        raise ValueError("recurrent token map must be a 1-D CPU int32/int64 tensor or integer list")
    if not 1 <= min_rows <= token_map.numel() < first_head_rows <= vocab_size:
        raise ValueError("recurrent token map must be smaller than the first head and large enough for proposal support")
    if token_map.min().item() < 0 or token_map.max().item() >= vocab_size:
        raise ValueError("recurrent token map ID outside target vocabulary")
    if token_map.unique().numel() != token_map.numel():
        raise ValueError("recurrent token map IDs must be unique")
    return token_map.detach().to(dtype=torch.int64).contiguous().clone()


def load_recur_token_map(path, *, vocab_size, first_head_rows, min_rows=1):
    return validate_recur_token_map(
        torch.load(path, weights_only=True, map_location="cpu"),
        vocab_size=vocab_size,
        first_head_rows=first_head_rows,
        min_rows=min_rows,
    )


def slice_fp8_head_rows(weight, weight_scale, token_ids, *, vocab_size, hidden_size):
    """Slice the target's transposed per-row FP8 head, preserving encoded bytes."""
    token_ids = validate_recur_token_map(
        token_ids, vocab_size=vocab_size, first_head_rows=vocab_size,
    )
    if (
        weight.layout != torch.strided
        or weight.dtype != torch.float8_e4m3fn
        or tuple(weight.shape) != (hidden_size, vocab_size)
        or not isinstance(weight_scale, torch.Tensor)
        or weight_scale.layout != torch.strided
        or weight_scale.dtype != torch.float32
        or tuple(weight_scale.shape) not in ((vocab_size,), (vocab_size, 1))
        or weight_scale.device != weight.device
    ):
        raise ValueError("recurrent FP8 head requires target [hidden, vocab] FP8 weights and FP32 row scales")
    ids = token_ids.to(device=weight.device, dtype=torch.int64)
    # uint8 indexing also works on CPU builds lacking FP8 index kernels; no QDQ.
    rows = weight.t().view(torch.uint8)[ids].contiguous().view(weight.dtype)
    scales = weight_scale.reshape(-1)[ids].unsqueeze(1).contiguous()
    return rows.t(), scales


def build_fp8_recur_head(target_head, token_ids, *, vocab_size, hidden_size):
    method = getattr(target_head, "quant_method", None)
    if not callable(getattr(method, "apply", None)) or any(
        getattr(method, flag, False) for flag in ("use_marlin", "block_quant", "use_mxfp8")
    ):
        raise ValueError("recurrent head requires the target's per-row FP8 linear method")
    weight, scales = slice_fp8_head_rows(
        target_head.weight,
        getattr(target_head, "weight_scale", None),
        token_ids,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
    )
    head = nn.Module()
    head.weight = nn.Parameter(weight, requires_grad=False)
    head.weight_scale = nn.Parameter(scales, requires_grad=False)
    head.input_scale = None
    head.use_flashinfer_bmm = False
    head.quant_method = method
    return head


def build_nvfp4_recur_head(model_dir, token_ids, *, vocab_size, hidden_size, device):
    from safetensors import safe_open

    from sglang.srt.layers.quantization.nvfp4_dense import (
        CACHE_DIR,
        NVFP4DenseLinearMethod,
        build_or_load,
        find_shard,
    )

    cache_dir = os.environ.get("SGLANG_NVFP4_CACHE_DIR")
    if not cache_dir or os.path.realpath(cache_dir) != os.path.realpath(CACHE_DIR):
        raise ValueError("recurrent NVFP4 requires a private SGLANG_NVFP4_CACHE_DIR set before quantization imports")
    token_ids = validate_recur_token_map(
        token_ids, vocab_size=vocab_size, first_head_rows=vocab_size,
    )
    if hidden_size % 128:
        raise ValueError("recurrent NVFP4 requires hidden size divisible by 128")
    # Check the source even on a cache hit: never repack the target's FP8 rows.
    shard = find_shard(model_dir, "lm_head.weight")
    with safe_open(shard, framework="pt", device="cpu") as checkpoint:
        source = checkpoint.get_slice("lm_head.weight")
        if source.get_dtype() != "BF16" or tuple(source.get_shape()) != (vocab_size, hidden_size):
            raise ValueError("recurrent NVFP4 head requires a BF16 checkpoint lm_head")
    wq, bs, gscale = build_or_load(
        model_dir,
        "lm_head.weight",
        token_ids,
        device=device,
        label="MTP recurrent lm_head",
    )
    rows = token_ids.numel()
    if (
        wq.dtype != torch.uint8
        or tuple(wq.shape) != (rows, hidden_size // 2)
        or bs.dtype != torch.uint8
        or tuple(bs.shape) != (rows, hidden_size // 16)
        or bs.amax().item() > 126  # Nonnegative finite E4M3FN scale codes only.
        or gscale.dtype != torch.float32
        or tuple(gscale.shape) != (1,)
        or not torch.isfinite(gscale).all().item()
        or not (gscale > 0).all().item()
        or any(t.device != torch.device(device) or not t.is_contiguous() for t in (wq, bs, gscale))
    ):
        raise ValueError("invalid packed recurrent NVFP4 head")
    head = nn.Module()
    NVFP4DenseLinearMethod.attach(head, wq, bs, gscale)
    head.weight = wq
    head.weight_scale = None
    head.input_scale = None
    head.quant_method = NVFP4DenseLinearMethod("MTP recurrent lm_head")
    return head


class RecurrentHeadLogitsProcessor(nn.Module):
    """Keep the original processor/head for every non-DECODE forward.

    Mode, head pointers, and each processor's physical vocabulary width are
    fixed before capture. A differently sized graph buffer is declined without
    truncating recurrent logits or changing the draft-extend processor.
    """

    def __init__(self, base, recurrent_head):
        super().__init__()
        self.base = base
        self.recurrent_head = recurrent_head
        self.recurrent_processor = base
        if hasattr(base, "vocab_size"):
            self.recurrent_processor = copy.copy(base)
            ctxv = getattr(recurrent_head, "_rnd_ctx_vocab", None)
            if ctxv is not None:
                rows = ctxv.hot_token_id.numel()
            elif hasattr(recurrent_head, "nvfp4_wq"):
                rows = recurrent_head.nvfp4_wq.shape[0]
            elif recurrent_head.weight.dtype in (
                torch.float8_e4m3fn, torch.float8_e4m3fnuz,
                torch.float8_e5m2, torch.float8_e5m2fnuz,
            ):
                rows = recurrent_head.weight.shape[1]
            else:
                rows = recurrent_head.weight.shape[0]
            self.recurrent_processor.vocab_size = rows
        self._hb_fused_ready = False
        if _HB_1K_DRAFT_HEAD_FUSED:
            ctxv = getattr(recurrent_head, "_rnd_ctx_vocab", None)
            method = getattr(recurrent_head, "quant_method", None)
            prefix_method = getattr(method, "prefix_method", None)
            owner = getattr(ctxv, "owner", ctxv) if ctxv is not None else None
            default_bn = "32"
            from sglang.srt.speculative.sm120_draft_fast import (
                DRAFT_HEAD_RPC,
                SM120_DRAFT_HEAD,
                is_sm120_draft_fast_available,
            )

            if SM120_DRAFT_HEAD and is_sm120_draft_fast_available():
                default_bn = str(DRAFT_HEAD_RPC)
            block_n = int(os.environ.get("HB_1K_DRAFT_HEAD_BN", default_bn))
            if (
                ctxv is not None
                and owner is not None
                and prefix_method is not None
                and type(prefix_method).__name__ == "NVFP4DenseLinearMethod"
                and hasattr(recurrent_head, "nvfp4_wq")
                and owner.capacity > 0
                and owner.tail_weight.dtype == torch.float8_e4m3fn
                and recurrent_head.nvfp4_wq.shape[0] % block_n == 0
                and owner.capacity % block_n == 0
            ):
                dev = recurrent_head.nvfp4_wq.device
                prefix_n = recurrent_head.nvfp4_wq.shape[0]
                cap_n = owner.capacity
                total_v = prefix_n + cap_n
                total_ctas = total_v // block_n
                self._hb_block_n = block_n
                self._hb_owner = owner
                self._hb_prefix_mask = getattr(ctxv, "prefix_mask", None)
                self._hb_logits_buf = torch.empty((1, total_v), dtype=torch.float32, device=dev)
                self._hb_pkeys_buf = torch.empty((1, total_ctas), dtype=torch.int64, device=dev)
                self._hb_pmax_buf = torch.empty((1, total_ctas), dtype=torch.float32, device=dev)
                self._hb_psum_buf = torch.empty((1, total_ctas), dtype=torch.float32, device=dev)
                self._hb_ext_logits_buf = torch.empty((1, total_v), dtype=torch.float32, device=dev)
                self._hb_ext_pkeys_buf = torch.empty((1, total_ctas), dtype=torch.int64, device=dev)
                self._hb_ext_pmax_buf = torch.empty((1, total_ctas), dtype=torch.float32, device=dev)
                self._hb_ext_psum_buf = torch.empty((1, total_ctas), dtype=torch.float32, device=dev)
                self._hb_fused_ready = True
                logger.info(
                    "[hb-1k-kernel] draft recurrent head 4-in-1 fused active (prefix=%d, cap=%d, bn=%d, ctas=%d)",
                    prefix_n,
                    cap_n,
                    block_n,
                    total_ctas,
                )

    def forward(self, input_ids, hidden_states, lm_head, logits_metadata, *args, **kwargs):
        processor = self.base
        is_recur = is_recur_head_mode(logits_metadata.forward_mode)
        is_ext_same_head = (
            logits_metadata.forward_mode.is_draft_extend_v2()
            and lm_head is self.recurrent_head
        )
        if is_recur or is_ext_same_head:
            if (
                self._hb_fused_ready
                and not args
                and not kwargs
                and hidden_states.dim() == 2
                and hidden_states.shape[0] == 1
                and hidden_states.dtype == torch.bfloat16
                and hidden_states.is_cuda
                and hidden_states.stride(1) == 1
                and self.recurrent_processor.logit_scale is None
                and not self.recurrent_processor.do_tensor_parallel_all_gather
                and not self.recurrent_processor.do_tensor_parallel_all_gather_dp_attn
                and not self.recurrent_processor.final_logit_softcapping
                and not self.recurrent_processor.return_full_logits
                and not getattr(logits_metadata, "return_logprob", False)
                and not getattr(logits_metadata, "extend_return_logprob", False)
                and getattr(logits_metadata, "multi_item_delimiter_indices", None) is None
                and getattr(logits_metadata, "draft_extend_select_index", None) is None
            ):
                from sglang.srt.layers import logits_processor as _lp
                from sglang.srt.layers.quantization.hb_1k_kernels import (
                    draft_recur_fused_head_m1,
                )

                if _lp._autotune_run_lm_head is False:
                    return _lp.LogitsProcessorOutput(next_token_logits=None)
                rh = self.recurrent_head
                owner = self._hb_owner
                if is_recur:
                    l_buf, pk_buf, pm_buf, ps_buf = (
                        self._hb_logits_buf,
                        self._hb_pkeys_buf,
                        self._hb_pmax_buf,
                        self._hb_psum_buf,
                    )
                else:
                    l_buf, pk_buf, pm_buf, ps_buf = (
                        self._hb_ext_logits_buf,
                        self._hb_ext_pkeys_buf,
                        self._hb_ext_pmax_buf,
                        self._hb_ext_psum_buf,
                    )
                draft_recur_fused_head_m1(
                    hidden_states,
                    rh.nvfp4_wq,
                    rh.nvfp4_bs,
                    rh.nvfp4_gscale,
                    owner.tail_weight.t(),
                    owner.tail_scale,
                    owner.resident_tokens,
                    self._hb_prefix_mask,
                    owner.vocab_size,
                    l_buf,
                    pk_buf,
                    pm_buf,
                    ps_buf,
                    block_n=self._hb_block_n,
                )
                hidden_to_store = (
                    hidden_states
                    if logits_metadata.capture_hidden_mode.need_capture()
                    else None
                )
                out = _lp.LogitsProcessorOutput(
                    next_token_logits=l_buf,
                    hidden_states=hidden_to_store,
                    mm_input_embeds=logits_metadata.mm_input_embeds,
                )
                out._hb_recur_partials = (pk_buf, pm_buf, ps_buf)
                return out
            if is_recur:
                lm_head = self.recurrent_head
                processor = self.recurrent_processor
        return processor(input_ids, hidden_states, lm_head, logits_metadata, *args, **kwargs)
