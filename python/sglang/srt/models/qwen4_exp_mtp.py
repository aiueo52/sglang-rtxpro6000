# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

"""Inference-only Qwen4-Exp MTP speculative decoding."""

import copy
import os
import logging
import time
from contextlib import ExitStack
from typing import Callable, Iterable, Optional, Tuple

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.distributed import get_pp_group
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen3_5_mtp import (
    Qwen3_5ForCausalLMMTP,
    _is_mtp_checkpoint_weight,
    _mtp_quant_config,
)
from sglang.srt.models.qwen4_exp import Qwen4ExpModel
from sglang.srt.runtime_context import get_model, get_parallel, get_spec
from sglang.srt.utils import add_prefix, is_npu, set_weight_attrs

logger = logging.getLogger(__name__)
_PB_TRIM3 = os.environ.get("HBMTP_PB_TRIM3", "0") == "1"

# Route the MTP entry projections through the tuned skinny BF16 GEMV at
# decode sizes (SGLANG_MTP_FC_GEMV=1).
_MTP_FC_GEMV = os.environ.get("SGLANG_MTP_FC_GEMV", "0") == "1"
_HB_1K_MTP_FC_MODE = os.environ.get("HB_1K_MTP_FC_MODE", "").strip().lower()
_HB_DRAFT_EXTEND_COMPACT = os.environ.get("SGLANG_DRAFT_EXTEND_COMPACT", "0") == "1"
_LOGGED_DRAFT_EXTEND_COMPACT = False


def _embed_table_enabled() -> bool:
    """SGLANG_MTP_EMBED_TABLE=1: precompute the token-only half of the entry.

    Read at table-build time rather than import time so a test (or a caller
    that sets the variable after import) sees its own value.
    """
    return os.environ.get("SGLANG_MTP_EMBED_TABLE", "0") == "1"


# Rows built per gather+norm batch, bounding the staging buffers.
_EMBED_TABLE_CHUNK = int(os.environ.get("SGLANG_MTP_EMBED_TABLE_CHUNK", "8192"))
# Ids sampled after the build to check table == live computation (-1: all ids).
_EMBED_TABLE_CHECK = int(
    os.environ.get(
        "SGLANG_MTP_EMBED_TABLE_CHECK",
        "16" if os.environ.get("SGLANG_FAST_FRONT") == "1" else "256",
    )
)
# Device memory left free after the table; below this the build is skipped and
# the live path stays in place.
_EMBED_TABLE_RESERVE_GB = float(
    os.environ.get("SGLANG_MTP_EMBED_TABLE_RESERVE_GB", "2.0")
)


def _draft_vocab_weights_are_shared() -> bool:
    """Whether this draft will be handed the target's embedding / lm_head.

    Under EAGLE/NEXTN the worker replaces both tensors before the first forward
    (eagle_worker_v2.init_lm_head -> set_embed_and_head), and the Qwen4-Exp
    checkpoint ships no `mtp.embed_tokens` / `mtp.shared_head.head` rows, so
    the draft's own [vocab, hidden] pair is start-up peak for nothing. The
    speculative-algorithm check keeps a standalone load of this architecture
    (no draft worker to fill the tensors in) on the full-size path.
    """
    if not envs.SGLANG_DRAFT_SKIP_VOCAB_WEIGHTS.get():
        return False
    return get_spec().speculative_algorithm is not None


def _build_with_placeholder_vocab_weight(build: Callable[[], nn.Module]) -> nn.Module:
    """Build a vocab-sized module without materialising its [vocab, hidden] table.

    Construction runs on the meta device, so the layout metadata (shard
    indices, num_embeddings, quant method) is real while the table costs
    nothing; the module then gets a 1-row placeholder on the ambient device
    for `set_embed_and_head` to `del` and replace.
    """
    with torch.device("meta"):
        module = build()
    meta_weight = module.weight
    placeholder = nn.Parameter(
        torch.empty(1, meta_weight.shape[1], dtype=meta_weight.dtype),
        requires_grad=False,
    )
    set_weight_attrs(
        placeholder,
        {"input_dim": 1, "output_dim": 0, "weight_loader": module.weight_loader},
    )
    module.register_parameter("weight", placeholder)
    return module


def _is_draft_vocab_weight(name: str) -> bool:
    """Checkpoint tensors that would target a placeholder (see above)."""
    if "mtp" not in name:
        return False
    return (
        name.endswith("embed_tokens.weight")
        or name.endswith("lm_head.weight")
        or "shared_head.head" in name
    )


def mtp_draft_prefetch_filter() -> Callable[[str], bool]:
    skip = _draft_vocab_weights_are_shared()

    def accepts(name: str) -> bool:
        return _is_mtp_checkpoint_weight(name) and not (
            skip and _is_draft_vocab_weight(name)
        )

    return accepts


class _Qwen4ExpDraftModel(Qwen4ExpModel):
    """Draft backbone whose input embedding is a placeholder.

    Only used when the target's table will be shared in; see
    `_draft_vocab_weights_are_shared`.
    """

    def _build_embed_tokens(self, config) -> nn.Module:
        return _build_with_placeholder_vocab_weight(
            lambda: super(_Qwen4ExpDraftModel, self)._build_embed_tokens(config)
        )


class Qwen4ExpForCausalLMMTP(Qwen3_5ForCausalLMMTP):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)

        self.is_multimodal = hasattr(config, "text_config")
        if self.is_multimodal:
            config = config.text_config

        # Deepcopy so MTP-only mutations below don't leak into the main model.
        config = copy.deepcopy(config)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.full_attention_interval = 1
        config.ple_layer_ids = []

        quant_config = _mtp_quant_config(quant_config)

        self.config = config
        self.tp_size = get_parallel().tp_size
        self.quant_config = quant_config
        self.pp_group = get_pp_group()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self._mtp_input_fusion = self._init_mtp_input_fusion(config)
        # [vocab, hidden] fc_embedding(pre_fc_norm_embedding(embed_tokens(id))),
        # built once the embedding table is in place (SGLANG_MTP_EMBED_TABLE=1).
        self.fc_embed_table = None
        self._hb_fc_hidden_quant = None

        self.skip_vocab_weights = _draft_vocab_weights_are_shared()
        model_cls = _Qwen4ExpDraftModel if self.skip_vocab_weights else Qwen4ExpModel
        self.model = model_cls(
            config,
            quant_config,
            prefix=add_prefix("mtp", prefix),
            is_nextn=True,
        )

        def build_lm_head() -> nn.Module:
            return ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=add_prefix("model.shared_head.head", prefix),
                use_attn_tp_group=get_parallel().config.enable_dp_lm_head,
            )

        if self.skip_vocab_weights:
            self.lm_head = _build_with_placeholder_vocab_weight(build_lm_head)
            logger.info(
                "MTP draft embed_tokens / lm_head are placeholders; the target's "
                "tensors are shared in later (saved %.2f GB at load)",
                2 * config.vocab_size * config.hidden_size * 2 / (1 << 30),
            )
        else:
            self.lm_head = build_lm_head()
        self.logits_processor = LogitsProcessor(config)

    def accepts_mtp_checkpoint_weight(self, name: str) -> bool:
        # The KV-scale mapper changes projection suffixes only. It cannot
        # change either name check used here and in load_weights.
        return _is_mtp_checkpoint_weight(name) and not (
            self.skip_vocab_weights and _is_draft_vocab_weight(name)
        )

    def load_weights(
        self, weights: Iterable[Tuple[str, torch.Tensor]], is_mtp: bool = False
    ):
        if self.skip_vocab_weights:
            weights = (
                (name, weight)
                for name, weight in weights
                if not _is_draft_vocab_weight(name)
            )
            return super().load_weights(weights, is_mtp)
        result = super().load_weights(weights, is_mtp)
        # Standalone load: embed_tokens is final here (no `set_embed_and_head`).
        self._build_fc_embed_table()
        self._maybe_quantize_fc_hidden()
        return result

    def _init_pre_fc_norms(self, config: PretrainedConfig) -> None:
        self.pre_fc_norm_embedding = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        hidden_norm_size = (
            self.hc_count * config.hidden_size
            if self.hc_count > 1
            else config.hidden_size
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            hidden_norm_size, eps=config.rms_norm_eps
        )

    def _init_linear_projections(self, config: PretrainedConfig) -> None:
        self.fc_embedding = nn.Linear(
            config.hidden_size, config.hidden_size, bias=False
        )
        self.fc_hidden = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def _init_standard_fusion(self, config: PretrainedConfig):
        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self._init_pre_fc_norms(config)
        return self._fuse_standard

    def _init_mtp_input_fusion(self, config: PretrainedConfig):
        if self.hc_count <= 1:
            return self._init_standard_fusion(config)

        self._init_linear_projections(config)
        self._init_pre_fc_norms(config)
        return self._fuse_residual_linear_shared

    def _fuse_residual_linear_shared(
        self,
        input_embeds: Optional[torch.Tensor],
        hidden_states: torch.Tensor,
        embed_proj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Entry fusion: fc_embedding(norm(embed)) + fc_hidden(norm(hidden)).

        `embed_proj` is the first term already materialised (read straight out
        of the precomputed per-token table); when it is given, `input_embeds`
        is unused and both the embedding-side norm and GEMM are skipped.
        """
        if embed_proj is None:
            fused_tensors = (
                input_embeds,
                hidden_states,
                self.pre_fc_norm_embedding.weight,
                self.pre_fc_norm_hidden.weight,
                self.fc_embedding.weight,
                self.fc_hidden.weight,
            )
            if (
                envs.SGLANG_MTP_ENTRY_FUSED.get()
                and self.hc_count == 4
                and self.hidden_size == 2560
                and input_embeds.dim() == 2
                and hidden_states.shape == (input_embeds.shape[0], 4 * self.hidden_size)
                and 1 <= input_embeds.shape[0] <= 16
                and all(tensor.dtype == torch.bfloat16 for tensor in fused_tensors)
                and all(tensor.is_contiguous() for tensor in fused_tensors)
            ):
                from sglang.srt.layers.mtp_entry import mtp_entry_fused

                return mtp_entry_fused(
                    input_embeds,
                    hidden_states,
                    self.pre_fc_norm_embedding.weight,
                    self.pre_fc_norm_hidden.weight,
                    self.fc_embedding.weight,
                    self.fc_hidden.weight,
                    self.pre_fc_norm_embedding.variance_epsilon,
                )
            normed_embeds = self.pre_fc_norm_embedding(input_embeds)
        else:
            normed_embeds = None
        orig_shape = hidden_states.shape
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        decoder_view = hidden_states.view(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        gate_rows = embed_proj if normed_embeds is None else normed_embeds
        if (
            _MTP_FC_GEMV
            and gate_rows.dim() == 2
            and gate_rows.shape[0] * self.hc_count <= 16
            and gate_rows.dtype == torch.bfloat16
            and self.fc_embedding.weight.dtype == torch.bfloat16
            and self.fc_embedding.bias is None
            and self.fc_hidden.bias is None
        ):
            # Decode-size draft steps: cuBLAS picks slow kernels for these
            # [<=16, 2560] x [2560, 2560] BF16 GEMMs; use the tuned skinny GEMV.
            from sglang.srt.layers.quantization.w8a16_gemv import bf16_gemv

            if normed_embeds is not None:
                embed_proj = bf16_gemv(normed_embeds, self.fc_embedding.weight)
            rows = decoder_view.reshape(-1, self.hidden_size).contiguous()
            encoder_inputs = bf16_gemv(rows, self.fc_hidden.weight).view(
                decoder_view.shape
            )
        else:
            if normed_embeds is not None:
                embed_proj = self.fc_embedding(normed_embeds)
            encoder_inputs = self.fc_hidden(decoder_view)
        return (embed_proj.unsqueeze(-2) + encoder_inputs).view(orig_shape)

    def _fuse_standard(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        embed_proj: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # The single `fc` mixes both halves, so there is no token-only term to
        # precompute; `_build_fc_embed_table` never arms the table here.
        assert embed_proj is None
        input_embeds = self.pre_fc_norm_embedding(input_embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        return self.fc(torch.cat((input_embeds, hidden_states), dim=-1))

    # ------------------------------------------------------------------
    # Per-token table for the embedding side of the entry fusion
    # ------------------------------------------------------------------

    def _fc_embedding_row(
        self, normed_row: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """`fc_embedding` on a single normalised row, decode's kernel exactly.

        bs=1 draft steps hand `fc_embedding` an M=1 matrix and cuBLAS switches
        kernel (and therefore low-order bits) with M, so the table must use
        the M=1 reduction for each row to match the live path.
        """
        if (
            _MTP_FC_GEMV
            and normed_row.dtype == torch.bfloat16
            and self.fc_embedding.weight.dtype == torch.bfloat16
            and self.fc_embedding.bias is None
        ):
            from sglang.srt.layers.quantization.w8a16_gemv import bf16_gemv

            result = bf16_gemv(normed_row, self.fc_embedding.weight)
            return result if out is None else out.copy_(result)
        if out is None:
            return self.fc_embedding(normed_row)
        # torch.mm(x, W.t()) is the kernel F.linear dispatches to for a 2-D
        # input with no bias; the post-build check below proves it.
        return torch.mm(normed_row, self.fc_embedding.weight.t(), out=out)

    @torch.no_grad()
    def _build_fc_embed_table(self) -> None:
        """Materialise fc_embedding(pre_fc_norm_embedding(embed_tokens(id))).

        Called once the draft's embedding tensor is real (shared in from the
        target, or loaded from a standalone checkpoint). The term depends only
        on the token id, yet the live path recomputes it on every draft
        iteration; the table turns it into one gather.
        """
        self.fc_embed_table = None
        if not _embed_table_enabled():
            return
        # Bound methods are rebuilt per access, so compare the underlying
        # function rather than the bound object.
        fusion = getattr(self._mtp_input_fusion, "__func__", self._mtp_input_fusion)
        if fusion is not self.__class__._fuse_residual_linear_shared:
            logger.info("MTP embed table: entry fusion has no token-only term; off")
            return
        if self.tp_size != 1:
            logger.info("MTP embed table: unsupported at tp_size=%d; off", self.tp_size)
            return
        embed_tokens = getattr(self.model, "embed_tokens", None)
        weight = getattr(embed_tokens, "weight", None)
        if weight is None or weight.dim() != 2:
            logger.info("MTP embed table: no usable embedding tensor; off")
            return
        rows = min(
            int(weight.shape[0]),
            int(getattr(embed_tokens, "num_embeddings", weight.shape[0])),
        )
        hidden = self.hidden_size
        dtype = self.fc_embedding.weight.dtype
        device = weight.device
        nbytes = rows * hidden * dtype.itemsize
        if device.type == "cuda":
            free = torch.cuda.mem_get_info(device)[0]
            reserve = int(_EMBED_TABLE_RESERVE_GB * (1 << 30))
            if nbytes + reserve > free:
                logger.warning(
                    "MTP embed table: %.2f GB table + %.2f GB reserve exceeds "
                    "%.2f GB free; keeping the live path",
                    nbytes / (1 << 30),
                    reserve / (1 << 30),
                    free / (1 << 30),
                )
                return

        via = "bf16_gemv" if _MTP_FC_GEMV else "cuBLAS (M=1)"
        batch_gemv = (
            os.environ.get("SGLANG_MTP_EMBED_TABLE_BATCH", "0") == "1"
            and _MTP_FC_GEMV
            and dtype == torch.bfloat16
            and self.fc_embedding.bias is None
        )
        if batch_gemv:
            from sglang.srt.layers.quantization.w8a16_gemv import bf16_gemv_rows

        start_time = time.perf_counter()
        table = None
        cache_key = None
        cache_model_dir = None
        cache_hit_stats = None
        try:
            from sglang.srt.model_loader import mtp_embed_cache as _mec_emb

            if _mec_emb.cache_enabled():
                cache_model_dir = getattr(get_model(), "model_path", None)
                if cache_model_dir and os.path.isdir(cache_model_dir):
                    cache_key = _mec_emb.compute_cache_key(
                        cache_model_dir,
                        rows=rows,
                        hidden=hidden,
                        dtype=dtype,
                        variance_epsilon=float(
                            self.pre_fc_norm_embedding.variance_epsilon
                        ),
                        mtp_fc_gemv=bool(_MTP_FC_GEMV),
                        batch_gemv=bool(batch_gemv),
                    )
                    if cache_key is not None:
                        loaded = _mec_emb.try_load_cached(
                            cache_key,
                            rows=rows,
                            hidden=hidden,
                            dtype=dtype,
                            device=device,
                        )
                        if loaded is not None:
                            cand_table, cand_stats = loaded
                            c_chk, c_ok, c_diff = self._check_fc_embed_table(
                                cand_table, embed_tokens
                            )
                            if not c_chk or c_ok == c_chk:
                                table = cand_table
                                cache_hit_stats = cand_stats
                                checked, exact, max_abs = c_chk, c_ok, c_diff
                                via = (
                                    f"mtp_embed_cache(preloaded={cand_stats['preloaded']}, "
                                    f"io_wait={cand_stats['t_io_wait']:.3f}s, "
                                    f"h2d={cand_stats['t_h2d']:.3f}s, "
                                    f"direct={cand_stats['direct']})"
                                )
                            else:
                                logger.warning(
                                    "MTP_EMBED_TABLE_CACHE hit failed bit-exact check "
                                    "(%d/%d, max|diff| %.3e); recomputing live",
                                    c_ok,
                                    c_chk,
                                    c_diff,
                                )
                                del cand_table
        except Exception as _emb_exc:
            logger.warning("MTP_EMBED_TABLE_CACHE lookup failed: %s", _emb_exc)
            cache_key = None

        if table is None:
            try:
                table = torch.empty((rows, hidden), dtype=dtype, device=device)
                chunk = max(1, _EMBED_TABLE_CHUNK)
                for lo in range(0, rows, chunk):
                    hi = min(lo + chunk, rows)
                    ids = torch.arange(lo, hi, device=device, dtype=torch.int64)
                    # The norm is a per-row reduction, so it is bit-exact batched;
                    # only the projection is sensitive to M.
                    normed = self.pre_fc_norm_embedding(embed_tokens(ids))
                    if batch_gemv and normed.dtype == torch.bfloat16:
                        bf16_gemv_rows(normed, self.fc_embedding.weight, out=table[lo:hi])
                        via = "bf16_gemv_rows"
                    else:
                        for i in range(hi - lo):
                            self._fc_embedding_row(
                                normed[i : i + 1], out=table[lo + i : lo + i + 1]
                            )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            except torch.cuda.OutOfMemoryError:
                logger.warning("MTP embed table: OOM while building; keeping the live path")
                table = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                return
            build_s = time.perf_counter() - start_time

            checked, exact, max_abs = self._check_fc_embed_table(table, embed_tokens)
            if checked and exact != checked:
                logger.warning(
                    "MTP embed table: %d/%d sampled rows are not bit-identical to the "
                    "live path (max|diff| %.3e); keeping the live path",
                    checked - exact,
                    checked,
                    max_abs,
                )
                del table
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                return
            if cache_key is not None and cache_model_dir is not None:
                try:
                    from sglang.srt.model_loader import mtp_embed_cache as _mec_emb

                    _mec_emb.save_atomic(cache_key, cache_model_dir, table)
                except Exception as _emb_save_exc:
                    logger.warning(
                        "MTP_EMBED_TABLE_CACHE save failed: %s", _emb_save_exc
                    )
        else:
            build_s = time.perf_counter() - start_time
        self.fc_embed_table = table
        logger.info(
            "MTP embed table: %d x %d %s (%.2f GB) built in %.1fs via %s; "
            "sampled rows bit-exact %s, max|diff| %s; %.2f GB device memory free",
            rows,
            hidden,
            str(dtype).replace("torch.", ""),
            nbytes / (1 << 30),
            build_s,
            via,
            "n/a" if checked == 0 else f"{exact}/{checked}",
            "n/a" if max_abs is None else f"{max_abs:.3e}",
            (
                torch.cuda.mem_get_info(device)[0] / (1 << 30)
                if device.type == "cuda"
                else float("nan")
            ),
        )

    @torch.no_grad()
    def _check_fc_embed_table(
        self, table: torch.Tensor, embed_tokens: nn.Module
    ) -> Tuple[int, int, Optional[float]]:
        """Compare sampled or all table rows against the live M=1 computation.

        Returns (rows checked, rows bit-identical, max abs difference).
        """
        rows = table.shape[0]
        check_all = _EMBED_TABLE_CHECK == -1
        n = rows if check_all else min(_EMBED_TABLE_CHECK, rows)
        if n <= 0:
            return 0, 0, None
        device = table.device
        if check_all:
            ids = torch.arange(rows, device=device, dtype=torch.int64)
        else:
            ids = torch.randint(0, rows, (n,), device=device, dtype=torch.int64)
        chunk = min(n, max(1, _EMBED_TABLE_CHUNK))
        live = torch.empty((chunk, table.shape[1]), dtype=table.dtype, device=device)
        exact = torch.zeros((), dtype=torch.int64, device=device)
        max_abs = torch.zeros((), dtype=torch.float32, device=device)
        for lo in range(0, n, chunk):
            hi = min(lo + chunk, n)
            group_ids = ids[lo:hi]
            for i in range(hi - lo):
                normed = self.pre_fc_norm_embedding(embed_tokens(group_ids[i : i + 1]))
                live[i] = self._fc_embedding_row(normed)[0]
            got = table[lo:hi] if check_all else table.index_select(0, group_ids)
            expected = live[: hi - lo]
            exact += (got == expected).all(dim=1).sum()
            max_abs = torch.maximum(
                max_abs, (got.float() - expected.float()).abs().max()
            )
        return n, int(exact.item()), max_abs.item()

    def _table_embed_proj(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """The entry's embedding-side term straight out of the table.

        Shape-agnostic (decode, draft_extend and prefill all just gather), and
        CUDA-graph safe: one `index_select` with no host sync and no branch on
        device data.
        """
        table = self.fc_embed_table
        if table is None:
            return None
        if input_embeds is not None or forward_batch.mm_input_embeds is not None:
            return None
        ids = input_ids
        if ids.dtype not in (torch.int32, torch.int64):
            ids = ids.long()
        out = torch.index_select(table, 0, ids.reshape(-1))
        if ids.dim() != 1:
            out = out.view(*ids.shape, table.shape[1])
        return out

    @torch.no_grad()
    def _maybe_quantize_fc_hidden(self) -> None:
        if _HB_1K_MTP_FC_MODE not in ("nvfp4_diag", "fp8"):
            return
        if self._hb_fc_hidden_quant is not None or not hasattr(self, "fc_hidden"):
            return
        if self.fc_hidden.bias is not None or self.hidden_size % 256 != 0:
            return
        w = self.fc_hidden.weight.data
        if not (w.is_cuda and w.dtype == torch.bfloat16 and w.shape == (self.hidden_size, self.hidden_size)):
            return
        from sglang.srt.layers.quantization.hb_1k_kernels import (
            quantize_fc_hidden_diag_nvfp4,
            quantize_fc_hidden_fp8,
        )
        from sglang.srt.layers.quantization.w8a16_gemv import prealloc

        prealloc(w.device)
        if _HB_1K_MTP_FC_MODE == "nvfp4_diag":
            wq, bs, gs, diag = quantize_fc_hidden_diag_nvfp4(w)
            self._hb_fc_hidden_quant = ("nvfp4_diag", wq, bs, gs, diag)
        else:
            w_fp8, s_fp8 = quantize_fc_hidden_fp8(w)
            self._hb_fc_hidden_quant = ("fp8", w_fp8, s_fp8)
        logger.info(
            "[hb-1k-kernel] MTP fc_hidden fused active (mode=%s, shape=%s)",
            _HB_1K_MTP_FC_MODE,
            tuple(w.shape),
        )

    def set_embed_and_head(self, embed, head):
        super().set_embed_and_head(embed, head)
        self._build_fc_embed_table()
        self._maybe_quantize_fc_hidden()

    def _npu_quant_context(self):
        exit_stack = ExitStack()
        if (
            is_npu()
            and self.quant_config is None
            and get_model().quantization is not None
        ):
            exit_stack.enter_context(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(True))
            exit_stack.enter_context(
                envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False)
            )
        return exit_stack

    def _prepare_input_embeds(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert input_embeds is None
        input_embeds = forward_batch.mm_input_embeds
        if (
            forward_batch.forward_mode.is_extend()
            and forward_batch.contains_mm_inputs()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            assert input_embeds is not None
            last_indices = (
                forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
            ).long()
            input_embeds[last_indices] = self.model.embed_tokens(
                input_ids[last_indices]
            )
        if input_embeds is None:
            input_embeds = self.model.embed_tokens(input_ids)
        return input_embeds

    def _set_hc_logits_hidden_states(
        self,
        logits_output,
        hc_hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> None:
        if hc_hidden_states is None:
            return

        # EAGLE v2 stores one hidden state per request in the future map.
        # When draft extend emits a token-shaped HC tensor, keep only the
        # last token per request so the overlap cache sees [bs, hidden].
        if (
            not forward_batch.forward_mode.is_draft_extend_v2()
            and forward_batch.extend_seq_lens is not None
            and hc_hidden_states.shape[0] != forward_batch.extend_seq_lens.shape[0]
        ):
            last_index = (
                torch.cumsum(forward_batch.extend_seq_lens.to(torch.int64), dim=0) - 1
            )
            hc_hidden_states = hc_hidden_states[last_index]

        assert hc_hidden_states.shape[-1] == self.hc_count * self.hidden_size
        logits_output.hidden_states = hc_hidden_states

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        deferred_copies = None
        if _PB_TRIM3 and forward_batch.forward_mode.is_draft_extend_v2():
            deferred_copies = {}
            forward_batch._pb_qsa_copies = deferred_copies
        compact_active = False
        orig_logits_buf = None
        if (
            _HB_DRAFT_EXTEND_COMPACT
            and forward_batch.forward_mode.is_draft_extend_v2()
            and not forward_batch.forward_mode.is_idle()
            and forward_batch.spec_info is not None
            and getattr(forward_batch.spec_info, "num_accept_tokens", None) is not None
            and getattr(forward_batch.spec_info, "select_index", None) is None
            and getattr(forward_batch.spec_info, "dsa_seed_topk_capture", None) is None
            and self.tp_size == 1
            and get_parallel().attn_tp_size == 1
            and get_parallel().attn_dp_size == 1
        ):
            bs = int(forward_batch.batch_size)
            orig_n = int(input_ids.shape[0])
            num_acc = forward_batch.spec_info.num_accept_tokens
            if bs > 0 and orig_n > bs and num_acc.numel() >= bs:
                spec_info = forward_batch.spec_info
                front_tokens = int(getattr(spec_info, "num_front_tokens", 0))
                if bs == 1:
                    # Single-request fast path: block_end - (req_ext - front - acc) == front + acc - 1
                    # Avoids DeviceScan (cumsum) + 6 elementwise ops (~12 us saved per step!).
                    anchor_rows = (num_acc[:1].to(torch.int64) + (front_tokens - 1)).clamp_(
                        min=0, max=orig_n - 1
                    )
                else:
                    ext_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
                    if ext_lens is None:
                        ext_lens = getattr(forward_batch, "extend_seq_lens", None)
                    if ext_lens is not None and ext_lens.numel() >= bs:
                        req_ext = ext_lens[:bs].long()
                        block_ends = req_ext.cumsum(0) - 1
                        anchor_rows = block_ends - (
                            req_ext - front_tokens - num_acc[:bs].long()
                        )
                    else:
                        w = int(getattr(spec_info, "num_tokens_per_req", orig_n // bs))
                        anchor_rows = (
                            torch.arange(bs, device=input_ids.device, dtype=torch.int64) * w
                            + (num_acc[:bs].long() - 1)
                        )
                    anchor_rows = anchor_rows.clamp(min=0, max=orig_n - 1)
                forward_batch._hb_compact_anchor = anchor_rows
                forward_batch._hb_compact_orig_n = orig_n
                compact_active = True
                global _LOGGED_DRAFT_EXTEND_COMPACT
                if not _LOGGED_DRAFT_EXTEND_COMPACT:
                    _LOGGED_DRAFT_EXTEND_COMPACT = True
                    logger.info(
                        "[hb-v4-draft-fast] SGLANG_DRAFT_EXTEND_COMPACT active: "
                        "pruning draft_extend post-KV rows %d -> %d",
                        orig_n,
                        bs,
                    )
        try:
            with self._npu_quant_context():
                hidden_states = forward_batch.spec_info.hidden_states
                _entry_done = False
                if (
                    self.fc_embed_table is not None
                    and input_embeds is None
                    and forward_batch.mm_input_embeds is None
                    and not forward_batch.forward_mode.is_idle()
                    and hidden_states.is_cuda
                    and hidden_states.shape == (1, 10240)
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.is_contiguous()
                    and self.hc_count == 4
                    and self.hidden_size == 2560
                    and input_ids.numel() == 1
                    and input_ids.dtype in (torch.int32, torch.int64)
                ):
                    from sglang.srt.speculative.sm120_draft_fast import (
                        DRAFT_ENTRY_RPC,
                        SM120_DRAFT_ENTRY,
                        SM120_DRAFT_PDL,
                        load_sm120_draft_fast,
                    )

                    if SM120_DRAFT_ENTRY:
                        ext = load_sm120_draft_fast()
                        if ext is not None:
                            if (
                                self._hb_fc_hidden_quant is not None
                                and self._hb_fc_hidden_quant[0] == "fp8"
                            ):
                                _, w_fp8, s_fp8 = self._hb_fc_hidden_quant
                                out_h = torch.empty((1, 10240), dtype=torch.bfloat16, device=hidden_states.device)
                                ext.run_mtp_entry_norm_fc_m1(
                                    hidden_states,
                                    self.pre_fc_norm_hidden.weight,
                                    w_fp8,
                                    s_fp8,
                                    input_ids.reshape(-1),
                                    self.fc_embed_table,
                                    out_h,
                                    float(self.pre_fc_norm_hidden.variance_epsilon),
                                    DRAFT_ENTRY_RPC,
                                    SM120_DRAFT_PDL,
                                )
                                hidden_states = out_h
                                _entry_done = True
                            elif (
                                self._hb_fc_hidden_quant is None
                                and hasattr(self, "fc_hidden")
                                and self.fc_hidden.bias is None
                                and self.fc_hidden.weight.dtype == torch.bfloat16
                                and self.fc_hidden.weight.shape == (2560, 2560)
                                and self.fc_hidden.weight.is_contiguous()
                            ):
                                out_h = torch.empty((1, 10240), dtype=torch.bfloat16, device=hidden_states.device)
                                ext.run_mtp_entry_norm_fc_m1(
                                    hidden_states,
                                    self.pre_fc_norm_hidden.weight,
                                    self.fc_hidden.weight,
                                    None,
                                    input_ids.reshape(-1),
                                    self.fc_embed_table,
                                    out_h,
                                    float(self.pre_fc_norm_hidden.variance_epsilon),
                                    DRAFT_ENTRY_RPC,
                                    SM120_DRAFT_PDL,
                                )
                                hidden_states = out_h
                                _entry_done = True
                if _entry_done:
                    pass
                elif (
                    self._hb_fc_hidden_quant is not None
                    and self.fc_embed_table is not None
                    and input_embeds is None
                    and forward_batch.mm_input_embeds is None
                    and not forward_batch.forward_mode.is_idle()
                    and hidden_states.dim() == 2
                    and input_ids.numel() == hidden_states.shape[0]
                    and hidden_states.shape[0] * self.hc_count <= 16
                    and hidden_states.dtype == torch.bfloat16
                    and hidden_states.is_cuda
                    and hidden_states.shape[1] == self.hc_count * self.hidden_size
                ):
                    from sglang.srt.layers.quantization.hb_1k_kernels import (
                        mtp_fc_hidden_fused,
                    )

                    orig_shape = hidden_states.shape
                    normed_h = self.pre_fc_norm_hidden(hidden_states)
                    rows = normed_h.view(-1, self.hidden_size).contiguous()
                    ids_1d = input_ids.reshape(-1)
                    if ids_1d.dtype not in (torch.int32, torch.int64):
                        ids_1d = ids_1d.long()
                    hidden_states = mtp_fc_hidden_fused(
                        rows,
                        ids_1d,
                        self.fc_embed_table,
                        self.hc_count,
                        self._hb_fc_hidden_quant,
                    ).view(orig_shape)
                else:
                    embed_proj = self._table_embed_proj(
                        input_ids, forward_batch, input_embeds
                    )
                    if embed_proj is None:
                        input_embeds = self._prepare_input_embeds(
                            input_ids, forward_batch, input_embeds
                        )
                    if not forward_batch.forward_mode.is_idle():
                        hidden_states = self._mtp_input_fusion(
                            input_embeds, hidden_states, embed_proj
                        )

                with get_global_expert_distribution_recorder().disable_this_region():
                    model_output = self.model(
                        input_ids,
                        positions,
                        forward_batch,
                        hidden_states,
                    )

                hc_hidden_states = None
                if isinstance(model_output, tuple):
                    hidden_states, hc_hidden_states = model_output
                else:
                    hidden_states = model_output

            if (
                compact_active
                and forward_batch.next_token_logits_buffer is not None
                and forward_batch.next_token_logits_buffer.shape[0] != hidden_states.shape[0]
            ):
                orig_logits_buf = forward_batch.next_token_logits_buffer
                forward_batch.next_token_logits_buffer = orig_logits_buf[
                    : hidden_states.shape[0]
                ]
            logits_output = self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch
            )
            self._set_hc_logits_hidden_states(
                logits_output, hc_hidden_states, forward_batch
            )
            return logits_output
        finally:
            if orig_logits_buf is not None:
                forward_batch.next_token_logits_buffer = orig_logits_buf
            if compact_active:
                del forward_batch._hb_compact_anchor
                del forward_batch._hb_compact_orig_n
            if deferred_copies is not None:
                # Join each participating stream once, including partial forwards.
                del forward_batch._pb_qsa_copies
                for stream in deferred_copies:
                    torch.cuda.current_stream().wait_stream(stream)


EntryClass = [Qwen4ExpForCausalLMMTP]
