# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Adapted from
# https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen2_moe.py
"""Inference-only Qwen2MoE model compatible with HuggingFace weights."""

import logging
import os
from contextlib import nullcontext
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.ops.elementwise.elementwise import (
    fused_gate_sigmoid_mul_add,
    shared_expert_gate_sigmoid,
)
from sglang.srt.batch_overlap.two_batch_overlap import model_forward_maybe_tbo
from sglang.srt.distributed import (
    get_pp_group,
    get_pp_indices,
    moe_expert_parallel_all_reduce,
    moe_tensor_model_parallel_all_reduce,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.quantization.w8a16_gemv import scratch_slot as _gemv_scratch_slot
from sglang.srt.model_executor.forward_context import forward_batch_context
from sglang.srt.layers.communicator import (
    LayerCommunicator,
    LayerScatterModes,
    ScatterMode,
)
from sglang.srt.layers.cp.utils import is_cp_v2_active
from sglang.srt.layers.dp_attention import (
    is_dp_attention_enabled,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
    should_skip_post_experts_all_reduce,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK, TopKOutputChecker
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    filter_moe_weight_param_global_expert,
    is_deepep_class_backend,
    uses_per_rank_fused_shared_slots,
)
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.cp_utils import (
    cp_all_gather_rerange_output,
    cp_split_and_rebuild_data,
    cp_split_and_rebuild_position,
    is_prefill_context_parallel_enabled,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel
from sglang.srt.utils import (
    add_prefix,
    cpu_has_amx_support,
    get_bool_env_var,
    is_cpu,
    is_cuda,
    is_hip,
    is_npu,
    make_layers,
    use_intel_amx_backend,
)

if is_npu():
    from sglang.srt.hardware_backend.npu.cmo import (
        shared_expert_on_independent_stream,
        wait_share_stream,
    )

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_stream
from sglang.srt.utils.hf_transformers_utils import get_rope_config

_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()
# R6: compute the shared-expert gate before the routed experts and let the HC
# combine's apply stage do the `routed + gate * shared` join, so the separate
# post-join gate/mul/add kernel disappears from the boundary.
_SHARED_GATE_EARLY = envs.SGLANG_SHARED_GATE_EARLY.get()
# The HC apply that absorbs the join only runs at decode widths (<= 32 rows).
_SHARED_GATE_EARLY_MAX_ROWS = 32

logger = logging.getLogger(__name__)

# Fuse the shared expert's gate_up GEMV with its SiLU-and-mul epilogue: one CTA
# owns columns n and n + intermediate_size, so the [M, 2*inter] intermediate is
# never materialized and the separate act_and_mul launch disappears (48/step at
# W4, 62 at W16). Requires the W8A16 Triton GEMV path (SGLANG_FP8_W8A16_GEMV=1).
_SHARED_GATEUP_FUSED = os.environ.get("SGLANG_SHARED_GATEUP_FUSED", "0") == "1"
_SKIP_MOE_SHARED_CLONE = os.environ.get("SGLANG_SKIP_MOE_SHARED_CLONE", "1") == "1"
_LOGGED_SKIP_SHARED_CLONE = False
_SM120_ROUTER_SOFTMAX_CUDA = os.environ.get("SGLANG_SM120_ROUTER_SOFTMAX_CUDA", "0") == "1"
_SM120_FUSED_ROUTER = os.environ.get("SGLANG_SM120_FUSED_ROUTER", "0") == "1"
_LOGGED_SM120_ROUTER = False
_LOGGED_SM120_FUSED_ROUTER = False
_SM120_SHARED_EXPERT_CUDA = os.environ.get("SGLANG_SM120_SHARED_EXPERT_CUDA", "0") == "1"
_SM120_SE_LOWBIT = os.environ.get("SGLANG_SM120_SE_LOWBIT", "").strip().lower()
if _SM120_SE_LOWBIT not in ("mxfp6", "nvfp4", "nvfp4_1k"):
    _SM120_SE_LOWBIT = ""
_LOGGED_SM120_SHARED = False
_LOGGED_SM120_SE_LOWBIT = False
_SHARED_GATEUP_FUSED_MAX_M = int(os.environ.get("SGLANG_FP8_W8A16_GEMV_MAX_M", "16"))
if _SHARED_GATEUP_FUSED_MAX_M > 64:
    raise ValueError("SGLANG_FP8_W8A16_GEMV_MAX_M must be <= 64")
_SHARED_GATEUP_FUSED_MAX_M = min(32, _SHARED_GATEUP_FUSED_MAX_M)


def _gateup_fused_layer_ok(layer: MergedColumnParallelLinear) -> bool:
    """True when `layer` is exactly the plain per-channel FP8 linear the unfused
    path would have routed through w8a16_gemv (same math, same scales).

    Anything else -- block-quantized, marlin, mxfp8, a bias, a non-FP8 quant
    method, or the W8A16 GEMV path being off -- keeps the two-kernel path.
    """
    from sglang.srt.layers.quantization.fp8 import (
        _W8A16_GEMV_ENABLED,
        Fp8LinearMethod,
    )

    if not _W8A16_GEMV_ENABLED or not isinstance(layer, MergedColumnParallelLinear):
        return False
    # MergedColumnParallelLinear([inter] * 2): the local shard is
    # [gate_local | up_local], so column n pairs with n + N/2.
    if len(layer.output_sizes) != 2 or layer.output_sizes[0] != layer.output_sizes[1]:
        return False
    if layer.bias is not None or layer.skip_bias_add:
        return False
    method = layer.quant_method
    return (
        isinstance(method, Fp8LinearMethod)
        and not method.block_quant
        and not method.use_marlin
        and not method.use_mxfp8
    )


_is_cuda = is_cuda()
_is_cpu = is_cpu()
_is_cpu_amx_available = cpu_has_amx_support()
_is_hip = is_hip()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip


def get_num_shared_experts(config: PretrainedConfig) -> int:
    n_shared_experts = getattr(config, "n_shared_experts", None)
    if n_shared_experts is not None:
        return n_shared_experts
    if (
        hasattr(config, "shared_expert_intermediate_size")
        and config.shared_expert_intermediate_size > 0
    ):
        return 1
    return 0


def can_fuse_shared_expert(
    config: PretrainedConfig,
    quant_config: Optional[QuantizationConfig],
) -> bool:
    """Whether the shared expert may be fused as an extra MoE expert.

    Caller must still gate on the model/backend support flag.
    """
    if (
        get_exec().moe.disable_shared_experts_fusion is True
        or getattr(config, "shared_expert_intermediate_size", 0) <= 0
        or config.shared_expert_intermediate_size != config.moe_intermediate_size
        or get_moe_a2a_backend().is_deepep()
        or get_moe_a2a_backend().is_mori()
    ):
        return False

    if quant_config is not None:
        exclude_layers = getattr(quant_config, "exclude_layers", None)
        if exclude_layers is None:
            exclude_layers = getattr(quant_config, "ignored_layers", [])

        # Other backends than quark do not exclude the shared expert here, so they
        # intentionally fall through and remain fusable
        can_fuse_fn = getattr(quant_config, "can_fuse_shared_expert", None)
        if can_fuse_fn is not None:
            if not can_fuse_fn():
                return False

    return True


class Qwen2MoeMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = True,
        prefix: str = "",
        tp_rank: Optional[int] = None,
        tp_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("down_proj", prefix),
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()
        # Set externally (see qwen3_5.py) when both projections are NVFP4 and
        # the FlashInfer fused SiLU+mul+FP4-quant kernel is available. The
        # fused path replaces act_fn + the down_proj input quantization with a
        # single kernel and hands down_proj a prequantized (fp4, scale) tuple.
        self._enable_silu_fp4_quant_fusion = False
        self._masked_m_cache: dict = {}
        # Lazily derived after weight load (input_scale_inv does not exist yet
        # at construction time); the fused kernel requires a 1-D global scale.
        self._down_input_scale_inv_1d = None
        # Tri-state: None = not probed yet (the quant method's post-load state
        # is not final at construction time), then True/False.
        self._gateup_fused_ok = None

    def _silu_fp4_quant_fused(self, gate_up: torch.Tensor) -> tuple:
        from flashinfer import silu_and_mul_scaled_nvfp4_experts_quantize

        if self._down_input_scale_inv_1d is None:
            self._down_input_scale_inv_1d = self.down_proj.input_scale_inv.reshape(1)
        num_tokens = gate_up.shape[0]
        masked_m = self._masked_m_cache.get(num_tokens)
        if masked_m is None:
            masked_m = torch.tensor(
                [num_tokens], dtype=torch.int32, device=gate_up.device
            )
            self._masked_m_cache[num_tokens] = masked_m
        y_fp4, y_sf = silu_and_mul_scaled_nvfp4_experts_quantize(
            gate_up.unsqueeze(0),
            masked_m,
            self._down_input_scale_inv_1d,
        )
        # [M, K/2, 1] -> [M, K/2]; scale: expert-grouped 6-D swizzle
        # (32, 4, m_blocks, 4, K/64, 1) -> the dense swizzled layout
        # fp4_gemm expects (verified bit-exact vs fp4_quantize up to FP4
        # rounding ties for M in 64..8192).
        y_fp4 = y_fp4.squeeze(-1).view(torch.uint8)
        m_padded = y_sf.shape[2] * y_sf.shape[0] * y_sf.shape[3]  # m_blocks*32*4
        y_sf = y_sf.view(torch.uint8).permute(2, 4, 0, 1, 3, 5).reshape(m_padded, -1)
        return y_fp4, y_sf

    def _gateup_silu_fused(self, x: torch.Tensor):
        """silu(gate) * up in the gate_up GEMV, or None if this call cannot use it."""
        if not (
            _SHARED_GATEUP_FUSED
            and not self._enable_silu_fp4_quant_fusion
            and isinstance(x, torch.Tensor)
        ):
            return None
        if self._gateup_fused_ok is None:
            self._gateup_fused_ok = _gateup_fused_layer_ok(self.gate_up_proj)
        if not self._gateup_fused_ok:
            return None
        from sglang.srt.layers.quantization.w8a16_gemv import (
            w8a16_gemv_silu_mul,
            w8a16_gemv_silu_mul_supported,
        )

        # Fp8LinearMethod keeps the [K, N] transposed view on the layer; .t() is
        # the [N, K]-contiguous weight the GEMV wants.
        w = self.gate_up_proj.weight.t()
        scale = self.gate_up_proj.weight_scale
        if not w8a16_gemv_silu_mul_supported(x, w, scale, _SHARED_GATEUP_FUSED_MAX_M):
            return None
        return w8a16_gemv_silu_mul(x, w, scale)

    def forward(
        self,
        x,
    ):
        fused = self._gateup_silu_fused(x)
        if fused is not None:
            out, _ = self.down_proj(fused)
            return out
        if (
            not self._enable_silu_fp4_quant_fusion
            and getattr(self.gate_up_proj, "_has_loop_lora", False)
            and hasattr(self.gate_up_proj, "apply_lora_silu_mul")
            and getattr(self.gate_up_proj.base, "bias", None) is None
            and isinstance(x, torch.Tensor)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and 1 <= x.shape[0] <= 32
        ):
            gate_up, _ = self.gate_up_proj.base(x)
            acted = self.gate_up_proj.apply_lora_silu_mul(x, gate_up)
            if acted is not None:
                out, _ = self.down_proj(acted)
                return out
            gate_up = self.gate_up_proj.apply_lora_inplace_(x, gate_up)
            x = self.act_fn(gate_up)
            x, _ = self.down_proj(x)
            return x
        gate_up, _ = self.gate_up_proj(x)
        if self._enable_silu_fp4_quant_fusion and not isinstance(gate_up, tuple):
            x, _ = self.down_proj(self._silu_fp4_quant_fused(gate_up))
            return x
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Qwen2MoeSparseMoeBlock(nn.Module):
    # Set by `forward` when SGLANG_SHARED_GATE_EARLY defers the shared-expert
    # join to the caller's HC combine: (shared_output, fp32 gate per row).
    _pending_shared_join = None
    # Set by `_shared_expert_gate_early`, read once by the same forward.
    _early_gate_value = None

    def __init__(
        self,
        layer_id: int,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        prefix: str = "",
        is_nextn: bool = False,
        support_shared_expert_fusion: bool = False,
        enable_cuda_shared_expert_fusion: bool = False,
    ):
        super().__init__()
        self.tp_size = get_parallel().tp_size
        self.layer_id = layer_id
        self.alt_stream = alt_stream
        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )
        self.num_experts = config.num_experts
        self.num_shared_experts = get_num_shared_experts(config)
        self.num_fused_shared_experts = 0

        self.enable_shared_expert_fusion = False  # default to False
        if support_shared_expert_fusion and (
            _use_aiter or (_is_cuda and enable_cuda_shared_expert_fusion)
        ):
            self.enable_shared_expert_fusion = (
                self.num_shared_experts > 0
                and can_fuse_shared_expert(config, quant_config)
            )
        if (
            self.enable_shared_expert_fusion
            and uses_per_rank_fused_shared_slots()
            and get_parallel().moe_ep_size > 1
        ):
            logger.warning_once(
                "Disabling Qwen shared-expert fusion: it uses a single global "
                "shared slot with a per-token gate, which is incompatible with "
                "per-rank EP shared-slot backends (e.g. DeepEP/MoRI) at "
                "moe_ep_size=%d. Using the separate shared-expert MLP instead.",
                get_parallel().moe_ep_size,
            )
            self.enable_shared_expert_fusion = False

        if self.enable_shared_expert_fusion:
            self.num_fused_shared_experts = self.num_shared_experts

        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            renormalize=config.norm_topk_prob,
            layer_id=layer_id,
        )

        # Disable inplace MoE when fused gate will need hidden_states after experts
        _needs_hidden_after_experts = (
            config.shared_expert_intermediate_size > 0
            and not self.enable_shared_expert_fusion
        )
        self.experts = get_moe_impl_class(quant_config)(
            layer_id=self.layer_id,
            top_k=(
                config.num_experts_per_tok
                if not self.enable_shared_expert_fusion
                else config.num_experts_per_tok + self.num_fused_shared_experts
            ),
            num_experts=(
                config.num_experts + get_exec().moe.ep_num_redundant_experts
                if not self.enable_shared_expert_fusion
                else config.num_experts
                + get_exec().moe.ep_num_redundant_experts
                + self.num_fused_shared_experts
            ),
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            routing_method_type=RoutingMethodType.RenormalizeNaive,
            num_fused_shared_experts=self.num_fused_shared_experts,
            inplace=not _needs_hidden_after_experts,
        )
        if is_nextn and envs.SGLANG_OPT_DRAFT_MOE_GEMV.get():
            from sglang.srt.layers.moe.draft_moe_gemv import enable_draft_moe_gemv

            enable_draft_moe_gemv(self.experts)

        gate_prefix = add_prefix("gate", prefix)
        gate_quant_config = None
        if config.model_type == "qwen4_exp_text":
            from sglang.srt.layers.quantization.modelopt_quant import (
                qwen4_exp_dense_fp8_quant_config,
            )

            gate_quant_config = qwen4_exp_dense_fp8_quant_config(
                quant_config, gate_prefix, "mlp_gates"
            )
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=gate_quant_config,
            prefix=gate_prefix,
        )
        self._router_gemv_enabled = (
            envs.SGLANG_ROUTER_GEMV.get()
            and config.model_type in ("qwen4_exp_text", "qwen3_5_moe_text")
            and gate_quant_config is None
        )
        # When enable_shared_expert_fusion, the shared expert runs inside the MoE kernel
        # (via _append_shared_to_topk_output); a separate shared_expert MLP would
        # double-count. If fusion is off (num_fused_shared_experts == 0), keep shared_expert.
        if (
            config.shared_expert_intermediate_size > 0
            and not self.enable_shared_expert_fusion
        ):
            self.shared_expert = Qwen2MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=add_prefix("shared_expert", prefix),
                **(
                    dict(tp_rank=0, tp_size=1)
                    if (
                        get_moe_a2a_backend().is_deepep()
                        or get_moe_a2a_backend().is_mori()
                        or get_moe_a2a_backend().is_flashinfer()
                    )
                    else {}
                ),
            )
        else:
            self.shared_expert = None
        shared_gate_prefix = add_prefix("shared_expert_gate", prefix)
        shared_gate_quant_config = None
        if config.model_type == "qwen4_exp_text":
            shared_gate_quant_config = qwen4_exp_dense_fp8_quant_config(
                quant_config, shared_gate_prefix, "mlp_gates"
            )
        self.shared_expert_gate_fp8 = shared_gate_quant_config is not None
        if (_is_cpu and _is_cpu_amx_available) or self.shared_expert_gate_fp8:
            self.shared_expert_gate = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                quant_config=shared_gate_quant_config,
                prefix=shared_gate_prefix,
            )
        else:
            self.shared_expert_gate = torch.nn.Linear(config.hidden_size, 1, bias=False)

        if get_moe_a2a_backend().is_deepep() or get_moe_a2a_backend().is_mori():
            # TODO: we will support tp < ep in the future
            self.ep_size = get_parallel().moe_ep_size
            self.num_experts = (
                config.num_experts + get_exec().moe.ep_num_redundant_experts
            )
            self.top_k = config.num_experts_per_tok
        self.is_nextn = is_nextn

    def get_moe_weights(self):
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"]
            and filter_moe_weight_param_global_expert(
                name, x, self.experts.num_local_experts
            )
        ]

    def _get_shared_expert_weights(
        self, hidden_states: torch.Tensor
    ) -> Optional[Tuple[torch.Tensor, float]]:
        """Return the shared_expert_gate weights and the 1/ep_size scale.

        On the AMD AITER path the sigmoid activation and the scale are applied
        (in fp32) inside the fused append kernel, so this returns the raw gate
        logits to avoid a standalone activation kernel + cast. On the CUDA path
        the legacy eager ``sigmoid(logits) * scale`` is returned unchanged.
        """
        if not self.enable_shared_expert_fusion or self.shared_expert_gate is None:
            return None
        shared_out = self.shared_expert_gate(hidden_states)
        shared_logits = shared_out[0] if isinstance(shared_out, tuple) else shared_out
        # Allreduce-EP path: the fused shared expert occupies a single global
        # slot loaded onto every EP rank (see FusedMoE.__init__: num_shared_slots
        # == num_fused_shared_experts when not is_deepep_class_backend()). Every
        # rank therefore computes the same full shared output, and the
        # post-experts all_reduce sums it ep_size times. Pre-scale the per-token
        # routing weight by 1/ep_size to cancel this, mirroring DeepSeek-V2's
        # fused_shared_experts_scaling_factor pattern.
        scale = 1.0
        moe_ep_size = get_parallel().moe_ep_size
        if moe_ep_size > 1 and not is_deepep_class_backend():
            scale = 1.0 / float(moe_ep_size)
        # Only AITER fuses sigmoid + cast in-kernel; on CUDA keep the legacy
        # eager activation so the NVIDIA path behavior is unchanged.
        if not _use_aiter:
            return F.sigmoid(shared_logits) * scale, 1.0
        return shared_logits, scale

    def _shared_expert_scale(self) -> float:
        """1/ep_size pre-scale for the fused shared-expert routing weight.

        Mirrors the scaling applied in _get_shared_expert_weights; see that
        method for the allreduce-EP rationale.
        """
        moe_ep_size = get_parallel().moe_ep_size
        if moe_ep_size > 1 and not is_deepep_class_backend():
            return 1.0 / float(moe_ep_size)
        return 1.0

    def _append_shared_to_topk_output(
        self,
        topk_output: StandardTopKOutput,
        hidden_states: torch.Tensor,
    ) -> StandardTopKOutput:
        """Append shared expert ids and weights to topk output before fused MoE."""
        if not self.enable_shared_expert_fusion or self.shared_expert_gate is None:
            return topk_output

        from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
            fused_append_shared_experts_with_weights,
        )

        if _use_aiter and not self.shared_expert_gate_fp8:
            # HIP/aiter: fuse the shared_expert_gate GEMV + sigmoid + scale into
            # the append kernel, eliminating the standalone gate GEMM launch.
            # This subsumes the sigmoid-only fusion: there is no separate gate
            # GEMM and no _get_shared_expert_weights call on this path.
            fused_topk_ids, fused_topk_weights = (
                fused_append_shared_experts_with_weights(
                    topk_output.topk_ids,
                    topk_output.topk_weights,
                    None,
                    self.num_fused_shared_experts,
                    N=self.num_experts,
                    fuse_gate=True,
                    hidden_states=hidden_states,
                    gate_weight=self.shared_expert_gate.weight,
                    scale=self._shared_expert_scale(),
                )
            )
        else:
            # CUDA: _get_shared_expert_weights returns pre-activated weights
            # (sigmoid + scale already folded in) → legacy append, no fusion.
            shared = self._get_shared_expert_weights(hidden_states)
            if shared is None:
                return topk_output
            shared_weights, _ = shared
            fused_topk_ids, fused_topk_weights = (
                fused_append_shared_experts_with_weights(
                    topk_output.topk_ids,
                    topk_output.topk_weights,
                    shared_weights,
                    self.num_fused_shared_experts,
                    N=self.num_experts,
                )
            )
        return StandardTopKOutput(
            topk_weights=fused_topk_weights,
            topk_ids=fused_topk_ids,
            router_logits=topk_output.router_logits,
        )

    def _forward_shared_experts(
        self, hidden_states: torch.Tensor, apply_gate: bool = True
    ):
        shared_output = None
        if self.shared_expert is not None:
            shared_output = self.shared_expert(hidden_states)
            if self.shared_expert_gate is not None and apply_gate:
                if (
                    not self.shared_expert_gate_fp8
                    and use_intel_amx_backend(self.shared_expert_gate)
                ):
                    shared_output = torch.ops.sgl_kernel.fused_linear_sigmoid_mul(
                        hidden_states,
                        self.shared_expert_gate.weight,
                        self.shared_expert_gate.bias,
                        True,
                        shared_output,
                    )
                elif _is_hip:
                    from sglang.kernels.ops.moe.triton_sigmoid_gate_mul import (
                        sigmoid_gate_mul_broadcast,
                    )

                    if self.shared_expert_gate_fp8:
                        gate, _ = self.shared_expert_gate(hidden_states)
                    else:
                        gate = self.shared_expert_gate(hidden_states)
                    shared_output = sigmoid_gate_mul_broadcast(shared_output, gate)
                else:
                    if self.shared_expert_gate_fp8:
                        gate, _ = self.shared_expert_gate(hidden_states)
                    else:
                        gate = self.shared_expert_gate(hidden_states)
                    shared_output = F.sigmoid(gate) * shared_output

        return shared_output

    def _forward_deepep(self, hidden_states: torch.Tensor, forward_batch: ForwardBatch):
        enable_dual_stream = (
            is_npu()
            and envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            and forward_batch.forward_mode.is_cuda_graph()
        )
        enable_cuda_shared_overlap = (
            _is_cuda
            and envs.SGLANG_ENABLE_QWEN_DEEPEP_SHARED_OVERLAP.get()
            # Breakable CUDA graph joins side streams before the eager DeepEP
            # break, so this path cannot overlap the two expert computations.
            and not is_in_breakable_cuda_graph()
            and self.alt_stream is not None
            and self.shared_expert is not None
            and hidden_states.shape[0] > 0
        )
        shared_output = None
        if hidden_states.shape[0] > 0:
            # router_logits: (num_tokens, n_experts)
            router_logits = self._forward_router_logits(hidden_states)
            if enable_dual_stream:
                shared_output = shared_expert_on_independent_stream(
                    hidden_states.clone(), self._forward_shared_experts
                )
            elif enable_cuda_shared_overlap:
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)
                with torch.cuda.stream(self.alt_stream), _gemv_scratch_slot(1):
                    shared_output = self._forward_shared_experts(hidden_states)
                    shared_output.record_stream(self.alt_stream)
                    shared_event = self.alt_stream.record_event()
            else:
                shared_output = self._forward_shared_experts(hidden_states)
            topk_output = self.topk(
                hidden_states,
                router_logits,
                num_token_non_padded=forward_batch.num_token_non_padded,
                expert_location_dispatch_info=(
                    ExpertLocationDispatchInfo.init_new(
                        layer_id=self.layer_id,
                    )
                    if not self.is_nextn
                    else None
                ),
            )
        else:
            topk_output = self.topk.empty_topk_output(hidden_states.device)
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )
        if enable_dual_stream:
            wait_share_stream()
        elif enable_cuda_shared_overlap:
            torch.cuda.current_stream().wait_event(shared_event)

        if shared_output is not None:
            final_hidden_states.add_(shared_output)

        return final_hidden_states

    def _shared_gate_early_ok(
        self, hidden_states: torch.Tensor, use_fused_gate: bool
    ) -> bool:
        """Whether the shared-expert join can be deferred to the HC combine.

        Decode widths only. The HC apply that absorbs the join is itself
        decode-only, so at prefill width deferring would buy nothing and would
        pin a [tokens, hidden] tensor per layer until that layer's next MoE
        forward -- 2 GB across the 48 layers at an 8k prefill chunk, which is
        more than the W4 profile's headroom.
        """
        return bool(
            _SHARED_GATE_EARLY
            and use_fused_gate
            and self.shared_expert is not None
            and 0 < hidden_states.shape[0] <= _SHARED_GATE_EARLY_MAX_ROWS
            and self.tp_size == 1
            and get_moe_a2a_backend().is_none()
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
        )

    def _shared_expert_gate_early(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self._early_gate_value = shared_expert_gate_sigmoid(
            hidden_states, self.shared_expert_gate.weight.squeeze()
        )
        return self._early_gate_value

    def _forward_router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate_base = getattr(self.gate, "base", self.gate)
        weight = getattr(gate_base, "weight", None)
        bias = getattr(gate_base, "bias", None)
        if (
            self._router_gemv_enabled
            and weight is not None
            and hidden_states.dim() == 2
            and 1 <= hidden_states.shape[0] <= 16
            and hidden_states.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and hidden_states.shape[1] % 128 == 0
            and weight.shape[0] % 32 == 0
            and weight.shape[1] == hidden_states.shape[1]
            and hidden_states.is_contiguous()
            and weight.is_contiguous()
            and (
                bias is None
                or (bias.dtype == torch.bfloat16 and bias.is_contiguous())
            )
        ):
            # Tuned skinny BF16 GEMV (split-K, M<=16); bf16 logits like the
            # ReplicatedLinear path. The bias-free case is the only one here.
            if bias is None:
                from sglang.srt.layers.quantization.w8a16_gemv import bf16_gemv

                out = bf16_gemv(hidden_states, weight)
            else:
                from sglang.srt.layers.moe.router_gemv import router_gemv

                out = router_gemv(hidden_states, weight, bias)
            if getattr(self.gate, "_has_loop_lora", False):
                self.gate.apply_lora_inplace_(hidden_states, out)
            return out
        router_logits, _ = self.gate(hidden_states)
        return router_logits

    def _sm120_shared_expert_ok(self, hidden_states: torch.Tensor) -> bool:
        if (
            not _SM120_SHARED_EXPERT_CUDA
            or getattr(self, "_loop_disable_sub5ms", False)
            or getattr(self, "_loop_disable_sm120_shared_expert", False)
            or self.is_nextn
            or self.shared_expert is None
            or self.tp_size != 1
            or self.shared_expert._enable_silu_fp4_quant_fusion
            or getattr(self.shared_expert.gate_up_proj, "_has_loop_lora", False)
            or getattr(self.shared_expert.down_proj, "_has_loop_lora", False)
            or not isinstance(hidden_states, torch.Tensor)
            or hidden_states.dim() != 2
            or not (1 <= hidden_states.shape[0] <= 16)
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.is_contiguous()
        ):
            return False
        cached = getattr(self, "_sm120_se_ok_cached", None)
        if cached is not None:
            return cached
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

        gu = self.shared_expert.gate_up_proj
        dn = self.shared_expert.down_proj
        gu_w = gu.weight.t()
        dn_w = dn.weight.t()
        inter_size = gu_w.shape[0] // 2
        ok = (
            _gateup_fused_layer_ok(gu)
            and getattr(dn, "bias", None) is None
            and isinstance(getattr(dn, "quant_method", None), Fp8LinearMethod)
            and not dn.quant_method.block_quant
            and not dn.quant_method.use_marlin
            and not dn.quant_method.use_mxfp8
            and gu_w.is_contiguous()
            and dn_w.is_contiguous()
            and gu_w.shape[1] == 2560
            and gu_w.shape[0] == 2 * inter_size
            and inter_size > 0
            and (inter_size % 64) == 0
            and dn_w.shape == (2560, inter_size)
        )
        self._sm120_se_ok_cached = ok
        return ok

    def _maybe_build_sm120_se_lowbit(self) -> None:
        if (
            not _SM120_SE_LOWBIT
            or getattr(self, "_sm120_se_lowbit_built", False)
            or getattr(self, "_loop_disable_sub5ms", False)
            or getattr(self, "_loop_disable_sm120_shared_expert", False)
            or self.is_nextn
            or self.shared_expert is None
            or self.tp_size != 1
            or self.shared_expert._enable_silu_fp4_quant_fusion
            or getattr(self.shared_expert.gate_up_proj, "_has_loop_lora", False)
            or getattr(self.shared_expert.down_proj, "_has_loop_lora", False)
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

        gu = self.shared_expert.gate_up_proj
        dn = self.shared_expert.down_proj
        if not (
            _gateup_fused_layer_ok(gu)
            and getattr(dn, "bias", None) is None
            and isinstance(getattr(dn, "quant_method", None), Fp8LinearMethod)
            and not dn.quant_method.block_quant
            and not dn.quant_method.use_marlin
            and not dn.quant_method.use_mxfp8
        ):
            self._sm120_se_lowbit_built = True
            self._sm120_se_lowbit_pack = None
            return
        gu_w = gu.weight.t()
        dn_w = dn.weight.t()
        inter_size = gu_w.shape[0] // 2
        if not (
            gu_w.is_cuda
            and gu_w.is_contiguous()
            and dn_w.is_contiguous()
            and gu_w.shape[1] == 2560
            and gu_w.shape[0] == 2 * inter_size
            and inter_size > 0
            and (inter_size % 64) == 0
            and dn_w.shape == (2560, inter_size)
        ):
            self._sm120_se_lowbit_built = True
            self._sm120_se_lowbit_pack = None
            return
        if _SM120_SE_LOWBIT == "mxfp6":
            from sglang.srt.layers.quantization.sm120_mxfp6 import pack_mxfp6_e2m3

            gu_q4, gu_q2, gu_sf = pack_mxfp6_e2m3(gu_w, scale_fp8=gu.weight_scale)
            dn_q4, dn_q2, dn_sf = pack_mxfp6_e2m3(dn_w, scale_fp8=dn.weight_scale)
            self._sm120_se_lowbit_pack = (
                "mxfp6", gu_q4, gu_q2, gu_sf, dn_q4, dn_q2, dn_sf
            )
        else:
            from sglang.srt.layers.quantization.hb_1k_kernels import (
                quantize_nvfp4_mse_per_channel,
            )

            def _fp8_to_bf16(w, s):
                s1 = s.reshape(-1).float()
                wf = w.float()
                return (wf * s1[0] if s1.numel() == 1 else wf * s1[:, None]).to(torch.bfloat16)

            gu_q, gu_bs, gu_gs = quantize_nvfp4_mse_per_channel(_fp8_to_bf16(gu_w, gu.weight_scale))
            dn_q, dn_bs, dn_gs = quantize_nvfp4_mse_per_channel(_fp8_to_bf16(dn_w, dn.weight_scale))
            self._sm120_se_lowbit_pack = (
                _SM120_SE_LOWBIT, gu_q, gu_bs, gu_gs, dn_q, dn_bs, dn_gs
            )
        self._sm120_se_lowbit_built = True
        global _LOGGED_SM120_SE_LOWBIT
        if not _LOGGED_SM120_SE_LOWBIT:
            _LOGGED_SM120_SE_LOWBIT = True
            logger.info(
                "[hb-v5-4ms] SM120 Shared Expert %s pack active (I=%d, K=2560)",
                _SM120_SE_LOWBIT,
                inter_size,
            )

    def _forward_router_experts(self, hidden_states: torch.Tensor):
        if (
            self.is_nextn
            and not self.enable_shared_expert_fusion
            and hidden_states.is_cuda
            and hidden_states.shape == (1, 2560)
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and getattr(self.gate, "bias", None) is None
            and getattr(self.gate, "weight", None) is not None
            and self.gate.weight.shape == (512, 2560)
            and self.gate.weight.dtype == torch.bfloat16
            and self.gate.weight.is_contiguous()
            and getattr(getattr(self.topk, "topk_config", None), "top_k", 0) == 10
        ):
            from sglang.srt.speculative.sm120_draft_fast import (
                DRAFT_ROUTER_RPC,
                SM120_DRAFT_PDL,
                SM120_DRAFT_ROUTER,
                load_sm120_draft_fast,
            )

            if SM120_DRAFT_ROUTER:
                ext = load_sm120_draft_fast()
                if ext is not None:
                    dev = hidden_states.device
                    router_logits = torch.empty((1, 512), dtype=torch.float32, device=dev)
                    topk_weights = torch.empty((1, 10), dtype=torch.float32, device=dev)
                    topk_ids = torch.empty((1, 10), dtype=torch.int32, device=dev)
                    renorm = bool(getattr(self.topk.topk_config, "renormalize", False))
                    ext.run_router_topk_m1(
                        hidden_states,
                        self.gate.weight,
                        router_logits,
                        topk_weights,
                        topk_ids,
                        DRAFT_ROUTER_RPC,
                        renorm,
                        SM120_DRAFT_PDL,
                    )
                    topk_output = StandardTopKOutput(
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        router_logits=router_logits,
                    )
                    return self.experts(hidden_states, topk_output)
        if (
            _SM120_FUSED_ROUTER
            and not getattr(self, "_loop_disable_sub5ms", False)
            and not getattr(self.gate, "_has_loop_lora", False)
            and not self.is_nextn
            and not self.enable_shared_expert_fusion
            and hidden_states.dim() == 2
            and 1 <= hidden_states.shape[0] <= 32
            and hidden_states.shape[1] == 2560
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and getattr(self.gate, "bias", None) is None
            and getattr(self.gate, "weight", None) is not None
            and self.gate.weight.shape == (512, 2560)
            and self.gate.weight.dtype == torch.bfloat16
            and self.gate.weight.is_contiguous()
            and getattr(self.topk.topk_config, "top_k", 0) == 10
            and getattr(self.topk.topk_config, "renormalize", False)
            and getattr(self.topk.topk_config, "correction_bias", None) is None
            and not getattr(self.topk.topk_config, "use_grouped_topk", False)
        ):
            from sglang.srt.layers.quantization import sm120_decode_kernels as _dk
            from sglang.srt.speculative.vt_kernels import (
                active_batch_size,
                active_lengths,
            )

            vt_lens = active_lengths()
            vt_bs = active_batch_size() if vt_lens is not None else 1
            res = _dk.sm120_fused_router_top10(
                hidden_states, self.gate.weight, vt_lens=vt_lens, vt_batch_size=vt_bs
            )
            if res is not None:
                global _LOGGED_SM120_FUSED_ROUTER
                if not _LOGGED_SM120_FUSED_ROUTER and not torch.cuda.is_current_stream_capturing():
                    _LOGGED_SM120_FUSED_ROUTER = True
                    logger.info(
                        "[hb-v5-4ms] SM120 1-Launch Fused Router BF16 GEMV + Top-10 + VT MaskTail active"
                    )
                topk_weights, topk_ids = res
                if vt_lens is not None:
                    topk_ids._hb_vt_masked = True
                router_logits_ws = _dk._get_router_ws(hidden_states.device)[1][: hidden_states.shape[0]]
                topk_output = StandardTopKOutput(topk_weights, topk_ids, router_logits_ws)
                return self.experts(hidden_states, topk_output)

        # router_logits: (num_tokens, n_experts)
        router_logits = self._forward_router_logits(hidden_states)
        if (
            _SM120_ROUTER_SOFTMAX_CUDA
            and not getattr(self, "_loop_disable_sub5ms", False)
            and not self.is_nextn
            and not self.enable_shared_expert_fusion
            and router_logits.dim() == 2
            and 1 <= router_logits.shape[0] <= 32
            and router_logits.shape[1] == 512
            and router_logits.dtype == torch.bfloat16
            and router_logits.is_contiguous()
            and getattr(self.topk.topk_config, "top_k", 0) == 10
            and getattr(self.topk.topk_config, "renormalize", False)
            and getattr(self.topk.topk_config, "correction_bias", None) is None
            and not getattr(self.topk.topk_config, "use_grouped_topk", False)
        ):
            from sglang.srt.layers.quantization import sm120_decode_kernels as _dk
            from sglang.srt.speculative.vt_kernels import (
                active_batch_size,
                active_lengths,
            )

            vt_lens = active_lengths()
            vt_bs = active_batch_size() if vt_lens is not None else 1
            res = _dk.sm120_router_softmax_top10_vt(
                router_logits, vt_lens=vt_lens, vt_batch_size=vt_bs
            )
            if res is not None:
                global _LOGGED_SM120_ROUTER
                if not _LOGGED_SM120_ROUTER and not torch.cuda.is_current_stream_capturing():
                    _LOGGED_SM120_ROUTER = True
                    logger.info(
                        "[hb-v4-sub5ms] SM120 CUDA parallel router softmax top-10 + VT MaskTail active"
                    )
                topk_weights, topk_ids = res
                if vt_lens is not None:
                    topk_ids._hb_vt_masked = True
                topk_output = StandardTopKOutput(topk_weights, topk_ids, router_logits)
                return self.experts(hidden_states, topk_output)

        topk_output = self.topk(hidden_states, router_logits)
        if self.enable_shared_expert_fusion and TopKOutputChecker.format_is_standard(
            topk_output
        ):
            topk_output = self._append_shared_to_topk_output(topk_output, hidden_states)
        return self.experts(hidden_states, topk_output)

    def forward_normal_dual_stream(
        self,
        hidden_states: torch.Tensor,
        use_fused_gate: bool = False,
        gate_early: bool = False,
    ) -> torch.Tensor:
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)
        use_sm120_se = self._sm120_shared_expert_ok(hidden_states)
        sgate_w_fused = (
            self.shared_expert_gate.weight.squeeze()
            if (
                use_sm120_se
                and gate_early
                and self.shared_expert_gate is not None
                and not self.shared_expert_gate_fp8
                and self.shared_expert_gate.weight.dtype == torch.bfloat16
                and self.shared_expert_gate.weight.is_contiguous()
            )
            else None
        )
        # R6: after the fork, so the routed experts on the alt stream do not
        # wait for it; the shared expert next to it is the shorter branch.
        if gate_early and sgate_w_fused is None:
            self._shared_expert_gate_early(hidden_states)
        # When routed experts run with inplace=False, neither stream mutates
        # hidden_states, so the per-layer D2D clone is bit-identically redundant.
        if (
            _SKIP_MOE_SHARED_CLONE
            and self.shared_expert is not None
            and not getattr(getattr(self.experts, "moe_runner_config", None), "inplace", True)
        ):
            global _LOGGED_SKIP_SHARED_CLONE
            if not _LOGGED_SKIP_SHARED_CLONE and not torch.cuda.is_current_stream_capturing():
                _LOGGED_SKIP_SHARED_CLONE = True
                logger.info(
                    "[hb-normal-exact] Skipping redundant hidden_states.clone() in MoE dual-stream (inplace=False)"
                )
            shared_in = hidden_states
        else:
            shared_in = hidden_states.clone() if self.shared_expert is not None else None
        if use_sm120_se:
            from sglang.srt.layers.quantization import sm120_decode_kernels as _dk

            if _SM120_SE_LOWBIT and not getattr(self, "_sm120_se_lowbit_built", False):
                self._maybe_build_sm120_se_lowbit()
            se_pack = getattr(self, "_sm120_se_lowbit_pack", None)
            if se_pack is not None and se_pack[0] == "mxfp6":
                _, gu_q4, gu_q2, gu_sf, dn_q4, dn_q2, dn_sf = se_pack
                mid, sgo = _dk.sm120_shared_gate_up_mxfp6_silu_sgate(
                    shared_in, gu_q4, gu_q2, gu_sf, sgate_w=sgate_w_fused
                )
                if sgate_w_fused is not None:
                    self._early_gate_value = sgo
                shared_output = _dk.sm120_mxfp6_gemv(
                    mid, dn_q4, dn_q2, dn_sf, warps_k=5
                )
            elif (
                se_pack is not None
                and se_pack[0] == "nvfp4_1k"
                and shared_in.shape[0] <= 16
                and not (
                    os.environ.get("SGLANG_SM120_MOE_PERSISTENT", "0").lower()
                    in ("1", "true", "yes", "on")
                    or os.environ.get("SGLANG_SM120_GREEN_CTX", "0").lower()
                    in ("1", "true", "yes", "on")
                )
            ):
                _, gu_q, gu_bs, gu_gs, dn_q, dn_bs, dn_gs = se_pack
                shared_output, sgo = _dk.sm120_se_fused_nvfp4(
                    shared_in, gu_q, gu_bs, gu_gs, dn_q, dn_bs, dn_gs, sgate_w=sgate_w_fused
                )
                if sgate_w_fused is not None:
                    self._early_gate_value = sgo
            elif se_pack is not None and se_pack[0] in ("nvfp4", "nvfp4_1k"):
                _, gu_q, gu_bs, gu_gs, dn_q, dn_bs, dn_gs = se_pack
                mid, sgo = _dk.sm120_shared_gate_up_nvfp4_silu_sgate(
                    shared_in, gu_q, gu_bs, gu_gs, sgate_w=sgate_w_fused
                )
                if sgate_w_fused is not None:
                    self._early_gate_value = sgo
                shared_output = _dk.sm120_nvfp4_gemv_k64(
                    mid, dn_q, dn_bs, dn_gs, warps_k=5
                )
            else:
                global _LOGGED_SM120_SHARED
                if not _LOGGED_SM120_SHARED and not torch.cuda.is_current_stream_capturing():
                    _LOGGED_SM120_SHARED = True
                    logger.info(
                        "[hb-v4-sub5ms] SM120 CUDA 2-launch Shared Expert (gate_up+exact_BF16_SiLU+sgate + down) active"
                    )
                mid, sgo = _dk.sm120_shared_gate_up_silu_sgate(
                    shared_in,
                    self.shared_expert.gate_up_proj.weight.t(),
                    self.shared_expert.gate_up_proj.weight_scale,
                    sgate_w=sgate_w_fused,
                )
                if sgate_w_fused is not None:
                    self._early_gate_value = sgo
                shared_output = _dk.sm120_fp8_gemv(
                    mid,
                    self.shared_expert.down_proj.weight.t(),
                    self.shared_expert.down_proj.weight_scale,
                    warps_k=5,
                )
            if self.shared_expert_gate is not None and not use_fused_gate:
                if self.shared_expert_gate_fp8:
                    gate, _ = self.shared_expert_gate(shared_in)
                else:
                    gate = self.shared_expert_gate(shared_in)
                shared_output = F.sigmoid(gate) * shared_output
        else:
            shared_output = (
                self._forward_shared_experts(
                    shared_in, apply_gate=not use_fused_gate
                )
                if self.shared_expert is not None
                else None
            )

        # ===== TO BE REFACTORED ====
        # Shared-add overlap (SGLANG_OPT_LORA_SHARED_ADD_OVERLAP): hand the add to the LoRA
        # MoE dispatch so it overlaps the down-LoRA shrink on the alt stream.
        staged = False
        if shared_output is not None and _SGLANG_EXPERIMENTAL_LORA_OPTI:
            from sglang.srt.lora.trtllm_lora_temp.shared_add_overlap import (
                shared_add_overlap_enabled,
                stage_shared_expert_add,
                unstage_shared_expert_add,
            )

            if shared_add_overlap_enabled():
                stage_shared_expert_add(shared_output, current_stream)
                staged = True
        # ===== END TO BE REFACTORED ====

        with torch.cuda.stream(self.alt_stream), _gemv_scratch_slot(1):
            router_output = self._forward_router_experts(hidden_states)

        current_stream.wait_stream(self.alt_stream)

        if staged and unstage_shared_expert_add() is None:
            # The dispatch consumed the staging (add already enqueued); skip the caller's add.
            shared_output = None

        return router_output, shared_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        # Never let a previous call's deferred join be picked up by mistake.
        self._pending_shared_join = None
        if (
            _SM120_SE_LOWBIT
            and not getattr(self, "_sm120_se_lowbit_built", False)
            and hidden_states.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            self._maybe_build_sm120_se_lowbit()

        if get_moe_a2a_backend().is_deepep() or get_moe_a2a_backend().is_mori():
            return self._forward_deepep(hidden_states, forward_batch)

        use_fused_gate = (
            self.shared_expert_gate is not None
            and not self.shared_expert_gate_fp8
            and not use_intel_amx_backend(self.shared_expert_gate)
            and not is_npu()
        )
        # R6 (SGLANG_SHARED_GATE_EARLY): the shared-expert gate depends only on
        # the MoE input, so it can be computed alongside the shared expert and
        # the join handed to the caller's HC combine. `_shared_gate_early_ok`
        # only decides *whether*; the launch itself has to sit inside the
        # parallel region, or the alt stream waits on it.
        gate_early = self._shared_gate_early_ok(hidden_states, use_fused_gate)

        if hidden_states.shape[0] == 0:
            # M=0 guard for idle DP ranks: skip shared_experts and gate
            # (which crash on empty tensors in FP4 GEMM), but still call
            # self.experts() to participate in alltoall collective.
            shared_output = None
            topk_output = self.topk.empty_topk_output(hidden_states.device)
            final_hidden_states = self.experts(hidden_states, topk_output)
        elif (
            self.alt_stream is not None
            and get_is_capture_mode()
            and not torch.compiler.is_compiling()
        ):
            final_hidden_states, shared_output = self.forward_normal_dual_stream(
                hidden_states,
                use_fused_gate=use_fused_gate,
                gate_early=gate_early,
            )
        else:
            if gate_early:
                self._shared_expert_gate_early(hidden_states)
            shared_output = self._forward_shared_experts(
                hidden_states, apply_gate=not use_fused_gate
            )
            final_hidden_states = self._forward_router_experts(hidden_states)

        early_gate = self._early_gate_value if gate_early else None
        if shared_output is not None and early_gate is not None:
            # Deferred: the caller (Qwen4Exp decoder layer) folds
            # `final + gate * shared` into the HC combine's apply stage.
            self._pending_shared_join = (shared_output, early_gate)
        elif shared_output is not None:
            if use_fused_gate:
                fused_gate_sigmoid_mul_add(
                    hidden_states,
                    self.shared_expert_gate.weight.squeeze(),
                    shared_output,
                    final_hidden_states,
                )
            else:
                final_hidden_states += shared_output
        if (
            self.tp_size > 1
            and not should_skip_post_experts_all_reduce(
                is_tp_path=True,
            )
            and not get_moe_a2a_backend().is_flashinfer()
        ):
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)

        # Debug removed - was causing issues during CUDA graph capture

        return final_hidden_states.view(num_tokens, hidden_dim)


class Qwen2MoeAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        rope_theta: float = 10000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        max_position_embeddings: int = 8192,
        qkv_bias: int = True,
        quant_config: Optional[QuantizationConfig] = None,
        dual_chunk_attention_config: Optional[dict[str, Any]] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size

        attn_tp_rank = get_parallel().attn_tp_rank
        attn_tp_size = get_parallel().attn_tp_size

        self.total_num_heads = num_heads
        assert self.total_num_heads % attn_tp_size == 0
        self.num_heads = self.total_num_heads // attn_tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= attn_tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % attn_tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert attn_tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // attn_tp_size)
        self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            tp_rank=attn_tp_rank,
            tp_size=attn_tp_size,
            prefix=add_prefix("qkv_proj", prefix),
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            tp_rank=attn_tp_rank,
            tp_size=attn_tp_size,
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            dual_chunk_attention_config=dual_chunk_attention_config,
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output


class Qwen2MoeDecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        start_layer: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.start_layer = start_layer
        rope_theta, rope_scaling = get_rope_config(config)
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        qkv_bias = getattr(config, "qkv_bias", True)
        dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        self.self_attn = Qwen2MoeAttention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            layer_id=layer_id,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            dual_chunk_attention_config=dual_chunk_attention_config,
            qkv_bias=qkv_bias,
            prefix=add_prefix("self_attn", prefix),
        )

        self.layer_id = layer_id

        self.attn_tp_size = get_parallel().attn_tp_size
        self.attn_tp_rank = get_parallel().attn_tp_rank

        # Qwen2MoE all layers are sparse and have no nextn now
        self.is_layer_sparse = True
        is_previous_layer_sparse = True
        is_next_layer_sparse = True

        self.layer_scatter_modes = LayerScatterModes.init_new(
            layer_id=layer_id,
            num_layers=config.num_hidden_layers,
            is_layer_sparse=self.is_layer_sparse,
            is_previous_layer_sparse=is_previous_layer_sparse,
            is_next_layer_sparse=is_next_layer_sparse,
        )

        if self.is_layer_sparse:
            self.mlp = Qwen2MoeSparseMoeBlock(
                layer_id=layer_id,
                config=config,
                quant_config=quant_config,
                alt_stream=alt_stream,
                prefix=add_prefix("mlp", prefix),
            )
        else:
            self.mlp = Qwen2MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.layer_communicator = LayerCommunicator(
            layer_scatter_modes=self.layer_scatter_modes,
            input_layernorm=self.input_layernorm,
            post_attention_layernorm=self.post_attention_layernorm,
            allow_reduce_scatter=True,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
        captured_last_layer_outputs: Optional[List[torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        hidden_states, residual = (
            self.layer_communicator.prepare_attn_and_capture_last_layer_outputs(
                hidden_states,
                residual,
                forward_batch,
                captured_last_layer_outputs=captured_last_layer_outputs,
                **kwargs,
            )
        )

        if hidden_states.shape[0] != 0:
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )

        hidden_states, residual = self.layer_communicator.prepare_mlp(
            hidden_states, residual, forward_batch
        )

        # For DP with padding, reduce scatter can be used instead of all-reduce.
        mlp_reduce_scatter = self.layer_communicator.should_use_reduce_scatter(
            forward_batch
        )

        with get_forward().scoped(mlp_reduce_scatter=mlp_reduce_scatter):
            hidden_states = self.mlp(hidden_states, forward_batch)

        hidden_states, residual = self.layer_communicator.postprocess_layer(
            hidden_states, residual, forward_batch
        )

        return hidden_states, residual


class Qwen2MoeModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = Qwen2MoeDecoderLayer,
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.pp_group = get_pp_group()

        self.moe_dp_size = get_parallel().moe_dp_size
        self.attn_cp_size = get_parallel().attn_cp_size

        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                use_attn_tp_group=is_dp_attention_enabled(),
                quant_config=quant_config,
                prefix=add_prefix("embed_tokens", prefix),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Use the provided decoder layer type or default to Qwen2MoeDecoderLayer
        decoder_layer_type = decoder_layer_type or Qwen2MoeDecoderLayer
        pp_start_layer, _ = get_pp_indices(
            config.num_hidden_layers,
            self.pp_group.rank_in_group,
            self.pp_group.world_size,
        )
        self.layers, self.start_layer, self.end_layer = make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: decoder_layer_type(
                layer_id=idx,
                start_layer=pp_start_layer,
                config=config,
                quant_config=quant_config,
                prefix=prefix,
                alt_stream=alt_stream,
            ),
            pp_rank=self.pp_group.rank_in_group,
            pp_size=self.pp_group.world_size,
            prefix=add_prefix("layers", prefix),
        )
        if self.pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer(return_tuple=True)

        # For EAGLE3 support
        self.layers_to_capture = []

    def set_eagle3_layers_to_capture(self, layers_to_capture: List[int]):
        self.layers_to_capture = layers_to_capture
        for layer_id in self.layers_to_capture:
            setattr(self.layers[layer_id], "_is_layer_to_capture", True)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            residual = None
        else:
            assert pp_proxy_tensors is not None
            hidden_states = pp_proxy_tensors["hidden_states"]
            residual = pp_proxy_tensors["residual"]

        if (
            is_prefill_context_parallel_enabled()
            and not is_cp_v2_active(forward_batch)
            and forward_batch.forward_mode.is_context_parallel_extend()
            and forward_batch.attn_cp_metadata is not None
        ):
            if self.pp_group.is_first_rank:
                hidden_states = cp_split_and_rebuild_data(forward_batch, hidden_states)
            positions = cp_split_and_rebuild_position(forward_batch, positions)

        aux_hidden_states = []
        if forward_batch.can_run_tbo:
            hidden_states, residual = model_forward_maybe_tbo(
                layers=self.layers,
                enable_tbo=True,
                input_data_scatter_mode=ScatterMode.model_input_output(),
                positions=positions,
                forward_batch=forward_batch,
                hidden_states=hidden_states,
                residual=residual,
            )
        else:
            for i in range(self.start_layer, self.end_layer):
                ctx = (
                    nullcontext()
                    if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                    else get_global_expert_distribution_recorder().with_current_layer(i)
                )
                with ctx:
                    layer = self.layers[i]
                    hidden_states, residual = layer(
                        positions,
                        hidden_states,
                        forward_batch,
                        residual,
                        captured_last_layer_outputs=(
                            aux_hidden_states
                            if getattr(layer, "_is_layer_to_capture", False)
                            else None
                        ),
                    )

        if not self.pp_group.is_last_rank:
            if (
                hidden_states is not None
                and hasattr(hidden_states, "_sglang_needs_allreduce_fusion")
                and hidden_states._sglang_needs_allreduce_fusion
            ):
                if get_parallel().moe_ep_size > 1:
                    hidden_states = moe_expert_parallel_all_reduce(hidden_states)
                if get_parallel().moe_tp_size > 1:
                    hidden_states = moe_tensor_model_parallel_all_reduce(hidden_states)
                hidden_states._sglang_needs_allreduce_fusion = False
            return PPProxyTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                }
            )
        else:
            if hidden_states.shape[0] != 0:
                if residual is None:
                    hidden_states = self.norm(hidden_states)
                else:
                    hidden_states, _ = self.norm(hidden_states, residual)

        if (
            self.pp_group.is_last_rank
            and not is_cp_v2_active(forward_batch)
            and is_prefill_context_parallel_enabled()
            and forward_batch.forward_mode.is_context_parallel_extend()
            and forward_batch.attn_cp_metadata is not None
        ):
            hidden_states = cp_all_gather_rerange_output(
                hidden_states,
                self.attn_cp_size,
                forward_batch,
                torch.cuda.current_stream(),
            )

        if len(aux_hidden_states) == 0:
            return hidden_states

        return hidden_states, aux_hidden_states


class Qwen2MoeForCausalLM(nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.pp_group = get_pp_group()
        self.config = config
        self.quant_config = quant_config
        alt_stream = get_stream("alt") if _is_cuda else None
        self.model = Qwen2MoeModel(
            config,
            quant_config,
            prefix=add_prefix("model", prefix),
            alt_stream=alt_stream,
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=get_parallel().config.enable_dp_lm_head,
        )
        self.logits_processor = LogitsProcessor(config)
        # For EAGLE3 support
        self.capture_aux_hidden_states = False

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        with forward_batch_context(forward_batch):
            hidden_states = self.model(
                input_ids,
                positions,
                forward_batch,
                input_embeds,
                pp_proxy_tensors=pp_proxy_tensors,
            )
            aux_hidden_states = None
            if self.capture_aux_hidden_states:
                hidden_states, aux_hidden_states = hidden_states
            if self.pp_group.is_last_rank:
                return self.logits_processor(
                    input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
                )
            else:
                return hidden_states

    @torch.no_grad()
    def forward_split_prefill(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        split_interval: Tuple[int, int],  # [start, end) 0-based
        input_embeds: torch.Tensor = None,
    ):
        with forward_batch_context(forward_batch):
            start, end = split_interval
            # embed
            if start == 0:
                if input_embeds is None:
                    forward_batch.hidden_states = self.model.embed_tokens(input_ids)
                else:
                    forward_batch.hidden_states = input_embeds

            # decoder layer
            for i in range(start, end):
                with get_global_expert_distribution_recorder().with_current_layer(i):
                    layer = self.model.layers[i]
                    forward_batch.hidden_states, forward_batch.residual = layer(
                        positions,
                        forward_batch.hidden_states,
                        forward_batch,
                        forward_batch.residual,
                    )

            if end == self.model.config.num_hidden_layers:
                # norm
                hidden_states, _ = self.model.norm(
                    forward_batch.hidden_states, forward_batch.residual
                )
                forward_batch.hidden_states = hidden_states
                # logits process
                result = self.logits_processor(
                    input_ids, forward_batch.hidden_states, self.lm_head, forward_batch
                )
            else:
                result = None

            return result

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and hasattr(self.model, "start_layer")
                and (
                    layer_id < self.model.start_layer
                    or layer_id >= self.model.end_layer
                )
            ):
                continue
            if "rotary_emb.inv_freq" in name:
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if "mlp.experts" in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name not in params_dict:
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    if name not in params_dict:
                        continue

                    if name in params_dict.keys():
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(f"Parameter {name} not found in params_dict")

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=None,
        )

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        if not self.pp_group.is_last_rank:
            return

        self.capture_aux_hidden_states = True
        if layer_ids is None:
            num_layers = self.config.num_hidden_layers
            self.model.set_eagle3_layers_to_capture(
                [
                    2,
                    num_layers // 2,
                    num_layers - 3,
                ]
            )  # Specific layers for EAGLE3 support
        else:
            self.model.set_eagle3_layers_to_capture([val + 1 for val in layer_ids])


EntryClass = Qwen2MoeForCausalLM
