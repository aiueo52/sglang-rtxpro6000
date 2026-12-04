# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

"""FlashInfer CUTLASS MoE fused funcs.

This module owns the FlashInfer ``cutlass_fused_moe`` calls used by the
unquantized, ModelOpt FP8, ModelOpt NVFP4, and MXFP4 MoE paths.
Quantization methods prepare a small quant_info payload and route through
``MoeRunner``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

logger = logging.getLogger(__name__)
_MOE_LOWM_TACTIC = os.environ.get("SGLANG_MOE_LOWM_TACTIC", "1") == "1"
_SKIP_REDUNDANT_VT_MASK = os.environ.get("SGLANG_SKIP_REDUNDANT_VT_MASK", "1") == "1"
_LOGGED_LOWM_TACTIC = False
_LOGGED_SKIP_VT_MASK = False
_SM120_CACHE: dict[int, bool] = {}


def _is_sm120(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM120_CACHE.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_capability(idx) == (12, 0)
        _SM120_CACHE[idx] = cached
    return cached

from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant
from sglang.srt.distributed import get_tp_group
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    register_fused_func,
)
from sglang.srt.layers.moe.prune_singleton import maybe_prune_singleton_routes
from sglang.srt.layers.moe import oea_prologue
from sglang.srt.speculative.vt_policy import vt_tau
from sglang.srt.utils import is_flashinfer_available
from sglang.srt.utils.common import next_power_of_2

_VT_ENABLED = vt_tau() > 0

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
        FlashinferDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )


@dataclass
class FlashInferCutlassMoeQuantInfo(MoeQuantInfo):
    """Payload for FlashInfer CUTLASS fused MoE.

    ``quant_type`` selects the input/weight conventions:
      - ``"bf16"``: unquantized weights, BF16/FP16 input, no quant scales.
      - ``"fp8"``: FP8 weights, FP8-quantized input, per-tensor scales.
      - ``"fp4"``: NVFP4 packed weights and optional NVFP4 packed input.
    """

    quant_type: str
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    quant_scales: Optional[list[torch.Tensor]] = None
    output_dtype: Optional[torch.dtype] = None
    moe_tp_size: int = 1
    moe_tp_rank: int = 0
    moe_ep_size: int = 1
    moe_ep_rank: int = 0
    apply_routed_scaling_factor: bool = True
    expert_tier: object = None


@dataclass
class FlashInferCutlassMxfp4MoeQuantInfo(MoeQuantInfo):
    """Quantization payload for CUTLASS MXFP4 MoE.

    SM90 consumes W4A16-interleaved weights and scales. SM120 consumes packed
    MXFP4 weights and block-interleaved scales with MXFP8 activations.
    """

    # SM90 weights are interleaved; SM120 weights remain checkpoint-packed.
    w13_weight: torch.Tensor  # [E, 2*N, K/2]
    w2_weight: torch.Tensor  # [E, K, N/2]

    # E8M0 block scales in the layout selected by the quantization method.
    w13_weight_scale: torch.Tensor  # [E, 2*N, K/32]
    w2_weight_scale: torch.Tensor  # [E, K, N/32]

    # A non-None global scale selects the SM120 MXFP8 activation path.
    mxfp4_weight_global_scale: Optional[torch.Tensor] = None

    # Per-expert bias. GPT-OSS has both; DSv4 leaves both None.
    w13_bias: Optional[torch.Tensor] = None  # bf16 [E, 2*N]
    w2_bias: Optional[torch.Tensor] = None  # bf16 [E, K]

    # Optional per-expert SwiGLU overrides, fp32 [E].
    swiglu_alpha: Optional[torch.Tensor] = None
    swiglu_beta: Optional[torch.Tensor] = None
    swiglu_limit: Optional[torch.Tensor] = None

    # TP/EP topology (forwarded to the FlashInfer kernel)
    moe_tp_size: int = 1
    moe_tp_rank: int = 0
    moe_ep_size: int = 1
    moe_ep_rank: int = 0

    # GPT-OSS pads its input hidden dim up to the (pre-padded) loaded weight
    # width and trims the output back. DSv4 leaves this as ``None`` (no pad).
    padded_hidden: Optional[int] = None


def _flashinfer_cutlass_fused_moe():
    if not is_flashinfer_available():
        raise RuntimeError(
            "flashinfer_cutlass MoE runner backend requires flashinfer to be installed."
        )
    from flashinfer.fused_moe import cutlass_fused_moe
    from flashinfer.fused_moe.core import ActivationType

    return cutlass_fused_moe, ActivationType


def _activation_type(runner_config: MoeRunnerConfig):
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import get_activation_type

    _, ActivationType = _flashinfer_cutlass_fused_moe()
    activation = ActivationType(
        get_activation_type(
            runner_config.activation,
            is_gated=runner_config.is_gated,
        )
    )
    supported = {
        ActivationType.Swiglu,
        ActivationType.Geglu,
        ActivationType.Relu2,
        ActivationType.Identity,
    }
    assert activation in supported, (
        f"Activation {runner_config.activation!r} "
        f"(is_gated={runner_config.is_gated}) maps to {activation.name}, "
        "which is not supported by flashinfer cutlass moe."
    )
    return activation


def _maybe_apply_routed_scaling_factor(
    output: torch.Tensor,
    quant_info: FlashInferCutlassMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> torch.Tensor:
    if (
        quant_info.apply_routed_scaling_factor
        and runner_config.routed_scaling_factor is not None
    ):
        output.mul_(runner_config.routed_scaling_factor)
    return output


def _prepare_input(
    dispatch_output,
    quant_info: FlashInferCutlassMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.dtype, int]:
    x = dispatch_output.hidden_states
    x_sf = dispatch_output.hidden_states_scale

    if quant_info.quant_type == "fp8":
        assert quant_info.quant_scales is not None and len(quant_info.quant_scales) == 4
        x, _ = scaled_fp8_quant(x, quant_info.quant_scales[3])
        x_sf = None
        output_dtype = quant_info.output_dtype or dispatch_output.hidden_states.dtype
        output_col = dispatch_output.hidden_states.shape[1]
    elif quant_info.quant_type == "fp4":
        output_dtype = quant_info.output_dtype or torch.bfloat16
        output_col = x.shape[1]
        if x_sf is not None and runner_config.is_gated:
            output_col *= 2
    else:
        assert quant_info.quant_type == "bf16"
        output_dtype = quant_info.output_dtype or x.dtype
        output_col = x.shape[1]

    return x, x_sf, output_dtype, output_col


def _run_flashinfer_cutlass(
    *,
    dispatch_output,
    quant_info: FlashInferCutlassMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    output: Optional[torch.Tensor] = None,
    enable_alltoall: bool = False,
) -> torch.Tensor:
    flashinfer_cutlass_fused_moe, _ = _flashinfer_cutlass_fused_moe()

    topk_output = dispatch_output.topk_output
    topk_weights = topk_output.topk_weights
    topk_ids = topk_output.topk_ids
    # P1: mask low-weight routes that are the only user of their expert, so the
    # grouped GEMM reads fewer distinct expert weights.  No-op unless
    # SGLANG_MOE_PRUNE_SINGLETON_TAU is set.  In place and CUDA-graph safe; see
    # sglang/srt/layers/moe/prune_singleton.py.  With SGLANG_MOE_PRUNE_IN_PROLOGUE=1
    # (P2) this is a no-op and FlashInfer's patched routing prologue applies the
    # same mask in-kernel. Both implementations count only VT's live prefix.
    vt_lens = None
    if _VT_ENABLED:
        from sglang.srt.speculative.vt_kernels import active_lengths, mask_verify_tail_

        vt_lens = active_lengths()
    maybe_prune_singleton_routes(
        topk_ids, topk_weights, **({"vt_lens": vt_lens} if vt_lens is not None else {})
    )
    if _VT_ENABLED:
        # When vt_lens is passed directly to run_moe_vt (non-tiered fp4), the
        # C++ prologue already masks dead tail rows in-kernel (both fused and
        # fallback maskMoeVtTailKernel), so the standalone Triton pre-mask is
        # bit-identically redundant.
        if (
            _SKIP_REDUNDANT_VT_MASK
            and vt_lens is not None
            and quant_info.expert_tier is None
            and quant_info.quant_type == "fp4"
        ):
            global _LOGGED_SKIP_VT_MASK
            if not _LOGGED_SKIP_VT_MASK and not torch.cuda.is_current_stream_capturing():
                _LOGGED_SKIP_VT_MASK = True
                logger.info(
                    "[hb-normal-exact] Skipping redundant mask_verify_tail_ (vt_lens in-prologue)"
                )
        else:
            mask_verify_tail_(topk_ids, topk_weights)
    x, x_sf, output_dtype, output_col = _prepare_input(
        dispatch_output, quant_info, runner_config
    )

    if output is None:
        with use_symmetric_memory(
            get_tp_group(), disabled=not is_allocation_symmetric()
        ):
            output = torch.empty(
                x.shape[0],
                output_col,
                dtype=output_dtype,
                device=x.device,
            )

    w13_weight = quant_info.w13_weight
    w2_weight = quant_info.w2_weight
    quant_scales = quant_info.quant_scales
    dyn_fast = False
    if quant_info.expert_tier is not None:
        from sglang.srt.layers.moe.expert_tier import integration
        dyn_fast = integration.needs_dyn_fast(quant_info.expert_tier, topk_ids)
        if not dyn_fast:
            topk_ids, w13_weight, w2_weight, quant_scales = integration.route(
                quant_info.expert_tier, topk_ids, w13_weight, w2_weight, quant_scales,
                hidden=x if x_sf is None else None, topk_weights=topk_weights,
            )

    policy_kwargs = {}
    policy_active = False
    if quant_info.quant_type == "fp4" and os.environ.get("SGLANG_TACTIC_ROWS", "0") != "0":
        from flashinfer.fused_moe import tactic_rows_policy

        if tactic_rows_policy.policy_enabled():
            policy_active = True
            from sglang.srt.model_executor.forward_context import (
                get_forward_context,
                has_forward_context,
            )

            capturing = torch.cuda.is_current_stream_capturing()
            tactic_rows_policy.load_policy(capturing=capturing)
            mode = getattr(get_forward_context(), "forward_mode", None) if has_forward_context() else None
            mode_name = getattr(mode, "name", None)
            if tactic_rows_policy.prefill_scope(mode_name):
                profile_ids = tactic_rows_policy.requested_profile_ids(
                    x.shape[0], capturing=capturing
                )
                if profile_ids is not None:
                    policy_kwargs = {
                        "tactic_rows_prefill": True,
                        "profile_ids": profile_ids,
                    }
            elif (
                _MOE_LOWM_TACTIC
                and 1 <= x.shape[0] <= 64
                and x.is_cuda
                and _is_sm120(x.device)
                and x.dtype == torch.bfloat16
                and output_dtype == torch.bfloat16
                and quant_info.expert_tier is None
                and envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get()
                and w13_weight.ndim == 3
                and w2_weight.ndim == 3
                and w13_weight.shape[0] == 512
                and w13_weight.shape[1] == 1280
                and w13_weight.shape[2] * w13_weight.element_size() == 1280
                and w2_weight.shape[0] == 512
                and w2_weight.shape[1] == 2560
                and w2_weight.shape[2] * w2_weight.element_size() == 320
                and topk_ids.shape[1] == 10
                and quant_info.moe_tp_size == 1
                and quant_info.moe_ep_size == 1
                and not enable_alltoall
            ):
                # Cold-L2 SM120 sweep winner across M=4,8,16,32,64: [17, 57]
                # (t2=57 uses fused-finalize epilogue, avoiding AutoTuner's
                # non-fused t2=49 trap that adds 48x finalizeMoeRoutingKernel).
                policy_kwargs = {"profile_ids": [17, 57]}
                global _LOGGED_LOWM_TACTIC
                if not _LOGGED_LOWM_TACTIC and not capturing:
                    _LOGGED_LOWM_TACTIC = True
                    logger.info(
                        "[hb-normal-exact] MoE low-M fused-finalize tactic [17, 57] active (M=%d, mode=%s)",
                        x.shape[0],
                        mode_name,
                    )

    dyn_workspace = None
    if dyn_fast:
        rt = quant_info.expert_tier.runtime
        ws_key = (x.dtype, output_dtype, output_col, int(topk_ids.shape[1]), str(x.device))
        ws_cache = getattr(rt, "_dyn_moe_workspaces", None)
        if ws_cache is None:
            ws_cache = {}
            rt._dyn_moe_workspaces = ws_cache
        dyn_workspace = ws_cache.get(ws_key)
        if dyn_workspace is None and not torch.cuda.is_current_stream_capturing():
            from flashinfer.fused_moe import cutlass_fused_moe_workspace_size

            inter_size = (
                int(w2_weight.shape[2]) * 2
                if quant_info.quant_type == "fp4"
                else int(w2_weight.shape[2])
            )
            w_dtype = torch.long if quant_info.quant_type == "fp4" else w13_weight.dtype
            ws_bytes = cutlass_fused_moe_workspace_size(
                max_num_tokens=max(128, int(x.shape[0])),
                hidden_size=output_col,
                intermediate_size=inter_size,
                num_experts_total=512,
                top_k=int(topk_ids.shape[1]),
                x_dtype=x.dtype,
                weight_dtype=w_dtype,
                output_dtype=output_dtype,
                activation_type=_activation_type(runner_config),
                tp_size=quant_info.moe_tp_size,
                tp_rank=quant_info.moe_tp_rank,
                ep_size=quant_info.moe_ep_size,
                ep_rank=quant_info.moe_ep_rank,
                use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
                device=x.device,
            )
            dyn_workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=x.device)
            ws_cache[ws_key] = dyn_workspace

    def _invoke_cutlass_moe(ids_arg, w13_arg, w2_arg, scales_arg, warmup_throwaway=False):
        if quant_info.quant_type == "fp4":
            w13_arg = w13_arg.view(torch.long)
            w2_arg = w2_arg.view(torch.long)
            assert scales_arg is not None and len(scales_arg) == 6
            scales_arg = [
                scales_arg[0],
                scales_arg[1].view(torch.int32),
                scales_arg[2],
                scales_arg[3],
                scales_arg[4].view(torch.int32),
                scales_arg[5],
            ]
        out_target = torch.empty_like(output) if warmup_throwaway else output
        return flashinfer_cutlass_fused_moe(
            output=out_target,
            input=x,
            token_selected_experts=ids_arg.to(torch.int),
            token_final_scales=topk_weights,
            fc1_expert_weights=w13_arg,
            fc2_expert_weights=w2_arg,
            output_dtype=output_dtype,
            input_sf=x_sf,
            quant_scales=scales_arg,
            ep_size=quant_info.moe_ep_size,
            ep_rank=quant_info.moe_ep_rank,
            tp_size=quant_info.moe_tp_size,
            tp_rank=quant_info.moe_tp_rank,
            tune_max_num_tokens=next_power_of_2(x.shape[0]),
            activation_type=_activation_type(runner_config),
            enable_alltoall=enable_alltoall,
            use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
            **({"workspace_buffer": dyn_workspace} if dyn_workspace is not None else {}),
            **({"vt_lens": vt_lens} if vt_lens is not None else {}),
            **oea_prologue.call_kwargs(num_rows=x.shape[0]),
            **policy_kwargs,
        )[0]

    if dyn_fast:
        integration.run_dyn_fast(
            quant_info.expert_tier, topk_ids, w13_weight, w2_weight, quant_scales,
            _invoke_cutlass_moe,
            hidden=x if x_sf is None else None, topk_weights=topk_weights,
        )
    else:
        output = _invoke_cutlass_moe(topk_ids, w13_weight, w2_weight, quant_scales)

    if policy_active:
        tactic_rows_policy.record_forward(mode_name, x.shape[0], capturing=capturing)

    if quant_info.quant_type in ("bf16", "fp8"):
        _maybe_apply_routed_scaling_factor(output, quant_info, runner_config)
    return output


@register_fused_func("none", "flashinfer_cutlass")
def fused_experts_none_to_flashinfer_cutlass(
    dispatch_output: StandardDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    assert isinstance(
        quant_info, FlashInferCutlassMoeQuantInfo
    ), f"Unexpected quant_info type for flashinfer_cutlass: {type(quant_info)}"
    assert (
        not runner_config.apply_router_weight_on_input
    ), "apply_router_weight_on_input is not supported for FlashInfer CUTLASS"

    output = _run_flashinfer_cutlass(
        dispatch_output=dispatch_output,
        quant_info=quant_info,
        runner_config=runner_config,
    )
    return StandardCombineInput(hidden_states=output)


@register_fused_func("flashinfer", "flashinfer_cutlass")
def fused_experts_flashinfer_to_flashinfer_cutlass(
    dispatch_output: FlashinferDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> FlashinferCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
    )

    assert isinstance(
        quant_info, FlashInferCutlassMoeQuantInfo
    ), f"Unexpected quant_info type for flashinfer_cutlass: {type(quant_info)}"
    assert (
        not runner_config.apply_router_weight_on_input
    ), "apply_router_weight_on_input is not supported for FlashInfer CUTLASS"

    output = _run_flashinfer_cutlass(
        dispatch_output=dispatch_output,
        quant_info=quant_info,
        runner_config=runner_config,
        output=dispatch_output.moe_output,
        enable_alltoall=True,
    )
    return FlashinferCombineInput(hidden_states=output)


@register_fused_func("none", "flashinfer_mxfp4")
def fused_experts_none_to_flashinfer_mxfp4(
    dispatch_output: StandardDispatchOutput,
    quant_info: MoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    """Run the FlashInfer CUTLASS MXFP4 fused experts."""
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    assert isinstance(
        quant_info, FlashInferCutlassMxfp4MoeQuantInfo
    ), f"Unexpected quant_info type for flashinfer_mxfp4: {type(quant_info)}"

    flashinfer_cutlass_fused_moe, ActivationType = _flashinfer_cutlass_fused_moe()

    x = dispatch_output.hidden_states
    topk_output = dispatch_output.topk_output

    # Under ``--moe-runner-backend flashinfer_mxfp4`` topk may be in bypassed
    # form (the SM100 trtllm-gen path does routing internally). The CUTLASS
    # SM90 path needs explicit topk_ids / topk_weights; materialize here.
    if TopKOutputChecker.format_is_bypassed(topk_output):
        topk_output = topk_output.to_standard()
    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights

    # GPT-OSS: pad input hidden dim up to the loaded weight width. DSv4
    # leaves padded_hidden as None (or equal to origin_hidden), no pad.
    origin_hidden = x.shape[-1]
    padded_hidden = quant_info.padded_hidden
    do_pad = padded_hidden is not None and padded_hidden != origin_hidden
    if do_pad:
        x = torch.nn.functional.pad(
            x,
            (0, padded_hidden - origin_hidden),
            mode="constant",
            value=0.0,
        )

    weight_global_scale = quant_info.mxfp4_weight_global_scale
    use_mxfp8_act_scaling = weight_global_scale is not None
    input_sf = None
    fc1_expert_weights = quant_info.w13_weight
    fc2_expert_weights = quant_info.w2_weight
    if weight_global_scale is not None:
        from flashinfer import mxfp8_quantize

        x, input_sf = mxfp8_quantize(
            x,
            is_sf_swizzled_layout=True,
            alignment=32,
        )
        fc1_expert_weights = fc1_expert_weights.view(torch.int64)
        fc2_expert_weights = fc2_expert_weights.view(torch.int64)
        quant_scales = [
            quant_info.w13_weight_scale.view(torch.int32),
            weight_global_scale,
            quant_info.w2_weight_scale.view(torch.int32),
            weight_global_scale,
        ]
    else:
        quant_scales = [
            quant_info.w13_weight_scale.view(torch.int32),
            quant_info.w2_weight_scale.view(torch.int32),
        ]

    out_hidden = padded_hidden if do_pad else origin_hidden
    output_dtype = torch.bfloat16
    with use_symmetric_memory(get_tp_group(), disabled=not is_allocation_symmetric()):
        out = torch.empty(x.shape[0], out_hidden, dtype=output_dtype, device=x.device)

    flashinfer_cutlass_fused_moe(
        input=x,
        token_selected_experts=topk_ids.to(torch.int32),
        token_final_scales=topk_weights,
        fc1_expert_weights=fc1_expert_weights,
        fc2_expert_weights=fc2_expert_weights,
        output_dtype=output_dtype,
        quant_scales=quant_scales,
        input_sf=input_sf,
        fc1_expert_biases=quant_info.w13_bias,
        fc2_expert_biases=quant_info.w2_bias,
        swiglu_alpha=quant_info.swiglu_alpha,
        swiglu_beta=quant_info.swiglu_beta,
        swiglu_limit=quant_info.swiglu_limit,
        tp_size=quant_info.moe_tp_size,
        tp_rank=quant_info.moe_tp_rank,
        ep_size=quant_info.moe_ep_size,
        ep_rank=quant_info.moe_ep_rank,
        use_w4_group_scaling=not use_mxfp8_act_scaling,
        use_mxfp8_act_scaling=use_mxfp8_act_scaling,
        activation_type=ActivationType.Swiglu,
        tune_max_num_tokens=next_power_of_2(x.shape[0]),
        output=out,
        use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
    )

    if do_pad:
        out = out[:, :origin_hidden].contiguous()

    return StandardCombineInput(hidden_states=out)
