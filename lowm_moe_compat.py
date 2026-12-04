# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Runtime hook for SM120 Low-M NVFP4 W4A16 Fused MoE (hb-exp-fp4moe).

Activated only when SGLANG_SM120_LOWM_MOE=1. Leaves flashinfer_cutlass.py
byte-identical so approved SGLANG_TACTIC_ROWS=1 policies remain 100% valid.
Must be installed BEFORE loea_compat.install() in server.py so loea_compat's
outer wrapper sets _LAYER_ID before this wrapper queries oea_prologue.call_kwargs().
"""
from __future__ import annotations

import os


def install() -> None:
    if os.environ.get("SGLANG_SM120_LOWM_MOE", "0").lower() not in ("1", "true", "yes", "on"):
        return

    import torch
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.layers.dp_attention import is_allocation_symmetric
    from sglang.srt.layers.moe import oea_prologue, sm120_lowm_moe
    from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as fc_mod
    from sglang.srt.layers.moe.prune_singleton import maybe_prune_singleton_routes

    if getattr(fc_mod, "_hb_lowm_moe_installed", False):
        return
    if not sm120_lowm_moe.is_enabled():
        return

    orig_run_fc = fc_mod._run_flashinfer_cutlass
    use_tr_check = os.environ.get("SGLANG_TACTIC_ROWS", "0") != "0"

    def _wrapped_run_fc(
        *,
        dispatch_output,
        quant_info,
        runner_config,
        output=None,
        enable_alltoall=False,
    ):
        # Fast pre-check before touching topk_ids or allocating output
        if (
            quant_info.quant_type != "fp4"
            or quant_info.expert_tier is not None
            or enable_alltoall
            or quant_info.moe_tp_size != 1
            or quant_info.moe_ep_size != 1
        ):
            return orig_run_fc(
                dispatch_output=dispatch_output,
                quant_info=quant_info,
                runner_config=runner_config,
                output=output,
                enable_alltoall=enable_alltoall,
            )

        x = dispatch_output.hidden_states
        x_sf = dispatch_output.hidden_states_scale
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()

        # Always pre-load extension & <1MB workspace on first non-capturing FP4 MoE call
        # (even if that call is a large prefill M > MAX_M) so CUDA graph capture is always warm.
        if x.is_cuda and not capturing:
            sm120_lowm_moe._load_ext()
            sm120_lowm_moe._get_workspace(x.device)

        m = int(x.shape[0])
        if (
            x_sf is not None
            or m < 1
            or m > sm120_lowm_moe._MAX_M
            or int(x.shape[1]) != sm120_lowm_moe._H
            or x.dtype != torch.bfloat16
        ):
            return orig_run_fc(
                dispatch_output=dispatch_output,
                quant_info=quant_info,
                runner_config=runner_config,
                output=output,
                enable_alltoall=enable_alltoall,
            )

        # Keep TR prefill scope 100% on CUTLASS + TR policy.
        tr_policy_active = False
        tr_mode_name = None
        if use_tr_check:
            from flashinfer.fused_moe import tactic_rows_policy

            if tactic_rows_policy.policy_enabled():
                tr_policy_active = True
                from sglang.srt.model_executor.forward_context import (
                    get_forward_context,
                    has_forward_context,
                )

                tactic_rows_policy.load_policy(capturing=capturing)
                mode = (
                    getattr(get_forward_context(), "forward_mode", None)
                    if has_forward_context()
                    else None
                )
                tr_mode_name = getattr(mode, "name", None)
                if tactic_rows_policy.prefill_scope(tr_mode_name):
                    return orig_run_fc(
                        dispatch_output=dispatch_output,
                        quant_info=quant_info,
                        runner_config=runner_config,
                        output=output,
                        enable_alltoall=enable_alltoall,
                    )

        oea_kwargs = oea_prologue.call_kwargs(num_rows=m)
        if "oea_stats" in oea_kwargs:
            return orig_run_fc(
                dispatch_output=dispatch_output,
                quant_info=quant_info,
                runner_config=runner_config,
                output=output,
                enable_alltoall=enable_alltoall,
            )

        # Verify extension & workspace are ready before mutating routes or allocating output
        if sm120_lowm_moe._load_ext() is None or sm120_lowm_moe._get_workspace(x.device) is None:
            return orig_run_fc(
                dispatch_output=dispatch_output,
                quant_info=quant_info,
                runner_config=runner_config,
                output=output,
                enable_alltoall=enable_alltoall,
            )

        topk_output = dispatch_output.topk_output
        topk_weights = topk_output.topk_weights
        topk_ids = topk_output.topk_ids
        vt_lens = None
        if fc_mod._VT_ENABLED:
            from sglang.srt.speculative.vt_kernels import active_lengths, mask_verify_tail_

            vt_lens = active_lengths()
        maybe_prune_singleton_routes(
            topk_ids, topk_weights, **({"vt_lens": vt_lens} if vt_lens is not None else {})
        )
        if fc_mod._VT_ENABLED:
            mask_verify_tail_(topk_ids, topk_weights)

        x_in, x_sf_in, output_dtype, output_col = fc_mod._prepare_input(
            dispatch_output, quant_info, runner_config
        )
        out_buf = output
        if out_buf is None:
            with use_symmetric_memory(
                get_tp_group(), disabled=not is_allocation_symmetric()
            ):
                out_buf = torch.empty(
                    x_in.shape[0],
                    output_col,
                    dtype=output_dtype,
                    device=x_in.device,
                )

        res = sm120_lowm_moe.maybe_run_sm120_lowm_moe(
            x=x_in,
            x_sf=x_sf_in,
            output=out_buf,
            output_dtype=output_dtype,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            w13_weight=quant_info.w13_weight,
            w2_weight=quant_info.w2_weight,
            quant_scales=quant_info.quant_scales,
            quant_info=quant_info,
            runner_config=runner_config,
            vt_lens=vt_lens,
            oea_kwargs=oea_kwargs,
            enable_alltoall=enable_alltoall,
            policy_kwargs={},
        )
        if res is not None:
            if tr_policy_active:
                from flashinfer.fused_moe import tactic_rows_policy

                tactic_rows_policy.record_forward(tr_mode_name, m, capturing=capturing)
            return res

        return orig_run_fc(
            dispatch_output=dispatch_output,
            quant_info=quant_info,
            runner_config=runner_config,
            output=out_buf,
            enable_alltoall=enable_alltoall,
        )

    fc_mod._run_flashinfer_cutlass = _wrapped_run_fc
    fc_mod._hb_lowm_moe_installed = True
    print(
        f"[hb-sm120-lowm-moe] installed runtime hook (max_m={sm120_lowm_moe._MAX_M} "
        f"variant={sm120_lowm_moe._VARIANT} fp32_out={int(sm120_lowm_moe._FP32_OUT)})",
        flush=True,
    )


def install_lazy() -> None:
    """Defer torch/sglang hook until flashinfer_cutlass imports (SGLANG_FAST_FRONT=1)."""
    if os.environ.get("SGLANG_SM120_LOWM_MOE", "0").lower() not in ("1", "true", "yes", "on"):
        return
    import sys

    target_mod = "sglang.srt.models.qwen4_exp"
    if target_mod in sys.modules:
        install()
        return
    if any(getattr(f, "_flash_next_lowm_moe_hook", False) for f in sys.meta_path):
        return

    class _LowmMoeLoader:
        def __init__(self, orig_loader):
            self._orig = orig_loader

        def create_module(self, spec):
            if hasattr(self._orig, "create_module"):
                return self._orig.create_module(spec)
            return None

        def exec_module(self, module):
            self._orig.exec_module(module)
            install()

        def __getattr__(self, name):
            return getattr(self._orig, name)

    class _LowmMoeFinder:
        _flash_next_lowm_moe_hook = True

        def find_spec(self, fullname, path, target=None):
            if fullname != target_mod:
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1 :]:
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _LowmMoeLoader(spec.loader)
                        return spec
            return None

    sys.meta_path.insert(0, _LowmMoeFinder())
