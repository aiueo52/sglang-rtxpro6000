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


def _flag_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).lower() in ("1", "true", "yes", "on")


def _want_install() -> bool:
    return _flag_on("SGLANG_SM120_LOWM_MOE", "0") or _flag_on("SGLANG_EXPERT_TIER_MOE_OPT", "0")


def install() -> None:
    if not _want_install():
        return

    import torch
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.environ import envs
    from sglang.srt.layers.dp_attention import is_allocation_symmetric
    from sglang.srt.layers.moe import oea_prologue, sm120_lowm_moe
    from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as fc_mod
    from sglang.srt.layers.moe.prune_singleton import maybe_prune_singleton_routes
    from sglang.srt.utils.common import next_power_of_2

    if getattr(fc_mod, "_hb_lowm_moe_installed", False):
        return
    tier_opt_enabled = _flag_on("SGLANG_EXPERT_TIER_MOE_OPT", "0")
    lowm_enabled = sm120_lowm_moe.is_enabled()
    if not lowm_enabled and not tier_opt_enabled:
        return

    tier_backend = os.environ.get("SGLANG_EXPERT_TIER_MOE_BACKEND", "auto").strip().lower()
    tier_lowm_max_m = min(128, max(0, int(os.environ.get("SGLANG_EXPERT_TIER_LOWM_MAX_M", "64") or "64")))
    tier_variant = int(
        os.environ.get("SGLANG_EXPERT_TIER_MOE_VARIANT", str(sm120_lowm_moe._VARIANT))
        or str(sm120_lowm_moe._VARIANT)
    )
    tier_loea_enabled = _flag_on("SGLANG_EXPERT_TIER_LOEA", "0")
    tier_logged: set = set()

    orig_run_fc = fc_mod._run_flashinfer_cutlass
    use_tr_check = os.environ.get("SGLANG_TACTIC_ROWS", "0") != "0"

    def _run_expert_tier_opt(
        *,
        dispatch_output,
        quant_info,
        runner_config,
        output=None,
    ):
        x = dispatch_output.hidden_states
        x_sf = dispatch_output.hidden_states_scale
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()

        # Pre-load extension & workspace eagerly on any non-capturing FP4 MoE call.
        if x.is_cuda and not capturing:
            sm120_lowm_moe._load_ext()
            sm120_lowm_moe._get_workspace(x.device)

        m = int(x.shape[0])
        if (
            x_sf is not None
            or m < 1
            or m > sm120_lowm_moe._MAX_M_HARD
            or int(x.shape[1]) != sm120_lowm_moe._H
            or x.dtype != torch.bfloat16
            or not runner_config.is_gated
            or str(runner_config.activation).lower() not in ("silu", "swiglu")
        ):
            return None

        if sm120_lowm_moe._load_ext() is None or sm120_lowm_moe._get_workspace(x.device) is None:
            return None

        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
        if int(topk_ids.shape[1]) != sm120_lowm_moe._TOPK:
            return None

        ids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
        if not ids_i32.is_contiguous():
            ids_i32 = ids_i32.contiguous()
        w_f32 = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
        if not w_f32.is_contiguous():
            w_f32 = w_f32.contiguous()

        vt_lens = None
        if fc_mod._VT_ENABLED:
            from sglang.srt.speculative.vt_kernels import active_lengths

            vt_lens = active_lengths()

        oea_k0 = None
        if tier_loea_enabled:
            get_cell = getattr(oea_prologue, "_hb_loea_get_cell", None)
            if get_cell is not None:
                oea_k0 = get_cell(m, device=x.device)

        prune_tau, prune_min_rank, prune_min_rows, prune_max_rows = sm120_lowm_moe._prune_params(
            require_in_prologue=False
        )
        # Single 4us CUDA kernel: VT tail mask + P2 singleton prune (or Q14 batch consensus L-OEA)
        # BEFORE expert_tier.decide() -> skips Triton _prune_singleton_kernel & mask_verify_tail_
        # AND eliminates PCIe cold expert fetches for pruned routes!
        ok_route = sm120_lowm_moe.run_route_only_prune(
            ids_i32,
            w_f32,
            vt_lens=vt_lens,
            oea_k0=oea_k0,
            prune_tau=prune_tau,
            prune_min_rank=prune_min_rank,
            prune_min_rows=prune_min_rows,
            prune_max_rows=prune_max_rows,
        )
        if not ok_route:
            return None

        x_in, x_sf_in, output_dtype, output_col = fc_mod._prepare_input(
            dispatch_output, quant_info, runner_config
        )
        if x_sf_in is not None or output_dtype != torch.bfloat16:
            return None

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

        use_lowm = (
            tier_backend == "sm120_lowm"
            or (tier_backend == "auto" and m <= tier_lowm_max_m)
        )

        log_key = (m, use_lowm, oea_k0 is not None, capturing)
        if log_key not in tier_logged:
            tier_logged.add(log_key)
            bname = f"sm120_lowm(v={tier_variant},det={int(sm120_lowm_moe._DET_OUT)})" if use_lowm else "cutlass"
            print(
                f"[hb-tier-moe] active: M={m} backend={bname} loea={int(oea_k0 is not None)} "
                f"tau={prune_tau} capturing={int(capturing)}",
                flush=True,
            )

        from sglang.srt.layers.moe.expert_tier import integration

        state = quant_info.expert_tier
        w13_weight = quant_info.w13_weight
        w2_weight = quant_info.w2_weight
        quant_scales = quant_info.quant_scales
        dyn_fast = integration.needs_dyn_fast(state, ids_i32)

        if use_lowm:
            def _invoke_lowm(ids_arg, w13_arg, w2_arg, scales_arg, warmup_throwaway=False):
                if warmup_throwaway:
                    return out_buf
                res = sm120_lowm_moe.run_sm120_lowm_moe_direct(
                    x=x_in,
                    output=out_buf,
                    topk_ids=ids_arg,
                    topk_weights=w_f32,
                    w13_weight=w13_arg,
                    w2_weight=w2_arg,
                    quant_scales=scales_arg,
                    variant=tier_variant,
                )
                if res is None:
                    raise RuntimeError(
                        f"sm120_lowm_moe direct failed for tier shape M={m} E={w13_arg.shape[0]}"
                    )
                return res

            if dyn_fast:
                integration.run_dyn_fast(
                    state, ids_i32, w13_weight, w2_weight, quant_scales,
                    _invoke_lowm, hidden=x_in, topk_weights=w_f32,
                )
            else:
                ids_routed, w13_r, w2_r, scales_r = integration.route(
                    state, ids_i32, w13_weight, w2_weight, quant_scales,
                    hidden=x_in, topk_weights=w_f32,
                )
                _invoke_lowm(ids_routed, w13_r, w2_r, scales_r)
            return out_buf

        flashinfer_cutlass_fused_moe, _ = fc_mod._flashinfer_cutlass_fused_moe()
        dyn_workspace = None
        if dyn_fast:
            rt = state.runtime
            ws_key = (x_in.dtype, output_dtype, output_col, int(ids_i32.shape[1]), str(x_in.device))
            ws_cache = getattr(rt, "_dyn_moe_workspaces", None)
            if ws_cache is None:
                ws_cache = {}
                rt._dyn_moe_workspaces = ws_cache
            dyn_workspace = ws_cache.get(ws_key)
            if dyn_workspace is None and not capturing:
                from flashinfer.fused_moe import cutlass_fused_moe_workspace_size

                inter_size = int(w2_weight.shape[2]) * 2
                ws_bytes = cutlass_fused_moe_workspace_size(
                    max_num_tokens=max(128, m),
                    hidden_size=output_col,
                    intermediate_size=inter_size,
                    num_experts_total=512,
                    top_k=int(ids_i32.shape[1]),
                    x_dtype=x_in.dtype,
                    weight_dtype=torch.long,
                    output_dtype=output_dtype,
                    activation_type=fc_mod._activation_type(runner_config),
                    tp_size=quant_info.moe_tp_size,
                    tp_rank=quant_info.moe_tp_rank,
                    ep_size=quant_info.moe_ep_size,
                    ep_rank=quant_info.moe_ep_rank,
                    use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
                    device=x_in.device,
                )
                dyn_workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=x_in.device)
                ws_cache[ws_key] = dyn_workspace

        def _invoke_cutlass_tier(ids_arg, w13_arg, w2_arg, scales_arg, warmup_throwaway=False):
            w13_l = w13_arg.view(torch.long)
            w2_l = w2_arg.view(torch.long)
            scales_l = [
                scales_arg[0],
                scales_arg[1].view(torch.int32),
                scales_arg[2],
                scales_arg[3],
                scales_arg[4].view(torch.int32),
                scales_arg[5],
            ]
            out_target = torch.empty_like(out_buf) if warmup_throwaway else out_buf
            return flashinfer_cutlass_fused_moe(
                output=out_target,
                input=x_in,
                token_selected_experts=ids_arg.to(torch.int),
                token_final_scales=w_f32,
                fc1_expert_weights=w13_l,
                fc2_expert_weights=w2_l,
                output_dtype=output_dtype,
                input_sf=None,
                quant_scales=scales_l,
                ep_size=quant_info.moe_ep_size,
                ep_rank=quant_info.moe_ep_rank,
                tp_size=quant_info.moe_tp_size,
                tp_rank=quant_info.moe_tp_rank,
                tune_max_num_tokens=next_power_of_2(m),
                activation_type=fc_mod._activation_type(runner_config),
                enable_alltoall=False,
                use_fused_finalize=envs.SGLANG_FLASHINFER_MOE_FUSED_FINALIZE.get(),
                **({"workspace_buffer": dyn_workspace} if dyn_workspace is not None else {}),
            )[0]

        if dyn_fast:
            integration.run_dyn_fast(
                state, ids_i32, w13_weight, w2_weight, quant_scales,
                _invoke_cutlass_tier, hidden=x_in, topk_weights=w_f32,
            )
        else:
            ids_routed, w13_r, w2_r, scales_r = integration.route(
                state, ids_i32, w13_weight, w2_weight, quant_scales,
                hidden=x_in, topk_weights=w_f32,
            )
            out_buf = _invoke_cutlass_tier(ids_routed, w13_r, w2_r, scales_r)
        return out_buf

    def _wrapped_run_fc(
        *,
        dispatch_output,
        quant_info,
        runner_config,
        output=None,
        enable_alltoall=False,
    ):
        if (
            tier_opt_enabled
            and quant_info.expert_tier is not None
            and quant_info.quant_type == "fp4"
            and not enable_alltoall
            and quant_info.moe_tp_size == 1
            and quant_info.moe_ep_size == 1
        ):
            tier_res = _run_expert_tier_opt(
                dispatch_output=dispatch_output,
                quant_info=quant_info,
                runner_config=runner_config,
                output=output,
            )
            if tier_res is not None:
                return tier_res
            return orig_run_fc(
                dispatch_output=dispatch_output,
                quant_info=quant_info,
                runner_config=runner_config,
                output=output,
                enable_alltoall=enable_alltoall,
            )

        # Fast pre-check before touching topk_ids or allocating output
        if (
            not lowm_enabled
            or quant_info.quant_type != "fp4"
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

        # Always pre-load extension & workspace on first non-capturing FP4 MoE call
        # (even if that call is a large prefill M > MAX_M) so CUDA graph capture is always warm.
        if x.is_cuda and not capturing:
            ext_warm = sm120_lowm_moe._load_ext()
            sm120_lowm_moe._get_workspace(x.device)
            if sm120_lowm_moe._PERSISTENT_ENABLED and ext_warm is not None:
                sm120_lowm_moe._get_persistent_ctas(x.device, ext_warm)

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
            # sm120_lowm_moe masks dead VT tail rows in-kernel using vt_lens, matching
            # flashinfer_cutlass._SKIP_REDUNDANT_VT_MASK and avoiding 48 Triton launches/step.
            if not (getattr(fc_mod, "_SKIP_REDUNDANT_VT_MASK", False) and vt_lens is not None):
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
        f"[hb-sm120-lowm-moe] installed runtime hook v2 (lowm={int(lowm_enabled)} "
        f"max_m={sm120_lowm_moe._MAX_M} variant={sm120_lowm_moe._VARIANT} "
        f"out_mode={sm120_lowm_moe._OUT_MODE} det={int(sm120_lowm_moe._DET_OUT)} "
        f"persistent={int(sm120_lowm_moe._PERSISTENT_ENABLED)}(max_m={sm120_lowm_moe._PERSISTENT_MAX_M}) "
        f"v3={int(sm120_lowm_moe._V3_ENABLED)}(min_m={sm120_lowm_moe._V3_MIN_M},var={sm120_lowm_moe._V3_VARIANT}) "
        f"tier_opt={int(tier_opt_enabled)} tier_backend={tier_backend} "
        f"tier_lowm_max_m={tier_lowm_max_m} tier_loea={int(tier_loea_enabled)})",
        flush=True,
    )


def install_lazy() -> None:
    """Defer torch/sglang hook until flashinfer_cutlass imports (SGLANG_FAST_FRONT=1)."""
    if not _want_install():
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
