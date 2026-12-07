# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Runtime hook for SM120 Hybrid Sub-4bit (SINQ-NF3 + NVFP4) Fused MoE.

Activated ONLY when SGLANG_SM120_SUB4BIT_MOE=1 (default OFF).
Leaves flashinfer_cutlass.py 100% byte-identical so TR policies maintain PolicyError=0.
Hooks:
  1. ModelRunner.load_model: converts all 48 target FP4 FusedMoE layers in-place
     into compacted Hot NVFP4 + Cold 3-bit SINQ-NF3 BEFORE init_memory_pool(),
     freeing 15-19 GiB VRAM so minigun32 K=512 fits 1.70M MXFP4 KV + DISP=8.2
     with ZERO PCIe misses.
  2. flashinfer_cutlass._run_flashinfer_cutlass: dispatches converted layers
     to sm120_sub4bit_moe.run_hybrid_sub4bit_moe (both M<=64 decode/verify CUDA
     Graph path and M>64 chunked prefill path).
"""
from __future__ import annotations

import os


def install() -> None:
    if os.environ.get("SGLANG_SM120_SUB4BIT_MOE", "0").strip().lower() not in (
        "1", "true", "yes", "on",
    ):
        return

    import torch
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.layers.dp_attention import is_allocation_symmetric
    from sglang.srt.layers.moe import oea_prologue, sm120_lowm_moe, sm120_sub4bit_moe
    from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as fc_mod
    from sglang.srt.layers.moe.prune_singleton import maybe_prune_singleton_routes
    from sglang.srt.model_executor.model_runner import ModelRunner

    if getattr(fc_mod, "_hb_sub4bit_moe_installed", False):
        return

    cfg = sm120_sub4bit_moe.get_config()

    # 1. Hook ModelRunner post-weight-load points (runs AFTER weights & process_weights_after_loading
    #    finish, and BEFORE after_avail_memory / init_memory_pool allocates KV cache!).
    #    Note: install_lazy() triggers when qwen4_exp is imported INSIDE ModelRunner.load_model(),
    #    so hooking maybe_precompile_model_kernels_after_loading (called later in the same load_model()
    #    body) ensures target conversion ALWAYS executes on the very first load!
    def _maybe_convert_runner(runner) -> None:
        if (
            getattr(runner, "is_draft_worker", False)
            or getattr(runner, "_hb_sub4bit_converted", False)
            or getattr(runner, "model", None) is None
            or getattr(runner, "startup_weight_load", None) is not None
        ):
            return
        sm120_sub4bit_moe._load_ext()
        dev = torch.device("cuda", getattr(runner, "gpu_id", 0))
        sm120_sub4bit_moe._get_workspace(dev)
        sm120_sub4bit_moe.convert_model_moe_layers_in_place(runner.model)
        runner._hb_sub4bit_converted = True

    orig_precompile = ModelRunner.maybe_precompile_model_kernels_after_loading

    def _wrapped_precompile(self, *args, **kwargs):
        _maybe_convert_runner(self)
        return orig_precompile(self, *args, **kwargs)

    ModelRunner.maybe_precompile_model_kernels_after_loading = _wrapped_precompile

    if hasattr(ModelRunner, "finalize_startup_weight_load"):
        orig_finalize = ModelRunner.finalize_startup_weight_load

        def _wrapped_finalize(self, *args, **kwargs):
            res = orig_finalize(self, *args, **kwargs)
            _maybe_convert_runner(self)
            return res

        ModelRunner.finalize_startup_weight_load = _wrapped_finalize

    orig_load_model = ModelRunner.load_model

    def _wrapped_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        _maybe_convert_runner(self)
        return res

    ModelRunner.load_model = _wrapped_load_model

    # 2. Hook _run_flashinfer_cutlass without touching flashinfer_cutlass.py
    orig_run_fc = fc_mod._run_flashinfer_cutlass

    def _wrapped_run_fc(
        *,
        dispatch_output,
        quant_info,
        runner_config,
        output=None,
        enable_alltoall=False,
    ):
        state = (
            sm120_sub4bit_moe.lookup_layer_state(quant_info.w13_weight)
            if quant_info.quant_type == "fp4"
            else None
        )
        if state is None:
            return orig_run_fc(
                dispatch_output=dispatch_output,
                quant_info=quant_info,
                runner_config=runner_config,
                output=output,
                enable_alltoall=enable_alltoall,
            )

        x = dispatch_output.hidden_states
        m = int(x.shape[0])
        topk_output = dispatch_output.topk_output
        topk_weights = topk_output.topk_weights
        topk_ids = topk_output.topk_ids

        vt_lens = None
        if fc_mod._VT_ENABLED:
            from sglang.srt.speculative.vt_kernels import active_lengths, mask_verify_tail_

            vt_lens = active_lengths()
            if m <= sm120_sub4bit_moe._MAX_M_HARD:
                if not (getattr(fc_mod, "_SKIP_REDUNDANT_VT_MASK", False) and vt_lens is not None):
                    mask_verify_tail_(topk_ids, topk_weights)
            elif vt_lens is not None:
                # For M > 64 (e.g. c=5..32 verify chunks), pre-mask dead verify tail rows to -1
                # so each 64-token chunk skips inactive rows identically to flashinfer_cutlass.
                mask_verify_tail_(topk_ids, topk_weights)
                vt_lens = None

        if m <= sm120_sub4bit_moe._MAX_M_HARD:
            maybe_prune_singleton_routes(
                topk_ids, topk_weights, **({"vt_lens": vt_lens} if vt_lens is not None else {})
            )

        oea_kwargs = oea_prologue.call_kwargs(num_rows=m) if m <= sm120_sub4bit_moe._MAX_M_HARD else {}
        oea_k0 = oea_kwargs.get("oea_k0", None)
        prune_tau, prune_min_rank, prune_min_rows, prune_max_rows = sm120_lowm_moe._prune_params()
        if (vt_lens is None and m > 32) or m > sm120_sub4bit_moe._MAX_M_HARD:
            prune_tau = 0.0

        out_buf = output
        if out_buf is None:
            with use_symmetric_memory(
                get_tp_group(), disabled=not is_allocation_symmetric()
            ):
                out_buf = torch.empty(
                    (m, sm120_sub4bit_moe._H),
                    dtype=torch.bfloat16,
                    device=x.device,
                )

        return sm120_sub4bit_moe.run_hybrid_sub4bit_moe(
            state=state,
            x=x,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            output=out_buf,
            vt_lens=vt_lens if (vt_lens is not None and vt_lens.is_cuda and vt_lens.dtype == torch.int32) else None,
            oea_k0=oea_k0,
            prune_tau=prune_tau,
            prune_min_rank=prune_min_rank,
            prune_min_rows=prune_min_rows,
            prune_max_rows=prune_max_rows,
            enable_pdl=cfg["enable_pdl"],
            check_inputs=False,
        )

    fc_mod._run_flashinfer_cutlass = _wrapped_run_fc
    fc_mod._hb_sub4bit_moe_installed = True
    print(
        f"[hb-sm120-sub4bit-moe] installed runtime hook | K_hot={cfg['k_hot']} "
        f"super_k={cfg['super_k']} G={cfg['group_size']} sinq={int(cfg['use_sinq'])}",
        flush=True,
    )


def install_lazy() -> None:
    if os.environ.get("SGLANG_SM120_SUB4BIT_MOE", "0").strip().lower() not in (
        "1", "true", "yes", "on",
    ):
        return
    import sys

    target_mod = "sglang.srt.models.qwen4_exp"
    if target_mod in sys.modules:
        install()
        return
    if any(getattr(f, "_flash_next_sub4bit_moe_hook", False) for f in sys.meta_path):
        return

    class _Sub4bitMoeLoader:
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

    class _Sub4bitMoeFinder:
        _flash_next_sub4bit_moe_hook = True

        def find_spec(self, fullname, path, target=None):
            if fullname != target_mod:
                return None
            idx = sys.meta_path.index(self)
            for finder in sys.meta_path[idx + 1 :]:
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _Sub4bitMoeLoader(spec.loader)
                        return spec
            return None

    sys.meta_path.insert(0, _Sub4bitMoeFinder())
