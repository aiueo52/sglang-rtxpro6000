# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

import os

from typing import Dict, Optional, Tuple, Union

import torch

from sglang.kernels.ops.attention.fla.fused_gdn_gating import fused_gdn_gating
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from sglang.srt.configs.hybrid_arch import hybrid_gdn_config
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear.gdn_prefill_triton import (
    StridedGDNPrefillInput,
    gdn_gating_alpha_beta_from_ba,
    gdn_prefill_zerocopy_enabled,
    gdn_recurrent_prefill_max_m,
    gdn_small_m_recurrent_prefill,
    gdn_strided_conv1d_split_l2norm,
)
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
    build_verify_intermediate_state_indices,
)
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_exec, get_memory, get_schedule
from sglang.srt.utils import is_cpu, is_cuda, is_hip, is_npu, is_xpu
from sglang.srt.utils.common import rank0_log

_is_hip = is_hip()

if not is_cpu():
    from sglang.kernels.ops.attention.fla.chunk_delta_h import (
        CHUNK_SIZE as FLA_CHUNK_SIZE,
    )

if is_cuda() or is_hip() or is_xpu():
    from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
        fused_qkv_split_gdn_prefill,
    )

MAX_FUSED_QKV_SPLIT_DIM = 8192

if is_cuda():
    from sglang.srt.layers.attention.mamba.causal_conv1d import (
        causal_conv1d_fn as causal_conv1d_fn_cuda,
    )

    causal_conv1d_fn = causal_conv1d_fn_cuda
elif is_npu():
    from sgl_kernel_npu.fla.fused_gdn_gating import fused_gdn_gating_npu
    from sgl_kernel_npu.mamba.causal_conv1d import (
        causal_conv1d_fn_npu,
        causal_conv1d_update_npu,
    )

    fused_gdn_gating = fused_gdn_gating_npu
    causal_conv1d_fn = causal_conv1d_fn_npu
    causal_conv1d_update = causal_conv1d_update_npu
elif is_cpu():
    from sgl_kernel.mamba import causal_conv1d_fn_cpu, causal_conv1d_update_cpu

    causal_conv1d_fn = causal_conv1d_fn_cpu
    causal_conv1d_update = causal_conv1d_update_cpu
    fused_gdn_gating = torch.ops.sgl_kernel.fused_gdn_gating_cpu


_GDN_AB_STASH_DIRECT = os.environ.get("SGLANG_GDN_AB_STASH_DIRECT", "0") == "1"


def flashinfer_gdn_prefill_default(model_runner: ModelRunner) -> Optional[str]:
    """FlashInfer for the narrow SM90/SM100 GDN prefill domains we validated, else None."""
    sm_major = torch.cuda.get_device_capability()[0] if is_cuda() else 0
    if (
        get_exec().mamba.linear_attn_prefill_backend is not None
        or get_exec().mamba.linear_attn_backend != "triton"
        or get_exec().deterministic.enable_deterministic_inference
        or get_memory().enable_page_major_kv_layout
        or sm_major not in (9, 10)
    ):
        return None

    # SM100 runs the CUDA>=13 CuTe-DSL chunk kernel on a bf16 state pool;
    # SM90 runs the fused Hopper kernel on an fp32 state pool and tolerates
    # larger chunks. Everything outside these validated domains keeps Triton.
    cuda_version = torch.version.cuda
    if sm_major == 10:
        if cuda_version is None or int(cuda_version.split(".", 1)[0]) < 13:
            return None
        max_chunk = 8192
        expected_state_dtype = torch.bfloat16
    else:
        max_chunk = 32768
        expected_state_dtype = torch.float32

    chunk_size = get_schedule().chunked_prefill_size
    config = hybrid_gdn_config(model_runner.model_config)
    if (
        get_schedule().enable_dynamic_chunking
        or chunk_size is None
        or not 1 <= chunk_size <= max_chunk
        or getattr(config, "linear_key_head_dim", None) != 128
        or getattr(config, "linear_value_head_dim", None) != 128
        or model_runner.req_to_token_pool.mamba_pool.mamba_cache.temporal.dtype
        != expected_state_dtype
    ):
        return None

    from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
        is_flashinfer_gdn_prefill_available,
    )

    if not is_flashinfer_gdn_prefill_available():
        return None

    rank0_log(f"Defaulting SM{sm_major}0 GDN prefill backend to FlashInfer.")
    return "flashinfer"


def _validate_gdn_linear_attn_backends(backends: LinearAttnBackends) -> None:
    if (
        get_exec().deterministic.enable_deterministic_inference
        and backends.prefill.is_flashinfer()
    ):
        raise ValueError(
            "FlashInfer GDN prefill is not supported with "
            "--enable-deterministic-inference. Use "
            "--linear-attn-prefill-backend triton."
        )


class GDNKernelDispatcher:
    """Dispatches GDN kernel calls to the appropriate backend per mode."""

    def __init__(
        self,
        decode_backend: LinearAttnKernelBackend,
        prefill_backend: LinearAttnKernelBackend,
        verify_backend: Optional[LinearAttnKernelBackend] = None,
        gdn_mtp_cache_mode: str = "full",
    ):
        triton_kernel = TritonGDNKernel()
        self.tree_verify_kernel = triton_kernel

        cutedsl_kernel = None
        if decode_backend.is_triton():
            self.decode_kernel = triton_kernel
        elif decode_backend.is_intel_xpu():
            if not is_xpu():
                raise ValueError("--linear-attn-backend intel_xpu requires Intel XPU")
            # The fused SYCL kernel is dispatched via XpuGDNAttnBackend.forward_fused_gdn,
            # outside this dispatcher; Triton is the dispatcher-level kernel for requests
            # that hook doesn't handle (e.g. verify).
            self.decode_kernel = triton_kernel
        elif decode_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                CuteDSLGDNKernel,
            )

            cutedsl_kernel = CuteDSLGDNKernel()
            self.decode_kernel = cutedsl_kernel
        elif decode_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                FlashInferGDNKernel,
            )

            flashinfer_kernel = FlashInferGDNKernel()
            self.decode_kernel = flashinfer_kernel
        elif decode_backend.is_helion():
            raise ValueError(
                "The Helion linear-attention backend supports KDA only, not GDN."
            )
        else:
            raise ValueError(f"Unsupported GDN decode backend: {decode_backend}")

        if prefill_backend.is_triton():
            self.extend_kernel = triton_kernel
        elif prefill_backend.is_intel_xpu():
            if not is_xpu():
                raise ValueError("--linear-attn-backend intel_xpu requires Intel XPU")
            # See the decode branch above: intel_xpu uses Triton as its
            # dispatcher-level fallback kernel.
            self.extend_kernel = triton_kernel
        elif prefill_backend.is_cutedsl():
            if not is_cuda():
                raise ValueError("GDN CuTe DSL backend requires CUDA")
            # Reuse the CuteDSL kernel if already created for decode
            if cutedsl_kernel is None:
                from sglang.srt.layers.attention.linear.kernels.gdn_cutedsl import (
                    CuteDSLGDNKernel,
                )

                cutedsl_kernel = CuteDSLGDNKernel()
            # The CuteDSL prefill kernel only exists on SM100+ (Blackwell).
            # On SM90 (Hopper) fall back to Triton so users can pick
            # `cutedsl` uniformly across hardware.
            if cutedsl_kernel.supports_prefill:
                self.extend_kernel = cutedsl_kernel
            else:
                rank0_log(
                    "CuTe DSL GDN prefill is not supported on this GPU "
                    "(requires SM100+). Falling back to Triton for prefill."
                )
                self.extend_kernel = triton_kernel
        elif prefill_backend.is_flashinfer():
            if not is_cuda():
                raise ValueError("FlashInfer GDN backend requires CUDA")
            # Reuse the FlashInfer kernel if already created for decode
            if decode_backend.is_flashinfer():
                self.extend_kernel = flashinfer_kernel
            else:
                from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                    FlashInferGDNKernel,
                )

                flashinfer_kernel = FlashInferGDNKernel()
                self.extend_kernel = flashinfer_kernel
        elif prefill_backend.is_helion():
            raise ValueError(
                "The Helion linear-attention backend supports KDA only, not GDN."
            )
        else:
            raise ValueError(f"Unsupported GDN prefill backend: {prefill_backend}")

        # Verify kernel. An explicitly configured verify backend wins; the
        # historical auto rule (FlashInfer when the selected FlashInfer kernel
        # supports MTP verify) only applies when no explicit choice was made.
        # SM90 FlashInfer verify requires a fp32 SSM state, so e.g.
        # --mamba-ssm-dtype bfloat16 setups must be able to force Triton here.
        if verify_backend is not None and verify_backend.is_triton():
            self.verify_kernel = triton_kernel
            self.verify_kernel_is_flashinfer = False
        elif (
            decode_backend.is_flashinfer() or prefill_backend.is_flashinfer()
        ) and flashinfer_kernel.can_target_verify(gdn_mtp_cache_mode):
            self.verify_kernel = flashinfer_kernel
            self.verify_kernel_is_flashinfer = True
        else:
            self.verify_kernel = triton_kernel
            self.verify_kernel_is_flashinfer = False

        self.supports_packed_decode = getattr(
            self.decode_kernel, "supports_packed_decode", False
        )

        verify_suffix = (
            " (none-mode WY output-only)"
            if self.verify_kernel_is_flashinfer
            and not self.verify_kernel.supports_target_verify
            else ""
        )
        rank0_log(
            f"GDN kernel dispatcher: decode={self.decode_kernel.__class__.__name__}, "
            f"extend={self.extend_kernel.__class__.__name__}, "
            f"verify={self.verify_kernel.__class__.__name__}{verify_suffix} "
            f"packed_decode={self.supports_packed_decode}"
        )

    @property
    def extend_uses_state_checkpoints(self) -> bool:
        return self.extend_kernel.uses_state_checkpoints

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> Optional[torch.Tensor]:
        """Attempt packed decode. Returns output tensor or None if
        the decode kernel does not support packed decode."""
        if not self.supports_packed_decode:
            return None
        return self.decode_kernel.packed_decode(
            mixed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            num_v_heads=num_v_heads,
            head_v_dim=head_v_dim,
            **kwargs,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self.decode_kernel.decode(
            q,
            k,
            v,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> tuple:
        return self.extend_kernel.extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        # FlashInfer verify supports a linear MTP chain. Tree-shaped drafts
        # carry parent indices and must use Triton even when decode/prefill use
        # FlashInfer.
        verify_kernel = (
            self.tree_verify_kernel
            if kwargs.get("retrieve_parent_token") is not None
            else self.verify_kernel
        )
        return verify_kernel.target_verify(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )


class GDNAttnBackend(MambaAttnBackendBase):
    """Attention backend for GDN (Gated Delta Network) linear attention."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner: ModelRunner):
        _validate_gdn_linear_attn_backends(model_runner.linear_attn_backends)
        super().__init__(model_runner)
        self.conv_states_shape = (
            model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape
        )
        if not is_cpu() and not is_npu():
            assert (
                self.conv_states_shape[-1] < FLA_CHUNK_SIZE
            ), f"{self.conv_states_shape[-1]=} should be less than {FLA_CHUNK_SIZE}"

        backends = model_runner.linear_attn_backends
        self.linear_attn_backends = backends
        self.kernel_dispatcher = GDNKernelDispatcher(
            backends.decode,
            backends.prefill,
            backends.verify,
            model_runner.server_args.gdn_mtp_cache_mode,
        )
        if (
            os.getenv("SGLANG_WARMUP_GDN_PREFILL") == "1"
            and backends.prefill.is_flashinfer()
        ):
            self.kernel_dispatcher.extend_kernel.warmup_prefill(model_runner)
        # Sized past the pool for attn_tp-padded warmup/MLP-sync batches (see helper).
        self.verify_intermediate_state_indices = (
            build_verify_intermediate_state_indices(
                self.req_to_token_pool.size,
                model_runner.device,
            )
        )
        # RecoverSSM: rebuild the accepted SSM state after verify instead of
        # caching per-draft h. Resolved once from the mode -- server_args makes
        # none-mode exclusive with both ReplaySSM flags, so this single boolean
        # decides every RecoverSSM branch below without consulting which pool
        # buffers ReplaySSM's verify protocol happened to allocate.
        self._recover_ssm = model_runner.server_args.gdn_mtp_cache_mode == "none"
        # Per-layer persistent buffers used by gdn_mtp_cache_mode=none recovery.
        # Values are stable tensors or parameters; per-call sizes are derived
        # from runtime tensors because the dict spans multiple CUDA graph captures.
        self._no_cache_stash: Dict[int, Dict[str, torch.Tensor]] = {}
        # Cached once on first forward; stable across calls.
        self._no_cache_draft_token_num: Optional[int] = None
        # FlashInfer-recovery per-layer persistent token-major post-conv
        # buffer [pool_size, draft, conv_dim]. The verify conv writes into it (out=)
        # so recovery reads k/v as strided views — no stash copy. Allocated once
        # per layer (stable address for CUDA graph replay); empty and unused on the
        # Triton-recovery path (which uses the flat k/v stash instead).
        self._conv_out_persist: Dict[int, torch.Tensor] = {}
        # Hyperburst v6 Step 2: LumoTree verify workspace (set by HybridLinearAttnBackend)
        # and contiguous non-overlapping per-node conv state buffer [L, 1, max_w, D, 3].
        self._lumotree_ws = None
        self._tree_conv_states_pool: Optional[torch.Tensor] = None
        # Hyperburst v6 ReplaySSM v2 (opt-in SGLANG_GDN_REPLAYSSM_V2=1, default OFF):
        # Native SM120 Blackwell CUDA 1-pass FP8 H0 verify + exact split-FP32 K=8 flush.
        self._replayssm_v2 = None
        if self._recover_ssm and not is_cpu() and is_cuda():
            from sglang.srt.layers.attention.linear.kernels.gdn_replayssm_v2 import (
                get_or_create_replayssm_v2,
                is_replayssm_v2_enabled,
            )

            if is_replayssm_v2_enabled():
                gdn_cfg = hybrid_gdn_config(model_runner.model_config)
                tp_size = getattr(model_runner, "tp_size", 1) or 1
                self._replayssm_v2 = get_or_create_replayssm_v2(
                    self.req_to_token_pool,
                    num_k_heads=int(gdn_cfg.linear_num_key_heads) // tp_size,
                    num_v_heads=int(gdn_cfg.linear_num_value_heads) // tp_size,
                    head_k_dim=int(gdn_cfg.linear_key_head_dim),
                    head_v_dim=int(gdn_cfg.linear_value_head_dim),
                )

    def _fi_ab_stash(self, layer, draft_token_num: int, head_shape, dtype, device):
        """Allocate-or-return this layer's FlashInfer-recovery a/b stash.

        Shared by the verify forward and (with SGLANG_GDN_AB_STASH_DIRECT=1) the
        GDN projection, which writes a/b straight into ``[:batch_size]`` instead
        of copying them in afterwards. The buffers are allocated once per layer
        and never resized, so the addresses the recovery graphs capture stay
        valid.
        """
        stash_entry = self._no_cache_stash.get(layer.layer_id)
        if stash_entry is None or "conv_dims" not in stash_entry:
            pool_size = self.req_to_token_pool.size
            # Allocate outside inference_mode so buffers can be updated
            # across forward invocations.
            with torch.inference_mode(False):
                stash_entry = {
                    "a": torch.empty(
                        (pool_size, draft_token_num, *head_shape),
                        dtype=dtype,
                        device=device,
                    ),
                    "b": torch.empty(
                        (pool_size, draft_token_num, *head_shape),
                        dtype=dtype,
                        device=device,
                    ),
                    "A_log": layer.A_log,
                    "dt_bias": layer.dt_bias,
                    # A_log is always float32 (all GDN models define it
                    # with dtype=torch.float32). No detach or cast needed.
                    "A_log_f32": layer.A_log,
                }
            self._no_cache_stash[layer.layer_id] = stash_entry
        stash_entry["conv_dims"] = (
            layer.q_dim,
            layer.k_dim,
            layer.v_dim,
            layer.num_k_heads,
            layer.head_k_dim,
            layer.num_v_heads,
            layer.head_v_dim,
        )
        return stash_entry

    def gdn_ab_stash_out(
        self,
        layer,
        forward_batch: ForwardBatch,
        num_tokens: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        """Destinations for a/b so the projection writes the stash directly.

        Returns ``(a_out, b_out)`` as flat ``[num_tokens, num_v_heads]`` views of
        this layer's persistent RecoverSSM stash, or None when this call is not a
        FlashInfer-recovery target-verify (every other mode keeps allocating its
        own a/b). ``forward_extend`` detects the aliasing by data_ptr and skips
        the copy.
        """
        if not (_GDN_AB_STASH_DIRECT and self._recover_ssm):
            return None
        if self._replayssm_v2 is not None:
            return None
        if not forward_batch.forward_mode.is_target_verify():
            return None
        spec_info = forward_batch.spec_info
        draft_token_num = getattr(spec_info, "draft_token_num", None)
        if not draft_token_num or num_tokens % draft_token_num:
            return None
        batch_size = num_tokens // draft_token_num
        if batch_size > self.req_to_token_pool.size:
            return None
        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
            fi_recovery_kernel,
        )

        if fi_recovery_kernel(self) is None:
            return None
        stash_entry = self._fi_ab_stash(
            layer, draft_token_num, (layer.num_v_heads,), dtype, device
        )
        if (
            stash_entry["a"].shape[1] != draft_token_num
            or stash_entry["a"].shape[2] != layer.num_v_heads
            or stash_entry["a"].dtype != dtype
        ):
            return None
        return (
            stash_entry["a"][:batch_size].view(num_tokens, layer.num_v_heads),
            stash_entry["b"][:batch_size].view(num_tokens, layer.num_v_heads),
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        if (
            self._replayssm_v2 is not None
            and not forward_batch.forward_mode.is_target_verify()
            and self.forward_metadata.mamba_cache_indices is not None
        ):
            self._replayssm_v2.flush_slots_eager(
                self.forward_metadata.mamba_cache_indices
            )
        if (
            forward_batch.extend_prefix_lens is not None
            and not forward_batch.forward_mode.is_target_verify()
        ):
            self.forward_metadata.has_initial_states = (
                forward_batch.extend_prefix_lens > 0
            )
            if (
                self.forward_metadata.mamba_cache_indices is not None
                and self.forward_metadata.query_start_loc is not None
                and not is_cpu()
            ):
                self.forward_metadata.ssm_cache_indices_i64 = (
                    self.forward_metadata.mamba_cache_indices.clamp(min=0).to(
                        torch.int64
                    )
                )
                self.forward_metadata.cu_seqlens_i64 = (
                    self.forward_metadata.query_start_loc.to(torch.int64)
                )
        if self.forward_metadata.has_mamba_track_mask:
            self.forward_metadata.mamba_track_mask_indices = (
                forward_batch.mamba_track_mask.nonzero(as_tuple=True)[0]
            )
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[
                    self.forward_metadata.mamba_track_mask_indices
                ]
            )
            # Direct per-sequence track plan for small-M single-kernel GDN prefill
            # (fresh prefix_len==0 prompts only; writes aligned/unaligned checkpoints
            # directly into ssm_states. Cached prefix_len>0 continuations use FlashInfer
            # to stay bit-exact on long 48K/250K accumulated GDN states).
            ext_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
            pre_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)
            total_ext = sum(int(x) for x in ext_cpu) if ext_cpu is not None else 0
            has_any_prefix = (
                any(int(x) > 0 for x in pre_cpu) if pre_cpu is not None else True
            )
            if (
                not is_cpu()
                and not is_npu()
                and not has_any_prefix
                and gdn_prefill_zerocopy_enabled()
                and getattr(
                    self.kernel_dispatcher.extend_kernel,
                    "supports_pre_l2normed_alpha_beta",
                    False,
                )
                and not forward_batch.forward_mode.is_target_verify()
                and 0 < total_ext <= gdn_recurrent_prefill_max_m()
                and forward_batch.mamba_track_seqlens is not None
                and forward_batch.extend_prefix_lens is not None
                and forward_batch.extend_seq_lens is not None
            ):
                from sglang.srt.runtime_context import mamba_cache_chunk_size

                chunk_size = mamba_cache_chunk_size()
                t_mask = forward_batch.mamba_track_mask.to(dtype=torch.bool)
                t_idx = forward_batch.mamba_track_indices.to(dtype=torch.int32)
                ext_l = forward_batch.extend_seq_lens.to(dtype=torch.int32)
                rel_l = (
                    forward_batch.mamba_track_seqlens.to(dtype=torch.int32)
                    - forward_batch.extend_prefix_lens.to(dtype=torch.int32)
                )
                is_aligned = (rel_l % chunk_size) == 0
                step_t = torch.where(
                    is_aligned, ext_l, (rel_l // chunk_size) * chunk_size
                )
                valid_t = t_mask & (step_t > 0)
                self.forward_metadata.gdn_track_dst_per_seq = torch.where(
                    valid_t, t_idx, torch.full_like(t_idx, -1)
                )
                self.forward_metadata.gdn_track_step_per_seq = torch.where(
                    valid_t, step_t, torch.zeros_like(step_t)
                )
            elif self.kernel_dispatcher.extend_uses_state_checkpoints:
                from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                    maybe_build_flashinfer_checkpoint_plan,
                )

                maybe_build_flashinfer_checkpoint_plan(
                    forward_batch, self.forward_metadata, self.device
                )

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        if _is_hip and isinstance(mixed_qkv, torch.Tensor) and mixed_qkv.shape[0] == 0:
            return mixed_qkv.new_zeros((1, 0, layer.num_v_heads, layer.head_v_dim))

        layer_cache = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices
        # GDN ReplaySSM (slice 1a): per-layer ring slices + the once-per-forward
        # per-row write cursor. All None unless --enable-linear-replayssm, so the
        # legacy dispatch below is byte-identical when the flag is off.
        replayssm_write_pos = self.forward_metadata.replayssm_write_pos
        # GDN ReplaySSM (slice 2b): per-row force-flush at radix track
        # boundaries (None unless --enable-linear-replayssm). When present the
        # kernel folds the ring into temporal[slot] on the snapshot steps.
        replayssm_force_flush = self.forward_metadata.replayssm_force_flush
        replayssm_d = layer_cache.replayssm_d
        replayssm_k = layer_cache.replayssm_k
        replayssm_g = layer_cache.replayssm_g

        assert isinstance(mixed_qkv, torch.Tensor)
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,
            conv_states,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=cache_indices,
        )

        # Skip split + reshape + separate gating kernel by consuming
        # the packed mixed_qkv directly in a single fused Triton kernel.
        if self.kernel_dispatcher.supports_packed_decode:
            core_attn_out = self.kernel_dispatcher.packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
                replayssm_d=replayssm_d,
                replayssm_k=replayssm_k,
                replayssm_g=replayssm_g,
                replayssm_write_pos=replayssm_write_pos,
                replayssm_force_flush=replayssm_force_flush,
            )
            self._track_mamba_state_decode(
                forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
            )
            if (
                self._replayssm_v2 is not None
                and self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
                == self._replayssm_v2.num_layers - 1
            ):
                self._replayssm_v2.sync_fp8_slots(cache_indices)
            return core_attn_out

        query, key, value = torch.split(
            mixed_qkv,
            [layer.q_dim, layer.k_dim, layer.v_dim],
            dim=-1,
        )
        # Reshape from [bs, h*d] to [1, bs, h, d]
        bs = forward_batch.batch_size
        query = query.view(1, bs, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, bs, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, bs, layer.num_v_heads, layer.head_v_dim)

        core_attn_out = self.kernel_dispatcher.decode(
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )

        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )
        if (
            self._replayssm_v2 is not None
            and self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
            == self._replayssm_v2.num_layers - 1
        ):
            self._replayssm_v2.sync_fp8_slots(cache_indices)

        return core_attn_out

    def _forward_extend_strided_zerocopy(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        packed: StridedGDNPrefillInput,
    ):
        qkvz = packed.qkvz
        ba = packed.ba
        qkvz_scale = packed.qkvz_scale
        seq_len = qkvz.shape[0]

        if _is_hip and seq_len == 0:
            return qkvz.new_zeros((1, 0, layer.num_v_heads, layer.head_v_dim))

        forward_metadata = self.forward_metadata
        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices

        mamba_cache_params = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal

        has_initial_states = forward_metadata.has_initial_states
        if has_initial_states is None:
            has_initial_states = forward_batch.extend_prefix_lens > 0

        if forward_metadata.has_mamba_track_mask:
            conv_dim = layer.q_dim + layer.k_dim + layer.v_dim
            t_idx = forward_metadata.track_conv_indices
            tracked = qkvz[:, :conv_dim][t_idx]
            if qkvz_scale is not None:
                tracked = tracked * qkvz_scale.to(tracked.dtype)[t_idx].unsqueeze(-1)
            conv_states[forward_metadata.conv_states_mask_indices] = tracked.transpose(
                1, 2
            )

        fi_fast = bool(
            getattr(
                self.kernel_dispatcher.extend_kernel,
                "supports_pre_l2normed_alpha_beta",
                False,
            )
        )
        # _gdn_strided_conv1d_split_l2norm_kernel honors conv_states.stride(0) natively,
        # so conv_states needs no gather/scatter even on non-contiguous page-major pools.
        query, key, value = gdn_strided_conv1d_split_l2norm(
            qkvz,
            layer.conv_weights,
            layer.bias,
            conv_states,
            has_initial_states,
            cache_indices,
            query_start_loc,
            layer.num_q_heads,
            layer.num_k_heads,
            layer.num_v_heads,
            layer.head_k_dim,
            layer.head_v_dim,
            qkvz_scale=qkvz_scale,
            activation=layer.activation,
            fuse_l2norm=fi_fast,
            seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
        )

        track_dst = forward_metadata.gdn_track_dst_per_seq
        track_step = forward_metadata.gdn_track_step_per_seq
        has_direct_track = track_dst is not None and track_step is not None
        needs_track_h = bool(
            forward_metadata.has_mamba_track_mask
            and not has_direct_track
            and forward_metadata.track_ssm_h_src is not None
            and forward_metadata.track_ssm_h_src.numel() > 0
        )
        pre_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        has_any_prefix = (
            any(int(x) > 0 for x in pre_cpu) if pre_cpu is not None else True
        )
        use_small_m_recurrent = (
            fi_fast
            and not is_cpu()
            and not is_npu()
            and not has_any_prefix
            and seq_len <= gdn_recurrent_prefill_max_m()
            and (has_direct_track or (forward_metadata.num_state_checkpoints == 0 and not needs_track_h))
            and layer.head_k_dim == 128
            and layer.head_v_dim == 128
            and layer.num_v_heads % layer.num_q_heads == 0
        )
        if use_small_m_recurrent:
            core_attn_out = gdn_small_m_recurrent_prefill(
                q=query,
                k=key,
                v=value,
                ba=ba,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                has_initial_states=has_initial_states,
                cu_seqlens=query_start_loc,
                track_dst_per_seq=track_dst if has_direct_track else None,
                track_step_per_seq=track_step if has_direct_track else None,
            )
            if forward_metadata.has_mamba_track_mask and not has_direct_track:
                self._track_mamba_state_extend(
                    forward_batch, None, ssm_states, forward_metadata
                )
            if (
                self._replayssm_v2 is not None
                and self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
                == self._replayssm_v2.num_layers - 1
            ):
                self._replayssm_v2.sync_fp8_slots(cache_indices)
            return core_attn_out
        else:
            needs_ssm_gather = (
                not is_cpu()
                and not fi_fast
                and not ssm_states.is_contiguous()
            )
            if needs_ssm_gather:
                ssm_states_arg = ssm_states[cache_indices].contiguous()
                state_cache_indices = torch.arange(
                    cache_indices.shape[0],
                    device=cache_indices.device,
                    dtype=cache_indices.dtype,
                )
            else:
                ssm_states_arg = ssm_states
                state_cache_indices = cache_indices
            if fi_fast:
                g, beta = gdn_gating_alpha_beta_from_ba(
                    layer.A_log,
                    ba,
                    layer.dt_bias,
                    layer.num_v_heads,
                )
            else:
                b_s = ba[:, : layer.num_v_heads]
                a_s = ba[:, layer.num_v_heads :]
                g, beta = fused_gdn_gating(layer.A_log, a_s, b_s, layer.dt_bias)

            core_attn_out, last_recurrent_state, h = self.kernel_dispatcher.extend(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                ssm_states=ssm_states_arg,
                cache_indices=state_cache_indices,
                query_start_loc=query_start_loc,
                state_checkpoint_cu_starts=forward_metadata.state_checkpoint_cu_starts,
                num_state_checkpoints=forward_metadata.num_state_checkpoints,
                state_checkpoint_every_n_tokens=(
                    forward_metadata.state_checkpoint_every_n_tokens
                ),
                pre_l2normed=fi_fast,
                alpha_beta_ready=fi_fast,
                ssm_cache_indices_i64=(
                    None if needs_ssm_gather else forward_metadata.ssm_cache_indices_i64
                ),
                cu_seqlens_i64=forward_metadata.cu_seqlens_i64,
            )

            if is_npu() and last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
                ssm_states[cache_indices] = last_recurrent_state

            if needs_ssm_gather:
                ssm_states[cache_indices] = ssm_states_arg

        if forward_metadata.has_mamba_track_mask:
            self._track_mamba_state_extend(
                forward_batch, h, ssm_states, forward_metadata
            )
        if (
            self._replayssm_v2 is not None
            and self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
            == self._replayssm_v2.num_layers - 1
        ):
            self._replayssm_v2.sync_fp8_slots(cache_indices)

        return core_attn_out

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...], StridedGDNPrefillInput],
        a: Optional[torch.Tensor],
        b: Optional[torch.Tensor],
        **kwargs,
    ):
        if isinstance(mixed_qkv, StridedGDNPrefillInput):
            return self._forward_extend_strided_zerocopy(
                layer=layer,
                forward_batch=forward_batch,
                packed=mixed_qkv,
            )
        assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = mixed_qkv.shape[0]

        if _is_hip and seq_len == 0:
            return mixed_qkv.new_zeros((1, 0, layer.num_v_heads, layer.head_v_dim))

        is_target_verify = forward_batch.forward_mode.is_target_verify()
        forward_metadata = self.forward_metadata

        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices
        retrieve_next_token = forward_metadata.retrieve_next_token
        retrieve_next_sibling = forward_metadata.retrieve_next_sibling
        retrieve_parent_token = forward_metadata.retrieve_parent_token

        mamba_cache_params = self.req_to_token_pool.mamba2_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        if is_target_verify:
            assert isinstance(mamba_cache_params, MambaPool.SpeculativeState)
            # In cache_mode=none, target verify skips intermediate SSM writes;
            # accepted h_K is recovered after verification.
            intermediate_state_cache = mamba_cache_params.intermediate_ssm
            intermediate_conv_window_cache = (
                mamba_cache_params.intermediate_conv_window[0]
            )
            intermediate_state_indices = self.verify_intermediate_state_indices
        else:
            has_initial_states = forward_metadata.has_initial_states
            if has_initial_states is None:
                has_initial_states = forward_batch.extend_prefix_lens > 0

        # Page-major envelope: the prefill kernels (CUDA causal_conv1d_fwd,
        # chunk_gated_delta_rule) write state back in place assuming a contiguous
        # slot layout, so they silently drop the write to the strided envelope
        # pool. Run them on contiguous per-sequence copies (identity-indexed) and
        # scatter the result back. No-op for the default contiguous pool.
        # CPU kernels (causal_conv1d_fwd_cpu, chunk_gated_delta_rule_cpu) use
        # proper indexed writes and handle non-contiguous pools directly via
        # cache_indices, so the gather/scatter round-trip is unnecessary on CPU.
        # TODO(ch-wan): drop these .contiguous() copies by making the prefill conv
        # and chunk_gated_delta_rule kernels honor the pool's real slot stride +
        # int64 indexing, like packed_decode / causal_conv1d_update already do.
        needs_state_gather = (
            (not is_target_verify)
            and (not is_cpu())
            and (not conv_states.is_contiguous() or not ssm_states.is_contiguous())
        )
        if needs_state_gather:
            conv_states_contig = conv_states[cache_indices].contiguous()
            ssm_states_contig = ssm_states[cache_indices].contiguous()
            state_cache_indices = torch.arange(
                cache_indices.shape[0],
                device=cache_indices.device,
                dtype=cache_indices.dtype,
            )
        else:
            conv_states_contig = conv_states
            ssm_states_contig = ssm_states
            state_cache_indices = cache_indices

        _use_lumotree_gdn = False
        _lumotree_ws = None
        if is_target_verify:
            batch_size = seq_len // forward_batch.spec_info.draft_token_num
            draft_token_num = forward_batch.spec_info.draft_token_num
            _lumotree_ws = getattr(self, "_lumotree_ws", None)
            if _lumotree_ws is not None and batch_size == 1 and self._recover_ssm:
                from sglang.srt.speculative.lumotree_triton import (
                    dynamic_tree_widths,
                    gdn_tree_wy_enabled,
                )

                if gdn_tree_wy_enabled() and draft_token_num in dynamic_tree_widths():
                    _use_lumotree_gdn = True

            use_replayssm_v2 = bool(
                self._replayssm_v2 is not None
                and not _use_lumotree_gdn
                and retrieve_parent_token is None
                and 1 <= draft_token_num <= 32
            )
            # cache_mode=none accepted-state recovery uses the FlashInfer state
            # kernel (k/v read as strided views of a persistent conv-out
            # buffer) when the decode kernel is FlashInfer + bf16 state pool;
            # otherwise the Triton recover kernel with a flat k/v stash. Decided
            # here so the verify conv can write out= for the FI path (and the
            # stash below matches the recovery kernel's layout).
            if use_replayssm_v2:
                _use_fi_recovery = False
            else:
                from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
                    fi_recovery_kernel,
                )

                _use_fi_recovery = fi_recovery_kernel(self) is not None
            mixed_qkv_reshaped = mixed_qkv.view(
                batch_size, draft_token_num, -1
            ).transpose(1, 2)
            # FI recovery: write the post-conv output straight into a
            # persistent token-major buffer [pool_size, draft, conv_dim] so
            # recovery reads k/v as strided views (no k/v stash copy). The out=
            # arg is pbuf[:bs].transpose(1, 2) — shape [bs, conv_dim, draft] with
            # the same strides empty_like(x) would produce, so the downstream
            # transpose/view stays a no-copy view and the buffer address is stable
            # across CUDA graph capture/replay.
            _conv_out_arg = None
            if self._recover_ssm and (_use_fi_recovery or _use_lumotree_gdn):
                conv_dim = mixed_qkv_reshaped.shape[1]
                pool_size = self.req_to_token_pool.size
                pbuf = self._conv_out_persist.get(layer.layer_id)
                if (
                    pbuf is None
                    or pbuf.shape[0] < pool_size
                    or pbuf.shape[1] != draft_token_num
                    or pbuf.shape[2] != conv_dim
                ):
                    with torch.inference_mode(False):
                        pbuf = torch.empty(
                            (pool_size, draft_token_num, conv_dim),
                            dtype=mixed_qkv_reshaped.dtype,
                            device=mixed_qkv_reshaped.device,
                        )
                    self._conv_out_persist[layer.layer_id] = pbuf
                _conv_out_arg = pbuf[:batch_size].transpose(1, 2)
            if _use_lumotree_gdn:
                from sglang.srt.speculative.lumotree_triton import (
                    lumotree_gdn_conv1d_triton,
                )

                conv_dim = mixed_qkv_reshaped.shape[1]
                mamba_caches_all = self.req_to_token_pool.get_speculative_mamba2_params_all_layers()
                num_mamba_layers = mamba_caches_all.conv[0].shape[0]
                state_len = conv_states.shape[-1]
                if (
                    self._tree_conv_states_pool is None
                    or self._tree_conv_states_pool.shape[0] != num_mamba_layers
                    or self._tree_conv_states_pool.shape[2] < _lumotree_ws.max_w
                    or self._tree_conv_states_pool.shape[3] != conv_dim
                ):
                    with torch.inference_mode(False):
                        self._tree_conv_states_pool = torch.zeros(
                            (
                                num_mamba_layers,
                                1,
                                _lumotree_ws.max_w,
                                conv_dim,
                                state_len,
                            ),
                            dtype=conv_states.dtype,
                            device=conv_states.device,
                        )
                mamba_idx = self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
                out_tok_major = pbuf[0]
                lumotree_gdn_conv1d_triton(
                    mixed_qkv.view(draft_token_num, conv_dim),
                    conv_states,
                    cache_indices[:1],
                    layer.conv_weights,
                    layer.bias,
                    _lumotree_ws.anc_k3[:draft_token_num],
                    out_tok_major,
                    self._tree_conv_states_pool[mamba_idx, 0, :draft_token_num],
                    activation=layer.activation,
                )
                mixed_qkv = out_tok_major
            else:
                from sglang.srt.speculative.vt_kernels import dense_verify_lengths

                vt_lens = dense_verify_lengths(
                    forward_batch, seq_len, mixed_qkv_reshaped.device
                )
                mixed_qkv_processed = causal_conv1d_update(
                    mixed_qkv_reshaped,
                    conv_states,
                    layer.conv_weights,
                    layer.bias,
                    layer.activation,
                    conv_state_indices=cache_indices[:batch_size],
                    intermediate_conv_window=intermediate_conv_window_cache,
                    intermediate_state_indices=intermediate_state_indices[:batch_size],
                    retrieve_next_token=retrieve_next_token,
                    retrieve_next_sibling=retrieve_next_sibling,
                    retrieve_parent_token=retrieve_parent_token,
                    out=_conv_out_arg,
                    vt_lens=vt_lens,
                )
                mixed_qkv = mixed_qkv_processed.transpose(1, 2).view(seq_len, -1)
                if use_replayssm_v2:
                    if self._no_cache_draft_token_num is None:
                        self._no_cache_draft_token_num = draft_token_num
                    mixed_3d = mixed_qkv.unflatten(0, (batch_size, draft_token_num))
                    q_v = mixed_3d[:, :, : layer.q_dim].unflatten(
                        2, (layer.num_q_heads, layer.head_q_dim)
                    )
                    k_v = mixed_3d[
                        :, :, layer.q_dim : layer.q_dim + layer.k_dim
                    ].unflatten(2, (layer.num_k_heads, layer.head_k_dim))
                    v_v = mixed_3d[
                        :,
                        :,
                        layer.q_dim + layer.k_dim : layer.q_dim + layer.k_dim + layer.v_dim,
                    ].unflatten(2, (layer.num_v_heads, layer.head_v_dim))
                    a_v = a.unflatten(0, (batch_size, draft_token_num))
                    b_v = b.unflatten(0, (batch_size, draft_token_num))
                    core_attn_out = self._replayssm_v2.verify_layer(
                        layer_id=layer.layer_id,
                        q=q_v,
                        k=k_v,
                        v=v_v,
                        a=a_v,
                        b=b_v,
                        A_log=layer.A_log,
                        dt_bias=layer.dt_bias,
                        cache_indices=cache_indices[:batch_size],
                        scale=layer.head_k_dim**-0.5,
                    )
                    return core_attn_out.view(
                        1, seq_len, layer.num_v_heads, layer.head_v_dim
                    )
        else:
            mixed_qkv = mixed_qkv.transpose(0, 1)
            if forward_metadata.has_mamba_track_mask:
                mixed_qkv_to_track = mixed_qkv[
                    :, forward_metadata.track_conv_indices
                ].transpose(0, 1)
                conv_states[forward_metadata.conv_states_mask_indices] = (
                    mixed_qkv_to_track
                )

            mixed_qkv = causal_conv1d_fn(
                mixed_qkv,
                layer.conv_weights,
                layer.bias,
                activation=layer.activation,
                conv_states=conv_states_contig,
                has_initial_state=has_initial_states,
                cache_indices=state_cache_indices,
                query_start_loc=query_start_loc,
                seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            ).transpose(0, 1)[:seq_len]

        actual_seq_len = mixed_qkv.shape[0]
        qkv_dim = layer.q_dim + layer.k_dim + layer.v_dim
        if (is_cuda() or is_hip() or is_xpu()) and qkv_dim <= MAX_FUSED_QKV_SPLIT_DIM:
            query, key, value = fused_qkv_split_gdn_prefill(
                mixed_qkv,
                layer.num_q_heads,
                layer.num_k_heads,
                layer.num_v_heads,
                layer.head_q_dim,
                layer.head_k_dim,
                layer.head_v_dim,
            )
        else:
            query, key, value = torch.split(
                mixed_qkv,
                [layer.q_dim, layer.k_dim, layer.v_dim],
                dim=-1,
            )
            query = query.view(1, actual_seq_len, layer.num_q_heads, layer.head_q_dim)
            key = key.view(1, actual_seq_len, layer.num_k_heads, layer.head_k_dim)
            value = value.view(1, actual_seq_len, layer.num_v_heads, layer.head_v_dim)

        if is_target_verify:
            # ReplaySSM verify protocols: fold-every-commit (ring-write during
            # verify, fold on commit), circular ring, or the snapshotting
            # fallback when neither ring is allocated.
            mamba_pool = self.req_to_token_pool.mamba_pool
            use_replayssm_fold = (
                mamba_cache_params.replayssm_rawv is not None
                and getattr(mamba_pool, "replayssm_spec_fold", False)
                and not getattr(mamba_pool, "replayssm_is_kda", False)
            )
            use_replayssm_spec = (
                mamba_cache_params.replayssm_d is not None
                and getattr(mamba_pool, "replayssm_cache_base", None) is not None
                and not getattr(mamba_pool, "replayssm_is_kda", False)
            )

            # RecoverSSM (gdn_mtp_cache_mode=none, mutually exclusive with
            # ReplaySSM): keep post-conv GDN inputs for accepted-state recovery.
            # Persistent buffers give CUDA graph replay stable addresses.
            if self._recover_ssm:
                draft_token_num = forward_batch.spec_info.draft_token_num
                pool_size = self.req_to_token_pool.size
                max_tokens = pool_size * draft_token_num
                actual_seq_len = query.shape[1]
                batch_size = actual_seq_len // draft_token_num

                stash_entry = self._no_cache_stash.get(layer.layer_id)
                if _use_fi_recovery or _use_lumotree_gdn:
                    # FlashInfer recovery: k/v are strided views of the
                    # persistent conv-out buffer written above via out=, so only
                    # a/b (projection outputs), the gating params, and the slice
                    # geometry are stashed. FlashInfer wants [B, T, H] tensors, so
                    # a/b are pre-shaped [pool_size, T, ...] — a [:B] slice already
                    # has the right shape. The presence of "conv_dims" also tells
                    # recovery to take the FI / conv-out-view path.
                    stash_entry = self._fi_ab_stash(
                        layer, draft_token_num, a.shape[1:], a.dtype, a.device
                    )
                    # a/b arrive flat [B*T, ...]; view into [B, T, ...] before the
                    # in-place copy. k/v are NOT copied — recovery reads them from
                    # _conv_out_persist views. With SGLANG_GDN_AB_STASH_DIRECT=1
                    # the projection already wrote into these very buffers
                    # (gdn_ab_stash_out); the alias test skips the redundant copy.
                    if a.data_ptr() != stash_entry["a"].data_ptr():
                        stash_entry["a"][:batch_size].copy_(
                            a.view(batch_size, draft_token_num, *a.shape[1:])
                        )
                    if b.data_ptr() != stash_entry["b"].data_ptr():
                        stash_entry["b"][:batch_size].copy_(
                            b.view(batch_size, draft_token_num, *b.shape[1:])
                        )
                else:
                    # Triton recovery: flat stash holds the post-conv k/v + a/b
                    # (the Triton recover kernel reads flat [rows, tokens, ...]
                    # tensors). No conv-out buffer / views on this path.
                    needs_realloc = (
                        stash_entry is None
                        or "conv_dims" in stash_entry
                        or stash_entry["k"].shape[1] < max_tokens
                    )
                    if needs_realloc:
                        with torch.inference_mode(False):
                            stash_entry = {
                                "k": torch.empty(
                                    (key.shape[0], max_tokens, *key.shape[2:]),
                                    dtype=key.dtype,
                                    device=key.device,
                                ),
                                "v": torch.empty(
                                    (value.shape[0], max_tokens, *value.shape[2:]),
                                    dtype=value.dtype,
                                    device=value.device,
                                ),
                                "a": torch.empty(
                                    (max_tokens, *a.shape[1:]),
                                    dtype=a.dtype,
                                    device=a.device,
                                ),
                                "b": torch.empty(
                                    (max_tokens, *b.shape[1:]),
                                    dtype=b.dtype,
                                    device=b.device,
                                ),
                                "A_log": layer.A_log,
                                "dt_bias": layer.dt_bias,
                                # A_log is always float32 (all GDN models define it
                                # with dtype=torch.float32). No detach or cast needed.
                                "A_log_f32": layer.A_log,
                            }
                        self._no_cache_stash[layer.layer_id] = stash_entry
                    # Flat layout: copy the B*T-token slice as-is.
                    stash_entry["k"][:, :actual_seq_len].copy_(key)
                    stash_entry["v"][:, :actual_seq_len].copy_(value)
                    stash_entry["a"][:actual_seq_len].copy_(a)
                    stash_entry["b"][:actual_seq_len].copy_(b)

                # Do not store per-call sizes or tensor aliases in the stash;
                # eager recovery derives them from current runtime tensors.
                if self._no_cache_draft_token_num is None:
                    self._no_cache_draft_token_num = (
                        forward_batch.spec_info.draft_token_num
                    )
            if _use_lumotree_gdn:
                from sglang.srt.layers.attention.linear.kernels.gdn_tree_wy_schur import (
                    gdn_tree_wy_output_only,
                )

                core_attn_out = gdn_tree_wy_output_only(
                    A_log=layer.A_log.detach(),
                    a=a.view(1, draft_token_num, layer.num_v_heads),
                    dt_bias=layer.dt_bias.detach(),
                    q=query,
                    k=key,
                    v=value,
                    b=b.view(1, draft_token_num, layer.num_v_heads),
                    initial_state_source=ssm_states,
                    initial_state_indices=cache_indices[:1],
                    parents=_lumotree_ws.parents[:draft_token_num].unsqueeze(0),
                )
            elif use_replayssm_fold:
                core_attn_out = self._replayssm_fold_target_verify(
                    layer=layer,
                    query=query,
                    key=key,
                    value=value,
                    a=a,
                    b=b,
                    layer_cache=mamba_cache_params,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    retrieve_parent_token=retrieve_parent_token,
                )
            elif use_replayssm_spec:
                core_attn_out = self._replayssm_target_verify(
                    layer=layer,
                    query=query,
                    key=key,
                    value=value,
                    a=a,
                    b=b,
                    mamba_pool=mamba_pool,
                    layer_cache=mamba_cache_params,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    draft_token_num=forward_batch.spec_info.draft_token_num,
                )
            else:
                # full mode: verify snapshots per-draft h_K into intermediate_ssm.
                # none mode: intermediate_state_cache is None -> the FI WY verify
                # runs output-only; the accepted state is recomputed after verify.
                #
                # Outside none-mode a None buffer means ReplaySSM reached the
                # recurrent fallback its pool gates the snapshots off for -- the
                # kernel would then write no h_K and the commit would replay a
                # frozen state, a silent mis-decode. Keep it loud (upstream's
                # guard, widened only by the none-mode arm).
                assert intermediate_state_cache is not None or self._recover_ssm, (
                    "recurrent target_verify fallback requires intermediate_ssm, "
                    "which is not allocated under --enable-linear-replayssm-spec"
                )
                core_attn_out = self.kernel_dispatcher.target_verify(
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    q=query,
                    k=key,
                    v=value,
                    a=a,
                    b=b,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    intermediate_states_buffer=intermediate_state_cache,
                    intermediate_state_indices=intermediate_state_indices,
                    cache_steps=forward_batch.spec_info.draft_token_num,
                    retrieve_parent_token=retrieve_parent_token,
                )
        else:
            g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)
            core_attn_out, last_recurrent_state, h = self.kernel_dispatcher.extend(
                q=query,
                k=key,
                v=value,
                g=g,
                beta=beta,
                ssm_states=ssm_states_contig,
                cache_indices=state_cache_indices,
                query_start_loc=query_start_loc,
                state_checkpoint_cu_starts=(
                    forward_metadata.state_checkpoint_cu_starts
                ),
                num_state_checkpoints=forward_metadata.num_state_checkpoints,
                state_checkpoint_every_n_tokens=(
                    forward_metadata.state_checkpoint_every_n_tokens
                ),
            )

            if is_npu() and last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
                ssm_states[cache_indices] = last_recurrent_state

            if needs_state_gather:
                # Scatter the in-place-updated contiguous copies back to the
                # strided envelope pool (advanced indexing handles the strides).
                conv_states[cache_indices] = conv_states_contig
                ssm_states[cache_indices] = ssm_states_contig

            if forward_metadata.has_mamba_track_mask:
                self._track_mamba_state_extend(
                    forward_batch, h, ssm_states, forward_metadata
                )
            if (
                self._replayssm_v2 is not None
                and self.req_to_token_pool.mamba2_layer_index(layer.layer_id)
                == self._replayssm_v2.num_layers - 1
            ):
                self._replayssm_v2.sync_fp8_slots(cache_indices)

        return core_attn_out

    def _replayssm_fold_target_verify(
        self,
        *,
        layer: RadixLinearAttention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        layer_cache: "MambaPool.SpeculativeState",
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        retrieve_parent_token: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Ring-writing verify; the commit fold replays the accepted prefix
        into ``temporal``. Uses the vendored CuTe DSL MTP kernel when the
        dispatcher selected the FlashInfer bf16-state verify, else the Triton
        recurrent kernel (both store the same raw window)."""
        from sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent import (
            fused_sigmoid_gating_delta_rule_update,
        )

        assert retrieve_parent_token is None, (
            "ReplaySSM fold-every-commit supports a linear draft chain only "
            "(topk <= 1); EAGLE tree verify must use the recurrent verify."
        )
        seq_len = query.shape[1]
        batch_size = query_start_loc.shape[0] - 1
        draft_token_num = seq_len // batch_size
        if (
            self.kernel_dispatcher.verify_kernel_is_flashinfer
            and ssm_states.dtype == torch.bfloat16
            and draft_token_num >= 3
        ):
            from sglang.kernels.ops.attention.cutedsl_gdn_mtp_ring import (
                gated_delta_rule_mtp,
            )

            num_v_heads = value.shape[2]
            head_v_dim = value.shape[3]
            out = gated_delta_rule_mtp(
                A_log=layer.A_log.detach(),
                a=a.view(batch_size, draft_token_num, num_v_heads),
                dt_bias=layer.dt_bias.detach(),
                q=query.view(batch_size, draft_token_num, *query.shape[2:]),
                k=key.view(batch_size, draft_token_num, *key.shape[2:]),
                v=value.view(batch_size, draft_token_num, num_v_heads, head_v_dim),
                b=b.view(batch_size, draft_token_num, num_v_heads),
                initial_state_source=ssm_states,
                initial_state_indices=cache_indices,
                use_qk_l2norm_in_kernel=True,
                disable_state_update=True,
                cache_ring=True,
                replayssm_rawv=layer_cache.replayssm_rawv,
                replayssm_rawk=layer_cache.replayssm_rawk,
                replayssm_g=layer_cache.replayssm_g,
                replayssm_beta=layer_cache.replayssm_beta,
            )
            return out.view(1, seq_len, num_v_heads, head_v_dim)
        return fused_sigmoid_gating_delta_rule_update(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=False,
            disable_state_update=True,
            cache_ring=True,
            replayssm_rawv=layer_cache.replayssm_rawv,
            replayssm_rawk=layer_cache.replayssm_rawk,
            replayssm_g=layer_cache.replayssm_g,
            replayssm_beta=layer_cache.replayssm_beta,
        )

    def _replayssm_target_verify(
        self,
        *,
        layer: RadixLinearAttention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        mamba_pool: MambaPool,
        layer_cache: "MambaPool.SpeculativeState",
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        draft_token_num: int,
    ) -> torch.Tensor:
        """ReplaySSM GDN spec-verify (Part B of #28511).

        Reconstructs the verify output for the whole draft window from the frozen
        checkpoint (``temporal``) + the per-slot circular ``(d, k, g)`` ring, and
        appends this window's drafts to the rings (chunked ``d`` for output
        reconstruction; raw ``v`` / pre-norm ``k`` / fp32 ``beta`` for the
        closed-loop exact fold that replays the recurrent update into the fp32
        checkpoint at flush). The rings are PER-LAYER
        (sliced via ``mamba2_layer_cache``), while the cursors (write_pos,
        cache_base, is_flush) are PER-SLOT pool attributes shared by all GDN layers
        of the step; the cursors persist across steps and are advanced once per step
        by the worker (commit_gdn_replayssm_spec) -- here we only read them and
        write this step's ring entries. GDN has K == V, so ``temporal``
        ([slots, HV, K, V]) is consumed directly as the kernel's [slots, HV, V, K]
        checkpoint.
        """
        from sglang.kernels.ops.attention.fla.gdn_replayssm_spec_decode import (
            gdn_replayssm_spec_decode,
        )

        H, K = layer.num_k_heads, layer.head_k_dim
        HV, V = layer.num_v_heads, layer.head_v_dim
        # q/k/v may be [1, seq, *] (fallback split) or [seq, *] (fused split);
        # derive the packed token count from numel so both layouts flatten.
        seq_len = query.numel() // (H * K)
        q = query.reshape(seq_len, H, K)
        k = key.reshape(seq_len, H, K)
        v = value.reshape(seq_len, HV, V)
        a = a.reshape(seq_len, HV)
        b = b.reshape(seq_len, HV)
        d_cache = layer_cache.replayssm_d  # [slots, HV, L, V]
        max_cache_len = d_cache.shape[-2]  # ring length L
        out = q.new_empty(seq_len, HV, V)
        gdn_replayssm_spec_decode(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            checkpoint_state=layer_cache.temporal,
            d_cache=d_cache,
            k_cache=layer_cache.replayssm_k,
            g_cache=layer_cache.replayssm_g,
            # Closed-loop exact-fold rings: raw v / raw pre-norm k / fp32 beta.
            # The flush replays these through the recurrent update (bit-identical
            # to the recurrent baseline) instead of folding `d` open-loop.
            rawv_cache=layer_cache.replayssm_rawv,
            rawk_cache=layer_cache.replayssm_rawk,
            beta_cache=layer_cache.replayssm_beta,
            out=out,
            query_start_loc=query_start_loc,
            ssm_state_indices=cache_indices,
            # Per-slot cursors live on the pool (shared across all GDN layers),
            # NOT in forward_metadata: the verify kernel reads/writes them
            # block-keyed via ssm_state_indices and must NOT advance write_pos
            # (the worker does that after acceptance), so the decode-path
            # forward_metadata.replayssm_write_pos snapshot is not used here.
            write_pos=mamba_pool.replayssm_write_pos,
            cache_base=mamba_pool.replayssm_cache_base,
            is_flush=mamba_pool.replayssm_is_flush,
            max_cache_len=max_cache_len,
            max_spec_len=draft_token_num,
            scale=K**-0.5,
            use_qk_l2norm_in_kernel=True,
            # SGLang marks invalid/padding requests with a negative mamba slot
            # index (valid slots start at 0), so the kernel's "null block"
            # sentinel is -1, not the vLLM default of 0.
            null_block_id=-1,
        )
        # Match the recurrent target_verify output shape (== value.shape).
        return out.reshape(value.shape)
