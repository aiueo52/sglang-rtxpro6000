# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional

import msgspec
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.srt.layers.hc_mix_triton import fused_hc_mix, fused_hc_mix_supported
from sglang.srt.layers.hc_prefill_triton import (
    HC_PREFILL_MIN_M as _HC_PREFILL_MIN_M,
    hc_combine_apply_norm_prefill as _hc_combine_apply_norm_prefill,
    hc_combine_apply_only_prefill as _hc_combine_apply_only_prefill,
    hc_mix_from_normed_prefill as _hc_mix_from_normed_prefill,
    hc_prefill_fused_mode as _hc_prefill_fused_mode,
    hc_prefill_split_winj_enabled as _hc_prefill_split_winj_enabled,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.model_executor.runner import get_is_capture_mode as _hc_get_is_capture_mode

logger = logging.getLogger(__name__)

_HC_FUSED = os.environ.get("SGLANG_HC_FUSED", "0") == "1"
# Single-launch combine (gate + apply in one Triton kernel), see
# sglang.srt.layers.hc_combine_fused_triton. Replaces the sgl-kernel
# hc_combine_gate + hc_combine_apply pair (2 launches x 96 boundaries per step).
_HC_COMBINE_FUSED = os.environ.get("SGLANG_HC_COMBINE_FUSED", "0") == "1"
_HC_MIX2 = os.environ.get("SGLANG_HC_MIX2", "0") == "1"
_HC_MIX2_MAX_ROWS = int(os.environ.get("SGLANG_HC_MIX2_MAX_ROWS", "16"))
_HC_MIX2_FP8 = os.environ.get("SGLANG_HC_MIX2_FP8", "0") == "1"
# The bf16 mix weights are only needed by the prefill / fallback GEMM path; with
# this on they are dropped after quantization (-13 MB per GatedResidual) and that
# path dequantizes on the fly instead.
_HC_MIX2_FP8_DROP_BF16 = os.environ.get("SGLANG_HC_MIX2_FP8_DROP_BF16", "0") == "1"
_HC_MIX_FP8 = os.environ.get("SGLANG_HC_MIX_FP8", "0") == "1"
_HC_GATE_IN_K1 = os.environ.get("SGLANG_HC_GATE_IN_K1", "1") == "1"
_HC_UP_PERM = os.environ.get("SGLANG_HC_UP_PERM", "1") == "1"
_HB_1K_HC_MODE = os.environ.get("HB_1K_HC_MODE", "").strip().lower()
_SM120_HC_FUSED_K1K2 = os.environ.get("SGLANG_SM120_HC_FUSED_K1K2", "0").lower() in (
    "1", "true", "yes", "on"
)
_SM120_HC_FUSED_K1K2_MAX_M = min(
    16, max(1, int(os.environ.get("SGLANG_SM120_HC_FUSED_K1K2_MAX_M", "8") or "8"))
)
_HB_HC_LOGGED: set = set()


def _hc_apply_mix_fused() -> bool:
    """R7: fold the combine apply into the next boundary's HC mix K0."""
    from sglang.srt.environ import envs

    return bool(envs.SGLANG_HC_APPLY_MIX_FUSED.get())


def _hc_layer_apply_fused() -> bool:
    """H2: the same fold at the layer->layer boundary.

    R7 covers the attention->MoE boundary, where the combine and the next mix
    are two statements of one method. The MoE->next-attention boundary needs
    the combine deferred across the model loop, so the decision lives in
    `Qwen4ExpLayerExtensionMixin`; this flag only says the kernel side is
    allowed to serve it.
    """
    from sglang.srt.environ import envs

    return bool(envs.SGLANG_HC_LAYER_APPLY_FUSED.get())


def _hc_gate_early_mode() -> int:
    """R1: where the combine gate runs. See `HCGateEarly` in `srt.environ`.

    `SGLANG_SHARED_GATE_EARLY` (R6) folds the shared-expert join into the apply
    stage, which only exists as a separate launch once the gate has moved to
    mix time, so it implies the bit-identical MOVED mode when R1 is left off.
    """
    from sglang.srt.environ import HCGateEarly, envs

    mode = int(envs.SGLANG_HC_GATE_EARLY.get())
    if mode == HCGateEarly.FUSED:
        logger.warning(
            "SGLANG_HC_GATE_EARLY=FUSED measured +114 us/step at W4 (K0 median "
            "1.5 -> 4.3 us); MOVED is the useful setting."
        )
    if not mode and envs.SGLANG_SHARED_GATE_EARLY.get():
        return int(HCGateEarly.MOVED)
    return mode

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig


class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


class HyperConnectionBase(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

    def mix(
        self,
        hyper_input: torch.Tensor,
        *,
        gate_stream: Optional[torch.cuda.Stream] = None,
    ):
        # No combine gate here, so `gate_stream` is unused.
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        mixed_input = hyper_input.view(
            *hyper_input.shape[:-1], self.hc_count, self.hidden_size
        ).mean(dim=-2)
        return mixed_input, hyper_input

    def combine(
        self, block_output: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        assert residual.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        residual_reshaped = residual.view(
            *residual.shape[:-1], self.hc_count, self.hidden_size
        )
        combined_output = residual_reshaped + block_output.unsqueeze(-2)
        combined_output = combined_output.view(
            *residual.shape[:-1], self.hc_count * self.hidden_size
        )
        return combined_output


class GatedResidual(HyperConnectionBase):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config, use_mix, use_combine, role)
        self._prefix = prefix or ""
        self._quantized_mix = quant_config is not None
        # (w_down_fp8, s_down, w_up_fp8, s_up), built once when both mix
        # weights have been loaded (SGLANG_HC_MIX2_FP8=1); see
        # _maybe_build_mix2_fp8. `_mix2_loaded` tracks the two weight_loader
        # callbacks so a weight *update* rebuilds the fp8 copies too.
        self._mix2_fp8 = None
        self._mix2_up_permuted = False
        self._hb_hc_pack = None
        self._mix2_bf16_dropped = False
        self._mix2_loaded: set = set()
        self._prefill_w_down_inj = None

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        if use_mix:
            if quant_config is None:
                self.input_mix_weight_down = nn.Linear(
                    self.hidden_size * self.hc_count,
                    self.config.hc_lowrank,
                    bias=False,
                    device=torch.cuda.current_device(),
                    dtype=config.params_dtype,
                )
                self.input_mix_weight_up = nn.Linear(
                    self.config.hc_lowrank,
                    self.hc_count * self.hidden_size,
                    bias=False,
                    device=torch.cuda.current_device(),
                    dtype=config.params_dtype,
                )
            else:
                self.input_mix_weight_down = ReplicatedLinear(
                    self.hidden_size * self.hc_count,
                    self.config.hc_lowrank,
                    bias=False,
                    quant_config=quant_config,
                    prefix=(
                        f"{prefix}.input_mix_weight_down"
                        if prefix
                        else "input_mix_weight_down"
                    ),
                )
                self.input_mix_weight_up = ReplicatedLinear(
                    self.config.hc_lowrank,
                    self.hc_count * self.hidden_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=(
                        f"{prefix}.input_mix_weight_up"
                        if prefix
                        else "input_mix_weight_up"
                    ),
                )
            from sglang.srt.environ import envs

            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                envs.SGLANG_HC_MIX_CUDA.get()
                and torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only; the
                # default-on env must not route Hopper/Ada to it.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
                and not self._quantized_mix
            )
            self._mix_up_weight_padded = None
            if _HC_MIX2 and _HC_MIX2_FP8 and quant_config is None:
                # Quantize at weight-load time: the first eager forward is not
                # guaranteed to precede CUDA-graph capture, and quantizing
                # inside a capture would bake the quantizer into the graph.
                for linear in (
                    self.input_mix_weight_down,
                    self.input_mix_weight_up,
                ):
                    linear.weight.weight_loader = self._mix2_weight_loader

        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                device=torch.cuda.current_device(),
                dtype=config.params_dtype,
            )
            if (
                use_mix
                and quant_config is None
                and config.params_dtype == torch.bfloat16
                and self.hidden_size % 512 == 0
            ):
                from sglang.srt.layers.hc_prefill_triton import hc_prefill_fused_mode

                if hc_prefill_fused_mode() != "off":
                    lowrank = self.config.hc_lowrank
                    padded_n = ((lowrank + self.hc_count + 7) // 8) * 8
                    packed = torch.zeros(
                        (padded_n, self.hidden_size * self.hc_count),
                        dtype=config.params_dtype,
                        device=self.input_mix_weight_down.weight.device,
                    )
                    down_loader = getattr(
                        self.input_mix_weight_down.weight, "weight_loader", None
                    )
                    self.input_mix_weight_down.weight = nn.Parameter(
                        packed[:lowrank], requires_grad=False
                    )
                    if down_loader is not None:
                        self.input_mix_weight_down.weight.weight_loader = down_loader
                    self.block_inject_weight.weight = nn.Parameter(
                        packed[lowrank : lowrank + self.hc_count], requires_grad=False
                    )
                    self._prefill_w_down_inj = packed
            # The JIT combine kernel requires hidden_size % 8 == 0 and
            # hc_count * hidden_size % 2048 == 0; this is init-static, so
            # resolve it once here (device/dtype stay per-call).
            self._jit_combine_ok = (
                self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            from sglang.srt.environ import envs

            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                envs.SGLANG_HC_COMBINE_SPLIT.get()
                and self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )
            # The one-launch Triton combine only needs a chunking of the row that
            # fits its grid barrier; the per-call row count decides that, so the
            # rest of the check lives in hc_combine_fused_supported.
            self._fused_combine_ok = _HC_COMBINE_FUSED and torch.cuda.is_available()
            # R1 (SGLANG_HC_GATE_EARLY): partials for the mode-2 path, which
            # reuses the split gate kernel's 8-slot layout. Allocated once here
            # so a CUDA-graph capture never takes it from a graph-private pool.
            self._early_partials_buf = None
            self._gate_early = (
                _hc_gate_early_mode() if self._split_combine_ok else 0
            )
            self._apply_mix_fused = bool(self._gate_early) and _hc_apply_mix_fused()
            # H2: whether this boundary's combine may be deferred into the
            # *next layer's* attention mix K0. Same prologue, different seam.
            self._layer_apply_fused = (
                bool(self._gate_early) and _hc_layer_apply_fused()
            )
            if self._gate_early:
                self._early_partials_buf = torch.empty(
                    (max(32, _HC_MIX2_MAX_ROWS), 8, self.hc_count),
                    dtype=torch.float32,
                    device=self.block_inject_weight.weight.device,
                )

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu(
                F.linear(hyper_input_normed, input_mix_weight_down) / hc
            )
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        self._mix_compute = torch.compile(_mix_compute)
        self._combine_compute = torch.compile(_combine_compute)

    def _mix_with_quantized_linears(
        self, hyper_input_normed: torch.Tensor
    ) -> torch.Tensor:
        input_mix_weight, _ = self.input_mix_weight_down(hyper_input_normed)
        input_mix_weight = F.silu(input_mix_weight / self.hc_count)
        input_mix_weight, _ = self.input_mix_weight_up(input_mix_weight)
        input_mix_weight = torch.sigmoid(input_mix_weight)
        input_mix_weight = input_mix_weight.unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        return (
            input_mix_weight
            * hyper_input_normed.unflatten(-1, (self.hc_count, self.hidden_size))
        ).mean(dim=-2)

    def _hb_effective_mode(self) -> str:
        if _HB_1K_HC_MODE in ("", "0", "off", "none", "false"):
            return ""
        is_mtp = "mtp" in self._prefix.split(".")
        if _HB_1K_HC_MODE == "draft_nvfp4_target_fp8":
            return "nvfp4_perm" if is_mtp else "fp8_perm"
        if _HB_1K_HC_MODE == "k1_nvfp4_k2_mxfp6":
            # Keep MTP draft on k1_nvfp4_k2_fp8 so sm120_draft_fast M=1 fused kernel stays active.
            return "k1_nvfp4_k2_fp8" if is_mtp else "k1_nvfp4_k2_mxfp6"
        if _HB_1K_HC_MODE == "k1_nvfp4_k2_mxfp6_all":
            return "k1_nvfp4_k2_mxfp6"
        if _HB_1K_HC_MODE == "target_nvfp4_perm":
            return "k1_nvfp4_k2_fp8" if is_mtp else "nvfp4_perm"
        if _HB_1K_HC_MODE in ("fp8_perm", "nvfp4_perm", "k1_nvfp4_k2_fp8"):
            return _HB_1K_HC_MODE
        return ""

    def _mix2_weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor):
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)
        self._mix2_loaded.add(id(param))
        if len(self._mix2_loaded) == 2:
            self._mix2_loaded.clear()
            self._mix2_fp8 = None
            self._hb_hc_pack = None
            self._maybe_build_mix2_fp8()

    def _maybe_build_mix2_fp8(self) -> None:
        """Quantize the mix weights to fp8 (or hb-1k-kernel pack) once, outside capture."""
        if (
            not _HC_MIX2_FP8
            or self._mix2_fp8 is not None
            or self._hb_hc_pack is not None
            or self._quantized_mix
            or torch.cuda.is_current_stream_capturing()
        ):
            return
        w_down = self.input_mix_weight_down.weight
        w_up = self.input_mix_weight_up.weight
        if not (
            w_down.is_cuda
            and w_down.dtype == torch.bfloat16
            and w_up.dtype == torch.bfloat16
        ):
            return
        hb_mode = self._hb_effective_mode()
        hc = self.hc_count
        hs = self.hidden_size
        lowrank = self.config.hc_lowrank
        if (
            hb_mode
            and hs % 512 == 0
            and lowrank % 64 == 0
            and tuple(w_down.shape) == (lowrank, hc * hs)
            and tuple(w_up.shape) == (hc * hs, lowrank)
        ):
            w_up_perm = (
                w_up.data.view(hc, hs, lowrank)
                .permute(1, 0, 2)
                .contiguous()
                .reshape(hs * hc, lowrank)
            )
            if hb_mode == "fp8_perm":
                from sglang.srt.layers.hc_mix2_triton import (
                    quantize_hc_mix2_weights_fp8,
                )

                wd, sd, wu_p, su_p = quantize_hc_mix2_weights_fp8(
                    w_down.data, w_up_perm
                )
                self._hb_hc_pack = ("fp8_perm", wd, sd, wu_p, su_p)
            elif hb_mode == "nvfp4_perm":
                from sglang.srt.layers.quantization.hb_1k_kernels import (
                    quantize_nvfp4_mse_per_channel,
                )

                wd_q, wd_bs, wd_gs = quantize_nvfp4_mse_per_channel(w_down.data)
                wu_q, wu_bs, wu_gs = quantize_nvfp4_mse_per_channel(w_up_perm)
                self._hb_hc_pack = (
                    "nvfp4_perm",
                    wd_q,
                    wd_bs,
                    wd_gs,
                    wu_q,
                    wu_bs,
                    wu_gs,
                )
            elif hb_mode == "k1_nvfp4_k2_fp8":
                from sglang.srt.layers.quantization.hb_1k_kernels import (
                    quantize_nvfp4_mse_per_channel,
                )

                wd_q, wd_bs, wd_gs = quantize_nvfp4_mse_per_channel(w_down.data)
                wf = w_up_perm.float()
                amax = wf.abs().amax(dim=1).clamp(min=1e-12)
                su_p = (amax / 448.0).contiguous()
                wu_p = (
                    (wf / su_p[:, None])
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .contiguous()
                )
                self._hb_hc_pack = (
                    "k1_nvfp4_k2_fp8",
                    wd_q,
                    wd_bs,
                    wd_gs,
                    wu_p,
                    su_p,
                )
            elif hb_mode == "k1_nvfp4_k2_mxfp6":
                from sglang.srt.layers.quantization.hb_1k_kernels import (
                    quantize_nvfp4_mse_per_channel,
                )
                from sglang.srt.layers.quantization.sm120_mxfp6 import (
                    pack_mxfp6_e2m3,
                )

                wd_q, wd_bs, wd_gs = quantize_nvfp4_mse_per_channel(w_down.data)
                wu_q4, wu_q2, wu_sf = pack_mxfp6_e2m3(w_up_perm)
                self._hb_hc_pack = (
                    "k1_nvfp4_k2_mxfp6",
                    wd_q,
                    wd_bs,
                    wd_gs,
                    wu_q4,
                    wu_q2,
                    wu_sf,
                )
            scope = "mtp" if "mtp" in self._prefix.split(".") else "target"
            if (scope, hb_mode) not in _HB_HC_LOGGED:
                _HB_HC_LOGGED.add((scope, hb_mode))
                logger.info(
                    "[hb-1k-kernel] HC mix2 pack active: scope=%s mode=%s prefix=%s",
                    scope,
                    hb_mode,
                    self._prefix,
                )
        else:
            from sglang.srt.layers.hc_mix2_triton import quantize_hc_mix2_weights_fp8

            self._mix2_fp8 = quantize_hc_mix2_weights_fp8(w_down.data, w_up.data)
            self._mix2_up_permuted = False
            if _HC_UP_PERM and self.hc_count > 1:
                wd, sd, wu, su = self._mix2_fp8
                lowrank = wu.shape[1]
                wu_p = (
                    wu.view(self.hc_count, self.hidden_size, lowrank)
                    .permute(1, 0, 2)
                    .contiguous()
                    .view(self.hc_count * self.hidden_size, lowrank)
                )
                su_p = (
                    su.view(self.hc_count, self.hidden_size)
                    .permute(1, 0)
                    .contiguous()
                    .view(self.hc_count * self.hidden_size)
                )
                self._mix2_fp8 = (wd, sd, wu_p, su_p)
                self._mix2_up_permuted = True
        if _HC_MIX2_FP8_DROP_BF16:
            empty = torch.empty(0, dtype=w_down.dtype, device=w_down.device)
            self.input_mix_weight_down.weight.data = empty
            self.input_mix_weight_up.weight.data = empty
            self._mix2_bf16_dropped = True

    def _mix2_weights(self):
        """(w_down, w_up, s_down, s_up) for the three-kernel path."""
        if self._hb_hc_pack is not None:
            return self._hb_hc_pack[1], self._hb_hc_pack[1], None, None
        if self._mix2_fp8 is not None:
            wd, sd, wu, su = self._mix2_fp8
            return wd, wu, sd, su
        return (
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            None,
            None,
        )

    def _bf16_mix_weights(self):
        """The bf16 mix weights, dequantized if the originals were dropped."""
        if not self._mix2_bf16_dropped:
            return (
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
        from sglang.srt.layers.hc_mix2_triton import dequantize_hc_mix2_weight

        if self._hb_hc_pack is not None:
            hb_mode = self._hb_hc_pack[0]
            if hb_mode == "fp8_perm":
                _, wd, sd, wu_p, su_p = self._hb_hc_pack
                wd_bf16 = dequantize_hc_mix2_weight(wd, sd)
                wu_p_bf16 = dequantize_hc_mix2_weight(wu_p, su_p)
            elif hb_mode == "nvfp4_perm":
                from sglang.srt.layers.quantization.hb_1k_kernels import (
                    dequantize_nvfp4_bf16_anyk,
                )

                _, wd_q, wd_bs, wd_gs, wu_q, wu_bs, wu_gs = self._hb_hc_pack
                wd_bf16 = dequantize_nvfp4_bf16_anyk(wd_q, wd_bs, wd_gs)
                wu_p_bf16 = dequantize_nvfp4_bf16_anyk(wu_q, wu_bs, wu_gs)
            elif hb_mode == "k1_nvfp4_k2_mxfp6":
                from sglang.srt.layers.quantization.hb_1k_kernels import (
                    dequantize_nvfp4_bf16_anyk,
                )
                from sglang.srt.layers.quantization.sm120_mxfp6 import (
                    dequant_mxfp6_e2m3,
                )

                _, wd_q, wd_bs, wd_gs, wu_q4, wu_q2, wu_sf = self._hb_hc_pack
                wd_bf16 = dequantize_nvfp4_bf16_anyk(wd_q, wd_bs, wd_gs)
                wu_p_bf16 = dequant_mxfp6_e2m3(wu_q4, wu_q2, wu_sf, dtype=torch.bfloat16)
            else:
                from sglang.srt.layers.quantization.hb_1k_kernels import (
                    dequantize_nvfp4_bf16_anyk,
                )

                _, wd_q, wd_bs, wd_gs, wu_p, su_p = self._hb_hc_pack
                wd_bf16 = dequantize_nvfp4_bf16_anyk(wd_q, wd_bs, wd_gs)
                wu_p_bf16 = dequantize_hc_mix2_weight(wu_p, su_p)
            wu_bf16 = (
                wu_p_bf16.view(self.hidden_size, self.hc_count, -1)
                .permute(1, 0, 2)
                .contiguous()
                .reshape(self.hc_count * self.hidden_size, -1)
            )
            return wd_bf16, wu_bf16

        wd, sd, wu, su = self._mix2_fp8
        if getattr(self, "_mix2_up_permuted", False):
            lowrank = wu.shape[1]
            wu = (
                wu.view(self.hidden_size, self.hc_count, lowrank)
                .permute(1, 0, 2)
                .contiguous()
                .view(self.hc_count * self.hidden_size, lowrank)
            )
            su = (
                su.view(self.hidden_size, self.hc_count)
                .permute(1, 0)
                .contiguous()
                .view(self.hc_count * self.hidden_size)
            )
        return dequantize_hc_mix2_weight(wd, sd), dequantize_hc_mix2_weight(wu, su)

    def _mix2_supported(self, hyper_input: torch.Tensor) -> bool:
        if not (
            _HC_MIX2
            and self.config.hc_per_branch_norm
            and not self._quantized_mix
            and hyper_input.dim() == 2
            and 1 <= hyper_input.shape[0] <= _HC_MIX2_MAX_ROWS
            and hyper_input.shape[-1] == self.hc_count * self.hidden_size
        ):
            return False
        if self._hb_hc_pack is not None:
            return (
                hyper_input.is_cuda
                and hyper_input.dtype == torch.bfloat16
                and hyper_input.is_contiguous()
                and self.hc_norm.weight.is_cuda
                and self.hc_norm.weight.device == hyper_input.device
                and self.hc_norm.weight.dtype == torch.bfloat16
                and self.hc_norm.weight.is_contiguous()
            )
        from sglang.srt.layers.hc_mix2_triton import hc_norm_mix2_supported

        w_down, w_up, _, _ = self._mix2_weights()
        return hc_norm_mix2_supported(
            hyper_input,
            self.hc_norm.weight,
            w_down,
            w_up,
            self.hc_count,
            self.hidden_size,
        )

    def _fused_mix_supported(self, hyper_input: torch.Tensor) -> bool:
        if not (
            _HC_FUSED
            and self.config.hc_per_branch_norm
            and not self._quantized_mix
            and not self._mix2_bf16_dropped
            and hyper_input.is_cuda
            and hyper_input.dtype == torch.bfloat16
            and hyper_input.dim() == 2
            and 1 <= hyper_input.shape[0] <= 16
            and hyper_input.shape[1] == self.hc_count * self.hidden_size
            and hyper_input.shape[1] % 2048 == 0
            and self.config.hc_lowrank % 64 == 0
            and hyper_input.is_contiguous()
        ):
            return False
        weights = (
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        )
        return all(
            w.is_cuda
            and w.device == hyper_input.device
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            for w in weights
        )

    def _prefill_fused_ok(self, hyper_input: torch.Tensor) -> bool:
        if (
            hyper_input.dim() != 2
            or hyper_input.shape[0] < _HC_PREFILL_MIN_M
            or _hc_prefill_fused_mode() == "off"
            or _hc_get_is_capture_mode()
        ):
            return False
        return bool(
            self.config.hc_per_branch_norm
            and not self._quantized_mix
            and not self._mix2_bf16_dropped
            and hyper_input.is_cuda
            and hyper_input.dtype == torch.bfloat16
            and hyper_input.is_contiguous()
            and hyper_input.shape[1] == self.hc_count * self.hidden_size
            and self.hidden_size % 512 == 0
            and self.input_mix_weight_down.weight.dtype == torch.bfloat16
            and self.input_mix_weight_up.weight.dtype == torch.bfloat16
            and not torch.cuda.is_current_stream_capturing()
        )

    def _get_prefill_w_down_inj(self) -> tuple[torch.Tensor, bool]:
        packed = self._prefill_w_down_inj
        if (
            packed is not None
            and hasattr(self, "block_inject_weight")
            and packed.data_ptr() == self.input_mix_weight_down.weight.data_ptr()
            and packed[
                self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count
            ].data_ptr()
            == self.block_inject_weight.weight.data_ptr()
        ):
            return packed, True
        return self.input_mix_weight_down.weight, False

    def _get_prefill_w_up_fp8(self):
        if _hc_prefill_fused_mode() != "fp8":
            return None
        if self._mix2_fp8 is not None:
            _, _, wu_fp8, su = self._mix2_fp8
            return wu_fp8, su, bool(getattr(self, "_mix2_up_permuted", False))
        if self._hb_hc_pack is not None:
            mode = self._hb_hc_pack[0]
            if mode == "fp8_perm":
                return self._hb_hc_pack[3], self._hb_hc_pack[4], True
            if mode == "k1_nvfp4_k2_fp8":
                return self._hb_hc_pack[4], self._hb_hc_pack[5], True
        return None

    def _fused_k1k2_gate_ok(self, hyper_input: torch.Tensor) -> bool:
        return bool(
            _SM120_HC_FUSED_K1K2
            and not getattr(self, "_loop_disable_sub5ms", False)
            and self._hb_hc_pack is not None
            and self._hb_hc_pack[0] in ("k1_nvfp4_k2_fp8", "nvfp4_perm", "k1_nvfp4_k2_mxfp6")
            and not getattr(self, "_hb_is_draft", False)
            and self.hc_count == 4
            and self.hidden_size == 2560
            and self.config.hc_lowrank == 320
            and 1 <= hyper_input.shape[0] <= _SM120_HC_FUSED_K1K2_MAX_M
            and self._early_partials_buf is not None
            and self._gate_early_ok(hyper_input)
        )

    def mix(
        self,
        hyper_input: torch.Tensor,
        *,
        gate_stream: Optional[torch.cuda.Stream] = None,
    ):
        """`gate_stream` lets the MOVED combine gate run beside the rest of the mix;
        the caller must join it into the current stream before the combine."""
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input)

        if _HC_MIX2_FP8 and _HC_MIX2 and self._mix2_fp8 is None and self._hb_hc_pack is None:
            self._maybe_build_mix2_fp8()

        if self._mix2_supported(hyper_input):
            from sglang.srt.layers.hc_mix2_triton import hc_norm_mix2

            w_down, w_up, s_down, s_up = self._mix2_weights()
            use_fused_k1k2_gate = self._fused_k1k2_gate_ok(hyper_input)
            use_k1_gate = (
                _HC_GATE_IN_K1
                and not use_fused_k1k2_gate
                and (
                    self._hb_hc_pack is None
                    or self._hb_hc_pack[0] == "k1_nvfp4_k2_fp8"
                    or (self._hb_hc_pack[0] == "fp8_perm" and hyper_input.shape[0] > 1)
                )
            )
            up_perm = bool(self._mix2_fp8 is not None and getattr(self, "_mix2_up_permuted", False))
            if self._gate_early_ok(hyper_input) and (
                getattr(self, "_gate_early", 0) == 1 or use_k1_gate or use_fused_k1k2_gate
            ):
                mixed_input, hyper_input_normed, gate_partials = hc_norm_mix2(
                    hyper_input,
                    self.hc_norm.weight,
                    self.hc_norm.variance_epsilon,
                    w_down,
                    w_up,
                    self.hc_count,
                    self.hidden_size,
                    None,
                    s_down,
                    s_up,
                    inject_weight=self.block_inject_weight.weight.data,
                    hb_pack=self._hb_hc_pack,
                    gate_in_k1=use_k1_gate,
                    w_up_permuted=up_perm,
                    is_draft=getattr(self, "_hb_is_draft", False),
                    fused_gate_partials=(
                        self._early_partials_buf[: hyper_input.shape[0]]
                        if use_fused_k1k2_gate
                        else None
                    ),
                    allow_sm120_hc=not getattr(self, "_loop_disable_sub5ms", False),
                )
                if gate_partials is not None:
                    return mixed_input, (
                        hyper_input,
                        hyper_input_normed,
                        gate_partials,
                    )
                return mixed_input, self._early_gate(hyper_input, hyper_input_normed)
            side_gate, side_partials = self._side_gate(hyper_input, gate_stream)
            mixed_input, hyper_input_normed = hc_norm_mix2(
                hyper_input,
                self.hc_norm.weight,
                self.hc_norm.variance_epsilon,
                w_down,
                w_up,
                self.hc_count,
                self.hidden_size,
                None,
                s_down,
                s_up,
                after_normed=side_gate,
                hb_pack=self._hb_hc_pack,
                w_up_permuted=up_perm,
                is_draft=getattr(self, "_hb_is_draft", False),
                allow_sm120_hc=not getattr(self, "_loop_disable_sub5ms", False),
            )
            if side_partials is not None:
                return mixed_input, (hyper_input, hyper_input_normed, side_partials)
            if self._gate_early_ok(hyper_input):
                return mixed_input, self._early_gate(hyper_input, hyper_input_normed)
            return mixed_input, (hyper_input, hyper_input_normed)

        if self._fused_mix_supported(hyper_input):
            from sglang.srt.layers.hc_fused_triton import hc_fused_norm_mix

            mixed_input, hyper_input_normed = hc_fused_norm_mix(
                hyper_input,
                self.hc_norm.weight,
                self.hc_norm.variance_epsilon,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            )
            return mixed_input, (hyper_input, hyper_input_normed)

        if self._prefill_fused_ok(hyper_input):
            from sglang.srt.layers.hc_prefill_triton import hc_mix_from_normed_prefill

            hyper_input_normed = self.hc_norm(hyper_input)
            w_di, has_inj = self._get_prefill_w_down_inj()
            mixed_input, inj_gate = hc_mix_from_normed_prefill(
                hyper_input_normed,
                w_di,
                self.input_mix_weight_up.weight,
                self.config.hc_lowrank,
                self.hc_count,
                self.hidden_size,
                has_inj=has_inj,
                w_up_fp8=self._get_prefill_w_up_fp8(),
            )
            if inj_gate is not None:
                return mixed_input, (hyper_input, hyper_input_normed, inj_gate)
            return mixed_input, (hyper_input, hyper_input_normed)

        if self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        if self._quantized_mix:
            mixed_input = self._mix_with_quantized_linears(hyper_input_normed).to(
                self.params_dtype
            )
        elif self._mix2_bf16_dropped:
            # The bf16 originals are gone; only the dequantizing _mix_compute
            # fallback below can serve this (prefill-width) call.
            w_down_bf16, w_up_bf16 = self._bf16_mix_weights()
            mixed_input = self._mix_compute(
                hyper_input_normed,
                w_down_bf16,
                w_up_bf16,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.kernels.ops.elementwise.hc_mix import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                w_pad = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
                if not torch.cuda.is_current_stream_capturing():
                    self._mix_up_weight_padded = w_pad
            else:
                w_pad = self._mix_up_weight_padded
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                w_pad,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            _HC_MIX_FP8
            and getattr(self, "_mix_fp8", None) is not None
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 16
        ):
            wd, sd, wu, su = self._mix_fp8
            mixed_input = fused_hc_mix(
                hyper_input_normed, wd, wu, self.hc_count, self.hidden_size, sd, su
            ).to(self.params_dtype)
        elif fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        ):
            if (
                _HC_MIX_FP8
                and getattr(self, "_mix_fp8", None) is None
                and not torch.cuda.is_current_stream_capturing()
            ):
                # Lazily build the FP8 mix weights once (first eager forward)
                # and route later decode-width calls through the FP8 kernel.
                from sglang.srt.layers.hc_mix_triton import (
                    quantize_hc_mix_weights_fp8,
                )

                w_up_padded = self._mix_up_weight_padded
                if w_up_padded is None:
                    from sglang.kernels.ops.elementwise.hc_mix import (
                        permute_pad_up_weight,
                    )

                    w_up_padded = permute_pad_up_weight(
                        self.input_mix_weight_up.weight, self.hc_count
                    )
                    self._mix_up_weight_padded = w_up_padded
                self._mix_fp8 = quantize_hc_mix_weights_fp8(
                    self.input_mix_weight_down.weight.data, w_up_padded
                )
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            w_down_bf16, w_up_bf16 = self._bf16_mix_weights()
            mixed_input = self._mix_compute(
                hyper_input_normed,
                w_down_bf16,
                w_up_bf16,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        if self._gate_early_ok(hyper_input):
            return mixed_input, self._early_gate(hyper_input, hyper_input_normed)
        return mixed_input, (hyper_input, hyper_input_normed)

    def _gate_early_ok(self, hyper_input: torch.Tensor) -> bool:
        """Whether the combine gate for this boundary can be run at mix time."""
        return bool(
            getattr(self, "_gate_early", 0)
            and self._split_combine_ok
            and hyper_input.is_cuda
            and hyper_input.dtype == self.block_inject_weight.weight.dtype
            and hyper_input.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dim() == 2
            and hyper_input.shape[0] <= max(32, _HC_MIX2_MAX_ROWS)
        )

    def _early_gate(self, hyper_input: torch.Tensor, hyper_input_normed: torch.Tensor):
        """Run the split gate kernel now; `combine` is then apply-only.

        Values are bit-identical to the gate stage inside `hc_combine_split`;
        only its position in the stream changes.
        """
        from sglang.kernels.ops.elementwise.hc_combine import hc_combine_gate

        rows = hyper_input_normed.shape[0]
        partials = hc_combine_gate(
            hyper_input_normed,
            self.block_inject_weight.weight.data,
            self.hc_count,
            self.hidden_size,
            partials=self._early_partials_buf[:rows],
        )
        return hyper_input, hyper_input_normed, partials

    def _side_gate(
        self, hyper_input: torch.Tensor, gate_stream: Optional[torch.cuda.Stream]
    ):
        """`_early_gate` as an `hc_norm_mix2` `after_normed` hook on `gate_stream`.

        Returns ``(hook, partials)``, or ``(None, None)`` to keep the gate inline.
        """
        from sglang.srt.environ import HCGateEarly

        if (
            gate_stream is None
            or not self._gate_early_ok(hyper_input)
            or self._gate_early != HCGateEarly.MOVED
        ):
            return None, None
        from sglang.kernels.ops.elementwise.hc_combine import hc_combine_gate

        partials = self._early_partials_buf[: hyper_input.shape[0]]

        def hook(hyper_input_normed: torch.Tensor) -> None:
            gate_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(gate_stream):
                hc_combine_gate(
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                    partials=partials,
                )

        return hook, partials

    def combine(
        self,
        block_output: torch.Tensor,
        residuals,
        shared_output: Optional[torch.Tensor] = None,
        shared_gate: Optional[torch.Tensor] = None,
        bo_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hyper_input, hyper_input_normed = residuals[0], residuals[1]
        gate_partials = residuals[2] if len(residuals) > 2 else None
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if (
            gate_partials is not None
            and gate_partials.dim() != 2
            and bo_scale is None
            and block_output.is_cuda
            and block_output.dtype == hyper_input.dtype
            and block_output.shape[0] <= max(32, _HC_MIX2_MAX_ROWS)
            and (
                shared_output is None
                or (
                    shared_output.shape == block_output.shape
                    and shared_output.dtype == block_output.dtype
                    and shared_output.is_contiguous()
                    and shared_gate is not None
                )
            )
        ):
            # R1/R6: the gate was computed at mix time and the shared-expert
            # join (if any) is folded in here, so this is the only kernel left
            # on the boundary's post-block critical path.
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine_apply

            return hc_combine_apply(
                block_output,
                hyper_input,
                gate_partials,
                self.hc_count,
                self.hidden_size,
                shared_output=shared_output,
                shared_gate=shared_gate,
            )

        if (
            gate_partials is not None
            and gate_partials.dim() == 2
            and block_output.is_cuda
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and hyper_input.is_contiguous()
            and block_output.is_contiguous()
            and self.hidden_size % 512 == 0
            and (
                shared_output is None
                or (
                    shared_gate is not None
                    and shared_output.shape == block_output.shape
                    and shared_output.dtype == block_output.dtype
                    and shared_output.is_contiguous()
                )
            )
        ):
            return _hc_combine_apply_only_prefill(
                hyper_input,
                block_output,
                gate_partials,
                self.hc_count,
                self.hidden_size,
                shared_output=shared_output,
                shared_gate=shared_gate,
                bo_scale=bo_scale,
            )

        if bo_scale is not None:
            block_output = block_output * bo_scale.to(block_output.dtype)[:, None]

        if shared_output is not None:
            # No fused apply for this shape: reproduce the standalone epilogue.
            from sglang.kernels.ops.elementwise.elementwise import (
                fused_gate_sigmoid_mul_add_precomputed,
            )

            block_output = fused_gate_sigmoid_mul_add_precomputed(
                block_output, shared_output, shared_gate
            )

        if (
            self._jit_combine_ok
            and block_output.is_cuda
            and block_output.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == block_output.dtype
            and hyper_input_normed.dtype == block_output.dtype
            and self.block_inject_weight.weight.dtype == block_output.dtype
        ):
            if self._fused_combine_ok:
                from sglang.srt.layers.hc_combine_fused_triton import (
                    hc_combine_fused,
                    hc_combine_fused_supported,
                )

                if hc_combine_fused_supported(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                ):
                    return hc_combine_fused(
                        block_output,
                        hyper_input,
                        hyper_input_normed,
                        self.block_inject_weight.weight.data,
                        self.hc_count,
                        self.hidden_size,
                    )
            if self._split_combine_ok and block_output.shape[0] <= max(32, _HC_MIX2_MAX_ROWS):
                from sglang.kernels.ops.elementwise.hc_combine import (
                    hc_combine_split,
                )

                return hc_combine_split(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                )
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            )

        updated_residuals = self._combine_compute(
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return updated_residuals

    def combine_then_mix(
        self,
        block_output: torch.Tensor,
        residuals,
        next_hc: "GatedResidual",
        shared_output: Optional[torch.Tensor] = None,
        shared_gate: Optional[torch.Tensor] = None,
        fused_attr: str = "_apply_mix_fused",
        gate_stream: Optional[torch.cuda.Stream] = None,
        bo_scale: Optional[torch.Tensor] = None,
    ):
        """Combine this boundary and norm/mix the next one in one launch.

        `shared_output`/`shared_gate` carry R6's deferred shared-expert join,
        which the fused prologue folds in the way `hc_combine_apply` would.
        `fused_attr` names the flag that authorises the fold: R7's
        `_apply_mix_fused` for the attention->MoE seam inside a layer, H2's
        `_layer_apply_fused` for the layer->layer one. `gate_stream` is as in `mix`.
        """
        hyper_input, hyper_input_normed = residuals[0], residuals[1]
        gate_partials = residuals[2] if len(residuals) > 2 else None
        inject_w = self.block_inject_weight.weight
        shared_ok = shared_output is None or (
            shared_gate is not None
            and shared_output.shape == (hyper_input.shape[0], self.hidden_size)
            and shared_output.dtype == hyper_input.dtype
            and shared_output.is_cuda
            and shared_output.is_contiguous()
            and shared_gate.dtype == torch.float32
            and shared_gate.is_contiguous()
        )
        if (
            gate_partials is not None
            and gate_partials.dim() != 2
            and bo_scale is None
            and shared_ok
            and getattr(self, fused_attr, False)
        ):
            from sglang.srt.layers.hc_mix2_triton import (
                hc_apply_norm_mix2_supported,
                hc_norm_mix2,
            )

            if _HC_MIX2_FP8 and _HC_MIX2 and next_hc._mix2_fp8 is None and next_hc._hb_hc_pack is None:
                next_hc._maybe_build_mix2_fp8()
            w_down, w_up, s_down, s_up = next_hc._mix2_weights()
            if (
                next_hc._mix2_supported(hyper_input)
                and next_hc._gate_early_ok(hyper_input)
                and self.hc_count == next_hc.hc_count
                and self.hidden_size == next_hc.hidden_size
                and hc_apply_norm_mix2_supported(self.hidden_size, w_down)
                and block_output.shape == (hyper_input.shape[0], self.hidden_size)
                and block_output.dtype == hyper_input.dtype
                and block_output.is_cuda
                and block_output.is_contiguous()
            ):
                # R7: this boundary's apply is the next K0's prologue -- the
                # branch CTA that norms the row is the one that would have
                # written it, so the apply launch and the residual round trip
                # both go away.
                use_fused_k1k2_gate = next_hc._fused_k1k2_gate_ok(hyper_input)
                use_k1_gate = (
                    _HC_GATE_IN_K1
                    and not use_fused_k1k2_gate
                    and (
                        next_hc._hb_hc_pack is None
                        or next_hc._hb_hc_pack[0] == "k1_nvfp4_k2_fp8"
                        or (next_hc._hb_hc_pack[0] == "fp8_perm" and hyper_input.shape[0] > 1)
                    )
                    and next_hc._gate_early_ok(hyper_input)
                )
                up_perm = bool(
                    next_hc._mix2_fp8 is not None
                    and getattr(next_hc, "_mix2_up_permuted", False)
                )
                if use_k1_gate or use_fused_k1k2_gate:
                    side_gate, side_partials = None, None
                else:
                    side_gate, side_partials = next_hc._side_gate(hyper_input, gate_stream)
                mixed, normed, next_partials, applied = hc_norm_mix2(
                    hyper_input,
                    next_hc.hc_norm.weight,
                    next_hc.hc_norm.variance_epsilon,
                    w_down,
                    w_up,
                    next_hc.hc_count,
                    next_hc.hidden_size,
                    None,
                    s_down,
                    s_up,
                    inject_weight=(
                        next_hc.block_inject_weight.weight.data
                        if (next_hc._gate_early == 1 or use_k1_gate or use_fused_k1k2_gate)
                        else None
                    ),
                    apply_inputs=(
                        (block_output, gate_partials)
                        if shared_output is None
                        else (
                            block_output,
                            gate_partials,
                            shared_output,
                            shared_gate,
                        )
                    ),
                    after_normed=side_gate,
                    hb_pack=next_hc._hb_hc_pack,
                    gate_in_k1=use_k1_gate,
                    w_up_permuted=up_perm,
                    is_draft=getattr(next_hc, "_hb_is_draft", False),
                    fused_gate_partials=(
                        next_hc._early_partials_buf[: hyper_input.shape[0]]
                        if use_fused_k1k2_gate
                        else None
                    ),
                    allow_sm120_hc=not getattr(next_hc, "_loop_disable_sub5ms", False),
                )
                assert applied is not None
                if side_partials is not None:
                    return mixed, (applied, normed, side_partials)
                if next_partials is None:
                    return mixed, next_hc._early_gate(applied, normed)
                return mixed, (applied, normed, next_partials)
        if (
            shared_output is None
            and bo_scale is None
            and next_hc._fused_mix_supported(hyper_input)
            and self.hc_count == next_hc.hc_count
            and self.hidden_size == next_hc.hidden_size
            and block_output.shape == (hyper_input.shape[0], self.hidden_size)
            and hyper_input_normed.shape == hyper_input.shape
            and block_output.is_cuda
            and block_output.device == hyper_input.device
            and hyper_input_normed.device == hyper_input.device
            and inject_w.device == hyper_input.device
            and block_output.dtype == torch.bfloat16
            and hyper_input_normed.dtype == torch.bfloat16
            and inject_w.dtype == torch.bfloat16
            and block_output.is_contiguous()
            and hyper_input_normed.is_contiguous()
            and inject_w.is_contiguous()
        ):
            from sglang.srt.layers.hc_fused_triton import hc_fused_combine_norm_mix

            mixed, new_residual, normed = hc_fused_combine_norm_mix(
                block_output,
                hyper_input,
                hyper_input_normed,
                inject_w,
                next_hc.hc_norm.weight,
                next_hc.hc_norm.variance_epsilon,
                next_hc.input_mix_weight_down.weight,
                next_hc.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            )
            return mixed, (new_residual, normed)
        if (
            gate_partials is not None
            and gate_partials.dim() == 2
            and shared_ok
            and next_hc._prefill_fused_ok(hyper_input)
            and self.hc_count == next_hc.hc_count
            and self.hidden_size == next_hc.hidden_size
            and block_output.shape == (hyper_input.shape[0], self.hidden_size)
            and block_output.dtype == torch.bfloat16
            and block_output.is_cuda
            and block_output.is_contiguous()
        ):
            use_split_winj = (
                _hc_prefill_split_winj_enabled()
                and self.hidden_size == 2560
                and hasattr(next_hc, "block_inject_weight")
                and next_hc.block_inject_weight.weight.dtype == torch.bfloat16
                and next_hc.block_inject_weight.weight.is_contiguous()
            )
            if use_split_winj:
                inj_part = torch.empty(
                    (hyper_input.shape[0], next_hc.hc_count, next_hc.hc_count),
                    dtype=torch.float32,
                    device=hyper_input.device,
                )
                w_inj_arg = next_hc.block_inject_weight.weight
            else:
                inj_part = None
                w_inj_arg = None

            r_new, normed_new = _hc_combine_apply_norm_prefill(
                hyper_input,
                block_output,
                gate_partials,
                next_hc.hc_norm.weight,
                self.hc_count,
                self.hidden_size,
                next_hc.hc_norm.variance_epsilon,
                shared_output=shared_output,
                shared_gate=shared_gate,
                bo_scale=bo_scale,
                inplace_r=True,
                w_inj=w_inj_arg,
                inj_part_out=inj_part,
            )
            if use_split_winj:
                w_di, has_inj = next_hc.input_mix_weight_down.weight, False
            else:
                w_di, has_inj = next_hc._get_prefill_w_down_inj()
            mixed, next_gate = _hc_mix_from_normed_prefill(
                normed_new,
                w_di,
                next_hc.input_mix_weight_up.weight,
                next_hc.config.hc_lowrank,
                next_hc.hc_count,
                next_hc.hidden_size,
                has_inj=has_inj,
                w_up_fp8=next_hc._get_prefill_w_up_fp8(),
                inj_part=inj_part,
            )
            if next_gate is not None:
                return mixed, (r_new, normed_new, next_gate)
            return mixed, (r_new, normed_new)
        return next_hc.mix(
            self.combine(
                block_output, residuals, shared_output, shared_gate, bo_scale=bo_scale
            ),
            gate_stream=gate_stream,
        )

    def combine_then_final_mix(
        self,
        block_output: torch.Tensor,
        residuals,
        next_hc: "GatedResidual",
        shared_output: Optional[torch.Tensor] = None,
        shared_gate: Optional[torch.Tensor] = None,
    ):
        """Fuse the last layer's combine apply directly into final `hyper_connection_mixer` K0.

        Returns ``(mixed, applied)`` where ``applied`` is bitwise-identical to
        ``self.combine(...)`` (passed to MTP as ``hc_hidden_states``).
        """
        hyper_input = residuals[0]
        gate_partials = residuals[2] if len(residuals) > 2 else None
        shared_ok = shared_output is None or (
            shared_gate is not None
            and shared_output.shape == (hyper_input.shape[0], self.hidden_size)
            and shared_output.dtype == hyper_input.dtype
            and shared_output.is_cuda
            and shared_output.is_contiguous()
            and shared_gate.dtype == torch.float32
            and shared_gate.is_contiguous()
        )
        if (
            gate_partials is not None
            and gate_partials.dim() != 2
            and shared_ok
            and getattr(self, "_layer_apply_fused", False)
        ):
            from sglang.srt.layers.hc_mix2_triton import (
                hc_apply_norm_mix2_supported,
                hc_norm_mix2,
            )

            if (
                _HC_MIX2_FP8
                and _HC_MIX2
                and next_hc._mix2_fp8 is None
                and next_hc._hb_hc_pack is None
            ):
                next_hc._maybe_build_mix2_fp8()
            w_down, w_up, s_down, s_up = next_hc._mix2_weights()
            if (
                next_hc._mix2_supported(hyper_input)
                and self.hc_count == next_hc.hc_count
                and self.hidden_size == next_hc.hidden_size
                and hc_apply_norm_mix2_supported(self.hidden_size, w_down)
                and block_output.shape == (hyper_input.shape[0], self.hidden_size)
                and block_output.dtype == hyper_input.dtype
                and block_output.is_cuda
                and block_output.is_contiguous()
            ):
                mixed, _normed, _next_partials, applied = hc_norm_mix2(
                    hyper_input,
                    next_hc.hc_norm.weight,
                    next_hc.hc_norm.variance_epsilon,
                    w_down,
                    w_up,
                    next_hc.hc_count,
                    next_hc.hidden_size,
                    None,
                    s_down,
                    s_up,
                    inject_weight=None,
                    apply_inputs=(
                        (block_output, gate_partials)
                        if shared_output is None
                        else (
                            block_output,
                            gate_partials,
                            shared_output,
                            shared_gate,
                        )
                    ),
                    hb_pack=next_hc._hb_hc_pack,
                    is_draft=getattr(next_hc, "_hb_is_draft", False),
                    allow_sm120_hc=not getattr(next_hc, "_loop_disable_sub5ms", False),
                )
                assert applied is not None
                return mixed, applied
        applied = self.combine(block_output, residuals, shared_output, shared_gate)
        mixed, _ = next_hc.mix(applied)
        return mixed, applied


HYPERCONNECTION_CLASS_DICT = {
    "hyperconnection_average": HyperConnectionBase,
    "gated_residual_simple": GatedResidual,
}
