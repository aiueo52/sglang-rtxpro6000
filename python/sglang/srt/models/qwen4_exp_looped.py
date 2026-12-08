# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Looped Qwen3.8-Flash-Next (`qwen4_exp`) runtime for SGLang / Hyperburst.

Implements frozen-trunk recurrent depth (`T = 1..8`) with:
  * 100% weight & Expert-Tier sharing across passes (0 extra expert VRAM; only
    the ~69.2M-param / ~138 MB BF16 adapter is resident).
  * Strict execution-order virtual cache layer IDs:
      - prelude (phys 0..15):        cache layer_id = 0..15
      - core pass 0 (phys 16..31):   cache layer_id = 16..31
      - core pass p>=1 (phys 16..31): cache layer_id = 16 + p*16 .. 31 + p*16
      - coda (phys 32..47):          cache layer_id = 16 + T*16 .. 31 + T*16
    so QSA KV (including Real Packed MXFP4 KV!), QSA Indexer, MTP sparse-index
    sharing, and Mamba/GDN pools all isolate every pass cleanly AND fire
    `track_mamba_states_all_layers` at the exact final executed GDN layer!
  * Exact PyTorch math matching `jasontitus/loopedqwen` (`LoopedQwen38Flash` &
    `vllm_looped_qwen38`): `HCPreFoldedWorkspaceEntry`, `HCPreFoldedCrossPassMixer`,
    `SlicedLoRALinear`, and ratio-preserving `LoopCD-Hidden`.
  * 100% CUDA-Graph capturable (all pass gates pre-folded at load time, zero
    host-device syncs in `forward`).
  * Full compatibility with Blackwell `DENSE_NVFP4=d4`, FP8 dense projections,
    Expert-Tier, Real Packed MXFP4 KV, and `Qwen4ExpMTP`.
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration (env vars + companion ckpt_*.json metadata)
# ---------------------------------------------------------------------------


@dataclass
class LoopedQwen4Config:
    ckpt_path: str = ""
    num_passes: int = 1
    core_start: int = 16
    core_end: int = 32
    coda_lora_layers: int = 8
    mode: str = "gated_workspace"  # "gated_workspace" | "anchor_reset" | "residual_refine"
    mixer_rank: int = 128
    entry_rank: int = 128
    lora_alpha: float = 32.0
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    fp32_mixer: bool = False
    t_max: Optional[int] = None
    clamp_pass_idx: Optional[int] = None
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "prev"  # "prev" | "first"
    loop_cd_rms_match: bool = True
    loop_cd_thinking: bool = True
    loop_cd_outlier_thresh: float = 0.0
    riccati_rho_guard: float = 0.0

    @property
    def enabled(self) -> bool:
        return self.num_passes > 1

    @property
    def core_len(self) -> int:
        return self.core_end - self.core_start

    @property
    def max_slot(self) -> Optional[int]:
        slots: List[int] = []
        if self.t_max is not None and int(self.t_max) >= 2:
            slots.append(max(0, int(self.t_max) - 2))
        if self.clamp_pass_idx is not None:
            slots.append(max(0, int(self.clamp_pass_idx)))
        return min(slots) if slots else None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _load_ckpt_metadata(ckpt_path: str) -> Dict[str, Any]:
    if not ckpt_path or ckpt_path.lower() == "none":
        return {}
    p = Path(ckpt_path)
    meta_p = p.with_suffix(".json")
    if not meta_p.is_file():
        return {}
    try:
        return json.loads(meta_p.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse looped checkpoint metadata %s: %s", meta_p, exc)
        return {}


def resolve_looped_qwen4_config() -> LoopedQwen4Config:
    """Resolve Looped Qwen4-Exp config from `SGLANG_LOOPED_*` env vars + ckpt JSON."""
    ckpt = os.environ.get("SGLANG_LOOPED_CKPT", "").strip()
    if ckpt.lower() in ("none", "off", "0", "false"):
        ckpt = ""
    raw_t = os.environ.get("SGLANG_LOOPED_NUM_PASSES", "").strip()
    if raw_t:
        num_passes = int(raw_t)
    elif ckpt:
        num_passes = 3
    else:
        num_passes = 1

    if num_passes < 1 or num_passes > 8:
        raise ValueError(f"SGLANG_LOOPED_NUM_PASSES must be in 1..8, got {num_passes}")

    cfg = LoopedQwen4Config(ckpt_path=ckpt, num_passes=num_passes)

    # Merge companion ckpt_*.json defaults (explicit env vars win below)
    meta = _load_ckpt_metadata(ckpt)
    lc = meta.get("loop_config") if isinstance(meta.get("loop_config"), dict) else meta
    if isinstance(lc, dict) and lc:
        if "core_start" in lc:
            cfg.core_start = int(lc["core_start"])
        if "core_end" in lc:
            cfg.core_end = int(lc["core_end"])
        if "coda_lora_layers" in lc:
            cfg.coda_lora_layers = int(lc["coda_lora_layers"])
        if "mode" in lc:
            cfg.mode = str(lc["mode"])
        if "mixer_rank" in lc:
            cfg.mixer_rank = int(lc["mixer_rank"])
        if "entry_rank" in lc:
            cfg.entry_rank = int(lc["entry_rank"])
        if "lora_alpha" in lc:
            cfg.lora_alpha = float(lc["lora_alpha"])
        if "per_pass_conditioning" in lc:
            cfg.per_pass_conditioning = bool(lc["per_pass_conditioning"])
        if "fp32_lora_eval" in lc:
            cfg.fp32_lora_eval = bool(lc["fp32_lora_eval"])
        raw_tmax = lc.get("t_max")
        if raw_tmax is None:
            raw_tmax = meta.get("T_max")
        if raw_tmax is not None:
            cfg.t_max = int(raw_tmax)
        if "loop_cd_omega" in lc and float(lc["loop_cd_omega"]) != 0.0:
            cfg.loop_cd_omega = float(lc["loop_cd_omega"])
        if "loop_cd_ref" in lc:
            cfg.loop_cd_ref = str(lc["loop_cd_ref"])
        if "loop_cd_rms_match" in lc:
            cfg.loop_cd_rms_match = bool(lc["loop_cd_rms_match"])

    # Explicit environment overrides
    if os.environ.get("SGLANG_LOOPED_CORE_START"):
        cfg.core_start = int(os.environ["SGLANG_LOOPED_CORE_START"])
    if os.environ.get("SGLANG_LOOPED_CORE_END"):
        cfg.core_end = int(os.environ["SGLANG_LOOPED_CORE_END"])
    if os.environ.get("SGLANG_LOOPED_CODA_LORA_LAYERS"):
        cfg.coda_lora_layers = int(os.environ["SGLANG_LOOPED_CODA_LORA_LAYERS"])
    if os.environ.get("SGLANG_LOOPED_MODE"):
        cfg.mode = os.environ["SGLANG_LOOPED_MODE"].strip()
    if os.environ.get("SGLANG_LOOPED_MIXER_RANK"):
        cfg.mixer_rank = int(os.environ["SGLANG_LOOPED_MIXER_RANK"])
    if os.environ.get("SGLANG_LOOPED_ENTRY_RANK"):
        cfg.entry_rank = int(os.environ["SGLANG_LOOPED_ENTRY_RANK"])
    if os.environ.get("SGLANG_LOOPED_LORA_ALPHA"):
        cfg.lora_alpha = float(os.environ["SGLANG_LOOPED_LORA_ALPHA"])
    if os.environ.get("SGLANG_LOOPED_PER_PASS") is not None:
        cfg.per_pass_conditioning = _env_bool("SGLANG_LOOPED_PER_PASS", cfg.per_pass_conditioning)
    if os.environ.get("SGLANG_LOOPED_FP32_LORA_EVAL") is not None:
        cfg.fp32_lora_eval = _env_bool("SGLANG_LOOPED_FP32_LORA_EVAL", cfg.fp32_lora_eval)
    if os.environ.get("SGLANG_LOOPED_FP32_MIXER") is not None:
        cfg.fp32_mixer = _env_bool("SGLANG_LOOPED_FP32_MIXER", cfg.fp32_mixer)
    elif cfg.fp32_lora_eval:
        cfg.fp32_mixer = True
    if os.environ.get("SGLANG_LOOPED_CLAMP_PASS_IDX"):
        cfg.clamp_pass_idx = int(os.environ["SGLANG_LOOPED_CLAMP_PASS_IDX"])
    if os.environ.get("SGLANG_LOOPED_CD_OMEGA"):
        cfg.loop_cd_omega = float(os.environ["SGLANG_LOOPED_CD_OMEGA"])
    if os.environ.get("SGLANG_LOOPED_CD_REF"):
        cfg.loop_cd_ref = os.environ["SGLANG_LOOPED_CD_REF"].strip()
    if os.environ.get("SGLANG_LOOPED_CD_RMS_MATCH") is not None:
        cfg.loop_cd_rms_match = _env_bool("SGLANG_LOOPED_CD_RMS_MATCH", cfg.loop_cd_rms_match)
    if os.environ.get("SGLANG_LOOPED_CD_THINKING") is not None:
        cfg.loop_cd_thinking = _env_bool("SGLANG_LOOPED_CD_THINKING", cfg.loop_cd_thinking)
    if os.environ.get("SGLANG_LOOPED_CD_OUTLIER_THRESH"):
        cfg.loop_cd_outlier_thresh = float(os.environ["SGLANG_LOOPED_CD_OUTLIER_THRESH"])
    if os.environ.get("SGLANG_LOOPED_RICCATI_RHO_GUARD"):
        cfg.riccati_rho_guard = float(os.environ["SGLANG_LOOPED_RICCATI_RHO_GUARD"])

    if cfg.enabled and not (0 < cfg.core_start < cfg.core_end):
        raise ValueError(
            f"Invalid looped core bounds: core_start={cfg.core_start}, core_end={cfg.core_end}"
        )
    if cfg.mode not in ("gated_workspace", "anchor_reset", "residual_refine"):
        raise ValueError(f"Unsupported looped mode: {cfg.mode!r}")
    return cfg


def expand_layers_block_type(
    physical_block_types: Sequence[str],
    loop_cfg: Optional[LoopedQwen4Config] = None,
) -> List[str]:
    """Expand physical layer block types into execution-order virtual cache layer types.

    Returns `physical_block_types` unchanged when looping is disabled OR when the
    config represents a 1-layer MTP draft (`len(physical_block_types) < core_end`).
    """
    base = list(physical_block_types)
    cfg = loop_cfg if loop_cfg is not None else resolve_looped_qwen4_config()
    if not cfg.enabled or len(base) < cfg.core_end:
        return base
    cs, ce, T = cfg.core_start, cfg.core_end, cfg.num_passes
    return base[:cs] + (base[cs:ce] * T) + base[ce:]


def compute_execution_order_cache_ids(
    num_phys_layers: int,
    core_start: int,
    core_end: int,
    num_passes: int,
) -> Tuple[List[int], List[List[int]], List[int], int]:
    """Return `(prelude_ids, core_pass_ids[p][i], coda_ids, total_cache_layers)`."""
    if num_passes <= 1:
        prelude = list(range(0, core_start))
        core_0 = list(range(core_start, core_end))
        coda = list(range(core_end, num_phys_layers))
        return prelude, [core_0], coda, num_phys_layers
    core_len = core_end - core_start
    prelude = list(range(0, core_start))
    core_passes = [
        list(range(core_start + p * core_len, core_start + (p + 1) * core_len))
        for p in range(num_passes)
    ]
    coda_start = core_start + num_passes * core_len
    coda_len = num_phys_layers - core_end
    coda = list(range(coda_start, coda_start + coda_len))
    total = coda_start + coda_len
    return prelude, core_passes, coda, total


# ---------------------------------------------------------------------------
# Pure-PyTorch Math Primitives (exact parity with `looped_qwen38_flash.py`)
# ---------------------------------------------------------------------------


def _clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def rms_match_fp32(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + float(eps))
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + float(eps))
    return sf * (ref_rms / src_rms)


def rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    d = x.shape[-1] // hc_count
    grouped = x.reshape(*x.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + float(eps))
    return rms.expand_as(grouped).reshape(x.shape)


def grouped_rms_unit(
    x: torch.Tensor,
    hc_count: int,
    eps: float = 1e-6,
    *,
    out_dtype: Optional[torch.dtype] = None,
    return_rms: bool = False,
):
    """Per-stream unit RMS-normalized tensor (and optionally per-stream RMS) in one pass."""
    dt = out_dtype if out_dtype is not None else x.dtype
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and dt == torch.bfloat16
        and x.is_contiguous()
        and (x.shape[-1] // hc_count) <= 4096
        and (x.numel() // max(1, x.shape[-1])) <= 64
    ):
        from sglang.srt.models.qwen4_exp_looped_kernels import triton_grouped_rms_unit

        return triton_grouped_rms_unit(
            x, hc_count, eps, out_dtype=dt, return_rms=return_rms
        )
    xf = x.float()
    d = xf.shape[-1] // hc_count
    grouped = xf.reshape(*xf.shape[:-1], hc_count, d)
    ms = torch.mean(grouped * grouped, dim=-1, keepdim=True) + float(eps)
    inv_rms = torch.rsqrt(ms)
    unit = (grouped * inv_rms).reshape(x.shape).to(dt)
    if not return_rms:
        return unit
    rms = (ms * inv_rms).expand_as(grouped).reshape(x.shape).to(dt)
    return unit, rms


def _fast_bf16_linear(x_2d: torch.Tensor, w_nk: torch.Tensor) -> torch.Tensor:
    """Compute `x_2d @ w_nk.t()` using SGLang's Blackwell split-K `bf16_gemv` when eligible."""
    if (
        x_2d.is_cuda
        and x_2d.dtype == torch.bfloat16
        and w_nk.dtype == torch.bfloat16
        and x_2d.is_contiguous()
        and w_nk.is_contiguous()
        and x_2d.shape[1] % 128 == 0
        and w_nk.shape[0] % 32 == 0
        and x_2d.shape[0] > 0
    ):
        from sglang.srt.layers.quantization.w8a16_gemv import _m_limit, bf16_gemv

        if x_2d.shape[0] <= _m_limit():
            return bf16_gemv(x_2d, w_nk)
    return torch.matmul(x_2d, w_nk.t())


class GroupedStandardRMSNorm(nn.Module):
    """Per-stream RMSNorm matching `qwen4_exp_mlx.GroupedRMSNorm(hc_count * hidden, hidden)`."""

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dims = int(dims)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.register_buffer("weight", torch.ones(self.dims, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        grouped = x.reshape(*orig_shape[:-1], -1, self.group_size)
        normed = grouped * torch.rsqrt(
            torch.mean(grouped * grouped, dim=-1, keepdim=True) + self.eps
        )
        return normed.reshape(orig_shape) * self.weight


class HCPreFoldedWorkspaceEntry(nn.Module):
    """4-stream Hyper-Connection recurrent entry gate matching `HCWorkspaceEntry` bit-for-bit."""

    def __init__(self, hidden_size: int, hc_count: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.eps = float(eps)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.norm_s = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.norm_a = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("entry_a_t", torch.zeros(hc_hidden * 2, eff_rank, dtype=torch.float32))
        self.register_buffer("entry_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("gs_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("gm_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self._fast_ready = False

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int] = None,
        device: torch.device,
    ) -> None:
        gs = tensors["workspace_entry.g_state_base"].float().clone()
        gm = tensors["workspace_entry.g_mix_base"].float().clone()
        if per_pass and "workspace_entry.g_state_pass" in tensors:
            ns = tensors["workspace_entry.g_state_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            gs = (
                gs
                + tensors["workspace_entry.g_state_pass"][pi].float()
                + tensors["workspace_entry.g_state_rem"][ri].float()
            )
            gm = (
                gm
                + tensors["workspace_entry.g_mix_pass"][pi].float()
                + tensors["workspace_entry.g_mix_rem"][ri].float()
            )
        self.to(device)
        self.norm_s.weight.copy_(tensors["workspace_entry.norm_s.weight"].float().to(device))
        self.norm_a.weight.copy_(tensors["workspace_entry.norm_a.weight"].float().to(device))
        self.entry_a_t.copy_(tensors["workspace_entry.entry_a"].float().t().contiguous().to(device))
        self.entry_b_t.copy_(tensors["workspace_entry.entry_b"].float().t().contiguous().to(device))
        self.gs_eff.copy_(torch.tanh(gs).to(device))
        self.gm_eff.copy_(gm.to(device))

    @torch.no_grad()
    def prepare_fast_buffers(self, dtype: torch.dtype, *, drop_fp32: bool = False) -> None:
        """Algebraically fold norm weights & gates into compact BF16 GEMM weights."""
        hc_hidden = self.hc_count * self.hidden_size
        dev = self.entry_a_t.device
        as_w = (self.entry_a_t[:hc_hidden] * self.norm_s.weight.unsqueeze(1)).to(dtype).contiguous()
        aa_w = (self.entry_a_t[hc_hidden:] * self.norm_a.weight.unsqueeze(1)).to(dtype).contiguous()
        bg_w = (self.entry_b_t * self.gm_eff.unsqueeze(0)).to(dtype).contiguous()
        gs_ns = (self.gs_eff * self.norm_s.weight).to(dtype).contiguous()
        one_m_gs = (1.0 - self.gs_eff).to(dtype).contiguous()
        self.register_buffer("entry_as_fast", as_w, persistent=False)
        self.register_buffer("entry_aa_fast", aa_w, persistent=False)
        self.register_buffer("entry_bg_fast", bg_w, persistent=False)
        self.register_buffer("entry_as_nk", as_w.t().contiguous(), persistent=False)
        self.register_buffer("entry_aa_nk", aa_w.t().contiguous(), persistent=False)
        self.register_buffer("entry_bg_nk", bg_w.t().contiguous(), persistent=False)
        self.register_buffer("gs_norm_s_fast", gs_ns, persistent=False)
        self.register_buffer("one_minus_gs_fast", one_m_gs, persistent=False)
        self._fast_ready = True
        if drop_fp32:
            self.entry_a_t = torch.empty(0, dtype=torch.float32, device=dev)
            self.entry_b_t = torch.empty(0, dtype=torch.float32, device=dev)

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = ns * rms_per_stream(af, self.hc_count, eps=self.eps)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a_t) @ self.entry_b_t
        out = af + self.gs_eff * (s_hat - af) + self.gm_eff * delta
        return out.to(orig_dtype)

    def forward_fast(
        self,
        anchor: torch.Tensor,
        anchor_unit: torch.Tensor,
        anchor_rms: torch.Tensor,
        s_prev_unit: torch.Tensor,
    ) -> torch.Tensor:
        """Fast pre-folded BF16 entry reusing precomputed unit-RMS norms (no `cat`)."""
        orig_shape = anchor.shape
        orig_dtype = anchor.dtype
        dt = self.entry_as_fast.dtype
        a_2d = anchor.reshape(-1, orig_shape[-1])
        if a_2d.dtype != dt:
            a_2d = a_2d.to(dt)
        au_2d = anchor_unit.reshape(-1, orig_shape[-1])
        ar_2d = anchor_rms.reshape(-1, orig_shape[-1])
        su_2d = s_prev_unit.reshape(-1, orig_shape[-1])
        if au_2d.dtype != dt:
            au_2d = au_2d.to(dt)
            ar_2d = ar_2d.to(dt)
        if su_2d.dtype != dt:
            su_2d = su_2d.to(dt)
        h = torch.matmul(su_2d, self.entry_as_fast)
        h.addmm_(au_2d, self.entry_aa_fast)
        out = a_2d * self.one_minus_gs_fast
        out.addcmul_(su_2d * ar_2d, self.gs_norm_s_fast)
        out.addmm_(h, self.entry_bg_fast)
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out.reshape(orig_shape)

    def forward_fast_with_mixer(
        self,
        anchor: torch.Tensor,
        anchor_unit: torch.Tensor,
        anchor_rms: torch.Tensor,
        s_prev_unit: torch.Tensor,
        mixer: "HCPreFoldedCrossPassMixer",
        h_mix: torch.Tensor,
    ) -> torch.Tensor:
        """Fused WorkspaceEntry + CrossPassMixer[0] for pass p >= 1."""
        orig_shape = anchor.shape
        orig_dtype = anchor.dtype
        dt = self.entry_as_fast.dtype
        a_2d = anchor.reshape(-1, orig_shape[-1])
        au_2d = anchor_unit.reshape(-1, orig_shape[-1])
        ar_2d = anchor_rms.reshape(-1, orig_shape[-1])
        su_2d = s_prev_unit.reshape(-1, orig_shape[-1])
        m = a_2d.shape[0]
        if (
            self._fast_ready
            and mixer._fast_ready
            and a_2d.is_cuda
            and dt == torch.bfloat16
            and orig_dtype == torch.bfloat16
            and mixer.mix_bg_fast.dtype == torch.bfloat16
            and h_mix.dtype == torch.bfloat16
            and a_2d.dtype == torch.bfloat16
            and au_2d.dtype == torch.bfloat16
            and ar_2d.dtype == torch.bfloat16
            and su_2d.dtype == torch.bfloat16
            and 0 < m <= 64
            and a_2d.is_contiguous()
            and au_2d.is_contiguous()
            and ar_2d.is_contiguous()
            and su_2d.is_contiguous()
            and h_mix.stride(-1) == 1
        ):
            from sglang.srt.models.qwen4_exp_looped_kernels import (
                triton_dual_shrink,
                triton_workspace_crosspass_apply,
            )

            if m <= 32 and 1 <= self.entry_as_nk.shape[0] <= 128:
                h_entry = triton_dual_shrink(
                    su_2d, self.entry_as_nk, au_2d, self.entry_aa_nk
                )
            else:
                h_entry = _fast_bf16_linear(su_2d, self.entry_as_nk) + _fast_bf16_linear(
                    au_2d, self.entry_aa_nk
                )
            out = triton_workspace_crosspass_apply(
                a_2d,
                su_2d,
                ar_2d,
                self.one_minus_gs_fast,
                self.gs_norm_s_fast,
                h_entry,
                self.entry_bg_nk,
                mixer.scale_x_fast,
                h_mix,
                mixer.mix_bg_nk,
            )
            return out.reshape(orig_shape)
        x = self.forward_fast(anchor, anchor_unit, anchor_rms, s_prev_unit)
        return mixer.apply_with_h(x, h_mix)


class HCPreFoldedCrossPassMixer(nn.Module):
    """4-stream Hyper-Connection cross-pass mixer matching `HCCrossPassMixer` bit-for-bit."""

    def __init__(self, hidden_size: int, hc_count: int, rank: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.eps = float(eps)
        hc_hidden = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), hc_hidden)
        self.eff_rank = eff_rank
        self.norm = GroupedStandardRMSNorm(hc_hidden, self.hidden_size, eps=eps)
        self.register_buffer("mix_a_t", torch.zeros(hc_hidden, eff_rank, dtype=torch.float32))
        self.register_buffer("mix_b_t", torch.zeros(eff_rank, hc_hidden, dtype=torch.float32))
        self.register_buffer("g_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self.register_buffer("dk_eff", torch.zeros(hc_hidden, dtype=torch.float32))
        self._fast_ready = False

    @torch.no_grad()
    def load_from_ckpt(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        step_idx: int,
        p_idx: int,
        rem_idx: int,
        per_pass: bool,
        max_slot: Optional[int] = None,
        device: torch.device,
    ) -> None:
        pfx = f"core_steps.{step_idx}.mixer."
        g = tensors[f"{pfx}gamma"].float().clone()
        dk = tensors[f"{pfx}delta_kappa"].float().clone()
        if per_pass and f"{pfx}gamma_pass" in tensors:
            ns = tensors[f"{pfx}gamma_pass"].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            g = g + tensors[f"{pfx}gamma_pass"][pi].float() + tensors[f"{pfx}gamma_rem"][ri].float()
            dk = (
                dk
                + tensors[f"{pfx}dkappa_pass"][pi].float()
                + tensors[f"{pfx}dkappa_rem"][ri].float()
            )
        self.to(device)
        self.norm.weight.copy_(tensors[f"{pfx}norm.weight"].float().to(device))
        self.mix_a_t.copy_(tensors[f"{pfx}mix_a"].float().t().contiguous().to(device))
        self.mix_b_t.copy_(tensors[f"{pfx}mix_b"].float().t().contiguous().to(device))
        self.g_eff.copy_(g.to(device))
        self.dk_eff.copy_(dk.to(device))

    @torch.no_grad()
    def prepare_fast_buffers(self, dtype: torch.dtype, *, drop_fp32: bool = False) -> torch.Tensor:
        """Pre-fold `norm.weight`, `g_eff`, `1 + dk_eff` into BF16; return `[rank, hc_hidden]` A weight."""
        dev = self.mix_a_t.device
        mix_aw_nk = (self.mix_a_t * self.norm.weight.unsqueeze(1)).t().to(dtype).contiguous()
        mix_bg = (self.mix_b_t * self.g_eff.unsqueeze(0)).to(dtype).contiguous()
        scale_x = (1.0 + self.dk_eff).to(dtype).contiguous()
        self.register_buffer("mix_bg_fast", mix_bg, persistent=False)
        self.register_buffer("mix_bg_nk", mix_bg.t().contiguous(), persistent=False)
        self.register_buffer("scale_x_fast", scale_x, persistent=False)
        self._fast_ready = True
        if drop_fp32:
            self.mix_a_t = torch.empty(0, dtype=torch.float32, device=dev)
            self.mix_b_t = torch.empty(0, dtype=torch.float32, device=dev)
        return mix_aw_nk

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a_t) @ self.mix_b_t
        xf = x.float()
        out = xf + self.dk_eff * xf + self.g_eff * delta
        return out.to(orig_dtype)

    def apply_with_h(self, x: Any, h_2d: torch.Tensor) -> torch.Tensor:
        """Apply pre-batched mixer projection `h_2d [M, rank]` with zero temp `delta` allocation.

        Also absorbs a deferred `_PendingHCCombine` directly into the Triton
        kernel on CUDA decode/verify rows (`M <= 32`) so `hc_combine_apply` +
        `mul` + `addmm_` collapse into a single PDL-enabled launch.
        """
        dt = self.mix_bg_fast.dtype
        if not isinstance(x, torch.Tensor) and hasattr(x, "materialize") and hasattr(x, "residuals"):
            residuals = x.residuals
            hyper_input = residuals[0]
            gate_partials = residuals[2] if len(residuals) > 2 else None
            m = hyper_input.shape[0] if hyper_input.dim() == 2 else 0
            if (
                gate_partials is not None
                and gate_partials.dim() == 3
                and 0 < m <= 32
                and self.hidden_size % 64 == 0
                and hyper_input.is_cuda
                and dt == torch.bfloat16
                and hyper_input.dtype == torch.bfloat16
                and x.block_output.dtype == torch.bfloat16
                and h_2d.dtype == torch.bfloat16
                and hyper_input.is_contiguous()
                and x.block_output.is_contiguous()
                and gate_partials.is_contiguous()
                and h_2d.stride(-1) == 1
                and (
                    x.shared_output is None
                    or (
                        x.shared_gate is not None
                        and x.shared_output.shape == x.block_output.shape
                        and x.shared_output.dtype == torch.bfloat16
                        and x.shared_output.is_contiguous()
                        and x.shared_gate.dtype == torch.float32
                        and x.shared_gate.is_contiguous()
                    )
                )
            ):
                from sglang.srt.models.qwen4_exp_looped_kernels import (
                    triton_combine_crosspass_apply,
                )

                return triton_combine_crosspass_apply(
                    x.block_output,
                    hyper_input,
                    gate_partials,
                    x.shared_output,
                    x.shared_gate,
                    self.scale_x_fast,
                    h_2d,
                    self.mix_bg_nk,
                    self.hc_count,
                    self.hidden_size,
                )
            x = x.materialize()

        orig_shape = x.shape
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, orig_shape[-1])
        if (
            x_2d.is_cuda
            and dt == torch.bfloat16
            and orig_dtype == torch.bfloat16
            and h_2d.dtype == torch.bfloat16
            and 0 < x_2d.shape[0] <= 64
            and x_2d.is_contiguous()
            and h_2d.stride(-1) == 1
        ):
            from sglang.srt.models.qwen4_exp_looped_kernels import triton_crosspass_apply

            return triton_crosspass_apply(
                x_2d, self.scale_x_fast, h_2d, self.mix_bg_nk
            ).reshape(orig_shape)
        if x_2d.dtype != dt:
            x_2d = x_2d.to(dt)
        out = x_2d * self.scale_x_fast
        out.addmm_(h_2d, self.mix_bg_fast)
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
        return out.reshape(orig_shape)


class ResidualGate(nn.Module):
    """Per-pass residual gate for `mode == 'residual_refine'`."""

    def __init__(self, hc_hidden: int) -> None:
        super().__init__()
        self.register_buffer("gate", torch.zeros(hc_hidden, dtype=torch.float32))


class SlicedLoRALinear(nn.Module):
    """Zero-copy wrapper around a frozen SGLang linear (BF16, FP8, or Blackwell NVFP4)
    adding one or more pre-folded low-rank LoRA deltas in-place onto exact output column slices.
    """

    _has_loop_lora = True

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[Tuple[int, int, torch.Tensor, torch.Tensor]],
        *,
        fp32_eval: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        self.fp32_eval = bool(fp32_eval)
        self._ranges: List[Tuple[int, int]] = []
        self._r_offsets: List[Tuple[int, int]] = []
        a_list: List[torch.Tensor] = []
        r_cursor = 0
        for idx, (start, end, a_t, b_eff_t) in enumerate(slices):
            s_i, e_i = int(start), int(end)
            if s_i < 0 or s_i >= e_i:
                raise ValueError(f"Invalid slice range ({s_i}, {e_i})")
            if a_t.ndim != 2 or b_eff_t.ndim != 2 or a_t.shape[1] != b_eff_t.shape[0]:
                raise ValueError(f"Invalid LoRA shapes {tuple(a_t.shape)} vs {tuple(b_eff_t.shape)}")
            if b_eff_t.shape[1] != (e_i - s_i):
                raise ValueError(
                    f"Slice width mismatch: range ({s_i},{e_i}) vs b_eff_t={tuple(b_eff_t.shape)}"
                )
            rank = int(a_t.shape[1])
            self._ranges.append((s_i, e_i))
            self._r_offsets.append((r_cursor, r_cursor + rank))
            r_cursor += rank
            a_buf = a_t.float().contiguous() if self.fp32_eval else a_t.contiguous()
            b_buf = b_eff_t.float().contiguous() if self.fp32_eval else b_eff_t.contiguous()
            a_list.append(a_buf)
            self.register_buffer(f"a_t_{idx}", a_buf)
            self.register_buffer(f"b_t_{idx}", b_buf)
        self._n_slices = len(self._ranges)
        self._total_rank = r_cursor
        self._max_slice_rank = max((r1 - r0 for r0, r1 in self._r_offsets), default=0)
        self._has_block_b = False
        self._block_out_dim = 0
        if self._n_slices > 0:
            a_cat = torch.cat(a_list, dim=1).contiguous()
            self.register_buffer("a_cat_t", a_cat, persistent=False)
            if not self.fp32_eval:
                self.register_buffer("a_cat_nk", a_cat.t().contiguous(), persistent=False)
                for idx in range(self._n_slices):
                    b_t = getattr(self, f"b_t_{idx}")
                    self.register_buffer(f"b_nk_{idx}", b_t.t().contiguous(), persistent=False)
            # For small contiguous multi-slice targets (in_proj_ba=96, shared gate_up=1280),
            # pack a single block-diagonal B matrix so both A and B run in 1 GEMM each.
            if self._n_slices > 1:
                contiguous_from_zero = self._ranges[0][0] == 0 and all(
                    self._ranges[i][0] == self._ranges[i - 1][1] for i in range(1, self._n_slices)
                )
                total_out = self._ranges[-1][1]
                if contiguous_from_zero and total_out <= 2048:
                    b0 = getattr(self, "b_t_0")
                    b_block = torch.zeros(
                        self._total_rank, total_out, dtype=b0.dtype, device=b0.device
                    )
                    for idx, ((s_i, e_i), (r0, r1)) in enumerate(zip(self._ranges, self._r_offsets)):
                        b_block[r0:r1, s_i:e_i].copy_(getattr(self, f"b_t_{idx}"))
                    self.register_buffer("b_block_t", b_block, persistent=False)
                    self._has_block_b = True
                    self._block_out_dim = total_out

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name in ("quant_method", "_rht_signs_256"):
                raise
            base = self._modules.get("base")
            if base is not None:
                return getattr(base, name)
            raise

    @torch.no_grad()
    def zero_slices_(self) -> None:
        if self._n_slices > 0:
            self.a_cat_t.zero_()
            if not self.fp32_eval:
                self.a_cat_nk.zero_()
            if self._has_block_b:
                self.b_block_t.zero_()
        for idx in range(self._n_slices):
            getattr(self, f"a_t_{idx}").zero_()
            getattr(self, f"b_t_{idx}").zero_()
            if not self.fp32_eval:
                getattr(self, f"b_nk_{idx}").zero_()

    def apply_lora_inplace_(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Add fused LoRA deltas in-place onto `out` (zero `out.clone()`, zero `delta` alloc)."""
        if self._n_slices == 0:
            return out
        if not out.is_contiguous():
            out = out.contiguous()
        x_2d = x.reshape(-1, x.shape[-1])
        out_2d = out.reshape(-1, out.shape[-1])
        if (
            not self.fp32_eval
            and x_2d.is_cuda
            and out_2d.is_cuda
            and x_2d.dtype == torch.bfloat16
            and out_2d.dtype == torch.bfloat16
            and self.a_cat_nk.dtype == torch.bfloat16
            and 1 <= x_2d.shape[0] <= 32
            and 1 <= self._n_slices <= 3
            and self._total_rank <= 64
            and self._max_slice_rank <= 64
            and out_2d.stride(1) == 1
        ):
            from sglang.srt.models.qwen4_exp_looped_kernels import (
                triton_lora_expand_add,
                triton_lora_shrink,
            )

            if x_2d.stride(1) != 1:
                x_2d = x_2d.contiguous()
            h_cat = triton_lora_shrink(x_2d, self.a_cat_nk)
            slices = [
                (
                    getattr(self, f"b_nk_{idx}"),
                    out_2d,
                    s_i,
                    e_i - s_i,
                    r0,
                    r1 - r0,
                )
                for idx, ((s_i, e_i), (r0, r1)) in enumerate(zip(self._ranges, self._r_offsets))
            ]
            triton_lora_expand_add(h_cat, slices)
            return out
        if self.fp32_eval:
            h_cat = torch.matmul(x_2d.float(), self.a_cat_t)
            if self._n_slices == 1 and self._ranges[0][0] == 0 and self._ranges[0][1] == out_2d.shape[1]:
                out_2d.add_(torch.matmul(h_cat, self.b_t_0).to(out_2d.dtype))
            elif self._has_block_b and self._block_out_dim == out_2d.shape[1]:
                out_2d.add_(torch.matmul(h_cat, self.b_block_t).to(out_2d.dtype))
            else:
                for idx, ((s_i, e_i), (r0, r1)) in enumerate(zip(self._ranges, self._r_offsets)):
                    b_t = getattr(self, f"b_t_{idx}")
                    out_2d[:, s_i:e_i].add_(torch.matmul(h_cat[:, r0:r1], b_t).to(out_2d.dtype))
            return out

        a_dt = self.a_cat_t.dtype
        if x_2d.dtype != a_dt:
            x_2d = x_2d.to(a_dt)
        h_cat = torch.matmul(x_2d, self.a_cat_t)
        same_out_dt = out_2d.dtype == a_dt
        if self._n_slices == 1 and self._ranges[0][0] == 0 and self._ranges[0][1] == out_2d.shape[1]:
            if same_out_dt:
                out_2d.addmm_(h_cat, self.b_t_0)
            else:
                out_2d.add_(torch.matmul(h_cat, self.b_t_0).to(out_2d.dtype))
            return out
        if self._has_block_b and self._block_out_dim == out_2d.shape[1]:
            if same_out_dt:
                out_2d.addmm_(h_cat, self.b_block_t)
            else:
                out_2d.add_(torch.matmul(h_cat, self.b_block_t).to(out_2d.dtype))
            return out
        for idx, ((s_i, e_i), (r0, r1)) in enumerate(zip(self._ranges, self._r_offsets)):
            b_t = getattr(self, f"b_t_{idx}")
            h_i = h_cat[:, r0:r1]
            if same_out_dt:
                out_2d[:, s_i:e_i].addmm_(h_i, b_t)
            else:
                out_2d[:, s_i:e_i].add_(torch.matmul(h_i, b_t).to(out_2d.dtype))
        return out

    def apply_lora_silu_mul(self, x: torch.Tensor, gate_up: torch.Tensor) -> Optional[torch.Tensor]:
        """Fused LoRA + SiLU(gate)*up for `shared_expert.gate_up_proj`, or None."""
        if (
            self.fp32_eval
            or self._n_slices != 2
            or not x.is_cuda
            or not gate_up.is_cuda
            or x.dtype != torch.bfloat16
            or gate_up.dtype != torch.bfloat16
            or self.a_cat_nk.dtype != torch.bfloat16
            or x.dim() != 2
            or gate_up.dim() != 2
            or not (1 <= x.shape[0] <= 32)
            or not gate_up.is_contiguous()
            or self._total_rank > 64
            or self._max_slice_rank > 64
        ):
            return None
        h_dim = gate_up.shape[1] // 2
        if self._ranges != [(0, h_dim), (h_dim, 2 * h_dim)]:
            return None
        from sglang.srt.models.qwen4_exp_looped_kernels import (
            triton_lora_expand_silu_mul,
            triton_lora_shrink,
        )

        x_2d = x if x.stride(1) == 1 else x.contiguous()
        h_cat = triton_lora_shrink(x_2d, self.a_cat_nk)
        r0_0, r1_0 = self._r_offsets[0]
        r0_1, r1_1 = self._r_offsets[1]
        return triton_lora_expand_silu_mul(
            gate_up,
            h_cat,
            self.b_nk_0,
            r0_0,
            r1_0 - r0_0,
            self.b_nk_1,
            r0_1,
            r1_1 - r0_1,
        )

    def apply_lora_split_inplace_(
        self,
        x: torch.Tensor,
        out0: torch.Tensor,
        out1: torch.Tensor,
        split_n: int,
    ) -> None:
        """Add LoRA deltas directly in-place into pre-split `(out0[:, :split_n], out1[:, split_n:])`."""
        if self._n_slices == 0:
            return
        x_2d = x.reshape(-1, x.shape[-1])
        o0 = out0.reshape(-1, out0.shape[-1])
        o1 = out1.reshape(-1, out1.shape[-1])
        if (
            not self.fp32_eval
            and x_2d.is_cuda
            and o0.is_cuda
            and o1.is_cuda
            and x_2d.dtype == torch.bfloat16
            and o0.dtype == torch.bfloat16
            and o1.dtype == torch.bfloat16
            and self.a_cat_nk.dtype == torch.bfloat16
            and 1 <= x_2d.shape[0] <= 32
            and self._n_slices == 2
            and self._total_rank <= 64
            and self._max_slice_rank <= 64
            and o0.stride(1) == 1
            and o1.stride(1) == 1
            and self._ranges[0][1] <= split_n
            and self._ranges[1][0] >= split_n
        ):
            from sglang.srt.models.qwen4_exp_looped_kernels import (
                triton_lora_expand_add,
                triton_lora_shrink,
            )

            if x_2d.stride(1) != 1:
                x_2d = x_2d.contiguous()
            h_cat = triton_lora_shrink(x_2d, self.a_cat_nk)
            s0, e0 = self._ranges[0]
            s1, e1 = self._ranges[1]
            r0_0, r1_0 = self._r_offsets[0]
            r0_1, r1_1 = self._r_offsets[1]
            triton_lora_expand_add(
                h_cat,
                [
                    (self.b_nk_0, o0, s0, e0 - s0, r0_0, r1_0 - r0_0),
                    (self.b_nk_1, o1, s1 - split_n, e1 - s1, r0_1, r1_1 - r0_1),
                ],
            )
            return
        if self.fp32_eval:
            h_cat = torch.matmul(x_2d.float(), self.a_cat_t)
            for idx, ((s_i, e_i), (r0, r1)) in enumerate(zip(self._ranges, self._r_offsets)):
                b_t = getattr(self, f"b_t_{idx}")
                delta = torch.matmul(h_cat[:, r0:r1], b_t)
                if e_i <= split_n:
                    o0[:, s_i:e_i].add_(delta.to(o0.dtype))
                elif s_i >= split_n:
                    o1[:, s_i - split_n : e_i - split_n].add_(delta.to(o1.dtype))
                else:
                    cut = split_n - s_i
                    o0[:, s_i:split_n].add_(delta[:, :cut].to(o0.dtype))
                    o1[:, : e_i - split_n].add_(delta[:, cut:].to(o1.dtype))
            return

        a_dt = self.a_cat_t.dtype
        if x_2d.dtype != a_dt:
            x_2d = x_2d.to(a_dt)
        h_cat = torch.matmul(x_2d, self.a_cat_t)
        for idx, ((s_i, e_i), (r0, r1)) in enumerate(zip(self._ranges, self._r_offsets)):
            b_t = getattr(self, f"b_t_{idx}")
            h_i = h_cat[:, r0:r1]
            if e_i <= split_n:
                dst = o0 if (s_i == 0 and e_i == o0.shape[1]) else o0[:, s_i:e_i]
                if dst.dtype == a_dt:
                    dst.addmm_(h_i, b_t)
                else:
                    dst.add_(torch.matmul(h_i, b_t).to(dst.dtype))
            elif s_i >= split_n:
                s1, e1 = s_i - split_n, e_i - split_n
                dst = o1 if (s1 == 0 and e1 == o1.shape[1]) else o1[:, s1:e1]
                if dst.dtype == a_dt:
                    dst.addmm_(h_i, b_t)
                else:
                    dst.add_(torch.matmul(h_i, b_t).to(dst.dtype))
            else:
                cut = split_n - s_i
                delta = torch.matmul(h_i, b_t)
                o0[:, s_i:split_n].add_(delta[:, :cut].to(o0.dtype))
                o1[:, : e_i - split_n].add_(delta[:, cut:].to(o1.dtype))

    def forward(self, x: torch.Tensor):
        res = self.base(x)
        if isinstance(res, tuple):
            out, bias = res
            is_tuple = True
        else:
            out, bias = res, None
            is_tuple = False
        if self._n_slices > 0:
            out = self.apply_lora_inplace_(x, out)
        return (out, bias) if is_tuple else out


def fold_lora_pair(
    tensors: Dict[str, torch.Tensor],
    key_prefix: str,
    *,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    dtype: torch.dtype = torch.bfloat16,
    max_slot: Optional[int] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fold `scale * (1 + pass_delta[pi] + rem_delta[ri])` into `(a_t [in, r], b_eff_t [r, out])`."""
    ka = f"{key_prefix}.lora_a"
    kb = f"{key_prefix}.lora_b"
    if ka not in tensors or kb not in tensors:
        return None
    a = tensors[ka].float()  # (r, in)
    b = tensors[kb].float()  # (out, r)
    rank = a.shape[0]
    scale = (
        (lora_alpha / float(rank))
        if (rank > 0 and lora_alpha > 0.0)
        else (1.0 if rank > 0 else 0.0)
    )
    gate = torch.ones(rank, dtype=torch.float32)
    if per_pass and p_idx is not None and rem_idx is not None:
        kp = f"{key_prefix}.pass_delta"
        kr = f"{key_prefix}.rem_delta"
        if kp in tensors and kr in tensors:
            ns = tensors[kp].shape[0]
            pi, ri = _clamp_slot(p_idx, ns, max_slot), _clamp_slot(rem_idx, ns, max_slot)
            gate = gate + tensors[kp][pi].float() + tensors[kr][ri].float()
    b_eff = b * (gate * scale).unsqueeze(0)  # (out, r)
    return a.t().to(dtype).contiguous(), b_eff.t().to(dtype).contiguous()


def apply_loopcd_hidden(
    m_prev: torch.Tensor,
    m_ref: torch.Tensor,
    *,
    omega_buf: torch.Tensor,
    rms_match_enabled: bool = True,
    outlier_rms_thresh: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """CUDA-graph-safe FP32 global ratio-preserving LoopCD-Hidden across 4 HC streams."""
    mf = m_prev.float()
    rf = m_ref.float()
    omega_f = omega_buf.to(device=mf.device, dtype=torch.float32)
    if outlier_rms_thresh > 0.0:
        rms = torch.sqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + float(eps))
        keep_mask = torch.abs(mf) <= (float(outlier_rms_thresh) * rms)
        delta = torch.where(keep_mask, mf - rf, torch.zeros_like(mf))
        h_cd = mf + omega_f * delta
        if rms_match_enabled:
            km = keep_mask.to(dtype=mf.dtype)
            cnt = km.sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((h_cd * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            ref_ms = torch.sum((mf * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            scale = torch.sqrt(ref_ms + float(eps)) / torch.sqrt(src_ms + float(eps))
            h_scaled = torch.where(cnt > 0.0, h_cd * scale, h_cd)
            h_cd = torch.where(keep_mask, h_scaled, mf)
    else:
        h_cd = mf + omega_f * (mf - rf)
        if rms_match_enabled:
            h_cd = rms_match_fp32(h_cd, mf, eps=eps)
    out = h_cd.to(m_prev.dtype)
    return torch.where(omega_f != 0.0, out, m_prev)


def riccati_damp_step(
    m_prev: torch.Tensor,
    m_cur: torch.Tensor,
    prev_delta: torch.Tensor,
    *,
    rho_guard: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """CUDA-graph-safe contractive Riccati step damper for deep interior passes (`p >= 3`)."""
    pf = m_prev.float()
    cf = m_cur.float()
    df = cf - pf
    prev_n = torch.sqrt(torch.mean(prev_delta.float() ** 2, dim=-1, keepdim=True) + eps)
    cur_n = torch.sqrt(torch.mean(df * df, dim=-1, keepdim=True) + eps)
    max_n = float(rho_guard) * prev_n
    scale = torch.clamp(max_n / cur_n, max=1.0)
    return (pf + df * scale).to(m_cur.dtype)


# ---------------------------------------------------------------------------
# Zero-Duplication Shallow Shell Cloning & SGLang LoRA Attachment
# ---------------------------------------------------------------------------


def _shallow_module_clone(src: Any) -> Any:
    """Clone an `nn.Module` shell sharing all weights/params/buffers by reference,
    with independent `_modules`/`_parameters`/`_buffers`/`__dict__` dicts."""
    if not isinstance(src, nn.Module):
        import copy

        return copy.copy(src)
    clone = object.__new__(type(src))
    clone.__dict__ = src.__dict__.copy()
    clone._modules = src._modules.copy()
    clone._parameters = src._parameters.copy()
    clone._buffers = src._buffers.copy()
    for hook_attr in (
        "_backward_hooks",
        "_backward_pre_hooks",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
    ):
        val = getattr(src, hook_attr, None)
        if val is not None and hasattr(val, "copy"):
            setattr(clone, hook_attr, val.copy())
    return clone


def _build_loop_pass_layer_shell(
    src_layer: nn.Module,
    cache_lid: int,
    *,
    defer_combine: bool = False,
) -> nn.Module:
    """Build a zero-weight-duplication extra-pass shell for `src_layer` bound to `cache_lid`.

    All frozen base weights, 512 routed experts (`mlp.experts` with physical `layer_id`),
    `mlp.topk`, `mlp.shared_expert_gate`, `attn_hyper_connection`, and `mlp_hyper_connection`
    are shared by Python reference. Only stateful cache-ID owners (`linear_attn.attn`,
    `attn`, `indexer`) and LoRA-bearing shells (`linear_attn`, `mlp`, `mlp.shared_expert`)
    are distinct lightweight shell objects.
    """
    layer_shell = _shallow_module_clone(src_layer)
    layer_shell.layer_id = int(cache_lid)
    layer_shell.ple = None
    layer_shell._hc_defer_to_next_layer = bool(defer_combine)

    if hasattr(src_layer, "linear_attn"):
        src_la = src_layer.linear_attn
        la_shell = _shallow_module_clone(src_la)
        la_shell.layer_id = int(cache_lid)
        attn_shell = _shallow_module_clone(src_la.attn)
        attn_shell.layer_id = int(cache_lid)
        la_shell.attn = attn_shell
        # Re-probe direct layout so fused NVFP4/FP8 apply_into_split + in-place LoRA run cleanly
        la_shell._fused_in_proj_weight = None
        la_shell._direct_layout_ok_cached = None
        layer_shell.linear_attn = la_shell
    else:
        attn_shell = _shallow_module_clone(src_layer.attn)
        attn_shell.layer_id = int(cache_lid)
        layer_shell.attn = attn_shell
        if getattr(src_layer, "indexer", None) is not None:
            idx_shell = _shallow_module_clone(src_layer.indexer)
            idx_shell.layer_id = int(cache_lid)
            layer_shell.indexer = idx_shell

    # MoE shell: share experts + topk (physical layer_id preserved for Expert-Tier!)
    src_mlp = src_layer.mlp
    mlp_shell = _shallow_module_clone(src_mlp)
    mlp_shell._pending_shared_join = None
    mlp_shell._early_gate_value = None
    mlp_shell._sm120_se_ok_cached = None
    mlp_shell._sm120_se_lowbit_built = True
    mlp_shell._sm120_se_lowbit_pack = None
    if hasattr(src_mlp, "shared_expert") and src_mlp.shared_expert is not None:
        se_shell = _shallow_module_clone(src_mlp.shared_expert)
        se_shell._gateup_fused_ok = False
        se_shell._enable_silu_fp4_quant_fusion = False
        mlp_shell.shared_expert = se_shell
    layer_shell.mlp = mlp_shell
    return layer_shell


def _mark_layer_disable_sub5ms(layer: nn.Module) -> None:
    """Disable hb-v4-step-sub5ms SM120 decode fast-math/bypass kernels on a LoRA-domain layer.

    Prelude (`0..15`) and Coda tail (`40..47`) keep all sub5ms kernels active, while
    LoRA-targeted `core[16..31]` (both passes) and `coda[32..39]` stay on exact
    Triton/PTX + fused LoRA paths with zero bypass conflict.
    """
    layer._loop_disable_sub5ms = True
    mlp = getattr(layer, "mlp", None)
    if mlp is not None:
        mlp._loop_disable_sub5ms = True
        mlp._sm120_se_ok_cached = None
        mlp._sm120_se_lowbit_built = True
        mlp._sm120_se_lowbit_pack = None
    if hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        la._loop_disable_sub5ms = True
        out_proj = getattr(la, "out_proj", None)
        if out_proj is not None:
            getattr(out_proj, "base", out_proj)._loop_disable_sub5ms = True
    else:
        attn_owner = layer.self_attn if hasattr(layer, "self_attn") else layer
        o_proj = getattr(attn_owner, "o_proj", None)
        if o_proj is not None:
            getattr(o_proj, "base", o_proj)._loop_disable_sub5ms = True
    for hc_attr in ("attn_hyper_connection", "mlp_hyper_connection"):
        hc = getattr(layer, hc_attr, None)
        if hc is not None:
            hc._loop_disable_sub5ms = True


def _set_layer_cache_id(layer: nn.Module, cache_lid: int) -> None:
    """Re-bind cache-only layer IDs on a physical `coda` layer (preserving `mlp.experts` physical ID)."""
    layer.layer_id = int(cache_lid)
    if hasattr(layer, "linear_attn"):
        layer.linear_attn.layer_id = int(cache_lid)
        layer.linear_attn.attn.layer_id = int(cache_lid)
    else:
        layer.attn.layer_id = int(cache_lid)
        if getattr(layer, "indexer", None) is not None:
            layer.indexer.layer_id = int(cache_lid)


def _attach_sglang_qwen4_layer_loras(
    layer: nn.Module,
    tensors: Dict[str, torch.Tensor],
    *,
    key_prefix: str,
    lora_alpha: float,
    p_idx: Optional[int],
    rem_idx: Optional[int],
    per_pass: bool,
    fp32_eval: bool,
    dtype: torch.dtype,
    device: torch.device,
    config: Any,
    max_slot: Optional[int],
) -> int:
    """Attach pre-folded `SlicedLoRALinear` adapters onto a SGLang `Qwen4Exp` layer/shell."""
    n_attached = 0

    def _to_dev(pair):
        return (pair[0].to(device=device), pair[1].to(device=device)) if pair is not None else None

    def _wrap(owner: nn.Module, attr: str, slices) -> None:
        nonlocal n_attached
        base = getattr(owner, attr)
        if isinstance(base, SlicedLoRALinear):
            base = base.base
        setattr(owner, attr, SlicedLoRALinear(base, slices, fp32_eval=fp32_eval))
        n_attached += len(slices)

    hidden = int(config.hidden_size)
    if hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        key_dim = int(config.linear_num_key_heads) * int(config.linear_key_head_dim)
        val_dim = int(config.linear_num_value_heads) * int(config.linear_value_head_dim)
        qkv_dim = 2 * key_dim + val_dim
        num_v = int(config.linear_num_value_heads)

        pqkv = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.linear_attn.in_proj_qkv",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        pz = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.linear_attn.in_proj_z",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        if hasattr(la, "in_proj_qkvz"):
            qkvz_slices = []
            if pqkv is not None:
                qkvz_slices.append((0, qkv_dim, pqkv[0], pqkv[1]))
            if pz is not None:
                qkvz_slices.append((qkv_dim, qkv_dim + val_dim, pz[0], pz[1]))
            if qkvz_slices:
                la._fused_in_proj_weight = None
                la._direct_layout_ok_cached = None
                _wrap(la, "in_proj_qkvz", qkvz_slices)
        else:
            if pqkv is not None and hasattr(la, "in_proj_qkv"):
                _wrap(la, "in_proj_qkv", [(0, qkv_dim, pqkv[0], pqkv[1])])
            if pz is not None and hasattr(la, "in_proj_z"):
                _wrap(la, "in_proj_z", [(0, val_dim, pz[0], pz[1])])

        pb = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.linear_attn.in_proj_b",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        pa = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.linear_attn.in_proj_a",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        if hasattr(la, "in_proj_ba"):
            ba_slices = []
            if pb is not None:
                ba_slices.append((0, num_v, pb[0], pb[1]))
            if pa is not None:
                ba_slices.append((num_v, 2 * num_v, pa[0], pa[1]))
            if ba_slices:
                la._fused_in_proj_weight = None
                la._direct_layout_ok_cached = None
                _wrap(la, "in_proj_ba", ba_slices)
        else:
            if pb is not None and hasattr(la, "in_proj_b"):
                _wrap(la, "in_proj_b", [(0, num_v, pb[0], pb[1])])
            if pa is not None and hasattr(la, "in_proj_a"):
                _wrap(la, "in_proj_a", [(0, num_v, pa[0], pa[1])])

        po = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.linear_attn.out_proj",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        if po is not None and hasattr(la, "out_proj"):
            _wrap(la, "out_proj", [(0, hidden, po[0], po[1])])
    else:
        # Note: in SGLang Qwen4ExpAttentionDecoderLayer, qkv_proj and o_proj live directly on `layer`
        attn_owner = layer.self_attn if hasattr(layer, "self_attn") else layer
        attn_gate = bool(getattr(attn_owner, "attn_output_gate", True))
        q_dim = int(config.num_attention_heads) * int(config.head_dim) * (2 if attn_gate else 1)
        kv_dim = int(config.num_key_value_heads) * int(config.head_dim)

        pq = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.self_attn.q_proj",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        pk = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.self_attn.k_proj",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        pv = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.self_attn.v_proj",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        if hasattr(attn_owner, "qkv_proj"):
            qkv_slices = []
            if pq is not None:
                qkv_slices.append((0, q_dim, pq[0], pq[1]))
            if pk is not None:
                qkv_slices.append((q_dim, q_dim + kv_dim, pk[0], pk[1]))
            if pv is not None:
                qkv_slices.append((q_dim + kv_dim, q_dim + 2 * kv_dim, pv[0], pv[1]))
            if qkv_slices:
                _wrap(attn_owner, "qkv_proj", qkv_slices)
        else:
            if pq is not None and hasattr(attn_owner, "q_proj"):
                _wrap(attn_owner, "q_proj", [(0, q_dim, pq[0], pq[1])])
            if pk is not None and hasattr(attn_owner, "k_proj"):
                _wrap(attn_owner, "k_proj", [(0, kv_dim, pk[0], pk[1])])
            if pv is not None and hasattr(attn_owner, "v_proj"):
                _wrap(attn_owner, "v_proj", [(0, kv_dim, pv[0], pv[1])])

        po = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.self_attn.o_proj",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        if po is not None and hasattr(attn_owner, "o_proj"):
            _wrap(attn_owner, "o_proj", [(0, hidden, po[0], po[1])])

    # MoE router + shared_expert LoRA
    mlp = layer.mlp
    pr = _to_dev(
        fold_lora_pair(
            tensors,
            f"{key_prefix}.mlp.gate",
            lora_alpha=lora_alpha,
            p_idx=p_idx,
            rem_idx=rem_idx,
            per_pass=per_pass,
            dtype=dtype,
            max_slot=max_slot,
        )
    )
    if pr is not None and hasattr(mlp, "gate"):
        _wrap(mlp, "gate", [(0, int(config.num_experts), pr[0], pr[1])])

    se = getattr(mlp, "shared_expert", None)
    if se is not None:
        se_inter = int(config.shared_expert_intermediate_size)
        pg = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.mlp.shared_expert.gate_proj",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        pu = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.mlp.shared_expert.up_proj",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        if hasattr(se, "gate_up_proj"):
            gu_slices = []
            if pg is not None:
                gu_slices.append((0, se_inter, pg[0], pg[1]))
            if pu is not None:
                gu_slices.append((se_inter, 2 * se_inter, pu[0], pu[1]))
            if gu_slices:
                se._gateup_fused_ok = False
                se._enable_silu_fp4_quant_fusion = False
                _wrap(se, "gate_up_proj", gu_slices)
        else:
            if pg is not None and hasattr(se, "gate_proj"):
                _wrap(se, "gate_proj", [(0, se_inter, pg[0], pg[1])])
            if pu is not None and hasattr(se, "up_proj"):
                _wrap(se, "up_proj", [(0, se_inter, pu[0], pu[1])])

        pd = _to_dev(
            fold_lora_pair(
                tensors,
                f"{key_prefix}.mlp.shared_expert.down_proj",
                lora_alpha=lora_alpha,
                p_idx=p_idx,
                rem_idx=rem_idx,
                per_pass=per_pass,
                dtype=dtype,
                max_slot=max_slot,
            )
        )
        if pd is not None and hasattr(se, "down_proj"):
            se._enable_silu_fp4_quant_fusion = False
            _wrap(se, "down_proj", [(0, hidden, pd[0], pd[1])])

    return n_attached


# ---------------------------------------------------------------------------
# Runtime Container & Forward Execution
# ---------------------------------------------------------------------------


class LoopedQwen4Runtime(nn.Module):
    """Holds all recurrent-pass shells, pre-folded gates/mixers, and LoopCD buffers."""

    def __init__(
        self,
        qwen4_model: nn.Module,
        cfg: LoopedQwen4Config,
        *,
        tensors: Optional[Dict[str, torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_passes = int(cfg.num_passes)
        config = qwen4_model.config
        num_phys = len(qwen4_model.layers)
        cs, ce = cfg.core_start, cfg.core_end
        if not (0 < cs < ce <= num_phys):
            raise ValueError(
                f"Looped core [{cs}, {ce}) out of bounds for {num_phys} physical layers"
            )
        ple_ids = list(getattr(config, "ple_layer_ids", None) or [])
        for pid in ple_ids:
            if (int(pid) - 1) >= cs:
                raise ValueError(
                    f"PLE layer {pid} (0-indexed {int(pid)-1}) must precede core_start={cs}"
                )

        hidden = int(config.hidden_size)
        hc_count = int(getattr(config, "hc_count", 4))
        hc_hidden = hidden * hc_count
        eps = float(getattr(config, "rms_norm_eps", 1e-6))

        # Infer target device & activation dtype from embed_tokens / mixer (never CPU-pinned PLE!)
        embed_mod = getattr(qwen4_model, "embed_tokens", None)
        embed_w = getattr(embed_mod, "weight", None)
        if isinstance(embed_w, torch.Tensor):
            dev = embed_w.device
            dtype = embed_w.dtype if embed_w.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        else:
            ref_param = next((p for p in qwen4_model.parameters() if p.device.type != "cpu"), None)
            if ref_param is None:
                ref_param = next(qwen4_model.parameters(), None)
            dev = ref_param.device if ref_param is not None else torch.device("cpu")
            dtype = (
                ref_param.dtype
                if (ref_param is not None and ref_param.dtype in (torch.bfloat16, torch.float16, torch.float32))
                else torch.bfloat16
            )

        _, core_pass_ids, coda_cache_ids, self.total_cache_layers = compute_execution_order_cache_ids(
            num_phys, cs, ce, self.num_passes
        )

        # 1. Re-bind cache-only layer IDs on coda physical layers (strict execution order!)
        for offset, cache_lid in enumerate(coda_cache_ids):
            _set_layer_cache_id(qwen4_model.layers[ce + offset], cache_lid)

        # Isolate LoRA-domain layers (`core[cs..ce-1]` & `coda[ce..ce+n_coda-1]`) from
        # hb-v4-step-sub5ms SM120 decode bypasses while keeping Prelude `0..cs-1` and
        # Coda tail `ce+n_coda..end` on full sub5ms acceleration (except SM120 2-launch
        # shared-expert CUDA kernel, which is unstable on 64L bs=1 trajectories and is
        # fully overlapped behind alt_stream routed MoE).
        for phys_lid in range(num_phys):
            mlp = getattr(qwen4_model.layers[phys_lid], "mlp", None)
            if mlp is not None:
                mlp._loop_disable_sm120_shared_expert = True
                mlp._sm120_se_ok_cached = None
                mlp._sm120_se_lowbit_built = True
                mlp._sm120_se_lowbit_pack = None
        n_coda_disable = min(cfg.coda_lora_layers, num_phys - ce)
        for phys_lid in range(cs, ce + n_coda_disable):
            _mark_layer_disable_sub5ms(qwen4_model.layers[phys_lid])

        core_defer_flags = [
            bool(getattr(qwen4_model.layers[i], "_hc_defer_to_next_layer", False))
            for i in range(cs, ce)
        ]

        # Ensure anchor (after prelude) and m0 (after pass-0 core) materialize real tensors
        qwen4_model.layers[cs - 1]._hc_defer_to_next_layer = False
        qwen4_model.layers[ce - 1]._hc_defer_to_next_layer = False

        # 2. Build zero-duplication extra-pass shells + workspace entries + mixers
        self.loop_pass_layers = nn.ModuleList()
        self.workspace_entries = nn.ModuleList()
        self.cross_pass_mixers = nn.ModuleList()
        self.residual_gates = nn.ModuleList()

        for p in range(1, self.num_passes):
            pass_shells = nn.ModuleList()
            pass_mixers = nn.ModuleList()
            can_defer_exit = (
                (p == self.num_passes - 1)
                and (cfg.loop_cd_omega == 0.0)
                and (cfg.mode != "residual_refine")
                and not (cfg.riccati_rho_guard > 0.0 and p >= 3)
            )
            for i in range(ce - cs):
                phys_lid = cs + i
                cache_lid = core_pass_ids[p][i]
                defer = (
                    (not cfg.fp32_mixer)
                    and core_defer_flags[i]
                    and (i < (ce - cs - 1) or can_defer_exit)
                )
                shell = _build_loop_pass_layer_shell(
                    qwen4_model.layers[phys_lid],
                    cache_lid,
                    defer_combine=defer,
                )
                _mark_layer_disable_sub5ms(shell)
                pass_shells.append(shell)
                pass_mixers.append(
                    HCPreFoldedCrossPassMixer(hidden, hc_count, cfg.mixer_rank, eps=eps).to(dev)
                )
            self.loop_pass_layers.append(pass_shells)
            self.cross_pass_mixers.append(pass_mixers)
            if cfg.mode == "gated_workspace":
                self.workspace_entries.append(
                    HCPreFoldedWorkspaceEntry(hidden, hc_count, cfg.entry_rank, eps=eps).to(dev)
                )
            elif cfg.mode == "residual_refine":
                self.residual_gates.append(ResidualGate(hc_hidden).to(dev))

        self.register_buffer(
            "cd_omega_buf",
            torch.tensor([float(cfg.loop_cd_omega)], dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "cd_thinking_buf",
            torch.tensor([1.0 if cfg.loop_cd_thinking else 0.0], dtype=torch.float32, device=dev),
            persistent=False,
        )

        # 3. Load checkpoint tensors (or stay zero-init if ckpt is empty / "none")
        total_loras = 0
        if tensors is None and cfg.ckpt_path and cfg.ckpt_path.lower() != "none":
            ckpt_p = Path(cfg.ckpt_path)
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"SGLANG_LOOPED_CKPT not found: {ckpt_p}")
            import safetensors.torch as st_torch

            tensors = st_torch.load_file(str(ckpt_p), device="cpu")

        if tensors is not None:
            max_slot = cfg.max_slot
            rg_indices = sorted(
                int(k.split(".", 1)[1])
                for k in tensors
                if k.startswith("residual_gates.") and k.split(".", 1)[1].isdigit()
            )
            n_rg_slots = (max(rg_indices) + 1) if rg_indices else 0

            for p in range(1, self.num_passes):
                p_idx = p - 1
                rem_idx = self.num_passes - 1 - p
                if cfg.mode == "gated_workspace":
                    self.workspace_entries[p - 1].load_from_ckpt(
                        tensors,
                        p_idx=p_idx,
                        rem_idx=rem_idx,
                        per_pass=cfg.per_pass_conditioning,
                        max_slot=max_slot,
                        device=dev,
                    )
                elif cfg.mode == "residual_refine" and n_rg_slots > 0:
                    rg_slot = _clamp_slot(p_idx, n_rg_slots, max_slot)
                    rk = f"residual_gates.{rg_slot}"
                    if rk in tensors:
                        self.residual_gates[p - 1].gate.copy_(tensors[rk].float().to(dev))

                for i in range(ce - cs):
                    self.cross_pass_mixers[p - 1][i].load_from_ckpt(
                        tensors,
                        step_idx=i,
                        p_idx=p_idx,
                        rem_idx=rem_idx,
                        per_pass=cfg.per_pass_conditioning,
                        max_slot=max_slot,
                        device=dev,
                    )
                    total_loras += _attach_sglang_qwen4_layer_loras(
                        self.loop_pass_layers[p - 1][i],
                        tensors,
                        key_prefix=f"core_steps.{i}.layer",
                        lora_alpha=cfg.lora_alpha,
                        p_idx=p_idx,
                        rem_idx=rem_idx,
                        per_pass=cfg.per_pass_conditioning,
                        fp32_eval=cfg.fp32_lora_eval,
                        dtype=dtype,
                        device=dev,
                        config=config,
                        max_slot=max_slot,
                    )

            n_coda = min(cfg.coda_lora_layers, num_phys - ce)
            for j in range(n_coda):
                total_loras += _attach_sglang_qwen4_layer_loras(
                    qwen4_model.layers[ce + j],
                    tensors,
                    key_prefix=f"coda.{j}",
                    lora_alpha=cfg.lora_alpha,
                    p_idx=None,
                    rem_idx=None,
                    per_pass=False,
                    fp32_eval=cfg.fp32_lora_eval,
                    dtype=dtype,
                    device=dev,
                    config=config,
                    max_slot=max_slot,
                )

        self._hc_count = hc_count
        self._eps = eps
        self._mixer_dtype = dtype
        self._use_fast_mixer = not cfg.fp32_mixer
        self._mixer_rank = (
            self.cross_pass_mixers[0][0].eff_rank if len(self.cross_pass_mixers) > 0 else 0
        )
        if self._use_fast_mixer:
            for p in range(1, self.num_passes):
                if cfg.mode == "gated_workspace":
                    self.workspace_entries[p - 1].prepare_fast_buffers(dtype, drop_fp32=True)
                aw_chunks = [
                    m.prepare_fast_buffers(dtype, drop_fp32=True)
                    for m in self.cross_pass_mixers[p - 1]
                ]
                self.register_buffer(
                    f"pass_mix_aw_nk_{p - 1}",
                    torch.cat(aw_chunks, dim=0).contiguous(),
                    persistent=False,
                )

        self.total_loras_attached = total_loras
        logger.info(
            "Initialized LoopedQwen4Runtime: T=%d core=[%d,%d) total_cache_layers=%d "
            "mode=%s fast_mixer=%s loras=%d cd_omega=%.3f ckpt=%s",
            self.num_passes,
            cs,
            ce,
            self.total_cache_layers,
            cfg.mode,
            self._use_fast_mixer,
            total_loras,
            float(self.cd_omega_buf.item()),
            cfg.ckpt_path or "zero-init",
        )

    def run_forward(
        self,
        model: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        inputs_embeds: Optional[torch.Tensor] = None,
    ):
        """Execute recurrent-depth forward on `Qwen4ExpModel`."""
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )
        from sglang.srt.model_executor.forward_context import forward_batch_context
        from sglang.srt.models.qwen4_exp import (
            _PendingHCCombine,
            _commit_ple_batch,
            _prepare_ple_batch,
        )

        cs, ce = self.cfg.core_start, self.cfg.core_end
        T = self.num_passes
        mode = self.cfg.mode
        rec = get_global_expert_distribution_recorder()

        def _materialize(h):
            return h.materialize() if isinstance(h, _PendingHCCombine) else h

        with forward_batch_context(forward_batch):
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = model.embed_tokens(input_ids)

            ple_side = model._rnd_ple_side_for(input_ids, forward_batch)
            if ple_side is not None:
                ple_batch = ple_side.rnd_start_side(
                    input_ids,
                    forward_batch,
                    ngram_size=model.ple_ngram_size,
                    ngram_eos_token_id=model.ple_ngram_eos_token_id,
                )
            else:
                ple_batch = (
                    _prepare_ple_batch(
                        input_ids,
                        forward_batch,
                        ngram_size=model.ple_ngram_size,
                        ngram_eos_token_id=model.ple_ngram_eos_token_id,
                    )
                    if model.has_ple
                    else None
                )

            residual = None
            # 1. Prelude: physical layers 0..cs-1 (includes PLE @ layer 1)
            for i in range(model.start_layer, cs):
                layer = model.layers[i]
                if i + 1 < cs:
                    next_ple = getattr(model.layers[i + 1], "ple", None)
                    if next_ple is not None and next_ple is not ple_side:
                        next_ple.start_prefetch(ple_batch, forward_batch)
                with rec.with_current_layer(i):
                    hidden_states, residual = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        residual=residual,
                        forward_batch=forward_batch,
                        ple_batch=ple_batch,
                        captured_last_layer_outputs=None,
                    )
            anchor = _materialize(hidden_states)

            # 2. Core pass 0: physical layers cs..ce-1 (cache IDs cs..ce-1, stock weights)
            # CRITICAL: SGLANG_HC_PREFILL_FUSED runs _hc_combine_apply_norm_prefill(..., inplace_r=True)
            # on eager prefill (M >= HC_PREFILL_MIN_M), which would otherwise overwrite `anchor`
            # 31 times in-place before Pass 1 reads it! Clone outside CUDA graph capture (0 us on decode).
            _in_capture = anchor.is_cuda and torch.cuda.is_current_stream_capturing()
            hidden_states = anchor.clone() if (T > 1 and not _in_capture) else anchor
            residual = None
            for i in range(cs, ce):
                layer = model.layers[i]
                with rec.with_current_layer(i):
                    hidden_states, residual = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        residual=residual,
                        forward_batch=forward_batch,
                        ple_batch=None,
                        captured_last_layer_outputs=None,
                    )
            m0 = _materialize(hidden_states)
            m_prev = m0
            m_penult = m0
            prev_m_before = m0

            # 3. Core passes p = 1..T-1 (cache IDs 16+p*16 .. 31+p*16, pass-specific LoRAs & mixers)
            use_fast_mixer = self._use_fast_mixer
            anchor_unit = None
            anchor_rms = None
            if use_fast_mixer and mode == "gated_workspace" and T > 1:
                anchor_unit, anchor_rms = grouped_rms_unit(
                    anchor,
                    self._hc_count,
                    self._eps,
                    out_dtype=self._mixer_dtype,
                    return_rms=True,
                )

            for p in range(1, T):
                m_penult = m_prev
                prev_delta = (m_prev - prev_m_before) if p >= 2 else None
                prev_m_before = m_prev

                pass_layers = self.loop_pass_layers[p - 1]
                pass_mixers = self.cross_pass_mixers[p - 1]

                if use_fast_mixer:
                    m_prev_unit = grouped_rms_unit(
                        m_prev,
                        self._hc_count,
                        self._eps,
                        out_dtype=self._mixer_dtype,
                        return_rms=False,
                    )
                    # Batched A-projection across all 16 core mixers in ONE GEMV/GEMM!
                    m_u2d = m_prev_unit.reshape(-1, m_prev_unit.shape[-1])
                    h_all = _fast_bf16_linear(m_u2d, getattr(self, f"pass_mix_aw_nk_{p - 1}"))
                    r = self._mixer_rank
                    for i in range(ce - cs):
                        h_i = h_all[:, i * r : (i + 1) * r]
                        if i == 0:
                            if mode == "gated_workspace":
                                x = self.workspace_entries[p - 1].forward_fast_with_mixer(
                                    anchor,
                                    anchor_unit,
                                    anchor_rms,
                                    m_prev_unit,
                                    pass_mixers[0],
                                    h_i,
                                )
                            else:
                                x = pass_mixers[0].apply_with_h(
                                    anchor if mode == "anchor_reset" else m_prev, h_i
                                )
                        else:
                            x = pass_mixers[i].apply_with_h(x, h_i)
                        with rec.with_current_layer(cs + i):
                            x, _ = pass_layers[i](
                                positions=positions,
                                hidden_states=x,
                                residual=None,
                                forward_batch=forward_batch,
                                ple_batch=None,
                                captured_last_layer_outputs=None,
                            )
                    if (
                        p < T - 1
                        or self.cfg.loop_cd_omega != 0.0
                        or mode == "residual_refine"
                        or (self.cfg.riccati_rho_guard > 0.0 and p >= 3)
                    ):
                        x = _materialize(x)
                else:
                    if mode == "gated_workspace":
                        x = self.workspace_entries[p - 1](anchor, m_prev)
                    elif mode == "anchor_reset":
                        x = anchor
                    else:
                        x = m_prev

                    for i in range(ce - cs):
                        x = pass_mixers[i](x, m_prev)
                        with rec.with_current_layer(cs + i):
                            x, _ = pass_layers[i](
                                positions=positions,
                                hidden_states=x,
                                residual=None,
                                forward_batch=forward_batch,
                                ple_batch=None,
                                captured_last_layer_outputs=None,
                            )
                        x = _materialize(x)

                if mode == "residual_refine":
                    g = self.residual_gates[p - 1].gate
                    xf = m_prev.float()
                    x = (xf + g * (x.float() - xf)).to(x.dtype)

                if self.cfg.riccati_rho_guard > 0.0 and p >= 3 and prev_delta is not None:
                    x = riccati_damp_step(
                        m_prev, x, prev_delta, rho_guard=self.cfg.riccati_rho_guard
                    )
                m_prev = x

            # 4. Global ratio-preserving LoopCD-Hidden across all 4 HC streams
            if self.cfg.loop_cd_omega != 0.0:
                m_ref = m0 if self.cfg.loop_cd_ref == "first" else m_penult
                omega_eff = self.cd_omega_buf * self.cd_thinking_buf
                m_prev = apply_loopcd_hidden(
                    m_prev,
                    m_ref,
                    omega_buf=omega_eff,
                    rms_match_enabled=self.cfg.loop_cd_rms_match,
                    outlier_rms_thresh=self.cfg.loop_cd_outlier_thresh,
                )

            # 5. Coda: physical layers ce..end_layer-1 (cache IDs 16+T*16 .. 31+T*16)
            hidden_states = m_prev
            residual = None
            aux_hidden_states = []
            for i in range(ce, model.end_layer):
                layer = model.layers[i]
                with rec.with_current_layer(i):
                    hidden_states, residual = layer(
                        positions=positions,
                        hidden_states=hidden_states,
                        residual=residual,
                        forward_batch=forward_batch,
                        ple_batch=None,
                        captured_last_layer_outputs=(
                            aux_hidden_states
                            if getattr(layer, "_is_layer_to_capture", False)
                            else None
                        ),
                    )
            if ple_side is not None and ple_side._rnd_side_state is not None:
                raise RuntimeError("R3-PLE side stream was forked but never joined")
            _commit_ple_batch(ple_batch, forward_batch)

            from sglang.srt.layers.hyperconnection import GatedResidual
            from sglang.srt.models.qwen4_exp import _HB_1K_DRAFT_MISC_FUSED

            if (
                _HB_1K_DRAFT_MISC_FUSED
                and isinstance(hidden_states, _PendingHCCombine)
                and isinstance(model.hyper_connection_mixer, GatedResidual)
            ):
                hidden_states, hc_hidden_states = (
                    hidden_states.hc.combine_then_final_mix(
                        hidden_states.block_output,
                        hidden_states.residuals,
                        model.hyper_connection_mixer,
                        hidden_states.shared_output,
                        hidden_states.shared_gate,
                    )
                )
            else:
                hidden_states = _materialize(hidden_states)
                hc_hidden_states = hidden_states
                hidden_states, _ = model.hyper_connection_mixer.mix(hidden_states)
            from sglang.srt.speculative.asc_think import get_asc_think_manager

            asc_mgr = get_asc_think_manager()
            if asc_mgr is not None and not forward_batch.forward_mode.is_idle():
                asc_mgr.maybe_steer_or_calib(
                    "final", hidden_states, forward_batch
                )
            if not forward_batch.forward_mode.is_idle():
                return hidden_states, hc_hidden_states
            if len(aux_hidden_states) == 0:
                return hidden_states
            return hidden_states, aux_hidden_states


def attach_looped_adapters_to_qwen4_model(
    qwen4_model: Any,
    cfg: Optional[LoopedQwen4Config] = None,
    *,
    tensors: Optional[Dict[str, torch.Tensor]] = None,
) -> Optional[LoopedQwen4Runtime]:
    """Attach `LoopedQwen4Runtime` to a `Qwen4ExpModel` when `SGLANG_LOOPED_NUM_PASSES > 1`."""
    loop_cfg = cfg if cfg is not None else resolve_looped_qwen4_config()
    if not loop_cfg.enabled:
        qwen4_model._loop_runtime = None
        return None
    if len(qwen4_model.layers) < loop_cfg.core_end:
        # e.g. 1-layer MTP draft model
        qwen4_model._loop_runtime = None
        return None
    from sglang.srt.distributed.parallel_state import get_pp_group, get_tp_group

    if get_tp_group().world_size != 1 or get_pp_group().world_size != 1:
        raise ValueError("Looped Qwen4-Exp currently requires tp_size == 1 and pp_size == 1")

    runtime = LoopedQwen4Runtime(qwen4_model, loop_cfg, tensors=tensors)
    qwen4_model._loop_runtime = runtime
    return runtime
