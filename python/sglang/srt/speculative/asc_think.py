# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""ASC-Think: Activation Steering for Chain-of-Thought Compression (arXiv:2507.04742).

Forward-only (~5 min calibration) residual steering strictly scoped to `<think>`:
  - Injects 5 KB/layer BF16 steering vectors (`[2560]`) ONLY at Hyper-Connection-
    combined `[N, 2560]` points (QSA layers e.g. 27/31/35 post-`_prepare_qwen4_exp_attn`
    and/or final post-`hyper_connection_mixer.mix`).
  - Strictly gated by GPU `in_think` state + mid-block `input_ids` scan:
    non-thinking prompts (`enable_thinking=False`) and post-`</think>` answer
    tokens receive ZERO writes (`diff == 0.0`, 100% bit-identical).
  - 100% CUDA-graph compatible (fixed-address GPU buffers `pool_in_think`,
    `pool_asc_alpha`, and per-layer `[2560]` BF16 vectors; ~5-6 us/step).
  - Default OFF (`SGLANG_ASC_THINK_VEC=""` and `SGLANG_ASC_THINK_CALIB_OUT=""`).
"""
from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch

from sglang.srt.speculative.think_guard import (
    open_thinking_state_from_ids,
    resolve_thinking_token_ids,
)

logger = logging.getLogger(__name__)

LayerKey = Union[int, str]
DEFAULT_CALIB_LAYERS: Tuple[LayerKey, ...] = (27, 31, 35, "final")


def asc_think_vec_path(environ: Optional[Dict[str, str]] = None) -> str:
    env = os.environ if environ is None else environ
    return env.get("SGLANG_ASC_THINK_VEC", "").strip()


def asc_think_calib_out_path(environ: Optional[Dict[str, str]] = None) -> str:
    env = os.environ if environ is None else environ
    return env.get("SGLANG_ASC_THINK_CALIB_OUT", "").strip()


def asc_think_env_active(environ: Optional[Dict[str, str]] = None) -> bool:
    return bool(asc_think_vec_path(environ) or asc_think_calib_out_path(environ))


def _parse_layer_spec(spec: str) -> Optional[Tuple[LayerKey, ...]]:
    s = (spec or "").strip()
    if not s or s.lower() == "all":
        return None
    out: List[LayerKey] = []
    for part in s.split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p == "final":
            out.append("final")
        else:
            out.append(int(p))
    return tuple(out) if out else None


# ---------------------------------------------------------------------------
# Pure-PyTorch / CPU Reference & KL Trust-Region Calibration Helpers
# ---------------------------------------------------------------------------

def build_think_token_mask_1d(
    token_ids: Sequence[int],
    think_start_id: int = 248068,
    think_end_id: int = 248069,
    initial_in_think: bool = False,
) -> List[bool]:
    """Mark tokens strictly INSIDE `<think> ... </think>` (excluding delimiter tokens)."""
    in_think = bool(initial_in_think)
    mask: List[bool] = []
    for raw_t in token_ids:
        t = int(raw_t)
        if t == think_start_id:
            in_think = True
            mask.append(False)
        elif t == think_end_id:
            in_think = False
            mask.append(False)
        else:
            mask.append(in_think)
    return mask


def compute_asc_steering_vector(
    concise_states: torch.Tensor,
    verbose_states: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute ASC steering vector v = mean(h_concise) - mean(h_verbose) in BF16 (5 KB for H=2560)."""
    if concise_states.numel() == 0 or verbose_states.numel() == 0:
        raise ValueError("Both concise_states and verbose_states must be non-empty.")
    c64 = concise_states.detach().to(dtype=torch.float64)
    v64 = verbose_states.detach().to(dtype=torch.float64)
    mu_c = c64.mean(dim=0)
    mu_v = v64.mean(dim=0)
    diff = mu_c - mu_v
    raw_norm = float(diff.norm().item())
    rms_h = float(
        torch.sqrt(
            0.5 * (c64.pow(2).mean() + v64.pow(2).mean())
        ).item()
    )
    vec = diff.to(dtype=dtype).contiguous()
    meta = {
        "raw_norm": raw_norm,
        "rms_h": rms_h,
        "n_concise": int(c64.shape[0]),
        "n_verbose": int(v64.shape[0]),
        "nbytes": int(vec.numel() * vec.element_size()),
    }
    return vec, meta


def compute_kl_trust_region_alpha(
    base_logits: torch.Tensor,
    steered_logits_by_alpha: Dict[float, torch.Tensor],
    eps_kl: float = 0.05,
) -> Tuple[float, Dict[float, float]]:
    """Select the largest alpha whose mean forward KL(p_steered || p_base) <= eps_kl (arXiv:2507.04742)."""
    log_p_base = torch.log_softmax(base_logits.float(), dim=-1)
    kl_by_alpha: Dict[float, float] = {}
    best_alpha = 0.0
    for alpha in sorted(steered_logits_by_alpha.keys()):
        log_p_st = torch.log_softmax(steered_logits_by_alpha[alpha].float(), dim=-1)
        p_st = torch.exp(log_p_st)
        kl = (p_st * (log_p_st - log_p_base)).sum(dim=-1).mean().item()
        kl_by_alpha[float(alpha)] = float(max(0.0, kl))
        if kl <= eps_kl and float(alpha) >= best_alpha:
            best_alpha = float(alpha)
    return best_alpha, kl_by_alpha


def apply_asc_steering_cpu(
    hidden_states: torch.Tensor,
    vec: torch.Tensor,
    input_ids: torch.Tensor,
    req_pool_indices: torch.Tensor,
    pool_in_think: torch.Tensor,
    pool_asc_alpha: torch.Tensor,
    *,
    think_start_id: int = 248068,
    think_end_id: int = 248069,
) -> torch.Tensor:
    """Exact CPU reference for `<think>`-masked residual steering (in-place)."""
    N, H = hidden_states.shape
    bs = int(req_pool_indices.shape[0])
    if bs <= 0 or N <= 0 or N % bs != 0:
        return hidden_states
    W = N // bs
    pool_size = int(pool_in_think.shape[0])
    v_f32 = vec.float()

    for b in range(bs):
        pidx = int(req_pool_indices[b].item())
        if pidx < 0 or pidx >= pool_size:
            continue
        alpha = float(pool_asc_alpha[pidx].item())
        if alpha == 0.0:
            continue
        row_in_think = int(pool_in_think[pidx].item()) != 0
        for j in range(W):
            if j > 0:
                tok = int(input_ids[b * W + j].item())
                if tok == think_start_id:
                    row_in_think = True
                elif tok == think_end_id:
                    row_in_think = False
            if row_in_think:
                row = b * W + j
                hidden_states[row] = (hidden_states[row].float() + alpha * v_f32).to(
                    hidden_states.dtype
                )
    return hidden_states


# ---------------------------------------------------------------------------
# CUDA-Graph-Safe Triton Injection Kernel (<3 us/layer, 5 KB L2-resident)
# ---------------------------------------------------------------------------

_ASC_KERNEL_BUILT = False
_asc_think_inject_kernel = None


def _ensure_asc_kernel() -> None:
    global _ASC_KERNEL_BUILT, _asc_think_inject_kernel
    if _ASC_KERNEL_BUILT:
        return

    import triton
    import triton.language as tl

    @triton.jit
    def _asc_inject_impl(
        HiddenPtr,
        h_row_stride,
        VecPtr,
        InputIds,
        ReqPoolIndices,
        PoolInThink,
        PoolAscAlpha,
        W: tl.int32,
        pool_size: tl.int32,
        think_start_id: tl.int32,
        think_end_id: tl.int32,
        H: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        r = tl.program_id(0)
        b = r // W
        j = r % W
        pidx = tl.load(ReqPoolIndices + b).to(tl.int64)
        if (pidx < 0) | (pidx >= pool_size):
            return
        alpha = tl.load(PoolAscAlpha + pidx)
        if alpha == 0.0:
            return
        row_in_think = tl.load(PoolInThink + pidx)
        base_id = b.to(tl.int64) * W
        for step in range(1, 32):
            if step <= j:
                tok = tl.load(InputIds + base_id + step).to(tl.int32)
                if tok == think_start_id:
                    row_in_think = 1
                elif tok == think_end_id:
                    row_in_think = 0
        if row_in_think == 0:
            return

        row_ptr = HiddenPtr + r.to(tl.int64) * h_row_stride
        offs_base = tl.arange(0, BLOCK_H)
        for off in range(0, H, BLOCK_H):
            offs = off + offs_base
            mask = offs < H
            h = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            v = tl.load(VecPtr + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(
                row_ptr + offs,
                (h + alpha * v).to(HiddenPtr.dtype.element_ty),
                mask=mask,
            )

    _asc_think_inject_kernel = _asc_inject_impl
    _ASC_KERNEL_BUILT = True


# ---------------------------------------------------------------------------
# Runtime Manager (Shared Singleton Between Qwen4ExpModel & EagleWorkerV2)
# ---------------------------------------------------------------------------

class ASCThinkManager:
    """Manages `<think>`-masked residual steering & forward-only calibration."""

    def __init__(
        self,
        *,
        device: Any,
        req_pool_size: int,
        hidden_size: int = 2560,
        think_start_id: int = 248068,
        think_end_id: int = 248069,
        vec_path: str = "",
        default_alpha: Optional[float] = None,
        layer_filter: Optional[Sequence[LayerKey]] = None,
        calib_out_path: str = "",
        pool_in_think: Optional[torch.Tensor] = None,
    ) -> None:
        self.device = device
        self.req_pool_size = int(req_pool_size)
        self.hidden_size = int(hidden_size)
        self.think_start_id = int(think_start_id)
        self.think_end_id = int(think_end_id)
        self.vec_path = vec_path
        self.calib_out_path = calib_out_path

        # Fixed-address GPU state shared with CUDA graphs
        if pool_in_think is not None:
            self.pool_in_think = pool_in_think
        else:
            self.pool_in_think = torch.zeros(
                (self.req_pool_size,), dtype=torch.int32, device=device
            )
        self.pool_asc_alpha = torch.zeros(
            (self.req_pool_size,), dtype=torch.float32, device=device
        )

        self.vectors: Dict[LayerKey, torch.Tensor] = {}
        self.default_alpha: float = 0.0
        self.layer_filter = set(layer_filter) if layer_filter is not None else None

        if vec_path:
            self.load_vectors(vec_path, alpha_override=default_alpha)
        elif default_alpha is not None:
            self.default_alpha = float(default_alpha)

        # Forward-only calibration accumulators (only populated when calib_out_path != "")
        self.calib_layers = set(layer_filter) if layer_filter is not None else set(DEFAULT_CALIB_LAYERS)
        self._calib_sum: Dict[Tuple[str, LayerKey], torch.Tensor] = {}
        self._calib_cnt: Dict[Tuple[str, LayerKey], int] = {}
        self._calib_sq: Dict[LayerKey, float] = {}
        self._calib_total_toks: Dict[LayerKey, int] = {}
        self._active_calib_masks: Optional[Dict[str, torch.Tensor]] = None

        if self.vectors and str(device).startswith("cuda"):
            _ensure_asc_kernel()
            # Pre-warm Triton kernel outside CUDA graph capture for int32/int64 index dtypes
            _any_vec = next(iter(self.vectors.values()))
            _dummy_h = torch.zeros((1, self.hidden_size), dtype=torch.bfloat16, device=device)
            for _id_dt in (torch.int32, torch.int64):
                _dummy_ids = torch.zeros((1,), dtype=_id_dt, device=device)
                for _p_dt in (torch.int32, torch.int64):
                    _dummy_p = torch.zeros((1,), dtype=_p_dt, device=device)
                    _asc_think_inject_kernel[(1,)](
                        _dummy_h,
                        _dummy_h.stride(0),
                        _any_vec,
                        _dummy_ids,
                        _dummy_p,
                        self.pool_in_think,
                        self.pool_asc_alpha,
                        1,
                        self.req_pool_size,
                        self.think_start_id,
                        self.think_end_id,
                        H=self.hidden_size,
                        BLOCK_H=512,
                        num_warps=4,
                    )

        logger.info(
            "[hb-v5-asc-think] ASCThinkManager ready: vec_path=%r layers=%s default_alpha=%.3f calib_out=%r",
            self.vec_path,
            sorted(self.vectors.keys(), key=lambda k: (isinstance(k, str), k)),
            self.default_alpha,
            self.calib_out_path,
        )

    @property
    def injection_enabled(self) -> bool:
        return bool(self.vectors)

    @property
    def calib_enabled(self) -> bool:
        return bool(self.calib_out_path)

    def bind_pool_in_think(self, pool_in_think: torch.Tensor) -> None:
        self.pool_in_think = pool_in_think

    def load_vectors(
        self,
        path: str,
        *,
        alpha_override: Optional[float] = None,
    ) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        layers_dict = payload.get("layers", payload)
        if "think_start_id" in payload:
            self.think_start_id = int(payload["think_start_id"])
        if "think_end_id" in payload:
            self.think_end_id = int(payload["think_end_id"])
        self.default_alpha = (
            float(alpha_override)
            if alpha_override is not None
            else float(payload.get("default_alpha", 0.5))
        )
        self.vectors.clear()
        for raw_k, t in layers_dict.items():
            k: LayerKey = raw_k if raw_k == "final" else int(raw_k)
            if self.layer_filter is not None and k not in self.layer_filter:
                continue
            vec = t.detach().to(device=self.device, dtype=torch.bfloat16).contiguous()
            if vec.ndim != 1 or vec.shape[0] != self.hidden_size:
                raise ValueError(
                    f"ASC-Think vector for layer {k} has shape {tuple(vec.shape)}, expected ({self.hidden_size},)"
                )
            self.vectors[k] = vec

    def seed_prefill_requests(self, batch: Any) -> None:
        """Set per-request `pool_asc_alpha` on prefill (supports per-request alpha sweep!)."""
        if not self.injection_enabled or batch.forward_mode.is_idle():
            return
        for req in batch.reqs:
            pidx = getattr(req, "req_pool_idx", None)
            if pidx is None or not (0 <= pidx < self.req_pool_size):
                continue
            alpha = self.default_alpha
            sp = getattr(req, "sampling_params", None)
            cp = getattr(sp, "custom_params", None) if sp is not None else None
            if isinstance(cp, dict) and "asc_think" in cp:
                val = cp["asc_think"]
                if val is False:
                    alpha = 0.0
                elif val is True:
                    alpha = self.default_alpha
                elif isinstance(val, (int, float)):
                    alpha = float(val)
                elif isinstance(val, dict):
                    if not val.get("enabled", True):
                        alpha = 0.0
                    elif "alpha" in val:
                        alpha = float(val["alpha"])
            self.pool_asc_alpha[pidx : pidx + 1].fill_(alpha)

    def clear_finished_requests(self, reqs: Sequence[object]) -> None:
        if not self.injection_enabled:
            return
        for req in reqs:
            if req.finished() or req.is_retracted:
                pidx = getattr(req, "req_pool_idx", None)
                if pidx is not None and 0 <= pidx < self.req_pool_size:
                    self.pool_asc_alpha[pidx : pidx + 1].fill_(0.0)

    def maybe_steer_or_calib(
        self,
        layer_key: LayerKey,
        hidden_states: torch.Tensor,
        forward_batch: Any,
    ) -> None:
        """Hook called in Qwen4ExpAttentionDecoderLayer & Qwen4ExpModel (in-place)."""
        if forward_batch is None or forward_batch.forward_mode.is_idle():
            return

        # 1. Forward-only calibration capture during EXTEND (never during CUDA graph capture)
        if (
            self._active_calib_masks is not None
            and layer_key in self.calib_layers
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
        ):
            self._record_calib_layer(layer_key, hidden_states)
            return

        # 2. `<think>`-masked residual steering during DECODE / TARGET_VERIFY (CUDA-graph safe)
        vec = self.vectors.get(layer_key)
        if vec is None:
            return
        mode = forward_batch.forward_mode
        if not (mode.is_target_verify() or mode.is_decode()):
            return
        N = int(hidden_states.shape[0])
        bs = int(forward_batch.req_pool_indices.shape[0])
        if bs <= 0 or N <= 0 or N % bs != 0:
            return
        W = N // bs
        if hidden_states.is_cuda:
            _ensure_asc_kernel()
            _asc_think_inject_kernel[(N,)](
                hidden_states,
                hidden_states.stride(0),
                vec,
                forward_batch.input_ids,
                forward_batch.req_pool_indices,
                self.pool_in_think,
                self.pool_asc_alpha,
                W,
                self.req_pool_size,
                self.think_start_id,
                self.think_end_id,
                H=self.hidden_size,
                BLOCK_H=512,
                num_warps=4,
            )
        else:
            apply_asc_steering_cpu(
                hidden_states,
                vec,
                forward_batch.input_ids,
                forward_batch.req_pool_indices,
                self.pool_in_think,
                self.pool_asc_alpha,
                think_start_id=self.think_start_id,
                think_end_id=self.think_end_id,
            )

    def _record_calib_layer(self, layer_key: LayerKey, hidden_states: torch.Tensor) -> None:
        masks = self._active_calib_masks
        if not masks:
            return
        n_rows = int(hidden_states.shape[0])
        for grp, m_gpu in masks.items():
            if m_gpu.shape[0] != n_rows:
                continue
            sel = hidden_states[m_gpu]
            cnt = int(sel.shape[0])
            if cnt == 0:
                continue
            sel64 = sel.detach().to(dtype=torch.float64)
            key = (grp, layer_key)
            if key not in self._calib_sum:
                self._calib_sum[key] = sel64.sum(dim=0).cpu()
                self._calib_cnt[key] = cnt
            else:
                self._calib_sum[key] += sel64.sum(dim=0).cpu()
                self._calib_cnt[key] += cnt
            self._calib_sq[layer_key] = self._calib_sq.get(layer_key, 0.0) + float(
                sel64.pow(2).sum().item()
            )
            self._calib_total_toks[layer_key] = self._calib_total_toks.get(layer_key, 0) + cnt

    @contextlib.contextmanager
    def extend_calib_context(self, batch: Any):
        """Build per-token `<think>` masks for concise/verbose calibration during EXTEND."""
        if not self.calib_enabled or batch.forward_mode.is_idle():
            yield
            return

        reqs = getattr(batch, "reqs", None) or []
        extend_lens = getattr(batch, "extend_lens", None)
        if not reqs or extend_lens is None:
            yield
            return

        should_save = False
        has_any = False
        total_toks = int(sum(extend_lens))
        concise_mask = [False] * total_toks
        verbose_mask = [False] * total_toks

        offset = 0
        for req, elen in zip(reqs, extend_lens):
            sp = getattr(req, "sampling_params", None)
            cp = getattr(sp, "custom_params", None) if sp is not None else None
            grp = cp.get("asc_calib_group") if isinstance(cp, dict) else None
            if isinstance(cp, dict) and cp.get("asc_calib_save"):
                should_save = True
            if grp in ("concise", "verbose") and elen > 0:
                # Reconstruct prefix state prior to this extend slice (radix-cache aware!)
                full_ids = list(req.origin_input_ids) + list(req.output_ids)
                prefix_len = max(0, len(full_ids) - elen)
                init_in_think, _, _ = open_thinking_state_from_ids(
                    full_ids[:prefix_len], self.think_start_id, self.think_end_id
                )
                slice_ids = full_ids[prefix_len : prefix_len + elen]
                tmask = build_think_token_mask_1d(
                    slice_ids,
                    self.think_start_id,
                    self.think_end_id,
                    initial_in_think=init_in_think,
                )
                target = concise_mask if grp == "concise" else verbose_mask
                for k, flag in enumerate(tmask):
                    if flag:
                        target[offset + k] = True
                        has_any = True
            offset += int(elen)

        if has_any:
            self._active_calib_masks = {
                "concise": torch.tensor(concise_mask, dtype=torch.bool, device=self.device),
                "verbose": torch.tensor(verbose_mask, dtype=torch.bool, device=self.device),
            }
        try:
            yield
        finally:
            self._active_calib_masks = None
            if should_save:
                self.save_calibrated_vectors(self.calib_out_path)

    def save_calibrated_vectors(
        self,
        out_path: str,
        *,
        default_alpha: float = 0.5,
    ) -> Dict[str, Any]:
        """Finalize and save BF16 steering vectors (`5 KB/layer`) to disk."""
        layers_out: Dict[LayerKey, torch.Tensor] = {}
        meta_layers: Dict[str, Any] = {}
        for lk in sorted(self.calib_layers, key=lambda k: (isinstance(k, str), k)):
            c_cnt = self._calib_cnt.get(("concise", lk), 0)
            v_cnt = self._calib_cnt.get(("verbose", lk), 0)
            if c_cnt <= 0 or v_cnt <= 0:
                continue
            mu_c = self._calib_sum[("concise", lk)] / float(c_cnt)
            mu_v = self._calib_sum[("verbose", lk)] / float(v_cnt)
            diff = mu_c - mu_v
            vec = diff.to(dtype=torch.bfloat16).contiguous()
            layers_out[lk] = vec
            tot = max(1, self._calib_total_toks.get(lk, 1))
            rms_h = float(
                (self._calib_sq.get(lk, 0.0) / (tot * self.hidden_size)) ** 0.5
            )
            meta_layers[str(lk)] = {
                "n_concise_tokens": c_cnt,
                "n_verbose_tokens": v_cnt,
                "raw_norm": float(diff.norm().item()),
                "rms_h": rms_h,
                "nbytes": int(vec.numel() * vec.element_size()),
            }

        payload = {
            "version": 1,
            "hidden_size": self.hidden_size,
            "think_start_id": self.think_start_id,
            "think_end_id": self.think_end_id,
            "default_alpha": float(default_alpha),
            "layers": layers_out,
            "meta": meta_layers,
        }
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, str(p))
        logger.info(
            "[hb-v5-asc-think] Saved calibrated vectors to %s (layers=%s, meta=%s)",
            out_path,
            list(layers_out.keys()),
            meta_layers,
        )
        return payload


# Global process-local singleton (zero cost when None)
_GLOBAL_ASC_MANAGER: Optional[ASCThinkManager] = None


def get_asc_think_manager() -> Optional[ASCThinkManager]:
    return _GLOBAL_ASC_MANAGER


def set_asc_think_manager(mgr: Optional[ASCThinkManager]) -> None:
    global _GLOBAL_ASC_MANAGER
    _GLOBAL_ASC_MANAGER = mgr


def init_asc_think_manager_from_env(
    *,
    device: Any,
    req_pool_size: int,
    hidden_size: int = 2560,
    tokenizer: Any = None,
    model_config: Any = None,
    pool_in_think: Optional[torch.Tensor] = None,
) -> Optional[ASCThinkManager]:
    """Initialize global ASCThinkManager iff SGLANG_ASC_THINK_VEC or _CALIB_OUT is set."""
    if not asc_think_env_active():
        set_asc_think_manager(None)
        return None
    start_id, end_id, _ = resolve_thinking_token_ids(
        tokenizer=tokenizer, model_config=model_config
    )
    alpha_env = os.environ.get("SGLANG_ASC_THINK_ALPHA", "").strip()
    alpha_override = float(alpha_env) if alpha_env else None
    layer_filter = _parse_layer_spec(os.environ.get("SGLANG_ASC_THINK_LAYERS", ""))
    mgr = ASCThinkManager(
        device=device,
        req_pool_size=req_pool_size,
        hidden_size=hidden_size,
        think_start_id=start_id,
        think_end_id=end_id,
        vec_path=asc_think_vec_path(),
        default_alpha=alpha_override,
        layer_filter=layer_filter,
        calib_out_path=asc_think_calib_out_path(),
        pool_in_think=pool_in_think,
    )
    set_asc_think_manager(mgr)
    return mgr
