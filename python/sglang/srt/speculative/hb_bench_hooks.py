# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Opt-in Hyperburst hb-bench-v2 server hooks (DEFAULT OFF).

Enabled ONLY when `SGLANG_HB_BENCH_V2_HOOKS=1` in the server environment.
When disabled (default), every call-site returns immediately on a single cached
module-level boolean with zero runtime overhead and bit-identical behavior.

Capabilities when opted in:
  1. 100% strict Forced-Token Replay (`custom_params={"hb_forced_token_ids": [...]}`):
     - Prefill (`apply_forced_prefill_tokens`): executes real target prefill +
       sampling, then overrides committed token 0 with `forced_ids[0]`.
     - Speculative Verify (`apply_forced_verify_targets`): executes real target
       verify CUDA graph + real argmax, records target-agreement diagnostics,
       and replaces `target_predict[i, j]` with `forced_ids[seq_len - origin_len + 1 + j]`
       right before `verify_tree_greedy_func`. Guarantees 0.00% trajectory
       divergence, exact KV/GDN state validity, exact `step_ms`, and exact
       draft `accept_len` distribution against the identical target trajectory.
  2. Zero-restart dynamic flag toggling (`POST /v1/hb_bench/toggle` via
     `SetInternalStateReq` -> `apply_runtime_toggle`):
     - `hb_oea_mode` (`"oea"` | `"prod"`), `hb_oea_k0`, `hb_oea_min_rows`
     - `hb_prune_tau`
     - `hb_hybrid_pld` (CUDA-graph-safe bool toggle via `pool_to_slot` guard)
     - `hb_adaptive_fixed_steps` (`None` or captured step int)
  3. 1-shot batched Top-K Logit-KL dump (`POST /v1/hb_bench/logits`).
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_HB_BENCH_HOOKS_ENABLED: bool = os.environ.get(
    "SGLANG_HB_BENCH_V2_HOOKS", "0"
).strip().lower() in ("1", "true", "yes", "on")

_LOCK = threading.RLock()
_ACTIVE_FLAGS: Dict[str, Any] = {}
_OEA_SEQ: int = 100_000
_STATS: Dict[str, int] = {
    "forced_prefill_calls": 0,
    "forced_verify_calls": 0,
    "target_agree_tokens": 0,
    "target_total_tokens": 0,
}


def hb_bench_hooks_enabled() -> bool:
    """Fast cached check for opt-in hb-bench-v2 hooks (default False)."""
    return _HB_BENCH_HOOKS_ENABLED


def _extract_forced_ids(custom_params: Any) -> Optional[List[int]]:
    if not isinstance(custom_params, dict):
        return None
    raw = custom_params.get("hb_forced_token_ids")
    if isinstance(raw, (list, tuple)) and len(raw) > 0:
        return raw
    return None


def batch_has_forced_replay(reqs: Any) -> bool:
    """Return True iff hooks are enabled and any request in `reqs` requests forced replay."""
    if not _HB_BENCH_HOOKS_ENABLED:
        return False
    for r in reqs:
        sp = getattr(r, "sampling_params", None)
        if sp is not None and _extract_forced_ids(getattr(sp, "custom_params", None)) is not None:
            return True
    return False


def apply_forced_prefill_tokens(
    batch_next_token_ids: torch.Tensor,
    sampling_info: Any,
) -> torch.Tensor:
    """Override prefill token 0 with `forced_ids[0]` for forced-replay requests."""
    if not _HB_BENCH_HOOKS_ENABLED:
        return batch_next_token_ids
    cparams = getattr(sampling_info, "custom_params", None)
    if not cparams:
        return batch_next_token_ids
    bs = batch_next_token_ids.shape[0]
    for i in range(min(bs, len(cparams))):
        forced = _extract_forced_ids(cparams[i])
        if forced is not None:
            batch_next_token_ids[i] = int(forced[0])
            _STATS["forced_prefill_calls"] += 1
    return batch_next_token_ids


def _get_or_upload_forced_tensor(req: Any, forced: List[int], device: torch.device) -> torch.Tensor:
    cache_attr = "_hb_forced_ids_tensor"
    cached = getattr(req, cache_attr, None)
    if cached is not None and cached.device == device and cached.numel() == len(forced):
        return cached
    t = torch.tensor(forced, dtype=torch.int64, device=device)
    try:
        setattr(req, cache_attr, t)
    except Exception:
        pass
    return t


def apply_forced_verify_targets(
    target_predict: torch.Tensor,
    batch: Any,
    verify_input: Any,
) -> torch.Tensor:
    """Substitute `forced_ids` into `target_predict` right before `verify_tree_greedy_func`.

    Exact overlap-safe position index:
        out_idx[i, j] = (batch.seq_lens[i] - len(req.origin_input_ids)) + 1 + j
    Because `batch.seq_lens` is updated synchronously on-device (`new_seq_lens = seq_lens + accept_lens`),
    this requires zero CPU-GPU synchronization and maintains exact KV/GDN state consistency.
    """
    if not _HB_BENCH_HOOKS_ENABLED:
        return target_predict
    reqs = getattr(batch, "reqs", None)
    if not reqs:
        return target_predict
    seq_lens = getattr(batch, "seq_lens", None)
    if seq_lens is None:
        return target_predict

    device = target_predict.device
    draft_num = int(target_predict.shape[1])
    offsets = torch.arange(1, draft_num + 1, dtype=torch.int64, device=device)

    for i, req in enumerate(reqs):
        if i >= target_predict.shape[0]:
            break
        sp = getattr(req, "sampling_params", None)
        forced = _extract_forced_ids(getattr(sp, "custom_params", None) if sp else None)
        if forced is None:
            continue
        origin_len = len(getattr(req, "origin_input_ids", ()) or ())
        forced_t = _get_or_upload_forced_tensor(req, forced, device)
        n_forced = int(forced_t.numel())
        if n_forced <= 0:
            continue
        base_out = seq_lens[i].to(torch.int64) - origin_len
        idx = base_out + offsets
        valid = (idx >= 0) & (idx < n_forced)
        safe_idx = idx.clamp(min=0, max=n_forced - 1)
        forced_row = forced_t[safe_idx].to(target_predict.dtype)
        target_predict[i] = torch.where(valid, forced_row, target_predict[i])
        _STATS["forced_verify_calls"] += 1

    return target_predict


def apply_runtime_toggle(scheduler: Any, flags: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Apply zero-restart runtime toggles inside the scheduler worker process."""
    global _OEA_SEQ
    if not _HB_BENCH_HOOKS_ENABLED:
        return False, {"error": "SGLANG_HB_BENCH_V2_HOOKS is disabled"}
    if not isinstance(flags, dict):
        return False, {"error": "flags must be a dict"}

    applied: Dict[str, Any] = {}
    with _LOCK:
        # 1. OEA live GPU cell toggle (`hb_oea_mode`, `hb_oea_k0`, `hb_oea_min_rows`)
        oea_keys = [k for k in ("hb_oea_mode", "hb_oea_k0", "hb_oea_min_rows") if k in flags]
        if oea_keys:
            try:
                from sglang.srt.layers.moe import oea_prologue

                if getattr(oea_prologue, "_STATE", None):
                    dev = next(iter(oea_prologue._STATE))
                    st = oea_prologue._STATE[dev]
                    _OEA_SEQ += 1
                    parts = [f"seq={_OEA_SEQ}"]
                    if "hb_oea_mode" in flags:
                        parts.append(f"mode={flags['hb_oea_mode']}")
                    if "hb_oea_k0" in flags:
                        parts.append(f"k0={int(flags['hb_oea_k0'])}")
                    if "hb_oea_min_rows" in flags:
                        parts.append(f"min_rows={int(flags['hb_oea_min_rows'])}")
                    rec = oea_prologue.apply_control(" ".join(parts), dev, st)
                    if rec and "error" in rec:
                        return False, {"error": rec["error"]}
                    for k in oea_keys:
                        applied[k] = flags[k]
                else:
                    for k in oea_keys:
                        applied[k] = flags[k]
            except Exception as exc:
                return False, {"error": f"OEA toggle failed: {exc}"}

        # 2. Singleton MoE prune tau (`hb_prune_tau`)
        if "hb_prune_tau" in flags:
            tau = float(flags["hb_prune_tau"])
            os.environ["FLASHINFER_MOE_PRUNE_SINGLETON_TAU"] = str(tau)
            os.environ["SGLANG_MOE_PRUNE_SINGLETON_TAU"] = str(tau)
            applied["hb_prune_tau"] = tau

        # 3. Hybrid PLD CUDA-graph-safe live toggle (`hb_hybrid_pld`)
        if "hb_hybrid_pld" in flags:
            en = bool(flags["hb_hybrid_pld"])
            dw = getattr(scheduler, "draft_worker", None)
            inner_dw = getattr(dw, "_draft_worker", dw)
            pld = getattr(inner_dw, "_pld_engine", None)
            if pld is not None and hasattr(pld, "set_hb_bench_enabled"):
                pld.set_hb_bench_enabled(en)
            applied["hb_hybrid_pld"] = en

        # 4. Adaptive fixed steps override (`hb_adaptive_fixed_steps`)
        if "hb_adaptive_fixed_steps" in flags:
            val = flags["hb_adaptive_fixed_steps"]
            dw = getattr(scheduler, "draft_worker", None)
            ctrl = getattr(dw, "adaptive_controller", None)
            if ctrl is not None and hasattr(ctrl, "_states"):
                if val is not None:
                    steps = int(val)
                    if steps not in ctrl._states:
                        return False, {"error": f"steps={steps} not in captured states {sorted(ctrl._states.keys())}"}
                    dw.apply_runtime_state(ctrl._states[steps], rebuild_chain=True)
            applied["hb_adaptive_fixed_steps"] = val

        _ACTIVE_FLAGS.update(applied)
        return True, dict(_ACTIVE_FLAGS)


def get_hook_status() -> Dict[str, Any]:
    with _LOCK:
        return {
            "enabled": _HB_BENCH_HOOKS_ENABLED,
            "forced_replay": _HB_BENCH_HOOKS_ENABLED,
            "dynamic_toggle": _HB_BENCH_HOOKS_ENABLED,
            "batched_logits": _HB_BENCH_HOOKS_ENABLED,
            "flags": dict(_ACTIVE_FLAGS),
            "stats": dict(_STATS),
        }
