# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""DynOEA (Layer-Adaptive Top-p + Batch-Consensus + Causal + MoE-Skip) routing reference & SGLang adapter.

Designed as a zero-overhead, CUDA-graph-safe extension of the flash-next-fast
`oea_prologue.py` and `flashinfer-vtoea`'s `fused_moe_120_vtoea_prologue_v1`.

Key architectural improvements over current production OEA (`SGLANG_OEA_K0=6, WIDTH=16, MIN_ROWS=16`):
  1. Coverage unlock (`G0-all`): supports both width=8 and width=16 verify graphs (live_rows >= 2),
     lifting firing coverage from 8.8% -> 96.3% on realistic `seg-cap` speculative traces.
  2. Per-layer dynamic routing table (`int32[48, 4]` device buffer, hot-switchable without graph recapture):
       - row l: [flags_kmin_kmax, p_q16, theta_q16, min_rows]
         * flags: bit0=enable_dynk, bit1=enable_consensus, bit2=causal_prefix, bit3=moe_skip, bit4=renorm
         * kmin in [0..10], kmax in [0..10]
         * p_q16 = round(p * 65535), cumulative top-p probability mass threshold in [0, 1]
         * theta_q16 = round(theta_shared * 65535), batch-consensus summed-weight promotion threshold
  3. Token-adaptive Top-p base (`base_i`): peaked / easy tokens inject only 1..2 experts into batch union U,
     while flat / hard tokens retain up to `kmax_l` experts to protect worst-row p99 mass loss.
  4. Batch-consensus promotion (`count >= 2` and `sum(w) >= theta_l`): promotes shared experts into U
     so multiple tokens benefit from a single 2.76 MB weight load.
  5. Optional causal prefix invariance (`causal=True`): row t only borrows experts from `U[0..t]`,
     eliminating speculative-suffix dependence while keeping the same GPU union `U[0..L]`.
  6. Optional routed-MoE-only skip (`kmax_l == 0`) on ultra-low-BI inner GDN layers (leaving GDN recurrent
     state + shared expert 100% intact, avoiding T21 K8's closed-thinking GSM8K regression).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

SENTINEL = -1
NUM_LAYERS = 48
NUM_EXPERTS = 512
Q16_SCALE = 65535

FLAG_ENABLE_DYNK = 1 << 0
FLAG_CONSENSUS = 1 << 1
FLAG_CAUSAL = 1 << 2
FLAG_MOE_SKIP = 1 << 3
FLAG_RENORM = 1 << 4


@dataclass(frozen=True)
class LayerDynKSpec:
    """Single-layer DynOEA configuration."""

    p: float = 1.0
    k_min: int = 1
    k_max: int = 10
    theta_shared: float = 0.0
    min_cnt: int = 2
    min_rows: int = 2
    causal: bool = False
    renorm: bool = False
    enabled: bool = True

    @property
    def is_moe_skip(self) -> bool:
        return self.enabled and self.k_max == 0 and self.k_min == 0

    def validate(self, max_k: int = 10) -> None:
        if not (0.0 <= self.p <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {self.p}")
        if not (0 <= self.k_min <= self.k_max <= max_k):
            raise ValueError(f"require 0 <= k_min <= k_max <= {max_k}, got {self.k_min}, {self.k_max}")
        if self.theta_shared < 0.0:
            raise ValueError(f"theta_shared must be >= 0, got {self.theta_shared}")
        if self.min_cnt < 2:
            raise ValueError(f"min_cnt must be >= 2, got {self.min_cnt}")
        if not (1 <= self.min_rows <= 64):
            raise ValueError(f"min_rows must be in [1, 64], got {self.min_rows}")

    def pack_words(self) -> tuple[int, int, int, int]:
        """Pack into 4 int32 words matching the CUDA prologue `dynk_table[layer][4]` ABI.

        word0: [bits 0..7: flags] | [bits 8..15: k_min] | [bits 16..23: k_max] | [bits 24..31: min_cnt]
        word1: p_q16 = round(p * 65535)
        word2: theta_q16 = round(min(theta_shared, 4.0) * 16384)  (Q14 supports up to 4.0 batch sum)
        word3: min_rows
        """
        self.validate()
        flags = 0
        if self.enabled:
            flags |= FLAG_ENABLE_DYNK
        if self.theta_shared > 0.0:
            flags |= FLAG_CONSENSUS
        if self.causal:
            flags |= FLAG_CAUSAL
        if self.is_moe_skip:
            flags |= FLAG_MOE_SKIP
        if self.renorm:
            flags |= FLAG_RENORM
        w0 = (
            (flags & 0xFF)
            | ((self.k_min & 0xFF) << 8)
            | ((self.k_max & 0xFF) << 16)
            | ((self.min_cnt & 0xFF) << 24)
        )
        # Signed int32 safe (min_cnt <= 64 -> bit31 is always 0)
        w1 = int(round(self.p * Q16_SCALE))
        w2 = int(round(min(self.theta_shared, 4.0) * 16384))
        w3 = int(self.min_rows)
        return (w0, w1, w2, w3)

    @classmethod
    def unpack_words(cls, w0: int, w1: int, w2: int, w3: int) -> "LayerDynKSpec":
        flags = int(w0) & 0xFF
        k_min = (int(w0) >> 8) & 0xFF
        k_max = (int(w0) >> 16) & 0xFF
        min_cnt = max(2, (int(w0) >> 24) & 0xFF)
        p = float(int(w1)) / Q16_SCALE
        theta = float(int(w2)) / 16384.0 if (flags & FLAG_CONSENSUS) else 0.0
        return cls(
            p=p,
            k_min=k_min,
            k_max=k_max,
            theta_shared=theta,
            min_cnt=min_cnt,
            min_rows=int(w3),
            causal=bool(flags & FLAG_CAUSAL),
            renorm=bool(flags & FLAG_RENORM),
            enabled=bool(flags & FLAG_ENABLE_DYNK),
        )


def pack_schedule_table(specs: Iterable[LayerDynKSpec]) -> np.ndarray:
    """Build contiguous int32[NUM_LAYERS, 4] table for CUDA device upload."""
    spec_list = list(specs)
    if len(spec_list) != NUM_LAYERS:
        raise ValueError(f"Expected {NUM_LAYERS} layer specs, got {len(spec_list)}")
    table = np.zeros((NUM_LAYERS, 4), dtype=np.int32)
    for i, sp in enumerate(spec_list):
        table[i] = sp.pack_words()
    return table


def load_schedule_preset(path: str | Path, preset_name: str) -> list[LayerDynKSpec]:
    """Load a named preset from configs/dynk_schedules.json."""
    data = json.loads(Path(path).read_text())
    if preset_name not in data:
        raise KeyError(f"Unknown preset {preset_name!r}; available: {sorted(data)}")
    cfg = data[preset_name]
    if cfg.get("type") != "guarded_layer_adaptive_dynk":
        raise ValueError(f"Preset {preset_name!r} is not a guarded_layer_adaptive_dynk schedule")
    ps = cfg["p"]
    kmins = cfg["kmin"]
    kmaxs = cfg["kmax"]
    theta_raw = cfg.get("theta_shared", 0.0)
    thetas = theta_raw if isinstance(theta_raw, list) else [float(theta_raw)] * NUM_LAYERS
    enabled_raw = cfg.get("enabled", True)
    enableds = enabled_raw if isinstance(enabled_raw, list) else [bool(enabled_raw)] * NUM_LAYERS
    min_cnt = int(cfg.get("min_cnt", 2))
    min_rows = int(cfg.get("min_rows", 2))
    causal = bool(cfg.get("causal", False))
    renorm = bool(cfg.get("renorm", False))
    specs = []
    for i in range(NUM_LAYERS):
        sp = LayerDynKSpec(
            p=float(ps[i]),
            k_min=int(kmins[i]),
            k_max=int(kmaxs[i]),
            theta_shared=float(thetas[i]),
            min_cnt=min_cnt,
            min_rows=min_rows,
            causal=causal,
            renorm=renorm,
            enabled=bool(enableds[i]),
        )
        sp.validate()
        specs.append(sp)
    return specs


def _within_row_ranks(w: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Exact rank_i = #{j in valid (same row): w_j > w_i or (w_j == w_i and j < i)}."""
    K = w.shape[1]
    slots = np.arange(K, dtype=np.int32)
    outranks = (w[:, None, :] > w[:, :, None]) | (
        (w[:, None, :] == w[:, :, None]) & (slots[None, None, :] < slots[None, :, None])
    )
    return (outranks & valid[:, None, :]).sum(axis=-1)


def _prod_p2_keep(
    ids: np.ndarray,
    w: np.ndarray,
    valid: np.ndarray,
    tau: float = 0.08,
    min_rank: int = 1,
    num_experts: int = NUM_EXPERTS,
) -> np.ndarray:
    """Exact production P2 singleton pruning rule (matches oea_ref.py)."""
    if tau <= 0.0:
        return valid.copy()
    K = ids.shape[1]
    slots = np.arange(K, dtype=np.int32)
    # Match production's all-slot rank comparison (oea_ref.py:17-18)
    outranks = (w[:, None, :] > w[:, :, None]) | (
        (w[:, None, :] == w[:, :, None]) & (slots[None, None, :] < slots[None, :, None])
    )
    ranks = outranks.sum(axis=-1)
    cnt = np.zeros(num_experts, dtype=np.int32)
    np.add.at(cnt, ids[valid], 1)
    safe_ids = np.where(valid, ids, 0)
    singleton = valid & (cnt[safe_ids] == 1)
    drop = singleton & (w < np.float32(tau)) & (ranks >= min_rank)
    return valid & ~drop


def dynk_prune_cpu(
    ids: np.ndarray,
    weights: np.ndarray,
    spec: LayerDynKSpec,
    *,
    vt_live_rows: Optional[int] = None,
    prod_tau: float = 0.08,
    prod_min_rank: int = 1,
    prod_min_rows: int = 2,
    num_experts: int = NUM_EXPERTS,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Exact CPU reference implementation of DynOEA for a single MoE call [M, K].

    Matches the intended CUDA prologue semantics bit-for-bit on integer decisions:
      - VT dead rows (`row >= live_rows`) are always masked to (-1, 0.0) and excluded from U.
      - If `not spec.enabled` or `live_rows < spec.min_rows`: falls back to production P2
        singleton pruning (if `live_rows >= prod_min_rows`), else unpruned.
      - If `spec.is_moe_skip` and `live_rows >= spec.min_rows`: masks all routed experts to (-1, 0.0)
        (leaving shared expert + GDN residual untouched; downstream MoE GEMM sees 0 active experts).
      - Otherwise builds per-row Top-p base (`rank < k_min` or `rank < k_max and cumsum_before < p`),
        forms batch union U (plus optional batch-consensus experts with `cnt >= min_cnt` and `sum(w) >= theta`),
        and keeps every valid live route in U (or causal prefix `U[0..row]` when `spec.causal=True`).
    """
    ids_in = np.asarray(ids, dtype=np.int32)
    w_orig = np.asarray(weights)
    w_f32 = w_orig.astype(np.float32)
    M, K = ids_in.shape
    live_rows = M if vt_live_rows is None else max(0, min(M, int(vt_live_rows)))

    row_live = np.arange(M) < live_rows
    valid = row_live[:, None] & (ids_in >= 0) & (ids_in < num_experts)
    d_before = int(np.unique(ids_in[valid]).size)

    dynk_applied = spec.enabled and (live_rows >= spec.min_rows)
    if not dynk_applied:
        if live_rows >= prod_min_rows and prod_tau > 0.0:
            keep = _prod_p2_keep(ids_in, w_f32, valid, tau=prod_tau, min_rank=prod_min_rank, num_experts=num_experts)
        else:
            keep = valid.copy()
    elif spec.is_moe_skip:
        keep = np.zeros_like(valid, dtype=np.bool_)
    else:
        # Compute exact valid-only within-row ranks (0 = largest weight, ties broken by lower slot index)
        ranks = _within_row_ranks(w_f32, valid)
        # Compute cumulative mass strictly BEFORE each slot's rank (via stable descending order)
        csum_before = np.zeros_like(w_f32)
        for r in range(live_rows):
            vm = valid[r]
            if not np.any(vm):
                continue
            # Sort valid slots by rank 0, 1, ...
            v_slots = np.flatnonzero(vm)
            order = v_slots[np.argsort(ranks[r, v_slots], kind="stable")]
            acc = np.float32(0.0)
            for s_idx in order:
                csum_before[r, s_idx] = acc
                acc = np.float32(acc + w_f32[r, s_idx])

        p_f32 = np.float32(spec.p)
        base = valid & (
            (ranks < spec.k_min)
            | ((ranks < spec.k_max) & (csum_before < p_f32))
        )

        if spec.causal:
            # Causal prefix invariance: row r only sees experts in base[0..r]
            # (Note: GPU union loaded across batch is still U[0..live_rows-1],
            #  but each row r's keep mask is strictly independent of rows > r!)
            keep = np.zeros_like(valid, dtype=np.bool_)
            u_prefix = np.zeros(num_experts, dtype=np.bool_)
            for r in range(live_rows):
                b_slots = base[r]
                if np.any(b_slots):
                    u_prefix[ids_in[r, b_slots]] = True
                vm = valid[r]
                if np.any(vm):
                    keep[r, vm] = u_prefix[ids_in[r, vm]]
        else:
            u = np.zeros(num_experts, dtype=np.bool_)
            if np.any(base):
                u[ids_in[base]] = True
            if spec.theta_shared > 0.0 and live_rows >= spec.min_cnt:
                cnt = np.zeros(num_experts, dtype=np.int32)
                wsum_q14 = np.zeros(num_experts, dtype=np.int32)
                w_q14 = np.floor(np.clip(w_f32[valid], 0.0, 1.0) * np.float32(16384.0) + np.float32(0.5)).astype(np.int32)
                theta_q14 = int(round(min(spec.theta_shared, 4.0) * 16384))
                np.add.at(cnt, ids_in[valid], 1)
                np.add.at(wsum_q14, ids_in[valid], w_q14)
                u |= (cnt >= spec.min_cnt) & (wsum_q14 >= theta_q14)
            safe_ids = np.where(valid, ids_in, 0)
            keep = valid & u[safe_ids]

    out_ids = ids_in.copy()
    out_w = w_orig.copy()
    # Mask both dropped live routes AND all VT dead rows to (-1, 0)
    mask_out = ~keep
    out_ids[mask_out] = SENTINEL
    out_w[mask_out] = 0

    if dynk_applied and spec.renorm and not spec.is_moe_skip:
        # Optional row-wise renormalization back to original row sum
        orig_sum = np.where(valid, w_f32, 0.0).sum(axis=-1, keepdims=True)
        kept_sum = np.where(keep, w_f32, 0.0).sum(axis=-1, keepdims=True)
        scale = np.where(kept_sum > 1e-6, orig_sum / np.maximum(kept_sum, 1e-6), 1.0)
        out_w = np.where(keep, (w_f32 * scale).astype(w_orig.dtype), np.zeros_like(out_w))

    d_after = int(np.unique(out_ids[keep]).size)
    row_tot = np.where(valid, w_f32, 0.0).sum(axis=-1)
    row_kept = np.where(keep, w_f32, 0.0).sum(axis=-1)
    frac_loss = np.divide(row_tot - row_kept, row_tot, out=np.zeros_like(row_tot), where=row_tot > 0)

    info = dict(
        live_rows=live_rows,
        dynk_applied=dynk_applied,
        moe_skipped=dynk_applied and spec.is_moe_skip,
        d_before=d_before,
        d_after=d_after,
        valid_routes=int(valid.sum()),
        kept_routes=int(keep.sum()),
        mass_loss_mean=float(frac_loss[:live_rows].mean()) if live_rows > 0 else 0.0,
        mass_loss_max=float(frac_loss[:live_rows].max()) if live_rows > 0 else 0.0,
    )
    return out_ids, out_w, info
