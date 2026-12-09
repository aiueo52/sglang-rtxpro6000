# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""ThinkGuard-CUSUM + Confidence-Gated NoWait + DRY-Spec for SGLang EAGLE/MTP.

Zero-training inference-time thinking compression & verbatim-loop guard:
  - CUSUM two-phase entropy detector (arXiv:2606.02020)
  - Confidence-gated NoWait reflection suppression (arXiv:2506.08343)
  - Hard thinking budget forcing (fixes SGLang ThinkingBudgetLogitProcessor gap)
  - DRY-Spec suffix-extension loop breaker (arXiv:2608.22761)

Design invariants:
  1. Default OFF (SGLANG_THINK_GUARD=0): strict `normal` tier pays 0.00 us and
     stays 100% bit-identical unless explicitly enabled via env var or
     per-request `custom_params={"think_guard": ...}`.
  2. Strict `<think>` scoping: outside `<think> ... </think>` (including
     `enable_thinking=False` prompts and post-`</think>` answer tokens, even
     across mid-block verify transitions), CUSUM/NoWait/budget make ZERO logit
     modifications (diff == 0.0). DRY-Spec defaults to `dry_scope="think_only"`
     for strict non-thinking bit-identity, and supports `dry_scope="all"` to
     prevent 6K Japanese non-thinking repetition loops.
  3. Zero extra D2H syncs & <25 us/step GPU overhead: runs fused Triton kernels
     directly on verify logits with fixed-address GPU state buffers.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

# Verified Qwen3.8-Flash-Next / Qwen4 reflection token IDs (single-token IDs).
QWEN38_REFLECTION_TOKEN_IDS: Tuple[int, ...] = (
    13784,  # "Wait"
    13428,  # " Wait"
    11158,  # "wait"
    3655,   # " wait"
    77264,  # "Hmm"
    85152,  # " Hmm"
    88842,  # "Alternatively"
    37201,  # " Alternatively"
    50821,  # "Actually"
    32645,  # " Actually"
    10883,  # "However"
    4213,   # " However"
    45847,  # "Hold"
    22041,  # " Hold"
    96739,  # "待" (prefix of 待って)
    28242,  # "う" (prefix of うーん)
    188871, # "いや"
    155523, # "ちょっと"
)

DEFAULT_REFLECTION_STRINGS: Tuple[str, ...] = (
    "Wait",
    " Wait",
    "wait",
    " wait",
    "Hmm",
    " Hmm",
    "Alternatively",
    " Alternatively",
    "Actually",
    " Actually",
    "However",
    " However",
    "Hold",
    " Hold",
    "待",
    "う",
    "いや",
    "ちょっと",
)

DRY_WINDOW = 512
DRY_RING_MASK = DRY_WINDOW - 1
DRY_MAX_ALLOW = 16
DRY_MAX_EXT = 32
DRY_LONG_BYPASS = 24
DRY_MAX_TARGETS = 16
MAX_REFLECTION_IDS = 32
ENTROPY_NUM_SPLITS = 32
HARD_FORCE_LOGIT = 1e4
DRY_MAX_PENALTY = 1000.0

DRY_MODE_OFF = 0
DRY_MODE_THINK_ONLY = 1
DRY_MODE_ALL = 2

_QWEN38_MODEL_TYPES = frozenset(
    {
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4",
        "qwen4_moe",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_next",
    }
)


def _flag(env: Dict[str, str], name: str, default: str = "0") -> bool:
    return env.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _parse_dry_scope(val: Any, dry_enabled: bool = True) -> int:
    if not dry_enabled:
        return DRY_MODE_OFF
    if isinstance(val, int):
        return max(DRY_MODE_OFF, min(DRY_MODE_ALL, val))
    s = str(val or "think_only").strip().lower()
    if s in ("0", "off", "false", "none", "disabled"):
        return DRY_MODE_OFF
    if s in ("2", "all", "global", "always"):
        return DRY_MODE_ALL
    return DRY_MODE_THINK_ONLY


def resolve_thinking_token_ids(
    tokenizer: Any = None,
    model_config: Any = None,
    hf_config: Any = None,
    *,
    think_start_token: str = "<think>",
    think_end_token: str = "</think>",
    newline_token: str = "\n",
    default_start_id: int = 151667,
    default_end_id: int = 151668,
    default_newline_id: int = 198,
) -> Tuple[int, int, int]:
    """Resolve (<think>, </think>, newline) token IDs from tokenizer or model config.

    Resolution order:
      1. Live tokenizer (`convert_tokens_to_ids` / `encode(..., add_special_tokens=False)`)
      2. Cached `model_config` attributes (`think_start_id`, `think_end_id`, `think_end_ids`, `newline_token_id`)
      3. Model architecture / `vocab_size` detection (`qwen4_exp` / `qwen3_5` / vocab>=248070 -> 248068/248069)
      4. Caller-supplied fallback defaults
    """
    start_id: Optional[int] = None
    end_id: Optional[int] = None
    nl_id: Optional[int] = None

    def _valid_tid(tid: Any, unk_id: Optional[int]) -> Optional[int]:
        if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != unk_id):
            return tid
        return None

    # 1. Live tokenizer
    if tokenizer is not None:
        unk_id = getattr(tokenizer, "unk_token_id", None)
        conv = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(conv):
            try:
                start_id = _valid_tid(conv(think_start_token), unk_id)
                end_id = _valid_tid(conv(think_end_token), unk_id)
            except Exception:
                pass
        enc = getattr(tokenizer, "encode", None)
        if callable(enc):
            if start_id is None:
                try:
                    ids = enc(think_start_token, add_special_tokens=False)
                    if isinstance(ids, (list, tuple)) and len(ids) == 1:
                        start_id = _valid_tid(int(ids[0]), unk_id)
                except Exception:
                    pass
            if end_id is None:
                try:
                    ids = enc(think_end_token, add_special_tokens=False)
                    if isinstance(ids, (list, tuple)) and len(ids) == 1:
                        end_id = _valid_tid(int(ids[0]), unk_id)
                except Exception:
                    pass
            try:
                nl_ids = enc(newline_token, add_special_tokens=False)
                if isinstance(nl_ids, (list, tuple)) and len(nl_ids) >= 1:
                    nl_id = _valid_tid(int(nl_ids[-1]), unk_id)
            except Exception:
                pass

    # 2. Cached model_config attributes
    if model_config is not None:
        if start_id is None:
            mc_s = getattr(model_config, "think_start_id", None)
            if isinstance(mc_s, int) and mc_s >= 0:
                start_id = mc_s
        if end_id is None:
            mc_e = getattr(model_config, "think_end_id", None)
            if isinstance(mc_e, int) and mc_e >= 0:
                end_id = mc_e
            else:
                mc_eids = getattr(model_config, "think_end_ids", None)
                if isinstance(mc_eids, (list, tuple)) and len(mc_eids) == 1:
                    end_id = int(mc_eids[0])
        if nl_id is None:
            mc_nl = getattr(model_config, "newline_token_id", None)
            if isinstance(mc_nl, int) and mc_nl >= 0:
                nl_id = mc_nl

    # 3. Model architecture / vocab_size detection
    cfg = hf_config
    if cfg is None and model_config is not None:
        cfg = getattr(model_config, "hf_text_config", None) or getattr(
            model_config, "hf_config", None
        )
    vocab_size = None
    model_type = ""
    if model_config is not None:
        vocab_size = getattr(model_config, "vocab_size", None)
    if cfg is not None:
        if vocab_size is None:
            vocab_size = getattr(cfg, "vocab_size", None)
        model_type = str(getattr(cfg, "model_type", "") or "").lower()
        # Check nested text_config if multimodal wrapper
        tc = getattr(cfg, "text_config", None)
        if tc is not None:
            if vocab_size is None:
                vocab_size = getattr(tc, "vocab_size", None)
            if not model_type:
                model_type = str(getattr(tc, "model_type", "") or "").lower()

    is_qwen38_family = (model_type in _QWEN38_MODEL_TYPES) or (
        isinstance(vocab_size, int) and vocab_size >= 248070
    )
    if is_qwen38_family:
        if start_id is None:
            start_id = 248068
        if end_id is None:
            end_id = 248069
        if nl_id is None:
            nl_id = 198

    return (
        start_id if start_id is not None else default_start_id,
        end_id if end_id is not None else default_end_id,
        nl_id if nl_id is not None else default_newline_id,
    )


def resolve_reflection_token_ids(
    tokenizer: Any = None,
    vocab_size: Optional[int] = None,
) -> Tuple[int, ...]:
    """Resolve single-token reflection/backtracking IDs from tokenizer when available."""
    if tokenizer is not None:
        enc = getattr(tokenizer, "encode", None)
        if callable(enc):
            seen: List[int] = []
            seen_set = set()
            for word in DEFAULT_REFLECTION_STRINGS:
                try:
                    ids = enc(word, add_special_tokens=False)
                except Exception:
                    continue
                if isinstance(ids, (list, tuple)) and len(ids) == 1:
                    tid = int(ids[0])
                    if tid >= 0 and (vocab_size is None or tid < vocab_size) and tid not in seen_set:
                        seen.append(tid)
                        seen_set.add(tid)
                        if len(seen) >= MAX_REFLECTION_IDS:
                            break
            if seen:
                return tuple(seen)
    if vocab_size is not None:
        return tuple(t for t in QWEN38_REFLECTION_TOKEN_IDS if 0 <= t < vocab_size)
    return QWEN38_REFLECTION_TOKEN_IDS


def open_thinking_state_from_ids(
    ids: Sequence[int],
    think_start_id: int,
    think_end_id: int,
) -> Tuple[bool, int, int]:
    """Scan a token sequence backwards to determine (in_think, think_tokens, last_tok)."""
    n = len(ids)
    last_tok = int(ids[-1]) if n > 0 else -1
    for idx in range(n - 1, -1, -1):
        t = int(ids[idx])
        if t == think_end_id:
            return False, 0, last_tok
        if t == think_start_id:
            return True, n - idx - 1, last_tok
    return False, 0, last_tok


def prompt_has_closed_thinking(
    ids: Sequence[int],
    think_start_id: int,
    think_end_id: int,
) -> bool:
    """True iff the most recent thinking delimiter in `ids` is `</think>`."""
    for idx in range(len(ids) - 1, -1, -1):
        t = int(ids[idx])
        if t == think_end_id:
            return True
        if t == think_start_id:
            return False
    return False


@dataclass
class ThinkGuardConfig:
    enabled: bool = False
    think_start_id: int = 248068
    think_end_id: int = 248069
    newline_id: int = 198
    double_newline_id: int = 271
    reflection_ids: Tuple[int, ...] = QWEN38_REFLECTION_TOKEN_IDS
    # CUSUM two-phase entropy detector (arXiv:2606.02020; Qwen3.8 calibrated defaults)
    mu_ref: float = 0.33
    drift_k: float = 0.045
    cusum_h: float = 3.0
    min_think_tokens: int = 96
    max_think_budget: int = 1280  # 0 disables hard budget forcing
    reflection_bias: float = -10.0
    end_think_boost: float = 5.0
    # DRY-Spec verbatim loop breaker (arXiv:2608.22761)
    dry_mode: int = DRY_MODE_THINK_ONLY  # 0=off, 1=think_only, 2=all
    dry_multiplier: float = 1.0
    dry_base: float = 1.75
    dry_allowed_length: int = 10  # 10 inside <think> (0% math false positives); use 8 for dry_scope=all prose
    dry_min_occurrences: int = 2  # require >=2 prior matches (3rd repeat) or >=24-tok match
    dry_break_newline: bool = False  # False catches newline-delimited Japanese paragraph loops
    dry_window: int = DRY_WINDOW
    dry_long_bypass: int = DRY_LONG_BYPASS
    dry_seed_prompt: bool = False
    dry_reset_on_think_end: bool = True
    dry_breakers: Tuple[int, ...] = (198, 271)
    # Draft-side synchronization (default OFF so draft CUDA graph & hb_partials stay bit-exact)
    draft_mask_enabled: bool = False
    trace_enabled: bool = False


def think_guard_env_enabled(environ: Optional[Dict[str, str]] = None) -> bool:
    env = os.environ if environ is None else environ
    return _flag(env, "SGLANG_THINK_GUARD", "0")


def think_guard_config_from_env(
    environ: Optional[Dict[str, str]] = None,
    *,
    tokenizer: Any = None,
    model_config: Any = None,
    hf_config: Any = None,
) -> ThinkGuardConfig:
    env = os.environ if environ is None else environ
    enabled = think_guard_env_enabled(env)
    start_id, end_id, nl_id = resolve_thinking_token_ids(
        tokenizer=tokenizer,
        model_config=model_config,
        hf_config=hf_config,
    )
    vocab_size = getattr(model_config, "vocab_size", None) if model_config is not None else None
    refl_ids = resolve_reflection_token_ids(tokenizer=tokenizer, vocab_size=vocab_size)
    double_nl_id = 271 if nl_id == 198 else nl_id
    if tokenizer is not None and callable(getattr(tokenizer, "encode", None)):
        try:
            dnl = tokenizer.encode("\n\n", add_special_tokens=False)
            if isinstance(dnl, (list, tuple)) and len(dnl) == 1 and int(dnl[0]) >= 0:
                double_nl_id = int(dnl[0])
        except Exception:
            pass
    dry_on = _flag(env, "SGLANG_THINK_GUARD_DRY", "1")
    dry_mode = _parse_dry_scope(env.get("SGLANG_THINK_GUARD_DRY_SCOPE", "think_only"), dry_on)
    # Draft-side masking is opt-in (default OFF) to keep draft CUDA graphs & hb_partials 100% bit-exact.
    draft_mask = enabled and _flag(env, "SGLANG_THINK_GUARD_DRAFT_MASK", "0")
    return ThinkGuardConfig(
        enabled=enabled,
        think_start_id=start_id,
        think_end_id=end_id,
        newline_id=nl_id,
        double_newline_id=double_nl_id,
        reflection_ids=refl_ids,
        mu_ref=float(env.get("SGLANG_THINK_GUARD_MU_REF", "0.33")),
        drift_k=float(env.get("SGLANG_THINK_GUARD_DRIFT_K", "0.045")),
        cusum_h=float(env.get("SGLANG_THINK_GUARD_CUSUM_H", "3.0")),
        min_think_tokens=int(env.get("SGLANG_THINK_GUARD_MIN_THINK", "96")),
        max_think_budget=int(env.get("SGLANG_THINK_GUARD_MAX_BUDGET", "1280")),
        reflection_bias=float(env.get("SGLANG_THINK_GUARD_REFL_BIAS", "-10.0")),
        end_think_boost=float(env.get("SGLANG_THINK_GUARD_END_BOOST", "5.0")),
        dry_mode=dry_mode,
        dry_multiplier=float(env.get("SGLANG_THINK_GUARD_DRY_MULT", "1.0")),
        dry_base=float(env.get("SGLANG_THINK_GUARD_DRY_BASE", "1.75")),
        dry_allowed_length=min(
            DRY_MAX_ALLOW, max(1, int(env.get("SGLANG_THINK_GUARD_DRY_ALLOW", "10")))
        ),
        dry_min_occurrences=max(1, int(env.get("SGLANG_THINK_GUARD_DRY_MIN_OCC", "2"))),
        dry_break_newline=_flag(env, "SGLANG_THINK_GUARD_DRY_BREAK_NL", "0"),
        dry_window=(
            lambda w: 1 << (max(512, min(4096, w)) - 1).bit_length()
        )(int(env.get("SGLANG_THINK_GUARD_DRY_WINDOW", str(DRY_WINDOW)))),
        dry_long_bypass=min(
            DRY_MAX_EXT,
            max(1, int(env.get("SGLANG_THINK_GUARD_DRY_LONG_BYPASS", str(DRY_LONG_BYPASS)))),
        ),
        dry_seed_prompt=_flag(env, "SGLANG_THINK_GUARD_DRY_SEED_PROMPT", "0"),
        dry_reset_on_think_end=_flag(env, "SGLANG_THINK_GUARD_DRY_RESET_ON_THINK_END", "1"),
        dry_breakers=(nl_id, double_nl_id),
        draft_mask_enabled=draft_mask,
        trace_enabled=_flag(env, "SGLANG_THINK_GUARD_TRACE", "0"),
    )


def parse_req_think_guard_config(
    base_cfg: ThinkGuardConfig,
    custom_params: Optional[Dict[str, Any]],
) -> ThinkGuardConfig:
    """Resolve per-request ThinkGuard configuration from `sampling_params.custom_params`."""
    if not isinstance(custom_params, dict):
        return base_cfg

    raw = custom_params.get("think_guard")
    if raw is None and "think_guard_enabled" in custom_params:
        raw = bool(custom_params["think_guard_enabled"])
    if raw is None:
        return base_cfg

    if isinstance(raw, bool):
        return ThinkGuardConfig(
            enabled=raw,
            think_start_id=base_cfg.think_start_id,
            think_end_id=base_cfg.think_end_id,
            newline_id=base_cfg.newline_id,
            double_newline_id=base_cfg.double_newline_id,
            reflection_ids=base_cfg.reflection_ids,
            mu_ref=base_cfg.mu_ref,
            drift_k=base_cfg.drift_k,
            cusum_h=base_cfg.cusum_h,
            min_think_tokens=base_cfg.min_think_tokens,
            max_think_budget=base_cfg.max_think_budget,
            reflection_bias=base_cfg.reflection_bias,
            end_think_boost=base_cfg.end_think_boost,
            dry_mode=base_cfg.dry_mode,
            dry_multiplier=base_cfg.dry_multiplier,
            dry_base=base_cfg.dry_base,
            dry_allowed_length=base_cfg.dry_allowed_length,
            dry_min_occurrences=base_cfg.dry_min_occurrences,
            dry_break_newline=base_cfg.dry_break_newline,
            dry_window=base_cfg.dry_window,
            dry_long_bypass=base_cfg.dry_long_bypass,
            dry_seed_prompt=base_cfg.dry_seed_prompt,
            dry_reset_on_think_end=base_cfg.dry_reset_on_think_end,
            dry_breakers=base_cfg.dry_breakers,
            draft_mask_enabled=base_cfg.draft_mask_enabled,
            trace_enabled=base_cfg.trace_enabled,
        )

    if not isinstance(raw, dict):
        return base_cfg

    enabled = bool(raw.get("enabled", True))
    dry_enabled = bool(raw.get("dry_enabled", base_cfg.dry_mode != DRY_MODE_OFF))
    dry_scope = raw.get("dry_scope", base_cfg.dry_mode)
    dry_mode = _parse_dry_scope(dry_scope, dry_enabled)
    nl_id = int(raw.get("newline_id", base_cfg.newline_id))
    dnl_id = int(raw.get("double_newline_id", base_cfg.double_newline_id))
    return ThinkGuardConfig(
        enabled=enabled,
        think_start_id=int(raw.get("think_start_id", base_cfg.think_start_id)),
        think_end_id=int(raw.get("think_end_id", base_cfg.think_end_id)),
        newline_id=nl_id,
        double_newline_id=dnl_id,
        reflection_ids=base_cfg.reflection_ids,
        mu_ref=float(raw.get("mu_ref", base_cfg.mu_ref)),
        drift_k=float(raw.get("drift_k", base_cfg.drift_k)),
        cusum_h=float(raw.get("cusum_h", base_cfg.cusum_h)),
        min_think_tokens=int(raw.get("min_think_tokens", base_cfg.min_think_tokens)),
        max_think_budget=int(raw.get("max_think_budget", base_cfg.max_think_budget)),
        reflection_bias=float(raw.get("reflection_bias", base_cfg.reflection_bias)),
        end_think_boost=float(raw.get("end_think_boost", base_cfg.end_think_boost)),
        dry_mode=dry_mode,
        dry_multiplier=float(raw.get("dry_multiplier", base_cfg.dry_multiplier)),
        dry_base=float(raw.get("dry_base", base_cfg.dry_base)),
        dry_allowed_length=min(
            DRY_MAX_ALLOW,
            max(1, int(raw.get("dry_allowed_length", base_cfg.dry_allowed_length))),
        ),
        dry_min_occurrences=max(
            1, int(raw.get("dry_min_occurrences", base_cfg.dry_min_occurrences))
        ),
        dry_break_newline=bool(raw.get("dry_break_newline", base_cfg.dry_break_newline)),
        dry_window=base_cfg.dry_window,
        dry_long_bypass=min(
            DRY_MAX_EXT,
            max(1, int(raw.get("dry_long_bypass", base_cfg.dry_long_bypass))),
        ),
        dry_seed_prompt=bool(raw.get("dry_seed_prompt", base_cfg.dry_seed_prompt)),
        dry_reset_on_think_end=bool(
            raw.get("dry_reset_on_think_end", base_cfg.dry_reset_on_think_end)
        ),
        dry_breakers=(nl_id, dnl_id),
        draft_mask_enabled=base_cfg.draft_mask_enabled,
        trace_enabled=bool(raw.get("trace", base_cfg.trace_enabled)),
    )


def batch_requests_think_guard(batch: Any) -> bool:
    """Fast O(bs) CPU check for per-request ThinkGuard opt-in when env default is OFF."""
    reqs = getattr(batch, "reqs", None)
    if not reqs:
        return False
    for req in reqs:
        sp = getattr(req, "sampling_params", None)
        cp = getattr(sp, "custom_params", None) if sp is not None else None
        if not isinstance(cp, dict):
            continue
        tg = cp.get("think_guard")
        if tg is True:
            return True
        if isinstance(tg, dict) and tg.get("enabled", True):
            return True
        if cp.get("think_guard_enabled"):
            return True
    return False


# ---------------------------------------------------------------------------
# CPU Reference Engine (Golden Oracle for Unit Tests & Calibration)
# ---------------------------------------------------------------------------

@dataclass
class ThinkGuardReqState:
    in_think: bool = False
    think_tokens: int = 0
    cusum_s: float = 0.0
    in_confidence_region: bool = False
    last_tok: int = -1
    history: List[int] = field(default_factory=list)


class ThinkGuardCPUController:
    """Exact CPU reference implementation of ThinkGuard-CUSUM + DRY-Spec."""

    def __init__(self, cfg: Optional[ThinkGuardConfig] = None) -> None:
        self.cfg = cfg or ThinkGuardConfig(enabled=True)

    @staticmethod
    def shannon_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
        """Exact Shannon entropy (nats) along the last dimension, NaN-safe for -inf."""
        x = logits.float()
        valid = x > -1e20
        m = torch.where(valid, x, torch.full_like(x, -1e30)).amax(dim=-1, keepdim=True)
        diff = torch.where(valid, x - m, torch.zeros_like(x))
        w = torch.where(valid, torch.exp(diff), torch.zeros_like(x))
        z = w.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        e = (diff * w).sum(dim=-1, keepdim=True)
        h = torch.log(z) - e / z
        return h.squeeze(-1).clamp(min=0.0)

    def init_from_prompt(
        self,
        prompt_ids: Sequence[int],
        output_ids: Sequence[int] = (),
    ) -> ThinkGuardReqState:
        combined = list(prompt_ids) + list(output_ids)
        in_think, think_tokens, last_tok = open_thinking_state_from_ids(
            combined, self.cfg.think_start_id, self.cfg.think_end_id
        )
        return ThinkGuardReqState(
            in_think=in_think,
            think_tokens=think_tokens,
            cusum_s=0.0,
            in_confidence_region=False,
            last_tok=last_tok,
            history=[int(t) for t in output_ids[-self.cfg.dry_window :]],
        )

    def observe_committed_token(
        self,
        st: ThinkGuardReqState,
        token_id: int,
        entropy_nats: float,
    ) -> None:
        tid = int(token_id)
        st.history.append(tid)
        if len(st.history) > self.cfg.dry_window:
            del st.history[: len(st.history) - self.cfg.dry_window]
        st.last_tok = tid

        if tid == self.cfg.think_start_id:
            st.in_think = True
            st.think_tokens = 0
            st.cusum_s = 0.0
            st.in_confidence_region = False
            return
        if tid == self.cfg.think_end_id:
            st.in_think = False
            st.in_confidence_region = False
            if self.cfg.dry_reset_on_think_end:
                st.history.clear()
            return

        if st.in_think:
            st.think_tokens += 1
            if st.think_tokens >= self.cfg.min_think_tokens and not st.in_confidence_region:
                delta = (self.cfg.mu_ref - float(entropy_nats)) - self.cfg.drift_k
                st.cusum_s = max(0.0, st.cusum_s + delta)
                if st.cusum_s >= self.cfg.cusum_h:
                    st.in_confidence_region = True

    def compute_dry_penalties(self, history: Sequence[int]) -> Dict[int, float]:
        cfg = self.cfg
        dry_allow = min(DRY_MAX_ALLOW, max(1, int(cfg.dry_allowed_length)))
        min_occ = max(1, int(cfg.dry_min_occurrences))
        if cfg.dry_mode == DRY_MODE_OFF or len(history) < dry_allow + 1:
            return {}
        win = history[-cfg.dry_window :]
        n = len(win)
        breakers = set(cfg.dry_breakers) if cfg.dry_break_newline else set()
        last_tok = win[-1]
        if last_tok in breakers:
            return {}

        max_match_for_next: Dict[int, int] = {}
        occ_for_next: Dict[int, int] = {}
        for i in range(n - 2, -1, -1):
            if win[i] != last_tok:
                continue
            next_tok = win[i + 1]
            if next_tok in breakers or next_tok == cfg.think_end_id:
                continue
            match_len = 1
            j = i - 1
            k = n - 2
            while (
                j >= 0
                and k >= 0
                and match_len < DRY_MAX_EXT
                and win[j] == win[k]
                and win[j] not in breakers
            ):
                match_len += 1
                j -= 1
                k -= 1
            if match_len >= dry_allow:
                occ_for_next[next_tok] = occ_for_next.get(next_tok, 0) + 1
                prev = max_match_for_next.get(next_tok, 0)
                if match_len > prev:
                    max_match_for_next[next_tok] = match_len

        penalties: Dict[int, float] = {}
        for tok, mlen in max_match_for_next.items():
            if occ_for_next.get(tok, 0) < min_occ and mlen < cfg.dry_long_bypass:
                continue
            pen = cfg.dry_multiplier * (cfg.dry_base ** (mlen - dry_allow))
            penalties[tok] = min(pen, DRY_MAX_PENALTY)
        return penalties

    def apply_verify_block_cpu(
        self,
        logits: torch.Tensor,
        st: ThinkGuardReqState,
        candidates: Sequence[int],
    ) -> torch.Tensor:
        """Apply ThinkGuard verify-block biases on CPU for rows [0..W-1] (in-place)."""
        cfg = self.cfg
        if not cfg.enabled:
            return logits
        W = len(candidates)
        assert logits.shape[0] == W
        vocab = logits.shape[-1]

        row_in_think = st.in_think
        row_think_toks = st.think_tokens
        row_last_tok = int(candidates[0]) if W > 0 else st.last_tok
        row_hist = list(st.history)

        for j in range(W):
            if j > 0:
                ctok = int(candidates[j])
                row_last_tok = ctok
                row_hist.append(ctok)
                if ctok == cfg.think_start_id:
                    row_in_think = True
                    row_think_toks = 0
                elif ctok == cfg.think_end_id:
                    row_in_think = False
                    if cfg.dry_reset_on_think_end:
                        row_hist.clear()
                elif row_in_think:
                    row_think_toks += 1

            # 1. Hard budget forcing inside <think>
            if row_in_think and cfg.max_think_budget > 0 and row_think_toks >= cfg.max_think_budget:
                is_nl_b = row_last_tok == cfg.newline_id or row_last_tok == cfg.double_newline_id
                forced = cfg.think_end_id if is_nl_b else cfg.newline_id
                if 0 <= forced < vocab and float(logits[j, forced]) > -1e20:
                    logits[j, forced] = HARD_FORCE_LOGIT
                continue

            # 2. Confidence-gated NoWait + boundary </think> boost (strictly inside <think>)
            if row_in_think and st.in_confidence_region:
                for tid in cfg.reflection_ids:
                    if 0 <= tid < vocab:
                        logits[j, tid] = logits[j, tid] + cfg.reflection_bias
                if (
                    row_last_tok == cfg.newline_id
                    or row_last_tok == cfg.double_newline_id
                ) and 0 <= cfg.think_end_id < vocab:
                    logits[j, cfg.think_end_id] = logits[j, cfg.think_end_id] + cfg.end_think_boost

            # 3. DRY-Spec suffix-extension loop breaker
            dry_active = (cfg.dry_mode == DRY_MODE_ALL) or (
                cfg.dry_mode == DRY_MODE_THINK_ONLY and row_in_think
            )
            if dry_active:
                for tid, pen in self.compute_dry_penalties(row_hist).items():
                    if 0 <= tid < vocab:
                        logits[j, tid] = logits[j, tid] - pen

        return logits


# ---------------------------------------------------------------------------
# Fused Triton GPU Kernels (Zero-Sync, SM120 <25 us/step)
# ---------------------------------------------------------------------------

_KERNELS_BUILT = False
_tg_prefill_bonus_kernel = None
_tg_apply_verify_bias_kernel = None
_tg_entropy_split_kernel = None
_tg_commit_cusum_kernel = None
_tg_draft_mask_kernel = None


def _ensure_kernels() -> None:
    global _KERNELS_BUILT
    global _tg_prefill_bonus_kernel
    global _tg_apply_verify_bias_kernel
    global _tg_entropy_split_kernel
    global _tg_commit_cusum_kernel
    global _tg_draft_mask_kernel
    if _KERNELS_BUILT:
        return

    import triton
    import triton.language as tl

    @triton.jit
    def _prefill_bonus_impl(
        NextTokPtr,
        SlotInThink,
        SlotThinkToks,
        SlotCusumS,
        SlotInConf,
        SlotLastTok,
        PoolInThink,
        PoolInConf,
        DryRing,
        DryLen,
        slot: tl.int32,
        req_pool_idx: tl.int32,
        think_start_id: tl.int32,
        think_end_id: tl.int32,
        DRY_WIN: tl.constexpr,
        RING_MASK: tl.constexpr,
        DRY_RESET_ON_THINK_END: tl.constexpr,
    ):
        tok = tl.load(NextTokPtr).to(tl.int32)
        s64 = slot.to(tl.int64)
        p64 = req_pool_idx.to(tl.int64)
        in_think = tl.load(SlotInThink + s64)
        think_toks = tl.load(SlotThinkToks + s64)
        in_conf = tl.load(SlotInConf + s64)

        if tok == think_start_id:
            in_think = 1
            think_toks = 0
            in_conf = 0
            tl.store(SlotCusumS + s64, 0.0)
        elif tok == think_end_id:
            in_think = 0
            in_conf = 0
        elif in_think != 0:
            think_toks = think_toks + 1

        tl.store(SlotInThink + s64, in_think)
        tl.store(SlotThinkToks + s64, think_toks)
        tl.store(SlotInConf + s64, in_conf)
        tl.store(SlotLastTok + s64, tok)
        tl.store(PoolInThink + p64, in_think)
        tl.store(PoolInConf + p64, in_conf)

        dlen = tl.load(DryLen + s64)
        if (tok == think_end_id) & (DRY_RESET_ON_THINK_END != 0):
            tl.store(DryLen + s64, 0)
        else:
            rpos = (dlen & RING_MASK).to(tl.int64)
            tl.store(DryRing + s64 * DRY_WIN + rpos, tok)
            tl.store(DryLen + s64, dlen + 1)

    @triton.jit
    def _load_seq_vec(
        DryRing,
        Candidates,
        ring_base: tl.int64,
        cand_base: tl.int64,
        dry_len: tl.int32,
        win_n: tl.int32,
        pos_vec,
        valid_mask,
        RING_MASK: tl.constexpr,
    ):
        in_ring = valid_mask & (pos_vec < win_n) & (pos_vec >= 0)
        in_cand = valid_mask & (pos_vec >= win_n)
        ring_idx = ((dry_len - win_n + pos_vec) & RING_MASK).to(tl.int64)
        cand_idx = (pos_vec - win_n + 1).to(tl.int64)
        t_ring = tl.load(DryRing + ring_base + ring_idx, mask=in_ring, other=-1)
        t_cand = tl.load(Candidates + cand_base + cand_idx, mask=in_cand, other=-1).to(tl.int32)
        return tl.where(in_ring, t_ring, tl.where(in_cand, t_cand, -1))

    @triton.jit
    def _load_seq_scalar(
        DryRing,
        Candidates,
        ring_base: tl.int64,
        cand_base: tl.int64,
        dry_len: tl.int32,
        win_n: tl.int32,
        pos: tl.int32,
        RING_MASK: tl.constexpr,
    ):
        in_ring = (pos >= 0) & (pos < win_n)
        in_cand = pos >= win_n
        ridx = ((dry_len - win_n + pos) & RING_MASK).to(tl.int64)
        cidx = (pos - win_n + 1).to(tl.int64)
        t_ring = tl.load(DryRing + ring_base + ridx, mask=in_ring, other=-1)
        t_cand = tl.load(Candidates + cand_base + cidx, mask=in_cand, other=-1).to(tl.int32)
        return tl.where(in_ring, t_ring, tl.where(in_cand, t_cand, -1))

    @triton.jit
    def _apply_verify_bias_impl(
        LogitsPtr,
        logit_row_stride,
        vocab_size: tl.int32,
        ReqPoolIndices,
        PoolToSlot,
        pool_size: tl.int32,
        Candidates,
        W: tl.int32,
        SlotEnabled,
        SlotInThink,
        SlotThinkToks,
        SlotInConf,
        SlotMaxBudget,
        SlotReflBias,
        SlotEndBoost,
        SlotDryMode,
        SlotDryMult,
        SlotLogDryBase,
        SlotDryAllow,
        SlotDryMinOcc,
        SlotDryBreakNl,
        ReflIdsPtr,
        num_refl: tl.int32,
        DryRing,
        DryLen,
        StatsPtr,
        think_start_id: tl.int32,
        think_end_id: tl.int32,
        newline_id: tl.int32,
        double_newline_id: tl.int32,
        DRY_WIN: tl.constexpr,
        RING_MASK: tl.constexpr,
        MAX_REFL: tl.constexpr,
        DRY_MAX_ALLOW_C: tl.constexpr,
        DRY_MAX_EXT_C: tl.constexpr,
        DRY_LONG_BYPASS_C: tl.constexpr,
        DRY_MAX_TGT_C: tl.constexpr,
        DRY_RESET_ON_THINK_END: tl.constexpr,
    ):
        b = tl.program_id(0)
        j = tl.program_id(1)

        pidx = tl.load(ReqPoolIndices + b).to(tl.int64)
        if (pidx < 0) | (pidx >= pool_size):
            return
        slot = tl.load(PoolToSlot + pidx)
        if slot < 0:
            return
        s64 = slot.to(tl.int64)
        if tl.load(SlotEnabled + s64) == 0:
            return

        row_in_think = tl.load(SlotInThink + s64)
        row_think_toks = tl.load(SlotThinkToks + s64)
        in_conf = tl.load(SlotInConf + s64)
        cand_base = b.to(tl.int64) * W
        row_last_tok = tl.load(Candidates + cand_base).to(tl.int32)
        saw_think_end = tl.full((), 0, tl.int32)
        post_end_step = tl.full((), 0, tl.int32)

        # Advance per-row state across speculative prefix candidates[b, 1..j]
        for step in range(1, 32):
            if step <= j:
                ctok = tl.load(Candidates + cand_base + step).to(tl.int32)
                row_last_tok = ctok
                if ctok == think_start_id:
                    row_in_think = 1
                    row_think_toks = 0
                    in_conf = 0
                elif ctok == think_end_id:
                    row_in_think = 0
                    in_conf = 0
                    saw_think_end = tl.full((), 1, tl.int32)
                    post_end_step = tl.full((), step, tl.int32)
                elif row_in_think != 0:
                    row_think_toks = row_think_toks + 1

        row_ptr = LogitsPtr + (b.to(tl.int64) * W + j.to(tl.int64)) * logit_row_stride

        # 1. Hard thinking budget forcing (strictly inside <think>)
        max_budget = tl.load(SlotMaxBudget + s64)
        is_nl_boundary = (row_last_tok == newline_id) | (row_last_tok == double_newline_id)
        if (row_in_think != 0) & (max_budget > 0) & (row_think_toks >= max_budget):
            forced = tl.where(is_nl_boundary, think_end_id, newline_id)
            if (forced >= 0) & (forced < vocab_size):
                cur = tl.load(row_ptr + forced.to(tl.int64)).to(tl.float32)
                if cur > -1e20:
                    fval = tl.full((), 10000.0, tl.float32).to(LogitsPtr.dtype.element_ty)
                    tl.store(row_ptr + forced.to(tl.int64), fval)
                    tl.atomic_add(StatsPtr + 3, 1)
            return

        # 2. Confidence-gated NoWait + newline/paragraph </think> boost (strictly inside <think>)
        if (row_in_think != 0) & (in_conf != 0):
            refl_bias = tl.load(SlotReflBias + s64)
            roffs = tl.arange(0, MAX_REFL)
            rmask = roffs < num_refl
            rids = tl.load(ReflIdsPtr + roffs, mask=rmask, other=-1)
            vmask = rmask & (rids >= 0) & (rids < vocab_size)
            cur_r = tl.load(row_ptr + rids.to(tl.int64), mask=vmask, other=0.0).to(tl.float32)
            tl.store(
                row_ptr + rids.to(tl.int64),
                (cur_r + refl_bias).to(LogitsPtr.dtype.element_ty),
                mask=vmask,
            )
            if is_nl_boundary:
                end_boost = tl.load(SlotEndBoost + s64)
                if (think_end_id >= 0) & (think_end_id < vocab_size):
                    cur_e = tl.load(row_ptr + think_end_id.to(tl.int64)).to(tl.float32)
                    tl.store(
                        row_ptr + think_end_id.to(tl.int64),
                        (cur_e + end_boost).to(LogitsPtr.dtype.element_ty),
                    )
            tl.atomic_add(StatsPtr + 1, 1)

        # 3. DRY-Spec suffix-extension loop breaker (arXiv:2608.22761)
        dry_mode = tl.load(SlotDryMode + s64)
        dry_active = (dry_mode == 2) | ((dry_mode == 1) & (row_in_think != 0))
        if dry_active == 0:
            return
        dry_break_nl = tl.load(SlotDryBreakNl + s64)
        if (dry_break_nl != 0) & (is_nl_boundary != 0):
            return

        dry_len = tl.load(DryLen + s64)
        dry_allow = tl.minimum(tl.maximum(tl.load(SlotDryAllow + s64), 1), DRY_MAX_ALLOW_C)
        dry_min_occ = tl.maximum(tl.load(SlotDryMinOcc + s64), 1)
        win_n = tl.minimum(dry_len, DRY_WIN)
        total_n = win_n + j
        min_start = tl.where(
            (DRY_RESET_ON_THINK_END != 0) & (saw_think_end != 0),
            win_n + post_end_step,
            0,
        )
        avail_n = total_n - min_start
        if avail_n < dry_allow + 1:
            return

        ring_base = s64 * DRY_WIN
        n_eff = tl.minimum(avail_n, DRY_WIN)
        start = total_n - n_eff
        offs = tl.arange(0, DRY_WIN)
        pos_vec = start + offs
        in_win = offs < (n_eff - 1)

        seq_cur = _load_seq_vec(
            DryRing, Candidates, ring_base, cand_base, dry_len, win_n, pos_vec, in_win, RING_MASK
        )
        seq_next = _load_seq_vec(
            DryRing, Candidates, ring_base, cand_base, dry_len, win_n, pos_vec + 1, in_win, RING_MASK
        )

        # Fast d=0 match check (never penalize </think>; optionally break on newlines)
        nl_next_ok = (dry_break_nl == 0) | ((seq_next != newline_id) & (seq_next != double_newline_id))
        cand = (
            in_win
            & (seq_cur == row_last_tok)
            & nl_next_ok
            & (seq_next != think_end_id)
            & (seq_next >= 0)
            & (seq_next < vocab_size)
        )
        if tl.sum(cand.to(tl.int32), axis=0) == 0:
            return

        # Required suffix checks for d = 1 .. dry_allow - 1 (bounded by DRY_MAX_ALLOW_C; no return inside for)
        ok_dry = tl.full((), 1, tl.int32)
        for d in range(1, DRY_MAX_ALLOW_C):
            if (d < dry_allow) & (ok_dry != 0):
                t_tail = _load_seq_scalar(
                    DryRing, Candidates, ring_base, cand_base, dry_len, win_n, total_n - 1 - d, RING_MASK
                )
                hit_nl = (dry_break_nl != 0) & ((t_tail == newline_id) | (t_tail == double_newline_id))
                if hit_nl != 0:
                    ok_dry = tl.full((), 0, tl.int32)
                else:
                    p_prev = pos_vec - d
                    m_prev = cand & (p_prev >= start)
                    s_prev = _load_seq_vec(
                        DryRing, Candidates, ring_base, cand_base, dry_len, win_n, p_prev, m_prev, RING_MASK
                    )
                    cand = m_prev & (s_prev == t_tail)
                    if tl.sum(cand.to(tl.int32), axis=0) == 0:
                        ok_dry = tl.full((), 0, tl.int32)

        if ok_dry == 0:
            return

        # Backward extension for matching positions (exact match_len up to DRY_MAX_EXT_C)
        mlen = tl.where(cand, dry_allow, 0)
        ext = cand
        stop_ext = tl.full((), 0, tl.int32)
        for d in range(1, DRY_MAX_EXT_C):
            if (d >= dry_allow) & (stop_ext == 0):
                if (total_n - 1 - d < start) | (tl.sum(ext.to(tl.int32), axis=0) == 0):
                    stop_ext = tl.full((), 1, tl.int32)
                else:
                    t_tail = _load_seq_scalar(
                        DryRing, Candidates, ring_base, cand_base, dry_len, win_n, total_n - 1 - d, RING_MASK
                    )
                    hit_nl = (dry_break_nl != 0) & ((t_tail == newline_id) | (t_tail == double_newline_id))
                    if hit_nl != 0:
                        stop_ext = tl.full((), 1, tl.int32)
                    else:
                        p_prev = pos_vec - d
                        m_prev = ext & (p_prev >= start)
                        s_prev = _load_seq_vec(
                            DryRing, Candidates, ring_base, cand_base, dry_len, win_n, p_prev, m_prev, RING_MASK
                        )
                        ext = m_prev & (s_prev == t_tail)
                        mlen = tl.where(ext, d + 1, mlen)

        # Deduplicate by target_tok and apply max(match_len) penalty ONCE per target_tok
        # Gate by occ_cnt >= dry_min_occ OR best_m >= DRY_LONG_BYPASS_C to prevent math/code false positives
        dry_mult = tl.load(SlotDryMult + s64)
        log_base = tl.load(SlotLogDryBase + s64)
        rem = cand
        for _ in range(DRY_MAX_TGT_C):
            if tl.sum(rem.to(tl.int32), axis=0) > 0:
                first_off = tl.min(tl.where(rem, offs, DRY_WIN), axis=0)
                target_tok = tl.sum(tl.where(offs == first_off, seq_next, 0), axis=0)
                same = rem & (seq_next == target_tok)
                occ_cnt = tl.sum(same.to(tl.int32), axis=0)
                best_m = tl.max(tl.where(same, mlen, 0), axis=0)
                if (occ_cnt >= dry_min_occ) | (best_m >= DRY_LONG_BYPASS_C):
                    pen = dry_mult * tl.exp((best_m - dry_allow).to(tl.float32) * log_base)
                    pen = tl.minimum(pen, 1000.0)
                    cur_v = tl.load(row_ptr + target_tok.to(tl.int64)).to(tl.float32)
                    tl.store(
                        row_ptr + target_tok.to(tl.int64),
                        (cur_v - pen).to(LogitsPtr.dtype.element_ty),
                    )
                    tl.atomic_add(StatsPtr + 2, 1)
                rem = rem & (~same)

    @triton.jit
    def _entropy_split_impl(
        LogitsPtr,
        logit_row_stride,
        vocab_size: tl.int32,
        ReqPoolIndices,
        PoolToSlot,
        pool_size: tl.int32,
        AcceptIndex,
        accept_idx_stride: tl.int32,
        AcceptLens,
        SlotEnabled,
        SlotInThink,
        SlotThinkToks,
        SlotInConf,
        SlotMinThink,
        OutMax,
        OutSum,
        OutEnt,
        max_w: tl.int32,
        NUM_SPLITS: tl.constexpr,
        BLOCK_V: tl.constexpr,
        TRACE_ALL: tl.constexpr,
    ):
        b = tl.program_id(0)
        j = tl.program_id(1)
        s = tl.program_id(2)

        acc_len = tl.load(AcceptLens + b)
        if j >= acc_len:
            return
        pidx = tl.load(ReqPoolIndices + b).to(tl.int64)
        if (pidx < 0) | (pidx >= pool_size):
            return
        slot = tl.load(PoolToSlot + pidx)
        if slot < 0:
            return
        s64 = slot.to(tl.int64)
        if tl.load(SlotEnabled + s64) == 0:
            return
        if tl.load(SlotInThink + s64) == 0:
            return
        if not TRACE_ALL:
            if tl.load(SlotInConf + s64) != 0:
                return
            think_toks = tl.load(SlotThinkToks + s64)
            min_think = tl.load(SlotMinThink + s64)
            if think_toks + acc_len < min_think:
                return

        row_idx = tl.load(AcceptIndex + b.to(tl.int64) * accept_idx_stride + j).to(tl.int64)
        if row_idx < 0:
            return

        chunk = (vocab_size + NUM_SPLITS - 1) // NUM_SPLITS
        v_start = s * chunk
        v_end = tl.minimum(v_start + chunk, vocab_size)

        # Online 1-pass (m, l, e) reduction over [v_start, v_end)
        m_acc = tl.full((), -1e30, tl.float32)
        l_acc = tl.full((), 0.0, tl.float32)
        e_acc = tl.full((), 0.0, tl.float32)

        row_ptr = LogitsPtr + row_idx * logit_row_stride
        offs_base = tl.arange(0, BLOCK_V)

        v = v_start
        while v < v_end:
            offs = v + offs_base
            mask = offs < v_end
            x = tl.load(row_ptr + offs.to(tl.int64), mask=mask, other=-1e30).to(tl.float32)
            valid = mask & (x > -1e20) & (x == x)
            x_safe = tl.where(valid, x, -1e30)
            m_blk = tl.max(x_safe, axis=0)
            if m_blk > -1e20:
                m_new = tl.maximum(m_acc, m_blk)
                if l_acc > 0.0:
                    scale_old = tl.exp(m_acc - m_new)
                    e_acc = scale_old * (e_acc + (m_acc - m_new) * l_acc)
                    l_acc = scale_old * l_acc
                diff = tl.where(valid, x - m_new, 0.0)
                w = tl.where(valid, tl.exp(diff), 0.0)
                l_acc = l_acc + tl.sum(w, axis=0)
                e_acc = e_acc + tl.sum(diff * w, axis=0)
                m_acc = m_new
            v += BLOCK_V

        out_off = (b.to(tl.int64) * max_w + j.to(tl.int64)) * NUM_SPLITS + s.to(tl.int64)
        tl.store(OutMax + out_off, m_acc)
        tl.store(OutSum + out_off, l_acc)
        tl.store(OutEnt + out_off, e_acc)

    @triton.jit
    def _commit_cusum_impl(
        ReqPoolIndices,
        PoolToSlot,
        pool_size: tl.int32,
        Predict,
        AcceptIndex,
        accept_idx_stride: tl.int32,
        AcceptLens,
        SlotEnabled,
        SlotInThink,
        SlotThinkToks,
        SlotCusumS,
        SlotInConf,
        SlotLastTok,
        SlotMuRef,
        SlotDriftK,
        SlotCusumH,
        SlotMinThink,
        PoolInThink,
        PoolInConf,
        DryRing,
        DryLen,
        InMax,
        InSum,
        InEnt,
        StatsPtr,
        TraceBuf,
        TraceIdx,
        max_w: tl.int32,
        think_start_id: tl.int32,
        think_end_id: tl.int32,
        DRY_WIN: tl.constexpr,
        RING_MASK: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        TRACE_CAP: tl.constexpr,
        DRY_RESET_ON_THINK_END: tl.constexpr,
    ):
        b = tl.program_id(0)
        pidx = tl.load(ReqPoolIndices + b).to(tl.int64)
        if (pidx < 0) | (pidx >= pool_size):
            return
        slot = tl.load(PoolToSlot + pidx)
        if slot < 0:
            return
        s64 = slot.to(tl.int64)
        enabled = tl.load(SlotEnabled + s64)

        acc_len = tl.load(AcceptLens + b)
        in_think = tl.load(SlotInThink + s64)
        think_toks = tl.load(SlotThinkToks + s64)
        cusum_s = tl.load(SlotCusumS + s64)
        in_conf = tl.load(SlotInConf + s64)
        last_tok = tl.load(SlotLastTok + s64)

        if enabled == 0:
            # Lightweight <think> tracking path (e.g. standalone ASC-Think)
            for j in range(32):
                if j < acc_len:
                    row_idx = tl.load(AcceptIndex + b.to(tl.int64) * accept_idx_stride + j).to(tl.int64)
                    if row_idx >= 0:
                        tok = tl.load(Predict + row_idx).to(tl.int32)
                        last_tok = tok
                        if tok == think_start_id:
                            in_think = 1
                            think_toks = 0
                        elif tok == think_end_id:
                            in_think = 0
                        elif in_think != 0:
                            think_toks = think_toks + 1
            tl.store(SlotInThink + s64, in_think)
            tl.store(SlotThinkToks + s64, think_toks)
            tl.store(SlotLastTok + s64, last_tok)
            tl.store(PoolInThink + pidx, in_think)
        else:
            mu_ref = tl.load(SlotMuRef + s64)
            drift_k = tl.load(SlotDriftK + s64)
            cusum_h = tl.load(SlotCusumH + s64)
            min_think = tl.load(SlotMinThink + s64)
            dlen = tl.load(DryLen + s64)

            had_entropy_pass = (in_think != 0) & (
                (TRACE_CAP > 0) | ((in_conf == 0) & (think_toks + acc_len >= min_think))
            )

            soffs = tl.arange(0, NUM_SPLITS)
            ring_base = s64 * DRY_WIN

            for j in range(32):
                if j < acc_len:
                    row_idx = tl.load(AcceptIndex + b.to(tl.int64) * accept_idx_stride + j).to(tl.int64)
                    if row_idx >= 0:
                        tok = tl.load(Predict + row_idx).to(tl.int32)
                        last_tok = tok

                        if (tok == think_end_id) & (DRY_RESET_ON_THINK_END != 0):
                            dlen = 0
                        else:
                            rpos = (dlen & RING_MASK).to(tl.int64)
                            tl.store(DryRing + ring_base + rpos, tok)
                            dlen = dlen + 1

                        if tok == think_start_id:
                            in_think = 1
                            think_toks = 0
                            cusum_s = 0.0
                            in_conf = 0
                        elif tok == think_end_id:
                            in_think = 0
                            in_conf = 0
                        elif in_think != 0:
                            think_toks = think_toks + 1
                            tl.atomic_add(StatsPtr + 4, 1)
                            need_h = had_entropy_pass & (
                                (TRACE_CAP > 0) | ((in_conf == 0) & (think_toks >= min_think))
                            )
                            if need_h:
                                e_base = (b.to(tl.int64) * max_w + j) * NUM_SPLITS
                                ms = tl.load(InMax + e_base + soffs)
                                ls = tl.load(InSum + e_base + soffs)
                                es = tl.load(InEnt + e_base + soffs)
                                valid_s = ls > 0.0
                                m_glob = tl.max(tl.where(valid_s, ms, -1e30), axis=0)
                                ws = tl.where(valid_s, tl.exp(ms - m_glob), 0.0)
                                z_glob = tl.sum(ws * ls, axis=0)
                                num = tl.sum(ws * (es + (ms - m_glob) * ls), axis=0)
                                h_val = tl.where(z_glob > 1e-30, tl.log(tl.maximum(z_glob, 1e-30)) - num / tl.maximum(z_glob, 1e-30), 0.0)
                                h_val = tl.maximum(h_val, 0.0)
                                if (in_conf == 0) & (think_toks >= min_think):
                                    delta = (mu_ref - h_val) - drift_k
                                    cusum_s = tl.maximum(0.0, cusum_s + delta)
                                    if cusum_s >= cusum_h:
                                        in_conf = 1
                                        tl.atomic_add(StatsPtr + 0, 1)
                                if TRACE_CAP > 0:
                                    tpos = tl.atomic_add(TraceIdx, 1)
                                    if tpos < TRACE_CAP:
                                        tb = tpos.to(tl.int64) * 4
                                        tl.store(TraceBuf + tb + 0, think_toks.to(tl.float32))
                                        tl.store(TraceBuf + tb + 1, tok.to(tl.float32))
                                        tl.store(TraceBuf + tb + 2, h_val)
                                        tl.store(TraceBuf + tb + 3, cusum_s)

            tl.store(SlotInThink + s64, in_think)
            tl.store(SlotThinkToks + s64, think_toks)
            tl.store(SlotCusumS + s64, cusum_s)
            tl.store(SlotInConf + s64, in_conf)
            tl.store(SlotLastTok + s64, last_tok)
            tl.store(DryLen + s64, dlen)
            tl.store(PoolInThink + pidx, in_think)
            tl.store(PoolInConf + pidx, in_conf)

    @triton.jit
    def _draft_mask_impl(
        LogitsPtr,
        logit_row_stride,
        vocab_size: tl.int32,
        ReqPoolIndices,
        PoolToSlot,
        pool_size: tl.int32,
        PoolInThink,
        PoolInConf,
        SlotReflBias,
        HotReflIds,
        num_hot_refl: tl.int32,
        MAX_REFL: tl.constexpr,
    ):
        b = tl.program_id(0)
        pidx = tl.load(ReqPoolIndices + b).to(tl.int64)
        if (pidx < 0) | (pidx >= pool_size):
            return
        in_think = tl.load(PoolInThink + pidx)
        in_conf = tl.load(PoolInConf + pidx)
        if (in_think == 0) | (in_conf == 0):
            return
        slot = tl.load(PoolToSlot + pidx)
        if slot < 0:
            return
        refl_bias = tl.load(SlotReflBias + slot.to(tl.int64))
        roffs = tl.arange(0, MAX_REFL)
        rmask = roffs < num_hot_refl
        hids = tl.load(HotReflIds + roffs, mask=rmask, other=-1)
        vmask = rmask & (hids >= 0) & (hids < vocab_size)
        row_ptr = LogitsPtr + b.to(tl.int64) * logit_row_stride
        cur = tl.load(row_ptr + hids.to(tl.int64), mask=vmask, other=0.0).to(tl.float32)
        tl.store(
            row_ptr + hids.to(tl.int64),
            (cur + refl_bias).to(LogitsPtr.dtype.element_ty),
            mask=vmask,
        )

    _tg_prefill_bonus_kernel = _prefill_bonus_impl
    _tg_apply_verify_bias_kernel = _apply_verify_bias_impl
    _tg_entropy_split_kernel = _entropy_split_impl
    _tg_commit_cusum_kernel = _commit_cusum_impl
    _tg_draft_mask_kernel = _draft_mask_impl
    _KERNELS_BUILT = True


# ---------------------------------------------------------------------------
# Persistent Zero-Sync GPU Engine Attached to EagleDraftWorker
# ---------------------------------------------------------------------------

class ThinkGuardGPUEngine:
    """Zero-sync GPU ThinkGuard-CUSUM + DRY-Spec engine attached to EagleDraftWorker."""

    def __init__(
        self,
        *,
        device: Any,
        vocab_size: int,
        req_pool_size: int,
        max_slots: int = 16,
        cfg: Optional[ThinkGuardConfig] = None,
        hot_token_id: Optional[torch.Tensor] = None,
        max_batch_size: int = 16,
        max_verify_width: int = 32,
    ) -> None:
        _ensure_kernels()
        self.device = device
        self.vocab_size = int(vocab_size)
        self.req_pool_size = int(req_pool_size)
        self.max_slots = max(int(max_slots), 8)
        self.cfg = cfg if cfg is not None else think_guard_config_from_env()
        self.draft_mask_enabled = bool(self.cfg.draft_mask_enabled)
        self.trace_out_path = os.environ.get("SGLANG_THINK_GUARD_TRACE_OUT", "").strip()
        self.trace_enabled = bool(self.cfg.trace_enabled or self.trace_out_path)
        self._max_bs = max(int(max_batch_size), 16)
        self._max_w = max(int(max_verify_width), 32)
        self._trace_cap = 65536 if self.trace_enabled else 0

        with torch.device(device):
            self.pool_to_slot = torch.full((self.req_pool_size,), -1, dtype=torch.int32)
            # Fixed-address pool-indexed flags shared with draft CUDA graphs & ASC-Think
            self.pool_in_think = torch.zeros((self.req_pool_size,), dtype=torch.int32)
            self.pool_in_conf = torch.zeros((self.req_pool_size,), dtype=torch.int32)

            self.slot_enabled = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.slot_in_think = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.slot_think_toks = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.slot_cusum_s = torch.zeros((self.max_slots,), dtype=torch.float32)
            self.slot_in_conf = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.slot_last_tok = torch.full((self.max_slots,), -1, dtype=torch.int32)

            self.slot_mu_ref = torch.full((self.max_slots,), self.cfg.mu_ref, dtype=torch.float32)
            self.slot_drift_k = torch.full((self.max_slots,), self.cfg.drift_k, dtype=torch.float32)
            self.slot_cusum_h = torch.full((self.max_slots,), self.cfg.cusum_h, dtype=torch.float32)
            self.slot_min_think = torch.full(
                (self.max_slots,), self.cfg.min_think_tokens, dtype=torch.int32
            )
            self.slot_max_budget = torch.full(
                (self.max_slots,), self.cfg.max_think_budget, dtype=torch.int32
            )
            self.slot_refl_bias = torch.full(
                (self.max_slots,), self.cfg.reflection_bias, dtype=torch.float32
            )
            self.slot_end_boost = torch.full(
                (self.max_slots,), self.cfg.end_think_boost, dtype=torch.float32
            )
            self.slot_dry_mode = torch.full(
                (self.max_slots,), self.cfg.dry_mode, dtype=torch.int32
            )
            self.slot_dry_mult = torch.full(
                (self.max_slots,), self.cfg.dry_multiplier, dtype=torch.float32
            )
            self.slot_log_dry_base = torch.full(
                (self.max_slots,), math.log(max(self.cfg.dry_base, 1.0001)), dtype=torch.float32
            )
            self.slot_dry_allow = torch.full(
                (self.max_slots,), self.cfg.dry_allowed_length, dtype=torch.int32
            )
            self.slot_dry_min_occ = torch.full(
                (self.max_slots,), self.cfg.dry_min_occurrences, dtype=torch.int32
            )
            self.slot_dry_break_nl = torch.full(
                (self.max_slots,), 1 if self.cfg.dry_break_newline else 0, dtype=torch.int32
            )

            self.dry_window = 1 << (max(512, min(4096, int(self.cfg.dry_window))) - 1).bit_length()
            self.dry_ring_mask = self.dry_window - 1
            self.dry_ring = torch.full((self.max_slots, self.dry_window), -1, dtype=torch.int32)
            self.dry_len = torch.zeros((self.max_slots,), dtype=torch.int32)

            # Split-V entropy scratch (< 128 KB)
            self._ent_max = torch.empty(
                (self._max_bs, self._max_w, ENTROPY_NUM_SPLITS), dtype=torch.float32
            )
            self._ent_sum = torch.empty(
                (self._max_bs, self._max_w, ENTROPY_NUM_SPLITS), dtype=torch.float32
            )
            self._ent_val = torch.empty(
                (self._max_bs, self._max_w, ENTROPY_NUM_SPLITS), dtype=torch.float32
            )

            # Stats[0..4]: cusum_triggers, bias_rows, dry_hits, budget_hits, think_tokens
            self.stats = torch.zeros((5,), dtype=torch.int32)
            self._trace_buf = torch.zeros((max(self._trace_cap, 1) * 4,), dtype=torch.float32)
            self._trace_idx = torch.zeros((1,), dtype=torch.int32)

            refl_list = [int(t) for t in self.cfg.reflection_ids[:MAX_REFLECTION_IDS] if 0 <= int(t) < self.vocab_size]
            self.num_refl = len(refl_list)
            refl_padded = refl_list + [-1] * (MAX_REFLECTION_IDS - self.num_refl)
            self.refl_ids = torch.tensor(refl_padded, dtype=torch.int32)

            self.hot_refl_ids = torch.full((MAX_REFLECTION_IDS,), -1, dtype=torch.int32)
            self.num_hot_refl = 0

        self.update_hot_token_map(hot_token_id)

        # Pre-warm CUDA-graph draft mask kernel outside stream capture (both int32/int64 pool indices)
        if self.draft_mask_enabled and str(device).startswith("cuda"):
            for _idt in (torch.int32, torch.int64):
                _dummy_p = torch.zeros((1,), dtype=_idt, device=device)
                for _dt in (torch.bfloat16, torch.float32):
                    _dummy_l = torch.zeros((1, 64), dtype=_dt, device=device)
                    self.apply_draft_mask(_dummy_l, _dummy_p)

        # Host bookkeeping (keyed by req.rid)
        self._rid_to_slot: Dict[object, int] = {}
        self._slot_to_rid: List[Optional[object]] = [None] * self.max_slots
        self._slot_to_pool_idx: List[int] = [-1] * self.max_slots
        self._slot_active_flag: List[bool] = [False] * self.max_slots
        self._slot_dry_mode_host: List[int] = [DRY_MODE_OFF] * self.max_slots
        self._active_enabled_count: int = 0
        self._shared_with_asc: bool = False
        self._next_slot: int = 0

        logger.info(
            "[hb-v5-think-guard] ThinkGuardGPUEngine active: env_enabled=%s slots=%d "
            "think=(%d,%d,nl=%d) cusum=(mu=%.3f,k=%.3f,h=%.2f,min=%d,budget=%d) "
            "dry=(mode=%d,win=%d,mult=%.2f,base=%.2f,allow=%d,min_occ=%d,long_bypass=%d,seed_prompt=%s,reset_te=%s,break_nl=%s) "
            "refl=%d draft_mask=%s",
            self.cfg.enabled,
            self.max_slots,
            self.cfg.think_start_id,
            self.cfg.think_end_id,
            self.cfg.newline_id,
            self.cfg.mu_ref,
            self.cfg.drift_k,
            self.cfg.cusum_h,
            self.cfg.min_think_tokens,
            self.cfg.max_think_budget,
            self.cfg.dry_mode,
            self.dry_window,
            self.cfg.dry_multiplier,
            self.cfg.dry_base,
            self.cfg.dry_allowed_length,
            self.cfg.dry_min_occurrences,
            self.cfg.dry_long_bypass,
            self.cfg.dry_seed_prompt,
            self.cfg.dry_reset_on_think_end,
            self.cfg.dry_break_newline,
            self.num_refl,
            self.draft_mask_enabled,
        )

    @property
    def has_active_slots(self) -> bool:
        return self._active_enabled_count > 0

    def update_hot_token_map(self, hot_token_id: Optional[torch.Tensor]) -> None:
        """Map target reflection IDs into draft hot-vocab space for draft-side masking."""
        refl_list = [int(t) for t in self.cfg.reflection_ids[:MAX_REFLECTION_IDS] if 0 <= int(t) < self.vocab_size]
        if hot_token_id is None:
            hot_ids = refl_list
        else:
            ht_cpu = hot_token_id.detach().cpu().tolist()
            inv = {int(tid): idx for idx, tid in enumerate(ht_cpu)}
            hot_ids = [inv[t] for t in refl_list if t in inv]
        self.num_hot_refl = min(len(hot_ids), MAX_REFLECTION_IDS)
        padded = hot_ids[:MAX_REFLECTION_IDS] + [-1] * (MAX_REFLECTION_IDS - self.num_hot_refl)
        _pin = str(self.device).startswith("cuda") and torch.cuda.is_available()
        self.hot_refl_ids.copy_(
            torch.tensor(padded, dtype=torch.int32, pin_memory=_pin), non_blocking=True
        )

    def clear(self) -> None:
        if self.trace_out_path:
            try:
                cnt = min(int(self._trace_idx.item()), self._trace_cap)
                if cnt > 0:
                    data = self._trace_buf[: cnt * 4].detach().cpu().reshape(cnt, 4)
                    from pathlib import Path

                    p = Path(self.trace_out_path)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {"trace": data, "stats": self.get_stats_dict()},
                        str(p),
                    )
                    logger.info(
                        "[hb-v5-think-guard] dumped %d entropy trace rows to %s (stats=%s)",
                        cnt,
                        self.trace_out_path,
                        self.get_stats_dict(),
                    )
                    # One-shot calibration dump: switch off full tracing for production runs
                    self.trace_out_path = ""
                    self.trace_enabled = False
                    self._trace_cap = 0
            except Exception:
                logger.exception("[hb-v5-think-guard] failed dumping entropy trace")
            self._trace_idx.zero_()
        elif os.environ.get("SGLANG_THINK_GUARD_LOG_STATS", "0") == "1":
            logger.info("[hb-v5-think-guard] stats=%s", self.get_stats_dict())
        self.pool_to_slot.fill_(-1)
        self.pool_in_think.zero_()
        self.pool_in_conf.zero_()
        self.slot_enabled.zero_()
        self.slot_in_think.zero_()
        self.slot_think_toks.zero_()
        self.slot_cusum_s.zero_()
        self.slot_in_conf.zero_()
        self.slot_last_tok.fill_(-1)
        self.dry_len.zero_()
        self._rid_to_slot.clear()
        self._slot_to_rid = [None] * self.max_slots
        self._slot_to_pool_idx = [-1] * self.max_slots
        self._slot_active_flag = [False] * self.max_slots
        self._slot_dry_mode_host = [DRY_MODE_OFF] * self.max_slots
        self._active_enabled_count = 0

    def _alloc_slot(self, rid: object, req_pool_idx: int) -> int:
        existing = self._rid_to_slot.get(rid)
        if existing is not None:
            old_pidx = self._slot_to_pool_idx[existing]
            if old_pidx != req_pool_idx and 0 <= old_pidx < self.req_pool_size:
                self.pool_to_slot[old_pidx : old_pidx + 1].fill_(-1)
                self.pool_in_think[old_pidx : old_pidx + 1].fill_(0)
                self.pool_in_conf[old_pidx : old_pidx + 1].fill_(0)
            self._slot_to_pool_idx[existing] = req_pool_idx
            if 0 <= req_pool_idx < self.req_pool_size:
                self.pool_to_slot[req_pool_idx : req_pool_idx + 1].fill_(existing)
            return existing

        slot = None
        for offset in range(self.max_slots):
            cand = (self._next_slot + offset) % self.max_slots
            if self._slot_to_rid[cand] is None:
                slot = cand
                break
        if slot is None:
            slot = self._next_slot
        self._next_slot = (slot + 1) % self.max_slots
        evicted_rid = self._slot_to_rid[slot]
        if evicted_rid is not None:
            self._rid_to_slot.pop(evicted_rid, None)
        if self._slot_active_flag[slot]:
            self._slot_active_flag[slot] = False
            self._active_enabled_count = max(0, self._active_enabled_count - 1)
        evicted_pidx = self._slot_to_pool_idx[slot]
        if 0 <= evicted_pidx < self.req_pool_size:
            self.pool_to_slot[evicted_pidx : evicted_pidx + 1].fill_(-1)
            self.pool_in_think[evicted_pidx : evicted_pidx + 1].fill_(0)
            self.pool_in_conf[evicted_pidx : evicted_pidx + 1].fill_(0)

        self._rid_to_slot[rid] = slot
        self._slot_to_rid[slot] = rid
        self._slot_to_pool_idx[slot] = req_pool_idx
        if 0 <= req_pool_idx < self.req_pool_size:
            self.pool_to_slot[req_pool_idx : req_pool_idx + 1].fill_(slot)
        return slot

    def seed_prefill(self, batch: Any, next_token_ids: torch.Tensor) -> None:
        """Seed per-request ThinkGuard state & pool_in_think on GPU (zero D2H sync)."""
        if batch.forward_mode.is_idle():
            return
        chunked_req = getattr(batch, "chunked_req", None)
        for i, req in enumerate(batch.reqs):
            pidx = getattr(req, "req_pool_idx", None)
            if pidx is None or not (0 <= pidx < self.req_pool_size):
                continue
            # Keep engine delimiter IDs synchronized with tokenizer-resolved IDs on Req
            req_ts = getattr(req, "think_start_token_id", None)
            req_te = getattr(req, "think_end_token_id", None)
            req_nl = getattr(req, "newline_token_id", None)
            if isinstance(req_ts, int) and req_ts >= 0:
                self.cfg.think_start_id = req_ts
            if isinstance(req_te, int) and req_te >= 0:
                self.cfg.think_end_id = req_te
            if isinstance(req_nl, int) and req_nl >= 0:
                self.cfg.newline_id = req_nl
            sp = getattr(req, "sampling_params", None)
            cp = getattr(sp, "custom_params", None) if sp is not None else None
            rcfg = parse_req_think_guard_config(self.cfg, cp)

            if getattr(req, "_hb_tg_seeded_engine", None) is not self:
                combined = list(req.origin_input_ids) + list(req.output_ids)
                in_think, think_toks, last_tok = open_thinking_state_from_ids(
                    combined, rcfg.think_start_id, rcfg.think_end_id
                )
                # Zero-overhead fast-skip for explicitly non-thinking prompts (e.g.
                # Qwen3.8 enable_thinking=False ending with <think>\n\n</think>\n\n)
                # when DRY is scoped to <think> only: 0 GPU launches & bit-exact!
                closed_non_think = (
                    (not in_think)
                    and rcfg.dry_mode != DRY_MODE_ALL
                    and prompt_has_closed_thinking(
                        combined, rcfg.think_start_id, rcfg.think_end_id
                    )
                )
                eff_enabled = bool(rcfg.enabled and not closed_non_think)
                if not eff_enabled and not self._shared_with_asc:
                    self.pool_to_slot[pidx : pidx + 1].fill_(-1)
                    self.pool_in_think[pidx : pidx + 1].fill_(0)
                    self.pool_in_conf[pidx : pidx + 1].fill_(0)
                    req._hb_tg_seeded_engine = self
                    continue

                slot = self._alloc_slot(req.rid, pidx)
                self._slot_dry_mode_host[slot] = rcfg.dry_mode

                # Track active enabled slot count for zero-overhead fast skip
                was_active = self._slot_active_flag[slot]
                if eff_enabled and not was_active:
                    self._slot_active_flag[slot] = True
                    self._active_enabled_count += 1
                elif (not eff_enabled) and was_active:
                    self._slot_active_flag[slot] = False
                    self._active_enabled_count = max(0, self._active_enabled_count - 1)

                self.slot_enabled[slot : slot + 1].fill_(1 if eff_enabled else 0)
                self.slot_in_think[slot : slot + 1].fill_(1 if in_think else 0)
                self.slot_think_toks[slot : slot + 1].fill_(think_toks)
                self.slot_cusum_s[slot : slot + 1].fill_(0.0)
                self.slot_in_conf[slot : slot + 1].fill_(0)
                self.slot_last_tok[slot : slot + 1].fill_(last_tok)
                self.pool_in_think[pidx : pidx + 1].fill_(1 if in_think else 0)
                self.pool_in_conf[pidx : pidx + 1].fill_(0)

                self.slot_mu_ref[slot : slot + 1].fill_(rcfg.mu_ref)
                self.slot_drift_k[slot : slot + 1].fill_(rcfg.drift_k)
                self.slot_cusum_h[slot : slot + 1].fill_(rcfg.cusum_h)
                self.slot_min_think[slot : slot + 1].fill_(rcfg.min_think_tokens)
                self.slot_max_budget[slot : slot + 1].fill_(rcfg.max_think_budget)
                self.slot_refl_bias[slot : slot + 1].fill_(rcfg.reflection_bias)
                self.slot_end_boost[slot : slot + 1].fill_(rcfg.end_think_boost)
                self.slot_dry_mode[slot : slot + 1].fill_(rcfg.dry_mode)
                self.slot_dry_mult[slot : slot + 1].fill_(rcfg.dry_multiplier)
                self.slot_log_dry_base[slot : slot + 1].fill_(
                    math.log(max(rcfg.dry_base, 1.0001))
                )
                self.slot_dry_allow[slot : slot + 1].fill_(rcfg.dry_allowed_length)
                self.slot_dry_min_occ[slot : slot + 1].fill_(rcfg.dry_min_occurrences)
                self.slot_dry_break_nl[slot : slot + 1].fill_(
                    1 if rcfg.dry_break_newline else 0
                )

                seed_src = (
                    combined
                    if getattr(rcfg, "dry_seed_prompt", False)
                    else req.output_ids
                )
                if seed_src:
                    tail = seed_src[-self.dry_window :]
                    olen = len(tail)
                    _pin = str(self.device).startswith("cuda") and torch.cuda.is_available()
                    t_cpu = torch.tensor(
                        [int(t) for t in tail], dtype=torch.int32, pin_memory=_pin
                    )
                    self.dry_ring[slot, :olen].copy_(t_cpu, non_blocking=True)
                    self.dry_len[slot : slot + 1].fill_(olen)
                else:
                    self.dry_len[slot : slot + 1].fill_(0)

                req._hb_tg_seeded_engine = self
                req._hb_tg_scanned_len = len(req.output_ids)

            # Final prefill chunk: observe the first generated token (bonus_0) on GPU
            if req is not chunked_req and getattr(req, "inflight_middle_chunks", 0) == 0:
                slot = self._rid_to_slot.get(req.rid)
                if slot is not None:
                    _tg_prefill_bonus_kernel[(1,)](
                        next_token_ids[i : i + 1],
                        self.slot_in_think,
                        self.slot_think_toks,
                        self.slot_cusum_s,
                        self.slot_in_conf,
                        self.slot_last_tok,
                        self.pool_in_think,
                        self.pool_in_conf,
                        self.dry_ring,
                        self.dry_len,
                        slot,
                        pidx,
                        self.cfg.think_start_id,
                        self.cfg.think_end_id,
                        DRY_WIN=self.dry_window,
                        RING_MASK=self.dry_ring_mask,
                        DRY_RESET_ON_THINK_END=1 if self.cfg.dry_reset_on_think_end else 0,
                        num_warps=1,
                    )

    def _ensure_entropy_scratch(self, bs: int, max_w: int) -> None:
        if bs <= self._max_bs and max_w <= self._max_w:
            return
        self._max_bs = max(self._max_bs, bs)
        self._max_w = max(self._max_w, max_w)
        with torch.device(self.device):
            self._ent_max = torch.empty(
                (self._max_bs, self._max_w, ENTROPY_NUM_SPLITS), dtype=torch.float32
            )
            self._ent_sum = torch.empty(
                (self._max_bs, self._max_w, ENTROPY_NUM_SPLITS), dtype=torch.float32
            )
            self._ent_val = torch.empty(
                (self._max_bs, self._max_w, ENTROPY_NUM_SPLITS), dtype=torch.float32
            )

    def apply_verify_bias(
        self,
        next_token_logits: torch.Tensor,
        batch: Any,
        verify_input: Any,
    ) -> None:
        """Apply sparse ThinkGuard + DRY-Spec biases in-place before verify sampling."""
        if not self.has_active_slots or batch.forward_mode.is_idle():
            return
        bs = int(batch.req_pool_indices.shape[0])
        W = int(verify_input.draft_token_num)
        if bs <= 0 or W <= 0:
            return
        candidates = verify_input.draft_token.reshape(bs, W)
        _tg_apply_verify_bias_kernel[(bs, W)](
            next_token_logits,
            next_token_logits.stride(0),
            next_token_logits.shape[-1],
            batch.req_pool_indices,
            self.pool_to_slot,
            self.req_pool_size,
            candidates,
            W,
            self.slot_enabled,
            self.slot_in_think,
            self.slot_think_toks,
            self.slot_in_conf,
            self.slot_max_budget,
            self.slot_refl_bias,
            self.slot_end_boost,
            self.slot_dry_mode,
            self.slot_dry_mult,
            self.slot_log_dry_base,
            self.slot_dry_allow,
            self.slot_dry_min_occ,
            self.slot_dry_break_nl,
            self.refl_ids,
            self.num_refl,
            self.dry_ring,
            self.dry_len,
            self.stats,
            self.cfg.think_start_id,
            self.cfg.think_end_id,
            self.cfg.newline_id,
            self.cfg.double_newline_id,
            DRY_WIN=self.dry_window,
            RING_MASK=self.dry_ring_mask,
            MAX_REFL=MAX_REFLECTION_IDS,
            DRY_MAX_ALLOW_C=DRY_MAX_ALLOW,
            DRY_MAX_EXT_C=DRY_MAX_EXT,
            DRY_LONG_BYPASS_C=self.cfg.dry_long_bypass,
            DRY_MAX_TGT_C=DRY_MAX_TARGETS,
            DRY_RESET_ON_THINK_END=1 if self.cfg.dry_reset_on_think_end else 0,
            num_warps=4,
        )

    def observe_verify_gpu(
        self,
        next_token_logits: torch.Tensor,
        batch: Any,
        predict: torch.Tensor,
        accept_index: torch.Tensor,
        accept_lens: torch.Tensor,
    ) -> None:
        """Compute accepted-row Shannon entropy & commit GPU CUSUM/DRY state (zero sync)."""
        if batch.forward_mode.is_idle():
            return
        bs = int(batch.req_pool_indices.shape[0])
        max_w = int(accept_index.shape[1])
        if bs <= 0 or max_w <= 0:
            return
        # Zero-launch fast-skip when no slot needs ThinkGuard or ASC-Think tracking
        if not self.has_active_slots and not self._shared_with_asc:
            return
        if not self._rid_to_slot:
            return

        self._ensure_entropy_scratch(bs, max_w)
        if self.has_active_slots:
            _tg_entropy_split_kernel[(bs, max_w, ENTROPY_NUM_SPLITS)](
                next_token_logits,
                next_token_logits.stride(0),
                next_token_logits.shape[-1],
                batch.req_pool_indices,
                self.pool_to_slot,
                self.req_pool_size,
                accept_index,
                accept_index.stride(0),
                accept_lens,
                self.slot_enabled,
                self.slot_in_think,
                self.slot_think_toks,
                self.slot_in_conf,
                self.slot_min_think,
                self._ent_max,
                self._ent_sum,
                self._ent_val,
                self._max_w,
                NUM_SPLITS=ENTROPY_NUM_SPLITS,
                BLOCK_V=1024,
                TRACE_ALL=self.trace_enabled,
                num_warps=4,
            )

        _tg_commit_cusum_kernel[(bs,)](
            batch.req_pool_indices,
            self.pool_to_slot,
            self.req_pool_size,
            predict,
            accept_index,
            accept_index.stride(0),
            accept_lens,
            self.slot_enabled,
            self.slot_in_think,
            self.slot_think_toks,
            self.slot_cusum_s,
            self.slot_in_conf,
            self.slot_last_tok,
            self.slot_mu_ref,
            self.slot_drift_k,
            self.slot_cusum_h,
            self.slot_min_think,
            self.pool_in_think,
            self.pool_in_conf,
            self.dry_ring,
            self.dry_len,
            self._ent_max,
            self._ent_sum,
            self._ent_val,
            self.stats,
            self._trace_buf,
            self._trace_idx,
            self._max_w,
            self.cfg.think_start_id,
            self.cfg.think_end_id,
            DRY_WIN=self.dry_window,
            RING_MASK=self.dry_ring_mask,
            NUM_SPLITS=ENTROPY_NUM_SPLITS,
            TRACE_CAP=self._trace_cap,
            DRY_RESET_ON_THINK_END=1 if self.cfg.dry_reset_on_think_end else 0,
            num_warps=1,
        )

    def apply_draft_mask(
        self,
        draft_logits: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> None:
        """CUDA-graph-safe draft-side reflection suppression inside Confidence Region."""
        if not self.draft_mask_enabled or self.num_hot_refl <= 0:
            return
        bs = int(draft_logits.shape[0])
        if bs <= 0:
            return
        _tg_draft_mask_kernel[(bs,)](
            draft_logits,
            draft_logits.stride(0),
            draft_logits.shape[-1],
            req_pool_indices,
            self.pool_to_slot,
            self.req_pool_size,
            self.pool_in_think,
            self.pool_in_conf,
            self.slot_refl_bias,
            self.hot_refl_ids,
            self.num_hot_refl,
            MAX_REFL=MAX_REFLECTION_IDS,
            num_warps=1,
        )

    def release_request(self, req: object) -> None:
        """Release any GPU/host slot held by a finished, retracted, or aborted request."""
        if getattr(req, "_hb_tg_seeded_engine", None) is self:
            req._hb_tg_seeded_engine = None
        req._hb_tg_scanned_len = 0
        slot = self._rid_to_slot.pop(req.rid, None)
        if slot is not None:
            self._slot_to_rid[slot] = None
            pidx = self._slot_to_pool_idx[slot]
            self._slot_to_pool_idx[slot] = -1
            self._slot_dry_mode_host[slot] = DRY_MODE_OFF
            if self._slot_active_flag[slot]:
                self._slot_active_flag[slot] = False
                self._active_enabled_count = max(0, self._active_enabled_count - 1)
            self.slot_enabled[slot : slot + 1].fill_(0)
            if 0 <= pidx < self.req_pool_size:
                self.pool_to_slot[pidx : pidx + 1].fill_(-1)
                self.pool_in_think[pidx : pidx + 1].fill_(0)
                self.pool_in_conf[pidx : pidx + 1].fill_(0)

    def on_tokens_committed_cpu(self, reqs: Sequence[object]) -> None:
        """Release finished/retracted request slots & deactivate closed non-DRY-all reqs."""
        ts_id = self.cfg.think_start_id
        te_id = self.cfg.think_end_id
        for req in reqs:
            if req.finished() or req.is_retracted:
                self.release_request(req)
            else:
                slot = self._rid_to_slot.get(req.rid)
                if (
                    slot is not None
                    and self._slot_active_flag[slot]
                    and self._slot_dry_mode_host[slot] != DRY_MODE_ALL
                    and req.output_ids
                ):
                    # O(1) incremental scan over newly committed tokens only (eliminates O(L^2) stall)
                    out = req.output_ids
                    n_out = len(out)
                    prev = getattr(req, "_hb_tg_scanned_len", 0)
                    if prev > n_out:
                        prev = 0
                    closed_now = False
                    for tok in reversed(out[prev:n_out]):
                        if tok == ts_id:
                            break
                        if tok == te_id:
                            closed_now = True
                            break
                    req._hb_tg_scanned_len = n_out
                    if closed_now:
                        # Request finished </think> on CPU: zero-launch fast skip for answer tail
                        self._slot_active_flag[slot] = False
                        self._active_enabled_count = max(0, self._active_enabled_count - 1)
                        self.slot_enabled[slot : slot + 1].fill_(0)

    def get_stats_dict(self) -> Dict[str, int]:
        s = self.stats.detach().cpu().tolist()
        return {
            "cusum_triggers": int(s[0]),
            "bias_rows": int(s[1]),
            "dry_hits": int(s[2]),
            "budget_hits": int(s[3]),
            "think_tokens": int(s[4]),
        }
