# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Hybrid Prompt-Lookup / Streaming Edit-Aware Cursor + Suffix PLD for EAGLE/MTP.

Zero-sync GPU fast path (runs inside the captured EAGLE draft CUDA graph for
bs=1 via the existing DL conditional_if predicate) paired with an asynchronous
CPU streaming token-diff learner (runs in process_batch_result_decode after
copy_done, zero extra D2H sync).

Mathematically 100% lossless: every proposed token is verified by the target
model (exact greedy or exact delta-proposal q=1.0 sparse rejection sampling).
Activated only when SGLANG_HYBRID_PLD=1 (default off).
"""
from __future__ import annotations

import logging
import os
from collections import defaultdict
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

# Layout constants shared between CPU learner and GPU kernels.
MAX_RULES = 32
MAX_INS = 16
MAX_STEPS = 32
HT_SIZE = 65536
HT_MASK = HT_SIZE - 1
DEFAULT_MAX_PROMPT = 65536
DEFAULT_MAX_HIST = 32768
_WIN_BLOCK = 256
# ThinkTmpl (PLD v2 lossless auto-template extrapolation)
TMPL_LOOKAHEAD = 96
TMPL_PAD = 128
# Default ASCII single-digit token IDs ('0'..'9') for Qwen3.8/Qwen4 BPE tokenizer
DEFAULT_DIGIT_IDS: tuple[int, ...] = (15, 16, 17, 18, 19, 20, 21, 22, 23, 24)


def _env_bool(env, name: str, default: str = "0") -> bool:
    return env.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _parse_digit_ids(raw: str) -> tuple[int, ...]:
    if not raw or not raw.strip():
        return DEFAULT_DIGIT_IDS
    vals = tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    return vals if len(vals) == 10 else DEFAULT_DIGIT_IDS


def hybrid_pld_enabled(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return _env_bool(env, "SGLANG_HYBRID_PLD", "0")


def hybrid_pld_extra_steps(environ=None) -> tuple[int, ...]:
    """Optional execution-only wide burst step (W=32 -> S=31) for Hybrid PLD."""
    env = os.environ if environ is None else environ
    if not hybrid_pld_enabled(env):
        return ()
    if _env_bool(env, "SGLANG_HYBRID_PLD_W32", "0"):
        return (31,)
    return ()


def hybrid_pld_config(environ=None) -> dict:
    env = os.environ if environ is None else environ
    v2 = _env_bool(env, "SGLANG_HYBRID_PLD_V2", "0")
    return {
        "enabled": hybrid_pld_enabled(env),
        "edit_rules": _env_bool(env, "SGLANG_HYBRID_PLD_EDIT_RULES", "1"),
        "gate_d0": _env_bool(env, "SGLANG_HYBRID_PLD_GATE_D0", "1"),
        "force_width": int(env.get("SGLANG_HYBRID_PLD_FORCE_W", "15")),
        "out_pld": _env_bool(env, "SGLANG_HYBRID_PLD_OUT", "0"),
        "use_cooldown": _env_bool(env, "SGLANG_HYBRID_PLD_COOLDOWN", "1"),
        "max_prompt": int(
            env.get("SGLANG_HYBRID_PLD_MAX_PROMPT", str(DEFAULT_MAX_PROMPT))
        ),
        "max_hist": int(env.get("SGLANG_HYBRID_PLD_MAX_HIST", str(DEFAULT_MAX_HIST))),
        "sampling_min_p0": float(env.get("SGLANG_HYBRID_PLD_SAMPLING_MIN_P0", "0.55")),
        "v2_enabled": v2,
        "v2_tmpl": v2 and _env_bool(env, "SGLANG_HYBRID_PLD_V2_TMPL", "1"),
        "v2_tmpl_w32": v2 and _env_bool(env, "SGLANG_HYBRID_PLD_V2_TMPL_W32", "0"),
        "digit_ids": _parse_digit_ids(env.get("SGLANG_HYBRID_PLD_V2_DIGIT_IDS", "")),
    }


def _pack4(a: int, b: int, c: int, d: int) -> int:
    # Pack 4 non-negative token IDs (< 2^20) into a Python int key.
    return (a << 60) | (b << 40) | (c << 20) | d


class HybridPLDHostLearner:
    """Pure-Python asynchronous streaming anchor-aligner & edit-rule learner.

    Operates purely on integer token sequences (zero domain/language rules).
    Builds its 4-gram prompt posting index lazily on the first decode commit so
    prefill TTFT pays zero CPU overhead.
    """

    def __init__(
        self,
        prompt_ids: Sequence[int],
        vocab_size: int,
        *,
        enable_edit_rules: bool = True,
        enable_think_tmpl: bool = False,
        digit_ids: tuple[int, ...] = DEFAULT_DIGIT_IDS,
        max_prompt: int = DEFAULT_MAX_PROMPT,
    ) -> None:
        raw = prompt_ids[-max_prompt:] if len(prompt_ids) > max_prompt else prompt_ids
        self.prompt: list[int] = [
            int(t) if 0 <= int(t) < vocab_size else -1 for t in raw
        ]
        self.vocab_size = vocab_size
        self.enable_edit_rules = enable_edit_rules
        self.enable_think_tmpl = enable_think_tmpl
        self._digit_to_val: dict[int, int] = {int(tid): d for d, tid in enumerate(digit_ids)}
        self._val_to_digit: tuple[int, ...] = tuple(int(tid) for tid in digit_ids)
        self._p_post4: Optional[dict[int, int | list[int]]] = None

        self.output: list[int] = []
        self.synced_len: int = 0

        self.last_anchor_p: int = -1
        self.last_anchor_o: int = -1
        self.cursor_p: int = -1

        self.rule_counts: dict[
            tuple[int, int], dict[tuple[int, tuple[int, ...]], int]
        ] = defaultdict(lambda: defaultdict(int))
        self.rule_total: dict[tuple[int, int], int] = defaultdict(int)
        self.edit_rules: dict[tuple[int, int], tuple[int, tuple[int, ...]]] = {}
        self._rules_version: int = 0

        self.is_surfing_prompt: bool = False
        self.surfing_tier: int = 0  # 0=none, 1=W16, 2=W32 high-coverage burst
        self.steps_since_align: int = 999
        self.align_streak: int = 0
        self.recent_aligned_tokens: int = 0
        self._step_hist: list[tuple[int, int]] = []  # recent (n_new, explained_toks)

        # ThinkTmpl (PLD v2 lossless auto-template lookahead)
        self.tmpl_draft: list[int] = []
        self.tmpl_anchor_hlen: int = 0
        self.tmpl_streak: int = 0
        self._tmpl_version: int = 0
        self._last_uploaded_tmpl_len: int = 0
        self._tmpl_scan_tick: int = 0

    def _ensure_index(self) -> None:
        if self._p_post4 is not None:
            return
        P = self.prompt
        n = len(P)
        post: dict[int, int | list[int]] = {}
        if n >= 4:
            a, b, c, d = P[0], P[1], P[2], P[3]
            for i in range(4, n + 1):
                if a >= 0 and b >= 0 and c >= 0 and d >= 0:
                    k = _pack4(a, b, c, d)
                    prev = post.get(k)
                    if prev is None:
                        post[k] = i
                    elif type(prev) is int:
                        post[k] = [prev, i]
                    else:
                        prev.append(i)
                if i < n:
                    a, b, c, d = b, c, d, P[i]
        self._p_post4 = post

    def compute_think_template(
        self, max_lookahead: int = TMPL_LOOKAHEAD
    ) -> Optional[list[int]]:
        """Detect repeating digit-normalized templates in recent output history
        and extrapolate arithmetic/cyclic progressions for up to `max_lookahead` tokens.

        Requires >= 2 full repeating canonical cycles (0.00% false triggers on prose).
        """
        H = self.output
        n = len(H)
        if n < 24:
            return None

        win_start = max(0, n - 480)
        sub = H[win_start:]
        m = len(sub)
        d2v = self._digit_to_val
        v2d = self._val_to_digit

        canon: list[int] = []
        spans: list[tuple[int, int, int, bool]] = []
        i = 0
        while i < m:
            t = sub[i]
            if t in d2v:
                j = i
                val = 0
                while j < m and sub[j] in d2v:
                    val = val * 10 + d2v[sub[j]]
                    j += 1
                width = j - i
                lead_z = width > 1 and d2v[sub[i]] == 0
                canon.append(-1000)
                spans.append((-1000, val, width, lead_z))
                i = j
            else:
                canon.append(t)
                spans.append((t, t, 1, False))
                i += 1

        nc = len(canon)
        if nc < 12:
            return None

        tail_in_num = sub[-1] in d2v
        best_L = -1
        lim_L = min(97, nc // 2)
        c_last = canon[nc - 1]
        c_prev = canon[nc - 2]
        for L in range(2, lim_L):
            if canon[nc - 1 - L] != c_last or canon[nc - 2 - L] != c_prev:
                continue
            matched_c = 2
            idx = nc - 3
            max_check = 3 * L
            while idx >= L and matched_c < max_check:
                if canon[idx] == canon[idx - L]:
                    matched_c += 1
                    idx -= 1
                else:
                    break
            min_req = max(6, 2 * L) if L < 36 else max(48, (3 * L) // 2)
            if matched_c >= min_req:
                best_L = L
                break

        if best_L < 0:
            return None

        L = best_L
        cur_prefix_digits = 0
        if tail_in_num:
            prev_span = spans[nc - 1 - L]
            cur_span = spans[nc - 1]
            if prev_span[0] == -1000 and cur_span[2] < prev_span[2]:
                cur_prefix_digits = cur_span[2]

        anchor_c = nc - 1 if cur_prefix_digits > 0 else nc
        slot_rules: list[tuple[str, int, int, int, bool, list[int]]] = []
        for r in range(L):
            p1 = anchor_c + r - L
            p2 = anchor_c + r - 2 * L
            p3 = anchor_c + r - 3 * L
            if p2 < 0:
                return None
            if canon[p1] != -1000:
                slot_rules.append(("lit", canon[p1], 0, 1, False, []))
            else:
                v1 = spans[p1][1]
                v2 = spans[p2][1]
                d1 = v1 - v2
                width = spans[p1][2]
                lead_z = spans[p1][3]
                if p3 >= 0 and canon[p3] == -1000:
                    v3 = spans[p3][1]
                    d2 = v2 - v3
                    if d1 == d2:
                        slot_rules.append(("lin", v1, d1, width, lead_z, []))
                    elif v1 == v3:
                        slot_rules.append(("cyc2", v2, v1, width, lead_z, [v2, v1]))
                    else:
                        p4 = anchor_c + r - 4 * L
                        p5 = anchor_c + r - 5 * L
                        if p4 >= 0 and canon[p4] == -1000 and spans[p4][1] == v1:
                            slot_rules.append(
                                ("cyc", 0, 3, width, lead_z, [v3, v2, v1])
                            )
                        elif (
                            p5 >= 0
                            and canon[p5] == -1000
                            and spans[p5][1] == v1
                            and spans[p4][1] == v2
                        ):
                            slot_rules.append(
                                ("cyc", 0, 4, width, lead_z, [spans[p4][1], v3, v2, v1])
                            )
                        else:
                            slot_rules.append(("stop", 0, 0, 1, False, []))
                else:
                    if -16 <= d1 <= 16:
                        slot_rules.append(("lin", v1, d1, width, lead_z, []))
                    else:
                        slot_rules.append(("stop", 0, 0, 1, False, []))

        out: list[int] = []
        cyc_idx = 0
        slot_idx = 0
        skip_digits = cur_prefix_digits
        while len(out) < max_lookahead:
            kind, a, b, width, lead_z, cyc_vals = slot_rules[slot_idx]
            if kind == "stop":
                break
            elif kind == "lit":
                if not (0 <= a < self.vocab_size):
                    break
                out.append(a)
            else:
                if kind == "lin":
                    val = a + (cyc_idx + 1) * b
                elif kind == "cyc2":
                    val = cyc_vals[cyc_idx % 2]
                else:
                    val = cyc_vals[cyc_idx % len(cyc_vals)]
                if val < 0:
                    break
                s_num = str(val)
                if lead_z and len(s_num) < width:
                    s_num = s_num.zfill(width)
                digs = [v2d[ord(ch) - 48] for ch in s_num]
                if skip_digits > 0:
                    cur_digs = sub[-skip_digits:]
                    if digs[:skip_digits] != cur_digs:
                        return None
                    digs = digs[skip_digits:]
                    skip_digits = 0
                for dtok in digs:
                    if len(out) < max_lookahead:
                        out.append(dtok)
            slot_idx += 1
            if slot_idx == L:
                slot_idx = 0
                cyc_idx += 1

        if len(out) < 4:
            return None
        return out

    def _refresh_think_template(self) -> None:
        cand = self.compute_think_template(TMPL_LOOKAHEAD)
        if cand is not None and len(cand) >= 4:
            self.tmpl_draft = cand
            self.tmpl_anchor_hlen = len(self.output)
            self._tmpl_version += 1
        elif self.tmpl_draft:
            self.tmpl_draft = []
            self.tmpl_anchor_hlen = len(self.output)
            self._tmpl_version += 1

    def observe_committed(self, new_tokens: Sequence[int]) -> tuple[bool, bool]:
        """Consume newly committed output tokens; returns (rules_changed, is_surfing)."""
        if not new_tokens:
            return False, self.is_surfing_prompt

        P = self.prompt
        plen = len(P)
        O = self.output
        prev_len = len(O)
        O.extend(int(t) for t in new_tokens)
        cur_len = len(O)
        self.synced_len = cur_len
        n_new = cur_len - prev_len

        # Track ThinkTmpl continuation streak before updating staged draft
        if self.enable_think_tmpl and self.tmpl_draft:
            off = prev_len - self.tmpl_anchor_hlen
            if (
                off >= 0
                and n_new >= 7
                and off + 6 <= len(self.tmpl_draft)
                and O[prev_len : prev_len + 6] == self.tmpl_draft[off : off + 6]
            ):
                self.tmpl_streak = min(self.tmpl_streak + 1, 100)
            else:
                self.tmpl_streak = 0

        if plen < 8:
            self.is_surfing_prompt = False
            if self.enable_think_tmpl:
                self._refresh_think_template()
            return False, False

        self._ensure_index()
        post = self._p_post4
        assert post is not None

        old_ver = self._rules_version
        aligned_cov = 0
        rule_cov = 0
        prev_matched_e = -100
        start_e = max(4, prev_len + 1)

        for e in range(start_e, cur_len + 1):
            t0, t1, t2, t3 = O[e - 4], O[e - 3], O[e - 2], O[e - 1]
            if t0 < 0 or t1 < 0 or t2 < 0 or t3 < 0:
                continue
            pts_raw = post.get(_pack4(t0, t1, t2, t3))
            if pts_raw is None:
                continue

            matched_p = -1
            if self.last_anchor_p >= 0:
                exp_p = self.last_anchor_p + (e - self.last_anchor_o)
                if type(pts_raw) is int:
                    p = pts_raw
                    if (
                        self.last_anchor_p < p <= self.last_anchor_p + 96
                        and abs(p - exp_p) <= 20
                    ):
                        matched_p = p
                else:
                    best_dist = 21
                    lo = self.last_anchor_p
                    hi = lo + 96
                    for p in pts_raw:
                        if p <= lo:
                            continue
                        if p > hi:
                            break
                        dist = abs(p - exp_p)
                        if dist < best_dist:
                            best_dist = dist
                            matched_p = p

            if matched_p < 0 and type(pts_raw) is int and e >= 6:
                p0 = pts_raw
                if p0 >= 6 and P[p0 - 6] == O[e - 6] and P[p0 - 5] == O[e - 5]:
                    matched_p = p0

            if matched_p >= 0:
                if prev_matched_e == e - 1:
                    aligned_cov += 1
                else:
                    aligned_cov += min(4, e - max(prev_len, prev_matched_e))
                prev_matched_e = e
                just_edited_pm = -1
                if self.enable_edit_rules and self.last_anchor_p >= 0:
                    p1, o1 = self.last_anchor_p, self.last_anchor_o
                    p2, o2 = matched_p - 4, e - 4
                    dp = p2 - p1
                    do = o2 - o1
                    # Handle 1..4-token delimiter overlap when an insertion both
                    # starts and ends with the adjacent delimiter token (e.g. " '").
                    if -4 <= dp < 0 and do >= -dp:
                        ov = -dp
                        p2 += ov
                        o2 += ov
                        dp = 0
                        do = o2 - o1
                    if 0 <= dp <= 16 and 0 <= do <= 16 and (dp > 0 or do > 0):
                        p_seg = P[p1:p2]
                        o_seg = O[o1:o2]
                        if p_seg != o_seg:
                            pref = 0
                            lim = min(len(p_seg), len(o_seg))
                            while pref < lim and p_seg[pref] == o_seg[pref]:
                                pref += 1
                            suf = 0
                            while (
                                suf < len(p_seg) - pref
                                and suf < len(o_seg) - pref
                                and p_seg[len(p_seg) - 1 - suf]
                                == o_seg[len(o_seg) - 1 - suf]
                            ):
                                suf += 1
                            pm = p1 + pref
                            del_len = len(p_seg) - pref - suf
                            ins_toks = tuple(o_seg[pref : len(o_seg) - suf])
                            if (
                                pm + 1 < plen
                                and 0 <= del_len <= 12
                                and 0 < len(ins_toks) <= MAX_INS
                                and all(0 <= x < self.vocab_size for x in ins_toks)
                                and P[pm] >= 0
                                and P[pm + 1] >= 0
                            ):
                                just_edited_pm = pm
                                sig = (P[pm], P[pm + 1])
                                rule_val = (del_len, ins_toks)
                                if sig in self.rule_counts or len(self.rule_counts) < 4096:
                                    rc = self.rule_counts[sig]
                                    if rule_val in rc or len(rc) < 16:
                                        rc[rule_val] += 1
                                    self.rule_total[sig] += 1
                                self._recompute_rule(sig)
                                if self.edit_rules.get(sig) == rule_val:
                                    rule_cov += len(ins_toks)

                if self.enable_edit_rules and self.rule_total:
                    q_lo = max(0, self.last_anchor_p - 1, matched_p - 4)
                    q_hi = min(matched_p - 1, plen - 1)
                    for q in range(q_lo, q_hi):
                        if q == just_edited_pm:
                            continue
                        sig_id = (P[q], P[q + 1])
                        if sig_id in self.rule_total:
                            self.rule_total[sig_id] += 1
                            if sig_id in self.edit_rules:
                                self._recompute_rule(sig_id)

                self.last_anchor_p = matched_p
                self.last_anchor_o = e
                self.cursor_p = matched_p

        step_explained = min(n_new, aligned_cov + rule_cov)
        self._step_hist.append((n_new, step_explained))
        if len(self._step_hist) > 8:
            del self._step_hist[:-8]

        # A step counts as aligned only when a meaningful fraction of its tokens
        # came from continuous prompt/rule alignment (blocks scattered <think>
        # 4-gram mentions from falsely locking W=32).
        step_aligned = step_explained >= 4 and (step_explained * 2 >= n_new)
        if step_aligned:
            self.steps_since_align = 0
            self.align_streak = min(self.align_streak + 1, 1000)
            self.recent_aligned_tokens = min(
                self.recent_aligned_tokens + step_explained, 256
            )
        else:
            self.steps_since_align += 1
            if self.steps_since_align > 3:
                self.align_streak = 0
                self.recent_aligned_tokens = 0

        win4 = self._step_hist[-4:]
        tot4 = sum(n for n, _ in win4)
        exp4 = sum(x for _, x in win4)
        cov4 = (exp4 / tot4) if tot4 > 0 else 0.0
        mean_acc4 = (tot4 / len(win4)) if win4 else 0.0
        rem = (plen - self.cursor_p) if self.cursor_p >= 0 else 0

        # Two-tier surfing detector:
        #   tier 2 (W=32): sustained high-coverage copy/edit ALREADY saturating W=16;
        #                  drops immediately on 2 unaligned steps so <think>/misses
        #                  never pay 30-step MTP draft overhead.
        #   tier 1 (W=16): moderate continuous copy/edit (zero false triggers on
        #                  <think>, agent-loop, or prose).
        if rem >= 36 and self.surfing_tier == 2:
            stay_t2 = (
                self.steps_since_align <= 1
                and cov4 >= 0.58
                and (mean_acc4 >= 12.5 or n_new >= 14)
            )
            if stay_t2:
                self.surfing_tier = 2
            elif (
                len(win4) >= 3
                and self.align_streak >= 3
                and self.steps_since_align <= 2
                and tot4 >= 18
                and cov4 >= 0.50
                and rem >= 20
            ):
                self.surfing_tier = 1
            else:
                self.surfing_tier = 0
        elif (
            rem >= 36
            and len(win4) >= 4
            and self.align_streak >= 4
            and self.steps_since_align == 0
            and tot4 >= 48
            and cov4 >= 0.68
        ):
            self.surfing_tier = 2
        elif (
            rem >= 20
            and len(win4) >= 3
            and self.align_streak >= 3
            and self.steps_since_align <= 2
            and tot4 >= 18
            and cov4 >= 0.50
        ):
            self.surfing_tier = 1
        else:
            self.surfing_tier = 0

        self.is_surfing_prompt = self.surfing_tier >= 1

        # Refresh staged ThinkTmpl lookahead (skip when actively surfing prompt;
        # throttle idle scans to every 4 steps so prose/code-edit pays ~0 CPU overhead)
        if self.enable_think_tmpl:
            if self.surfing_tier >= 1:
                if self.tmpl_draft:
                    self.tmpl_draft = []
                    self._tmpl_version += 1
            else:
                do_scan = (
                    bool(self.tmpl_draft)
                    or (self._tmpl_scan_tick & 3) == 0
                    or n_new >= 16
                )
                self._tmpl_scan_tick += 1
                if do_scan:
                    self._refresh_think_template()

        return (self._rules_version != old_ver), self.is_surfing_prompt

    def _recompute_rule(self, sig: tuple[int, int]) -> None:
        rc = self.rule_counts[sig]
        tot = self.rule_total[sig]
        best_r, best_c = max(rc.items(), key=lambda kv: kv[1])
        old = self.edit_rules.get(sig)
        if best_c >= 3 and best_c * 20 >= tot * 11:  # >= 0.55
            if len(self.edit_rules) < MAX_RULES or sig in self.edit_rules:
                if old != best_r:
                    self.edit_rules[sig] = best_r
                    self._rules_version += 1
        elif old is not None:
            del self.edit_rules[sig]
            self._rules_version += 1

    def export_rules_lists(
        self,
    ) -> tuple[int, list[int], list[int], list[int], list[int], list[list[int]]]:
        sig0 = [0] * MAX_RULES
        sig1 = [0] * MAX_RULES
        dels = [0] * MAX_RULES
        ilens = [0] * MAX_RULES
        ins = [[0] * MAX_INS for _ in range(MAX_RULES)]
        count = 0
        for (s0, s1), (dl, itoks) in self.edit_rules.items():
            if count >= MAX_RULES:
                break
            sig0[count] = s0
            sig1[count] = s1
            dels[count] = dl
            ilens[count] = len(itoks)
            for j, t in enumerate(itoks[:MAX_INS]):
                ins[count][j] = t
            count += 1
        return count, sig0, sig1, dels, ilens, ins


# ---------------------------------------------------------------------------
# GPU Triton Kernels & Persistent Engine (lazy torch/triton import)
# ---------------------------------------------------------------------------
_KERNELS_LOADED = False


def _ensure_kernels():
    global _KERNELS_LOADED
    global _pld_build_prompt_ht_kernel
    global _pld_append_prefill_bonus_kernel
    global _pld_try_propose_kernel
    global _pld_commit_verify_kernel

    if _KERNELS_LOADED:
        return

    import triton
    import triton.language as tl

    @triton.jit
    def _hash4(a, b, c, d, HT_MASK: tl.constexpr):
        ua = a.to(tl.uint32)
        ub = b.to(tl.uint32)
        uc = c.to(tl.uint32)
        ud = d.to(tl.uint32)
        h = (
            (ua * tl.cast(0x9E3779B1, tl.uint32))
            ^ (ub * tl.cast(0x85EBCA77, tl.uint32))
            ^ (uc * tl.cast(0xC2B2AE3D, tl.uint32))
            ^ (ud * tl.cast(0x27D4EB2F, tl.uint32))
        )
        h = h ^ (h >> 16)
        h = h * tl.cast(0x85EBCA6B, tl.uint32)
        h = h ^ (h >> 13)
        return (h & tl.cast(HT_MASK, tl.uint32)).to(tl.int32)

    @triton.jit
    def _hash6(a, b, c, d, e, f, HT_MASK: tl.constexpr):
        ua = a.to(tl.uint32)
        ub = b.to(tl.uint32)
        uc = c.to(tl.uint32)
        ud = d.to(tl.uint32)
        ue = e.to(tl.uint32)
        uf = f.to(tl.uint32)
        h = (
            (ua * tl.cast(0x9E3779B1, tl.uint32))
            ^ (ub * tl.cast(0x85EBCA77, tl.uint32))
            ^ (uc * tl.cast(0xC2B2AE3D, tl.uint32))
            ^ (ud * tl.cast(0x27D4EB2F, tl.uint32))
            ^ (ue * tl.cast(0x165667B1, tl.uint32))
            ^ (uf * tl.cast(0xD3A2646C, tl.uint32))
        )
        h = h ^ (h >> 16)
        h = h * tl.cast(0x85EBCA6B, tl.uint32)
        h = h ^ (h >> 13)
        return (h & tl.cast(HT_MASK, tl.uint32)).to(tl.int32)

    # PromptHTRow has shape [HT_SIZE + 1]; index HT_SIZE is a dummy sentinel
    # so out-of-range lanes CAS safely without touching valid hash buckets.
    @triton.jit
    def _pld_build_prompt_ht_kernel_impl(
        PromptRow,
        PromptHTRow,
        P,
        HT_STRIDE: tl.constexpr,
        HT_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK) + 4
        valid = offs <= P
        a = tl.load(PromptRow + offs - 4, mask=valid, other=-1)
        b = tl.load(PromptRow + offs - 3, mask=valid, other=-1)
        c = tl.load(PromptRow + offs - 2, mask=valid, other=-1)
        d = tl.load(PromptRow + offs - 1, mask=valid, other=-1)
        ok = valid & (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
        h = _hash4(a, b, c, d, HT_MASK)
        safe_h = tl.where(ok, h, HT_STRIDE - 1)
        cmp_neg1 = tl.full((BLOCK,), -1, dtype=tl.int32)
        old = tl.atomic_cas(PromptHTRow + safe_h, cmp_neg1, offs.to(tl.int32))
        tl.store(PromptHTRow + safe_h, -2, mask=ok & (old != -1))

    @triton.jit
    def _pld_append_prefill_bonus_kernel_impl(
        HistRow,
        HistLenPtr,
        NextTokenPtr,
        MAX_HIST: tl.constexpr,
    ):
        tok = tl.load(NextTokenPtr).to(tl.int32)
        h = tl.load(HistLenPtr)
        if (h >= 0) & (h < MAX_HIST):
            tl.store(HistRow + h, tok)
            tl.store(HistLenPtr, h + 1)

    @triton.jit
    def _pld_try_propose_kernel_impl(
        ReqPoolIndices,
        PoolToSlot,
        PromptBuf,
        PromptLen,
        HistBuf,
        HistLen,
        PromptHT,
        OutHT,
        CursorP,
        ExactP,
        ExactRoff,
        ExactSkip,
        Cooldown,
        LastUsed,
        LastSteps,
        LastStateP,
        LastStateRoff,
        LastStateSkip,
        TempDraft,
        RulesCount,
        RulesSig0,
        RulesSig1,
        RulesDel,
        RulesInsLen,
        RulesIns,
        TmplDraft,
        TmplLen,
        TmplAnchor,
        DraftTokens,
        DraftSupportProbs,
        DraftSupportTokens,
        VTConf,
        DLLengths,
        DLPredicate,
        TopKs,
        Stats,
        stride_dt,
        stride_sp_b,
        stride_sp_s,
        stride_st_b,
        stride_st_s,
        stride_vc,
        STEPS: tl.constexpr,
        K: tl.constexpr,
        KB: tl.constexpr,
        VOCAB_SIZE: tl.constexpr,
        MAX_PROMPT: tl.constexpr,
        MAX_HIST: tl.constexpr,
        HT_STRIDE: tl.constexpr,
        HT_MASK: tl.constexpr,
        MAX_RULES: tl.constexpr,
        MAX_INS: tl.constexpr,
        MAX_STEPS: tl.constexpr,
        TMPL_LOOKAHEAD_C: tl.constexpr,
        TMPL_PAD_C: tl.constexpr,
        HAS_SPARSE_RS: tl.constexpr,
        USE_RULES: tl.constexpr,
        USE_TMPL: tl.constexpr,
        GATE_D0: tl.constexpr,
        OUT_PLD: tl.constexpr,
        USE_COOLDOWN: tl.constexpr,
        SAMPLING_MIN_P0: tl.constexpr,
    ):
        req_idx = tl.load(ReqPoolIndices).to(tl.int64)
        slot = tl.load(PoolToSlot + req_idx)
        if slot >= 0:
            slot64 = slot.to(tl.int64)
            P = tl.load(PromptLen + slot64)
            H = tl.load(HistLen + slot64)
            top_k = tl.load(TopKs)
            p0 = tl.load(VTConf)

            cd = 0
            if USE_COOLDOWN:
                cd = tl.load(Cooldown + slot64)
                if cd > 0:
                    tl.store(Cooldown + slot64, cd - 1)

            can_run = (
                (P >= 8)
                & (H >= 1)
                & (cd <= 0)
                & ((top_k <= 1) | (p0 >= SAMPLING_MIN_P0))
            )
            if not can_run:
                tl.store(LastUsed + slot64, 0)
                tl.store(ExactP + slot64, -1)
                if (P >= 8) & (H >= 1):
                    tl.store(Stats + 2, tl.load(Stats + 2) + 1)
            else:
                # DraftTokens[0] always holds the target-vocab step-0 token.
                mtp_d0 = tl.load(DraftTokens).to(tl.int32)

                p_base = slot64 * MAX_PROMPT
                h_base = slot64 * MAX_HIST
                ht_base = slot64 * HT_STRIDE
                r_base = slot64 * MAX_RULES
                st_base = slot64 * MAX_STEPS

                cur_p = tl.load(CursorP + slot64)
                ex_p = tl.load(ExactP + slot64)
                ex_r = tl.load(ExactRoff + slot64)
                ex_s = tl.load(ExactSkip + slot64)
                # Always consume ExactP so stale hints never persist across misses.
                tl.store(ExactP + slot64, -1)

                n_rules = 0
                roffs = tl.arange(0, MAX_RULES)
                rsig0 = tl.zeros((MAX_RULES,), dtype=tl.int32)
                rsig1 = tl.zeros((MAX_RULES,), dtype=tl.int32)
                if USE_RULES:
                    n_rules = tl.load(RulesCount + slot64)
                    rsig0 = tl.load(RulesSig0 + r_base + roffs)
                    rsig1 = tl.load(RulesSig1 + r_base + roffs)

                # Priority 1: Exact cursor hint (validated by GATE_D0 before locking).
                st_p = -1
                st_r = -1
                st_s = 0
                used_exact = 0
                if (ex_p >= 0) & (ex_p < P):
                    cand0 = tl.load(PromptBuf + p_base + ex_p)
                    if USE_RULES:
                        if (ex_s == 0) & (n_rules > 0) & (ex_p + 1 < P):
                            cand1 = tl.load(PromptBuf + p_base + ex_p + 1)
                            rm = (roffs < n_rules) & (rsig0 == cand0) & (rsig1 == cand1)
                            ridx = tl.min(tl.where(rm, roffs, 64), axis=0)
                            if ridx < MAX_RULES:
                                idx0 = tl.where(ex_r < 0, 0, ex_r)
                                r_ilen0 = tl.load(RulesInsLen + r_base + ridx)
                                if idx0 < r_ilen0:
                                    cand0 = tl.load(
                                        RulesIns
                                        + (r_base + ridx.to(tl.int64)) * MAX_INS
                                        + idx0
                                    )
                    if (not GATE_D0) | (cand0 == mtp_d0):
                        st_p = ex_p
                        st_r = ex_r
                        st_s = ex_s
                        used_exact = 1

                # Tail tokens from output history.
                t1 = tl.load(HistBuf + h_base + H - 1)
                t2 = tl.load(HistBuf + h_base + H - 2, mask=H >= 2, other=-1)
                t3 = tl.load(HistBuf + h_base + H - 3, mask=H >= 3, other=-1)
                t4 = tl.load(HistBuf + h_base + H - 4, mask=H >= 4, other=-1)
                t5 = tl.load(HistBuf + h_base + H - 5, mask=H >= 5, other=-1)

                # Priority 2: Vectorized 256-wide forward-biased scan around CursorP
                # [cur_p - 8, cur_p + 247], requiring exact 4-gram (5-gram preferred).
                if (st_p < 0) & (cur_p >= 0) & (H >= 4):
                    win = tl.arange(0, 256)
                    p_vec = cur_p - 8 + win
                    inb4 = (p_vec >= 4) & (p_vec < P)
                    inb5 = (H >= 5) & (p_vec >= 5) & (p_vec < P)
                    pm5 = tl.load(PromptBuf + p_base + p_vec - 5, mask=inb5, other=-2)
                    pm4 = tl.load(PromptBuf + p_base + p_vec - 4, mask=inb4, other=-2)
                    pm3 = tl.load(PromptBuf + p_base + p_vec - 3, mask=inb4, other=-2)
                    pm2 = tl.load(PromptBuf + p_base + p_vec - 2, mask=inb4, other=-2)
                    pm1 = tl.load(PromptBuf + p_base + p_vec - 1, mask=inb4, other=-2)
                    # Strictly prefer forward positions (p_vec >= cur_p) and 5-gram matches.
                    fwd_dist = tl.where(
                        p_vec >= cur_p, p_vec - cur_p, (cur_p - p_vec) + 512
                    )
                    m4 = inb4 & (pm4 == t4) & (pm3 == t3) & (pm2 == t2) & (pm1 == t1)
                    m5 = m4 & inb5 & (pm5 == t5)
                    pen5 = tl.where(m5, 0, 1024)
                    score4 = tl.where(m4, (pen5 + fwd_dist) * 512 + win, 10000000)
                    best4 = tl.min(score4, axis=0)
                    if best4 < 10000000:
                        st_p = cur_p - 8 + (best4 & 511)
                        st_r = -1
                        st_s = 0

                # Priority 3: Global unique 4-gram Prompt HT probe.
                if (st_p < 0) & (H >= 4) & (t1 >= 0) & (t2 >= 0) & (t3 >= 0) & (t4 >= 0):
                    h4 = _hash4(t4, t3, t2, t1, HT_MASK)
                    pc = tl.load(PromptHT + ht_base + h4)
                    if (pc >= 4) & (pc < P):
                        v4 = tl.load(PromptBuf + p_base + pc - 4)
                        v3 = tl.load(PromptBuf + p_base + pc - 3)
                        v2 = tl.load(PromptBuf + p_base + pc - 2)
                        v1 = tl.load(PromptBuf + p_base + pc - 1)
                        if (v4 == t4) & (v3 == t3) & (v2 == t2) & (v1 == t1):
                            st_p = pc
                            st_r = -1
                            st_s = 0

                did_hit = 0
                koffs = tl.arange(0, KB)
                min_len: tl.constexpr = 4 if STEPS >= 4 else STEPS

                # Walk prompt from (st_p, st_r, st_s) for up to STEPS tokens.
                if st_p >= 0:
                    wp = st_p
                    wr = st_r
                    ws = st_s
                    acc_len = 0
                    ok = 1
                    for j in range(STEPS):
                        if ok == 1:
                            if (wp < 0) | (wp >= P):
                                ok = 0
                            else:
                                tok = tl.load(PromptBuf + p_base + wp)
                                nxt_p = wp + 1
                                nxt_r = -1
                                nxt_s = 0
                                if USE_RULES:
                                    if (ws == 0) & (n_rules > 0) & (wp + 1 < P):
                                        p1_tok = tl.load(PromptBuf + p_base + wp + 1)
                                        rm = (
                                            (roffs < n_rules)
                                            & (rsig0 == tok)
                                            & (rsig1 == p1_tok)
                                        )
                                        ridx = tl.min(tl.where(rm, roffs, 64), axis=0)
                                        if ridx < MAX_RULES:
                                            r_del = tl.load(RulesDel + r_base + ridx)
                                            r_ilen = tl.load(
                                                RulesInsLen + r_base + ridx
                                            )
                                            idx = tl.where(wr < 0, 0, wr)
                                            if idx < r_ilen:
                                                tok = tl.load(
                                                    RulesIns
                                                    + (r_base + ridx.to(tl.int64))
                                                    * MAX_INS
                                                    + idx
                                                )
                                                if idx + 1 < r_ilen:
                                                    nxt_p = wp
                                                    nxt_r = idx + 1
                                                    nxt_s = 0
                                                elif r_del == 0:
                                                    nxt_p = wp
                                                    nxt_r = -1
                                                    nxt_s = 1
                                                else:
                                                    nxt_p = wp + r_del
                                                    nxt_r = -1
                                                    nxt_s = 0
                                if (tok < 0) | (tok >= VOCAB_SIZE):
                                    ok = 0
                                elif GATE_D0 & (j == 0) & (tok != mtp_d0):
                                    ok = 0
                                    tl.store(Stats + 3, tl.load(Stats + 3) + 1)
                                else:
                                    tl.store(TempDraft + st_base + j, tok)
                                    tl.store(LastStateP + st_base + j, nxt_p)
                                    tl.store(LastStateRoff + st_base + j, nxt_r)
                                    tl.store(LastStateSkip + st_base + j, nxt_s)
                                    wp = nxt_p
                                    wr = nxt_r
                                    ws = nxt_s
                                    acc_len += 1

                    if acc_len >= min_len:
                        for j in range(STEPS):
                            if j < acc_len:
                                tok = tl.load(TempDraft + st_base + j).to(tl.int64)
                                tl.store(DraftTokens + j, tok)
                                tl.store(VTConf + j, 1.0)
                                if HAS_SPARSE_RS:
                                    q_vals = tl.where(koffs == 0, 1.0, 0.0).to(
                                        tl.float32
                                    )
                                    qi_vals = tl.where(koffs == 0, tok, 0).to(tl.int64)
                                    tl.store(
                                        DraftSupportProbs + j * stride_sp_s + koffs,
                                        q_vals,
                                        mask=koffs < K,
                                    )
                                    tl.store(
                                        DraftSupportTokens + j * stride_st_s + koffs,
                                        qi_vals,
                                        mask=koffs < K,
                                    )
                            else:
                                tl.store(VTConf + j, 0.0)
                                if HAS_SPARSE_RS:
                                    q_vals = tl.where(koffs == 0, 1.0, 0.0).to(
                                        tl.float32
                                    )
                                    qi_vals = tl.zeros((KB,), dtype=tl.int64)
                                    tl.store(
                                        DraftSupportProbs + j * stride_sp_s + koffs,
                                        q_vals,
                                        mask=koffs < K,
                                    )
                                    tl.store(
                                        DraftSupportTokens + j * stride_st_s + koffs,
                                        qi_vals,
                                        mask=koffs < K,
                                    )
                        tl.store(DLLengths, acc_len)
                        tl.store(DLPredicate, False)
                        # LastUsed: 3 = exact-cursor continuation, 1 = speculative P2/P3 hit
                        tl.store(LastUsed + slot64, tl.where(used_exact == 1, 3, 1))
                        tl.store(LastSteps + slot64, acc_len)
                        # Always track the active prompt match (non-monotonic so
                        # post-</think> jumps back to prompt start work seamlessly).
                        tl.store(CursorP + slot64, st_p)
                        tl.store(Stats + 0, tl.load(Stats + 0) + 1)
                        if used_exact == 1:
                            tl.store(Stats + 7, tl.load(Stats + 7) + 1)
                        did_hit = 1

                # Priority 4 (v2 ThinkTmpl): Staged digit-normalized template with exact overlap check.
                if USE_TMPL:
                    if did_hit == 0:
                        t_len = tl.load(TmplLen + slot64)
                        t_anc = tl.load(TmplAnchor + slot64)
                        delta_h = H - t_anc
                        if (
                            (t_len >= 4)
                            & (t_len <= TMPL_LOOKAHEAD_C)
                            & (delta_h >= 0)
                            & (delta_h + 4 <= t_len)
                            & (delta_h < TMPL_PAD_C)
                        ):
                            tmpl_base = slot64 * TMPL_LOOKAHEAD_C
                            ov_offs = tl.arange(0, TMPL_PAD_C)
                            ov_m = ov_offs < delta_h
                            ov_h = tl.load(
                                HistBuf + h_base + t_anc + ov_offs,
                                mask=ov_m & ((t_anc + ov_offs) < MAX_HIST),
                                other=-2,
                            )
                            ov_d = tl.load(
                                TmplDraft + tmpl_base + ov_offs,
                                mask=ov_m & (ov_offs < TMPL_LOOKAHEAD_C),
                                other=-3,
                            )
                            ov_bad = tl.sum(tl.where(ov_m & (ov_h != ov_d), 1, 0), axis=0)
                            if ov_bad == 0:
                                d0_t = tl.load(TmplDraft + tmpl_base + delta_h)
                                if (
                                    (d0_t >= 0)
                                    & (d0_t < VOCAB_SIZE)
                                    & ((not GATE_D0) | (d0_t == mtp_d0))
                                ):
                                    avail = t_len - delta_h
                                    if avail > STEPS:
                                        avail = STEPS
                                    if avail >= min_len:
                                        for j in range(STEPS):
                                            if j < avail:
                                                tok = tl.load(
                                                    TmplDraft + tmpl_base + delta_h + j
                                                ).to(tl.int64)
                                                tl.store(DraftTokens + j, tok)
                                                tl.store(VTConf + j, 1.0)
                                                if HAS_SPARSE_RS:
                                                    q_vals = tl.where(
                                                        koffs == 0, 1.0, 0.0
                                                    ).to(tl.float32)
                                                    qi_vals = tl.where(
                                                        koffs == 0, tok, 0
                                                    ).to(tl.int64)
                                                    tl.store(
                                                        DraftSupportProbs
                                                        + j * stride_sp_s
                                                        + koffs,
                                                        q_vals,
                                                        mask=koffs < K,
                                                    )
                                                    tl.store(
                                                        DraftSupportTokens
                                                        + j * stride_st_s
                                                        + koffs,
                                                        qi_vals,
                                                        mask=koffs < K,
                                                    )
                                            else:
                                                tl.store(VTConf + j, 0.0)
                                                if HAS_SPARSE_RS:
                                                    q_vals = tl.where(
                                                        koffs == 0, 1.0, 0.0
                                                    ).to(tl.float32)
                                                    qi_vals = tl.zeros(
                                                        (KB,), dtype=tl.int64
                                                    )
                                                    tl.store(
                                                        DraftSupportProbs
                                                        + j * stride_sp_s
                                                        + koffs,
                                                        q_vals,
                                                        mask=koffs < K,
                                                    )
                                                    tl.store(
                                                        DraftSupportTokens
                                                        + j * stride_st_s
                                                        + koffs,
                                                        qi_vals,
                                                        mask=koffs < K,
                                                    )
                                        tl.store(DLLengths, avail)
                                        tl.store(DLPredicate, False)
                                        tl.store(LastUsed + slot64, 2)
                                        tl.store(LastSteps + slot64, avail)
                                        tl.store(Stats + 1, tl.load(Stats + 1) + 1)
                                        did_hit = 1

                # Priority 5: Output-History 6-gram exact suffix match (e.g. agent-loop).
                if OUT_PLD:
                    if (did_hit == 0) & (H >= 10):
                        t5 = tl.load(HistBuf + h_base + H - 5)
                        t6 = tl.load(HistBuf + h_base + H - 6)
                        if (
                            (t1 >= 0)
                            & (t2 >= 0)
                            & (t3 >= 0)
                            & (t4 >= 0)
                            & (t5 >= 0)
                            & (t6 >= 0)
                        ):
                            h6 = _hash6(t6, t5, t4, t3, t2, t1, HT_MASK)
                            op = tl.load(OutHT + ht_base + h6)
                            if (op >= 6) & (op + 4 <= H):
                                o6 = tl.load(HistBuf + h_base + op - 6)
                                o5 = tl.load(HistBuf + h_base + op - 5)
                                o4 = tl.load(HistBuf + h_base + op - 4)
                                o3 = tl.load(HistBuf + h_base + op - 3)
                                o2 = tl.load(HistBuf + h_base + op - 2)
                                o1 = tl.load(HistBuf + h_base + op - 1)
                                if (
                                    (o6 == t6)
                                    & (o5 == t5)
                                    & (o4 == t4)
                                    & (o3 == t3)
                                    & (o2 == t2)
                                    & (o1 == t1)
                                ):
                                    d0 = tl.load(HistBuf + h_base + op)
                                    if (
                                        (d0 >= 0)
                                        & (d0 < VOCAB_SIZE)
                                        & ((not GATE_D0) | (d0 == mtp_d0))
                                    ):
                                        avail = H - op
                                        if avail > STEPS:
                                            avail = STEPS
                                        valid_len = 0
                                        ok2 = 1
                                        for j in range(STEPS):
                                            if (ok2 == 1) & (j < avail):
                                                tk = tl.load(
                                                    HistBuf + h_base + op + j
                                                )
                                                if (tk >= 0) & (tk < VOCAB_SIZE):
                                                    tl.store(
                                                        TempDraft + st_base + j, tk
                                                    )
                                                    valid_len += 1
                                                else:
                                                    ok2 = 0
                                        if valid_len >= min_len:
                                            for j in range(STEPS):
                                                if j < valid_len:
                                                    tok = tl.load(
                                                        TempDraft + st_base + j
                                                    ).to(tl.int64)
                                                    tl.store(DraftTokens + j, tok)
                                                    tl.store(VTConf + j, 1.0)
                                                    if HAS_SPARSE_RS:
                                                        q_vals = tl.where(
                                                            koffs == 0, 1.0, 0.0
                                                        ).to(tl.float32)
                                                        qi_vals = tl.where(
                                                            koffs == 0, tok, 0
                                                        ).to(tl.int64)
                                                        tl.store(
                                                            DraftSupportProbs
                                                            + j * stride_sp_s
                                                            + koffs,
                                                            q_vals,
                                                            mask=koffs < K,
                                                        )
                                                        tl.store(
                                                            DraftSupportTokens
                                                            + j * stride_st_s
                                                            + koffs,
                                                            qi_vals,
                                                            mask=koffs < K,
                                                        )
                                                else:
                                                    tl.store(VTConf + j, 0.0)
                                                    if HAS_SPARSE_RS:
                                                        q_vals = tl.where(
                                                            koffs == 0, 1.0, 0.0
                                                        ).to(tl.float32)
                                                        qi_vals = tl.zeros(
                                                            (KB,), dtype=tl.int64
                                                        )
                                                        tl.store(
                                                            DraftSupportProbs
                                                            + j * stride_sp_s
                                                            + koffs,
                                                            q_vals,
                                                            mask=koffs < K,
                                                        )
                                                        tl.store(
                                                            DraftSupportTokens
                                                            + j * stride_st_s
                                                            + koffs,
                                                            qi_vals,
                                                            mask=koffs < K,
                                                        )
                                            tl.store(DLLengths, valid_len)
                                            tl.store(DLPredicate, False)
                                            tl.store(LastUsed + slot64, 2)
                                            tl.store(LastSteps + slot64, valid_len)
                                            tl.store(Stats + 1, tl.load(Stats + 1) + 1)
                                            did_hit = 1

                if did_hit == 0:
                    tl.store(LastUsed + slot64, 0)
                    tl.store(Stats + 2, tl.load(Stats + 2) + 1)

    @triton.jit
    def _pld_commit_verify_kernel_impl(
        ReqPoolIndices,
        PoolToSlot,
        NextTokenIds,
        AcceptLens,
        PromptBuf,
        PromptLen,
        HistBuf,
        HistLen,
        PromptHT,
        OutHT,
        CursorP,
        ExactP,
        ExactRoff,
        ExactSkip,
        Cooldown,
        BadStreak,
        LastUsed,
        LastSteps,
        LastStateP,
        LastStateRoff,
        LastStateSkip,
        RulesCount,
        RulesSig0,
        RulesSig1,
        RulesDel,
        RulesInsLen,
        Stats,
        STRIDE: tl.constexpr,
        MAX_PROMPT: tl.constexpr,
        MAX_HIST: tl.constexpr,
        HT_STRIDE: tl.constexpr,
        HT_MASK: tl.constexpr,
        MAX_RULES: tl.constexpr,
        MAX_STEPS: tl.constexpr,
        USE_RULES: tl.constexpr,
        OUT_PLD: tl.constexpr,
        USE_COOLDOWN: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        req_idx = tl.load(ReqPoolIndices + row).to(tl.int64)
        slot = tl.load(PoolToSlot + req_idx)
        if slot >= 0:
            slot64 = slot.to(tl.int64)
            acc = tl.load(AcceptLens + row).to(tl.int32)
            if acc > 0:
                if acc > STRIDE:
                    acc = STRIDE
                matched = acc - 1

                H = tl.load(HistLen + slot64)
                P = tl.load(PromptLen + slot64)
                p_base = slot64 * MAX_PROMPT
                h_base = slot64 * MAX_HIST
                ht_base = slot64 * HT_STRIDE
                st_base = slot64 * MAX_STEPS
                r_base = slot64 * MAX_RULES

                # Append newly committed tokens to HistBuf.
                for j in range(STRIDE):
                    if j < acc:
                        pos = H + j
                        if pos < MAX_HIST:
                            tk = tl.load(NextTokenIds + row * STRIDE + j).to(tl.int32)
                            tl.store(HistBuf + h_base + pos, tk)

                H_new = H + acc
                if H_new > MAX_HIST:
                    H_new = MAX_HIST
                tl.store(HistLen + slot64, H_new)

                # Index newly delayed 6-grams into OutHT (delay 8 prevents self-match).
                if OUT_PLD:
                    if H_new >= 14:
                        e_start = H - 8
                        if e_start < 6:
                            e_start = 6
                        e_end = H_new - 8
                        for j in range(STRIDE):
                            e = e_start + j
                            if e <= e_end:
                                o6 = tl.load(HistBuf + h_base + e - 6)
                                o5 = tl.load(HistBuf + h_base + e - 5)
                                o4 = tl.load(HistBuf + h_base + e - 4)
                                o3 = tl.load(HistBuf + h_base + e - 3)
                                o2 = tl.load(HistBuf + h_base + e - 2)
                                o1 = tl.load(HistBuf + h_base + e - 1)
                                if (
                                    (o6 >= 0)
                                    & (o5 >= 0)
                                    & (o4 >= 0)
                                    & (o3 >= 0)
                                    & (o2 >= 0)
                                    & (o1 >= 0)
                                ):
                                    h6 = _hash6(o6, o5, o4, o3, o2, o1, HT_MASK)
                                    tl.store(OutHT + ht_base + h6, e)

                lu = tl.load(LastUsed + slot64)
                tl.store(LastUsed + slot64, 0)
                cur_p = tl.load(CursorP + slot64)

                if (lu == 1) | (lu == 3):
                    tl.atomic_add(Stats + 4, acc)
                    if USE_COOLDOWN:
                        # Only cool down on poor speculative P2/P3 probes (lu==1),
                        # never penalize an exact-cursor continuation (lu==3) that
                        # naturally reaches the end of a copied span.
                        if (lu == 1) & (matched < 3):
                            bs_cnt = tl.load(BadStreak + slot64) + 1
                            if bs_cnt > 4:
                                bs_cnt = 4
                            tl.store(BadStreak + slot64, bs_cnt)
                            tl.store(Cooldown + slot64, 1 << bs_cnt)
                        else:
                            tl.store(BadStreak + slot64, 0)
                            tl.store(Cooldown + slot64, 0)
                    L = tl.load(LastSteps + slot64)
                    if (L > 0) & (L <= MAX_STEPS):
                        if matched < L:
                            ep = tl.load(LastStateP + st_base + matched)
                            er = tl.load(LastStateRoff + st_base + matched)
                            es = tl.load(LastStateSkip + st_base + matched)
                        else:
                            # Full accept: advance state once past the bonus token!
                            wp = tl.load(LastStateP + st_base + L - 1)
                            wr = tl.load(LastStateRoff + st_base + L - 1)
                            ws = tl.load(LastStateSkip + st_base + L - 1)
                            ep = wp + 1
                            er = -1
                            es = 0
                            if USE_RULES:
                                if (ws == 0) & (wp >= 0) & (wp + 1 < P):
                                    n_rules = tl.load(RulesCount + slot64)
                                    if n_rules > 0:
                                        roffs = tl.arange(0, MAX_RULES)
                                        p0_tok = tl.load(PromptBuf + p_base + wp)
                                        p1_tok = tl.load(PromptBuf + p_base + wp + 1)
                                        rsig0 = tl.load(RulesSig0 + r_base + roffs)
                                        rsig1 = tl.load(RulesSig1 + r_base + roffs)
                                        rm = (
                                            (roffs < n_rules)
                                            & (rsig0 == p0_tok)
                                            & (rsig1 == p1_tok)
                                        )
                                        ridx = tl.min(
                                            tl.where(rm, roffs, 64), axis=0
                                        )
                                        if ridx < MAX_RULES:
                                            r_del = tl.load(RulesDel + r_base + ridx)
                                            r_ilen = tl.load(
                                                RulesInsLen + r_base + ridx
                                            )
                                            idx = tl.where(wr < 0, 0, wr)
                                            if idx + 1 < r_ilen:
                                                ep = wp
                                                er = idx + 1
                                                es = 0
                                            elif r_del == 0:
                                                ep = wp
                                                er = -1
                                                es = 1
                                            else:
                                                ep = wp + r_del
                                                er = -1
                                                es = 0
                        tl.store(ExactP + slot64, ep)
                        tl.store(ExactRoff + slot64, er)
                        tl.store(ExactSkip + slot64, es)
                        if (ep >= 0) & (ep < P):
                            tl.store(CursorP + slot64, ep)
                else:
                    if lu == 2:
                        tl.atomic_add(Stats + 5, acc)
                    else:
                        tl.atomic_add(Stats + 6, acc)
                    tl.store(ExactP + slot64, -1)
                    if (H_new >= 4) & (P >= 8):
                        t4 = tl.load(HistBuf + h_base + H_new - 4)
                        t3 = tl.load(HistBuf + h_base + H_new - 3)
                        t2 = tl.load(HistBuf + h_base + H_new - 2)
                        t1 = tl.load(HistBuf + h_base + H_new - 1)
                        if (t4 >= 0) & (t3 >= 0) & (t2 >= 0) & (t1 >= 0):
                            h4 = _hash4(t4, t3, t2, t1, HT_MASK)
                            pc = tl.load(PromptHT + ht_base + h4)
                            if (pc >= 4) & (pc < P):
                                v4 = tl.load(PromptBuf + p_base + pc - 4)
                                v3 = tl.load(PromptBuf + p_base + pc - 3)
                                v2 = tl.load(PromptBuf + p_base + pc - 2)
                                v1 = tl.load(PromptBuf + p_base + pc - 1)
                                if (v4 == t4) & (v3 == t3) & (v2 == t2) & (v1 == t1):
                                    near = (cur_p < 0) | (tl.abs(pc - cur_p) <= 256)
                                    ok_jump = near
                                    if (not near) & (H_new >= 6) & (pc >= 6):
                                        t6 = tl.load(HistBuf + h_base + H_new - 6)
                                        t5 = tl.load(HistBuf + h_base + H_new - 5)
                                        v6 = tl.load(PromptBuf + p_base + pc - 6)
                                        v5 = tl.load(PromptBuf + p_base + pc - 5)
                                        if (v6 == t6) & (v5 == t5):
                                            ok_jump = True
                                    if ok_jump:
                                        tl.store(CursorP + slot64, pc)
                                        if USE_COOLDOWN & (not near):
                                            tl.store(Cooldown + slot64, 0)
                                            tl.store(BadStreak + slot64, 0)

    _pld_build_prompt_ht_kernel = _pld_build_prompt_ht_kernel_impl
    _pld_append_prefill_bonus_kernel = _pld_append_prefill_bonus_kernel_impl
    _pld_try_propose_kernel = _pld_try_propose_kernel_impl
    _pld_commit_verify_kernel = _pld_commit_verify_kernel_impl
    _KERNELS_LOADED = True


class HybridPLDEngine:
    """Persistent GPU + async CPU Hybrid PLD engine attached to EagleDraftWorker."""

    def __init__(
        self,
        *,
        device,
        vocab_size: int,
        req_pool_size: int,
        max_slots: int,
        sparse_rs: bool,
        support_k: int,
        cfg: Optional[dict] = None,
    ) -> None:
        import torch
        import triton

        _ensure_kernels()
        self.cfg = hybrid_pld_config() if cfg is None else cfg
        self.device = device
        self.vocab_size = int(vocab_size)
        self.req_pool_size = int(req_pool_size)
        self.max_slots = max(int(max_slots), 8)
        self.sparse_rs = bool(sparse_rs)
        self.support_k = max(int(support_k), 1)
        self.support_kb = triton.next_power_of_2(self.support_k)
        self.max_prompt = int(self.cfg["max_prompt"])
        self.max_hist = int(self.cfg["max_hist"])
        self.use_rules = bool(self.cfg["edit_rules"])
        self.gate_d0 = bool(self.cfg["gate_d0"])
        self.out_pld = bool(self.cfg["out_pld"])
        self.use_cooldown = bool(self.cfg.get("use_cooldown", True))
        self.force_width = int(self.cfg["force_width"])
        self.sampling_min_p0 = float(self.cfg["sampling_min_p0"])
        self.v2_enabled = bool(self.cfg.get("v2_enabled", False))
        self.v2_tmpl = bool(self.cfg.get("v2_tmpl", False))
        self.v2_tmpl_w32 = self.v2_tmpl and bool(self.cfg.get("v2_tmpl_w32", False))
        self.digit_ids: tuple[int, ...] = tuple(
            self.cfg.get("digit_ids", DEFAULT_DIGIT_IDS)
        )

        # Static fixed-address GPU tensors (100% CUDA-graph safe)
        ht_stride = HT_SIZE + 1  # +1 dummy sentinel for masked CAS
        self.ht_stride = ht_stride
        with torch.device(device):
            self.pool_to_slot = torch.full((self.req_pool_size,), -1, dtype=torch.int32)
            self.prompt_buf = torch.full(
                (self.max_slots, self.max_prompt), -1, dtype=torch.int32
            )
            self.prompt_len = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.hist_buf = torch.full(
                (self.max_slots, self.max_hist), -1, dtype=torch.int32
            )
            self.hist_len = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.prompt_ht = torch.full(
                (self.max_slots, ht_stride), -1, dtype=torch.int32
            )
            self.out_ht = torch.full(
                (self.max_slots, ht_stride), -1, dtype=torch.int32
            )
            self.cursor_p = torch.full((self.max_slots,), -1, dtype=torch.int32)
            self.exact_p = torch.full((self.max_slots,), -1, dtype=torch.int32)
            self.exact_roff = torch.full((self.max_slots,), -1, dtype=torch.int32)
            self.exact_skip = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.cooldown = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.bad_streak = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.last_used = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.last_steps = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.last_state_p = torch.full(
                (self.max_slots, MAX_STEPS), -1, dtype=torch.int32
            )
            self.last_state_roff = torch.full(
                (self.max_slots, MAX_STEPS), -1, dtype=torch.int32
            )
            self.last_state_skip = torch.zeros(
                (self.max_slots, MAX_STEPS), dtype=torch.int32
            )
            self.temp_draft = torch.zeros(
                (self.max_slots, MAX_STEPS), dtype=torch.int32
            )
            self.rules_count = torch.zeros((self.max_slots,), dtype=torch.int32)
            self.rules_sig0 = torch.zeros(
                (self.max_slots, MAX_RULES), dtype=torch.int32
            )
            self.rules_sig1 = torch.zeros(
                (self.max_slots, MAX_RULES), dtype=torch.int32
            )
            self.rules_del = torch.zeros(
                (self.max_slots, MAX_RULES), dtype=torch.int32
            )
            self.rules_ins_len = torch.zeros(
                (self.max_slots, MAX_RULES), dtype=torch.int32
            )
            self.rules_ins = torch.zeros(
                (self.max_slots, MAX_RULES, MAX_INS), dtype=torch.int32
            )
            if self.v2_tmpl:
                self.tmpl_draft = torch.zeros(
                    (self.max_slots, TMPL_LOOKAHEAD), dtype=torch.int32
                )
                self.tmpl_len = torch.zeros((self.max_slots,), dtype=torch.int32)
                self.tmpl_anchor = torch.zeros((self.max_slots,), dtype=torch.int32)
            else:
                self.tmpl_draft = torch.empty((1,), dtype=torch.int32)
                self.tmpl_len = torch.empty((1,), dtype=torch.int32)
                self.tmpl_anchor = torch.empty((1,), dtype=torch.int32)
            # Stats[0..7]: ph, oh/tmpl, miss, d0_rej, ph_acc, oh/tmpl_acc, mtp_acc, exact_hits
            self.stats = torch.zeros((8,), dtype=torch.int32)

        # Host-side bookkeeping (keyed by req.rid)
        self._rid_to_slot: dict[object, int] = {}
        self._slot_to_rid: list[Optional[object]] = [None] * self.max_slots
        self._slot_to_pool_idx: list[int] = [-1] * self.max_slots
        self._learners: dict[object, HybridPLDHostLearner] = {}
        self._pending_rule_uploads: dict[
            int, tuple[int, list[int], list[int], list[int], list[int], list[list[int]]]
        ] = {}
        self._pending_tmpl_uploads: dict[int, tuple[int, int, list[int]]] = {}
        self._next_slot: int = 0
        self._cpu_steps: int = 0
        self.recommended_bs1_steps: Optional[int] = None

        vram_mb = (
            self.prompt_buf.numel()
            + self.hist_buf.numel()
            + self.prompt_ht.numel()
            + self.out_ht.numel()
        ) * 4 / 1e6
        logger.info(
            "[hb-v4-pld] HybridPLDEngine active: slots=%d max_prompt=%d max_hist=%d "
            "v2=%s(tmpl=%s tmpl_w32=%s) edit_rules=%s gate_d0=%s out_pld=%s cooldown=%s force_w=%d (~%.1f MB VRAM)",
            self.max_slots,
            self.max_prompt,
            self.max_hist,
            self.v2_enabled,
            self.v2_tmpl,
            self.v2_tmpl_w32,
            self.use_rules,
            self.gate_d0,
            self.out_pld,
            self.use_cooldown,
            self.force_width,
            vram_mb,
        )

    def clear(self) -> None:
        self.pool_to_slot.fill_(-1)
        self.prompt_len.zero_()
        self.hist_len.zero_()
        self.cursor_p.fill_(-1)
        self.exact_p.fill_(-1)
        self.cooldown.zero_()
        self.bad_streak.zero_()
        self.last_used.zero_()
        self.rules_count.zero_()
        if self.v2_tmpl:
            self.tmpl_len.zero_()
            self.tmpl_anchor.zero_()
        self._rid_to_slot.clear()
        self._slot_to_rid = [None] * self.max_slots
        self._slot_to_pool_idx = [-1] * self.max_slots
        self._learners.clear()
        self._pending_rule_uploads.clear()
        self._pending_tmpl_uploads.clear()
        self.recommended_bs1_steps = None

    def set_hb_bench_enabled(self, enabled: bool) -> None:
        """CUDA-graph-safe opt-in runtime toggle for hb-bench-v2."""
        self._hb_bench_disabled = not bool(enabled)
        if self._hb_bench_disabled:
            self.pool_to_slot.fill_(-1)
            self.recommended_bs1_steps = None

    def _alloc_slot(self, rid: object, req_pool_idx: int) -> int:
        existing = self._rid_to_slot.get(rid)
        if existing is not None:
            old_pidx = self._slot_to_pool_idx[existing]
            if old_pidx != req_pool_idx and 0 <= old_pidx < self.req_pool_size:
                self.pool_to_slot[old_pidx : old_pidx + 1].fill_(-1)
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
            self._learners.pop(evicted_rid, None)
        self._pending_rule_uploads.pop(slot, None)
        self._pending_tmpl_uploads.pop(slot, None)
        evicted_pidx = self._slot_to_pool_idx[slot]
        if 0 <= evicted_pidx < self.req_pool_size:
            self.pool_to_slot[evicted_pidx : evicted_pidx + 1].fill_(-1)

        self._rid_to_slot[rid] = slot
        self._slot_to_rid[slot] = rid
        self._slot_to_pool_idx[slot] = req_pool_idx
        if 0 <= req_pool_idx < self.req_pool_size:
            self.pool_to_slot[req_pool_idx : req_pool_idx + 1].fill_(slot)
        return slot

    def seed_prefill(self, batch, next_token_ids) -> None:
        """Seed prompt buffers on GPU during _draft_extend_for_prefill (zero D2H sync)."""
        import torch
        import triton

        if batch.forward_mode.is_idle() or getattr(self, "_hb_bench_disabled", False):
            return

        chunked_req = getattr(batch, "chunked_req", None)
        for i, req in enumerate(batch.reqs):
            pidx = getattr(req, "req_pool_idx", None)
            if pidx is None or not (0 <= pidx < self.req_pool_size):
                continue

            if getattr(req, "_hb_pld_seeded_engine", None) is not self:
                slot = self._alloc_slot(req.rid, pidx)
                learner = HybridPLDHostLearner(
                    req.origin_input_ids,
                    self.vocab_size,
                    enable_edit_rules=self.use_rules,
                    enable_think_tmpl=self.v2_tmpl,
                    digit_ids=self.digit_ids,
                    max_prompt=self.max_prompt,
                )
                self._learners[req.rid] = learner
                p_list = learner.prompt
                plen = len(p_list)

                # Reset slot state on GPU (no host sync!)
                self.prompt_len[slot : slot + 1].fill_(plen)
                self.hist_len[slot : slot + 1].fill_(0)
                self.cursor_p[slot : slot + 1].fill_(-1)
                self.exact_p[slot : slot + 1].fill_(-1)
                self.exact_roff[slot : slot + 1].fill_(-1)
                self.exact_skip[slot : slot + 1].fill_(0)
                self.cooldown[slot : slot + 1].fill_(0)
                self.bad_streak[slot : slot + 1].fill_(0)
                self.last_used[slot : slot + 1].fill_(0)
                self.rules_count[slot : slot + 1].fill_(0)
                self.prompt_ht[slot].fill_(-1)
                self.out_ht[slot].fill_(-1)
                if self.v2_tmpl:
                    self.tmpl_len[slot : slot + 1].fill_(0)
                    self.tmpl_anchor[slot : slot + 1].fill_(0)
                self._pending_rule_uploads.pop(slot, None)
                self._pending_tmpl_uploads.pop(slot, None)

                _pin = str(self.device).startswith("cuda") and torch.cuda.is_available()
                if plen > 0:
                    p_cpu = torch.tensor(p_list, dtype=torch.int32, pin_memory=_pin)
                    self.prompt_buf[slot, :plen].copy_(p_cpu, non_blocking=True)
                    if plen >= 4:
                        grid = (triton.cdiv(plen - 3, 256),)
                        _pld_build_prompt_ht_kernel[grid](
                            self.prompt_buf[slot],
                            self.prompt_ht[slot],
                            plen,
                            HT_STRIDE=self.ht_stride,
                            HT_MASK=HT_MASK,
                            BLOCK=256,
                            num_warps=4,
                        )

                # If retracted & re-prefilled with existing output_ids, seed them too.
                if req.output_ids:
                    o_tail = req.output_ids[-self.max_hist :]
                    olen = len(o_tail)
                    o_cpu = torch.tensor(
                        [
                            int(t) if 0 <= int(t) < self.vocab_size else -1
                            for t in o_tail
                        ],
                        dtype=torch.int32,
                        pin_memory=_pin,
                    )
                    self.hist_buf[slot, :olen].copy_(o_cpu, non_blocking=True)
                    self.hist_len[slot : slot + 1].fill_(olen)
                    rules_changed, _ = learner.observe_committed(o_tail)
                    if rules_changed:
                        self._pending_rule_uploads[slot] = learner.export_rules_lists()
                    if self.v2_tmpl and learner.tmpl_draft:
                        self._pending_tmpl_uploads[slot] = (
                            len(learner.tmpl_draft),
                            learner.tmpl_anchor_hlen,
                            list(learner.tmpl_draft),
                        )

                req._hb_pld_seeded_engine = self

            # On final prefill chunk, append the first emitted token (bonus_0) on GPU.
            if req is not chunked_req and getattr(req, "inflight_middle_chunks", 0) == 0:
                slot = self._rid_to_slot.get(req.rid)
                if slot is not None:
                    _pld_append_prefill_bonus_kernel[(1,)](
                        self.hist_buf[slot],
                        self.hist_len[slot : slot + 1],
                        next_token_ids[i : i + 1],
                        MAX_HIST=self.max_hist,
                        num_warps=1,
                    )

    def flush_pending_rule_uploads(self) -> None:
        """Flush queued edit-table & ThinkTmpl uploads on forward_stream (strictly ordered before draft)."""
        if not self._pending_rule_uploads and not self._pending_tmpl_uploads:
            return
        import torch

        _pin = str(self.device).startswith("cuda") and torch.cuda.is_available()
        if self._pending_rule_uploads:
            pending = self._pending_rule_uploads
            self._pending_rule_uploads = {}
            for slot, (count, sig0, sig1, dels, ilens, ins) in pending.items():
                self.rules_sig0[slot].copy_(
                    torch.tensor(sig0, dtype=torch.int32, pin_memory=_pin), non_blocking=True
                )
                self.rules_sig1[slot].copy_(
                    torch.tensor(sig1, dtype=torch.int32, pin_memory=_pin), non_blocking=True
                )
                self.rules_del[slot].copy_(
                    torch.tensor(dels, dtype=torch.int32, pin_memory=_pin), non_blocking=True
                )
                self.rules_ins_len[slot].copy_(
                    torch.tensor(ilens, dtype=torch.int32, pin_memory=_pin), non_blocking=True
                )
                self.rules_ins[slot].copy_(
                    torch.tensor(ins, dtype=torch.int32, pin_memory=_pin), non_blocking=True
                )
                self.rules_count[slot : slot + 1].fill_(count)

        if self._pending_tmpl_uploads and self.v2_tmpl:
            pending_t = self._pending_tmpl_uploads
            self._pending_tmpl_uploads = {}
            for slot, (t_len, t_anc, t_toks) in pending_t.items():
                if t_len > 0:
                    n_c = min(t_len, TMPL_LOOKAHEAD)
                    self.tmpl_draft[slot, :n_c].copy_(
                        torch.tensor(t_toks[:n_c], dtype=torch.int32, pin_memory=_pin),
                        non_blocking=True,
                    )
                    self.tmpl_anchor[slot : slot + 1].fill_(t_anc)
                    self.tmpl_len[slot : slot + 1].fill_(n_c)
                else:
                    self.tmpl_len[slot : slot + 1].fill_(0)

    def try_propose_gpu(
        self,
        *,
        req_pool_indices,
        draft_tokens,
        draft_support_probs,
        draft_support_tokens,
        vt_conf_buf,
        dl_lengths,
        dl_predicate,
        top_ks,
        num_steps: int,
    ) -> None:
        """Graph-safe bs=1 GPU lookup & zero-draft skip via DL conditional_if."""
        if num_steps <= 1 or num_steps > MAX_STEPS:
            return
        has_sparse = (
            self.sparse_rs
            and draft_support_probs is not None
            and draft_support_tokens is not None
        )
        sp_buf = draft_support_probs if has_sparse else draft_tokens
        st_buf = draft_support_tokens if has_sparse else draft_tokens
        _pld_try_propose_kernel[(1,)](
            req_pool_indices,
            self.pool_to_slot,
            self.prompt_buf,
            self.prompt_len,
            self.hist_buf,
            self.hist_len,
            self.prompt_ht,
            self.out_ht,
            self.cursor_p,
            self.exact_p,
            self.exact_roff,
            self.exact_skip,
            self.cooldown,
            self.last_used,
            self.last_steps,
            self.last_state_p,
            self.last_state_roff,
            self.last_state_skip,
            self.temp_draft,
            self.rules_count,
            self.rules_sig0,
            self.rules_sig1,
            self.rules_del,
            self.rules_ins_len,
            self.rules_ins,
            self.tmpl_draft,
            self.tmpl_len,
            self.tmpl_anchor,
            draft_tokens,
            sp_buf,
            st_buf,
            vt_conf_buf,
            dl_lengths,
            dl_predicate,
            top_ks,
            self.stats,
            stride_dt=draft_tokens.stride(0),
            stride_sp_b=sp_buf.stride(0) if has_sparse else 0,
            stride_sp_s=sp_buf.stride(1) if has_sparse else 0,
            stride_st_b=st_buf.stride(0) if has_sparse else 0,
            stride_st_s=st_buf.stride(1) if has_sparse else 0,
            stride_vc=vt_conf_buf.stride(0),
            STEPS=num_steps,
            K=self.support_k,
            KB=self.support_kb,
            VOCAB_SIZE=self.vocab_size,
            MAX_PROMPT=self.max_prompt,
            MAX_HIST=self.max_hist,
            HT_STRIDE=self.ht_stride,
            HT_MASK=HT_MASK,
            MAX_RULES=MAX_RULES,
            MAX_INS=MAX_INS,
            MAX_STEPS=MAX_STEPS,
            TMPL_LOOKAHEAD_C=TMPL_LOOKAHEAD,
            TMPL_PAD_C=TMPL_PAD,
            HAS_SPARSE_RS=has_sparse,
            USE_RULES=self.use_rules,
            USE_TMPL=self.v2_tmpl,
            GATE_D0=self.gate_d0,
            OUT_PLD=self.out_pld,
            USE_COOLDOWN=self.use_cooldown,
            SAMPLING_MIN_P0=self.sampling_min_p0,
            num_warps=4,
        )

    def commit_verify_gpu(
        self,
        *,
        req_pool_indices,
        next_token_ids,
        accept_lens,
        stride: int,
    ) -> None:
        """Append accepted tokens & advance GPU cursor immediately after verify (no sync)."""
        bs = int(req_pool_indices.shape[0])
        if bs <= 0 or stride <= 0:
            return
        _pld_commit_verify_kernel[(bs,)](
            req_pool_indices,
            self.pool_to_slot,
            next_token_ids,
            accept_lens,
            self.prompt_buf,
            self.prompt_len,
            self.hist_buf,
            self.hist_len,
            self.prompt_ht,
            self.out_ht,
            self.cursor_p,
            self.exact_p,
            self.exact_roff,
            self.exact_skip,
            self.cooldown,
            self.bad_streak,
            self.last_used,
            self.last_steps,
            self.last_state_p,
            self.last_state_roff,
            self.last_state_skip,
            self.rules_count,
            self.rules_sig0,
            self.rules_sig1,
            self.rules_del,
            self.rules_ins_len,
            self.stats,
            STRIDE=stride,
            MAX_PROMPT=self.max_prompt,
            MAX_HIST=self.max_hist,
            HT_STRIDE=self.ht_stride,
            HT_MASK=HT_MASK,
            MAX_RULES=MAX_RULES,
            MAX_STEPS=MAX_STEPS,
            USE_RULES=self.use_rules,
            OUT_PLD=self.out_pld,
            USE_COOLDOWN=self.use_cooldown,
            num_warps=1,
        )

    def release_request(self, req: object) -> None:
        """Release both host learner state and GPU slot mapping for a request."""
        if getattr(req, "_hb_pld_seeded_engine", None) is self:
            req._hb_pld_seeded_engine = None
        self._learners.pop(req.rid, None)
        slot = self._rid_to_slot.pop(req.rid, None)
        if slot is not None:
            self._slot_to_rid[slot] = None
            pidx = self._slot_to_pool_idx[slot]
            self._slot_to_pool_idx[slot] = -1
            self._pending_rule_uploads.pop(slot, None)
            self._pending_tmpl_uploads.pop(slot, None)
            if 0 <= pidx < self.req_pool_size:
                self.pool_to_slot[pidx : pidx + 1].fill_(-1)

    def on_tokens_committed_cpu(self, reqs: Sequence[object]) -> None:
        """Async CPU diff & ThinkTmpl learner called after copy_done in process_batch_result_decode."""
        surfing_tier = 0
        surfing_rem = 0
        max_tmpl_streak = 0
        log_stats = os.environ.get("SGLANG_HYBRID_PLD_LOG_STATS", "0") == "1"
        active_reqs = [r for r in reqs if not (r.finished() or r.is_retracted)]
        active_rules = 0
        for req in active_reqs:
            learner = self._learners.get(req.rid)
            if learner is None:
                continue
            out_ids = req.output_ids
            if len(out_ids) > learner.synced_len:
                old_tmpl_ver = learner._tmpl_version
                delta = out_ids[learner.synced_len :]
                rules_changed, _ = learner.observe_committed(delta)
                slot = self._rid_to_slot.get(req.rid)
                if rules_changed:
                    if slot is not None:
                        self._pending_rule_uploads[slot] = learner.export_rules_lists()
                    if log_stats and logger.isEnabledFor(logging.INFO):
                        logger.info(
                            "[hb-v4-pld] rules_updated rid=%s n_rules=%d rules=%s",
                            req.rid,
                            len(learner.edit_rules),
                            list(learner.edit_rules.items())[:4],
                        )
                if self.v2_tmpl and slot is not None and learner._tmpl_version != old_tmpl_ver:
                    t_len = len(learner.tmpl_draft)
                    if t_len > 0 or learner._last_uploaded_tmpl_len > 0:
                        self._pending_tmpl_uploads[slot] = (
                            t_len,
                            learner.tmpl_anchor_hlen,
                            list(learner.tmpl_draft) if t_len > 0 else [],
                        )
                        learner._last_uploaded_tmpl_len = t_len
            if learner.surfing_tier > 0:
                surfing_tier = max(surfing_tier, learner.surfing_tier)
                surfing_rem = max(surfing_rem, len(learner.prompt) - learner.cursor_p)
            if self.v2_tmpl and learner.tmpl_streak > max_tmpl_streak:
                max_tmpl_streak = learner.tmpl_streak
            active_rules = max(active_rules, len(learner.edit_rules))

        # Release finished/retracted requests from both host learner map and GPU slot table
        req_finished = False
        for req in reqs:
            if req.finished() or req.is_retracted:
                self.release_request(req)
                req_finished = True

        if len(active_reqs) == 1 and surfing_tier > 0 and self.force_width > 0:
            if (
                surfing_tier >= 2
                and self.force_width > 15
                and surfing_rem >= self.force_width + 4
            ):
                self.recommended_bs1_steps = self.force_width
            else:
                self.recommended_bs1_steps = min(self.force_width, 15)
        elif (
            len(active_reqs) == 1
            and self.v2_tmpl_w32
            and max_tmpl_streak >= 2
            and self.force_width > 15
        ):
            self.recommended_bs1_steps = self.force_width
        else:
            self.recommended_bs1_steps = None

        self._cpu_steps += 1
        if (
            log_stats
            and (self._cpu_steps % 250 == 0 or req_finished)
            and logger.isEnabledFor(logging.INFO)
        ):
            s = self.stats.cpu().tolist()
            ph, oh, ms, d0r, ph_acc, oh_acc, mtp_acc, ex_h = s
            tot = max(1, ph + oh + ms)
            logger.info(
                "[hb-v4-pld] stats: ph=%d(ex=%d,acc=%.2f) oh=%d(acc=%.2f) "
                "miss=%d(acc=%.2f) d0rej=%d rules=%d hit=%.3f",
                ph,
                ex_h,
                ph_acc / max(1, ph),
                oh,
                oh_acc / max(1, oh),
                ms,
                mtp_acc / max(1, ms),
                d0r,
                active_rules,
                (ph + oh) / tot,
            )
