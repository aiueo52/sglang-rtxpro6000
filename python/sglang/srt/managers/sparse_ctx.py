# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Hyperburst Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""SparseCtx: Classical-IR pure-``input_ids`` pre-prefill span selector.

100% scratch cleanroom implementation using only classical information-retrieval
and static embedding primitives (zero learned encoders, zero synthetic
``input_embeds`` injection, zero extra Transformer forward passes):

  1. Startup 1-time vocabulary normalization & rolling-hash LUT from
     ``tokenizer.json`` (no per-request string detokenization).
  2. 3-region prompt partition:
     ``[head anchor (sink)] + [middle archive] + [tail query window]``,
     with automatic extraction of the latest user query from chat-templated
     prompts.
  3. BPE-split-invariant compound identifier / multi-digit number / UUID /
     code-symbol canonicalization via associative 64-bit polynomial hashing.
  4. Okapi BM25 (Robertson & Walker 1994) over both compound canonical entities
     and normalized single tokens.
  5. Iterative multi-hop (default ``H=6``) co-occurrence entity graph expansion
     with same-line / same-paragraph decay for multi-hop variable tracking and
     entity/call chains.
  6. Static ``embed_tokens`` Bag-of-Embeddings cosine similarity (pre-projected
     once to CPU at startup: 0 GPU VRAM overhead, 0 CUDA stream syncs, 0 extra
     Transformer forward passes), fused via Reciprocal Rank Fusion (Cormack
     et al. 2009).
  7. Adaptive budget mode (``auto``: 2048 / 4096 / 8192 tok; ``fixed``: user
     budget) + strictly monotonic document-order span merging + discontinuity
     boundary metadata for Qwen3.8 Layer-2 PLE 3-gram & ``_short_conv``
     cross-span hygiene.

Opt-in via ``SGLANG_SPARSE_CTX_ENABLE=1`` (default ``0``). When disabled (or
under strict ``FLASH_NEXT_EDITION=normal`` without
``FLASH_NEXT_NORMAL_ALLOW_DIRTY=1``), this module is never initialized and
incurs 0.00% runtime overhead.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Token classification bitmask flags (uint8 per vocab ID)
# ---------------------------------------------------------------------------
FLAG_IDENT: int = 1 << 0          # Participates in ASCII identifier/number/UUID runs
FLAG_HAS_ALNUM: int = 1 << 1      # Contains at least one ASCII [A-Za-z0-9]
FLAG_CONT_LEFT: int = 1 << 2      # Starts with [A-Za-z0-9_-] (joins previous ident token)
FLAG_CONT_RIGHT: int = 1 << 3     # Ends with [A-Za-z0-9_-] (joined by next ident token)
FLAG_NONASCII_WORD: int = 1 << 4  # Standalone non-ASCII word token (e.g. CJK/Japanese)
FLAG_NEWLINE: int = 1 << 5        # Contains '\n'
FLAG_PARA_BREAK: int = 1 << 6     # Contains '\n\n' or '\r\n\r\n'
FLAG_HAS_DIGIT: int = 1 << 7      # Contains an ASCII digit '0'..'9'

# Associative odd prime base for 64-bit polynomial rolling hash (mod 2^64).
_HASH_BASE: int = 1000003
_HASH_MASK64: int = (1 << 64) - 1

# Compact grammatical stopword set (English + Japanese particles).
# Domain/task boilerplate (e.g. "VAR", "assigned", essay prose) is handled
# automatically by Robertson-Sparck Jones IDF and DF capping.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
        "by", "can", "could", "did", "do", "does", "doing", "done", "each",
        "few", "for", "from", "further", "had", "has", "have", "having",
        "he", "her", "here", "hers", "herself", "him", "himself", "his",
        "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
        "may", "me", "might", "more", "most", "must", "my", "myself", "no",
        "nor", "not", "now", "of", "off", "on", "once", "only", "or",
        "other", "our", "ours", "ourselves", "out", "over", "own", "same",
        "shall", "she", "should", "so", "some", "still", "such", "than",
        "that", "the", "their", "theirs", "them", "themselves", "then",
        "there", "these", "they", "this", "those", "through", "to", "too",
        "under", "until", "up", "very", "was", "we", "were", "what", "when",
        "where", "which", "while", "who", "whom", "whose", "why", "will",
        "with", "would", "you", "your", "yours", "yourself", "yourselves",
        "also", "about", "above", "after", "again", "all", "any", "because",
        "before", "below", "between", "both", "during", "even", "well",
        # Common Japanese particles / copula fragments
        "の", "は", "が", "を", "に", "で", "と", "も", "や", "か", "へ",
        "だ", "です", "ます", "した", "して", "する", "いる", "ある", "ない",
        "こと", "もの", "これ", "それ", "あれ", "この", "その", "あの",
        "ため", "よう", "から", "まで", "より", "など", "ので", "のに",
    }
)

# Short English boilerplate words suppressed as multi-hop expansion bridges
# (still allowed in BM25, just prevented from triggering hub expansion).
_EXPANSION_STOP_HASHES_WORDS: Tuple[str, ...] = (
    "var", "let", "const", "def", "class", "return", "import", "from",
    "true", "false", "none", "null", "int", "str", "float", "bool",
    "find", "give", "answer", "question", "text", "below", "above",
    "following", "please", "output", "only", "print", "user", "assistant",
    "system", "think",
)


def _truthy(val: Optional[str]) -> bool:
    if val is None:
        return False
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _parse_int(val: Optional[str], default: int, *, min_val: int = 0) -> int:
    if val is None or str(val).strip() == "":
        return default
    try:
        return max(min_val, int(str(val).strip()))
    except ValueError:
        return default


def _parse_float(
    val: Optional[str], default: float, *, min_val: float = 0.0, max_val: float = 1e9
) -> float:
    if val is None or str(val).strip() == "":
        return default
    try:
        v = float(str(val).strip())
        if not math.isfinite(v):
            return default
        return min(max_val, max(min_val, v))
    except ValueError:
        return default


def is_sparse_ctx_enabled(environ: Optional[Mapping[str, str]] = None) -> bool:
    """Return True iff SparseCtx is enabled and permitted under edition policy."""
    env = os.environ if environ is None else environ
    edition = env.get("FLASH_NEXT_EDITION", "").strip().lower()
    if edition == "normal" and not _truthy(env.get("FLASH_NEXT_NORMAL_ALLOW_DIRTY")):
        return False
    return _truthy(env.get("SGLANG_SPARSE_CTX_ENABLE", "0"))


@dataclass(frozen=True)
class SparseCtxConfig:
    """Configuration for SparseCtx classical-IR pre-prefill filtering."""

    enable: bool = False
    min_tokens: int = 4096
    mode: str = "auto"  # "auto" | "fixed"
    budget: int = 4096
    min_budget: int = 2048
    mid_budget: int = 4096
    max_budget: int = 8192
    sink_tokens: int = 64
    tail_tokens: int = 512
    window_tokens: int = 128
    halo_tokens: int = 16
    max_hops: int = 6
    hop_decay: float = 0.72
    cooc_radius: int = 24
    rrf_k: int = 60
    embed_dim: int = 64
    ple_hygiene: bool = True
    log_stats: bool = False


def sparse_ctx_config_from_env(
    environ: Optional[Mapping[str, str]] = None,
) -> SparseCtxConfig:
    env = os.environ if environ is None else environ
    enabled = is_sparse_ctx_enabled(env)
    mode = env.get("SGLANG_SPARSE_CTX_MODE", "auto").strip().lower()
    if mode not in ("auto", "fixed"):
        mode = "auto"
    min_budget = _parse_int(env.get("SGLANG_SPARSE_CTX_MIN_BUDGET"), 2048, min_val=256)
    mid_budget = _parse_int(
        env.get("SGLANG_SPARSE_CTX_MID_BUDGET"), max(4096, min_budget), min_val=min_budget
    )
    max_budget = _parse_int(
        env.get("SGLANG_SPARSE_CTX_MAX_BUDGET"), max(8192, mid_budget), min_val=mid_budget
    )
    return SparseCtxConfig(
        enable=enabled,
        min_tokens=_parse_int(env.get("SGLANG_SPARSE_CTX_MIN_TOKENS"), 4096, min_val=256),
        mode=mode,
        budget=_parse_int(env.get("SGLANG_SPARSE_CTX_BUDGET"), 4096, min_val=256),
        min_budget=min_budget,
        mid_budget=mid_budget,
        max_budget=max_budget,
        sink_tokens=_parse_int(env.get("SGLANG_SPARSE_CTX_SINK_TOKENS"), 64, min_val=0),
        tail_tokens=_parse_int(env.get("SGLANG_SPARSE_CTX_TAIL_TOKENS"), 512, min_val=32),
        window_tokens=_parse_int(env.get("SGLANG_SPARSE_CTX_WINDOW"), 128, min_val=32),
        halo_tokens=_parse_int(env.get("SGLANG_SPARSE_CTX_HALO"), 16, min_val=0),
        max_hops=_parse_int(env.get("SGLANG_SPARSE_CTX_HOPS"), 6, min_val=0),
        hop_decay=_parse_float(
            env.get("SGLANG_SPARSE_CTX_HOP_DECAY"), 0.72, min_val=0.1, max_val=1.0
        ),
        cooc_radius=_parse_int(env.get("SGLANG_SPARSE_CTX_COOC_RADIUS"), 24, min_val=4),
        rrf_k=_parse_int(env.get("SGLANG_SPARSE_CTX_RRF_K"), 60, min_val=1),
        embed_dim=_parse_int(env.get("SGLANG_SPARSE_CTX_EMBED_DIM"), 64, min_val=0),
        ple_hygiene=_truthy(env.get("SGLANG_SPARSE_CTX_PLE_HYGIENE", "1")),
        log_stats=_truthy(env.get("SGLANG_SPARSE_CTX_LOG_STATS", "0")),
    )


def parse_req_sparse_ctx_config(
    base: SparseCtxConfig,
    custom_params: Optional[Mapping[str, Any]],
) -> SparseCtxConfig:
    """Apply optional per-request overrides from ``sampling_params.custom_params``.

    Supports either a nested dict under ``custom_params["sparse_ctx"]`` or flat
    keys ``sparse_ctx_enable``, ``sparse_ctx_mode``, ``sparse_ctx_budget``,
    ``sparse_ctx_min_tokens``, ``sparse_ctx_hops``, ``sparse_ctx_ple_hygiene``.
    """
    if not custom_params or not isinstance(custom_params, Mapping):
        return base

    nested = custom_params.get("sparse_ctx")
    if isinstance(nested, Mapping):
        src: Dict[str, Any] = dict(nested)
    else:
        src = {}

    flat_map = {
        "sparse_ctx_enable": "enable",
        "sparse_ctx_mode": "mode",
        "sparse_ctx_budget": "budget",
        "sparse_ctx_min_tokens": "min_tokens",
        "sparse_ctx_hops": "hops",
        "sparse_ctx_window": "window_tokens",
        "sparse_ctx_sink_tokens": "sink_tokens",
        "sparse_ctx_tail_tokens": "tail_tokens",
        "sparse_ctx_ple_hygiene": "ple_hygiene",
    }
    for fk, nk in flat_map.items():
        if fk in custom_params and nk not in src:
            src[nk] = custom_params[fk]

    if not src:
        return base

    enable = base.enable
    if "enable" in src and src["enable"] is not None:
        v = src["enable"]
        enable = bool(v) if isinstance(v, bool) else _truthy(str(v))

    mode = base.mode
    if "mode" in src and src["mode"] is not None:
        m = str(src["mode"]).strip().lower()
        if m in ("auto", "fixed"):
            mode = m

    budget = (
        _parse_int(str(src["budget"]), base.budget, min_val=256)
        if "budget" in src and src["budget"] is not None
        else base.budget
    )
    min_tokens = (
        _parse_int(str(src["min_tokens"]), base.min_tokens, min_val=256)
        if "min_tokens" in src and src["min_tokens"] is not None
        else base.min_tokens
    )
    hops_val = src.get("hops", src.get("max_hops"))
    max_hops = (
        _parse_int(str(hops_val), base.max_hops, min_val=0)
        if hops_val is not None
        else base.max_hops
    )
    window_tokens = (
        _parse_int(str(src["window_tokens"]), base.window_tokens, min_val=32)
        if "window_tokens" in src and src["window_tokens"] is not None
        else base.window_tokens
    )
    sink_tokens = (
        _parse_int(str(src["sink_tokens"]), base.sink_tokens, min_val=0)
        if "sink_tokens" in src and src["sink_tokens"] is not None
        else base.sink_tokens
    )
    tail_tokens = (
        _parse_int(str(src["tail_tokens"]), base.tail_tokens, min_val=32)
        if "tail_tokens" in src and src["tail_tokens"] is not None
        else base.tail_tokens
    )
    ple_hygiene = base.ple_hygiene
    if "ple_hygiene" in src and src["ple_hygiene"] is not None:
        pv = src["ple_hygiene"]
        ple_hygiene = bool(pv) if isinstance(pv, bool) else _truthy(str(pv))

    return SparseCtxConfig(
        enable=enable,
        min_tokens=min_tokens,
        mode=mode,
        budget=budget,
        min_budget=base.min_budget,
        mid_budget=base.mid_budget,
        max_budget=base.max_budget,
        sink_tokens=sink_tokens,
        tail_tokens=tail_tokens,
        window_tokens=window_tokens,
        halo_tokens=base.halo_tokens,
        max_hops=max_hops,
        hop_decay=base.hop_decay,
        cooc_radius=base.cooc_radius,
        rrf_k=base.rrf_k,
        embed_dim=base.embed_dim,
        ple_hygiene=ple_hygiene,
        log_stats=base.log_stats,
    )


# ---------------------------------------------------------------------------
# Rolling polynomial hash helpers (associative mod 2^64, BPE-split invariant)
# ---------------------------------------------------------------------------
def _poly_hash_bytes(data: bytes) -> Tuple[int, int]:
    """Return ``(hash_u64, base^len mod 2^64)`` for byte sequence ``data``."""
    h = 0
    p = 1
    for b in data:
        h = (h * _HASH_BASE + (b + 1)) & _HASH_MASK64
        p = (p * _HASH_BASE) & _HASH_MASK64
    return h, p


_EXPANSION_STOP_HASHES: frozenset[int] = frozenset(
    _poly_hash_bytes(w.encode("ascii"))[0] for w in _EXPANSION_STOP_HASHES_WORDS
)


def _gpt2_unicode_to_bytes() -> Dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _is_ascii_ident_char(ch: str) -> bool:
    o = ord(ch)
    return (
        (48 <= o <= 57)   # 0-9
        or (65 <= o <= 90)  # A-Z
        or (97 <= o <= 122)  # a-z
        or o == 95  # _
        or o == 45  # -
    )


def _is_ascii_alnum(ch: str) -> bool:
    o = ord(ch)
    return (48 <= o <= 57) or (65 <= o <= 90) or (97 <= o <= 122)


def _is_ascii_digit(ch: str) -> bool:
    o = ord(ch)
    return 48 <= o <= 57


def _strip_edge_non_ident(s: str, *, keep_leading_hyphen: bool) -> str:
    n = len(s)
    lo = 0
    while lo < n:
        ch = s[lo]
        if _is_ascii_alnum(ch) or ch == "_" or (keep_leading_hyphen and ch == "-"):
            break
        lo += 1
    hi = n
    while hi > lo:
        ch = s[hi - 1]
        if _is_ascii_alnum(ch) or ch == "_" or ch == "-":
            break
        hi -= 1
    return s[lo:hi]


def _extract_nonascii_word(s: str) -> str:
    # Keep letter/ideograph characters for CJK / accented tokens.
    stripped = s.strip(" \t\r\n.,;:!?\"'()[]{}<>|/\\+-=*&^%$#@~`、。・「」『』（）【】《》！？：；ー—…")
    if not stripped:
        return ""
    if any(ord(ch) > 127 and ch.isalnum() for ch in stripped):
        return stripped.lower()
    return ""


# ---------------------------------------------------------------------------
# Startup 1-Time Vocabulary Normalization & Hash LUT
# ---------------------------------------------------------------------------
class VocabLUT:
    """Compact NumPy vocabulary LUT constructed once at startup.

    Enables zero-detokenization per-request normalization, BPE-split-invariant
    identifier/number/UUID canonicalization, paragraph/line boundary lookup,
    and chat-template user-query extraction.
    """

    def __init__(
        self,
        vocab_size: int,
        tok_to_norm: np.ndarray,
        tok_flags: np.ndarray,
        tok_hash_start: np.ndarray,
        tok_hash_cont: np.ndarray,
        tok_pow_cont: np.ndarray,
        tok_len_start: np.ndarray,
        tok_len_cont: np.ndarray,
        tok_is_stop_run: np.ndarray,
        tok_is_special: np.ndarray,
        tok_content_mask: np.ndarray,
        *,
        im_start_id: int = -1,
        im_end_id: int = -1,
        user_tok_ids: Tuple[int, ...] = (),
        assistant_tok_ids: Tuple[int, ...] = (),
        system_tok_ids: Tuple[int, ...] = (),
        question_mark_ids: Tuple[int, ...] = (),
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.tok_to_norm = tok_to_norm
        self.tok_flags = tok_flags
        self.tok_hash_start = tok_hash_start
        self.tok_hash_cont = tok_hash_cont
        self.tok_pow_cont = tok_pow_cont
        self.tok_len_start = tok_len_start
        self.tok_len_cont = tok_len_cont
        self.tok_is_stop_run = tok_is_stop_run
        self.tok_is_special = tok_is_special
        self.tok_content_mask = tok_content_mask
        self.im_start_id = int(im_start_id)
        self.im_end_id = int(im_end_id)
        self.user_tok_ids = frozenset(user_tok_ids)
        self.assistant_tok_ids = frozenset(assistant_tok_ids)
        self.system_tok_ids = frozenset(system_tok_ids)
        self.question_mark_ids = frozenset(question_mark_ids)
        self.num_norm_ids = int(tok_to_norm.max()) + 1 if vocab_size > 0 else 1

    @classmethod
    def from_token_pieces(
        cls,
        pieces: Sequence[str],
        *,
        special_ids: Optional[Set[int]] = None,
        vocab_size: int = 0,
    ) -> "VocabLUT":
        n = max(len(pieces), int(vocab_size))
        special_set = special_ids or set()

        tok_to_norm = np.zeros(n, dtype=np.int32)
        tok_flags = np.zeros(n, dtype=np.uint8)
        tok_hash_start = np.zeros(n, dtype=np.uint64)
        tok_hash_cont = np.zeros(n, dtype=np.uint64)
        tok_pow_cont = np.ones(n, dtype=np.uint64)
        tok_len_start = np.zeros(n, dtype=np.uint8)
        tok_len_cont = np.zeros(n, dtype=np.uint8)
        tok_is_stop_run = np.zeros(n, dtype=np.uint8)
        tok_is_special = np.zeros(n, dtype=np.uint8)
        tok_content_mask = np.zeros(n, dtype=np.bool_)

        norm_dict: Dict[str, int] = {}
        im_start_id = -1
        im_end_id = -1
        user_ids: List[int] = []
        assistant_ids: List[int] = []
        system_ids: List[int] = []
        qmark_ids: List[int] = []

        for tid in range(len(pieces)):
            s = pieces[tid]
            if not s:
                continue

            if s == "<|im_start|>":
                im_start_id = tid
                special_set = special_set | {tid}
            elif s == "<|im_end|>":
                im_end_id = tid
                special_set = special_set | {tid}
            elif s in ("<think>", "</think>", "<|endoftext|>", "<|eot_id|>"):
                special_set = special_set | {tid}

            if tid in special_set or (
                len(s) >= 5 and s.startswith("<|") and s.endswith("|>")
            ):
                tok_is_special[tid] = 1
                continue

            s_strip = s.strip()
            if s_strip == "user":
                user_ids.append(tid)
            elif s_strip == "assistant":
                assistant_ids.append(tid)
            elif s_strip == "system":
                system_ids.append(tid)
            if "?" in s or "？" in s:
                qmark_ids.append(tid)

            flags = 0
            if "\n" in s:
                flags |= FLAG_NEWLINE
                if "\n\n" in s or "\r\n\r\n" in s:
                    flags |= FLAG_PARA_BREAK

            has_ascii_alnum = any(_is_ascii_alnum(ch) for ch in s)
            has_ascii_digit = any(_is_ascii_digit(ch) for ch in s)
            if has_ascii_digit:
                flags |= FLAG_HAS_DIGIT

            nonascii_word = _extract_nonascii_word(s)
            if nonascii_word and not has_ascii_alnum:
                # Standalone CJK / non-ASCII word token
                flags |= FLAG_NONASCII_WORD
                b = nonascii_word.encode("utf-8")
                h, _ = _poly_hash_bytes(b)
                tok_hash_start[tid] = h
                tok_len_start[tid] = min(255, len(nonascii_word))
                if nonascii_word in _STOPWORDS:
                    tok_is_stop_run[tid] = 1
                else:
                    nid = norm_dict.get(nonascii_word)
                    if nid is None:
                        nid = len(norm_dict) + 1
                        norm_dict[nonascii_word] = nid
                    tok_to_norm[tid] = nid
                    tok_content_mask[tid] = True
                tok_flags[tid] = flags
                continue

            # Check ASCII identifier / number / connector participation
            core_cont = _strip_edge_non_ident(s, keep_leading_hyphen=True)
            core_start = _strip_edge_non_ident(s, keep_leading_hyphen=False)
            if core_cont:
                flags |= FLAG_IDENT
                if has_ascii_alnum:
                    flags |= FLAG_HAS_ALNUM
                if _is_ascii_ident_char(s[0]):
                    flags |= FLAG_CONT_LEFT
                if _is_ascii_ident_char(s[-1]):
                    flags |= FLAG_CONT_RIGHT

                b_start = core_start.lower().encode("ascii", errors="ignore")
                b_cont = core_cont.lower().encode("ascii", errors="ignore")
                hs, _ = _poly_hash_bytes(b_start)
                hc, pc = _poly_hash_bytes(b_cont)
                tok_hash_start[tid] = hs
                tok_hash_cont[tid] = hc
                tok_pow_cont[tid] = pc
                tok_len_start[tid] = min(255, len(b_start))
                tok_len_cont[tid] = min(255, len(b_cont))

                # Single-token stopword check (only applies if run_len == 1)
                low_single = core_start.strip("_-").lower()
                if not low_single or low_single in _STOPWORDS:
                    tok_is_stop_run[tid] = 1
                else:
                    # Single ASCII digits/letters are handled via compound runs
                    if len(low_single) >= 2 and not low_single.isdigit():
                        nid = norm_dict.get(low_single)
                        if nid is None:
                            nid = len(norm_dict) + 1
                            norm_dict[low_single] = nid
                        tok_to_norm[tid] = nid
                        tok_content_mask[tid] = True
                    elif low_single.isdigit() and len(low_single) >= 2:
                        nid = norm_dict.get(low_single)
                        if nid is None:
                            nid = len(norm_dict) + 1
                            norm_dict[low_single] = nid
                        tok_to_norm[tid] = nid
                        tok_content_mask[tid] = True
                    elif has_ascii_alnum and len(low_single) == 1:
                        # Single digit/letter contributes to compound runs & embeddings if needed
                        pass

            tok_flags[tid] = flags

        return cls(
            vocab_size=n,
            tok_to_norm=tok_to_norm,
            tok_flags=tok_flags,
            tok_hash_start=tok_hash_start,
            tok_hash_cont=tok_hash_cont,
            tok_pow_cont=tok_pow_cont,
            tok_len_start=tok_len_start,
            tok_len_cont=tok_len_cont,
            tok_is_stop_run=tok_is_stop_run,
            tok_is_special=tok_is_special,
            tok_content_mask=tok_content_mask,
            im_start_id=im_start_id,
            im_end_id=im_end_id,
            user_tok_ids=tuple(user_ids),
            assistant_tok_ids=tuple(assistant_ids),
            system_tok_ids=tuple(system_ids),
            question_mark_ids=tuple(qmark_ids),
        )

    @classmethod
    def from_tokenizer_json(
        cls,
        tokenizer_json_path: Union[str, Path],
        *,
        vocab_size: int = 0,
    ) -> "VocabLUT":
        t0 = time.perf_counter()
        path = Path(tokenizer_json_path)
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        model_obj = data.get("model", {})
        vocab: Dict[str, int] = model_obj.get("vocab", {})
        added: List[Dict[str, Any]] = data.get("added_tokens", [])

        # Detect byte-level BPE decoder
        decoder_cfg = data.get("decoder") or {}
        dec_type = str(decoder_cfg.get("type", ""))
        is_byte_level = "ByteLevel" in dec_type or any(
            "ByteLevel" in str(sub.get("type", ""))
            for sub in (decoder_cfg.get("decoders") or [])
            if isinstance(sub, dict)
        )
        u2b = _gpt2_unicode_to_bytes() if is_byte_level else None

        max_id = max(
            max(vocab.values(), default=-1),
            max((int(a["id"]) for a in added), default=-1),
            int(vocab_size) - 1,
        )
        n = max_id + 1
        pieces = [""] * n
        special_ids: Set[int] = set()

        if u2b is not None:
            for raw_tok, tid in vocab.items():
                try:
                    pieces[tid] = bytes(u2b[ch] for ch in raw_tok).decode(
                        "utf-8", errors="replace"
                    )
                except KeyError:
                    pieces[tid] = raw_tok
        else:
            for raw_tok, tid in vocab.items():
                pieces[tid] = raw_tok.replace("\u2581", " ")

        for entry in added:
            tid = int(entry["id"])
            if 0 <= tid < n:
                pieces[tid] = str(entry.get("content", ""))
                if entry.get("special", False):
                    special_ids.add(tid)

        lut = cls.from_token_pieces(pieces, special_ids=special_ids, vocab_size=n)
        logger.info(
            "[sparse_ctx] Built VocabLUT from %s: vocab=%d norm_terms=%d in %.1f ms",
            path.name,
            lut.vocab_size,
            lut.num_norm_ids,
            (time.perf_counter() - t0) * 1000.0,
        )
        return lut

    @classmethod
    def from_hf_tokenizer(cls, tokenizer: Any, *, vocab_size: int = 0) -> "VocabLUT":
        # Fast path: locate tokenizer.json in tokenizer's init_kwargs / name_or_path
        for cand in (
            getattr(tokenizer, "name_or_path", None),
            (getattr(tokenizer, "init_kwargs", None) or {}).get("tokenizer_file"),
        ):
            if not cand:
                continue
            p = Path(str(cand))
            if p.is_file() and p.name.endswith(".json"):
                return cls.from_tokenizer_json(p, vocab_size=vocab_size)
            if p.is_dir() and (p / "tokenizer.json").is_file():
                return cls.from_tokenizer_json(p / "tokenizer.json", vocab_size=vocab_size)

        # Fallback: extract vocab dict directly from HF tokenizer object
        vocab = tokenizer.get_vocab()
        max_id = max(max(vocab.values(), default=-1), int(vocab_size) - 1)
        n = max_id + 1
        pieces = [""] * n
        u2b = _gpt2_unicode_to_bytes()
        for raw_tok, tid in vocab.items():
            if 0 <= tid < n:
                try:
                    pieces[tid] = bytes(u2b[ch] for ch in raw_tok).decode(
                        "utf-8", errors="replace"
                    )
                except KeyError:
                    pieces[tid] = raw_tok.replace("\u2581", " ")
        special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
        return cls.from_token_pieces(pieces, special_ids=special_ids, vocab_size=n)


# ---------------------------------------------------------------------------
# Static embed_tokens Bag-of-Embeddings Index (0 Transformer forward passes)
# ---------------------------------------------------------------------------
def extract_embed_weight(model: Any) -> Optional[Any]:
    """Locate the static input embedding table ``embed_tokens.weight`` on a model."""
    if model is None:
        return None
    for getter in (
        lambda m: m.get_input_embeddings().weight,
        lambda m: m.model.get_input_embeddings().weight,
        lambda m: m.model.embed_tokens.weight,
        lambda m: m.language_model.model.embed_tokens.weight,
        lambda m: m.embed_tokens.weight,
    ):
        try:
            w = getter(model)
            if w is not None and hasattr(w, "shape") and len(w.shape) == 2:
                return w
        except Exception:
            continue
    return None


class StaticEmbedIndex:
    """CPU L2-normalized static token embedding table for <2 ms span cosine scoring.

    Built once at startup from ``embed_tokens.weight`` via deterministic
    randomized SVD projection to ``embed_dim`` (default 64). Occupies ~60 MB
    host RAM, 0 bytes GPU VRAM, and requires 0 CUDA stream syncs per request.
    """

    def __init__(self, table: np.ndarray) -> None:
        # table: float32 contiguous (vocab_size, dim), row-L2-normalized (0 for stopwords)
        self.table = np.ascontiguousarray(table, dtype=np.float32)
        self.vocab_size, self.dim = self.table.shape

    @classmethod
    def from_weight(
        cls,
        weight: Any,
        *,
        embed_dim: int = 64,
        content_mask: Optional[np.ndarray] = None,
        seed: int = 20260417,
    ) -> Optional["StaticEmbedIndex"]:
        if weight is None or embed_dim <= 0:
            return None
        t0 = time.perf_counter()

        # Accept either torch.Tensor or np.ndarray
        if isinstance(weight, np.ndarray):
            arr = np.asarray(weight, dtype=np.float32)
            v, d = arr.shape
            eff_dim = min(embed_dim, d, v)
            if d > eff_dim:
                rng = np.random.default_rng(seed)
                # Deterministic randomized SVD (1 power step) on CPU
                k_over = min(d, v, eff_dim + 16)
                omega = rng.standard_normal((d, k_over), dtype=np.float32)
                # Subsample rows for fast PCA basis if vocab is large
                stride = max(1, v // 16384)
                sub = arr[::stride]
                y = sub @ omega
                q, _ = np.linalg.qr(y, mode="reduced")
                b = q.T @ sub  # (r, d)
                _, _, vt = np.linalg.svd(b, full_matrices=False)
                proj = vt[:eff_dim].T.astype(np.float32)
                out = arr @ proj
            else:
                out = arr.copy()
        else:
            import torch

            with torch.no_grad():
                v, d = weight.shape
                dev = weight.device
                eff_dim = min(embed_dim, d, v)
                if d > eff_dim:
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    k_over = min(d, v, eff_dim + 16)
                    omega = torch.randn(
                        (d, k_over), generator=gen, dtype=torch.float32
                    ).to(device=dev)
                    # Subsample rows to keep peak scratch VRAM tiny (<32 MB)
                    stride = max(1, v // 16384)
                    sub = weight[::stride].float()
                    y = sub @ omega
                    q, _ = torch.linalg.qr(y)
                    b = q.T @ sub
                    _, _, vh = torch.linalg.svd(b, full_matrices=False)
                    proj = vh[:eff_dim].T.contiguous()  # (d, actual_dim) fp32 on dev
                    actual_dim = int(proj.shape[1])
                    del sub, y, q, b, vh, omega

                    # Project in chunks to keep extra VRAM negligible (~16 MB)
                    out = np.empty((v, actual_dim), dtype=np.float32)
                    chunk = 32768
                    for s0 in range(0, v, chunk):
                        s1 = min(v, s0 + chunk)
                        blk = weight[s0:s1].float() @ proj
                        out[s0:s1] = blk.cpu().numpy()
                    del proj
                else:
                    out = weight.float().cpu().numpy()

        norms = np.linalg.norm(out, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-8
        out[valid] /= norms[valid]
        out[~valid] = 0.0

        if content_mask is not None:
            m = min(len(content_mask), out.shape[0])
            out[:m][~content_mask[:m]] = 0.0

        idx = cls(out)
        logger.info(
            "[sparse_ctx] Built StaticEmbedIndex: shape=%s (%.1f MB CPU, 0 VRAM) in %.1f ms",
            tuple(idx.table.shape),
            idx.table.nbytes / 1e6,
            (time.perf_counter() - t0) * 1000.0,
        )
        return idx

    def score_spans(
        self,
        mid_ids: np.ndarray,
        query_ids: np.ndarray,
        window: int,
        num_spans: int,
        *,
        extra_rerank_spans: Optional[np.ndarray] = None,
        top_rerank: int = 48,
        assume_clipped: bool = False,
    ) -> np.ndarray:
        """Compute static Bag-of-Embeddings cosine similarity per span (<2 ms)."""
        scores = np.zeros(num_spans, dtype=np.float32)
        if num_spans == 0 or query_ids.size == 0:
            return scores

        q_clamped = (
            query_ids
            if assume_clipped
            else np.clip(query_ids, 0, self.vocab_size - 1)
        )
        q_vecs = self.table[q_clamped]
        q_sum = q_vecs.sum(axis=0)
        q_norm = float(np.linalg.norm(q_sum))
        if q_norm < 1e-7:
            return scores
        q_unit = (q_sum / q_norm).astype(np.float32, copy=False)

        # Stage 1: Full-vocab BLAS sgemv (248K x 64 @ 64 -> ~1.2 ms) + O(M) gather
        vocab_sim = self.table @ q_unit  # 0.0 for masked stopwords
        m_clamped = (
            mid_ids
            if assume_clipped
            else np.clip(mid_ids, 0, self.vocab_size - 1)
        )
        tok_sim = vocab_sim[m_clamped]

        full_len = num_spans * window
        if tok_sim.size == full_len:
            approx = tok_sim.reshape(num_spans, window).mean(axis=1)
        else:
            padded = np.zeros(full_len, dtype=np.float32)
            padded[: tok_sim.size] = tok_sim
            approx = padded.reshape(num_spans, window).mean(axis=1)

        scores[:] = approx

        # Stage 2: Exact L2-normalized span-mean cosine on top candidates
        k = min(top_rerank, num_spans)
        if k > 0:
            if num_spans > k:
                cand = np.argpartition(approx, -k)[-k:]
            else:
                cand = np.arange(num_spans, dtype=np.int32)
            if extra_rerank_spans is not None and extra_rerank_spans.size > 0:
                cand = np.unique(
                    np.concatenate(
                        [cand.astype(np.int32), extra_rerank_spans[:24].astype(np.int32)]
                    )
                )
            m_len = m_clamped.size
            for s in cand.tolist():
                a = s * window
                b = min(m_len, a + window)
                if b <= a:
                    continue
                span_sum = self.table[m_clamped[a:b]].sum(axis=0)
                sn = float(np.linalg.norm(span_sum))
                if sn > 1e-7:
                    scores[s] = float(np.dot(span_sum, q_unit)) / sn

        return scores


# ---------------------------------------------------------------------------
# Result Container & Core SparseCtx Engine
# ---------------------------------------------------------------------------
@dataclass
class SparseCtxResult:
    input_ids: Union[array, List[int]]
    span_boundaries: Tuple[int, ...]
    compacted: bool
    orig_len: int
    compacted_len: int
    selected_budget: int
    hops_triggered: int
    elapsed_ms: float
    mode_used: str
    intervals: List[Tuple[int, int]]
    ple_hygiene: bool = True


class SparseCtxEngine:
    """Classical-IR pure-``input_ids`` pre-prefill span selector."""

    def __init__(
        self,
        config: SparseCtxConfig,
        lut: VocabLUT,
        embed_index: Optional[StaticEmbedIndex] = None,
    ) -> None:
        self.config = config
        self.lut = lut
        self.embed_index = embed_index
        # Reusable 64 KB bloom table (uint16 low-bits filter for <0.3 ms/hop)
        self._bloom = np.zeros(65536, dtype=np.bool_)
        # Reusable norm-ID -> 1-based query-slot map (zero per-request allocation)
        self._norm_to_q = np.zeros(lut.num_norm_ids, dtype=np.int16)

    @classmethod
    def from_model(
        cls,
        config: SparseCtxConfig,
        *,
        tokenizer: Any = None,
        tokenizer_json_path: Optional[Union[str, Path]] = None,
        model: Any = None,
        embed_weight: Any = None,
        vocab_size: int = 0,
    ) -> "SparseCtxEngine":
        if tokenizer_json_path is not None and Path(tokenizer_json_path).is_file():
            lut = VocabLUT.from_tokenizer_json(tokenizer_json_path, vocab_size=vocab_size)
        elif tokenizer is not None:
            lut = VocabLUT.from_hf_tokenizer(tokenizer, vocab_size=vocab_size)
        else:
            raise ValueError(
                "SparseCtxEngine.from_model requires tokenizer_json_path or tokenizer"
            )

        w = embed_weight if embed_weight is not None else extract_embed_weight(model)
        embed_index = None
        if config.embed_dim > 0 and w is not None:
            embed_index = StaticEmbedIndex.from_weight(
                w,
                embed_dim=config.embed_dim,
                content_mask=lut.tok_content_mask,
            )
        return cls(config=config, lut=lut, embed_index=embed_index)

    def _to_np_int32(self, input_ids: Union[array, Sequence[int], np.ndarray]) -> np.ndarray:
        if isinstance(input_ids, np.ndarray):
            arr = input_ids.astype(np.int32, copy=False)
        elif isinstance(input_ids, array) and input_ids.typecode == "q":
            arr = np.frombuffer(input_ids, dtype=np.int64).astype(np.int32, copy=False)
        elif isinstance(input_ids, array) and input_ids.typecode == "i":
            arr = np.frombuffer(input_ids, dtype=np.int32)
        else:
            arr = np.asarray(input_ids, dtype=np.int32)
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= self.lut.vocab_size):
            return np.clip(arr, 0, self.lut.vocab_size - 1)
        return arr

    @staticmethod
    def _wrap_output_ids(
        template: Union[array, Sequence[int], np.ndarray],
        compacted_np: np.ndarray,
    ) -> Union[array, List[int]]:
        if isinstance(template, array):
            out = array(template.typecode)
            out.fromlist(compacted_np.tolist())
            return out
        return compacted_np.tolist()

    # ------------------------------------------------------------------
    # Vectorized compound identifier / number / UUID run canonicalization
    # ------------------------------------------------------------------
    def _extract_runs(
        self, seq_ids: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract BPE-split-invariant canonical runs in O(L) vectorized NumPy.

        Returns ``(run_starts, run_ends, run_hashes, run_char_lens,
        run_has_digit, tok_flags)``.
        """
        lut = self.lut
        m = seq_ids.size
        flags = lut.tok_flags[seq_ids]
        if m == 0:
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_u64 = np.empty(0, dtype=np.uint64)
            empty_b = np.empty(0, dtype=np.bool_)
            return empty_i32, empty_i32, empty_u64, empty_i32, empty_b, flags

        is_ident = (flags & FLAG_IDENT) != 0
        is_nonascii = (flags & FLAG_NONASCII_WORD) != 0

        joins_prev = np.zeros(m, dtype=np.bool_)
        if m > 1:
            joins_prev[1:] = (
                is_ident[1:]
                & is_ident[:-1]
                & ((flags[1:] & FLAG_CONT_LEFT) != 0)
                & ((flags[:-1] & FLAG_CONT_RIGHT) != 0)
            )

        starts_ident = is_ident & (~joins_prev)
        ends_ident = np.empty(m, dtype=np.bool_)
        if m > 1:
            ends_ident[:-1] = is_ident[:-1] & (~joins_prev[1:])
        ends_ident[-1] = is_ident[-1]

        run_starts = np.flatnonzero(starts_ident | is_nonascii).astype(np.int32)
        run_ends = (np.flatnonzero(ends_ident | is_nonascii) + 1).astype(np.int32)
        if run_starts.size == 0:
            empty_u64 = np.empty(0, dtype=np.uint64)
            empty_i32 = np.empty(0, dtype=np.int32)
            empty_b = np.empty(0, dtype=np.bool_)
            return run_starts, run_ends, empty_u64, empty_i32, empty_b, flags

        run_lens = run_ends - run_starts
        t0 = seq_ids[run_starts]
        t0_flags = flags[run_starts]
        run_hashes = lut.tok_hash_start[t0].copy()
        run_char_lens = lut.tok_len_start[t0].astype(np.int32)
        run_has_alnum = (t0_flags & (FLAG_HAS_ALNUM | FLAG_NONASCII_WORD)) != 0
        run_has_digit = (t0_flags & FLAG_HAS_DIGIT) != 0
        is_single_stop = (run_lens == 1) & (lut.tok_is_stop_run[t0] != 0)

        active = np.flatnonzero(run_lens > 1)
        if active.size > 0:
            max_steps = min(int(run_lens[active].max()), 64)
            with np.errstate(over="ignore"):
                for step in range(1, max_steps):
                    pos = run_starts[active] + step
                    tk = seq_ids[pos]
                    run_hashes[active] = (
                        run_hashes[active] * lut.tok_pow_cont[tk]
                        + lut.tok_hash_cont[tk]
                    )
                    run_char_lens[active] += lut.tok_len_cont[tk]
                    tk_f = flags[pos]
                    run_has_alnum[active] |= (tk_f & FLAG_HAS_ALNUM) != 0
                    run_has_digit[active] |= (tk_f & FLAG_HAS_DIGIT) != 0
                    active = active[run_lens[active] > (step + 1)]
                    if active.size == 0:
                        break

        is_nonascii_run = (t0_flags & FLAG_NONASCII_WORD) != 0
        valid = (
            run_has_alnum
            & (~is_single_stop)
            & ((run_char_lens >= 2) | is_nonascii_run)
        )
        run_hashes[~valid] = np.uint64(0)
        return run_starts, run_ends, run_hashes, run_char_lens, run_has_digit, flags

    # ------------------------------------------------------------------
    # Automatic user-query extraction from tail window (chat & raw prompts)
    # ------------------------------------------------------------------
    def _extract_query_slice(
        self,
        ids: np.ndarray,
        sink_end: int,
        tail_start: int,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Extract focused query tokens from the tail window (and head if needed).

        Handles:
          - Multi-turn chat templates (``<|im_start|>user ... <|im_end|>``)
          - Assistant generation prompt stripping (``<|im_start|>assistant\\n<think>\\n``)
          - Single-turn long prompts where the question sits in the final
            paragraph(s) of the tail window
          - Question-at-start prompts when the tail only holds a short cue like
            ``Answer:``
        """
        lut = self.lut
        tail = ids[tail_start:]
        t_len = tail.size
        if t_len == 0:
            return tail, None

        # 1. Strip trailing assistant generation turn / <|im_end|>
        end_idx = t_len
        if lut.im_start_id >= 0:
            im_starts = np.flatnonzero(tail == lut.im_start_id)
            if im_starts.size > 0:
                last_start = int(im_starts[-1])
                if (
                    last_start + 1 < t_len
                    and int(tail[last_start + 1]) in lut.assistant_tok_ids
                ):
                    end_idx = last_start
        if lut.im_end_id >= 0 and end_idx > 0:
            im_ends = np.flatnonzero(tail[:end_idx] == lut.im_end_id)
            if im_ends.size > 0 and int(im_ends[-1]) >= max(0, end_idx - 8):
                end_idx = int(im_ends[-1])

        user_tail = tail[:end_idx]
        if user_tail.size == 0:
            user_tail = tail

        # 2. If a <|im_start|>user turn begins inside tail, use that turn directly
        if lut.im_start_id >= 0:
            u_starts = np.flatnonzero(user_tail == lut.im_start_id)
            for pos in reversed(u_starts.tolist()):
                if (
                    pos + 1 < user_tail.size
                    and int(user_tail[pos + 1]) in lut.user_tok_ids
                ):
                    start_after_role = pos + 2
                    if (
                        start_after_role < user_tail.size
                        and (lut.tok_flags[user_tail[start_after_role]] & FLAG_NEWLINE) != 0
                    ):
                        start_after_role += 1
                    candidate = user_tail[start_after_role:]
                    if candidate.size >= 4:
                        return candidate, None

        # 3. Single-turn long prompt: isolate the final question paragraph(s)
        #    so preceding haystack filler inside the tail window does not dilute seeds.
        u_flags = lut.tok_flags[user_tail]
        u_len = user_tail.size
        if u_len > 32:
            # Find paragraph breaks (\n\n or consecutive \n\n) within last 192 tokens
            scan_lo = max(0, u_len - 192)
            para_mask = (u_flags[scan_lo:] & FLAG_PARA_BREAK) != 0
            if u_len - scan_lo > 1:
                nl = (u_flags[scan_lo:] & FLAG_NEWLINE) != 0
                para_mask[1:] |= nl[1:] & nl[:-1]
            para_pos = np.flatnonzero(para_mask) + scan_lo
            cut = None
            for p in reversed(para_pos.tolist()):
                rem = u_len - (p + 1)
                if rem < 4:
                    continue
                seg = user_tail[p + 1 :]
                seg_has_q = any(int(t) in lut.question_mark_ids for t in seg.tolist())
                seg_has_d = bool(np.any((lut.tok_flags[seg] & FLAG_HAS_DIGIT) != 0))
                seg_content = int(np.count_nonzero(lut.tok_content_mask[seg]))
                if rem >= 24 or seg_has_q or seg_has_d or seg_content >= 4:
                    cut = p + 1
                    break
            if cut is not None:
                focused = user_tail[cut:]
            elif u_len > 144:
                # Fall back to last 112 tokens (snapped to a newline if possible)
                nl_lo = max(0, u_len - 144)
                nl_pos = np.flatnonzero((u_flags[nl_lo:] & FLAG_NEWLINE) != 0)
                if nl_pos.size > 0:
                    abs_nl = nl_pos + nl_lo
                    chosen = None
                    for p in reversed(abs_nl.tolist()):
                        rem = u_len - (p + 1)
                        if not (4 <= rem <= 128):
                            continue
                        seg = user_tail[p + 1 :]
                        seg_has_q = any(int(t) in lut.question_mark_ids for t in seg.tolist())
                        seg_has_d = bool(np.any((lut.tok_flags[seg] & FLAG_HAS_DIGIT) != 0))
                        if rem >= 16 or seg_has_q or seg_has_d:
                            chosen = p + 1
                            break
                    focused = user_tail[chosen:] if chosen is not None else user_tail[-112:]
                else:
                    focused = user_tail[-112:]
            else:
                focused = user_tail
        else:
            focused = user_tail

        # 4. Check if the query might sit at the head (e.g. "Question: ...\n<doc>\nAnswer:")
        head_query: Optional[np.ndarray] = None
        focused_content = int(np.count_nonzero(lut.tok_content_mask[focused]))
        focused_has_digit = bool(np.any((lut.tok_flags[focused] & FLAG_HAS_DIGIT) != 0))
        if (focused_content < 4 and not focused_has_digit) and sink_end > 4:
            head_slice = ids[: min(sink_end + 64, tail_start)]
            # Strip <|im_start|>system ... <|im_end|> prefix if present
            h_start = 0
            if lut.im_start_id >= 0 and int(head_slice[0]) == lut.im_start_id:
                if head_slice.size > 1 and int(head_slice[1]) in lut.system_tok_ids:
                    if lut.im_end_id >= 0:
                        ends = np.flatnonzero(head_slice == lut.im_end_id)
                        if ends.size > 0:
                            h_start = int(ends[0]) + 1
            if h_start < head_slice.size:
                head_query = head_slice[h_start:]

        return focused, head_query

    # ------------------------------------------------------------------
    # Fast uint16-bloom-prefiltered uint64 hash search
    # ------------------------------------------------------------------
    def _find_hash_hits(
        self,
        run_hashes: np.ndarray,
        run_low16: np.ndarray,
        query_hashes: np.ndarray,
    ) -> np.ndarray:
        """Return indices in ``run_hashes`` matching any value in ``query_hashes``."""
        if query_hashes.size == 0 or run_hashes.size == 0:
            return np.empty(0, dtype=np.int32)
        bloom = self._bloom
        q_low = (query_hashes & np.uint64(0xFFFF)).astype(np.uint16)
        bloom[q_low] = True
        cand = np.flatnonzero(bloom[run_low16])
        bloom[q_low] = False
        if cand.size == 0:
            return np.empty(0, dtype=np.int32)
        if query_hashes.size == 1:
            return cand[run_hashes[cand] == query_hashes[0]].astype(np.int32)
        return cand[np.isin(run_hashes[cand], query_hashes)].astype(np.int32)

    # ------------------------------------------------------------------
    # Main filtering entry point
    # ------------------------------------------------------------------
    def filter_input_ids(
        self,
        input_ids: Union[array, Sequence[int], np.ndarray],
        req_cfg: Optional[SparseCtxConfig] = None,
    ) -> SparseCtxResult:
        cfg = self.config if req_cfg is None else req_cfg
        orig_len = len(input_ids)
        if not cfg.enable or orig_len < cfg.min_tokens:
            return SparseCtxResult(
                input_ids=input_ids if isinstance(input_ids, (array, list)) else list(input_ids),
                span_boundaries=(),
                compacted=False,
                orig_len=orig_len,
                compacted_len=orig_len,
                selected_budget=orig_len,
                hops_triggered=0,
                elapsed_ms=0.0,
                mode_used="bypass",
                intervals=[(0, orig_len)],
            )

        t0 = time.perf_counter()
        lut = self.lut
        ids = self._to_np_int32(input_ids)

        # --------------------------------------------------------------
        # 1. 3-Region Partition: [head anchor] + [middle archive] + [tail]
        # --------------------------------------------------------------
        sink_end = min(cfg.sink_tokens, orig_len // 4)
        # Preserve complete short system prompt header if it ends near sink_end
        if (
            sink_end > 0
            and lut.im_start_id >= 0
            and lut.im_end_id >= 0
            and int(ids[0]) == lut.im_start_id
            and orig_len > 2
            and int(ids[1]) in lut.system_tok_ids
        ):
            sys_scan_end = min(orig_len // 4, max(sink_end, 192))
            sys_ends = np.flatnonzero(ids[:sys_scan_end] == lut.im_end_id)
            if sys_ends.size > 0:
                sys_close = int(sys_ends[0]) + 1
                if sys_close < orig_len and (lut.tok_flags[ids[sys_close]] & FLAG_NEWLINE) != 0:
                    sys_close += 1
                if sys_close > sink_end:
                    sink_end = min(sys_close, 192)

        tail_len = min(cfg.tail_tokens, max(0, orig_len - sink_end))
        tail_start = orig_len - tail_len
        mid_len = tail_start - sink_end

        if mid_len <= cfg.window_tokens * 2:
            return SparseCtxResult(
                input_ids=input_ids if isinstance(input_ids, (array, list)) else list(input_ids),
                span_boundaries=(),
                compacted=False,
                orig_len=orig_len,
                compacted_len=orig_len,
                selected_budget=orig_len,
                hops_triggered=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                mode_used="bypass_short_mid",
                intervals=[(0, orig_len)],
            )

        mid_ids = ids[sink_end:tail_start]
        window = cfg.window_tokens
        num_spans = (mid_len + window - 1) // window

        # --------------------------------------------------------------
        # 2. Extract Query Seeds & Archive Compound Runs
        # --------------------------------------------------------------
        query_core, head_query = self._extract_query_slice(ids, sink_end, tail_start)
        _, _, q_hashes_raw, q_char_lens, q_has_digit, _ = self._extract_runs(query_core)
        q_valid_mask = q_hashes_raw != np.uint64(0)
        q_hashes_valid = q_hashes_raw[q_valid_mask]
        q_digit_valid = q_has_digit[q_valid_mask]
        q_clen_valid = q_char_lens[q_valid_mask]

        # Build query compound hash -> base weight map
        q_hash_weights: Dict[int, float] = {}
        for h_val, has_d, clen in zip(
            q_hashes_valid.tolist(), q_digit_valid.tolist(), q_clen_valid.tolist()
        ):
            w = 1.6 if has_d else (1.25 if clen >= 5 else 1.0)
            prev = q_hash_weights.get(h_val, 0.0)
            if w > prev:
                q_hash_weights[h_val] = w

        # Optional head query seeds (only when tail core is minimal e.g. "Answer:")
        if head_query is not None and head_query.size > 0:
            _, _, hq_raw, hq_clen, hq_dig, _ = self._extract_runs(head_query)
            hm = hq_raw != np.uint64(0)
            for h_val, has_d, clen in zip(
                hq_raw[hm].tolist(), hq_dig[hm].tolist(), hq_clen[hm].tolist()
            ):
                w = 1.4 if has_d else (1.1 if clen >= 5 else 0.9)
                if h_val not in q_hash_weights:
                    q_hash_weights[h_val] = w

        # Extract archive runs once (vectorized O(M))
        run_starts, run_ends, run_hashes, run_char_lens, run_has_digit, mid_flags = (
            self._extract_runs(mid_ids)
        )
        run_spans = (run_starts // window).astype(np.int32)
        run_low16 = (run_hashes & np.uint64(0xFFFF)).astype(np.uint16)

        # Span lengths for Okapi BM25 length normalization
        span_lens = np.full(num_spans, window, dtype=np.float32)
        rem_last = mid_len - (num_spans - 1) * window
        if rem_last > 0:
            span_lens[-1] = float(rem_last)
        avgdl = float(span_lens.mean()) if num_spans > 0 else float(window)
        k1 = 1.5
        b_bm25 = 0.75
        dl_norm = k1 * (1.0 - b_bm25 + b_bm25 * (span_lens / max(avgdl, 1.0)))

        bm25_scores = np.zeros(num_spans, dtype=np.float32)
        hit_positions_by_span: Dict[int, List[Tuple[int, int]]] = {}

        # --------------------------------------------------------------
        # 3. Signal 1: Okapi BM25 (Compound Canonical Runs + Single Tokens)
        # --------------------------------------------------------------
        max_expand_df = max(12, int(0.05 * num_spans))
        seed_frontier: Dict[int, Tuple[float, np.ndarray]] = {}

        if q_hash_weights and run_hashes.size > 0:
            q_unique_arr = np.fromiter(
                q_hash_weights.keys(), dtype=np.uint64, count=len(q_hash_weights)
            )
            all_hits = self._find_hash_hits(run_hashes, run_low16, q_unique_arr)
            if all_hits.size > 0:
                hit_h = run_hashes[all_hits]
                # Group hits by hash value (sorted small array -> O(hits log hits))
                order = np.argsort(hit_h, kind="mergesort")
                sorted_hits = all_hits[order]
                sorted_h = hit_h[order]
                uniq_h, idx_start, counts = np.unique(
                    sorted_h, return_index=True, return_counts=True
                )

                for h_val, i0, cnt in zip(
                    uniq_h.tolist(), idx_start.tolist(), counts.tolist()
                ):
                    occ = sorted_hits[i0 : i0 + cnt]
                    occ_spans = run_spans[occ]
                    tf = np.bincount(occ_spans, minlength=num_spans).astype(np.float32)
                    nz = np.flatnonzero(tf > 0)
                    df = int(nz.size)
                    if df == 0:
                        continue
                    idf = math.log(1.0 + (num_spans - df + 0.5) / (df + 0.5))
                    qw = q_hash_weights.get(h_val, 1.0)
                    # Strong boost for surgical rare identifier/number hits
                    rarity_boost = 1.45 if df <= max(8, int(0.02 * num_spans)) else 1.0
                    tf_nz = tf[nz]
                    bm25_scores[nz] += (
                        qw
                        * rarity_boost
                        * idf
                        * (tf_nz * (k1 + 1.0) / (tf_nz + dl_norm[nz]))
                    )

                    # Record exact token ranges for rare hits (for halo safety)
                    if df <= max_expand_df:
                        for r_idx in occ[:64].tolist():
                            sp = int(run_spans[r_idx])
                            hit_positions_by_span.setdefault(sp, []).append(
                                (int(run_starts[r_idx]), int(run_ends[r_idx]))
                            )
                        if h_val not in _EXPANSION_STOP_HASHES:
                            seed_frontier[h_val] = (qw * idf, occ)

        # Subword / normalized single-token BM25 via single-pass vectorized bincount
        q_norm_ids = lut.tok_to_norm[query_core]
        if head_query is not None and head_query.size > 0:
            q_norm_ids = np.concatenate([q_norm_ids, lut.tok_to_norm[head_query]])
        q_norm_unique = np.unique(q_norm_ids[q_norm_ids > 0])
        if q_norm_unique.size > 0:
            # Cap unique subword terms to 128 to keep bincount cache-resident
            if q_norm_unique.size > 128:
                q_norm_unique = q_norm_unique[:128]
            q_cnt = int(q_norm_unique.size)
            mid_norm = lut.tok_to_norm[mid_ids]
            n2q = self._norm_to_q
            n2q[q_norm_unique] = np.arange(1, q_cnt + 1, dtype=np.int16)
            q_slots = n2q[mid_norm]
            n2q[q_norm_unique] = 0
            hit_pos = np.flatnonzero(q_slots)
            if hit_pos.size > 0:
                local_q = (q_slots[hit_pos] - 1).astype(np.int32)
                occ_spans = (hit_pos // window).astype(np.int32)
                tf_mat = np.bincount(
                    local_q * num_spans + occ_spans, minlength=q_cnt * num_spans
                ).reshape(q_cnt, num_spans).astype(np.float32)
                dfs = np.count_nonzero(tf_mat, axis=1)
                keep = (dfs > 0) & (dfs <= int(0.40 * num_spans))
                if np.any(keep):
                    tf_k = tf_mat[keep]
                    df_k = dfs[keep].astype(np.float32)
                    idf_k = np.log(1.0 + (num_spans - df_k + 0.5) / (df_k + 0.5))[:, None]
                    bm25_scores += (
                        0.45 * idf_k * (tf_k * (k1 + 1.0) / (tf_k + dl_norm[None, :]))
                    ).sum(axis=0)

        # --------------------------------------------------------------
        # 4. Signal 2: Iterative Multi-Hop Co-Occurrence Entity Expansion
        # --------------------------------------------------------------
        hop_scores = np.zeros(num_spans, dtype=np.float32)
        hops_triggered = 0
        # Track spans reached by rare seed entities (not generic background BM25 hits)
        reached_spans: Set[int] = set()
        for _w, occ_arr in seed_frontier.values():
            reached_spans.update(np.unique(run_spans[occ_arr]).tolist())

        if cfg.max_hops > 0 and seed_frontier and run_hashes.size > 0:
            # Prefix sums for O(1) newline and paragraph-break checks
            is_nl = (mid_flags & FLAG_NEWLINE) != 0
            is_para = (mid_flags & FLAG_PARA_BREAK) != 0
            if mid_len > 1:
                is_para = is_para.copy()
                is_para[1:] |= is_nl[1:] & is_nl[:-1]
            nl_prefix = np.empty(mid_len + 1, dtype=np.int32)
            nl_prefix[0] = 0
            np.cumsum(is_nl, dtype=np.int32, out=nl_prefix[1:])
            para_prefix = np.empty(mid_len + 1, dtype=np.int32)
            para_prefix[0] = 0
            np.cumsum(is_para, dtype=np.int32, out=para_prefix[1:])

            visited: Set[int] = set(q_hash_weights.keys()) | set(_EXPANSION_STOP_HASHES)
            # Keep top 12 rarest/strongest initial seeds
            frontier_items = sorted(
                seed_frontier.items(), key=lambda kv: kv[1][0], reverse=True
            )[:12]
            cooc_rad = cfg.cooc_radius
            num_runs = int(run_hashes.size)
            rs_list = run_starts
            re_list = run_ends
            rh_list = run_hashes
            rd_list = run_has_digit

            for hop in range(1, cfg.max_hops + 1):
                if not frontier_items:
                    break
                decay = cfg.hop_decay ** hop
                cand_raw: Dict[int, float] = {}
                cand_has_digit: Dict[int, bool] = {}

                for _ent_h, (parent_w, occ_arr) in frontier_items:
                    # Cap occurrences per entity to bound work on repetitive prompts
                    for r_idx in occ_arr[:24].tolist():
                        p_s = int(rs_list[r_idx])
                        p_e = int(re_list[r_idx])
                        para_s = int(para_prefix[p_s])
                        para_e = int(para_prefix[p_e])
                        nl_s = int(nl_prefix[p_s])
                        nl_e = int(nl_prefix[p_e])

                        # Scan left within cooc_radius inside same paragraph
                        j = r_idx - 1
                        while j >= 0:
                            nb_e = int(re_list[j])
                            dist = p_s - nb_e
                            if dist > cooc_rad:
                                break
                            if int(para_prefix[nb_e]) != para_s:
                                break
                            nb_h = int(rh_list[j])
                            if nb_h != 0 and nb_h not in visited:
                                same_line = int(nl_prefix[nb_e]) == nl_s
                                dist_w = 1.0 / (1.0 + 0.15 * max(0, dist))
                                w_co = (1.0 if same_line else 0.35) * dist_w
                                cand_raw[nb_h] = cand_raw.get(nb_h, 0.0) + parent_w * w_co
                                if bool(rd_list[j]):
                                    cand_has_digit[nb_h] = True
                            j -= 1

                        # Scan right within cooc_radius inside same paragraph
                        j = r_idx + 1
                        while j < num_runs:
                            nb_s = int(rs_list[j])
                            dist = nb_s - p_e
                            if dist > cooc_rad:
                                break
                            if int(para_prefix[nb_s]) != para_e:
                                break
                            nb_h = int(rh_list[j])
                            if nb_h != 0 and nb_h not in visited:
                                same_line = int(nl_prefix[nb_s]) == nl_e
                                dist_w = 1.0 / (1.0 + 0.15 * max(0, dist))
                                w_co = (1.0 if same_line else 0.35) * dist_w
                                cand_raw[nb_h] = cand_raw.get(nb_h, 0.0) + parent_w * w_co
                                if bool(rd_list[j]):
                                    cand_has_digit[nb_h] = True
                            j += 1

                if not cand_raw:
                    break

                # Take top 48 candidates by raw co-occurrence strength for 1 vectorized lookup
                top_cands = sorted(cand_raw.items(), key=lambda kv: kv[1], reverse=True)[:48]
                cand_arr = np.fromiter(
                    (h for h, _ in top_cands), dtype=np.uint64, count=len(top_cands)
                )
                c_hits = self._find_hash_hits(run_hashes, run_low16, cand_arr)
                if c_hits.size == 0:
                    break

                ch_vals = run_hashes[c_hits]
                order = np.argsort(ch_vals, kind="mergesort")
                s_hits = c_hits[order]
                s_vals = ch_vals[order]
                u_ch, i_starts, i_cnts = np.unique(
                    s_vals, return_index=True, return_counts=True
                )

                scored_next: List[Tuple[float, int, np.ndarray, np.ndarray, float]] = []
                for h_val, i0, cnt in zip(
                    u_ch.tolist(), i_starts.tolist(), i_cnts.tolist()
                ):
                    occ = s_hits[i0 : i0 + cnt]
                    occ_sp = np.unique(run_spans[occ])
                    df = int(occ_sp.size)
                    if df == 0 or df > max_expand_df:
                        visited.add(h_val)
                        continue
                    idf = math.log(1.0 + (num_spans - df + 0.5) / (df + 0.5))
                    # Favor entities that bridge to at least one unreached span
                    has_new_span = any(int(sp) not in reached_spans for sp in occ_sp.tolist())
                    bridge_bonus = 2.0 if has_new_span else 0.6
                    digit_bonus = 1.25 if cand_has_digit.get(h_val, False) else 1.0
                    # Sharp IDF^1.5 + 1/(1+df) penalty keeps chain laser-focused vs boilerplate
                    prio = (
                        cand_raw[h_val]
                        * decay
                        * (idf ** 1.5)
                        * bridge_bonus
                        * digit_bonus
                        / (1.0 + 0.25 * df)
                    )
                    scored_next.append((prio, h_val, occ, occ_sp, idf))

                if not scored_next:
                    break

                scored_next.sort(key=lambda x: x[0], reverse=True)
                chosen = scored_next[:12]

                next_frontier: List[Tuple[int, Tuple[float, np.ndarray]]] = []
                hop_added_new = False
                for prio, h_val, occ, occ_sp, idf in chosen:
                    visited.add(h_val)
                    span_delta = float(decay * idf * (1.3 if cand_has_digit.get(h_val, False) else 1.0))
                    hop_scores[occ_sp] += span_delta
                    for sp in occ_sp.tolist():
                        if sp not in reached_spans:
                            reached_spans.add(sp)
                            hop_added_new = True
                    for r_idx in occ[:32].tolist():
                        sp = int(run_spans[r_idx])
                        hit_positions_by_span.setdefault(sp, []).append(
                            (int(run_starts[r_idx]), int(run_ends[r_idx]))
                        )
                    # Only continue expanding entities that occur >= 2 times or bridged a new span
                    if occ.size >= 2:
                        next_frontier.append((h_val, (min(prio, 10.0), occ)))

                if hop_added_new:
                    hops_triggered += 1
                frontier_items = next_frontier

        # --------------------------------------------------------------
        # 5. Signal 3: Static embed_tokens Bag-of-Embeddings Cosine (<2 ms)
        # --------------------------------------------------------------
        embed_scores: Optional[np.ndarray] = None
        if self.embed_index is not None:
            q_emb_ids = query_core
            if head_query is not None and head_query.size > 0:
                q_emb_ids = np.concatenate([query_core, head_query])
            lex_top_idx = np.flatnonzero((bm25_scores + hop_scores) > 0)
            if lex_top_idx.size > 32:
                combined_lh = bm25_scores + hop_scores
                lex_top_idx = lex_top_idx[
                    np.argpartition(combined_lh[lex_top_idx], -32)[-32:]
                ]
            embed_scores = self.embed_index.score_spans(
                mid_ids,
                q_emb_ids,
                window=window,
                num_spans=num_spans,
                extra_rerank_spans=lex_top_idx,
                top_rerank=48,
                assume_clipped=True,
            )

        # --------------------------------------------------------------
        # 6. Signal 4: Reciprocal Rank Fusion (RRF, Cormack et al. 2009)
        # --------------------------------------------------------------
        rrf_k = float(cfg.rrf_k)
        rrf_scores = np.zeros(num_spans, dtype=np.float32)

        def _add_rrf_list(vals: np.ndarray, weight: float, *, positive_only: bool) -> None:
            if positive_only:
                nz = np.flatnonzero(vals > 0)
                if nz.size == 0:
                    return
                # Stable descending sort (tie-break by span index)
                order = nz[np.argsort(-vals[nz], kind="mergesort")]
            else:
                order = np.argsort(-vals, kind="mergesort")
            ranks = np.arange(1, order.size + 1, dtype=np.float32)
            rrf_scores[order] += weight / (rrf_k + ranks)

        _add_rrf_list(bm25_scores, 1.0, positive_only=True)
        _add_rrf_list(hop_scores, 1.25, positive_only=True)
        if embed_scores is not None and np.any(embed_scores > 0):
            _add_rrf_list(embed_scores, 0.65, positive_only=False)

        # --------------------------------------------------------------
        # 7. Adaptive Budget Mode (auto: 2048/4096/8192 | fixed: budget)
        # --------------------------------------------------------------
        if cfg.mode == "fixed":
            target_budget = cfg.budget
            mode_used = f"fixed({target_budget})"
        else:
            target_budget, mode_used = self._choose_auto_budget(
                cfg, bm25_scores, hop_scores, hops_triggered
            )

        if target_budget >= orig_len:
            return SparseCtxResult(
                input_ids=input_ids if isinstance(input_ids, (array, list)) else list(input_ids),
                span_boundaries=(),
                compacted=False,
                orig_len=orig_len,
                compacted_len=orig_len,
                selected_budget=target_budget,
                hops_triggered=hops_triggered,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                mode_used=f"{mode_used}:no_shrink",
                intervals=[(0, orig_len)],
            )

        # --------------------------------------------------------------
        # 8. Greedy Span Selection + Halo + Monotonic Document-Order Merge
        # --------------------------------------------------------------
        archive_budget = max(0, target_budget - sink_end - tail_len)
        selected_intervals = self._select_and_merge_intervals(
            rrf_scores=rrf_scores,
            hit_positions_by_span=hit_positions_by_span,
            sink_end=sink_end,
            tail_start=tail_start,
            orig_len=orig_len,
            window=window,
            halo=cfg.halo_tokens,
            archive_budget=archive_budget,
            mid_flags=mid_flags,
        )

        # Construct pure raw input_ids in strictly ascending original order
        # and record exact discontinuity boundaries for Layer-2 PLE hygiene.
        slices = [ids[a:b] for a, b in selected_intervals]
        compacted_np = np.concatenate(slices) if slices else ids[:0]

        boundaries: List[int] = []
        cursor = 0
        for idx_iv, (a, b) in enumerate(selected_intervals):
            if idx_iv > 0 and a > selected_intervals[idx_iv - 1][1]:
                boundaries.append(cursor)
            cursor += b - a

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if cfg.log_stats:
            logger.info(
                "[sparse_ctx] %d -> %d tok (%.1fx) mode=%s hops=%d spans=%d bounds=%d in %.2f ms",
                orig_len,
                int(compacted_np.size),
                orig_len / max(int(compacted_np.size), 1),
                mode_used,
                hops_triggered,
                len(selected_intervals),
                len(boundaries),
                elapsed_ms,
            )

        return SparseCtxResult(
            input_ids=self._wrap_output_ids(input_ids, compacted_np),
            span_boundaries=tuple(boundaries),
            compacted=True,
            orig_len=orig_len,
            compacted_len=int(compacted_np.size),
            selected_budget=target_budget,
            hops_triggered=hops_triggered,
            elapsed_ms=elapsed_ms,
            mode_used=mode_used,
            intervals=selected_intervals,
            ple_hygiene=cfg.ple_hygiene,
        )

    @staticmethod
    def _choose_auto_budget(
        cfg: SparseCtxConfig,
        bm25_scores: np.ndarray,
        hop_scores: np.ndarray,
        hops_triggered: int,
    ) -> Tuple[int, str]:
        """Select 2048 / 4096 / 8192 token budget from score entropy, margin & hops."""
        combined = bm25_scores + hop_scores
        pos = combined[combined > 0]
        if pos.size == 0:
            # Pure semantic / zero lexical overlap -> broad budget
            return cfg.max_budget, f"auto_broad_sem({cfg.max_budget})"

        k = min(32, int(pos.size))
        if pos.size > k:
            top_vals = np.sort(np.partition(pos, -k)[-k:])[::-1]
        else:
            top_vals = np.sort(pos)[::-1]

        top1 = float(top_vals[0])
        top8 = float(top_vals[7]) if top_vals.size >= 8 else 0.0
        margin_ratio = top1 / (top8 + 1e-6)
        active_spans = int(np.count_nonzero(pos >= 0.20 * top1))

        if k >= 2:
            probs = top_vals / max(float(top_vals.sum()), 1e-12)
            entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
            h_norm = entropy / math.log(float(k))
        else:
            h_norm = 0.0

        # Tier 3: Broad diffuse prose question
        if (active_spans >= 18 and h_norm >= 0.80) or (
            h_norm >= 0.88 and margin_ratio < 1.6 and active_spans >= 10
        ):
            return cfg.max_budget, f"auto_broad({cfg.max_budget})"

        # Tier 2: Multi-hop chain or multi-key/value spread
        if hops_triggered >= 2 or active_spans >= 6 or margin_ratio < 2.2:
            return cfg.mid_budget, f"auto_multihop({cfg.mid_budget})"

        # Tier 1: Sharp single needle / rare identifier lookup
        return cfg.min_budget, f"auto_sharp({cfg.min_budget})"

    @staticmethod
    def _merge_intervals(
        intervals: List[Tuple[int, int]], *, bridge_gap: int = 0
    ) -> List[Tuple[int, int]]:
        if not intervals:
            return []
        intervals.sort(key=lambda x: (x[0], x[1]))
        merged: List[Tuple[int, int]] = [intervals[0]]
        for a, b in intervals[1:]:
            pa, pb = merged[-1]
            if a <= pb + bridge_gap:
                if b > pb:
                    merged[-1] = (pa, b)
            else:
                merged.append((a, b))
        return merged

    @staticmethod
    def _intervals_total_len(merged: List[Tuple[int, int]]) -> int:
        return sum(b - a for a, b in merged)

    def _select_and_merge_intervals(
        self,
        *,
        rrf_scores: np.ndarray,
        hit_positions_by_span: Dict[int, List[Tuple[int, int]]],
        sink_end: int,
        tail_start: int,
        orig_len: int,
        window: int,
        halo: int,
        archive_budget: int,
        mid_flags: np.ndarray,
    ) -> List[Tuple[int, int]]:
        num_spans = int(rrf_scores.size)
        mid_len = tail_start - sink_end

        if archive_budget <= 0 or num_spans == 0:
            base: List[Tuple[int, int]] = []
            if sink_end > 0:
                base.append((0, sink_end))
            if tail_start < orig_len:
                base.append((tail_start, orig_len))
            return self._merge_intervals(base, bridge_gap=0)

        # Rank spans descending by RRF score (deterministic tie-break by span index)
        order = np.argsort(-rrf_scores, kind="mergesort")
        picked: List[Tuple[int, int]] = []
        used = 0

        for sp in order.tolist():
            if used >= archive_budget:
                break
            a_rel = sp * window
            b_rel = min(mid_len, a_rel + window)

            # Expand by halo (and cover exact hit positions +/- halo)
            a_exp = max(0, a_rel - halo)
            b_exp = min(mid_len, b_rel + halo)
            hits_here = hit_positions_by_span.get(sp)
            if hits_here:
                min_h = min(h[0] for h in hits_here)
                max_h = max(h[1] for h in hits_here)
                a_exp = min(a_exp, max(0, min_h - halo))
                b_exp = max(b_exp, min(mid_len, max_h + halo))

            # Snap slightly to newline within +/-6 tokens when clean
            if a_exp > 0:
                snap_lo = max(0, a_exp - 6)
                nl_left = np.flatnonzero((mid_flags[snap_lo:a_exp] & FLAG_NEWLINE) != 0)
                if nl_left.size > 0:
                    a_exp = snap_lo + int(nl_left[-1]) + 1
            if b_exp < mid_len:
                snap_hi = min(mid_len, b_exp + 6)
                nl_right = np.flatnonzero((mid_flags[b_exp:snap_hi] & FLAG_NEWLINE) != 0)
                if nl_right.size > 0:
                    b_exp = b_exp + int(nl_right[0]) + 1

            cand_abs = (sink_end + a_exp, sink_end + b_exp)
            trial = self._merge_intervals(picked + [cand_abs], bridge_gap=0)
            trial_len = self._intervals_total_len(trial)
            if trial_len <= archive_budget:
                picked = trial
                used = trial_len
            else:
                # Trim candidate edge away from hit center to fit remaining budget
                rem = archive_budget - used
                if rem >= 32:
                    if hits_here:
                        center = sink_end + (
                            min(h[0] for h in hits_here) + max(h[1] for h in hits_here)
                        ) // 2
                    else:
                        center = (cand_abs[0] + cand_abs[1]) // 2
                    half = rem // 2
                    ta = max(sink_end, center - half)
                    tb = min(tail_start, ta + rem)
                    ta = max(sink_end, tb - rem)
                    if tb > ta:
                        trial2 = self._merge_intervals(picked + [(ta, tb)], bridge_gap=0)
                        if self._intervals_total_len(trial2) <= archive_budget:
                            picked = trial2
                            used = self._intervals_total_len(trial2)
                break

        # Combine with head anchor and tail window, bridging tiny gaps <= 8 tokens
        # only if total remains <= sink_end + archive_budget + (orig_len - tail_start).
        all_iv: List[Tuple[int, int]] = []
        if sink_end > 0:
            all_iv.append((0, sink_end))
        all_iv.extend(picked)
        if tail_start < orig_len:
            all_iv.append((tail_start, orig_len))
        return self._merge_intervals(all_iv, bridge_gap=0)

    def maybe_filter_request(
        self,
        input_ids: Union[array, Sequence[int], np.ndarray],
        sampling_params: Any = None,
    ) -> Optional[SparseCtxResult]:
        """Scheduler-facing wrapper supporting per-request ``custom_params`` overrides."""
        custom_params = (
            getattr(sampling_params, "custom_params", None)
            if sampling_params is not None
            else None
        )
        req_cfg = parse_req_sparse_ctx_config(self.config, custom_params)
        if not req_cfg.enable or len(input_ids) < req_cfg.min_tokens:
            return None
        return self.filter_input_ids(input_ids, req_cfg=req_cfg)


# ---------------------------------------------------------------------------
# Qwen3.8 Layer-2 PLE Cross-Span Boundary Hygiene Helpers (PyTorch)
# ---------------------------------------------------------------------------
def _segment_ids_for_positions(
    positions: Any,
    boundaries: Sequence[int],
) -> Any:
    """Return integer segment ID for each absolute sequence position.

    Position ``p`` belongs to segment ``k`` where ``k`` is the number of
    discontinuity boundaries ``<= p``. Positions ``< 0`` receive segment ``-1``.
    """
    import torch

    if not boundaries:
        return torch.where(
            positions >= 0,
            torch.zeros_like(positions),
            torch.full_like(positions, -1),
        )
    b_tensor = torch.tensor(boundaries, device=positions.device, dtype=positions.dtype)
    seg = torch.searchsorted(b_tensor, positions, right=True)
    return torch.where(positions >= 0, seg, torch.full_like(seg, -1))


def apply_ple_ngram_boundary_mask(
    contexts: Any,
    req_indices: Any,
    token_offsets: Any,
    extend_prefix_lens: Sequence[int],
    boundaries_per_req: Sequence[Optional[Sequence[int]]],
    eos_token_id: int,
) -> Any:
    """Mask 3-gram (or general N-gram) history slots that cross a span boundary.

    ``contexts`` has shape ``(N_tokens, ngram_size)``, where column ``-1`` is
    the current token at absolute position ``pos = prefix_len + token_offset``,
    and column ``ngram_size - 1 - shift`` is the token at ``pos - shift``.
    Any slot with ``seg_id(pos - shift) != seg_id(pos)`` is replaced by
    ``eos_token_id`` so prior unrelated span tokens cannot contaminate the
    PLE N-gram hash of the next span.
    """
    import torch

    ngram_size = int(contexts.shape[1])
    if ngram_size < 2 or contexts.shape[0] == 0:
        return contexts

    out = contexts.clone()
    eos_val = int(eos_token_id)

    for r_idx, b_list in enumerate(boundaries_per_req):
        if not b_list:
            continue
        prefix_len = int(extend_prefix_lens[r_idx]) if r_idx < len(extend_prefix_lens) else 0
        row_mask = req_indices == r_idx
        if not bool(row_mask.any()):
            continue
        row_tok_idx = torch.nonzero(row_mask, as_tuple=False).squeeze(-1)
        abs_pos = token_offsets.index_select(0, row_tok_idx) + prefix_len
        seg_cur = _segment_ids_for_positions(abs_pos, b_list)
        for shift in range(1, ngram_size):
            col = ngram_size - 1 - shift
            seg_prev = _segment_ids_for_positions(abs_pos - shift, b_list)
            cross = seg_prev != seg_cur
            if bool(cross.any()):
                out[row_tok_idx[cross], col] = eos_val
    return out


def apply_ple_ngram_commit_mask(
    next_context: Any,
    end_positions: Sequence[int],
    boundaries_per_req: Sequence[Optional[Sequence[int]]],
    eos_token_id: int,
) -> Any:
    """Mask committed N-gram history columns that belong to an earlier segment.

    ``next_context`` has shape ``(B, ngram_size - 1)`` holding the last
    ``K = ngram_size - 1`` tokens ending at ``end_pos - 1``. Any slot whose
    segment differs from ``end_pos - 1`` is replaced by ``eos_token_id``.
    """
    import torch

    k = int(next_context.shape[1])
    if k <= 1 or next_context.shape[0] == 0:
        return next_context

    out = next_context
    cloned = False
    eos_val = int(eos_token_id)
    for r_idx, b_list in enumerate(boundaries_per_req):
        if not b_list or r_idx >= next_context.shape[0]:
            continue
        end_pos = int(end_positions[r_idx])
        if end_pos <= 0:
            continue
        pos = torch.arange(
            end_pos - k, end_pos, device=next_context.device, dtype=torch.long
        )
        segs = _segment_ids_for_positions(pos, b_list)
        cross = segs != segs[-1]
        if bool(cross.any()):
            if not cloned:
                out = next_context.clone()
                cloned = True
            out[r_idx, cross] = eos_val
    return out


def apply_ple_short_conv_boundary_reset(
    conv_output: Any,
    conv_input: Any,
    conv_weight: Any,
    lengths: Any,
    extend_prefix_lens: Sequence[int],
    boundaries_per_req: Sequence[Optional[Sequence[int]]],
    *,
    dilation: int = 3,
    next_state: Optional[Any] = None,
) -> Tuple[Any, Optional[Any]]:
    """Zero cross-span taps in Layer-2 PLE dilated ``_short_conv`` at span seams.

    ``conv_input`` has shape ``(B, C, state_len + row_width)`` where
    ``state_len = (kernel_size - 1) * dilation`` (9 for ``kernel_size=4,
    dilation=3``). ``conv_output`` has shape ``(B, row_width, C)`` (pre-SiLU).

    Only output positions within ``state_len`` tokens after a discontinuity
    boundary are recomputed using exact segment-masked taps; all interior
    positions keep the exact cuDNN ``F.conv1d`` output unchanged. If
    ``next_state`` ``(B, C, state_len)`` is provided, trailing state columns
    from earlier segments than the chunk's last token are also zeroed.
    """
    import torch

    kernel_size = int(conv_weight.shape[-1])
    state_len = (kernel_size - 1) * int(dilation)
    if state_len <= 0 or conv_output.shape[0] == 0:
        return conv_output, next_state

    # w: (C, kernel_size) in conv_output dtype
    w = conv_weight.squeeze(1).to(dtype=conv_output.dtype)
    out = conv_output
    out_cloned = False
    state_out = next_state
    state_cloned = False

    lengths_list = (
        lengths.tolist() if isinstance(lengths, torch.Tensor) else list(lengths)
    )
    device = conv_input.device

    for r_idx, b_list in enumerate(boundaries_per_req):
        if not b_list or r_idx >= conv_output.shape[0]:
            continue
        seq_len = int(lengths_list[r_idx])
        if seq_len <= 0:
            continue
        prefix_len = int(extend_prefix_lens[r_idx]) if r_idx < len(extend_prefix_lens) else 0

        # Segment IDs covering conv_input[:, :, :state_len + seq_len]
        # Index `state_len + j` corresponds to absolute position `prefix_len + j`.
        full_pos = torch.arange(
            prefix_len - state_len,
            prefix_len + seq_len,
            device=device,
            dtype=torch.long,
        )
        full_seg = _segment_ids_for_positions(full_pos, b_list)
        cur_seg = full_seg[state_len:]  # (seq_len,)
        # Only positions where at least one earlier tap lands in a DIFFERENT real segment (>= 0)
        cross_any = torch.zeros(seq_len, device=device, dtype=torch.bool)
        for t_idx in range(kernel_size - 1):
            t_off = t_idx * int(dilation)
            tap_seg = full_seg[t_off : t_off + seq_len]
            cross_any |= (tap_seg >= 0) & (tap_seg != cur_seg)

        affected = torch.nonzero(cross_any, as_tuple=False).squeeze(-1)
        if affected.numel() > 0:
            if not out_cloned:
                out = conv_output.clone()
                out_cloned = True
            u = conv_input[r_idx]  # (C, state_len + row_width)
            seg_a = cur_seg.index_select(0, affected)  # (K,)
            # Accumulate exact masked depthwise dilated conv taps:
            # tap t in 0..kernel_size-1 reads col `affected + t * dilation`
            acc = None
            for t_idx in range(kernel_size):
                cols = affected + t_idx * int(dilation)
                tap_u = u.index_select(1, cols)  # (C, K)
                tap_w = w[:, t_idx : t_idx + 1]  # (C, 1)
                if t_idx < kernel_size - 1:
                    tap_seg = full_seg.index_select(0, cols)
                    valid = (tap_seg == seg_a).to(dtype=conv_output.dtype).unsqueeze(0)
                    term = (tap_w * tap_u) * valid
                else:
                    # Current token (t_idx == kernel_size - 1) is always same segment
                    term = tap_w * tap_u
                acc = term if acc is None else (acc + term)
            out[r_idx, affected, :] = acc.transpose(0, 1)

        if state_out is not None and r_idx < state_out.shape[0]:
            end_seg = full_seg[state_len + seq_len - 1]
            tail_segs = full_seg[seq_len : seq_len + state_len]
            bad_cols = tail_segs != end_seg
            if bool(bad_cols.any()):
                if not state_cloned:
                    state_out = state_out.clone()
                    state_cloned = True
                state_out[r_idx, :, bad_cols] = 0

    return out, state_out
