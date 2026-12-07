# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

import json
from abc import ABC, abstractmethod
from array import array
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

import dill
import orjson
import torch

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


@lru_cache(maxsize=None)
def _cache_from_str(json_str: str):
    """Deserialize a json string to a Callable object.
    This function is cached to avoid redundant deserialization.
    """
    data = orjson.loads(json_str)
    return dill.loads(bytes.fromhex(data["callable"]))


class CustomLogitProcessor(ABC):
    """Abstract base class for callable functions."""

    @abstractmethod
    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        """Define the callable behavior."""
        raise NotImplementedError

    @classmethod
    def to_str(cls) -> str:
        """Serialize the callable function to a JSON-compatible string."""
        return json.dumps({"callable": dill.dumps(cls).hex()})

    @classmethod
    def from_str(cls, json_str: str):
        """Deserialize a callable function from a JSON string."""
        return _cache_from_str(json_str)()


class DisallowedTokensLogitsProcessor(CustomLogitProcessor):
    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        disallowed_token_ids = custom_param_list[0]["token_ids"]
        assert all(
            disallowed_token_ids == c["token_ids"] for c in custom_param_list
        ), f"{custom_param_list=}"
        logits[..., disallowed_token_ids] = -float("inf")
        return logits


def _open_thinking_start(ids: list[int], start_id: int, end_id: int) -> int:
    """Return the index of the start token of the currently open thinking block, or -1."""
    for idx in reversed(range(len(ids))):
        if ids[idx] == start_id:
            return idx
        if ids[idx] == end_id:
            return -1
    return -1


class ThinkingBudgetLogitProcessor(CustomLogitProcessor):
    """A logit processor that controls the length of thinking.

    Resolves `<think>`, `</think>`, and newline token IDs dynamically from:
      1. Explicit per-request `custom_params` keys (`think_start_token_id`,
         `think_end_token_id`, `newline_token_id`),
      2. Tokenizer/model-config-derived attributes on `req` (`think_start_token_id`,
         `think_end_token_id`, `newline_token_id`),
      3. Class-specific fallback (`_fallback_token_ids`).

    Supports both single-token decode (`W=1`) and speculative verify blocks (`W>1`),
    advancing the thinking-budget state across speculative rows without emitting
    duplicate `</think>` tokens.
    """

    THINKING_START_TOKEN_ID: int
    THINKING_END_TOKEN_ID: int
    NEW_LINE_TOKEN_ID: int

    def _fallback_token_ids(self, req: Optional["Req"]) -> tuple[int, int, int]:
        return (
            self.THINKING_START_TOKEN_ID,
            self.THINKING_END_TOKEN_ID,
            self.NEW_LINE_TOKEN_ID,
        )

    def _resolve_token_ids(
        self,
        param_dict: Dict[str, Any],
        req: Optional["Req"],
    ) -> tuple[int, int, int]:
        fb_start, fb_end, fb_nl = self._fallback_token_ids(req)

        def _pick(key: str, req_attr: str, fallback: int) -> int:
            val = param_dict.get(key)
            if isinstance(val, int) and val >= 0:
                return val
            if req is not None:
                rval = getattr(req, req_attr, None)
                if isinstance(rval, int) and rval >= 0:
                    return rval
            return fallback

        return (
            _pick("think_start_token_id", "think_start_token_id", fb_start),
            _pick("think_end_token_id", "think_end_token_id", fb_end),
            _pick("newline_token_id", "newline_token_id", fb_nl),
        )

    def _apply_for_request_rows(
        self,
        logits: torch.Tensor,
        row_indices: List[int],
        param_dict: Dict[str, Any],
    ) -> None:
        thinking_budget: int | None = param_dict.get("thinking_budget")

        # Skip if thinking_budget is unset, or not an integer, or negative
        if (
            thinking_budget is None
            or not isinstance(thinking_budget, int)
            or thinking_budget < 0
        ):
            return
        req: Optional["Req"] = param_dict.get("__req__")
        if req is None:
            return
        start_id, end_id, nl_id = self._resolve_token_ids(param_dict, req)
        cur_ids: list[int] = [*req.origin_input_ids, *req.output_ids]

        # Check if out of thinking stage
        start_index = _open_thinking_start(cur_ids, start_id, end_id)
        if start_index < 0:
            return

        # Count the number of tokens after the thinking start token
        cur_tokens_after_start = len(cur_ids) - start_index - 1
        last_is_nl = bool(req.output_ids and req.output_ids[-1] == nl_id)
        closed = False

        for row_idx in row_indices:
            if closed:
                continue
            if cur_tokens_after_start < thinking_budget:
                cur_tokens_after_start += 1
                last_is_nl = False
                continue

            # Ensure new line token before thinking end token
            if not last_is_nl:
                logits[row_idx, :] = -float("inf")
                logits[row_idx, nl_id] = 0.0
                last_is_nl = True
                continue

            # Assign highest probability to the thinking end token, then close
            logits[row_idx, :] = -float("inf")
            logits[row_idx, end_id] = 0.0
            closed = True

    def __call__(self, logits, custom_param_list: list[dict[str, Any]]):
        if custom_param_list is None or not custom_param_list:
            return logits

        num_rows = int(logits.shape[0])
        num_params = len(custom_param_list)

        # Case 1: unrepeated param list with speculative rows (num_rows == num_params * W)
        if num_rows > num_params and num_rows % num_params == 0:
            rows_per_req = num_rows // num_params
            for i, param_dict in enumerate(custom_param_list):
                if param_dict is None:
                    continue
                base = i * rows_per_req
                self._apply_for_request_rows(
                    logits, list(range(base, base + rows_per_req)), param_dict
                )
            return logits

        # Case 2: 1-to-1 rows (W=1 or repeated param list from apply_custom_logit_processor)
        # Group consecutive rows referencing the same Req object so speculative rows
        # advance thinking_budget cleanly without emitting duplicate </think>.
        idx = 0
        limit = min(num_rows, num_params)
        while idx < limit:
            param_dict = custom_param_list[idx]
            if param_dict is None:
                idx += 1
                continue
            req = param_dict.get("__req__")
            end = idx + 1
            if req is not None:
                while end < limit:
                    nxt = custom_param_list[end]
                    if nxt is not None and nxt.get("__req__") is req:
                        end += 1
                    else:
                        break
            self._apply_for_request_rows(logits, list(range(idx, end)), param_dict)
            idx = end

        return logits


class Glm4MoeThinkingBudgetLogitProcessor(ThinkingBudgetLogitProcessor):
    """A logit processor that controls the length of thinking for GLM-4.5 / GLM-4.6 / GLM-4.5V / GLM-4.6V models."""

    THINKING_START_TOKEN_ID: int = 151350
    THINKING_END_TOKEN_ID: int = 151351
    NEW_LINE_TOKEN_ID: int = 198


class Qwen3ThinkingBudgetLogitProcessor(ThinkingBudgetLogitProcessor):
    """A logit processor that controls the length of thinking for Qwen3 / Qwen3.5 / Qwen3.8 / Qwen4 models.

    Uses tokenizer/model-config-derived `<think>`/`</think>` IDs when available,
    falling back to `248068/248069` for 248K-vocab Qwen3.5/3.8/4 models and
    `151667/151668` for legacy 151K-vocab Qwen3 models.
    """

    THINKING_START_TOKEN_ID: int = 151667
    THINKING_END_TOKEN_ID: int = 151668
    NEW_LINE_TOKEN_ID: int = 198

    def _fallback_token_ids(self, req: Optional["Req"]) -> tuple[int, int, int]:
        vocab_size = getattr(req, "vocab_size", None) if req is not None else None
        if isinstance(vocab_size, int) and vocab_size >= 248070:
            return (248068, 248069, 198)
        return (
            self.THINKING_START_TOKEN_ID,
            self.THINKING_END_TOKEN_ID,
            self.NEW_LINE_TOKEN_ID,
        )


class Qwen38ThinkingBudgetLogitProcessor(Qwen3ThinkingBudgetLogitProcessor):
    """Explicit Qwen3.8 / Qwen4 thinking-budget processor (`<think>=248068`, `</think>=248069`)."""

    THINKING_START_TOKEN_ID: int = 248068
    THINKING_END_TOKEN_ID: int = 248069
    NEW_LINE_TOKEN_ID: int = 198


class DeepSeekR1ThinkingBudgetLogitProcessor(ThinkingBudgetLogitProcessor):
    """A logit processor that controls the length of thinking for DeepSeek-R1 models."""

    THINKING_START_TOKEN_ID: int = 128798
    THINKING_END_TOKEN_ID: int = 128799
    NEW_LINE_TOKEN_ID: int = 201


class InklingThinkingBudgetLogitProcessor(ThinkingBudgetLogitProcessor):
    """A logit processor that controls the length of thinking for Inkling models."""

    THINKING_START_TOKEN_ID: int = 200008
    THINKING_END_TOKEN_ID: int = 200010
    NEW_LINE_TOKEN_ID: int = 198


# Adapted from DeepSeek's implementation: https://github.com/deepseek-ai/DeepSeek-OCR/blob/main/DeepSeek-OCR-master/DeepSeek-OCR-vllm/process/ngram_norepeat.py
class DeepseekOCRNoRepeatNGramLogitProcessor(CustomLogitProcessor):
    """Block n-gram repetitions within a sliding window for DeepSeek-OCR outputs."""

    def __call__(
        self,
        logits: torch.Tensor,
        custom_param_list: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        if not custom_param_list:
            return logits

        for batch_idx, params in enumerate(custom_param_list):
            if not params:
                continue

            req = params.get("__req__")
            if req is None:
                continue

            try:
                ngram_size = int(params.get("ngram_size") or 0)
                window_size = int(params.get("window_size") or 0)
            except (TypeError, ValueError):
                continue

            if ngram_size <= 0 or window_size <= 0:
                continue

            sequence = req.origin_input_ids + req.output_ids
            if len(sequence) < ngram_size:
                continue

            search_start = max(0, len(sequence) - window_size)
            search_end = len(sequence) - ngram_size + 1
            if search_end <= search_start:
                continue

            if ngram_size > 1:
                current_prefix = sequence[-(ngram_size - 1) :]
            else:
                current_prefix = array("q")

            banned_tokens: Set[int] = set()
            for idx in range(search_start, search_end):
                ngram = sequence[idx : idx + ngram_size]
                if ngram_size == 1 or ngram[:-1] == current_prefix:
                    banned_tokens.add(ngram[-1])

            whitelist_ids = params.get("whitelist_token_ids") or []
            try:
                whitelist = {int(token_id) for token_id in whitelist_ids}
            except (TypeError, ValueError):
                whitelist = set()

            banned_tokens.difference_update(whitelist)

            if not banned_tokens:
                continue

            indices = list(banned_tokens)
            logits[batch_idx, indices] = -float("inf")

        return logits
