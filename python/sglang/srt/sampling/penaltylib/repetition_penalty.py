# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

import os

import torch

from sglang.srt.sampling.penaltylib.orchestrator import _BatchedPenalizer
from sglang.srt.utils import get_compiler_backend, is_npu

_is_npu = is_npu()


def _apply_scaling_penalties_impl(logits, scaling_penalties):
    logits[:] = torch.where(
        logits < 0,
        logits * scaling_penalties,
        logits / scaling_penalties,
    )


if os.getenv("SGLANG_FAST_FRONT") == "1":
    _compiled_apply_scaling_penalties = None

    def apply_scaling_penalties(logits, scaling_penalties):
        global _compiled_apply_scaling_penalties
        if _compiled_apply_scaling_penalties is None:
            _compiled_apply_scaling_penalties = torch.compile(
                _apply_scaling_penalties_impl,
                dynamic=True,
                backend=get_compiler_backend(),
                disable=_is_npu,
            )
        _compiled_apply_scaling_penalties(logits, scaling_penalties)

else:
    apply_scaling_penalties = torch.compile(
        dynamic=True, backend=get_compiler_backend(), disable=_is_npu
    )(_apply_scaling_penalties_impl)


class BatchedRepetitionPenalizer(_BatchedPenalizer):
    """
    Repetition penalizer penalizes tokens based on their presence in the generated output.
    """

    is_multiplicative: bool = True

    def _is_required(self) -> bool:
        return any(
            req.sampling_params.repetition_penalty != 1.0
            for req in self.orchestrator.reqs()
        )

    def _prepare(self):
        self.cumulated_repetition_penalties = torch.ones(
            (len(self.orchestrator.reqs()), self.orchestrator.vocab_size),
            dtype=torch.float32,
            device=self.orchestrator.device,
        )
        self.repetition_penalties = (
            torch.tensor(
                data=[
                    req.sampling_params.repetition_penalty
                    for req in self.orchestrator.reqs()
                ],
                dtype=torch.float32,
                device=self.orchestrator.device,
            )
        ).unsqueeze_(1)

    def _cumulate_output_tokens(self, output_ids: torch.Tensor):
        if output_ids.dim() == 1:
            self.cumulated_repetition_penalties.scatter_(
                dim=1,
                index=output_ids.unsqueeze(1),
                src=self.repetition_penalties,
            )
            return
        for c in range(output_ids.shape[1]):
            col = output_ids[:, c]
            valid = (col >= 0).unsqueeze(1)
            safe_c = col.clamp_min(0).unsqueeze(1)
            existing = self.cumulated_repetition_penalties.gather(1, safe_c)
            self.cumulated_repetition_penalties.scatter_(
                dim=1,
                index=safe_c,
                src=torch.where(valid, self.repetition_penalties, existing),
            )

    def _apply(self, logits: torch.Tensor) -> torch.Tensor:
        apply_scaling_penalties(logits, self.cumulated_repetition_penalties)
        return logits

    def get_scaling_penalties(self) -> torch.Tensor:
        return self.cumulated_repetition_penalties

    def _filter(self, keep_indices: torch.Tensor):
        self.repetition_penalties = self.repetition_penalties[keep_indices]
        self.cumulated_repetition_penalties = self.cumulated_repetition_penalties[
            keep_indices
        ]

    def _merge(self, their: "BatchedRepetitionPenalizer"):
        self.repetition_penalties = torch.cat(
            [self.repetition_penalties, their.repetition_penalties], dim=0
        )
        self.cumulated_repetition_penalties = torch.cat(
            [self.cumulated_repetition_penalties, their.cumulated_repetition_penalties],
            dim=0,
        )

    def _teardown(self) -> None:
        for name in ("repetition_penalties", "cumulated_repetition_penalties"):
            if hasattr(self, name):
                delattr(self, name)
