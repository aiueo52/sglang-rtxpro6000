# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Lightweight spawn entry trampolines so the launcher does not import
scheduler/detokenizer/DP-controller modules before spawning child processes."""


def run_scheduler_process_trampoline(*args, **kwargs):
    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(*args, **kwargs)


def run_detokenizer_process_trampoline(*args, **kwargs):
    from sglang.srt.managers.detokenizer_manager import run_detokenizer_process

    return run_detokenizer_process(*args, **kwargs)


def run_data_parallel_controller_process_trampoline(*args, **kwargs):
    from sglang.srt.managers.data_parallel_controller import (
        run_data_parallel_controller_process,
    )

    return run_data_parallel_controller_process(*args, **kwargs)


def run_multi_detokenizer_router_process_trampoline(*args, **kwargs):
    from sglang.srt.managers.multi_tokenizer_mixin import (
        run_multi_detokenizer_router_process,
    )

    return run_multi_detokenizer_router_process(*args, **kwargs)
