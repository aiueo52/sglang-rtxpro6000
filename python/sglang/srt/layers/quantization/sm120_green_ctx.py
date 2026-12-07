# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""CUDA 13.1 Green Contexts manager for Blackwell SM120 spatial SM isolation.

Splits the GPU SM pool into a dedicated small-SM partition (default 16 SMs,
8-SM granularity on CC >= 9.0) for concurrent low-CTA side kernels (GDN
in_proj_ba, hc_combine_gate) and the remaining main partition (172 SMs on
RTX PRO 6000) for concurrent heavy projections (GDN in_proj_qkvz), preventing
SM starvation / wave-tail contention inside dual-stream CUDA Graph sections.

Kill switch: SGLANG_SM120_GREEN_CTX=0|1 (default 0; hyper/hyperpro opt-in).
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()
_STREAMS_BY_DEV: dict[int, Optional[Tuple[torch.cuda.Stream, torch.cuda.Stream, int, int]]] = {}
_LOGGED = False


def is_enabled() -> bool:
    return os.environ.get("SGLANG_SM120_GREEN_CTX", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def small_sm_count() -> int:
    raw = int(os.environ.get("SGLANG_SM120_GREEN_CTX_SM_SMALL", "16") or "16")
    # SM120 requires multiple of 8 SMs, minimum 8.
    return max(8, ((raw + 7) // 8) * 8)


def get_green_ctx_streams(
    device: torch.device | int | None = None,
) -> Optional[Tuple[torch.cuda.Stream, torch.cuda.Stream]]:
    """Return (small_sm_stream, main_sm_stream) or None if disabled/unavailable.

    Must be initialized outside CUDA Graph capture (call preinit() during warmup).
    """
    if not is_enabled():
        return None
    if not torch.cuda.is_available():
        return None
    dev = torch.device(device if device is not None else torch.cuda.current_device())
    if dev.type != "cuda":
        return None
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()

    cached = _STREAMS_BY_DEV.get(dev_idx, False)
    if cached is not False:
        if cached is None:
            return None
        return cached[0], cached[1]

    if torch.cuda.is_current_stream_capturing():
        return None

    with _LOCK:
        cached = _STREAMS_BY_DEV.get(dev_idx, False)
        if cached is not False:
            if cached is None:
                return None
            return cached[0], cached[1]
        try:
            from flashinfer.green_ctx import split_device_green_ctx_by_sm_count

            sm_small = small_sm_count()
            streams, resources = split_device_green_ctx_by_sm_count(
                torch.device(f"cuda:{dev_idx}"), [sm_small]
            )
            if len(streams) < 2:
                raise RuntimeError(f"Expected 2 green ctx streams, got {len(streams)}")
            s_small, s_main = streams[0], streams[1]
            c_small = int(resources[0].sm.smCount)
            c_main = int(resources[1].sm.smCount)
            _STREAMS_BY_DEV[dev_idx] = (s_small, s_main, c_small, c_main)
            global _LOGGED
            if not _LOGGED:
                _LOGGED = True
                logger.info(
                    "[hb-v5-4ms] CUDA 13.1 Green Contexts active on cuda:%d (small=%d SMs, main=%d SMs)",
                    dev_idx,
                    c_small,
                    c_main,
                )
            return s_small, s_main
        except Exception as exc:
            logger.warning(
                "[hb-v5-4ms] CUDA Green Contexts unavailable on cuda:%d (%s); falling back to standard streams",
                dev_idx,
                exc,
            )
            _STREAMS_BY_DEV[dev_idx] = None
            return None


def preinit(device: torch.device | int | None = None) -> None:
    """Eagerly create Green Context streams outside CUDA Graph capture."""
    if is_enabled():
        get_green_ctx_streams(device)
