# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""SGLang S2 opt-in slab for FlashInfer's pinned planning workspaces."""

import logging
import os
import threading
import time

import torch


_CHUNK_BYTES = 256 * 1024 * 1024
_ALIGNMENT = 256
_logger = logging.getLogger(__name__)


class _PinnedWorkspaceSlab:
    def __init__(self):
        self._lock = threading.Lock()
        self._chunks = []
        self._offset = 0

    def allocate(self, workspace: torch.Tensor) -> torch.Tensor:
        size = workspace.numel() * workspace.element_size()
        with self._lock:
            chunk = self._chunks[-1] if self._chunks else None
            if chunk is None or self._offset + size > chunk.numel():
                started = time.perf_counter()
                chunk = torch.empty(
                    max(_CHUNK_BYTES, size + _ALIGNMENT - 1),
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=True,
                )
                # plan() issues raw cudaMemcpyAsync calls. Keep every chunk
                # alive and never recycle a slice, even after a wrapper reset.
                self._chunks.append(chunk)
                self._offset = -chunk.data_ptr() % _ALIGNMENT
                _logger.info(
                    "FlashInfer pinned workspace slab: %d bytes in %.3fs",
                    chunk.numel(),
                    time.perf_counter() - started,
                )
            region = chunk.narrow(0, self._offset, size)
            self._offset += (size + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        return region.view(workspace.dtype).view(workspace.shape)


_slab = _PinnedWorkspaceSlab()


def alloc_pinned_workspace(workspace: torch.Tensor) -> torch.Tensor:
    if os.environ.get("SGLANG_FI_PINNED_SLAB") == "1" and workspace.numel():
        return _slab.allocate(workspace)
    started = time.perf_counter()
    pinned = torch.empty(
        workspace.shape, dtype=workspace.dtype, device="cpu", pin_memory=True
    )
    _logger.info(
        "FlashInfer pinned workspace torch: %d bytes in %.3fs",
        pinned.numel() * pinned.element_size(),
        time.perf_counter() - started,
    )
    return pinned
