# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Pinned host staging for MoE weight loads."""

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
# A load owns its ring in the calling context, including nested load scopes.
_active_stager = ContextVar("active_h2d_stager", default=None)
_ALIGNMENT = 256


def _allocate_pinned(size):
    return torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)


def _current_stream(dst):
    return torch.cuda.current_stream(dst.device) if dst.is_cuda else None


class H2DStager:
    def __init__(
        self,
        slot_bytes,
        num_slots,
        *,
        allocate=_allocate_pinned,
        stream_for=_current_stream,
        make_event=torch.cuda.Event,
        device_copy=None,
    ):
        self.slot_bytes = slot_bytes
        self.num_slots = num_slots
        self.allocate = allocate
        self.stream_for = stream_for
        self.make_event = make_event
        self.device_copy = device_copy
        self.slots = []
        self.events = [[] for _ in range(num_slots)]
        self.slot = 0
        self.offset = 0
        self.slot_streams = set()
        self.streams = set()
        self.disabled = slot_bytes <= 0 or num_slots <= 0
        self.copies = 0
        self.bytes = 0
        self.slot_waits = 0
        self.wait_seconds = 0.0

    def _rotate(self):
        for stream in self.slot_streams:
            event = self.make_event()
            event.record(stream)
            self.events[self.slot].append(event)
        self.slot_streams.clear()
        self.slot = (self.slot + 1) % self.num_slots
        self.offset = 0

        events = self.events[self.slot]
        if events:
            start = time.perf_counter()
            for event in events:
                event.synchronize()
            self.wait_seconds += time.perf_counter() - start
            self.slot_waits += 1
            events.clear()

    def copy(self, dst: torch.Tensor, src: torch.Tensor) -> bool:
        if (
            self.disabled
            or (not dst.is_cuda and self.device_copy is None)
            or src.device.type != "cpu"
            or src.numel() != dst.numel()
            or src.nbytes > self.slot_bytes
        ):
            return False
        if not self.slots:
            try:
                self.slots = [self.allocate(self.slot_bytes) for _ in self.events]
            except Exception:
                self.disabled = True
                logger.warning("MoE staged H2D: pinned allocation failed")
                return False

        offset = (self.offset + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        if offset + src.nbytes > self.slot_bytes:
            self._rotate()
            offset = 0

        staged = self.slots[self.slot].narrow(0, offset, src.nbytes).view(src.dtype)
        staged.view(src.shape).copy_(src)
        stream = self.stream_for(dst)
        if stream is not None:
            self.slot_streams.add(stream)
            self.streams.add(stream)
        self.offset = offset + src.nbytes
        if self.device_copy is None:
            dst.copy_(staged.view(dst.shape), non_blocking=True)
        else:
            self.device_copy(dst, staged.view(dst.shape))
        self.copies += 1
        self.bytes += src.nbytes
        return True

    def close(self):
        if self.device_copy is None and torch.cuda.is_available():
            self.streams.add(torch.cuda.current_stream())
        for stream in self.streams:
            stream.synchronize()
        self.slots.clear()
        # Release cached pinned host blocks back to the OS, but only when the
        # slots came from the default pinned allocator.
        if self.allocate is _allocate_pinned and hasattr(torch._C, "_host_emptyCache"):
            try:
                torch._C._host_emptyCache()
            except Exception:
                pass
        self.events.clear()
        logger.info(
            "MoE staged H2D: %d copies, %.3f GiB, %d slot waits, %.3f s waiting",
            self.copies,
            self.bytes / (1 << 30),
            self.slot_waits,
            self.wait_seconds,
        )


def get_active_stager():
    return _active_stager.get()


@contextmanager
def staged_h2d(enabled):
    stager = (
        H2DStager(
            envs.SGLANG_MOE_STAGED_H2D_SLOT_MB.get() * (1 << 20),
            envs.SGLANG_MOE_STAGED_H2D_SLOTS.get(),
        )
        if enabled
        else None
    )
    token = _active_stager.set(stager)
    try:
        yield stager
    finally:
        _active_stager.reset(token)
        if stager is not None:
            stager.close()
