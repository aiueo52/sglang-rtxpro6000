# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Opt-in startup timings, including the imports before logging is configured."""

import os
import sys
import time
from _thread import allocate_lock

_import_time = time.monotonic()
_start_time = None
_seen = set()
_lock = allocate_lock()


def _process_start():
    try:
        # Linux field 22 measures start time against the boot clock. The
        # parenthesized process name can contain spaces and parentheses.
        with open("/proc/self/stat", encoding="utf-8") as stat:
            ticks = int(stat.read().rsplit(")", 1)[1].split()[19])
        age = time.clock_gettime(time.CLOCK_BOOTTIME) - ticks / os.sysconf("SC_CLK_TCK")
        return time.monotonic() - age
    except (AttributeError, IndexError, OSError, ValueError):
        return _import_time


def front_phase(phase, *, child_pid=None):
    if os.getenv("SGLANG_FRONT_TIMING") != "1":
        return

    global _start_time
    with _lock:
        if _start_time is None:
            _start_time = _process_start()
        if child_pid is None:
            if phase in _seen:
                return
            _seen.add(phase)
        child = "" if child_pid is None else f" child_pid={child_pid}"
        seconds = max(0.0, time.monotonic() - _start_time)
        sys.stderr.write(
            f"[sglang-front] pid={os.getpid()} seconds={seconds:.6f} phase={phase}{child}\n"
        )
        sys.stderr.flush()
