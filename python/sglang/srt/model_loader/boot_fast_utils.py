# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Shared boot-time I/O and metadata helpers for fast startup.

Provides:
1. ``load_safetensors_index_cached``: thread-safe in-process cache for large
   ``model.safetensors.index.json`` files (~16 MB / 296k keys), keyed by
   ``(realpath, size, mtime_ns)`` and parsed with ``msgspec.json`` when
   available (kill switch: ``SGLANG_INDEX_JSON_CACHE=0``).
2. ``should_use_page_cache_reads``: RAM-headroom-guarded selector that enables
   buffered page-cache reads (instead of ``O_DIRECT``) on high-RAM hosts
   (>=180 GiB total, >=120 GiB available) so warm boots stream shared model
   weights from RAM at 25-35 GiB/s while leaving PLE on ``O_DIRECT`` with
   exclusive NVMe bandwidth.
"""

from __future__ import annotations

from collections import OrderedDict
import json
import logging
import os
import threading
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_INDEX_CACHE_LOCK = threading.Lock()
_INDEX_CACHE: "OrderedDict[Tuple[str, int, int], Dict[str, Any]]" = OrderedDict()
_INDEX_CACHE_MAX = 8

_PAGE_CACHE_WARNED: set[str] = set()
_PAGE_CACHE_WARN_LOCK = threading.Lock()


def _fast_json_loads(raw: bytes) -> Dict[str, Any]:
    try:
        import msgspec

        return msgspec.json.decode(raw)
    except Exception:
        return json.loads(raw)


def load_safetensors_index_cached(index_path: str) -> Dict[str, Any]:
    """Load and cache a safetensors index JSON file keyed by (realpath, size, mtime_ns).

    Callers MUST treat the returned dict (and its ``weight_map``) as read-only.
    """
    use_cache = os.environ.get("SGLANG_INDEX_JSON_CACHE", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )
    if not use_cache:
        with open(index_path, "rb") as fh:
            return _fast_json_loads(fh.read())

    real = os.path.realpath(index_path)
    st = os.stat(real)
    key = (real, st.st_size, st.st_mtime_ns)
    with _INDEX_CACHE_LOCK:
        cached = _INDEX_CACHE.get(key)
        if cached is not None:
            _INDEX_CACHE.move_to_end(key)
            return cached

    with open(real, "rb") as fh:
        data = _fast_json_loads(fh.read())

    with _INDEX_CACHE_LOCK:
        existing = _INDEX_CACHE.get(key)
        if existing is not None:
            _INDEX_CACHE.move_to_end(key)
            return existing
        _INDEX_CACHE[key] = data
        while len(_INDEX_CACHE) > _INDEX_CACHE_MAX:
            _INDEX_CACHE.popitem(last=False)
    return data


def clear_safetensors_index_cache() -> None:
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE.clear()


def read_host_meminfo_gib() -> Tuple[Optional[float], Optional[float]]:
    """Return ``(mem_total_gib, mem_available_gib)`` from ``/proc/meminfo``."""
    total_kb = avail_kb = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb is not None and avail_kb is not None:
                    break
    except (OSError, ValueError, IndexError):
        return None, None
    gib_kb = float(1 << 20)
    return (
        total_kb / gib_kb if total_kb is not None else None,
        avail_kb / gib_kb if avail_kb is not None else None,
    )


def read_cgroup_memory_max_gib() -> Optional[float]:
    """Return cgroup v2 ``memory.max`` limit in GiB for this process, or None if unlimited."""
    try:
        cg_rel = None
        with open("/proc/self/cgroup", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("0::"):
                    cg_rel = line[3:].strip().rstrip("/")
                    break
        if cg_rel is None:
            return None
        # Walk up cgroup hierarchy to catch any ancestor memory.max cap.
        cur = cg_rel
        min_bytes = None
        while True:
            p = f"/sys/fs/cgroup{cur}/memory.max"
            try:
                with open(p, "r", encoding="utf-8") as mf:
                    raw = mf.read().strip()
                if raw.isdigit():
                    val = int(raw)
                    min_bytes = val if min_bytes is None else min(min_bytes, val)
            except OSError:
                pass
            if not cur:
                break
            cur = cur.rsplit("/", 1)[0] if "/" in cur else ""
        return (min_bytes / float(1 << 30)) if min_bytes is not None else None
    except OSError:
        return None


def should_use_page_cache_reads(
    env_name: str, *, default_on_fast_front: bool = True
) -> bool:
    """Return True iff buffered page-cache reads are enabled and host+cgroup RAM headroom is safe."""
    raw = os.environ.get(env_name)
    if raw is not None:
        val = raw.strip().lower()
        if val in ("0", "false", "off", "no", ""):
            return False
        if val not in ("1", "true", "on", "yes"):
            return False
    else:
        if not (default_on_fast_front and os.environ.get("SGLANG_FAST_FRONT") == "1"):
            return False

    if os.environ.get("SGLANG_PAGE_CACHE_FORCE", "0").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    ):
        return True

    min_total = float(os.environ.get("SGLANG_PAGE_CACHE_MIN_TOTAL_GB", "180"))
    min_avail = float(os.environ.get("SGLANG_PAGE_CACHE_MIN_AVAIL_GB", "120"))
    total_gib, avail_gib = read_host_meminfo_gib()
    if total_gib is None or avail_gib is None:
        return False
    cg_max_gib = read_cgroup_memory_max_gib()
    eff_total = min(total_gib, cg_max_gib) if cg_max_gib is not None else total_gib
    if eff_total < min_total or avail_gib < min_avail:
        with _PAGE_CACHE_WARN_LOCK:
            if env_name not in _PAGE_CACHE_WARNED:
                _PAGE_CACHE_WARNED.add(env_name)
                logger.info(
                    "%s disabled by RAM guard (eff_total=%.1f GiB [host=%.1f, cgroup=%s] < %.1f or avail=%.1f GiB < %.1f); using O_DIRECT",
                    env_name,
                    eff_total,
                    total_gib,
                    f"{cg_max_gib:.1f}" if cg_max_gib is not None else "max",
                    min_total,
                    avail_gib,
                    min_avail,
                )
        return False
    return True
