# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

import ctypes
import ctypes.util
import logging
import math
import mmap
import os
import time
import uuid
import weakref
from functools import partial

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Load libc once at module level so munmap is callable safely at GC/shutdown time.
# Resolve the SONAME via find_library so the allocator also works on systems
# whose libc is not named "libc.so.6" (e.g. musl / Alpine).
try:
    _libc_name = ctypes.util.find_library("c") or "libc.so.6"
    _libc = ctypes.CDLL(_libc_name, use_errno=True)
    _libc.mmap.restype = ctypes.c_void_p
    _libc.mmap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_long,
    ]
    _libc.munmap.restype = ctypes.c_int
    _libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    _libc.madvise.restype = ctypes.c_int
    _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
except OSError:
    _libc = None

# MAP_POPULATE is in Python's mmap module only since 3.11.
_MAP_POPULATE = getattr(mmap, "MAP_POPULATE", 0x08000)
# MAP_HUGETLB and MAP_HUGE_* are Linux-specific and not in Python's mmap module.
_MAP_HUGETLB = 0x40000
_MAP_HUGE_2MB = 21 << 26  # 0x1400000
_MAP_HUGE_1GB = 30 << 26  # 0x78000000
_MAP_FAILED = ctypes.c_void_p(-1).value
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_MADV_NOHUGEPAGE = getattr(mmap, "MADV_NOHUGEPAGE", 15)
_SMAPS_HUGE_FIELDS = (
    "AnonHugePages",
    "ShmemPmdMapped",
    "FilePmdMapped",
    "Shared_Hugetlb",
    "Private_Hugetlb",
)

_monotonic = time.monotonic
_sleep = time.sleep


def mapping_stats(address: int, length: int) -> dict[str, int] | None:
    """Read smaps counters in bytes for VMAs contained in the given page range."""
    end = address + length
    mapped_until = address
    stats = {}
    page_sizes = set()
    try:
        with open("/proc/self/smaps", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                span = line.partition(" ")[0]
                start_hex, sep, end_hex = span.partition("-")
                if sep:
                    vma_start, vma_end = int(start_hex, 16), int(end_hex, 16)
                    if vma_end <= address:
                        continue
                    if vma_start != mapped_until or vma_end > end:
                        # smaps cannot attribute only part of a merged VMA.
                        return None
                    mapped_until = vma_end
                    continue
                if mapped_until == address:
                    continue
                key, _, value = line.partition(":")
                if key in _SMAPS_HUGE_FIELDS:
                    stats[key] = stats.get(key, 0) + int(value.split()[0]) * 1024
                elif key == "KernelPageSize":
                    page_sizes.add(int(value.split()[0]) * 1024)
                elif key == "VmFlags" and mapped_until == end:
                    if len(page_sizes) == 1:
                        stats["KernelPageSize"] = page_sizes.pop()
                    return stats
    except (OSError, ValueError, IndexError):
        pass
    return None


def _log_mapping_hugepages(address, length, label, started):
    if label is None or not logger.isEnabledFor(logging.INFO):
        return
    populated = _monotonic()
    if (
        os.environ.get("SGLANG_FAST_FRONT") == "1"
        and os.environ.get("SGLANG_HICACHE_LOG_SMAPS", "0") != "1"
    ):
        logger.info(
            "%s mapping populated: bytes=%d seconds=%.6f smaps_seconds=0.000000 (skipped)",
            label,
            length,
            populated - started,
        )
        return
    stats = mapping_stats(address, length) or {}
    logger.info(
        "%s mapping populated: bytes=%d seconds=%.6f smaps_seconds=%.6f "
        "AnonHugePages_bytes=%s ShmemPmdMapped_bytes=%s hugetlb_bytes=%s",
        label,
        length,
        populated - started,
        _monotonic() - populated,
        stats.get("AnonHugePages", "unavailable"),
        stats.get("ShmemPmdMapped", "unavailable"),
        stats.get("Shared_Hugetlb", 0) + stats.get("Private_Hugetlb", 0)
        if "Shared_Hugetlb" in stats or "Private_Hugetlb" in stats
        else "unavailable",
    )


def _populate_setting(name, default):
    raw = os.environ.get("SGLANG_HICACHE_POPULATE_" + name)
    if raw is None:
        return float(default)
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not math.isfinite(value) or value < 0:
        # A bad knob must not break the allocation itself.
        logger.warning(
            "Invalid SGLANG_HICACHE_POPULATE_%s=%r; using %s", name, raw, default
        )
        return float(default)
    return value


def _read_meminfo_free_avail_mb():
    memfree = memavail = None
    try:
        with open("/proc/meminfo") as stream:
            for line in stream:
                if line.startswith("MemFree:"):
                    memfree = int(line.split()[1]) / 1024
                elif line.startswith("MemAvailable:"):
                    memavail = int(line.split()[1]) / 1024
                if memfree is not None and memavail is not None:
                    break
    except (OSError, ValueError, IndexError):
        pass
    return memfree, memavail


def _read_memfree_mb():
    memfree, _ = _read_meminfo_free_avail_mb()
    return memfree


def _populate_psi_file():
    override = os.environ.get("SGLANG_HICACHE_POPULATE_PSI_FILE")
    if override is not None:
        return override
    try:
        with open("/proc/self/cgroup") as stream:
            for line in stream:
                if line.startswith("0::"):
                    cgroup = line[3:].strip().rstrip("/")
                    return "/sys/fs/cgroup" + cgroup + "/memory.pressure"
    except OSError:
        pass
    return None


def _read_psi_total(path):
    if path is None:
        return None
    try:
        with open(path) as stream:
            for line in stream:
                fields = line.split()
                if fields and fields[0] == "some":
                    for field in fields[1:]:
                        if field.startswith("total="):
                            return int(field[6:])
    except (OSError, ValueError):
        pass
    return None


def _touch_pages(mm, offset, length):
    import numpy as np

    # Touch one byte per page without a Python page loop.
    pages = np.frombuffer(mm, dtype=np.uint8, count=length, offset=offset)
    pages[::mmap.PAGESIZE] = 0


def _populate_by_touch():
    # Fill by one write per page (numpy, GIL released) instead of
    # MADV_POPULATE_WRITE. On a private anonymous mapping the madvise holds the
    # process mmap lock for the whole chunk, so every mmap/munmap/brk of the
    # other threads (imports, malloc) waits for it; page faults from a plain
    # write take only the per-VMA lock. Shared mappings fill about 2x faster too.
    return os.environ.get("SGLANG_HICACHE_POPULATE_TOUCH") == "1"


def _madvise_without_gil(mm, option, offset=0, length=None):
    # CPython's mmap.madvise holds the GIL even while faulting in pages.
    address = ctypes.addressof(ctypes.c_char.from_buffer(mm, offset))
    if _libc.madvise(address, len(mm) - offset if length is None else length, option):
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def _populate_chunk_bytes():
    return max(
        mmap.PAGESIZE,
        math.ceil(
            _populate_setting("CHUNK_MB", 1024) * 1024 * 1024 / mmap.PAGESIZE
        ) * mmap.PAGESIZE,
    )


def _touch_threads(label):
    # With touch on, split each chunk over this many writer threads,
    # set per mapping: SGLANG_HICACHE_POPULATE_TOUCH_THREADS_<LABEL> (e.g. _PLE).
    # Default 1 = as before. The numpy writes release the GIL and page faults take
    # only the per-VMA lock, so the parts fault in parallel. Pacing stays per chunk.
    if not label:
        return 1
    return max(1, min(16, int(_populate_setting("TOUCH_THREADS_" + label.upper(), 1))))


def _touch_pages_split(mm, offset, length, parts, pool=None):
    from concurrent.futures import ThreadPoolExecutor

    step = -(-(length // mmap.PAGESIZE) // parts) * mmap.PAGESIZE
    spans = [(o, min(step, offset + length - o)) for o in range(offset, offset + length, step)]
    if pool is not None:
        futures = [pool.submit(_touch_pages, mm, o, n) for o, n in spans[1:]]
        _touch_pages(mm, *spans[0])
        for f in futures:
            f.result()
        return
    with ThreadPoolExecutor(len(spans) - 1, thread_name_prefix="populate-touch") as local_pool:
        futures = [local_pool.submit(_touch_pages, mm, o, n) for o, n in spans[1:]]
        _touch_pages(mm, *spans[0])
        for f in futures:
            f.result()


def _paced_populate(mm, alloc_bytes, advise, label=None):
    chunk = _populate_chunk_bytes()
    stall_limit = _populate_setting("STALL_FRAC", 0.10)
    min_free = _populate_setting("MIN_FREE_MB", 2048)
    sleep_step = _populate_setting("SLEEP_MS", 200) / 1000
    chunk_limit = _populate_setting("MAX_WAIT_S", 2)
    total_limit = _populate_setting("TOTAL_WAIT_S", 60)
    psi_file = _populate_psi_file()
    started = _monotonic()
    waited, waits, chunks = 0.0, 0, 0
    min_memfree, max_stall, fallback = None, 0.0, False
    touch = _populate_by_touch()
    threads = _touch_threads(label) if touch else 1
    touch_pool = None
    if touch and threads > 1:
        from concurrent.futures import ThreadPoolExecutor

        touch_pool = ThreadPoolExecutor(
            threads - 1, thread_name_prefix="populate-touch"
        )

    try:
        for off in range(0, alloc_bytes, chunk):
            length = min(chunk, alloc_bytes - off)
            psi_before = _read_psi_total(psi_file)
            before = _monotonic()
            if not fallback and not touch:
                try:
                    advise(_MADV_POPULATE_WRITE, off, length)
                except OSError:
                    fallback = True
            if touch and threads > 1 and length >= threads * mmap.PAGESIZE:
                _touch_pages_split(mm, off, length, threads, pool=touch_pool)
            elif fallback or touch:
                _touch_pages(mm, off, length)
            elapsed = _monotonic() - before
            psi_after = _read_psi_total(psi_file)
            stall = 0.0
            if psi_before is not None and psi_after is not None:
                stall = max(0, psi_after - psi_before) / 1_000_000
            fraction = stall / elapsed if elapsed > 0 else 0.0
            max_stall = max(max_stall, fraction)
            chunks += 1
            chunk_waited = 0.0

            def wait_for(seconds):
                nonlocal waited, waits, chunk_waited
                delay = min(seconds, chunk_limit - chunk_waited, total_limit - waited)
                if delay <= 0:
                    return False
                wait_start = _monotonic()
                _sleep(delay)
                actual = max(0.0, _monotonic() - wait_start)
                waited += actual
                chunk_waited += actual
                waits += 1
                return actual > 0

            # Pace only between chunks; exclude sleeps from the PSI interval.
            if off + length < alloc_bytes and fraction > stall_limit:
                wait_for(2 * stall)
            while True:
                memfree, memavail = _read_meminfo_free_avail_mb()
                if memfree is not None:
                    min_memfree = (
                        memfree if min_memfree is None else min(min_memfree, memfree)
                    )
                # On high-RAM hosts with large clean file page cache, MemFree can dip below
                # min_free while MemAvailable still has tens of GiB of reclaimable cache.
                avail_headroom = (
                    memavail is not None
                    and memavail >= max(min_free * 8.0, 16384.0)
                )
                if (
                    off + length == alloc_bytes
                    or memfree is None
                    or memfree >= min_free
                    or avail_headroom
                    or not wait_for(sleep_step)
                ):
                    break
    finally:
        if touch_pool is not None:
            touch_pool.shutdown(wait=True)

    logger.info(
        "paced populate: bytes=%d chunks=%d seconds=%.6f waited=%.6f "
        "waits=%d min_memfree_mb=%s max_stall_frac=%.6f fallback=%s touch=%s%s",
        alloc_bytes, chunks, _monotonic() - started, waited, waits,
        min_memfree, max_stall, fallback, touch,
        # The line stays as before with one thread (boot-check greps).
        " threads=%d" % threads if threads > 1 else "",
    )


def _alloc_hugepage(n_bytes: int, alloc_bytes: int, extra_flags: int) -> ctypes.Array:
    """Call mmap via libc with hugepage flags and return an owning ctypes array.

    munmap fires automatically via weakref.finalize when the array is
    garbage-collected (i.e. when the tensor that wraps it is freed).
    """
    ptr = _libc.mmap(
        None,
        alloc_bytes,
        mmap.PROT_READ | mmap.PROT_WRITE,
        mmap.MAP_SHARED | mmap.MAP_ANONYMOUS | _MAP_POPULATE | extra_flags,
        -1,
        0,
    )
    if ptr is None or ptr == _MAP_FAILED:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    array = (ctypes.c_uint8 * n_bytes).from_address(ptr)
    weakref.finalize(array, _libc.munmap, ctypes.c_void_p(ptr), alloc_bytes)
    return array


def alloc_mmap(
    dims: tuple,
    dtype: torch.dtype,
    *,
    thp: bool | None = None,
    private: bool = False,
    release_gil: bool = False,
    label: str | None = "HiCache",
) -> torch.Tensor:
    """Allocate a host tensor via anonymous mmap. Set SGLANG_HUGEPAGE_SIZE=2MB or 1GB for hugepages.

    Default to MAP_SHARED and pre-fault writable pages before cudaHostRegister.
    An explicit thp selection advises the mapping before population. With no
    selection, shared mappings use the HiCache environment settings.

    The tensor owns the mapping; munmap fires when the tensor is freed.
    """
    started = _monotonic()
    if not private and thp is None and os.environ.get("SGLANG_HOST_THP") == "1":
        thp = True
    hugepage_size = (
        (envs.SGLANG_HUGEPAGE_SIZE.get() or "").strip().upper()
        if not private and thp is None
        else ""
    )
    n_bytes = math.prod(dims) * dtype.itemsize

    if hugepage_size == "":
        page_size, extra_flags = mmap.PAGESIZE, 0
    elif hugepage_size == "2MB":
        page_size, extra_flags = 2 * 1024 * 1024, _MAP_HUGETLB | _MAP_HUGE_2MB
    elif hugepage_size == "1GB":
        page_size, extra_flags = 1024 * 1024 * 1024, _MAP_HUGETLB | _MAP_HUGE_1GB
    else:
        logger.warning(
            "Unrecognized SGLANG_HUGEPAGE_SIZE=%r; expected '2MB' or '1GB'. "
            "Falling back to plain page-size mmap.",
            envs.SGLANG_HUGEPAGE_SIZE.get(),
        )
        page_size, extra_flags = mmap.PAGESIZE, 0

    alloc_bytes = math.ceil(n_bytes / page_size) * page_size

    if extra_flags:
        if _libc is None:
            logger.error(
                "Hugepage mmap requested but libc.so.6 could not be loaded; "
                "falling back to plain mmap. SGLANG_HUGEPAGE_SIZE=%s will be ignored.",
                hugepage_size,
            )
        else:
            try:
                array = _alloc_hugepage(n_bytes, alloc_bytes, extra_flags)
                _log_mapping_hugepages(
                    ctypes.addressof(array), alloc_bytes, label, started
                )
                return torch.frombuffer(
                    array, dtype=dtype, count=math.prod(dims)
                ).reshape(dims)
            except OSError as e:
                logger.error(
                    "Hugepage mmap via libc failed (%s); falling back to plain mmap. "
                    "SGLANG_HUGEPAGE_SIZE=%s will be ignored.",
                    e,
                    hugepage_size,
                )
        alloc_bytes = math.ceil(n_bytes / mmap.PAGESIZE) * mmap.PAGESIZE

    # Plain mmap path -- used directly when no hugepages requested, or as fallback.
    # torch.frombuffer keeps a reference to mm inside the tensor storage, so mm
    # stays alive until the tensor is freed and mmap.mmap.__del__ calls munmap.
    paced = os.environ.get("SGLANG_HICACHE_PACED_POPULATE") == "1"
    # Write-population establishes private writable pages before registration.
    # Recent Linux kernels copy long-term FOLL_PIN anonymous pages for a fork
    # child to preserve the parent's pinned pages. CUDA registration across
    # fork is unverified here; the PLE table is used in the registering process.
    flags = (mmap.MAP_PRIVATE if private else mmap.MAP_SHARED) | mmap.MAP_ANONYMOUS
    if not private and not paced and thp is None and not release_gil:
        flags |= _MAP_POPULATE
    mm = mmap.mmap(
        -1,
        alloc_bytes,
        flags=flags,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    try:
        advise = (
            partial(_madvise_without_gil, mm)
            if release_gil and _libc is not None
            else mm.madvise
        )
        if thp:
            try:
                advise(_MADV_HUGEPAGE)
            except OSError as exc:
                logger.warning("MADV_HUGEPAGE failed for %d bytes: %s", alloc_bytes, exc)
        elif thp is False:
            advise(_MADV_NOHUGEPAGE)

        if paced:
            _paced_populate(mm, alloc_bytes, advise, label)
        elif release_gil:
            chunk = _populate_chunk_bytes()
            fallback = _populate_by_touch()
            for off in range(0, alloc_bytes, chunk):
                length = min(chunk, alloc_bytes - off)
                if not fallback:
                    try:
                        advise(_MADV_POPULATE_WRITE, off, length)
                    except OSError:
                        fallback = True
                if fallback:
                    _touch_pages(mm, off, length)
        else:
            try:
                advise(_MADV_POPULATE_WRITE)
            except OSError:
                if not flags & _MAP_POPULATE:
                    _touch_pages(mm, 0, alloc_bytes)
        address = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        _log_mapping_hugepages(address, alloc_bytes, label, started)
        return torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    except Exception:
        mm.close()
        raise


def alloc_shm(dims: tuple, dtype: torch.dtype) -> tuple[torch.Tensor, int, mmap.mmap]:
    """Allocate a host tensor via shared memory (/dev/shm).

    Returns a tuple of (tensor, fd, mm).
    The caller is responsible for keeping the fd open if they need to share it,
    and closing it when they are done.
    """
    started = _monotonic()
    hugepage_size = (envs.SGLANG_HUGEPAGE_SIZE.get() or "").strip().upper()
    n_bytes = math.prod(dims) * torch.empty([], dtype=dtype).element_size()

    # Note: hugepages are not directly supported with /dev/shm mmap files
    # without mounting hugetlbfs there, so we fall back to plain page size.
    if hugepage_size != "":
        logger.warning(
            "Hugepages are not supported with SHM allocator. "
            "Falling back to plain page-size mmap."
        )

    page_size = mmap.PAGESIZE
    alloc_bytes = math.ceil(n_bytes / page_size) * page_size

    # Create an anonymous shared memory file descriptor via memfd_create
    fd = None
    try:
        # MFD_CLOEXEC is standard on Linux 3.17+
        fd = os.memfd_create(
            f"sglang_host_pool_{uuid.uuid4().hex}",
            flags=getattr(os, "MFD_CLOEXEC", 1),
        )
    except (AttributeError, OSError):
        # Fallback to creating a file in /dev/shm if memfd_create is not supported
        shm_path = f"/dev/shm/sglang_host_pool_{uuid.uuid4().hex}.mmap"
        try:
            fd = os.open(shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                os.unlink(shm_path)
            except OSError:
                pass
        except Exception as e:
            raise OSError(f"Failed to create shm file: {e}")

    try:
        os.ftruncate(fd, alloc_bytes)
        mm = mmap.mmap(
            fd,
            alloc_bytes,
            flags=mmap.MAP_SHARED | _MAP_POPULATE,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        try:
            # MADV_POPULATE_WRITE guarantees pages are populated and writable,
            # throwing an error on failure (e.g. out of memory).
            mm.madvise(_MADV_POPULATE_WRITE)
        except OSError:
            # Fall back to MAP_POPULATE if MADV_POPULATE_WRITE is not supported (<5.14 kernel).
            pass
    except Exception as e:
        if fd is not None:
            os.close(fd)
        raise e

    address = ctypes.addressof(ctypes.c_char.from_buffer(mm))
    _log_mapping_hugepages(address, alloc_bytes, "HiCache SHM", started)
    tensor = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    return tensor, fd, mm
