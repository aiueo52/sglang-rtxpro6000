# Modified by aiueo52 for flash-next-fast (2026); see MODIFICATIONS.md.

from __future__ import annotations

import ctypes
import json
import logging
import math
import mmap
import os
import re
import threading
import time
import traceback
import weakref
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cache, partial

import torch

from sglang.srt.mem_cache.storage.mmap import alloc_mmap

logger = logging.getLogger(__name__)

_PREPIN_ALIGNMENT = 2 * 1024 * 1024
_PREPIN_ROOM_SLACK = 64 * 1024 * 1024
_prepin_lock = threading.Lock()
_prepin_base = None
_prepin_size = 0
_prepin_cursor = 0
_prepin_initialized = False
_prepin_slices = {}
_prepin_hold = None
_prepin_task = None
_prepin_register_device = None
# The registered pieces of the arena (None = one registration of _prepin_base).
_prepin_regions = None
_prepin_pending_regions = None
_host_copy_units = threading.local()


@contextmanager
def host_copy_unit(unit: int | None):
    """Declare the memcpy blocks for host buffers allocated in this scope.

    A positive unit is a block size in bytes from the start of each buffer.
    Zero means no memcpy, and None means the entire buffer is one block.
    """
    # Memcpy across two registrations fails with invalid
    # argument. UVA kernels can use buffers with arbitrary piece edges.
    previous = getattr(_host_copy_units, "unit", None)
    _host_copy_units.unit = unit
    try:
        yield
    finally:
        _host_copy_units.unit = previous


class HostPinTask:
    """Run one host allocation and registration on a single worker."""

    def __init__(self, name: str, allocate: Callable[[], torch.Tensor]):
        def run():
            started = time.perf_counter()
            try:
                buffer = allocate()
            except BaseException as exc:
                # A failed registration can leave the mmap in a traceback frame.
                traceback.clear_frames(exc.__traceback__)
                raise
            return buffer, time.perf_counter() - started

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        try:
            self._future = self._executor.submit(run)
        finally:
            self._executor.shutdown(wait=False)

    def join(self) -> tuple[torch.Tensor, float, float]:
        started = time.perf_counter()
        self._executor.shutdown()
        buffer, duration = self._future.result()
        return buffer, time.perf_counter() - started, duration


def prepin_host_arena(device: int | None = None) -> None:
    """Start populating and registering the process-wide host arena."""
    global _prepin_task, _prepin_register_device, _prepin_pending_regions
    with _prepin_lock:
        if _prepin_initialized or _prepin_task is not None:
            return
        value = os.environ.get("SGLANG_HICACHE_PREPIN_BYTES", "")
        if not value:
            return
        if re.fullmatch(r"[+-]?[0-9]+", value) is None or int(value, 10) < 0:
            raise ValueError(
                "SGLANG_HICACHE_PREPIN_BYTES must be a non-negative decimal "
                f"integer (bytes); got {value!r}"
            )
        n = int(value, 10)
        if n == 0:
            return
        if os.environ.get("SGLANG_HICACHE_PREPIN_ASYNC") == "1":
            if device is None:
                device = torch.cuda.current_device()
            # With SGLANG_HICACHE_PREPIN_LATE=1 the prepin starts after the
            # load and can still run during the CUDA graph captures. A cudaHostRegister
            # from another thread during a capture invalidates it, so the
            # worker only populates and wait_for_prepin() registers on the joining thread
            # (the pool init, after the captures).
            late = os.environ.get("SGLANG_HICACHE_PREPIN_LATE", "0") == "1"
            # With SGLANG_HICACHE_PREPIN_REGISTER_EARLY=1 the worker
            # registers right after the populate, with its own thread's stream capture mode
            # set to relaxed (the way PyTorch's allocator calls cudaMalloc during a capture),
            # so the register no longer waits for the pool init on the main path. Without the
            # runtime call it stays on the joining thread as above.
            early = (
                late
                and os.environ.get("SGLANG_HICACHE_PREPIN_REGISTER_EARLY", "0") == "1"
                and _capture_mode_exchange() is not None
            )
            _prepin_register_device = device if late and not early else None
            # With SGLANG_HICACHE_PREPIN_REGISTER_PIECE_MB=<MiB> > 0 the
            # early (EJ) register goes in page-aligned pieces, each in relaxed mode. One 32 GB
            # cudaHostRegister holds this process's mmap lock for ~1 s, so the main thread's
            # brk/mmap waited the whole time even with the call on the worker (EJ, 1130x); with
            # pieces it waits at most about one piece. Default 0 = one register (EJ as is);
            # ignored without EJ.
            piece = (
                _ple_chunk_bytes("SGLANG_HICACHE_PREPIN_REGISTER_PIECE_MB", 0, mmap.PAGESIZE)
                if early
                else 0
            )
            # Put page-aligned piece edges on a copy-unit
            # grid so matching memcpy blocks can stay within one registration.
            if piece > 0:
                value = os.environ.get("SGLANG_HICACHE_PREPIN_REGISTER_UNIT") or "0"
                try:
                    unit = int(value, 10)
                    if unit < 0 or re.fullmatch(r"[+-]?[0-9]+", value) is None:
                        raise ValueError
                except ValueError:
                    logger.warning(
                        "hicache prepin: SGLANG_HICACHE_PREPIN_REGISTER_UNIT must "
                        "be a non-negative decimal integer; ignoring it"
                    )
                    unit = 0
                if unit > 0:
                    grid = math.lcm(unit, mmap.PAGESIZE)
                    piece = max(1, piece // grid) * grid
            _prepin_pending_regions = [] if 0 < piece < n else None
            _prepin_task = HostPinTask(
                "hicache-prepin",
                partial(
                    _register_prepin_arena, n, device=device,
                    register=not late or early, relaxed=early,
                    piece=piece, regions_out=_prepin_pending_regions,
                ),
            )
        else:
            _publish_prepin(_register_prepin_arena(n), n)


def _register_prepin_arena(
    n: int,
    *,
    device: int | None = None,
    register: bool = True,
    relaxed: bool = False,
    piece: int = 0,
    regions_out: list | None = None,
) -> torch.Tensor:
    logger.info("hicache prepin: start bytes=%d", n)
    start = time.perf_counter()
    use_private = (
        os.environ.get(
            "SGLANG_HICACHE_PREPIN_PRIVATE",
            "1" if os.environ.get("SGLANG_FAST_FRONT") == "1" else "0",
        )
        == "1"
    )
    # Opt-in THP for HiCache prepin (default 0: under Linux defrag=[madvise] with warm
    # page cache, MADV_HUGEPAGE on 32 GB triggers synchronous direct compaction).
    use_thp = use_private and (
        os.environ.get("SGLANG_HICACHE_PREPIN_THP", "0").strip().lower()
        in ("1", "true", "yes", "on")
    )
    base = (
        alloc_mmap((n,), torch.uint8, private=use_private, thp=True if use_thp else None)
        if device is None
        else alloc_mmap(
            (n,),
            torch.uint8,
            private=use_private,
            thp=True if use_thp else None,
            release_gil=True,
        )
    )
    populated = time.perf_counter()
    logger.info("hicache prepin: populated bytes=%d in %.2f s", n, populated - start)
    if not register:
        logger.info("hicache prepin: register left to the joining thread")
        return base
    if device is None:
        _cuda_host_register(base)
    else:
        torch.cuda.set_device(device)
        if relaxed and regions_out is not None and 0 < piece < n:
            _register_pieces_relaxed(base, n, piece, regions_out)
        elif relaxed:
            _cuda_host_register_relaxed(base)
        else:
            _cuda_host_register(base, release_gil=True)
    registered = time.perf_counter()
    if regions_out:
        how = " (worker thread, relaxed capture mode, %d pieces of %g MiB, piece bytes=%d)" % (
            len(regions_out), piece / (1 << 20), piece,
        )
    else:
        how = " (EJ: worker thread, relaxed capture mode)" if relaxed else ""
    logger.info(
        "hicache prepin: registered bytes=%d in %.2f s (total %.2f s)%s",
        n, registered - populated, registered - start, how,
    )
    return base


def _host_register_yield_s() -> float:
    """Optional micro-sleep between host-register pieces to avoid starving main-thread CUDA locks."""
    default_us = "200" if os.environ.get("SGLANG_FAST_FRONT") == "1" else "0"
    raw = os.environ.get("SGLANG_HOST_REGISTER_YIELD_US", default_us).strip()
    try:
        us = float(raw)
    except ValueError:
        return 0.0
    if not math.isfinite(us) or us <= 0.0:
        return 0.0
    return min(us, 50_000.0) * 1e-6


def _register_pieces_relaxed(base: torch.Tensor, n: int, piece: int, regions_out: list) -> None:
    """Register the arena piece by piece, each call in relaxed capture mode (see SGLANG_HICACHE_PREPIN_REGISTER_EARLY).

    Appends each registered piece to regions_out. On a failure, unregisters the pieces already
    done (also in relaxed mode), empties regions_out and raises. The GPU reaches the arena
    through the host pointer (UVA), so the pieces cover the same range as one registration.
    """
    flat = base.view(-1).view(torch.uint8)
    assert flat.numel() == n, (flat.numel(), n)
    yield_s = _host_register_yield_s()
    try:
        for offset in range(0, n, piece):
            region = flat[offset : min(offset + piece, n)]
            _cuda_host_register_relaxed(region)
            regions_out.append(region)
            if yield_s > 0.0 and offset + piece < n:
                time.sleep(yield_s)
    except BaseException:
        done = list(regions_out)
        regions_out.clear()
        _unregister_pieces(done, relaxed=True)
        raise


def _unregister_pieces(regions, *, relaxed: bool = False) -> None:
    """Unregister every piece once; a failing piece is logged and the rest still go."""
    exchange = _capture_mode_exchange() if relaxed else None
    for region in regions:  # in order (the driver does not care; the CPU test checks the order)
        mode = ctypes.c_int(_CAPTURE_MODE_RELAXED)
        swapped = exchange is not None and exchange(ctypes.byref(mode)) == 0
        try:
            _unregister_host_buffer(region)
        except Exception:  # noqa: BLE001 - one piece must not keep the others registered
            logger.exception("hicache prepin: unregister of a piece failed ptr=%#x", region.data_ptr())
        finally:
            if swapped:
                exchange(ctypes.byref(mode))


_CAPTURE_MODE_RELAXED = 2  # cudaStreamCaptureModeRelaxed


@cache
def _capture_mode_exchange():
    # cudaThreadExchangeStreamCaptureMode from the runtime PyTorch already loaded (the
    # same lookup as _host_register_without_gil). The mode is per calling thread.
    major = (torch.version.cuda or "").split(".")[0]
    soname = f"libcudart.so.{major if major != '11' else '11.0'}"
    try:
        exchange = ctypes.CDLL(soname).cudaThreadExchangeStreamCaptureMode
    except (OSError, AttributeError):
        logger.warning("Could not resolve cudaThreadExchangeStreamCaptureMode in %s", soname)
        return None
    exchange.argtypes = [ctypes.POINTER(ctypes.c_int)]
    exchange.restype = ctypes.c_int
    return exchange


def _cuda_host_register_relaxed(buffer: torch.Tensor) -> None:
    """cudaHostRegister from a worker thread that must not invalidate a capture elsewhere.

    In the default (global) mode, an unsafe call such as cudaHostRegister from any thread
    while another thread captures invalidates that capture. Relaxed mode on
    this thread only lets the call through; the thread's previous mode comes back after.
    """
    exchange = _capture_mode_exchange()
    mode = ctypes.c_int(_CAPTURE_MODE_RELAXED)
    rc = exchange(ctypes.byref(mode))
    if rc != 0:
        raise RuntimeError(f"cudaThreadExchangeStreamCaptureMode failed (rc={rc})")
    try:
        _cuda_host_register(buffer, release_gil=True)
    finally:
        exchange(ctypes.byref(mode))  # mode holds the previous value: put it back


def _publish_prepin(base: torch.Tensor, size: int, regions: list | None = None) -> None:
    global _prepin_base, _prepin_size, _prepin_initialized, _prepin_hold, _prepin_regions
    # Publish only after successful registration; retain the owning mapping.
    _prepin_base = base
    _prepin_hold = base
    _prepin_size = size
    _prepin_regions = list(regions) if regions else None
    _prepin_initialized = True


def wait_for_prepin() -> None:
    global _prepin_task, _prepin_register_device, _prepin_pending_regions
    with _prepin_lock:
        if _prepin_task is None:
            return
        regions, _prepin_pending_regions = _prepin_pending_regions, None
        base, waited, duration = _prepin_task.join()
        _prepin_task = None
        logger.info("hicache prepin: join wait=%.3f s background=%.3f s", waited, duration)
        device, _prepin_register_device = _prepin_register_device, None
        if device is not None:
            started = time.perf_counter()
            with torch.cuda.device(device):
                _cuda_host_register(base, release_gil=True)
            logger.info(
                "hicache prepin: registered bytes=%d on the joining thread in %.2f s",
                base.numel(), time.perf_counter() - started,
            )
        _publish_prepin(base, base.numel(), regions)


def prepin_room_bytes() -> int:
    """Conservative pool capacity remaining in the already registered arena."""
    wait_for_prepin()
    with _prepin_lock:
        if _prepin_base is None:
            return 0
        off = (
            (_prepin_cursor + _PREPIN_ALIGNMENT - 1)
            // _PREPIN_ALIGNMENT * _PREPIN_ALIGNMENT
        )
        return max(0, _prepin_size - off - _PREPIN_ROOM_SLACK)


class HostTensorAllocator:
    def __init__(self):
        """Initialize the HostTensorAllocator."""
        self.dtype = None
        self.dims = None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert (
            device == "cpu"
        ), f"HostTensorAllocator only supports CPU allocations; got device={device!r}"
        self.dtype = dtype
        self.dims = dims
        return alloc_mmap(dims, dtype)


class ShmHostTensorAllocator(HostTensorAllocator):
    def __init__(self):
        super().__init__()
        self.fds = []
        self.mms = []

    @property
    def fd(self):
        return self.fds[0] if self.fds else None

    @property
    def mm(self):
        return self.mms[0] if self.mms else None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert (
            device == "cpu"
        ), f"ShmHostTensorAllocator only supports CPU allocations; got device={device!r}"
        self.dtype = dtype
        self.dims = dims
        from sglang.srt.mem_cache.storage.mmap import alloc_shm

        tensor, fd, mm = alloc_shm(dims, dtype)
        self.fds.append(fd)
        self.mms.append(mm)
        return tensor

    def __del__(self):
        for fd in getattr(self, "fds", []):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.fds = []


def get_allocator_from_storage(allocator_type):
    if allocator_type == "mooncake":
        try:
            from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
                MooncakeHostTensorAllocator,
            )

            return MooncakeHostTensorAllocator()
        except ImportError:
            logger.warning(
                "Mooncake's tensor allocator requires mooncake >= 0.3.8.post1. "
                "Please upgrade Mooncake by 'pip install mooncake-transfer-engine --upgrade'. "
                "Fallback to use default allocator."
            )
            return HostTensorAllocator()
    elif allocator_type == "mori":
        try:
            from sglang.srt.mem_cache.storage.umbp.umbp_host_allocator import (
                UMBPHostTensorAllocator,
            )

            return UMBPHostTensorAllocator()
        except (ImportError, RuntimeError) as exc:
            logger.warning(
                "UMBPHostTensorAllocator unavailable (%s). "
                "Falling back to torch.empty-based allocator.",
                exc,
            )
            return HostTensorAllocator()
    elif allocator_type == "shm":
        return ShmHostTensorAllocator()
    else:
        return HostTensorAllocator()


def get_allocator_type() -> str:
    """The host-allocator kind the published HiCache configuration asks for."""
    from sglang.srt.runtime_context import get_memory

    backend = get_memory().hicache_storage_backend
    if backend == "shm":
        return "shm"
    if backend == "dynamic":
        extra_config_str = get_memory().hicache_storage_backend_extra_config
        if extra_config_str:
            try:
                config = json.loads(extra_config_str)
                if config.get("allocator") == "shm":
                    return "shm"
            except Exception:
                pass
    return backend or "default"


@cache
def _host_register_without_gil():
    # CDLL releases the GIL for the runtime call. The NVIDIA runtime is already
    # loaded by PyTorch, which also sets the device on the calling thread.
    major = (torch.version.cuda or "").split(".")[0]
    soname = f"libcudart.so.{major if major != '11' else '11.0'}"
    try:
        register = ctypes.CDLL(soname).cudaHostRegister
    except (OSError, AttributeError):
        logger.warning("Could not resolve cudaHostRegister in %s; using PyTorch", soname)
        return None
    register.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    register.restype = ctypes.c_int
    return register


def _cuda_host_register(buffer: torch.Tensor, *, release_gil: bool = False) -> None:
    cudart = torch.cuda.cudart()
    n_bytes = buffer.numel() * buffer.element_size()
    register = _host_register_without_gil() if release_gil else None
    if register is None:
        rc = cudart.cudaHostRegister(buffer.data_ptr(), n_bytes, 0)
    else:
        rc = cudart.cudaError(register(buffer.data_ptr(), n_bytes, 0))
    if int(rc) != 0:
        raise RuntimeError(
            f"cudaHostRegister failed (rc={int(rc)}, "
            f"{cudart.cudaGetErrorString(rc)}) for ptr={buffer.data_ptr():#x} "
            f"size={n_bytes}; host buffer is not pinned and device transfers "
            f"may silently return stale data."
        )


def _cuda_host_unregister(buffer: torch.Tensor) -> None:
    global _prepin_base, _prepin_regions
    with _prepin_lock:
        if buffer.data_ptr() in _prepin_slices:
            del _prepin_slices[buffer.data_ptr()]
            if _prepin_slices:
                return
            # The last live slice releases the registration of the whole arena; the mapping itself stays alive in _prepin_hold so remaining views never dangle.
            base, regions = _prepin_base, _prepin_regions
            try:
                if regions is not None:
                    _unregister_pieces(regions)  # A failed merge can leave no pieces
                else:
                    _unregister_host_buffer(base)
            finally:
                _prepin_base = None
                _prepin_regions = None
                _prepin_slices.clear()
            return
    _unregister_host_buffer(buffer)


def _unregister_host_buffer(buffer: torch.Tensor) -> None:
    cudart = torch.cuda.cudart()
    rc = cudart.cudaHostUnregister(buffer.data_ptr())
    if int(rc) != 0:
        # Best-effort on shutdown: warn, don't raise -- a leak is reclaimed at exit.
        logger.warning(
            "cudaHostUnregister failed (rc=%d, %s) for ptr=%#x",
            int(rc),
            cudart.cudaGetErrorString(rc),
            buffer.data_ptr(),
        )


def _release_registered_mmap(buffer: torch.Tensor, cuda_device: torch.device) -> None:
    with torch.cuda.device(cuda_device):
        _unregister_host_buffer(buffer)


def alloc_registered_mmap(
    dims: tuple,
    dtype: torch.dtype,
    *,
    thp: bool,
    cuda_device: torch.device,
    private: bool = False,
    release_gil: bool = False,
) -> torch.Tensor:
    """Allocate a standalone UVA tensor and unregister it when its storage dies."""
    started = time.perf_counter()
    buffer = alloc_mmap(
        dims, dtype, thp=thp, private=private, release_gil=release_gil, label="PLE"
    )
    populated = time.perf_counter()
    # frombuffer ties the registration lifetime to the storage shared by
    # Parameters and views. The finalizer holds the mapping until unregister.
    n_bytes = buffer.numel() * buffer.element_size()
    owner = (ctypes.c_uint8 * n_bytes).from_address(buffer.data_ptr())
    tensor = torch.frombuffer(owner, dtype=dtype).view(dims)
    with torch.cuda.device(cuda_device):
        _cuda_host_register(buffer, release_gil=release_gil)
    cleanup = weakref.finalize(owner, _release_registered_mmap, buffer, cuda_device)
    cleanup.atexit = False  # The driver releases registrations at process exit.
    logger.info(
        "Registered host mmap: bytes=%d thp=%s populate=%.3fs register=%.3fs",
        n_bytes, thp, populated - started, time.perf_counter() - populated,
    )
    return tensor


def alloc_registered_memfd(
    fd: int,
    dims: tuple,
    dtype: torch.dtype,
    *,
    cuda_device: torch.device,
    release_gil: bool = False,
) -> torch.Tensor:
    """Map a filled PLE memfd, taking ownership of its descriptor."""
    import mmap

    from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
        _MADV_POPULATE_WRITE,
        _madvise_without_gil,
    )

    started = time.perf_counter()
    n_bytes = math.prod(dims) * dtype.itemsize
    alloc_bytes = -(-n_bytes // mmap.PAGESIZE) * mmap.PAGESIZE
    try:
        mm = mmap.mmap(
            fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE
        )
    finally:
        os.close(fd)

    # Both the populate and cudaHostRegister hold this process's mmap_lock while they walk the
    # table, so the main thread's mmap/munmap/brk (Python arenas, malloc, safetensors maps) wait behind them. With the
    # 1 GiB populate chunks and one 51 GB register the target load's main thread stood still ~4 s. Smaller pieces let
    # it in between. SGLANG_PLE_EARLY_POPULATE_CHUNK_MB (default 1024 = as before), SGLANG_PLE_EARLY_REGISTER_CHUNK_MB
    # (default 0 = one register for the whole table, as before).
    populate_chunk = _ple_chunk_bytes("SGLANG_PLE_EARLY_POPULATE_CHUNK_MB", 1024, mmap.PAGESIZE)
    register_chunk = _ple_chunk_bytes("SGLANG_PLE_EARLY_REGISTER_CHUNK_MB", 0, mmap.PAGESIZE)
    try:
        pop_threads = max(
            1,
            min(
                16,
                int(
                    os.environ.get(
                        "SGLANG_PLE_EARLY_POPULATE_THREADS",
                        "8" if release_gil else "1",
                    )
                ),
            ),
        )
    except ValueError:
        pop_threads = 8 if release_gil else 1
    if os.environ.get("SGLANG_PLE_EARLY_POPULATE", "write") == "write":
        chunk = populate_chunk
        try:
            if release_gil and pop_threads > 1 and alloc_bytes > chunk:
                offsets = range(0, alloc_bytes, chunk)

                def _pop_one(off: int) -> None:
                    _madvise_without_gil(
                        mm, _MADV_POPULATE_WRITE, off, min(chunk, alloc_bytes - off)
                    )

                with ThreadPoolExecutor(
                    max_workers=pop_threads, thread_name_prefix="ple-pop"
                ) as pool:
                    for fut in [pool.submit(_pop_one, off) for off in offsets]:
                        fut.result()
            else:
                advise = partial(_madvise_without_gil, mm) if release_gil else mm.madvise
                for offset in range(0, alloc_bytes, chunk):
                    advise(_MADV_POPULATE_WRITE, offset, min(chunk, alloc_bytes - offset))
        except OSError:
            pass  # Registration will fault in any pages that are still missing.
    populated = time.perf_counter()

    if release_gil:
        try:
            from sglang.srt.model_loader import ple_early as _ple_early

            if _ple_early.register_after_target_enabled():
                t_rg0 = time.perf_counter()
                _ple_early.wait_register_gate(timeout=60.0)
                rg_wait = time.perf_counter() - t_rg0
                if rg_wait >= 0.01:
                    logger.info(
                        "PLE early register gate: waited %.3fs for target weight load before cudaHostRegister",
                        rg_wait,
                    )
        except Exception:
            pass
    reg_started = time.perf_counter()

    def _kick_hicache_after_ple() -> None:
        if (
            os.environ.get("SGLANG_FAST_FRONT") == "1"
            and os.environ.get("SGLANG_HICACHE_PREPIN_LATE") == "1"
            and os.environ.get("SGLANG_HICACHE_PREPIN_AFTER_PLE", "1") != "0"
        ):
            dev_idx = (
                cuda_device.index
                if isinstance(cuda_device, torch.device) and cuda_device.index is not None
                else (cuda_device if isinstance(cuda_device, int) else None)
            )
            prepin_host_arena(device=dev_idx)

    buffer = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    owner = (ctypes.c_uint8 * n_bytes).from_address(buffer.data_ptr())
    tensor = torch.frombuffer(owner, dtype=dtype).view(dims)
    try:
        if register_chunk <= 0 or register_chunk >= n_bytes:
            with torch.cuda.device(cuda_device):
                _cuda_host_register(buffer, release_gil=release_gil)
            cleanup = weakref.finalize(owner, _release_registered_mmap, buffer, cuda_device)
            pieces = 1
        else:
            regions = _register_in_pieces(buffer, n_bytes, register_chunk, cuda_device, release_gil)
            cleanup = weakref.finalize(owner, _release_registered_pieces, regions, cuda_device)
            pieces = len(regions)
        cleanup.atexit = False
        if pieces == 1 and populate_chunk == 1 << 30:
            logger.info(
                "Registered host memfd: bytes=%d populate=%.3fs register=%.3fs",
                n_bytes, populated - started, time.perf_counter() - reg_started,
            )
        else:
            logger.info(
                "Registered host memfd: bytes=%d populate=%.3fs register=%.3fs "
                "(populate chunk %d MiB, register pieces %d)",
                n_bytes, populated - started, time.perf_counter() - reg_started,
                populate_chunk >> 20, pieces,
            )
    finally:
        _kick_hicache_after_ple()
    return tensor


def alloc_registered_existing_mmap(
    mm: mmap.mmap,
    dims: tuple,
    dtype: torch.dtype,
    *,
    cuda_device: torch.device,
    release_gil: bool = False,
    thp: bool = True,
) -> torch.Tensor:
    """Register an already-populated in-process PLE mmap (e.g. 2 MiB THP anon) without re-populating."""
    n_bytes = math.prod(dims) * dtype.itemsize
    if len(mm) < n_bytes:
        mm.close()
        raise ValueError(f"existing mmap smaller than requested table ({len(mm)} < {n_bytes})")

    register_chunk = _ple_chunk_bytes("SGLANG_PLE_EARLY_REGISTER_CHUNK_MB", 0, mmap.PAGESIZE)

    if release_gil:
        try:
            from sglang.srt.model_loader import ple_early as _ple_early

            if _ple_early.register_after_target_enabled():
                t_rg0 = time.perf_counter()
                _ple_early.wait_register_gate(timeout=60.0)
                rg_wait = time.perf_counter() - t_rg0
                if rg_wait >= 0.01:
                    logger.info(
                        "PLE early register gate: waited %.3fs for target weight load before cudaHostRegister",
                        rg_wait,
                    )
        except Exception:
            pass
    reg_started = time.perf_counter()

    def _kick_hicache_after_ple() -> None:
        if (
            os.environ.get("SGLANG_FAST_FRONT") == "1"
            and os.environ.get("SGLANG_HICACHE_PREPIN_LATE") == "1"
            and os.environ.get("SGLANG_HICACHE_PREPIN_AFTER_PLE", "1") != "0"
        ):
            dev_idx = (
                cuda_device.index
                if isinstance(cuda_device, torch.device) and cuda_device.index is not None
                else (cuda_device if isinstance(cuda_device, int) else None)
            )
            prepin_host_arena(device=dev_idx)

    buffer = torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims)
    owner = (ctypes.c_uint8 * n_bytes).from_address(buffer.data_ptr())
    tensor = torch.frombuffer(owner, dtype=dtype).view(dims)
    try:
        if register_chunk <= 0 or register_chunk >= n_bytes:
            with torch.cuda.device(cuda_device):
                _cuda_host_register(buffer, release_gil=release_gil)
            cleanup = weakref.finalize(owner, _release_registered_mmap, buffer, cuda_device)
            pieces = 1
        else:
            regions = _register_in_pieces(buffer, n_bytes, register_chunk, cuda_device, release_gil)
            cleanup = weakref.finalize(owner, _release_registered_pieces, regions, cuda_device)
            pieces = len(regions)
        cleanup.atexit = False
        logger.info(
            "Registered host inproc-mmap: bytes=%d thp=%s populate=0.000s register=%.3fs (pieces %d)",
            n_bytes,
            thp,
            time.perf_counter() - reg_started,
            pieces,
        )
    finally:
        _kick_hicache_after_ple()
    return tensor


def _ple_chunk_bytes(name: str, default_mb: int, page: int) -> int:
    """Page-multiple bytes from a MiB setting; a bad or negative value means the default."""
    try:
        mb = int(os.environ.get(name, default_mb))
    except ValueError:
        mb = default_mb
    if mb < 0:
        mb = default_mb
    return (mb << 20) // page * page


def _register_in_pieces(buffer, n_bytes, piece, cuda_device, release_gil):
    """cudaHostRegister one mapping in page-aligned pieces; on a failure, unregister the done ones and raise.

    The GPU reads the table through the host pointer (UVA), and each piece is mapped at its own host address, so the
    pieces together cover the same range as one registration would.
    """
    flat = buffer.view(-1).view(torch.uint8)
    assert flat.numel() == n_bytes
    regions = []
    yield_s = _host_register_yield_s() if release_gil else 0.0
    with torch.cuda.device(cuda_device):
        try:
            for offset in range(0, n_bytes, piece):
                region = flat[offset : min(offset + piece, n_bytes)]
                _cuda_host_register(region, release_gil=release_gil)
                regions.append(region)
                if yield_s > 0.0 and offset + piece < n_bytes:
                    time.sleep(yield_s)
        except BaseException:
            for region in regions:  # in order (the driver does not care; the CPU test mock pops in order)
                _unregister_host_buffer(region)
            raise
    return regions


def _release_registered_pieces(regions, cuda_device: torch.device) -> None:
    with torch.cuda.device(cuda_device):
        for region in regions:  # in order (the driver does not care; the CPU test mock pops in order)
            _unregister_host_buffer(region)


def _prepin_copy_offset(off: int, n_bytes: int, block: int) -> int:
    """Fit the copy blocks of an in-bounds slice while holding _prepin_lock."""
    global _prepin_base, _prepin_regions
    # Move the slice or merge its overlapping registrations
    # if a piece edge would otherwise sit inside a CUDA memcpy block.
    base, regions = _prepin_base, _prepin_regions
    base_ptr = base.data_ptr()
    edges = [region.data_ptr() - base_ptr for region in regions[1:]]
    first = bisect_right(edges, off)
    last = bisect_left(edges, off + n_bytes)
    if all((edge - off) % block == 0 for edge in edges[first:last]):
        return off

    moved = edges[first]
    moved_end = moved + n_bytes
    if moved_end <= _prepin_size and all(
        (edge - moved) % block == 0
        for edge in edges[first + 1 : bisect_left(edges, moved_end)]
    ):
        logger.info(
            "hicache prepin: slice moved to a piece edge offset=%d skipped=%d bytes",
            moved, moved - off,
        )
        return moved

    start = regions[first].data_ptr() - base_ptr
    end = regions[last].data_ptr() - base_ptr + regions[last].numel()
    merged = base[start:end]
    started = time.perf_counter()
    _unregister_pieces(regions[first : last + 1], relaxed=True)
    try:
        _cuda_host_register_relaxed(merged)
    except BaseException:
        # Disable further carving and retain only live registrations for release.
        del regions[first : last + 1]
        _prepin_base = None
        if not _prepin_slices:
            _unregister_pieces(regions, relaxed=True)
            _prepin_regions = None
        raise
    regions[first : last + 1] = [merged]
    logger.warning(
        "hicache prepin: merged pieces %d..%d bytes=%d for a slice whose copies "
        "would cross a piece edge in %.2f s",
        first, last, end - start, time.perf_counter() - started,
    )
    return off


def alloc_with_host_register(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: HostTensorAllocator,
) -> torch.Tensor:
    """
    Allocate tensor and register host memory with cudaHostRegister.
    CudaHostRegister only applies when pin_memory=True.
    """
    no_room = None
    if pin_memory:
        wait_for_prepin()
    if pin_memory and type(allocator) is HostTensorAllocator:
        with _prepin_lock:
            if _prepin_base is not None:
                n_bytes = math.prod(dims) * dtype.itemsize
                if n_bytes > 0:
                    assert (
                        device == "cpu"
                    ), f"HostTensorAllocator only supports CPU allocations; got device={device!r}"
                    global _prepin_cursor
                    off = (
                        (_prepin_cursor + _PREPIN_ALIGNMENT - 1)
                        // _PREPIN_ALIGNMENT * _PREPIN_ALIGNMENT
                    )
                    left = max(0, _prepin_size - off)
                    if off + n_bytes <= _prepin_size:
                        if _prepin_regions is not None and len(_prepin_regions) > 1:
                            unit = getattr(_host_copy_units, "unit", None)
                            if unit != 0:
                                off = _prepin_copy_offset(
                                    off, n_bytes, n_bytes if unit is None else unit
                                )
                        ptr = _prepin_base.data_ptr() + off
                        array = (ctypes.c_uint8 * n_bytes).from_address(ptr)
                        buffer = torch.frombuffer(array, dtype=dtype).reshape(dims)
                        allocator.dtype = dtype
                        allocator.dims = dims
                        _prepin_slices[ptr] = array
                        _prepin_cursor = off + n_bytes
                        logger.info(
                            "hicache prepin: slice bytes=%d offset=%d left=%d",
                            n_bytes, off, _prepin_size - _prepin_cursor,
                        )
                        return buffer
                    no_room = (n_bytes, left)
    if pin_memory and _prepin_base is not None:
        n_bytes = math.prod(dims) * dtype.itemsize
        if n_bytes > 0:
            # Import lazily: base imports common while defining its pool classes.
            from sglang.srt.mem_cache.pool_host.base import host_free_budget_bytes

            free = host_free_budget_bytes()
            if n_bytes > free:
                raise ValueError(
                    "Not enough host memory available. Requesting "
                    f"{n_bytes / 1e9:.2f} GB but only have {free / 1e9:.2f} GB free "
                    "(the HiCache prepin arena could not hold this buffer). "
                    "Please reduce the size of the hierarchical cache or set "
                    "SGLANG_HICACHE_PREPIN_BYTES=0."
                )
    if no_room is not None:
        logger.warning(
            "hicache prepin: no room for bytes=%d (left=%d); "
            "using the normal path",
            *no_room,
        )
    buffer = allocator.allocate(dims, dtype=dtype, device=device)
    if pin_memory:
        _cuda_host_register(buffer)
    return buffer


def alloc_with_pin_memory(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
) -> torch.Tensor:
    """
    Allocate tensor using PyTorch's built-in pin_memory flag.
    """
    buffer = torch.empty(dims, dtype=dtype, device=device, pin_memory=pin_memory)
    return buffer


ALLOC_MEMORY_FUNCS = defaultdict(
    lambda: alloc_with_host_register,
    {
        "npu": alloc_with_pin_memory,
        "musa": alloc_with_pin_memory,
    },
)
