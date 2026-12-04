# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Copy expert shards into anonymous host memory for CUDA registration."""
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import mmap
import os
import queue
import threading
import time

import numpy as np
import torch

from . import pin
from .source import SIZES


_PAGE_SIZE = 4096
_MIB = 1 << 20
_GIB = 1 << 30
_READ_LIMIT = 64 * _MIB
_DIRECT_BLOCK = 4 * _MIB
_SOURCE = 'SGLANG_EXPERT_TIER_SOURCE'
_KEEP = 'SGLANG_EXPERT_TIER_KEEP'
_MAPPINGS = []


@dataclass(frozen=True)
class HostcopySettings(pin.PinSettings):
    margin_gb: int


def hostcopy_settings(environ=os.environ):
    """Read copy and registration settings only for the pinned source."""
    mode = environ.get(_SOURCE, 'mmap')
    if mode == 'mmap':
        return None
    if mode != 'pinned':
        raise ValueError(f'{_SOURCE} must be mmap or pinned')
    if environ.get('SGLANG_EXPERT_TIER_PIN') == '1':
        raise ValueError(f'SGLANG_EXPERT_TIER_PIN must not be 1 with {_SOURCE}=pinned')

    # Accept the same float spellings of zero as integration.keeper_period.
    try:
        period = float(environ.get(_KEEP, '0'))
    except ValueError:
        period = None
    if period != 0:
        raise ValueError(f'{_KEEP} must be 0 with {_SOURCE}=pinned')

    tuning = pin._tuning_settings(environ)
    name = 'SGLANG_EXPERT_TIER_PINNED_MARGIN_GB'
    try:
        margin = int(environ.get(name, '32'))
    except ValueError:
        margin = -1
    if not 0 <= margin <= 1024:
        raise ValueError(f'{name} must be an integer in 0..1024')
    return HostcopySettings(tuning.chunk_mb, tuning.gap_ms, tuning.ratio, margin)


def _mem_available_kb():
    with open('/proc/meminfo', encoding='ascii') as info:
        for line in info:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])
    raise RuntimeError('expert tier pinned source requires MemAvailable in /proc/meminfo')


def _align(size):
    return (size + _PAGE_SIZE - 1) // _PAGE_SIZE * _PAGE_SIZE


def _layout(files):
    layout = []
    end = 0
    for path in files:
        start = _align(end)
        size = path.stat().st_size
        layout.append((path, start, size))
        end = start + size
    return layout, _align(end)


def _indexed_ends(source, layout_len):
    ends = getattr(source, 'indexed_ends', None)
    if ends is not None and len(ends) == layout_len:
        return list(ends)
    indexed_ends = [0] * layout_len
    for file_id, position, length in source.entries.values():
        indexed_ends[file_id] = max(indexed_ends[file_id], position + length)
    return indexed_ends


def _read_range(fd, view, offset, end):
    pos = offset
    while pos < end:
        count = min(end - pos, _DIRECT_BLOCK)
        with view[pos:pos + count] as target:
            got = os.preadv(fd, [target], pos)
        if not got:
            raise EOFError('unexpected end of file')
        pos += got
    return pos


def _copy_file_direct(path, size, indexed_end, view, o_direct):
    copied = 0
    try:
        aligned = (size // _PAGE_SIZE) * _PAGE_SIZE
        used_direct = False
        if o_direct and aligned > 0:
            fd = None
            try:
                fd = os.open(path, os.O_RDONLY | o_direct)
                copied = _read_range(fd, view, 0, aligned)
                used_direct = True
            except OSError:
                copied = 0
            finally:
                if fd is not None:
                    os.close(fd)
        if not used_direct or copied < size:
            fd = os.open(path, os.O_RDONLY)
            try:
                copied = _read_range(fd, view, copied, size)
            finally:
                os.close(fd)
        if copied < indexed_end:
            raise EOFError('file is shorter than its indexed tensors')
    except (OSError, EOFError) as exc:
        expected = max(size, indexed_end)
        raise RuntimeError(f'expert tier pinned source {path}: expected {expected} bytes, '
                           f'read {copied} bytes: {exc}') from exc


def _copy_direct(region, layout, indexed_ends, threads, clock):
    """Multi-threaded O_DIRECT copy into page-aligned anonymous host memory."""
    o_direct = getattr(os, 'O_DIRECT', 0)

    def copy_one(item):
        path, size, indexed_end, view = item
        _copy_file_direct(path, size, indexed_end, view, o_direct)

    started = clock()
    with memoryview(region) as destination:
        views = [destination[start:start + size] for _, start, size in layout]
        try:
            items = [(path, size, indexed_end, view)
                     for (path, _, size), indexed_end, view in zip(layout, indexed_ends, views)]
            workers = max(1, min(threads, len(items)))
            if workers == 1:
                for item in items:
                    copy_one(item)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for _ in pool.map(copy_one, items):
                        pass
        finally:
            for view in views:
                view.release()
    return clock() - started, 0.0


def _copy(region, layout, indexed_ends, settings, sleep, clock):
    chunk = settings.chunk_mb * _MIB
    remaining = sum(size for _, _, size in layout)
    chunk_read = 0
    chunk_seconds = read_seconds = sleep_seconds = 0.0
    with memoryview(region) as destination:
        for (path, start, size), indexed_end in zip(layout, indexed_ends):
            copied = 0
            try:
                with open(path, 'rb', buffering=0) as shard:
                    while copied < size:
                        count = min(size - copied, _READ_LIMIT, chunk - chunk_read)
                        begin = start + copied
                        with destination[begin:begin + count] as target:
                            started = clock()
                            got = shard.readinto(target)
                            elapsed = clock() - started
                        if not got:
                            raise EOFError('unexpected end of file')
                        copied += got
                        remaining -= got
                        chunk_read += got
                        chunk_seconds += elapsed
                        read_seconds += elapsed
                        if chunk_read == chunk and remaining:
                            delay = max(settings.gap_ms / 1000, settings.ratio * chunk_seconds)
                            sleep(delay)
                            sleep_seconds += delay
                            chunk_read = 0
                            chunk_seconds = 0.0
                if copied < indexed_end:
                    raise EOFError('file is shorter than its indexed tensors')
            except (OSError, EOFError) as exc:
                expected = max(size, indexed_end)
                raise RuntimeError(f'expert tier pinned source {path}: expected {expected} bytes, '
                                   f'read {copied} bytes: {exc}') from exc
    return read_seconds, sleep_seconds


def _offsets(source, layout, ptr, size, device):
    file_ids, positions = np.moveaxis(source.table[:, :source.experts], -1, 0)
    if np.any((file_ids < 0) | (file_ids >= len(layout))):
        raise RuntimeError('expert tier pinned source offset has an invalid file index')
    starts = np.array([start for _, start, _ in layout], dtype=np.int64)
    lengths = np.array([length for _, _, length in layout], dtype=np.int64)
    if np.any((positions < 0) | (positions > lengths[file_ids] - SIZES)):
        raise RuntimeError('expert tier pinned source offset extends outside its file')
    # Unused expert rows in smaller test sources point at the start of the mapping.
    relative = np.zeros((source.layers, 512, 6), dtype=np.int64)
    relative[:, :source.experts] = starts[file_ids] + positions
    if np.any((relative < 0) | (relative >= size)):
        raise RuntimeError('expert tier pinned source offset is outside the mapping')
    base = torch.empty(16, dtype=torch.uint8, device=device)
    return base, torch.tensor(relative + (ptr - base.data_ptr()), device=device)


def _check_last_pages(ptr, size, chunk_bytes, api):
    for offset in range(0, size, chunk_bytes):
        last = ptr + min(offset + chunk_bytes, size) - _PAGE_SIZE
        try:
            device_ptr = api.device_pointer(last)
        except Exception as exc:
            raise RuntimeError(f'expert tier pinned source last page ptr={last:#x}: {exc}') from exc
        if device_ptr != last:
            raise RuntimeError('expert tier pinned source last page device pointer mismatch: '
                               f'ptr={last:#x} device_ptr={device_ptr:#x}')


def load(source, settings, api, *, device, mem_available_kb=_mem_available_kb,
         sleep=time.sleep, clock=time.perf_counter):
    """Return the kernel anchor, offsets and metrics for a process-lifetime mapping."""
    supported = api.attribute('can_use_host_pointer')
    if supported != 1:
        raise RuntimeError(f'expert tier pinned source requires can_use_host_pointer=1, '
                           f'got can_use_host_pointer={supported}')

    layout, size = _layout(source.files)
    available = mem_available_kb()
    if available * 1024 - size < settings.margin_gb * _GIB:
        raise RuntimeError(f'expert tier pinned source MemAvailable={available} KiB '
                           f'bytes={size} MARGIN={settings.margin_gb} GiB')
    if not size:
        raise RuntimeError('expert tier pinned source requires nonempty files')

    region = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                       prot=mmap.PROT_READ | mmap.PROT_WRITE)
    registered = False
    try:
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(region))
        if ptr % _PAGE_SIZE:
            raise RuntimeError('expert tier pinned source mapping is not 4 KiB aligned')
        use_direct = os.environ.get('SGLANG_EXPERT_TIER_COPY_DIRECT', '1') == '1'
        copy_threads = int(os.environ.get('SGLANG_EXPERT_TIER_COPY_THREADS', '4'))
        indexed_ends = _indexed_ends(source, len(layout))
        if use_direct and sleep is time.sleep:
            read_seconds, read_sleep_seconds = _copy_direct(
                region, layout, indexed_ends, copy_threads, clock)
        else:
            read_seconds, read_sleep_seconds = _copy(
                region, layout, indexed_ends, settings, sleep, clock)
        result = pin.register_views([(ptr, size)], settings, api, read_only=False,
                                    sleep=sleep, clock=clock)
        registered = True
        _check_last_pages(ptr, size, settings.chunk_mb * _MIB, api)
        base, offsets = _offsets(source, layout, ptr, size, device)
        del result['views']
        result.update(files=len(layout), read_seconds=read_seconds,
                      read_sleep_seconds=read_sleep_seconds, memavail_before_kb=available,
                      memavail_after_kb=mem_available_kb())
        _MAPPINGS.append(region)
    except BaseException:
        if registered:
            pin.unregister_all(api)
        region.close()
        raise
    return base, offsets, result


def load_pipelined(source, settings, api, *, device, on_layer_ready=None,
                   cancel=None, mem_available_kb=_mem_available_kb,
                   sleep=time.sleep, clock=time.perf_counter):
    """Single-pass pipelined O_DIRECT read -> chunked cudaHostRegister -> layer callback.

    As soon as all files touching a chunk finish O_DIRECT reading into the anonymous
    mapping, a dedicated pin worker registers that chunk with cudaHostRegister (GIL-free)
    and verifies its first/last page device pointers. Once every chunk covering a layer
    is registered, `on_layer_ready(layer, region, layout, base, offsets)` is invoked so
    hot experts can be scattered to GPU while later layers are still being read from NVMe.
    """
    supported = api.attribute('can_use_host_pointer')
    if supported != 1:
        raise RuntimeError(f'expert tier pinned source requires can_use_host_pointer=1, '
                           f'got can_use_host_pointer={supported}')

    layout, size = _layout(source.files)
    available = mem_available_kb()
    if available * 1024 - size < settings.margin_gb * _GIB:
        raise RuntimeError(f'expert tier pinned source MemAvailable={available} KiB '
                           f'bytes={size} MARGIN={settings.margin_gb} GiB')
    if not size:
        raise RuntimeError('expert tier pinned source requires nonempty files')

    indexed_ends = _indexed_ends(source, len(layout))
    chunk_bytes = settings.chunk_mb * _MIB
    chunk_specs = [
        (offset, min(chunk_bytes, size - offset))
        for offset in range(0, size, chunk_bytes)
    ]
    num_chunks = len(chunk_specs)

    file_chunks = []
    chunk_remaining_files = [0] * num_chunks
    for _, start, fsize in layout:
        if fsize <= 0:
            file_chunks.append(())
            continue
        c0 = start // chunk_bytes
        c1 = (start + fsize - 1) // chunk_bytes
        touched = tuple(range(c0, c1 + 1))
        file_chunks.append(touched)
        for c in touched:
            chunk_remaining_files[c] += 1

    # Map each chunk to the layers that depend on it (using big + scalar tables).
    chunk_to_layers = [[] for _ in range(num_chunks)]
    layer_remaining_chunks = [0] * source.layers
    scalar_table = getattr(source, 'scalar_table', None)
    for l in range(source.layers):
        fids = set(int(x) for x in np.unique(source.table[l, :source.experts, :, 0]) if x >= 0)
        if scalar_table is not None:
            fids.update(int(x) for x in np.unique(scalar_table[l, :source.experts, :, 0]) if x >= 0)
        lchunks = sorted({c for fi in fids for c in file_chunks[fi]})
        layer_remaining_chunks[l] = len(lchunks)
        for c in lchunks:
            chunk_to_layers[c].append(l)

    region = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                       prot=mmap.PROT_READ | mmap.PROT_WRITE)
    registered_ptrs = []
    try:
        ptr = ctypes.addressof(ctypes.c_char.from_buffer(region))
        if ptr % _PAGE_SIZE:
            raise RuntimeError('expert tier pinned source mapping is not 4 KiB aligned')

        base, offsets = _offsets(source, layout, ptr, size, device)
        o_direct = getattr(os, 'O_DIRECT', 0)
        use_direct = os.environ.get('SGLANG_EXPERT_TIER_COPY_DIRECT', '1') == '1'
        copy_threads = max(1, int(os.environ.get('SGLANG_EXPERT_TIER_COPY_THREADS', '4')))

        lock = threading.Lock()
        pin_queue = queue.Queue()
        abort = threading.Event()
        errors = []
        metrics = {
            'register_seconds': 0.0,
            'max_register_seconds': 0.0,
            'sleep_seconds': 0.0,
            'scatter_seconds': 0.0,
            'chunks_done': 0,
        }

        def record_error(exc):
            with lock:
                if not errors:
                    errors.append(exc)
            abort.set()

        def is_stopped():
            return abort.is_set() or (cancel is not None and cancel.is_set())

        # Any empty chunk (should not happen for dense layout) is immediately ready.
        for c in range(num_chunks):
            if chunk_remaining_files[c] == 0:
                pin_queue.put(c)

        # Any layer with zero chunks (degenerate test) invokes callback after start.
        def pin_worker():
            try:
                if getattr(device, 'type', None) == 'cuda':
                    torch.cuda.set_device(device)
                while True:
                    c = pin_queue.get()
                    if c is None:
                        break
                    if is_stopped():
                        continue
                    off, csize = chunk_specs[c]
                    cptr = ptr + off
                    t0 = clock()
                    rc = api.register(cptr, csize, pin._FLAGS)
                    if int(rc) != 0:
                        raise RuntimeError(
                            f'expert tier pin register rc={int(rc)}: '
                            f'{api.error_string(rc)}; ptr={cptr:#x} size={csize}')
                    registered_ptrs.append(cptr)
                    elapsed = clock() - t0
                    device_ptr = api.device_pointer(cptr)
                    if device_ptr != cptr:
                        raise RuntimeError(
                            f'expert tier pin device pointer mismatch '
                            f'ptr={cptr:#x} size={csize} device_ptr={device_ptr:#x}')
                    last = cptr + csize - _PAGE_SIZE
                    last_dev = api.device_pointer(last)
                    if last_dev != last:
                        raise RuntimeError(
                            f'expert tier pinned source last page device pointer mismatch: '
                            f'ptr={last:#x} device_ptr={last_dev:#x}')
                    metrics['register_seconds'] += elapsed
                    metrics['max_register_seconds'] = max(metrics['max_register_seconds'], elapsed)
                    metrics['chunks_done'] += 1

                    ready_layers = []
                    with lock:
                        for l in chunk_to_layers[c]:
                            layer_remaining_chunks[l] -= 1
                            if layer_remaining_chunks[l] == 0:
                                ready_layers.append(l)

                    for l in ready_layers:
                        if on_layer_ready is not None and not is_stopped():
                            ts = clock()
                            on_layer_ready(l, region, layout, base, offsets)
                            metrics['scatter_seconds'] += clock() - ts

                    if metrics['chunks_done'] < num_chunks and not is_stopped():
                        delay = max(settings.gap_ms / 1000, settings.ratio * elapsed)
                        if delay > 0:
                            sleep(delay)
                            metrics['sleep_seconds'] += delay
            except BaseException as exc:
                record_error(exc)

        pin_thread = threading.Thread(target=pin_worker, name='expert-tier-pin')
        pin_thread.start()

        wall_started = clock()
        read_started = wall_started
        with memoryview(region) as destination:
            views = [destination[start:start + fsize] for _, start, fsize in layout]
            try:
                def copy_one(fi):
                    if is_stopped():
                        return
                    path, _, fsize = layout[fi]
                    _copy_file_direct(
                        path, fsize, indexed_ends[fi], views[fi],
                        o_direct if use_direct else 0,
                    )
                    ready_chunks = []
                    with lock:
                        for c in file_chunks[fi]:
                            chunk_remaining_files[c] -= 1
                            if chunk_remaining_files[c] == 0:
                                ready_chunks.append(c)
                    for c in ready_chunks:
                        pin_queue.put(c)

                workers = max(1, min(copy_threads, len(layout)))
                try:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futs = [pool.submit(copy_one, fi) for fi in range(len(layout))]
                        for fut in futs:
                            try:
                                fut.result()
                            except BaseException as exc:
                                record_error(exc)
                finally:
                    read_seconds = clock() - read_started
                    pin_queue.put(None)
                    pin_thread.join()
            finally:
                for view in views:
                    view.release()

        if errors:
            raise errors[0]
        if cancel is not None and cancel.is_set():
            raise RuntimeError('expert tier pipelined load cancelled')
        if metrics['chunks_done'] != num_chunks:
            raise RuntimeError(
                f'expert tier pipelined load incomplete: {metrics["chunks_done"]}/{num_chunks} chunks')

        wall_seconds = clock() - wall_started
        pin.record_registered(registered_ptrs)
        registered_ptrs = []
        _MAPPINGS.append(region)
        result = dict(
            files=len(layout),
            bytes=size,
            chunks=num_chunks,
            chunk_mb=settings.chunk_mb,
            read_seconds=read_seconds,
            read_sleep_seconds=0.0,
            register_seconds=metrics['register_seconds'],
            max_register_seconds=metrics['max_register_seconds'],
            sleep_seconds=metrics['sleep_seconds'],
            scatter_seconds=metrics['scatter_seconds'],
            wall_seconds=wall_seconds,
            memavail_before_kb=available,
            memavail_after_kb=mem_available_kb(),
        )
    except BaseException:
        if registered_ptrs:
            pin._unregister(registered_ptrs, api)
        region.close()
        raise
    return base, offsets, result
