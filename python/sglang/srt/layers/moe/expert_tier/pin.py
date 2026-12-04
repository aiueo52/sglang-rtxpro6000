# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Opt-in CUDA registration of host source views."""
import ctypes
from dataclasses import dataclass
import logging
import math
import os
import threading
import time

import torch


_PAGE_SIZE = 4096
_MIB = 1 << 20
_FLAGS = 1 | 2  # Portable | Mapped
_READ_ONLY = 8
_ATTRIBUTES = {'can_use_host_pointer': 91, 'read_only_register': 113}
_REGISTERED = []
_REGISTERED_LOCK = threading.Lock()
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class PinSettings:
    chunk_mb: int
    gap_ms: float
    ratio: float


def pin_settings(environ=os.environ):
    """Read tuning settings only when mmap registration is enabled."""
    key = 'SGLANG_EXPERT_TIER_PIN'
    enabled = environ.get(key, '0')
    if enabled == '0':
        return None
    if enabled != '1':
        raise ValueError(f'{key} must be 0 or 1')
    return _tuning_settings(environ)


def _tuning_settings(environ):
    def number(suffix, convert, default, valid, requirement):
        name = 'SGLANG_EXPERT_TIER_PIN' + suffix
        try:
            value = convert(environ.get(name, default))
        except ValueError:
            raise ValueError(f'{name} must be {requirement}') from None
        if not valid(value):
            raise ValueError(f'{name} must be {requirement}')
        return value

    def nonnegative(value):
        return math.isfinite(value) and value >= 0

    return PinSettings(
        number('_CHUNK_MB', int, '1024', lambda n: 64 <= n <= 8192, 'an integer in 64..8192'),
        number('_GAP_MS', float, '0', nonnegative, 'a finite nonnegative number'),
        number('_RATIO', float, '1.0', nonnegative, 'a finite nonnegative number'),
    )


def _unregister(chunks, api):
    while chunks:
        ptr = chunks.pop()
        try:
            rc = api.unregister(ptr)
            if int(rc) != 0:
                _LOG.warning('expert tier pin unregister ptr=%#x rc=%d: %s',
                             ptr, int(rc), api.error_string(rc))
        except Exception:
            _LOG.warning('expert tier pin unregister ptr=%#x failed', ptr, exc_info=True)


def unregister_all(api):
    """Unregister saved chunks in reverse order; safe to call more than once."""
    with _REGISTERED_LOCK:
        chunks = list(_REGISTERED)
        _REGISTERED.clear()
    _unregister(chunks, api)


def record_registered(ptrs):
    """Record externally registered chunk pointers for process-exit cleanup."""
    with _REGISTERED_LOCK:
        _REGISTERED.extend(ptrs)


def register_views(views, settings, api, *, read_only=True, sleep=time.sleep, clock=time.perf_counter):
    """Register whole pages and roll back this call's chunks on failure."""
    names = _ATTRIBUTES if read_only else ('can_use_host_pointer',)
    attributes = {name: api.attribute(name) for name in names}
    if any(value != 1 for value in attributes.values()):
        values = ', '.join(f'{name}={value}' for name, value in attributes.items())
        requirement = 'both CUDA attributes' if read_only else 'the CUDA attribute'
        raise RuntimeError(f'expert tier pin requires {requirement} to be 1: {values}')

    flags = _FLAGS | _READ_ONLY if read_only else _FLAGS
    chunk_bytes = settings.chunk_mb * _MIB
    chunks = []
    view_count = 0
    for ptr, nbytes in views:
        if ptr % _PAGE_SIZE:
            raise ValueError(f'expert tier pin ptr={ptr:#x} must be 4 KiB aligned')
        if nbytes < 0:
            raise ValueError('expert tier pin view size must be nonnegative')
        size = (nbytes + _PAGE_SIZE - 1) // _PAGE_SIZE * _PAGE_SIZE
        chunks.extend((ptr + offset, min(chunk_bytes, size - offset))
                      for offset in range(0, size, chunk_bytes))
        view_count += 1

    registered = []
    register_seconds = max_register_seconds = sleep_seconds = 0.0
    try:
        for index, (ptr, size) in enumerate(chunks):
            started = clock()
            rc = api.register(ptr, size, flags)
            if int(rc) != 0:
                raise RuntimeError(f'expert tier pin register rc={int(rc)}: '
                                   f'{api.error_string(rc)}; ptr={ptr:#x} size={size}')
            registered.append(ptr)
            elapsed = clock() - started
            try:
                device_ptr = api.device_pointer(ptr)
            except RuntimeError as exc:
                raise RuntimeError(f'expert tier pin ptr={ptr:#x} size={size}: {exc}') from exc
            if device_ptr != ptr:
                raise RuntimeError(f'expert tier pin device pointer mismatch '
                                   f'rc={int(rc)} ({api.error_string(rc)}); '
                                   f'ptr={ptr:#x} size={size} device_ptr={device_ptr:#x}')
            register_seconds += elapsed
            max_register_seconds = max(max_register_seconds, elapsed)
            if index + 1 < len(chunks):
                delay = max(settings.gap_ms / 1000, settings.ratio * elapsed)
                sleep(delay)
                sleep_seconds += delay
    except BaseException:
        _unregister(registered, api)
        raise

    record_registered(registered)
    return dict(views=view_count, chunks=len(chunks), bytes=sum(size for _, size in chunks),
                register_seconds=register_seconds, max_register_seconds=max_register_seconds,
                sleep_seconds=sleep_seconds, chunk_mb=settings.chunk_mb)


class CudaApi:
    """Lazy adapter for PyTorch's CUDA runtime and the CUDA driver."""
    def __init__(self):
        self._driver = None
        self._cudart_register = None
        self._cudart_register_checked = False

    def _load_cudart_register(self):
        if not self._cudart_register_checked:
            self._cudart_register_checked = True
            major = (torch.version.cuda or '').split('.')[0]
            if major:
                soname = f"libcudart.so.{major if major != '11' else '11.0'}"
                try:
                    fn = ctypes.CDLL(soname).cudaHostRegister
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
                    fn.restype = ctypes.c_int
                    self._cudart_register = fn
                except (OSError, AttributeError):
                    self._cudart_register = None
        return self._cudart_register

    def register(self, ptr, size, flags):
        fn = self._load_cudart_register()
        if fn is not None:
            return fn(ptr, size, flags)
        return torch.cuda.cudart().cudaHostRegister(ptr, size, flags)

    def unregister(self, ptr):
        return torch.cuda.cudart().cudaHostUnregister(ptr)

    def error_string(self, rc):
        cudart = torch.cuda.cudart()
        try:
            err = cudart.cudaError(int(rc))
        except Exception:
            err = rc
        return cudart.cudaGetErrorString(err)

    def _load_driver(self):
        if self._driver is None:
            driver = ctypes.CDLL('libcuda.so.1')
            int_p = ctypes.POINTER(ctypes.c_int)
            char_p_p = ctypes.POINTER(ctypes.c_char_p)
            # CUdeviceptr is an unsigned long long on 64-bit platforms.
            ptr_p = ctypes.POINTER(ctypes.c_ulonglong)
            for name, args in (
                ('cuDeviceGet', (int_p, ctypes.c_int)),
                ('cuDeviceGetAttribute', (int_p, ctypes.c_int, ctypes.c_int)),
                ('cuMemHostGetDevicePointer_v2', (ptr_p, ctypes.c_void_p, ctypes.c_uint)),
                ('cuGetErrorString', (ctypes.c_int, char_p_p)),
            ):
                function = getattr(driver, name)
                function.argtypes = args
                function.restype = ctypes.c_int
            self._driver = driver
        return self._driver

    def _check_driver(self, rc, function):
        if rc != 0:
            message = ctypes.c_char_p()
            self._driver.cuGetErrorString(rc, ctypes.byref(message))
            description = message.value.decode(errors='replace') if message.value else 'unknown CUDA error'
            raise RuntimeError(f'{function} rc={rc}: {description}')

    def attribute(self, name):
        attribute = _ATTRIBUTES[name]
        ordinal = torch.cuda.current_device()
        driver = self._load_driver()
        device = ctypes.c_int()
        self._check_driver(driver.cuDeviceGet(ctypes.byref(device), ordinal), 'cuDeviceGet')
        value = ctypes.c_int()
        rc = driver.cuDeviceGetAttribute(ctypes.byref(value), attribute, device)
        self._check_driver(rc, 'cuDeviceGetAttribute')
        return value.value

    def device_pointer(self, ptr):
        # The runtime call ensures a context exists even if called independently.
        torch.cuda.cudart()
        driver = self._load_driver()
        device_ptr = ctypes.c_ulonglong()
        rc = driver.cuMemHostGetDevicePointer_v2(ctypes.byref(device_ptr), ptr, 0)
        self._check_driver(rc, 'cuMemHostGetDevicePointer_v2')
        return device_ptr.value
