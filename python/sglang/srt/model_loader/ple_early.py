# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Claim the launcher's early PLE table and hand it to the host allocator."""

import dataclasses
import errno
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
import time

logger = logging.getLogger(__name__)
_lock = threading.Lock()
_claim_started = False
_taken = False
_reg_active = False
_pin_gate = threading.Event()
_register_gate = threading.Event()


def is_registration_pending() -> bool:
    """True while a claimed early PLE table is awaiting or running cudaHostRegister."""
    with _lock:
        return _reg_active


def _mark_reg_done() -> None:
    global _reg_active
    with _lock:
        _reg_active = False
_PAGE = 4096
_DTYPES = {"torch.float8_e4m3fn": "F8_E4M3", "torch.bfloat16": "BF16"}


@dataclasses.dataclass(frozen=True)
class _ExpectedTable:
    dtype: str
    dim: int
    shard_size: int
    num_sync_shards: int
    org_vocab_size: int
    tp_start: int
    tp_end: int
    table_bytes: int


class _Refused(ValueError):
    """A claim refusal with a fixed, path-free reason."""


def _get_inproc_reader():
    mod = sys.modules.get("_sglang_inproc_ple")
    if mod is None:
        return None
    getter = getattr(mod, "get_inproc_reader", None)
    return getter() if getter is not None else None


def enabled():
    if os.environ.get("SGLANG_PLE_EARLY_READ") != "1":
        return False
    if _get_inproc_reader() is not None:
        return True
    state = os.environ.get("SGLANG_PLE_EARLY_DIR")
    return bool(state and os.path.isdir(state))


def pin_late_enabled():
    """Defer memfd populate+cudaHostRegister until after model init, bulk plan & slot alloc."""
    return os.environ.get("SGLANG_PLE_EARLY_PIN_LATE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def reset_pin_gate():
    _pin_gate.clear()


def release_pin_gate():
    _pin_gate.set()


def register_after_target_enabled():
    """Defer PLE memfd cudaHostRegister until target weight load (MoE bulk + direct read) ends."""
    if os.environ.get("SGLANG_FAST_FRONT") != "1" or not pin_late_enabled():
        return False
    return os.environ.get("SGLANG_PLE_EARLY_REGISTER_AFTER_TARGET", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def reset_register_gate():
    _register_gate.clear()


def release_register_gate():
    _register_gate.set()


def wait_register_gate(timeout=60.0):
    return _register_gate.wait(timeout=timeout)


def wait_seconds():
    try:
        value = float(os.environ.get("SGLANG_PLE_EARLY_WAIT_S", "120"))
        return max(0, value) if math.isfinite(value) else 120
    except ValueError:
        return 120


def _ack(state, message):
    try:
        with (state / "ack").open("x") as ack:
            ack.write(message)
    except OSError:
        pass


def _unavailable(reason):
    logger.info("PLE early read not used: %s", reason)
    return None, {"reason": reason}


def _read_json_file(state, filename, pid, deadline):
    process = Path(f"/proc/{pid}/stat")
    while True:
        try:
            with (state / filename).open() as status:
                return json.load(status)
        except FileNotFoundError:
            pass
        try:
            # A reader can be a zombie until the launcher next reaps children.
            proc_state = process.read_bytes().rsplit(b")", 1)[-1].split()[0]
        except FileNotFoundError:
            raise _Refused("reader exited without status") from None
        if proc_state in (b"Z", b"X"):
            raise _Refused("reader exited without status")
        if (state / "ack").exists():
            raise _Refused("reader released")
        if time.monotonic() >= deadline:
            raise _Refused("timed out waiting for reader")
        time.sleep(0.005)


def _read_status(state, pid, deadline):
    return _read_json_file(state, "status.json", pid, deadline)


def _validate_layout(info, expect, pid, *, require_fd=True):
    if not info["ok"]:
        reason = info.get("reason", "")
        if not isinstance(reason, str) or not re.fullmatch(r"[A-Za-z0-9 _-]+", reason):
            reason = "reader reported failure"
        raise _Refused(reason)
    if info["pid"] != pid:
        raise _Refused("invalid reader pid")
    if require_fd and (type(info.get("fd")) is not int or info["fd"] < 0):
        raise _Refused("invalid reader descriptor")
    dtype = _DTYPES.get(str(expect.dtype), expect.dtype)
    if info["dtype"] != dtype:
        raise _Refused("dtype mismatch")
    if info["dim"] != expect.dim:
        raise _Refused("dim mismatch")
    if info["shard_rows"] != expect.shard_size:
        raise _Refused("shard size mismatch")
    if not 0 < info["shards"] <= expect.num_sync_shards:
        raise _Refused("shard count mismatch")
    if not 0 < info["rows"] <= expect.org_vocab_size:
        raise _Refused("row extent mismatch")
    if expect.tp_start != 0 or expect.tp_end != expect.org_vocab_size:
        raise _Refused("tensor parallel PLE table")
    size = info["extent_bytes"]
    if not 0 < size <= expect.table_bytes:
        raise _Refused("table byte extent mismatch")
    if info["memfd_bytes"] != _round_page(size):
        raise _Refused("invalid memfd size")


def _validate(info, expect, pid):
    _validate_layout(info, expect, pid, require_fd=True)


def check_plan(expect, timeout_s=10.0):
    started = time.monotonic()
    try:
        if os.environ.get("SGLANG_PLE_EARLY_READ") != "1":
            raise _Refused("reader unavailable")
        inproc = _get_inproc_reader()
        if inproc is not None:
            info = inproc.wait_plan(timeout_s=timeout_s)
            if info is None:
                raise _Refused("timed out waiting for inproc plan")
            _validate_layout(info, expect, os.getpid(), require_fd=False)
            return info
        state_dir = os.environ.get("SGLANG_PLE_EARLY_DIR")
        if not state_dir:
            raise _Refused("reader unavailable")
        state = Path(state_dir)
        pid = int(os.environ["SGLANG_PLE_EARLY_PID"])
        if pid <= 0:
            raise _Refused("invalid reader pid")
        info = _read_json_file(state, "plan.json", pid, started + timeout_s)
        _validate_layout(info, expect, pid, require_fd=False)
        return info
    except Exception as exc:
        reason = str(exc) if isinstance(exc, _Refused) else type(exc).__name__
        logger.info("PLE early plan check not used: %s", reason)
        return None


def _round_page(size):
    return (size + _PAGE - 1) // _PAGE * _PAGE


def claim_inproc(expect, timeout_s=None):
    global _claim_started, _taken, _reg_active
    inproc = _get_inproc_reader()
    if inproc is None:
        return None, {"reason": "no inproc reader"}
    with _lock:
        if _claim_started:
            return _unavailable("already claimed")
        _claim_started = True

    started = time.monotonic()
    mm = None
    try:
        if os.environ.get("SGLANG_PLE_EARLY_READ") != "1":
            raise _Refused("reader unavailable")
        mm, info = inproc.claim(timeout_s=wait_seconds() if timeout_s is None else timeout_s)
        _validate_layout(info, expect, os.getpid(), require_fd=False)
        if mm is None:
            raise _Refused("inproc mmap unavailable")
        if len(mm) < expect.table_bytes:
            raise _Refused("inproc mmap smaller than table")
        with _lock:
            _taken = True
            _reg_active = True
        wait_s = time.monotonic() - started
        logger.info(
            "PLE early inproc-THP taken: shards=%d bytes=%d read=%.2fs "
            "(%.2f GiB/s threads=%d chunk=%dMiB direct=%s page_cache=%s thp=%s) claim wait %.3fs",
            info["shards"],
            info["extent_bytes"],
            info["seconds"],
            info["gib_s"],
            info["threads"],
            info.get("chunk_bytes", 0) >> 20,
            info["direct"],
            info.get("page_cache", False),
            info.get("thp", False),
            wait_s,
        )
        return mm, info
    except Exception as exc:
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        reason = str(exc) if isinstance(exc, _Refused) else type(exc).__name__
        if isinstance(exc, OSError) and exc.errno is not None:
            reason += " " + errno.errorcode.get(exc.errno, "UNKNOWN")
        inproc.release(reason)
        return _unavailable(reason)


def claim(expect, timeout_s=None):
    global _claim_started, _taken, _reg_active
    with _lock:
        if _claim_started:
            return _unavailable("already claimed")
        _claim_started = True

    started = time.monotonic()
    state = None
    fd = None
    try:
        state_dir = os.environ.get("SGLANG_PLE_EARLY_DIR")
        if os.environ.get("SGLANG_PLE_EARLY_READ") != "1" or not state_dir:
            raise _Refused("reader unavailable")
        state = Path(state_dir)
        pid = int(os.environ["SGLANG_PLE_EARLY_PID"])
        if pid <= 0:
            raise _Refused("invalid reader pid")
        info = _read_status(
            state, pid, started + (wait_seconds() if timeout_s is None else timeout_s)
        )
        _validate(info, expect, pid)
        hook = float(os.environ.get("SGLANG_PLE_EARLY_T0", info["t_start"]))
        timings = (
            info["t_read0"] - hook, info["t_end"] - hook, time.monotonic() - started
        )
        fd = os.open(f"/proc/{pid}/fd/{info['fd']}", os.O_RDWR | os.O_CLOEXEC)
        if os.fstat(fd).st_size != info["memfd_bytes"]:
            raise _Refused("memfd size mismatch")
        table_rounded = _round_page(expect.table_bytes)
        if table_rounded > info["memfd_bytes"]:
            os.ftruncate(fd, table_rounded)

        with _lock:
            if (state / "ack").exists():
                raise _Refused("reader released")
            _ack(state, "claimed")
            _taken = True
            _reg_active = True
        logger.info(
            "PLE early read taken: shards=%d bytes=%d read=%.2fs "
            "(%.2f GiB/s threads=%d chunk=%dMiB direct=%s mmap=%s) reader +%.2fs..+%.2fs after "
            "the launcher hook, claim wait %.3fs",
            info["shards"], info["extent_bytes"], info["seconds"], info["gib_s"],
            info["threads"], info.get("chunk_bytes", 0) >> 20, info["direct"],
            info.get("mmap", False), *timings,
        )
        return fd, info
    except Exception as exc:
        if fd is not None:
            os.close(fd)
        reason = str(exc) if isinstance(exc, _Refused) else type(exc).__name__
        if isinstance(exc, OSError) and exc.errno is not None:
            reason += " " + errno.errorcode.get(exc.errno, "UNKNOWN")
        if state is not None:
            _ack(state, f"released: {reason}")
        return _unavailable(reason)


def release(reason):
    try:
        with _lock:
            if not _taken and enabled():
                inproc = _get_inproc_reader()
                if inproc is not None:
                    inproc.release(reason)
                elif os.environ.get("SGLANG_PLE_EARLY_DIR"):
                    _ack(Path(os.environ["SGLANG_PLE_EARLY_DIR"]), f"released: {reason}")
    except Exception:
        pass


class Request:
    def __init__(self, expect):
        self.expect = expect
        self.info = {}
        self.plan_info = {}
        self.taken = None
        self._event = threading.Event()

    def claim_fd(self):
        fd = None
        try:
            fd, self.info = claim(self.expect)
            return fd
        finally:
            self.taken = fd is not None
            self._event.set()

    def claim_inproc_mmap(self):
        mm = None
        try:
            mm, self.info = claim_inproc(self.expect)
            return mm
        finally:
            self.taken = mm is not None
            self._event.set()

    def wait_plan(self, timeout=10.0):
        if self._event.is_set():
            if self.taken is True:
                self.plan_info = self.info
                return True
            return False
        info = check_plan(self.expect, timeout_s=timeout)
        if info is None:
            return False
        self.plan_info = info
        return True

    def wait(self, timeout):
        return self._event.wait(timeout) and self.taken is True


def wrap_allocate(
    base_allocate, *, shape, dtype, org_vocab_size, num_sync_shards,
    tp_start, tp_end, cuda_device, release_gil,
):
    if not enabled():
        return base_allocate, None
    if num_sync_shards is None or num_sync_shards <= 0:
        reason = "missing PLE shard count"
    elif tp_start != 0 or tp_end != org_vocab_size:
        reason = "tensor parallel PLE table"
    else:
        reason = None
    if reason is not None:
        release(reason)
        _unavailable(reason)
        return base_allocate, None

    request = Request(_ExpectedTable(
        dtype=_DTYPES.get(str(dtype), str(dtype)),
        dim=shape[1],
        shard_size=(org_vocab_size + num_sync_shards - 1) // num_sync_shards,
        num_sync_shards=num_sync_shards,
        org_vocab_size=org_vocab_size,
        tp_start=tp_start,
        tp_end=tp_end,
        table_bytes=math.prod(shape) * dtype.itemsize,
    ))

    def allocate():
        from sglang.srt.mem_cache.pool_host.common import (
            alloc_registered_existing_mmap,
            alloc_registered_memfd,
        )

        if _get_inproc_reader() is not None:
            mm = request.claim_inproc_mmap()
            if mm is None:
                return base_allocate()
            try:
                if release_gil and pin_late_enabled():
                    t_wait0 = time.perf_counter()
                    _pin_gate.wait(timeout=30.0)
                    waited = time.perf_counter() - t_wait0
                    if waited >= 0.01:
                        logger.info(
                            "PLE early inproc pin late: waited %.3fs for model init & bulk plan before register",
                            waited,
                        )
                return alloc_registered_existing_mmap(
                    mm,
                    shape,
                    dtype,
                    cuda_device=cuda_device,
                    release_gil=release_gil,
                    thp=bool(request.info.get("thp", False)),
                )
            finally:
                _mark_reg_done()

        fd = request.claim_fd()
        if fd is None:
            return base_allocate()
        try:
            if release_gil and pin_late_enabled():
                t_wait0 = time.perf_counter()
                _pin_gate.wait(timeout=30.0)
                waited = time.perf_counter() - t_wait0
                if waited >= 0.01:
                    logger.info(
                        "PLE early pin late: waited %.3fs for model init & bulk plan before populate+register",
                        waited,
                    )
            return alloc_registered_memfd(
                fd, shape, dtype, cuda_device=cuda_device, release_gil=release_gil
            )
        finally:
            _mark_reg_done()

    return allocate, request


def filter_bulk_source(bulk_source):
    from sglang.srt.model_loader import ple_defer

    main, early = ple_defer.split_keys(bulk_source.keys_by_file)
    n_keys = sum(map(len, early.values()))
    if not n_keys:
        return bulk_source, 0, 0
    n_files = sum(bool(early[path]) and not main[path] for path in bulk_source.weight_files)
    return dataclasses.replace(
        bulk_source,
        weight_files=tuple(path for path in bulk_source.weight_files if main[path]),
        keys_by_file=main,
    ), n_keys, n_files
