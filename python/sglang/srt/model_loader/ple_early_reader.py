# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Read checkpoint PLE shards into a memfd before the scheduler imports."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import errno
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time


_PAGE = 4096
_MIB = 1 << 20
_SHARD_KEY = re.compile(r"^(.*)\.ngram_embedding\.shard_(\d+)\.weight$")
_ITEMSIZE = {"F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2, "F16": 2, "F32": 4}
_INDEX = "model.safetensors.index.json"


def _round_page(size):
    return (size + _PAGE - 1) // _PAGE * _PAGE


def _error_reason(exc):
    reason = type(exc).__name__
    if isinstance(exc, OSError) and exc.errno is not None:
        reason += " " + errno.errorcode.get(exc.errno, "UNKNOWN")
    return reason


def _model_dir(argv):
    for i, arg in enumerate(argv[1:], 1):
        if arg in ("--model-path", "--model"):
            return argv[i + 1] if i + 1 < len(argv) else None
        if arg.startswith(("--model-path=", "--model=")):
            return arg.split("=", 1)[1]
    return None


def _state_parent(environ):
    def prepare(base):
        parent = Path(base) / "sglang-ple-early"
        parent.mkdir(mode=0o700, exist_ok=True)
        stat = parent.lstat()
        if (
            parent.is_symlink()
            or not parent.is_dir()
            or stat.st_uid != os.getuid()
            or stat.st_mode & 0o077
            or not os.access(parent, os.W_OK | os.X_OK)
        ):
            raise PermissionError
        return parent

    runtime = environ.get("XDG_RUNTIME_DIR")
    if runtime:
        try:
            return prepare(runtime)
        except OSError:
            pass
    return prepare(tempfile.gettempdir())


def start_from_launcher(argv, environ=os.environ) -> bool:
    started = time.time()
    state = reader = None
    try:
        if environ.get("SGLANG_PLE_EARLY_READ") != "1" or "SGLANG_PLE_EARLY_DIR" in environ:
            return False
        model_dir = _model_dir(argv)
        if not model_dir or not (Path(model_dir) / _INDEX).is_file():
            print("[ple-early] not started: missing safetensors index", file=sys.stderr)
            return False

        parent = _state_parent(environ)
        stale_before = time.time() - 3600
        for entry in parent.iterdir():
            if entry.name.startswith("run-") and not entry.is_symlink() and entry.is_dir():
                try:
                    if entry.stat().st_mtime < stale_before:
                        shutil.rmtree(entry, ignore_errors=True)
                except FileNotFoundError:
                    pass
        state = tempfile.mkdtemp(prefix="run-", dir=parent)
        child_env = dict(environ, SGLANG_PLE_EARLY_MODEL_DIR=model_dir)
        with open(Path(state) / "reader.log", "wb") as log:
            reader = subprocess.Popen(
                [
                    sys.executable, "-I", "-B", os.path.abspath(__file__),
                    "--state-dir", state, "--parent-pid", str(os.getpid()),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                close_fds=True,
                env=child_env,
            )
        environ.update(
            SGLANG_PLE_EARLY_DIR=state,
            SGLANG_PLE_EARLY_PID=str(reader.pid),
            SGLANG_PLE_EARLY_T0=str(started),
        )
        print(f"[ple-early] reader started pid={reader.pid}", file=sys.stderr)
        return True
    except Exception as exc:
        if state is not None:
            if reader is None:
                shutil.rmtree(state, ignore_errors=True)
            else:
                try:
                    (Path(state) / "ack").touch()
                except OSError:
                    pass
        try:
            print(f"[ple-early] not started: {type(exc).__name__}", file=sys.stderr)
        except Exception:
            pass
        return False


class _PlanError(ValueError):
    """An error with a fixed, path-free reason."""


def _plan(model_dir):
    raw_idx = (model_dir / _INDEX).read_bytes()
    try:
        import msgspec

        weight_map = msgspec.json.decode(raw_idx)["weight_map"]
    except Exception:
        weight_map = json.loads(raw_idx)["weight_map"]
    prefixes = set()
    by_file = {}
    for key, name in weight_map.items():
        match = _SHARD_KEY.fullmatch(key)
        if match:
            prefix, idx = match.groups()
            prefixes.add(prefix)
            by_file.setdefault(name, []).append((key, int(idx)))
    if not prefixes:
        raise _PlanError("no PLE keys")
    if len(prefixes) != 1:
        raise _PlanError("multiple PLE prefixes")
    prefix = prefixes.pop()
    if "/" in prefix or "\\" in prefix or any(ord(char) < 32 for char in prefix):
        raise _PlanError("invalid PLE prefix")

    shards = {}
    dtype = dim = None
    for name, keys in sorted(by_file.items()):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise _PlanError("invalid shard file")
        path = model_dir / relative
        with path.open("rb", buffering=0) as checkpoint:
            (size,) = struct.unpack("<Q", checkpoint.read(8))
            if not 0 < size < 100_000_000:
                raise _PlanError("invalid safetensors header size")
            header = json.loads(checkpoint.read(size))
        for key, idx in keys:
            entry = header[key]
            kind = entry["dtype"]
            shape = entry["shape"]
            start, end = entry["data_offsets"]
            itemsize = _ITEMSIZE.get(kind)
            if (
                not itemsize
                or len(shape) != 2
                or any(type(value) is not int or value <= 0 for value in shape)
                or type(start) is not int
                or type(end) is not int
                or start < 0
                or end - start != shape[0] * shape[1] * itemsize
            ):
                raise _PlanError("invalid PLE tensor layout")
            rows, width = shape
            if dtype is None:
                dtype, dim = kind, width
            if (kind, width) != (dtype, dim) or idx in shards:
                raise _PlanError("inconsistent PLE shards")
            shards[idx] = (path, 8 + size + start, rows)

    count = len(shards)
    if sorted(shards) != list(range(count)):
        raise _PlanError("missing shard index")
    shard_rows = shards[0][2]
    last_rows = shards[count - 1][2]
    if last_rows > shard_rows or any(shards[i][2] != shard_rows for i in range(count - 1)):
        raise _PlanError("inconsistent shard rows")

    rows = (count - 1) * shard_rows + last_rows
    itemsize = _ITEMSIZE[dtype]
    extent = rows * dim * itemsize
    aligned = sum(offset % _PAGE == 0 for _, offset, _ in shards.values())
    return {
        "prefix": prefix,
        "shards": count,
        "shard_rows": shard_rows,
        "rows": rows,
        "dim": dim,
        "dtype": dtype,
        "itemsize": itemsize,
        "extent_bytes": extent,
        "memfd_bytes": _round_page(extent),
        "files": len(by_file),
        "alignment": {"aligned": aligned, "not_aligned": count - aligned},
    }, shards


class _ShardFile:
    def __init__(self, path, direct):
        self.path = path
        self.direct = direct
        self.first_read = threading.Lock()
        self.probed = False
        try:
            self.fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
        except OSError as exc:
            if not direct or exc.errno != errno.EINVAL:
                raise
            self._open_buffered()

    def _open_buffered(self):
        self.fd = os.open(self.path, os.O_RDONLY)
        self.direct = False

    def read(self, view, start, required):
        if not self.probed:
            with self.first_read:
                if not self.probed:
                    try:
                        count = os.preadv(self.fd, [view], start)
                    except OSError as exc:
                        if not self.direct or exc.errno != errno.EINVAL:
                            raise
                        old_fd = self.fd
                        self._open_buffered()
                        os.close(old_fd)
                        count = os.preadv(self.fd, [view], start)
                    self.probed = True
                    return self._check_read(count, view, start, required)
        count = os.preadv(self.fd, [view], start)
        self._check_read(count, view, start, required)

    def _check_read(self, count, view, start, required):
        if count < required or (
            count < len(view) and start + count != os.fstat(self.fd).st_size
        ):
            raise OSError(errno.EIO, "short shard read")


def _load_memcpy():
    libc = ctypes.CDLL(None)
    fn = libc.memcpy
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    fn.restype = ctypes.c_void_p
    return fn


def _mmap_base_addr(mm):
    ref = ctypes.c_char.from_buffer(mm)
    addr = ctypes.addressof(ref)
    del ref
    return addr


def _read_shards(state, parent_pid, memfd, plan, shards, threads, chunk, direct, use_mmap=True):
    stride = plan["dim"] * plan["itemsize"]
    items = []
    for idx, (path, offset, rows) in shards.items():
        size = rows * stride
        dst = idx * plan["shard_rows"] * stride
        for pos in range(0, size, chunk):
            items.append((path, offset + pos, min(chunk, size - pos), dst + pos))
    items = iter(sorted(items))
    inputs = {}
    stop = threading.Event()
    lock = threading.Lock()
    errors = []

    mm = None
    mm_addr = 0
    memcpy_fn = None
    memfd_bytes = plan["memfd_bytes"]
    if use_mmap:
        try:
            memcpy_fn = _load_memcpy()
            mm = mmap.mmap(memfd, memfd_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            mm_addr = _mmap_base_addr(mm)
        except Exception:
            if mm is not None:
                mm.close()
                mm = None
            memcpy_fn = None
            use_mmap = False

    def worker():
        try:
            with mmap.mmap(-1, chunk + 8192) as bounce:
                b_addr = _mmap_base_addr(bounce) if use_mmap else 0
                b_len = len(bounce)
                with memoryview(bounce) as view:
                    while not stop.is_set():
                        if (state / "ack").exists():
                            raise _PlanError("released before done")
                        if os.getppid() != parent_pid:
                            raise _PlanError("parent exited")
                        with lock:
                            item = next(items, None)
                        if item is None:
                            break
                        path, src, length, dst = item
                        source = inputs[path]
                        a0 = src // _PAGE * _PAGE
                        a1 = _round_page(src + length)
                        lead = src - a0
                        with view[:a1 - a0] as read_view:
                            source.read(read_view, a0, lead + length)
                        if use_mmap:
                            if (
                                dst < 0
                                or dst + length > memfd_bytes
                                or lead < 0
                                or lead + length > b_len
                            ):
                                raise OSError(errno.EIO, "out-of-bounds memfd copy")
                            memcpy_fn(mm_addr + dst, b_addr + lead, length)
                        else:
                            written = 0
                            while written < length:
                                with view[lead + written:lead + length] as payload:
                                    count = os.pwrite(memfd, payload, dst + written)
                                if not count:
                                    raise OSError(errno.EIO, "short memfd write")
                                written += count
                        if not source.direct:
                            os.posix_fadvise(source.fd, a0, a1 - a0, os.POSIX_FADV_DONTNEED)
        except Exception as exc:
            with lock:
                if not errors:
                    errors.append(exc)
                    stop.set()

    try:
        for path in sorted({shard[0] for shard in shards.values()}):
            inputs[path] = _ShardFile(path, direct)
        with ThreadPoolExecutor(max_workers=threads) as pool:
            workers = [pool.submit(worker) for _ in range(threads)]
            for future in workers:
                future.result()
    finally:
        plan["direct"] = direct and all(source.direct for source in inputs.values())
        plan["mmap"] = use_mmap
        if mm is not None:
            mm.close()
        for source in inputs.values():
            os.close(source.fd)
    if errors:
        raise errors[0]


def main():
    started = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if not args.plan_only:
        if args.state_dir is None or args.parent_pid is None:
            parser.error("reader requires --state-dir and --parent-pid")
        try:
            ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)  # PR_SET_PDEATHSIG
        except Exception:
            pass
        try:
            nice_inc = int(os.environ.get("SGLANG_PLE_EARLY_NICE", "10"))
            if nice_inc > 0:
                os.nice(nice_inc)
        except Exception:
            pass
        if os.getppid() != args.parent_pid:
            return 0

    state = args.state_dir
    memfd = None
    hold_s = 120
    status = dict.fromkeys(
        ("prefix", "shards", "shard_rows", "rows", "dim", "dtype", "itemsize",
         "extent_bytes", "memfd_bytes", "files", "threads", "chunk_bytes", "direct", "mmap")
    )
    t_read0 = None
    try:
        try:
            model_dir = Path(os.environ["SGLANG_PLE_EARLY_MODEL_DIR"]).resolve()
            plan, shards = _plan(model_dir)
            if args.plan_only:
                print(json.dumps(plan))
                return 0
            plan.pop("alignment")
            status.update(plan)
            use_mmap = os.environ.get("SGLANG_PLE_EARLY_MMAP", "1") != "0"
            default_threads = "4"
            default_chunk_mb = "16" if use_mmap else "32"
            threads = max(1, min(16, int(os.environ.get("SGLANG_PLE_EARLY_THREADS", default_threads))))
            chunk_mb = max(1, min(256, int(os.environ.get("SGLANG_PLE_EARLY_CHUNK_MB", default_chunk_mb))))
            chunk = int(os.environ.get("SGLANG_PLE_EARLY_CHUNK_BYTES", chunk_mb * _MIB))
            chunk = _round_page(max(1, chunk))
            direct = os.environ.get("SGLANG_PLE_EARLY_DIRECT", "1") != "0"
            hold_s = max(0, float(os.environ.get("SGLANG_PLE_EARLY_HOLD_S", "120")))
            status.update(threads=threads, chunk_bytes=chunk, direct=direct, mmap=use_mmap)
            memfd = os.memfd_create("sglang-ple-early", os.MFD_CLOEXEC)
            os.ftruncate(memfd, plan["memfd_bytes"])
            # Publish validated plan before the 51 GB read so the loader can
            # strip PLE files from the bulk stream and overlap NVMe reads.
            plan_doc = dict(status, ok=True, reason="", pid=os.getpid())
            plan_tmp = state / "plan.tmp"
            with plan_tmp.open("w") as out:
                json.dump(plan_doc, out)
            os.replace(plan_tmp, state / "plan.json")
            t_read0 = time.time()
            _read_shards(state, args.parent_pid, memfd, status, shards, threads, chunk, direct, use_mmap=use_mmap)
            status.update(ok=True, reason="")
        except Exception as exc:
            reason = str(exc) if isinstance(exc, _PlanError) else _error_reason(exc)
            if args.plan_only:
                print(json.dumps({"ok": False, "reason": reason}))
                return 1
            status.update(ok=False, reason=reason)
            if state is not None and not (state / "plan.json").exists():
                try:
                    plan_tmp = state / "plan.tmp"
                    with plan_tmp.open("w") as out:
                        json.dump({"ok": False, "reason": reason, "pid": os.getpid()}, out)
                    os.replace(plan_tmp, state / "plan.json")
                except OSError:
                    pass
        ended = time.time()
        elapsed = max(0, ended - t_read0) if t_read0 is not None else 0
        status.update(
            pid=os.getpid(), fd=memfd, t_start=started, t_read0=t_read0, t_end=ended,
            seconds=elapsed,
            gib_s=status["extent_bytes"] / (1 << 30) / elapsed if status["ok"] and elapsed else 0,
        )
        tmp = state / "status.tmp"
        with tmp.open("w") as out:
            json.dump(status, out)
        os.replace(tmp, state / "status.json")
        deadline = time.monotonic() + max(0, hold_s - (time.time() - ended))
        while (
            not (state / "ack").exists()
            and os.getppid() == args.parent_pid
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)
    except Exception as exc:
        print(f"[ple-early] reader failed: {_error_reason(exc)}", file=sys.stderr)
    finally:
        if memfd is not None:
            os.close(memfd)
        if not args.plan_only:
            shutil.rmtree(state, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
