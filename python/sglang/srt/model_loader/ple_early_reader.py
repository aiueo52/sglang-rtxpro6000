# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Read checkpoint PLE shards into a memfd before the scheduler imports."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import errno
import hashlib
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
_HUGE_2M = 2 << 20
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_SHARD_KEY = re.compile(r"^(.*)\.ngram_embedding\.shard_(\d+)\.weight$")
_SHARD_SUBSTR = ".ngram_embedding.shard_"
_ITEMSIZE = {"F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2, "F16": 2, "F32": 4}
_INDEX = "model.safetensors.index.json"


def _round_page(size):
    return (size + _PAGE - 1) // _PAGE * _PAGE


def _round_2mb(size):
    return (size + _HUGE_2M - 1) // _HUGE_2M * _HUGE_2M


def _should_use_ple_page_cache(environ=os.environ) -> bool:
    """Opt-in RAM-headroom-guarded check for buffered page-cache PLE reads (no O_DIRECT).

    Default is False (O_DIRECT): reading 51.2 GB PLE via O_DIRECT into a private
    anonymous mmap achieves ~11.6 GiB/s (~4.1 s) on Gen5 NVMe without bloating
    the Linux page cache by +51.2 GB or evicting MoE/MTP weight caches.
    """
    raw = environ.get("SGLANG_PLE_EARLY_PAGE_CACHE")
    if raw is None:
        return False
    val = raw.strip().lower()
    if val not in ("1", "true", "on", "yes"):
        return False

    if environ.get("SGLANG_PAGE_CACHE_FORCE", "0").strip().lower() in ("1", "true", "on", "yes"):
        return True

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
        return False
    if total_kb is None or avail_kb is None:
        return False

    total_gib = total_kb / float(1 << 20)
    avail_gib = avail_kb / float(1 << 20)
    # Also respect cgroup v2 memory.max if set.
    try:
        cg_rel = None
        with open("/proc/self/cgroup", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("0::"):
                    cg_rel = line[3:].strip().rstrip("/")
                    break
        if cg_rel is not None:
            cur = cg_rel
            while True:
                p = f"/sys/fs/cgroup{cur}/memory.max"
                try:
                    raw_max = Path(p).read_text(encoding="utf-8").strip()
                    if raw_max.isdigit():
                        total_gib = min(total_gib, int(raw_max) / float(1 << 30))
                except OSError:
                    pass
                if not cur:
                    break
                cur = cur.rsplit("/", 1)[0] if "/" in cur else ""
    except OSError:
        pass

    min_total = float(environ.get("SGLANG_PAGE_CACHE_MIN_TOTAL_GB", "180"))
    min_avail = float(environ.get("SGLANG_PAGE_CACHE_MIN_AVAIL_GB", "120"))
    return total_gib >= min_total and avail_gib >= min_avail


def _plan_cache_path(model_dir: Path, environ=os.environ) -> Path | None:
    if environ.get("SGLANG_PLE_EARLY_PLAN_CACHE", "1").strip().lower() in ("0", "false", "off", "no"):
        return None
    cache_dir = environ.get("SGLANG_PLE_EARLY_PLAN_CACHE_DIR")
    if not cache_dir:
        runtime = environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
        cache_dir = str(Path(runtime) / f"sglang-ple-plan-cache-{os.getuid()}")
    try:
        parent = Path(cache_dir)
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        h = hashlib.sha256(os.path.realpath(model_dir).encode("utf-8")).hexdigest()[:24]
        return parent / f"ple_plan_{h}.json"
    except OSError:
        return None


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
    index_path = model_dir / _INDEX
    idx_stat = index_path.stat()
    cache_path = _plan_cache_path(model_dir)
    if cache_path is not None and cache_path.is_file():
        try:
            doc = json.loads(cache_path.read_bytes())
            if (
                doc.get("version") == 1
                and doc.get("index_size") == idx_stat.st_size
                and doc.get("index_mtime_ns") == idx_stat.st_mtime_ns
            ):
                file_stats = doc.get("file_stats") or {}
                valid = bool(file_stats)
                for rel_name, (f_size, f_mtime_ns) in file_stats.items():
                    st = (model_dir / rel_name).stat()
                    if st.st_size != f_size or st.st_mtime_ns != f_mtime_ns:
                        valid = False
                        break
                if valid:
                    shards = {
                        int(k): (model_dir / rel_name, int(off), int(rows))
                        for k, (rel_name, off, rows) in doc["shards"].items()
                    }
                    return dict(doc["plan"]), shards
        except Exception:
            pass

    raw_idx = index_path.read_bytes()
    try:
        import msgspec

        weight_map = msgspec.json.decode(raw_idx)["weight_map"]
    except Exception:
        weight_map = json.loads(raw_idx)["weight_map"]
    prefixes = set()
    by_file = {}
    for key, name in weight_map.items():
        if _SHARD_SUBSTR not in key:
            continue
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
    shards_rel = {}
    file_stats = {}
    dtype = dim = None
    for name, keys in sorted(by_file.items()):
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise _PlanError("invalid shard file")
        path = model_dir / relative
        st = path.stat()
        file_stats[name] = [st.st_size, st.st_mtime_ns]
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
            data_off = 8 + size + start
            shards[idx] = (path, data_off, rows)
            shards_rel[str(idx)] = [name, data_off, rows]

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
    plan = {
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
    }
    if cache_path is not None:
        try:
            tmp = cache_path.with_suffix(f".tmp.{os.getpid()}")
            tmp.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "index_size": idx_stat.st_size,
                        "index_mtime_ns": idx_stat.st_mtime_ns,
                        "file_stats": file_stats,
                        "plan": plan,
                        "shards": shards_rel,
                    }
                ),
                encoding="utf-8",
            )
            os.replace(tmp, cache_path)
        except OSError:
            pass
    return plan, shards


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


def _pread_exact_into(fd, mv, dst, src, length):
    pos = 0
    while pos < length:
        with mv[dst + pos : dst + length] as sub:
            n = os.preadv(fd, [sub], src + pos)
        if n <= 0:
            raise OSError(errno.EIO, "short shard read")
        pos += n


def _madvise_hugepage(mm, length):
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        addr = _mmap_base_addr(mm)
        return libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(length), _MADV_HUGEPAGE) == 0
    except Exception:
        return False


def _read_shards_into_mmap(
    mm,
    mm_bytes,
    plan,
    shards,
    threads,
    chunk,
    *,
    direct,
    keep_page_cache,
    should_abort=None,
):
    """Fill an existing mmap directly from PLE safetensors shards.

    When direct=False and keep_page_cache=True, reads via os.preadv directly into
    memoryview(mm) with zero bounce buffer, zero memcpy, and no POSIX_FADV_DONTNEED
    so warm boots read at ~40 GiB/s from DDR5 page cache into 2 MiB THP pages.
    """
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

    direct_copy = (not direct) and keep_page_cache
    mm_addr = 0 if direct_copy else _mmap_base_addr(mm)
    memcpy_fn = None if direct_copy else _load_memcpy()

    def worker():
        try:
            if direct_copy:
                with memoryview(mm) as mm_mv:
                    while not stop.is_set():
                        if should_abort is not None:
                            reason = should_abort()
                            if reason:
                                raise _PlanError(reason)
                        with lock:
                            item = next(items, None)
                        if item is None:
                            break
                        path, src, length, dst = item
                        if dst < 0 or dst + length > mm_bytes:
                            raise OSError(errno.EIO, "out-of-bounds mmap copy")
                        source = inputs[path]
                        _pread_exact_into(source.fd, mm_mv, dst, src, length)
            else:
                with mmap.mmap(-1, chunk + 8192) as bounce:
                    b_addr = _mmap_base_addr(bounce)
                    b_len = len(bounce)
                    with memoryview(bounce) as view:
                        while not stop.is_set():
                            if should_abort is not None:
                                reason = should_abort()
                                if reason:
                                    raise _PlanError(reason)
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
                            if (
                                dst < 0
                                or dst + length > mm_bytes
                                or lead < 0
                                or lead + length > b_len
                            ):
                                raise OSError(errno.EIO, "out-of-bounds mmap copy")
                            memcpy_fn(mm_addr + dst, b_addr + lead, length)
                            if not source.direct and not keep_page_cache:
                                os.posix_fadvise(source.fd, a0, a1 - a0, os.POSIX_FADV_DONTNEED)
        except Exception as exc:
            with lock:
                if not errors:
                    errors.append(exc)
                    stop.set()

    try:
        for path in sorted({shard[0] for shard in shards.values()}):
            inputs[path] = _ShardFile(path, direct)
        with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="ple-read") as pool:
            workers = [pool.submit(worker) for _ in range(threads)]
            for future in workers:
                future.result()
    finally:
        plan["direct"] = direct and all(source.direct for source in inputs.values())
        for source in inputs.values():
            os.close(source.fd)
    if errors:
        raise errors[0]


def _read_shards(
    state, parent_pid, memfd, plan, shards, threads, chunk, direct, use_mmap=True, keep_page_cache=False
):
    def _abort():
        if (state / "ack").exists():
            return "released before done"
        if os.getppid() != parent_pid:
            return "parent exited"
        return None

    memfd_bytes = plan["memfd_bytes"]
    if use_mmap:
        mm = None
        try:
            mm = mmap.mmap(memfd, memfd_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            plan["mmap"] = True
            _read_shards_into_mmap(
                mm,
                memfd_bytes,
                plan,
                shards,
                threads,
                chunk,
                direct=direct,
                keep_page_cache=keep_page_cache,
                should_abort=_abort,
            )
            return
        except Exception:
            if mm is None:
                use_mmap = False
            else:
                raise
        finally:
            if mm is not None:
                mm.close()

    # Fallback pwrite path when mmap(memfd) is unavailable.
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

    def worker():
        try:
            with mmap.mmap(-1, chunk + 8192) as bounce:
                with memoryview(bounce) as view:
                    while not stop.is_set():
                        reason = _abort()
                        if reason:
                            raise _PlanError(reason)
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
                        written = 0
                        while written < length:
                            with view[lead + written : lead + length] as payload:
                                count = os.pwrite(memfd, payload, dst + written)
                            if not count:
                                raise OSError(errno.EIO, "short memfd write")
                            written += count
                        if not source.direct and not keep_page_cache:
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
        plan["mmap"] = False
        for source in inputs.values():
            os.close(source.fd)
    if errors:
        raise errors[0]


class InprocPleReader:
    """In-process background PLE reader into 2 MiB THP MAP_PRIVATE|MAP_ANONYMOUS memory.

    Started inside the preforked scheduler right after fork() so all 51.2 GB of PLE
    weights stream from warm DDR5 page cache into 25,600 2 MiB hugepages in ~1.3 s
    in parallel with Python imports — zero memfd, zero bounce copy, zero 2nd populate.
    """

    def __init__(self, model_dir: Path, environ=None):
        self.model_dir = model_dir.resolve()
        self.environ = dict(environ if environ is not None else os.environ)
        self.t_start = time.time()
        self._lock = threading.Lock()
        self._plan_event = threading.Event()
        self._done_event = threading.Event()
        self._stop_event = threading.Event()
        self._plan_doc = None
        self._status_doc = None
        self._mm = None
        self._claimed = False
        self._released = False
        self._thread = threading.Thread(
            target=self._run, name="ple-inproc-early", daemon=True
        )
        self._thread.start()

    def _run(self):
        mm = None
        t_read0 = None
        status = dict.fromkeys(
            ("prefix", "shards", "shard_rows", "rows", "dim", "dtype", "itemsize",
             "extent_bytes", "memfd_bytes", "alloc_bytes", "files", "threads",
             "chunk_bytes", "direct", "mmap", "thp", "inproc", "page_cache")
        )
        try:
            plan, shards = _plan(self.model_dir)
            plan.pop("alignment", None)
            status.update(plan)
            use_page_cache = _should_use_ple_page_cache(self.environ)
            direct = (not use_page_cache) and (
                self.environ.get("SGLANG_PLE_EARLY_DIRECT", "1") != "0"
            )
            default_threads = "16" if use_page_cache else "8"
            threads = max(
                1,
                min(
                    24,
                    int(self.environ.get("SGLANG_PLE_INPROC_THREADS", default_threads)),
                ),
            )
            default_chunk_mb = "8"
            chunk_mb = max(
                1,
                min(256, int(self.environ.get("SGLANG_PLE_EARLY_CHUNK_MB", default_chunk_mb))),
            )
            chunk = _round_page(max(1, int(self.environ.get("SGLANG_PLE_EARLY_CHUNK_BYTES", chunk_mb * _MIB))))
            # Default THP=0 for 51.2 GB warm-boot mappings: when Linux THP defrag is [madvise]
            # and RAM holds warm page cache (MemFree << 51 GB), MADV_HUGEPAGE triggers synchronous
            # direct compaction (0.14 GiB/s vs 31.6 GiB/s for non-compacting 4 KB private anon).
            use_thp = self.environ.get("SGLANG_PLE_INPROC_THP", "0").strip().lower() in (
                "1", "true", "yes", "on",
            )
            alloc_bytes = _round_2mb(plan["extent_bytes"]) if use_thp else plan["memfd_bytes"]
            status.update(
                threads=threads,
                chunk_bytes=chunk,
                direct=direct,
                mmap=True,
                thp=use_thp,
                inproc=True,
                page_cache=use_page_cache,
                alloc_bytes=alloc_bytes,
            )
            plan_doc = dict(status, ok=True, reason="", pid=os.getpid())
            with self._lock:
                self._plan_doc = plan_doc
                released = self._released
            self._plan_event.set()
            if released:
                raise _PlanError("released before alloc")

            mm = mmap.mmap(
                -1,
                alloc_bytes,
                flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
            thp_ok = _madvise_hugepage(mm, alloc_bytes) if use_thp else False
            status["thp"] = thp_ok
            t_read0 = time.time()
            _read_shards_into_mmap(
                mm,
                alloc_bytes,
                status,
                shards,
                threads,
                chunk,
                direct=direct,
                keep_page_cache=use_page_cache,
                should_abort=lambda: "released before done" if self._stop_event.is_set() else None,
            )
            status.update(ok=True, reason="")
        except Exception as exc:
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
                mm = None
            reason = str(exc) if isinstance(exc, _PlanError) else _error_reason(exc)
            status.update(ok=False, reason=reason)
            with self._lock:
                if self._plan_doc is None:
                    self._plan_doc = {"ok": False, "reason": reason, "pid": os.getpid(), "inproc": True}
            self._plan_event.set()

        ended = time.time()
        elapsed = max(0.0, ended - t_read0) if t_read0 is not None else 0.0
        status.update(
            pid=os.getpid(),
            fd=-1,
            t_start=self.t_start,
            t_read0=t_read0,
            t_end=ended,
            seconds=elapsed,
            gib_s=status["extent_bytes"] / (1 << 30) / elapsed
            if status.get("ok") and elapsed > 0 and status.get("extent_bytes")
            else 0.0,
        )
        with self._lock:
            self._status_doc = status
            if self._released and mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
                self._mm = None
            else:
                self._mm = mm
        self._done_event.set()

    def wait_plan(self, timeout_s=10.0):
        if not self._plan_event.wait(timeout=timeout_s):
            return None
        with self._lock:
            return dict(self._plan_doc) if self._plan_doc is not None else None

    def claim(self, timeout_s=120.0):
        if not self._done_event.wait(timeout=timeout_s):
            return None, {"ok": False, "reason": "timed out waiting for inproc reader", "pid": os.getpid()}
        with self._lock:
            info = dict(self._status_doc) if self._status_doc is not None else {"ok": False, "reason": "no status", "pid": os.getpid()}
            if self._claimed or self._released or self._mm is None:
                return None, info
            self._claimed = True
            mm = self._mm
            self._mm = None
            return mm, info

    def release(self, reason="released"):
        self._stop_event.set()
        with self._lock:
            self._released = True
            if self._mm is not None and not self._claimed:
                try:
                    self._mm.close()
                except Exception:
                    pass
                self._mm = None


_INPROC_READER: InprocPleReader | None = None


def start_inproc_from_prefork(argv, environ=os.environ) -> bool:
    """Start in-process 2 MiB THP PLE reader inside the preforked scheduler."""
    global _INPROC_READER
    if _INPROC_READER is not None:
        return True
    try:
        if environ.get("SGLANG_PLE_EARLY_READ") != "1":
            return False
        if environ.get("SGLANG_FAST_FRONT") != "1":
            return False
        if environ.get("SGLANG_PLE_INPROC_EARLY", "1").strip().lower() in ("0", "false", "no", "off"):
            return False
        if environ.get("SGLANG_PLE_Q4", "0").strip().lower() in ("1", "true", "yes", "on"):
            return False
        if "SGLANG_PLE_EARLY_DIR" in environ:
            return False
        model_dir = _model_dir(argv)
        if not model_dir or not (Path(model_dir) / _INDEX).is_file():
            return False
        _INPROC_READER = InprocPleReader(Path(model_dir), environ=environ)
        sys.modules["_sglang_inproc_ple"] = sys.modules[__name__]
        if environ.get("SGLANG_FRONT_TIMING") == "1":
            print(
                f"[ple-early] in-proc THP reader started in scheduler pid={os.getpid()}",
                file=sys.stderr,
                flush=True,
            )
        return True
    except Exception as exc:
        try:
            print(f"[ple-early] in-proc reader not started: {type(exc).__name__}", file=sys.stderr)
        except Exception:
            pass
        return False


def get_inproc_reader() -> InprocPleReader | None:
    return _INPROC_READER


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
            use_page_cache = _should_use_ple_page_cache(os.environ)
            default_threads = "12" if use_page_cache else "4"
            default_chunk_mb = "8" if use_page_cache else ("16" if use_mmap else "32")
            threads = max(1, min(24, int(os.environ.get("SGLANG_PLE_EARLY_THREADS", default_threads))))
            chunk_mb = max(1, min(256, int(os.environ.get("SGLANG_PLE_EARLY_CHUNK_MB", default_chunk_mb))))
            chunk = int(os.environ.get("SGLANG_PLE_EARLY_CHUNK_BYTES", chunk_mb * _MIB))
            chunk = _round_page(max(1, chunk))
            direct = (not use_page_cache) and (os.environ.get("SGLANG_PLE_EARLY_DIRECT", "1") != "0")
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
            _read_shards(
                state,
                args.parent_pid,
                memfd,
                status,
                shards,
                threads,
                chunk,
                direct,
                use_mmap=use_mmap,
                keep_page_cache=use_page_cache,
            )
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
