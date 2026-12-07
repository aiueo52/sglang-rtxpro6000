# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

# Read pinned PLE tables in parallel with the rest of startup.

import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from hashlib import blake2b

import torch

logger = logging.getLogger(__name__)

SHARD_KEY = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")

_jobs = []
_jobs_lock = threading.Lock()
_wait_lock = threading.Lock()
_warned_invalid_mode = False


def mode() -> int:
    global _warned_invalid_mode
    value = os.environ.get("SGLANG_PLE_DEFER_LOAD", "0")
    if value in ("", "0", "1", "2"):
        return int(value or "0")
    with _jobs_lock:
        warn = not _warned_invalid_mode
        _warned_invalid_mode = True
    if warn:
        logger.warning("Invalid SGLANG_PLE_DEFER_LOAD=%r; using 0", value)
    return 0


def split_keys(keys_by_file):
    main, deferred = {}, {}
    for path, keys in keys_by_file.items():
        main_keys, deferred_keys = [], []
        for key in keys:
            (deferred_keys if SHARD_KEY.search(key) else main_keys).append(key)
        main[path], deferred[path] = main_keys, deferred_keys
    return main, deferred


def _copy_rows_threaded(dst, src, pool, copy_threads):
    rows = dst.shape[0]
    chunks = min(copy_threads, rows)
    futures = []
    for chunk in range(chunks):
        start = chunk * rows // chunks
        end = (chunk + 1) * rows // chunks
        futures.append(pool.submit(dst[start:end].copy_, src[start:end]))
    wait(futures)
    for future in futures:
        future.result()


def make_row_copier(ple_modules, num_sync_shards, normalize, copy_threads):
    def copy(weights):
        count = nbytes = 0
        pool_context = (
            ThreadPoolExecutor(max_workers=copy_threads)
            if copy_threads >= 2
            else nullcontext()
        )
        with pool_context as pool:
            for name, tensor in weights:
                name = normalize(name)
                match = SHARD_KEY.search(name)
                if match is None:
                    raise ValueError(f"not a PLE shard key: {name}")
                prefix = name[: name.index(".ngram_embedding.shard_")]
                if prefix not in ple_modules:
                    raise ValueError(f"unknown PLE module: {prefix}")
                emb = ple_modules[prefix].ngram_embedding
                weight = emb._wait_for_host_weight()
                is_ple_q4 = getattr(emb, "_is_ple_q4", False)
                if not is_ple_q4 and tensor.dtype != weight.dtype:
                    raise TypeError(
                        f"{name}: checkpoint dtype {tensor.dtype} differs from "
                        f"table dtype {weight.dtype}"
                    )

                shard_size = (
                    emb.org_vocab_size + num_sync_shards - 1
                ) // num_sync_shards
                shard_start = int(match.group(1)) * shard_size
                shard_end = shard_start + tensor.shape[0]
                tp_start = emb.shard_indices.org_vocab_start_index
                tp_end = emb.shard_indices.org_vocab_end_index
                overlap_start = max(shard_start, tp_start)
                overlap_end = min(shard_end, tp_end)
                if overlap_start < overlap_end:
                    local_start = overlap_start - tp_start
                    src_start = overlap_start - shard_start
                    rows = overlap_end - overlap_start
                    dst = weight.data[local_start : local_start + rows]
                    src = tensor[src_start : src_start + rows]
                    if is_ple_q4:
                        from sglang.srt.models.ple_q4 import pack_ple_fp8_to_q4

                        pack_ple_fp8_to_q4(src, dst_q4=dst)
                    elif pool is None:
                        dst.copy_(src)
                    else:
                        _copy_rows_threaded(dst, src, pool, copy_threads)
                    nbytes += dst.numel() * dst.element_size()
                count += 1
        return count, nbytes

    return copy


def sample_checksum(tables) -> str:
    digest = blake2b(digest_size=8)
    for table in tables:
        rows = table.shape[0]
        count = min(rows, 4096)
        indices = torch.arange(count, device="cpu") * (rows - 1) // max(count - 1, 1)
        sample = table.detach().index_select(0, indices).view(torch.uint8)
        digest.update(str(tuple(table.shape)).encode("ascii"))
        digest.update(sample.numpy().tobytes())
    return digest.hexdigest()


def log_sample_checksum(tables, where):
    logger.info("PLE sample checksum: %s (%s)", sample_checksum(tables), where)


class DeferredPleLoad:
    def __init__(self, copy, tables, files, keys_by_file, read, mode, load_begin):
        self.copy = copy
        self.tables = tables
        self.files = files
        self.keys_by_file = keys_by_file
        self.read = read
        self.mode = mode
        self.load_begin = load_begin
        self.count = self.nbytes = 0
        self.seconds = 0.0
        self.checksum = self.error = None
        self._thread = None
        self._start_lock = threading.Lock()
        with _jobs_lock:
            _jobs.append(self)

    def start(self):
        with self._start_lock:
            if self._thread is not None or self.error is not None:
                return
            thread = threading.Thread(
                target=self._run, name="ple-defer-load", daemon=True
            )
            try:
                thread.start()
            except RuntimeError as error:
                self.error = error
            else:
                self._thread = thread

    def _run(self):
        started_at = time.perf_counter()
        try:
            weights = self.read(self.files, self.keys_by_file)
            try:
                self.count, self.nbytes = self.copy(weights)
            finally:
                close = getattr(weights, "close", None)
                if close is not None:
                    close()
            self.seconds = time.perf_counter() - started_at
            if os.environ.get("SGLANG_PLE_SAMPLE_CHECKSUM") == "1":
                self.checksum = sample_checksum(self.tables())
            logger.info(
                "PLE deferred load: %d keys, %.3f GiB in %.3f s "
                "(mode %d, started %.3f s after load begin)",
                self.count,
                self.nbytes / (1 << 30),
                self.seconds,
                self.mode,
                started_at - self.load_begin,
            )
        except BaseException as error:
            self.error = error


def wait_all(where):
    with _wait_lock:
        with _jobs_lock:
            jobs = _jobs[:]
            _jobs.clear()
        error = None
        for job in jobs:
            started_at = time.perf_counter()
            job.start()
            if job._thread is not None:
                job._thread.join()
            logger.info(
                "PLE deferred load wait: %.3f s at %s",
                time.perf_counter() - started_at,
                where,
            )
            if job.checksum is not None:
                logger.info("PLE sample checksum: %s (%s)", job.checksum, where)
            if error is None:
                error = job.error
        if error is not None:
            raise RuntimeError(f"deferred PLE load failed: {error}") from error
