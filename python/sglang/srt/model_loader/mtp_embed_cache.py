# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Atomic bit-exact on-disk cache for Qwen4-Exp MTP ``fc_embed_table``.

``Qwen4ExpForCausalLMMTP._build_fc_embed_table`` computes
``fc_embedding(pre_fc_norm_embedding(embed_tokens(id)))`` across all 248,320
vocab rows (~1.18 GiB BF16) using exact M=1 ``bf16_gemv_rows`` (~0.40 s per boot).

Because those 3 input tensors are static checkpoint weights, this module caches
the resulting BF16 table atomically under a staleness-proof SHA-256 key and
supports background preload overlapped with target weight loading so warm boots
populate ``fc_embed_table`` via a single ~0.04 s H2D copy, still followed by the
caller's live ``_check_fc_embed_table`` bit-exact verification.

Kill switch: ``SGLANG_MTP_EMBED_TABLE_CACHE=0``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import mmap
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any, Dict, Optional, Tuple

import torch

from sglang.srt.layers.quantization.nvfp4_dense import _read_file_to_mmap
from sglang.srt.model_loader.boot_fast_utils import load_safetensors_index_cached

logger = logging.getLogger(__name__)

_FORMAT_VERSION = "mtp_embed_v1"
_TENSOR_NAME = "fc_embed_table"
_ST_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}
_TORCH_TO_ST = {v: k for k, v in _ST_DTYPES.items()}

_KEY_CANDIDATES = (
    ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight"),
    ("mtp.pre_fc_norm_embedding.weight", "model.mtp.pre_fc_norm_embedding.weight"),
    ("mtp.fc_embedding.weight", "model.mtp.fc_embedding.weight"),
)

_PRELOAD_LOCK = threading.Lock()
_PRELOAD_ENTRY: Optional[Dict[str, Any]] = None


def cache_enabled() -> bool:
    return (
        os.environ.get("SGLANG_FAST_FRONT") == "1"
        and os.environ.get("SGLANG_MTP_EMBED_TABLE_CACHE", "1").strip().lower()
        not in ("0", "false", "off", "no")
    )


def cache_dir() -> str:
    explicit = os.environ.get("SGLANG_MTP_EMBED_TABLE_CACHE_DIR", "").strip()
    if explicit:
        return explicit
    for env_key in (
        "SGLANG_MTP_EXPERT_CACHE_DIR",
        "SGLANG_DENSE_NVFP4_CACHE_DIR",
        "SGLANG_CACHE_DIR",
    ):
        val = os.environ.get(env_key, "").strip()
        if val:
            return str(Path(val).resolve().parent / "mtp_embed")
    return os.path.expanduser("~/.cache/sglang/mtp_embed")


def _file_sig(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.basename(path)}:{os.path.realpath(path)}:{st.st_size}:{st.st_mtime_ns}"


def _source_shards(model_dir: str) -> Optional[Tuple[str, ...]]:
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.isfile(idx_path):
        return None
    wm = load_safetensors_index_cached(idx_path).get("weight_map", {})
    shards = []
    for group in _KEY_CANDIDATES:
        found = None
        for k in group:
            if k in wm:
                found = os.path.join(model_dir, wm[k])
                break
        if found is None or not os.path.isfile(found):
            return None
        shards.append(found)
    return tuple(sorted(set(shards)))


def compute_cache_key(
    model_dir: str,
    *,
    rows: int,
    hidden: int,
    dtype: torch.dtype,
    variance_epsilon: float,
    mtp_fc_gemv: bool,
    batch_gemv: bool,
) -> Optional[str]:
    if not model_dir or not os.path.isdir(model_dir):
        return None
    if dtype not in _TORCH_TO_ST:
        return None
    shards = _source_shards(model_dir)
    if not shards:
        return None
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    parts = [
        _FORMAT_VERSION,
        os.path.realpath(model_dir),
        _file_sig(idx_path),
        ";".join(_file_sig(s) for s in shards),
        f"shape={rows}x{hidden}",
        f"dtype={_TORCH_TO_ST[dtype]}",
        f"eps={float(variance_epsilon)!r}",
        f"gemv={int(mtp_fc_gemv)}",
        f"batch={int(batch_gemv)}",
    ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:32]


def cache_path_for_key(key: str) -> str:
    return os.path.join(cache_dir(), f"mtp_embed.{key}.safetensors")


def _load_mmap_bundle(
    path: str,
) -> Tuple[mmap.mmap, torch.Tensor, Dict[str, str], bool, float]:
    t0 = time.perf_counter()
    # Background-preloaded cache: populate into anon mmap off the critical path so
    # synchronous H2D avoids taking minor/major page faults on unfaulted file mappings.
    mm, size, direct = _read_file_to_mmap(path, allow_zerocopy=False)
    try:
        (hlen,) = struct.unpack("<Q", mm[:8])
        base = 8 + hlen
        if hlen <= 0 or base > size:
            raise ValueError("invalid safetensors header length")
        header = json.loads(bytes(mm[8:base]))
        meta = header.pop("__metadata__", None) or {}
        info = header.get(_TENSOR_NAME)
        if info is None:
            raise ValueError("missing fc_embed_table entry")
        dtype = _ST_DTYPES.get(info.get("dtype"))
        if dtype is None:
            raise ValueError(f"unsupported dtype {info.get('dtype')}")
        s, e = info["data_offsets"]
        if s < 0 or e < s or base + e > size:
            raise ValueError("out-of-bounds tensor range")
        view = (
            torch.frombuffer(mm, dtype=torch.uint8, count=e - s, offset=base + s)
            .view(dtype)
            .reshape(info["shape"])
        )
        return mm, view, meta, direct, time.perf_counter() - t0
    except BaseException:
        mm.close()
        raise


def _release_preload_locked() -> None:
    global _PRELOAD_ENTRY
    if _PRELOAD_ENTRY is not None:
        res = _PRELOAD_ENTRY.get("result")
        if res is not None:
            try:
                res[0].close()
            except Exception:
                pass
        _PRELOAD_ENTRY = None


def maybe_start_async_preload(model_dir: str) -> None:
    """Best-effort async preload of an existing mtp_embed cache during target load."""
    global _PRELOAD_ENTRY
    if not cache_enabled() or not model_dir or not os.path.isdir(model_dir):
        return
    cdir = cache_dir()
    if not os.path.isdir(cdir):
        return
    real_dir = os.path.realpath(model_dir)
    matched_path = None
    try:
        for fn in sorted(os.listdir(cdir)):
            if not (fn.startswith("mtp_embed.") and fn.endswith(".safetensors")):
                continue
            cand = os.path.join(cdir, fn)
            try:
                with open(cand, "rb") as f:
                    (hlen,) = struct.unpack("<Q", f.read(8))
                    if hlen <= 0 or hlen > 1_000_000:
                        continue
                    hdr = json.loads(f.read(hlen))
                meta = hdr.get("__metadata__") or {}
                if (
                    meta.get("format_version") == _FORMAT_VERSION
                    and meta.get("model_dir") == real_dir
                ):
                    matched_path = cand
                    break
            except Exception:
                continue
    except OSError:
        return
    if matched_path is None:
        return

    with _PRELOAD_LOCK:
        if _PRELOAD_ENTRY is not None and _PRELOAD_ENTRY.get("path") == matched_path:
            return
        _release_preload_locked()
        done = threading.Event()
        entry: Dict[str, Any] = {
            "path": matched_path,
            "done": done,
            "result": None,
            "error": None,
        }
        _PRELOAD_ENTRY = entry

    def _worker() -> None:
        try:
            entry["result"] = _load_mmap_bundle(matched_path)
        except Exception as exc:
            entry["error"] = exc
        finally:
            done.set()

    threading.Thread(
        target=_worker, name="sglang-mtp-embed-preload", daemon=True
    ).start()


def _take_preloaded(path: str):
    global _PRELOAD_ENTRY
    mismatched = None
    with _PRELOAD_LOCK:
        if _PRELOAD_ENTRY is None:
            return None
        if _PRELOAD_ENTRY.get("path") != path:
            mismatched = _PRELOAD_ENTRY
            _PRELOAD_ENTRY = None
        else:
            entry = _PRELOAD_ENTRY
            _PRELOAD_ENTRY = None
    if mismatched is not None:
        mismatched["done"].wait(timeout=30.0)
        res = mismatched.get("result")
        if res is not None:
            mm_old = res[0]
            mismatched["result"] = None
            del res
            try:
                mm_old.close()
            except Exception:
                pass
        return None
    entry["done"].wait(timeout=30.0)
    if entry.get("error") is not None or entry.get("result") is None:
        return None
    return entry["result"]


def release_preload() -> None:
    with _PRELOAD_LOCK:
        _release_preload_locked()


def try_load_cached(
    key: str,
    *,
    rows: int,
    hidden: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[Tuple[torch.Tensor, Dict[str, Any]]]:
    """Load cached ``fc_embed_table`` directly into a freshly allocated device tensor."""
    path = cache_path_for_key(key)
    if not os.path.isfile(path):
        return None
    t0 = time.perf_counter()
    preloaded = _take_preloaded(path)
    was_preloaded = preloaded is not None
    mm = None
    try:
        if preloaded is not None:
            mm, cpu_view, meta, direct, t_io = preloaded
            t_io_wait = time.perf_counter() - t0
        else:
            mm, cpu_view, meta, direct, t_io = _load_mmap_bundle(path)
            t_io_wait = t_io
        if (
            meta.get("format_version") != _FORMAT_VERSION
            or meta.get("cache_key") != key
            or tuple(cpu_view.shape) != (rows, hidden)
            or cpu_view.dtype != dtype
        ):
            return None
        t_h2d0 = time.perf_counter()
        table = torch.empty((rows, hidden), dtype=dtype, device=device)
        if device.type == "cuda":
            # Double-buffered 32 MiB pinned staging (reuses PyTorch's pinned cache
            # already warmed by MoE bulk load) to overlap memcpy with PCIe H2D DMA.
            chunk_rows = max(1, (32 << 20) // max(1, hidden * dtype.itemsize))
            slab_rows = min(chunk_rows, rows)
            pin_bufs = [
                torch.empty(
                    (slab_rows, hidden),
                    dtype=dtype,
                    device="cpu",
                    pin_memory=True,
                )
                for _ in range(2)
            ]
            events = [torch.cuda.Event(), torch.cuda.Event()]
            used = [False, False]
            for idx, lo in enumerate(range(0, rows, chunk_rows)):
                hi = min(lo + chunk_rows, rows)
                n_r = hi - lo
                slot = idx & 1
                if used[slot]:
                    events[slot].synchronize()
                pin_bufs[slot][:n_r].copy_(cpu_view[lo:hi])
                table[lo:hi].copy_(pin_bufs[slot][:n_r], non_blocking=True)
                events[slot].record()
                used[slot] = True
            torch.cuda.synchronize(device)
            del pin_bufs
        else:
            table.copy_(cpu_view)
        t_h2d = time.perf_counter() - t_h2d0
        stats = {
            "path": os.path.basename(path),
            "preloaded": was_preloaded,
            "direct": direct,
            "t_io": t_io,
            "t_io_wait": t_io_wait,
            "t_h2d": t_h2d,
            "t_total": time.perf_counter() - t0,
        }
        return table, stats
    except Exception as exc:
        logger.warning(
            "MTP_EMBED_TABLE_CACHE load failed (%s): %s",
            os.path.basename(path),
            exc,
        )
        return None
    finally:
        cpu_view = None
        preloaded = None
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


def save_atomic(
    key: str,
    model_dir: str,
    table: torch.Tensor,
) -> bool:
    """Atomically persist ``fc_embed_table`` to disk via tmp + fsync + os.replace."""
    st_dtype = _TORCH_TO_ST.get(table.dtype)
    if st_dtype is None:
        return False
    cdir = cache_dir()
    os.makedirs(cdir, exist_ok=True)
    path = cache_path_for_key(key)
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    t0 = time.perf_counter()
    try:
        cpu_t = table.detach().to("cpu").contiguous()
        raw_view = memoryview(cpu_t.view(torch.uint8).numpy())
        nbytes = raw_view.nbytes
        header = {
            "__metadata__": {
                "format_version": _FORMAT_VERSION,
                "cache_key": key,
                "model_dir": os.path.realpath(model_dir),
            },
            _TENSOR_NAME: {
                "dtype": st_dtype,
                "shape": list(cpu_t.shape),
                "data_offsets": [0, nbytes],
            },
        }
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        # Pad JSON header to 64-byte alignment so data starts cleanly aligned.
        pad = (64 - (8 + len(hdr_bytes)) % 64) % 64
        if pad:
            hdr_bytes += b" " * pad
        with open(tmp, "wb") as fh:
            fh.write(struct.pack("<Q", len(hdr_bytes)))
            fh.write(hdr_bytes)
            fh.write(raw_view)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        logger.info(
            "MTP_EMBED_TABLE_CACHE MISS -> saved: %s (%.1f MB) in %.3fs -> %s",
            tuple(cpu_t.shape),
            nbytes / 1e6,
            time.perf_counter() - t0,
            os.path.basename(path),
        )
        return True
    except Exception as exc:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        logger.warning("MTP_EMBED_TABLE_CACHE save failed (%s): %s", path, exc)
        return False
