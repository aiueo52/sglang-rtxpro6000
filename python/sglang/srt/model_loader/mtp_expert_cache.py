# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Atomic on-disk cache for load-time online-NVFP4-quantized MTP draft experts.

In Qwen4-Exp / Qwen3.5 MTP checkpoints, ``mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}``
are stored in BF16 (~4.69 GiB) and quantized online to NVFP4 (~1.15 GiB across 6 tensors)
serially after target load (~1.15 s).

This module caches those exact 6 pre-``process_weights_after_loading`` tensors atomically
under a staleness-proof SHA-256 key (checkpoint path + shard size/mtime + quant flags +
tensor shapes + TP/EP rank) and supports async O_DIRECT preload overlapped with target load.

Kill switch: ``SGLANG_MTP_EXPERT_CACHE=0`` (only active when ``SGLANG_FAST_FRONT=1``).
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
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from sglang.srt.layers.quantization.nvfp4_dense import _read_file_to_mmap
from sglang.srt.model_loader.boot_fast_utils import load_safetensors_index_cached

logger = logging.getLogger(__name__)

_ST_DTYPES = {
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
}

_FORMAT_VERSION = "mtp_experts_nvfp4_v1"
_EXPERT_PARAM_NAMES = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale",
    "w2_weight_scale",
    "w13_weight_scale_2",
    "w2_weight_scale_2",
)
_CHECKPOINT_EXPERT_KEYS = frozenset(
    (
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "mtp.layers.0.mlp.experts.down_proj",
        "model.mtp.layers.0.mlp.experts.gate_up_proj",
        "model.mtp.layers.0.mlp.experts.down_proj",
    )
)

_PRELOAD_LOCK = threading.Lock()
_PRELOAD_ENTRY: Optional[Dict[str, Any]] = None


def cache_enabled() -> bool:
    return (
        os.environ.get("SGLANG_FAST_FRONT") == "1"
        and os.environ.get("SGLANG_MTP_EXPERT_CACHE", "1") != "0"
    )


def cache_dir() -> str:
    explicit = os.environ.get("SGLANG_MTP_EXPERT_CACHE_DIR", "").strip()
    if explicit:
        return explicit
    dense_dir = os.environ.get("SGLANG_DENSE_NVFP4_CACHE_DIR", "").strip()
    if dense_dir:
        return str(Path(dense_dir).resolve().parent / "mtp_experts")
    sgl_cache = os.environ.get("SGLANG_CACHE_DIR", "").strip()
    if sgl_cache:
        return str(Path(sgl_cache).resolve().parent / "mtp_experts")
    return os.path.expanduser("~/.cache/sglang/mtp_experts")


def _file_sig(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.basename(path)}:{os.path.realpath(path)}:{st.st_size}:{st.st_mtime_ns}"


def _mtp_expert_shards(model_dir: str) -> Tuple[str, ...]:
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.isfile(idx_path):
        return ()
    wm = load_safetensors_index_cached(idx_path).get("weight_map", {})
    shards = sorted(
        {
            os.path.join(model_dir, wm[k])
            for k in _CHECKPOINT_EXPERT_KEYS
            if k in wm
        }
    )
    return tuple(shards)


def find_mtp_experts_module(model: torch.nn.Module) -> Optional[torch.nn.Module]:
    """Locate the single online-NVFP4 FusedMoE module in an MTP draft model."""
    found = None
    for mod in model.modules():
        if all(isinstance(getattr(mod, p, None), torch.nn.Parameter) for p in _EXPERT_PARAM_NAMES):
            qm = getattr(mod, "quant_method", None)
            if qm is not None and type(qm).__name__ == "ModelOptNvFp4OnlineFusedMoEMethod":
                if found is not None:
                    return None  # Only single-layer MTP is handled here.
                found = mod
    return found


def compute_cache_key(
    model_dir: str,
    experts_mod: torch.nn.Module,
    *,
    tp_size: int = 1,
    tp_rank: int = 0,
    ep_size: int = 1,
    ep_rank: int = 0,
) -> Optional[str]:
    shards = _mtp_expert_shards(model_dir)
    if not shards:
        return None
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    shapes = [
        f"{p}:{tuple(getattr(experts_mod, p).shape)}:{getattr(experts_mod, p).dtype}"
        for p in _EXPERT_PARAM_NAMES
    ]
    parts = [
        _FORMAT_VERSION,
        os.path.realpath(model_dir),
        _file_sig(idx_path),
        ";".join(_file_sig(s) for s in shards),
        f"tp={tp_size}:{tp_rank}",
        f"ep={ep_size}:{ep_rank}",
        f"is_gated={int(getattr(experts_mod.moe_runner_config, 'is_gated', True))}",
        ";".join(shapes),
        # Exact online-quantization math parameters applied in loader.py:1604-1610.
        "4over6=1|use_256=0|err=MSE|err_fm=1|no_fm=1",
    ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:32]


def cache_path_for_key(key: str) -> str:
    return os.path.join(cache_dir(), f"mtp_experts.{key}.safetensors")


def _peek_valid_header(
    path: str, expected_key: str, experts_mod: torch.nn.Module
) -> bool:
    if not os.path.isfile(path):
        return False
    try:
        size = os.path.getsize(path)
        if size <= 8:
            return False
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            if hlen <= 0 or 8 + hlen > size:
                return False
            header = json.loads(f.read(hlen))
        meta = header.pop("__metadata__", None) or {}
        if meta.get("format_version") != _FORMAT_VERSION or meta.get("cache_key") != expected_key:
            return False
        base = 8 + hlen
        for p in _EXPERT_PARAM_NAMES:
            info = header.get(p)
            if info is None:
                return False
            param = getattr(experts_mod, p)
            dtype = _ST_DTYPES.get(info.get("dtype"))
            if dtype != param.dtype or tuple(info.get("shape", ())) != tuple(param.shape):
                return False
            s, e = info["data_offsets"]
            if s < 0 or e < s or base + e > size:
                return False
            if (e - s) != param.numel() * param.element_size():
                return False
        return True
    except Exception:
        return False


def _load_mmap_bundle(path: str) -> Tuple[mmap.mmap, Dict[str, torch.Tensor], Dict[str, str], bool, float]:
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
        views: Dict[str, torch.Tensor] = {}
        for name, info in header.items():
            dtype = _ST_DTYPES.get(info["dtype"])
            if dtype is None:
                raise ValueError(f"unsupported dtype {info['dtype']}")
            s, e = info["data_offsets"]
            if s < 0 or e < s or base + e > size:
                raise ValueError(f"out-of-bounds tensor {name}")
            views[name] = (
                torch.frombuffer(mm, dtype=torch.uint8, count=e - s, offset=base + s)
                .view(dtype)
                .reshape(info["shape"])
            )
        return mm, views, meta, direct, time.perf_counter() - t0
    except BaseException:
        mm.close()
        raise


def maybe_start_async_preload(model_dir: str) -> None:
    """Best-effort async O_DIRECT preload of existing mtp_experts cache during target load."""
    if not cache_enabled() or not model_dir or not os.path.isdir(model_dir):
        return
    cdir = cache_dir()
    if not os.path.isdir(cdir):
        return
    real_dir = os.path.realpath(model_dir)
    # Find a matching cache file whose header metadata records this real model_dir.
    matched_path = None
    try:
        for fn in sorted(os.listdir(cdir)):
            if not (fn.startswith("mtp_experts.") and fn.endswith(".safetensors")):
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

    global _PRELOAD_ENTRY
    with _PRELOAD_LOCK:
        if _PRELOAD_ENTRY is not None and _PRELOAD_ENTRY.get("path") == matched_path:
            return
        # Release any stale preload for a different path.
        _release_preload_locked()
        done = threading.Event()
        entry: Dict[str, Any] = {
            "path": matched_path,
            "done": done,
            "result": None,
            "error": None,
        }
        _PRELOAD_ENTRY = entry

    def _worker():
        try:
            res = _load_mmap_bundle(matched_path)
            entry["result"] = res
        except Exception as exc:
            entry["error"] = exc
        finally:
            done.set()

    t = threading.Thread(target=_worker, name="sglang-mtp-expert-preload", daemon=True)
    t.start()


def _release_preload_locked() -> None:
    global _PRELOAD_ENTRY
    if _PRELOAD_ENTRY is not None:
        res = _PRELOAD_ENTRY.get("result")
        if res is not None:
            mm, views = res[0], res[1]
            if isinstance(views, dict):
                views.clear()
            _PRELOAD_ENTRY["result"] = None
            del res, views
            try:
                mm.close()
            except Exception:
                pass
        _PRELOAD_ENTRY = None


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
            mm_old, views_old = res[0], res[1]
            if isinstance(views_old, dict):
                views_old.clear()
            mismatched["result"] = None
            del res, views_old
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


class MtpExpertCacheSession:
    """Manages cache HIT (skipping 4.69 GiB BF16 read + quant) or MISS (atomic save)."""

    def __init__(self, model_dir: str, model: torch.nn.Module):
        self.model_dir = model_dir
        self.experts_mod = find_mtp_experts_module(model) if cache_enabled() else None
        self.key: Optional[str] = None
        self.path: Optional[str] = None
        self.hit: bool = False
        if self.experts_mod is not None and model_dir and os.path.isdir(model_dir):
            from sglang.srt.runtime_context import get_parallel

            par = get_parallel()
            self.key = compute_cache_key(
                model_dir,
                self.experts_mod,
                tp_size=par.tp_size,
                tp_rank=par.tp_rank,
                ep_size=par.moe_ep_size,
                ep_rank=par.moe_ep_rank,
            )
            if self.key is not None:
                self.path = cache_path_for_key(self.key)
                self.hit = _peek_valid_header(self.path, self.key, self.experts_mod)

    @staticmethod
    def checkpoint_expert_keys() -> frozenset[str]:
        return _CHECKPOINT_EXPERT_KEYS

    def apply_hit(self) -> bool:
        """Load the 6 cached NVFP4 tensors into ``self.experts_mod`` on GPU."""
        if not self.hit or self.experts_mod is None or self.path is None or self.key is None:
            return False
        t0 = time.perf_counter()
        preloaded = _take_preloaded(self.path)
        was_preloaded = preloaded is not None
        if preloaded is not None:
            mm, views, meta, direct, t_io = preloaded
            t_io_wait = time.perf_counter() - t0
        else:
            mm, views, meta, direct, t_io = _load_mmap_bundle(self.path)
            t_io_wait = t_io
        try:
            if meta.get("format_version") != _FORMAT_VERSION or meta.get("cache_key") != self.key:
                raise ValueError("mtp expert cache metadata mismatch")
            t_h2d0 = time.perf_counter()
            total_bytes = 0
            for name in _EXPERT_PARAM_NAMES:
                src = views[name]
                param = getattr(self.experts_mod, name)
                if tuple(src.shape) != tuple(param.shape) or src.dtype != param.dtype:
                    raise ValueError(f"mtp expert cache mismatch on {name}")
                param.data.copy_(src, non_blocking=False)
                total_bytes += param.numel() * param.element_size()
            t_h2d = time.perf_counter() - t_h2d0
            logger.info(
                "MTP_EXPERT_CACHE HIT: %d tensors (%.1f MB) in %.3fs "
                "(io_wait=%.3fs, io=%.3fs, h2d=%.3fs, preloaded=%s, direct=%s) <- %s",
                len(_EXPERT_PARAM_NAMES),
                total_bytes / 1e6,
                time.perf_counter() - t0,
                t_io_wait,
                t_io,
                t_h2d,
                was_preloaded,
                direct,
                os.path.basename(self.path),
            )
            return True
        except Exception as exc:
            logger.warning("MTP_EXPERT_CACHE apply failed (%s): %s", self.path, exc)
            return False
        finally:
            src = None
            views.clear()
            preloaded = None
            try:
                mm.close()
            except Exception:
                pass

    def save_miss(self) -> None:
        """Atomically persist the 6 quantized NVFP4 tensors right after load_weights."""
        if self.hit or self.experts_mod is None or self.path is None or self.key is None:
            return
        t0 = time.perf_counter()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = f"{self.path}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            from safetensors.torch import save_file

            tensors = {}
            total_bytes = 0
            for name in _EXPERT_PARAM_NAMES:
                param = getattr(self.experts_mod, name)
                t_cpu = param.detach().to("cpu", copy=True).contiguous()
                tensors[name] = t_cpu
                total_bytes += t_cpu.numel() * t_cpu.element_size()
            meta = {
                "format_version": _FORMAT_VERSION,
                "cache_key": self.key,
                "model_dir": os.path.realpath(self.model_dir),
            }
            save_file(tensors, tmp, metadata=meta)
            with open(tmp, "rb") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
            logger.info(
                "MTP_EXPERT_CACHE MISS -> saved: %d tensors (%.1f MB) in %.3fs -> %s",
                len(tensors),
                total_bytes / 1e6,
                time.perf_counter() - t0,
                os.path.basename(self.path),
            )
        except Exception as exc:
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass
            logger.warning("MTP_EXPERT_CACHE save failed (%s): %s", self.path, exc)
