# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

# SPDX-License-Identifier: Apache-2.0
"""Direct safetensors loading for Qwen4's serialized NVFP4 expert parameters."""

import ctypes
import functools
import hashlib
import json
import logging
import math
import mmap
import os
import queue
import random
import struct
import sys
import threading
import time
from array import array
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass

import safetensors
import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.model_loader.boot_fast_utils import should_use_page_cache_reads
from sglang.srt.model_loader.weight_utils import (
    _DIRECT_READ_ALIGNMENT as ALIGNMENT,
    _safetensors_header_size,
    _safetensors_tensor_ranges,
)
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)
MIB = 1 << 20
GIB = 1 << 30


class BulkRefused(ValueError):
    """An unsupported plan, detected before any tensor data is loaded."""


@dataclass(slots=True)
class Placement:
    offset: int
    nbytes: int
    repeats: int


@dataclass(slots=True)
class Destination:
    param: torch.nn.Parameter
    layer: FusedMoE
    name: str
    # Placement relative to the first expert; every row has the same geometry.
    offset: int
    expert_stride: int
    shape: tuple
    input_scale: bool

    def place(self, shape, dtype, expert_id):
        if dtype != self.param.dtype:
            raise BulkRefused("checkpoint and destination dtypes differ")
        shape = tuple(shape)
        repeats = 1
        if shape != self.shape:
            if self.input_scale and all(dim == 1 for dim in shape):
                repeats = math.prod(self.shape)
            elif self.shape or any(dim != 1 for dim in shape):
                raise BulkRefused("padding, reshape or broadcast is unsupported")
        return Placement(
            self.offset + self.expert_stride * expert_id,
            math.prod(shape) * dtype.itemsize,
            repeats,
        )


def _validate_layer(layer, num_experts, metadata):
    if os.environ.get("SGLANG_EXPERT_TIER_K", "0") != "0":
        raise BulkRefused("expert tiering is active")
    if layer.moe_tp_size != 1 or layer.moe_ep_size != 1 or layer.moe_tp_rank != 0:
        raise BulkRefused("MoE TP and EP must both be one")
    if (
        layer.num_local_experts != num_experts
        or layer.num_experts != num_experts
        or layer._has_fused_shared
        or layer._expert_storage_rank != 0
        or layer._num_local_routed != num_experts
    ):
        raise BulkRefused("expert storage is not identity-mapped")
    if metadata is not None:
        cpu_map = metadata.logical_to_all_physical_map_cpu
        if (
            metadata.num_logical_experts != num_experts
            or cpu_map.shape[1:] != (num_experts, num_experts)
            or not 0 <= layer.layer_id < cpu_map.shape[0]
            or any(
                [physical for physical in row if physical != -1] != [expert_id]
                for expert_id, row in enumerate(cpu_map[layer.layer_id].tolist())
            )
        ):
            raise BulkRefused("expert placement metadata is not identity-mapped")
    method = layer.quant_method
    if (
        type(method) is not ModelOptNvFp4FusedMoEMethod
        or layer.scheme is not None
        or layer.quant_config.get_name() != "modelopt_fp4"
        or not layer.quant_config.is_checkpoint_nvfp4_serialized
    ):
        raise BulkRefused("expert quantization is not serialized ModelOpt NVFP4")
    if layer.use_triton_kernels:
        raise BulkRefused("expert loader may transpose checkpoint tensors")
    if torch.version.hip is not None:
        raise BulkRefused("ROCm expert scale handling is unsupported")


def _destination(layer, param, name, shard_id, device):
    loader = getattr(param, "weight_loader", None)
    if (
        getattr(loader, "__self__", None) is not layer
        or getattr(loader, "__func__", None) is not FusedMoE.weight_loader
    ):
        raise BulkRefused("expert parameter has a different weight loader")
    if (
        param.device != device
        or param.layout != torch.strided
        or not param.is_contiguous()
        or param.is_neg()
        or param.is_conj()
        or getattr(param, "is_transposed", False)
        or getattr(param, "is_gguf_weight", False)
        or getattr(param, "is_gguf_weight_type", False)
        or not param.ndim
        or param.shape[0] != layer.num_local_experts
        or not param.numel()
    ):
        raise BulkRefused("expert destination storage is unsupported")

    leaf = name.rsplit(".", 1)[-1]
    prefix = "w2" if shard_id == "w2" else "w13"
    kind = leaf.removeprefix(prefix + "_")
    dtypes = {
        "weight": torch.uint8,
        "weight_scale": torch.float8_e4m3fn,
        "weight_scale_2": torch.float32,
        "input_scale": torch.float32,
    }
    if leaf != prefix + "_" + kind or dtypes.get(kind) != param.dtype:
        raise BulkRefused("expert parameter kind or dtype is unsupported")

    # Match the shard remap in _weight_loader_impl, followed by the distinct
    # _load_w13, _load_per_tensor_weight_scale and _load_single_value narrows.
    if layer.use_flashinfer_trtllm_moe and shard_id != "w2":
        shard_id = "w3" if shard_id == "w1" else "w1"
    dst = param.data[0]
    gated_w13 = prefix == "w13" and layer.moe_runner_config.is_gated
    if kind in ("weight", "weight_scale"):
        if dst.ndim != 2 or (gated_w13 and dst.shape[0] % 2):
            raise BulkRefused("expert weight or block scale shape is unsupported")
        if gated_w13:
            size = dst.shape[0] // 2
            up_first = layer.quant_method.load_up_proj_weight_first
            second = (shard_id == "w1") if up_first else (shard_id == "w3")
            dst = dst.narrow(0, size if second else 0, size)
    elif kind == "weight_scale_2":
        if dst.shape != ((2,) if gated_w13 else ()):
            raise BulkRefused("expert per-tensor weight scale shape is unsupported")
        if gated_w13:
            dst = dst[0 if shard_id == "w1" else 1]
    else:
        expected = (2 if gated_w13 else 1,) if prefix == "w13" else ()
        if dst.shape != expected:
            raise BulkRefused("expert input scale shape is unsupported")
    if not dst.is_contiguous() or not dst.numel():
        raise BulkRefused("expert slice is not contiguous")
    return Destination(
        param,
        layer,
        name,
        dst.storage_offset() * dst.element_size(),
        param.stride(0) * dst.element_size(),
        tuple(dst.shape),
        kind == "input_scale",
    )


@dataclass(slots=True)
class TensorLoad:
    shard: int
    name: str
    source_offset: int
    destination: Destination
    placement: Placement
    expert_id: int
    shard_id: str
    overwritten: bool = False


@dataclass(slots=True)
class Scatter:
    destination: Destination
    table_offset: int
    rows: int
    max_bytes: int


@dataclass(slots=True)
class Extent:
    shard: int
    offset: int
    nbytes: int
    needed: int
    table: bytes
    scatters: list

    @property
    def transfer_bytes(self):
        return self.nbytes + len(self.table)


@dataclass(slots=True)
class BulkPlan:
    keys_by_file: dict
    files: tuple
    identities: list
    tensors: list
    extents: list
    slot_bytes: int
    num_slots: int
    threads: int
    check: int
    total_bytes: int
    padded_loading_layers: set
    tensor_count: int = 0


def _align_up(nbytes):
    return (nbytes + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def _pread(fd, buffer, offset, size, needed, *, direct=True):
    pos = 0
    while pos < needed:
        with buffer[pos:size] as target:
            count = os.preadv(fd, [target], offset + pos)
        pos += count
        if pos < needed and (not count or (direct and count % ALIGNMENT)):
            raise EOFError("Incomplete direct read" if direct else "Incomplete buffered read")


def _file_identity(fd):
    st = os.fstat(fd)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _unique_header(pairs):
    header = dict(pairs)
    if len(header) != len(pairs):
        raise BulkRefused("duplicate safetensors header key")
    return header


class _HeaderScratch:
    """One page-aligned anonymous buffer reused for every header read of a plan (SGLANG_BULK_HEADER_SCRATCH=1).

    A fresh mmap/munmap per checkpoint file takes the process mmap lock for writing; while the early PLE reader's pin thread
    populates and registers the PLE memfd, each of those calls queued behind it (~1.5 s of the plan with SGLANG_PLE_EARLY_READ=1).
    """

    def __init__(self):
        self.map = None

    def get(self, size):
        if self.map is None or len(self.map) < size:
            if self.map is not None:
                self.map.close()
            self.map = mmap.mmap(-1, max(1 << (size - 1).bit_length(), MIB))
        return self.map

    def close(self):
        if self.map is not None:
            self.map.close()
            self.map = None


def _header_scratch():
    return _HeaderScratch() if os.environ.get("SGLANG_BULK_HEADER_SCRATCH") == "1" else None


def _read_header_scratch(fd, file_size, scratch, *, direct=True):
    first = scratch.get(ALIGNMENT)
    with memoryview(first) as whole, whole[:ALIGNMENT] as buffer:
        _pread(fd, buffer, 0, ALIGNMENT, 8, direct=direct)
        base = 8 + _safetensors_header_size(buffer, file_size)
        if base <= ALIGNMENT:
            return first[8:base], base
    size = _align_up(base)
    aligned = scratch.get(size)
    with memoryview(aligned) as whole, whole[:size] as buffer:
        _pread(fd, buffer, 0, size, base, direct=direct)
    return aligned[8:base], base


def _read_header(path, scratch=None, *, direct=True):
    flags = os.O_RDONLY | (os.O_DIRECT if direct else 0)
    fd = os.open(path, flags)
    try:
        identity = _file_identity(fd)
        file_size = identity[2]
        if scratch is not None:
            raw, base = _read_header_scratch(fd, file_size, scratch, direct=direct)
            header = json.loads(raw, object_pairs_hook=_unique_header)
            header.pop("__metadata__", None)
            if _file_identity(fd) != identity:
                raise BulkRefused("checkpoint changed during planning")
            return identity, header, base
        with mmap.mmap(-1, ALIGNMENT) as first, memoryview(first) as buffer:
            _pread(fd, buffer, 0, ALIGNMENT, 8, direct=direct)
            base = 8 + _safetensors_header_size(buffer, file_size)
            if base <= ALIGNMENT:
                raw = first[8:base]
        if base > ALIGNMENT:
            size = _align_up(base)
            with mmap.mmap(-1, size) as aligned, memoryview(aligned) as buffer:
                _pread(fd, buffer, 0, size, base, direct=direct)
                raw = aligned[8:base]
        header = json.loads(raw, object_pairs_hook=_unique_header)
        header.pop("__metadata__", None)
        if _file_identity(fd) != identity:
            raise BulkRefused("checkpoint changed during planning")
        return identity, header, base
    finally:
        os.close(fd)


def _resolve_overwrites(tensors):
    by_param = defaultdict(list)
    for entry in tensors:
        by_param[id(entry.destination.param)].append(entry)
    for entries in by_param.values():
        # Input scales for gate and up both assign the entire row. Keep the last
        # writer in the original iterator order, even across checkpoint shards.
        live = {}
        writes = set()
        for entry in entries:
            region = entry.placement
            key = (region.offset, entry.shard_id)
            if key in writes:
                raise BulkRefused("duplicate expert projection writes")
            writes.add(key)
            previous = live.get(region.offset)
            if previous is not None:
                if (
                    not entry.destination.input_scale
                    or {entry.shard_id, previous.shard_id} != {"w1", "w3"}
                    or entry.expert_id != previous.expert_id
                    or entry.destination.shape != previous.destination.shape
                ):
                    raise BulkRefused("overlapping expert writes")
                previous.overwritten = True
            live[region.offset] = entry

        end = 0
        for offset, entry in sorted(live.items()):
            size = entry.placement.nbytes * entry.placement.repeats
            if offset < end:
                raise BulkRefused("overlapping expert writes")
            end = offset + size


def _make_extent(shard, start, end, groups):
    size = _align_up(end) - start
    table = array("q")
    scatters = []
    for destination, rows in groups.values():
        scatters.append(
            Scatter(
                destination,
                size + table.itemsize * len(table),
                len(rows),
                max(row[2] for row in rows),
            )
        )
        for row in rows:
            table.extend(row)
    return Extent(shard, start, size, end - start, table.tobytes(), scatters)


def _plan_extents(tensors, block_bytes):
    extents = []
    groups = {}
    shard, start, end = -1, 0, 0
    for entry in sorted(tensors, key=lambda entry: (entry.shard, entry.source_offset)):
        source = entry.source_offset
        placement = entry.placement
        source_end = source + placement.nbytes
        while source < source_end:
            aligned = source // ALIGNMENT * ALIGNMENT
            if (
                entry.shard != shard
                or source >= start + block_bytes
                or aligned > _align_up(end)
            ):
                if shard >= 0:
                    extents.append(_make_extent(shard, start, end, groups))
                shard, start = entry.shard, aligned
                groups = {}
            end = min(source_end, start + block_bytes)
            if not entry.overwritten:
                key = id(entry.destination.param)
                if key not in groups:
                    groups[key] = entry.destination, []
                _, rows = groups[key]
                for repeat in range(placement.repeats):
                    offset = placement.offset + source - entry.source_offset
                    rows.append(
                        (source - start, offset + repeat * placement.nbytes, end - source)
                    )
            source = end
    if shard >= 0:
        extents.append(_make_extent(shard, start, end, groups))
    return extents


_BULK_PLAN_CACHE_MAGIC = b"HBBULK01"
_BULK_PLAN_CACHE_VERSION = "bulk_plan_v1"


def _bulk_plan_cache_dir():
    d = os.environ.get("SGLANG_MOE_BULK_PLAN_CACHE_DIR", "").strip()
    if d:
        return d
    base = os.environ.get("SGLANG_CACHE_DIR", "").strip()
    if base:
        return os.path.join(base, "bulk_plan")
    return ""


def _path_identity(path):
    st = os.stat(path)
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _bulk_plan_cache_key(
    files, identities, wanted, block, plan_block, budget, threads, model, metadata
):
    parts = [
        _BULK_PLAN_CACHE_VERSION,
        f"block={block}",
        f"plan_block={plan_block}",
        f"budget={budget}",
        f"threads={threads}",
        f"model={type(model).__module__}.{type(model).__qualname__}",
        f"num_experts={getattr(model.config, 'num_experts', None)}",
        f"quant={model.quant_config.get_name() if getattr(model, 'quant_config', None) else None}",
        f"tier_k={os.environ.get('SGLANG_EXPERT_TIER_K', '0')}",
        f"meta={metadata is not None}",
    ]
    if files:
        idx_path = os.path.join(os.path.dirname(files[0]), "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            parts.append(f"idx={_path_identity(idx_path)}")
    for p, ident in zip(files, identities):
        w_sig = ""
        if wanted is not None:
            names = wanted[p]
            w_sig = f":{len(names)}:{names[0] if names else ''}:{names[-1] if names else ''}"
        parts.append(f"{p}|{ident}{w_sig}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:32]


def _try_load_bulk_plan_cache(
    cache_path, cache_key, files, identities, model, params, modules, storage_counts, metadata, device, check
):
    if not os.path.isfile(cache_path):
        return None
    t0 = time.perf_counter()
    try:
        with open(cache_path, "rb") as fh:
            magic = fh.read(8)
            if magic != _BULK_PLAN_CACHE_MAGIC:
                return None
            (meta_len,) = struct.unpack("<Q", fh.read(8))
            raw_meta = fh.read(meta_len)
            raw_tables = fh.read()
        try:
            import msgspec

            meta = msgspec.json.decode(raw_meta)
        except Exception:
            meta = json.loads(raw_meta)
        if (
            meta.get("version") != _BULK_PLAN_CACHE_VERSION
            or meta.get("cache_key") != cache_key
            or meta.get("files") != list(files)
            or [tuple(x) for x in meta.get("identities", ())] != identities
        ):
            return None

        # Re-validate every live FusedMoE layer and destination parameter against the model.
        layers = set()
        live_dests = []
        for spec in meta["dest_specs"]:
            mapped, shard_id, exp_off, exp_stride, exp_shape, exp_dtype, exp_in_scale = spec
            owner = modules.get(mapped.rpartition(".")[0])
            param = params.get(mapped)
            if type(owner) is not FusedMoE or param is None:
                return None
            if owner not in layers:
                _validate_layer(owner, model.config.num_experts, metadata)
                layers.add(owner)
            if storage_counts[param.untyped_storage()._cdata] != 1:
                return None
            dest = _destination(owner, param, mapped, shard_id, device)
            if (
                dest.offset != exp_off
                or dest.expert_stride != exp_stride
                or dest.shape != tuple(exp_shape)
                or str(dest.param.dtype) != exp_dtype
                or dest.input_scale != exp_in_scale
            ):
                return None
            live_dests.append(dest)

        extents = []
        raw_len = len(raw_tables)
        for em in meta["extents"]:
            shard, offset, nbytes, needed, t_off, t_len, sc_list = em
            if t_off < 0 or t_off + t_len > raw_len:
                return None
            table = raw_tables[t_off : t_off + t_len]
            scatters = [
                Scatter(live_dests[d_idx], s_off, s_rows, s_max)
                for d_idx, s_off, s_rows, s_max in sc_list
            ]
            extents.append(Extent(shard, offset, nbytes, needed, table, scatters))

        padded_loading_layers = {
            dest.layer
            for dest in live_dests
            if dest.name.endswith(("_weight", "_weight_scale"))
        }
        plan = BulkPlan(
            keys_by_file=meta["keys_by_file"],
            files=files,
            identities=identities,
            tensors=[],
            extents=extents,
            slot_bytes=meta["slot_bytes"],
            num_slots=meta["num_slots"],
            threads=meta["threads"],
            check=check,
            total_bytes=meta["total_bytes"],
            padded_loading_layers=padded_loading_layers,
            tensor_count=meta["tensor_count"],
        )
        logger.info(
            "MoE bulk plan cache HIT: %d tensors, %d extents, %.1f MiB tables in %.3fs <- %s",
            plan.tensor_count,
            len(extents),
            raw_len / MIB,
            time.perf_counter() - t0,
            os.path.basename(cache_path),
        )
        return plan
    except Exception as exc:
        logger.warning("MoE bulk plan cache unreadable (%s), rebuilding: %s", os.path.basename(cache_path), exc)
        return None


def _save_bulk_plan_cache(cache_path, cache_key, plan, destinations):
    t0 = time.perf_counter()
    cache_dir = os.path.dirname(cache_path)
    os.makedirs(cache_dir, exist_ok=True)
    dest_list = list(destinations.values())
    dest_index = {id(dest): idx for idx, dest in enumerate(dest_list)}
    dest_specs = [
        [
            dest.name,
            shard_id,
            dest.offset,
            dest.expert_stride,
            list(dest.shape),
            str(dest.param.dtype),
            dest.input_scale,
        ]
        for (_, shard_id), dest in destinations.items()
    ]
    tables_buf = bytearray()
    extents_meta = []
    for ext in plan.extents:
        t_off = len(tables_buf)
        tables_buf.extend(ext.table)
        sc_list = [
            [dest_index[id(sc.destination)], sc.table_offset, sc.rows, sc.max_bytes]
            for sc in ext.scatters
        ]
        extents_meta.append(
            [ext.shard, ext.offset, ext.nbytes, ext.needed, t_off, len(ext.table), sc_list]
        )
    meta = {
        "version": _BULK_PLAN_CACHE_VERSION,
        "cache_key": cache_key,
        "files": list(plan.files),
        "identities": [list(x) for x in plan.identities],
        "keys_by_file": plan.keys_by_file,
        "dest_specs": dest_specs,
        "extents": extents_meta,
        "slot_bytes": plan.slot_bytes,
        "num_slots": plan.num_slots,
        "threads": plan.threads,
        "total_bytes": plan.total_bytes,
        "tensor_count": plan.tensor_count,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode()
    tmp = f"{cache_path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(_BULK_PLAN_CACHE_MAGIC)
            fh.write(struct.pack("<Q", len(meta_bytes)))
            fh.write(meta_bytes)
            fh.write(tables_buf)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, cache_path)
        logger.info(
            "MoE bulk plan cache MISS -> saved: %d tensors, %d extents (%.1f MiB) in %.3fs -> %s",
            plan.tensor_count,
            len(plan.extents),
            (16 + len(meta_bytes) + len(tables_buf)) / MIB,
            time.perf_counter() - t0,
            os.path.basename(cache_path),
        )
    except Exception as exc:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        logger.warning("MoE bulk plan cache save failed (%s): %s", cache_path, exc)


def make_bulk_plan(model, resolved_source, device):
    use_page_cache = should_use_page_cache_reads("SGLANG_MOE_BULK_PAGE_CACHE")
    if (
        sys.byteorder != "little"
        or (not use_page_cache and not hasattr(os, "O_DIRECT"))
        or not hasattr(os, "preadv")
    ):
        raise BulkRefused("O_DIRECT preadv is unavailable")
    if get_parallel().tp_size != 1:
        raise BulkRefused("TP must be one")

    threads = envs.SGLANG_MOE_BULK_LOAD_THREADS.get()
    block = envs.SGLANG_MOE_BULK_LOAD_BLOCK_MB.get() * MIB
    budget = envs.SGLANG_MOE_BULK_LOAD_BUFFER_MB.get() * MIB
    if use_page_cache:
        # Warm page-cache reads reach ~45 GiB/s with 12 threads + 12 slots
        # (768 MiB budget) while trimming pinned slot allocation time by 25%
        # vs 16 slots and leaving O_DIRECT defaults untouched when disabled.
        if "SGLANG_MOE_BULK_LOAD_THREADS" not in os.environ:
            threads = max(threads, 12)
        if "SGLANG_MOE_BULK_LOAD_BUFFER_MB" not in os.environ:
            budget = min(budget, 768 * MIB)
    check = envs.SGLANG_MOE_BULK_LOAD_CHECK.get()
    if threads < 1 or not 0 < block <= budget <= GIB or check < 0:
        raise BulkRefused("invalid bulk reader settings")

    plan_block = block
    if os.environ.get("SGLANG_MOE_BULK_LOAD_EXACT_SLOT", "1") != "0" and block >= 8 * MIB:
        # Reserve headroom for scatter table + alignment so (slot_bytes + ALIGNMENT - 1)
        # stays <= block and avoids PyTorch's caching pinned allocator rounding up 2x.
        headroom = min(block // 8, MIB)
        plan_block = max(ALIGNMENT, (block - headroom) // ALIGNMENT * ALIGNMENT)

    files = resolved_source.weight_files
    params = dict(model.named_parameters(remove_duplicate=False))
    modules = dict(model.named_modules())
    storage_counts = defaultdict(int)
    for tensor in (*params.values(), *model.buffers()):
        if tensor.layout == torch.strided:
            storage_counts[tensor.untyped_storage()._cdata] += 1
    metadata = get_global_expert_location_metadata()

    cache_path = None
    cache_key = None
    cache_dir = _bulk_plan_cache_dir()
    if (
        check == 0
        and cache_dir
        and os.environ.get("SGLANG_MOE_BULK_PLAN_CACHE", "1") != "0"
    ):
        try:
            stat_identities = [_path_identity(p) for p in files]
            cache_key = _bulk_plan_cache_key(
                files,
                stat_identities,
                resolved_source.keys_by_file,
                block,
                plan_block,
                budget,
                threads,
                model,
                metadata,
            )
            cache_path = os.path.join(cache_dir, f"bulk_plan.{cache_key}.bin")
            cached = _try_load_bulk_plan_cache(
                cache_path,
                cache_key,
                files,
                stat_identities,
                model,
                params,
                modules,
                storage_counts,
                metadata,
                device,
                check,
            )
            if cached is not None:
                return cached
        except OSError:
            cache_path = None

    route = model._bulk_expert_weight_router(params)
    layers = set()
    destinations = {}
    tensors = []
    keys_by_file = {}
    identities = []
    skipped = set()
    scratch = _header_scratch()  # None (the default) keeps a fresh buffer per file
    try:
        for shard, path in enumerate(files):
            try:
                identity, header, base = _read_header(path, scratch, direct=not use_page_cache)
                identities.append(identity)
                ranges = {
                    name: (dtype, shape, start, end)
                    for name, dtype, shape, start, end in _safetensors_tensor_ranges(
                        header, base, identity[2]
                    )
                }
            except BulkRefused:
                raise
            except (
                OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, struct.error
            ) as error:
                raise BulkRefused(
                    f"unusable safetensors header ({_error_kind(error)})"
                ) from None

            wanted = resolved_source.keys_by_file
            # The normal unfiltered and indexed iterators both yield sorted keys.
            names = sorted(ranges) if wanted is None else wanted[path]
            if wanted is not None and (
                names != sorted(names) or set(names) - ranges.keys()
            ):
                raise BulkRefused("invalid indexed checkpoint key order or selection")
            keys_by_file[path] = keep = []
            for name in names:
                match = route(name)
                if match is None:
                    keep.append(name)
                    continue
                mapped, expert_id, shard_id, fused = match
                if fused:
                    raise BulkRefused("fused checkpoint expert tensors are unsupported")
                owner = modules.get(mapped.rpartition(".")[0])
                param = params.get(mapped)
                if type(owner) is not FusedMoE or param is None:
                    raise BulkRefused("checkpoint expert route has an unsupported destination")
                if owner not in layers:
                    _validate_layer(owner, model.config.num_experts, metadata)
                    layers.add(owner)
                key = (mapped, shard_id)
                destination = destinations.get(key)
                if destination is None:
                    if storage_counts[param.untyped_storage()._cdata] != 1:
                        raise BulkRefused("expert parameter storage is shared")
                    destination = _destination(owner, param, mapped, shard_id, device)
                    destinations[key] = destination
                if name in skipped:
                    raise BulkRefused("duplicate checkpoint expert name")
                skipped.add(name)
                dtype, shape, start, _ = ranges[name]
                placement = destination.place(shape, dtype, expert_id)
                tensors.append(
                    TensorLoad(shard, name, start, destination, placement, expert_id, shard_id)
                )
    finally:
        if scratch is not None:
            scratch.close()
    if not tensors:
        raise BulkRefused("no supported expert tensors")
    _resolve_overwrites(tensors)
    extents = _plan_extents(tensors, plan_block)
    slot_bytes = max(extent.transfer_bytes for extent in extents)
    # PyTorch's pinned allocator can round requests up to the next power of two.
    slot_cost = 1 << (slot_bytes + ALIGNMENT - 2).bit_length()
    num_slots = min(len(extents), 2 * threads, budget // slot_cost)
    if num_slots < 1:
        raise BulkRefused("bulk buffers exceed the configured budget")
    padded_loading_layers = {
        destination.layer
        for destination in destinations.values()
        if destination.name.endswith(("_weight", "_weight_scale"))
    }
    plan = BulkPlan(
        keys_by_file=keys_by_file,
        files=files,
        identities=identities,
        tensors=tensors,
        extents=extents,
        slot_bytes=slot_bytes,
        num_slots=num_slots,
        threads=min(threads, num_slots),
        check=check,
        total_bytes=sum(entry.placement.nbytes for entry in tensors),
        padded_loading_layers=padded_loading_layers,
        tensor_count=len(tensors),
    )
    if cache_path is not None and cache_key is not None:
        _save_bulk_plan_cache(cache_path, cache_key, plan, destinations)
    return plan


@triton.jit
def _scatter_bytes(staging, destination, table, tiles_per_row, TILE: tl.constexpr):
    block = tl.program_id(0)
    row = block // tiles_per_row * 3
    src = tl.load(table + row)
    dst = tl.load(table + row + 1)
    nbytes = tl.load(table + row + 2)
    lane = block % tiles_per_row * TILE + tl.arange(0, TILE)
    value = tl.load(staging + src + lane, lane < nbytes, other=0)
    tl.store(destination + dst + lane, value, lane < nbytes)


_SCATTER_KERNEL_CACHE: dict = {}
_CUDA_MEMCPY_H2D = 1


@functools.cache
def _get_cudart_memcpy_async():
    major = (torch.version.cuda or "").split(".")[0]
    if not major:
        return None
    soname = f"libcudart.so.{major if major != '11' else '11.0'}"
    try:
        fn = ctypes.CDLL(soname).cudaMemcpyAsync
    except (OSError, AttributeError):
        return None
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    return fn


def _fast_launch_allowed() -> bool:
    if os.environ.get("SGLANG_MOE_BULK_FAST_LAUNCH", "1") == "0":
        return False
    try:
        rt = triton.knobs.runtime
        for hook in (rt.launch_enter_hook, rt.launch_exit_hook):
            if hook is None:
                continue
            calls = getattr(hook, "calls", None)
            if calls is None or len(calls) > 0:
                return False
    except Exception:
        pass
    return True


def _storage_bytes(param):
    storage = param.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=param.device).set_(
        storage, 0, (storage.nbytes(),), (1,)
    )


class _Slot:
    def __init__(self, size, device):
        raw = torch.empty(
            size + ALIGNMENT - 1,
            dtype=torch.uint8,
            device="cpu",
            pin_memory=device.type == "cuda",
        )
        offset = -raw.data_ptr() % ALIGNMENT
        self.host = raw.narrow(0, offset, size)
        self.host_ptr = self.host.data_ptr()
        self.buffer = (ctypes.c_ubyte * size).from_address(self.host_ptr)
        self.staging = (
            torch.empty(size, dtype=torch.uint8, device=device)
            if device.type == "cuda"
            else self.host
        )
        self.staging_ptr = self.staging.data_ptr()
        self.event = torch.cuda.Event() if device.type == "cuda" else None

    def fill(self, fd, extent, *, direct=True):
        with memoryview(self.buffer).cast("B") as mem:
            _pread(fd, mem, extent.offset, extent.nbytes, extent.needed, direct=direct)
            mem[extent.nbytes : extent.transfer_bytes] = extent.table

    def scatter(
        self,
        extent,
        storage_views,
        *,
        storage_ptrs=None,
        stream_ptr: int = 0,
        device_idx: int = 0,
        fast_launch: bool = False,
        memcpy_async=None,
    ):
        nbytes = extent.transfer_bytes
        if self.event is not None:
            if fast_launch and memcpy_async is not None and stream_ptr:
                rc = memcpy_async(
                    self.staging_ptr,
                    self.host_ptr,
                    nbytes,
                    _CUDA_MEMCPY_H2D,
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"cudaMemcpyAsync failed (rc={rc})")
            else:
                self.staging[:nbytes].copy_(self.host[:nbytes], non_blocking=True)
        for work in extent.scatters:
            offset = work.table_offset
            if self.event is None:
                dst = storage_views[id(work.destination.param)]
                table = self.staging[offset : offset + 24 * work.rows].view(torch.int64)
                for src, out, size in table.view(-1, 3).tolist():
                    dst[out:out + size].copy_(self.staging[src:src + size])
                continue
            tile = min(8192, triton.next_power_of_2(work.max_bytes))
            tiles = triton.cdiv(work.max_bytes, tile)
            spec_key = None
            if fast_launch and stream_ptr and storage_ptrs is not None:
                dst_ptr = storage_ptrs[id(work.destination.param)]
                table_ptr = self.staging_ptr + offset
                spec_key = (
                    device_idx,
                    tile,
                    tiles,
                    (self.staging_ptr & 15) == 0,
                    (dst_ptr & 15) == 0,
                    (table_ptr & 15) == 0,
                )
                cached = _SCATTER_KERNEL_CACHE.get(spec_key)
                if cached is not None:
                    run_fn, cu_fn, packed_meta = cached
                    run_fn(
                        tiles * work.rows,
                        1,
                        1,
                        stream_ptr,
                        cu_fn,
                        packed_meta,
                        None,
                        None,
                        None,
                        self.staging_ptr,
                        dst_ptr,
                        table_ptr,
                        tiles,
                        tile,
                    )
                    continue
            dst = storage_views[id(work.destination.param)]
            table = self.staging[offset : offset + 24 * work.rows].view(torch.int64)
            ck = _scatter_bytes[(tiles * work.rows,)](
                self.staging, dst, table, tiles, tile,
            )
            if spec_key is not None and ck is not None:
                try:
                    meta = getattr(ck, "metadata", None)
                    if (
                        getattr(ck, "function", None) is not None
                        and getattr(ck, "packed_metadata", None) is not None
                        and getattr(meta, "global_scratch_size", 0) == 0
                        and getattr(meta, "profile_scratch_size", 0) == 0
                    ):
                        _SCATTER_KERNEL_CACHE[spec_key] = (
                            ck.run,
                            ck.function,
                            ck.packed_metadata,
                        )
                except Exception:
                    pass
        if self.event is not None:
            self.event.record()


def _error_kind(error):
    if isinstance(error, OSError):
        return f"{type(error).__name__}, errno {error.errno}"
    return type(error).__name__


def log_bulk_refusal(reason):
    logger.info(
        "MoE bulk load: 0 tensors, 0.000 GiB, 0.000 s, 0.000 GiB/s, "
        "reader wait 0.000 s, H2D wait 0.000 s, scatter launches 0, refused: %s",
        reason,
    )


class BulkLoader:
    def __init__(self, plan, device):
        self.plan = plan
        self.device = device
        self.error = None
        self.cancel = threading.Event()
        self.reader_wait = 0.0
        self.h2d_wait = 0.0
        self.slot_alloc_s = 0.0
        self.scatter_s = 0.0
        self.launches = 0
        self.elapsed = 0.0
        self.on_slots_ready = None
        self.direct = not should_use_page_cache_reads("SGLANG_MOE_BULK_PAGE_CACHE")

    @contextmanager
    def load(self):
        stream = None
        if self.device.type == "cuda":
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
        worker = threading.Thread(target=self._run, args=(stream,), name="moe-bulk-load")
        worker.start()
        try:
            yield
        except BaseException:
            self.cancel.set()
            raise
        finally:
            worker.join()
        if self.error is not None:
            raise RuntimeError(f"MoE bulk load failed ({self.error})")
        # Exact shapes make padding a no-op. Preserve the lazy loader property.
        for layer in self.plan.padded_loading_layers:
            _ = layer.use_padded_loading
        elapsed = self.elapsed
        gib = self.plan.total_bytes / GIB
        logger.info(
            "MoE bulk load: %d tensors, %.3f GiB, %.3f s, %.3f GiB/s, "
            "reader wait %.3f s, H2D wait %.3f s, slot alloc %.3f s, scatter %.3f s, "
            "scatter launches %d (threads=%d slots=%d slot=%.1fMiB extents=%d direct=%s)",
            self.plan.tensor_count or len(self.plan.tensors), gib, elapsed, gib / elapsed,
            self.reader_wait, self.h2d_wait, self.slot_alloc_s, self.scatter_s, self.launches,
            self.plan.threads, self.plan.num_slots, self.plan.slot_bytes / MIB,
            len(self.plan.extents), self.direct,
        )
        if self.plan.check:
            _check_slices(self.plan)

    def _run(self, stream):
        # Inference mode and CUDA stream selection are thread-local.
        started = time.perf_counter()
        try:
            cuda_stream = (
                torch.cuda.stream(stream) if stream is not None else nullcontext()
            )
            with torch.inference_mode(), cuda_stream, ExitStack() as stack:
                self._read_and_scatter(stream, stack)
        except BaseException as error:
            self.error = _error_kind(error)
        finally:
            self.elapsed = time.perf_counter() - started

    def _read_and_scatter(self, stream, stack):
        plan = self.plan
        fd_by_shard = {}
        open_flags = os.O_RDONLY | (os.O_DIRECT if self.direct else 0)
        for shard in dict.fromkeys(extent.shard for extent in plan.extents):
            fd = os.open(plan.files[shard], open_flags)
            stack.callback(os.close, fd)
            if _file_identity(fd) != plan.identities[shard]:
                raise RuntimeError("Checkpoint changed after planning")
            if not self.direct and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except OSError:
                    pass
            fd_by_shard[shard] = fd
        t_alloc0 = time.perf_counter()
        try:
            available = deque(
                _Slot(plan.slot_bytes, self.device) for _ in range(plan.num_slots)
            )
            self.slot_alloc_s = time.perf_counter() - t_alloc0
        finally:
            if self.on_slots_ready is not None:
                try:
                    self.on_slots_ready()
                except Exception:
                    pass
        inflight = deque()
        pending = {}
        views = {}
        if plan.tensors:
            for entry in plan.tensors:
                param = entry.destination.param
                if id(param) not in views:
                    views[id(param)] = _storage_bytes(param)
        else:
            for extent in plan.extents:
                for work in extent.scatters:
                    param = work.destination.param
                    if id(param) not in views:
                        views[id(param)] = _storage_bytes(param)
        storage_ptrs = {k: v.data_ptr() for k, v in views.items()}
        fast_launch = self.device.type == "cuda" and _fast_launch_allowed()
        stream_ptr = int(stream.cuda_stream) if stream is not None else 0
        device_idx = (
            (
                int(self.device.index)
                if self.device.index is not None
                else torch.cuda.current_device()
            )
            if self.device.type == "cuda"
            else 0
        )
        memcpy_async = _get_cudart_memcpy_async() if fast_launch else None
        scatter_kw = dict(
            storage_ptrs=storage_ptrs,
            stream_ptr=stream_ptr,
            device_idx=device_idx,
            fast_launch=fast_launch,
            memcpy_async=memcpy_async,
        )
        use_fast_pump = os.environ.get("SGLANG_MOE_BULK_FAST_PUMP", "1") != "0"
        try:
            if use_fast_pump:
                self._pump_fast(fd_by_shard, available, inflight, views, scatter_kw)
            else:
                with ThreadPoolExecutor(max_workers=plan.threads) as readers:
                    self._pump(
                        readers,
                        fd_by_shard,
                        available,
                        inflight,
                        pending,
                        views,
                        scatter_kw,
                    )
        finally:
            if stream is not None:
                start = time.perf_counter()
                stream.synchronize()
                self.h2d_wait += time.perf_counter() - start
        if any(
            _file_identity(fd) != plan.identities[shard]
            for shard, fd in fd_by_shard.items()
        ):
            raise RuntimeError("Checkpoint changed during loading")

    def _pump_fast(self, fds, available, inflight, views, scatter_kw):
        work_q: queue.Queue = queue.Queue()
        done_q: queue.Queue = queue.Queue()
        n_workers = max(1, int(self.plan.threads))

        def _reader_worker():
            while True:
                item = work_q.get()
                if item is None:
                    return
                fd, slot, loaded = item
                if self.cancel.is_set():
                    done_q.put((slot, loaded, None))
                    continue
                try:
                    slot.fill(fd, loaded, direct=self.direct)
                    done_q.put((slot, loaded, None))
                except BaseException as exc:
                    done_q.put((slot, loaded, exc))

        workers = [
            threading.Thread(
                target=_reader_worker,
                name=f"moe-bulk-read-{i}",
                daemon=True,
            )
            for i in range(n_workers)
        ]
        for t in workers:
            t.start()

        try:
            extents = iter(self.plan.extents)
            extent = next(extents, None)
            inflight_readers = 0
            while (extent is not None or inflight_readers > 0) and not self.cancel.is_set():
                while inflight and inflight[0].event.query():
                    available.append(inflight.popleft())
                if extent is not None and not available and inflight_readers == 0:
                    slot = inflight.popleft()
                    start = time.perf_counter()
                    slot.event.synchronize()
                    self.h2d_wait += time.perf_counter() - start
                    available.append(slot)
                while extent is not None and available:
                    slot = available.popleft()
                    work_q.put((fds[extent.shard], slot, extent))
                    inflight_readers += 1
                    extent = next(extents, None)
                if inflight_readers > 0:
                    start = time.perf_counter()
                    ready = [done_q.get()]
                    self.reader_wait += time.perf_counter() - start
                    while True:
                        try:
                            ready.append(done_q.get_nowait())
                        except queue.Empty:
                            break
                    for slot, loaded, err in ready:
                        inflight_readers -= 1
                        if err is not None:
                            self.cancel.set()
                            raise err
                        if self.cancel.is_set():
                            break
                        t_sc = time.perf_counter()
                        slot.scatter(loaded, views, **scatter_kw)
                        self.scatter_s += time.perf_counter() - t_sc
                        self.launches += len(loaded.scatters) if slot.event is not None else 0
                        if slot.event is None:
                            available.append(slot)
                        else:
                            inflight.append(slot)
        finally:
            for _ in workers:
                work_q.put(None)
            for t in workers:
                t.join()

    def _pump(self, readers, fds, available, inflight, pending, views, scatter_kw=None):
        scatter_kw = scatter_kw or {}
        extents = iter(self.plan.extents)
        extent = next(extents, None)
        while (extent is not None or pending) and not self.cancel.is_set():
            while inflight and inflight[0].event.query():
                available.append(inflight.popleft())
            if extent is not None and not available and not pending:
                slot = inflight.popleft()
                start = time.perf_counter()
                slot.event.synchronize()
                self.h2d_wait += time.perf_counter() - start
                available.append(slot)
            while extent is not None and available:
                slot = available.popleft()
                future = readers.submit(
                    slot.fill, fds[extent.shard], extent, direct=self.direct
                )
                pending[future] = slot, extent
                extent = next(extents, None)
            if pending:
                start = time.perf_counter()
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                self.reader_wait += time.perf_counter() - start
                for future in ready:
                    slot, loaded = pending.pop(future)
                    future.result()
                    t_sc = time.perf_counter()
                    slot.scatter(loaded, views, **scatter_kw)
                    self.scatter_s += time.perf_counter() - t_sc
                    self.launches += len(loaded.scatters) if slot.event is not None else 0
                    if slot.event is None:
                        available.append(slot)
                    else:
                        inflight.append(slot)


def _check_slices(plan):
    by_layer = defaultdict(lambda: defaultdict(list))
    for entry in plan.tensors:
        by_layer[entry.destination.layer][entry.expert_id].append(entry)
    rng = random.Random()
    matches = total = 0
    for experts in by_layer.values():
        for expert_id in rng.sample(list(experts), min(plan.check, len(experts))):
            scratch_by_param = {}
            with ExitStack() as files:
                opened = {}
                for entry in experts[expert_id]:
                    target = entry.destination.param
                    key = id(target)
                    if key not in scratch_by_param:
                        row = target.data[expert_id].clone()
                        scratch = torch.nn.Parameter(
                            row.as_strided(target.shape, (0, *row.stride())),
                            requires_grad=False,
                        )
                        scratch.__dict__.update(vars(target))
                        scratch_by_param[key] = scratch, target
                    scratch, _ = scratch_by_param[key]
                    try:
                        if entry.shard not in opened:
                            file = safetensors.safe_open(
                                plan.files[entry.shard], framework="pt", device="cpu"
                            )
                            opened[entry.shard] = files.enter_context(file)
                        source = opened[entry.shard].get_tensor(entry.name)
                    except (OSError, safetensors.SafetensorError) as error:
                        raise RuntimeError(
                            f"MoE bulk check read failed ({_error_kind(error)})"
                        ) from None
                    target.weight_loader(
                        scratch, source, entry.destination.name, entry.shard_id, expert_id
                    )
            for scratch, target in scratch_by_param.values():
                expected = scratch.data[expert_id].reshape(-1).view(torch.uint8)
                actual = target.data[expert_id].reshape(-1).view(torch.uint8)
                total += 1
                matches += int(torch.equal(expected, actual))
    logger.info("bulk check: %d/%d slices identical", matches, total)
    if matches != total:
        raise RuntimeError("MoE bulk check mismatch")
