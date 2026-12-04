# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Single-pass O_DIRECT expert-tier bulk loader (host pinned arena + hot GPU slots)."""

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import random
import struct
import sys
import threading
import time

import numpy as np
import safetensors
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.model_loader.moe_bulk_loader import BulkRefused, _error_kind
from sglang.srt.runtime_context import get_parallel

from . import hostcopy, integration, kernels, pin
from .source import FILES, SourceIndex

logger = logging.getLogger(__name__)
GIB = 1 << 30


@dataclass(slots=True)
class ExpertTierBulkPlan:
    weights_dir: str
    source: SourceIndex
    copy_settings: hostcopy.HostcopySettings
    layers: dict  # layer_id -> FusedMoE
    hot_experts: dict  # layer_id -> list[int]
    keys_by_file: dict  # path -> list[str] (empty for the 192 expert shards)
    gather_variant: str
    gather_chunk: int
    gather_ctas: int
    check: int
    hot_slot_bytes: int


def _read_safetensors_keys(path: str) -> list[str]:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise BulkRefused("short safetensors header")
        n = struct.unpack("<Q", raw)[0]
        file_size = os.fstat(f.fileno()).st_size
        if n > file_size - 8:
            raise BulkRefused("safetensors header exceeds file size")
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return sorted(header.keys())


def _parse_gather_settings():
    variant = os.environ.get("SGLANG_EXPERT_TIER_GATHER", "v1")
    if variant not in ("v1", "v2"):
        raise BulkRefused("SGLANG_EXPERT_TIER_GATHER must be v1 or v2")
    try:
        chunk = int(os.environ.get("SGLANG_EXPERT_TIER_GATHER_CHUNK", "16384"))
        ctas = int(os.environ.get("SGLANG_EXPERT_TIER_GATHER_CTAS", "376"))
    except ValueError:
        raise BulkRefused("invalid expert tier gather settings") from None
    kernels.validate_gather(variant, chunk, ctas)
    return variant, chunk, ctas


def make_expert_tier_bulk_plan(model, model_config, resolved_source, device) -> ExpertTierBulkPlan:
    """Validate and build a single-pass plan for expert-tier pinned source + hot GPU load."""
    if os.environ.get("SGLANG_EXPERT_TIER_BULK", "1") == "0":
        raise BulkRefused("expert tier bulk loader disabled (SGLANG_EXPERT_TIER_BULK=0)")
    if (
        sys.byteorder != "little"
        or not hasattr(os, "O_DIRECT")
        or not hasattr(os, "preadv")
    ):
        raise BulkRefused("O_DIRECT preadv is unavailable")
    if get_parallel().tp_size != 1:
        raise BulkRefused("TP must be one")
    if device.type != "cuda":
        raise BulkRefused("expert tier bulk load requires CUDA device")

    k = integration.configured_k()
    if k <= 0:
        raise BulkRefused("expert tiering is not active")
    try:
        copy_settings = hostcopy.hostcopy_settings()
    except ValueError as exc:
        raise BulkRefused(f"invalid hostcopy settings: {exc}") from None
    if copy_settings is None:
        raise BulkRefused("expert tier bulk load requires SGLANG_EXPERT_TIER_SOURCE=pinned")

    gather_variant, gather_chunk, gather_ctas = _parse_gather_settings()
    check = envs.SGLANG_MOE_BULK_LOAD_CHECK.get()
    if check < 0:
        raise BulkRefused("invalid SGLANG_MOE_BULK_LOAD_CHECK")

    # Collect and validate all 48 expert-tier FusedMoE layers.
    layers = {}
    for _, module in model.named_modules():
        if type(module) is not FusedMoE:
            continue
        if not integration.is_tier_layer(module):
            continue
        layer_id = integration.layer_number(module)
        if layer_id is None or layer_id not in range(48) or layer_id in layers:
            raise BulkRefused("duplicate or out-of-range expert tier layer")
        try:
            integration.validate_layer(module)
        except ValueError as exc:
            raise BulkRefused(str(exc)) from None
        if (
            type(module.quant_method) is not ModelOptNvFp4FusedMoEMethod
            or module.scheme is not None
            or not module.moe_runner_config.is_gated
            or not module.quant_method.load_up_proj_weight_first
            or module.use_flashinfer_trtllm_moe
            or module.num_experts != 512
            or module.num_local_experts != 512
        ):
            raise BulkRefused("unsupported MoE layer geometry for expert tier bulk load")
        lk = integration.layer_k(module)
        expected_shapes = (
            ("w13_weight", (lk, 1280, 1280), torch.uint8),
            ("w2_weight", (lk, 2560, 320), torch.uint8),
            ("w13_weight_scale", (lk, 1280, 160), torch.float8_e4m3fn),
            ("w2_weight_scale", (lk, 2560, 40), torch.float8_e4m3fn),
            ("w13_weight_scale_2", (512, 2), torch.float32),
            ("w2_weight_scale_2", (512,), torch.float32),
            ("w13_input_scale", (512, 2), torch.float32),
            ("w2_input_scale", (512,), torch.float32),
        )
        for pname, pshape, pdtype in expected_shapes:
            p = getattr(module, pname, None)
            if (
                p is None
                or p.device != device
                or tuple(p.shape) != pshape
                or p.dtype != pdtype
                or not p.is_contiguous()
            ):
                raise BulkRefused(f"unexpected parameter {pname} on layer {layer_id}")
        layers[layer_id] = module

    if len(layers) != 48:
        raise BulkRefused(f"expected 48 expert tier layers, found {len(layers)}")

    weights_dir = os.environ.get("SGLANG_EXPERT_TIER_WEIGHTS") or model_config.model_path
    try:
        source = SourceIndex(weights_dir)
    except Exception as exc:
        raise BulkRefused(f"expert tier SourceIndex failed: {exc}") from None

    if len(source.files) != 192:
        raise BulkRefused(f"expected 192 expert shards, found {len(source.files)}")

    expert_realpaths = {os.path.realpath(p) for p in source.files}
    matched_expert_files = 0
    keys_by_file = {}
    wanted = resolved_source.keys_by_file

    for path in resolved_source.weight_files:
        rp = os.path.realpath(path)
        if rp in expert_realpaths:
            matched_expert_files += 1
            keys_by_file[path] = []
            continue
        if FILES.fullmatch(Path(path).name):
            raise BulkRefused(f"unmatched expert shard in checkpoint: {path}")
        if wanted is not None:
            names = list(wanted[path])
        else:
            try:
                names = _read_safetensors_keys(path)
            except BulkRefused:
                raise
            except (OSError, ValueError, struct.error) as exc:
                raise BulkRefused(f"unreadable shard header ({_error_kind(exc)})") from None
        for name in names:
            if ".mlp.experts." in name and "mtp" not in name and "visual" not in name:
                raise BulkRefused(f"non-expert shard contains target expert key: {name}")
        keys_by_file[path] = names

    if matched_expert_files != len(expert_realpaths):
        raise BulkRefused(
            f"checkpoint matched {matched_expert_files}/{len(expert_realpaths)} expert shards"
        )

    hot_experts = {}
    total_hot_slots = 0
    for l in range(48):
        hot = integration.hot_experts(layers[l])
        hot_experts[l] = hot
        total_hot_slots += len(hot)

    return ExpertTierBulkPlan(
        weights_dir=weights_dir,
        source=source,
        copy_settings=copy_settings,
        layers=layers,
        hot_experts=hot_experts,
        keys_by_file=keys_by_file,
        gather_variant=gather_variant,
        gather_chunk=gather_chunk,
        gather_ctas=gather_ctas,
        check=check,
        hot_slot_bytes=total_hot_slots * 2764800,
    )


class ExpertTierBulkLoader:
    """Drop-in BulkLoader replacement for EXPERT_TIER_K > 0 + SOURCE=pinned."""

    def __init__(self, plan: ExpertTierBulkPlan, device: torch.device):
        self.plan = plan
        self.device = device
        self.error = None
        self.cancel = threading.Event()
        self.elapsed = 0.0
        self.copy_result = None

    @contextmanager
    def load(self):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        worker = threading.Thread(
            target=self._run, args=(stream,), name="expert-tier-bulk-load"
        )
        worker.start()
        try:
            yield
        except BaseException:
            self.cancel.set()
            raise
        finally:
            worker.join()
        if self.error is not None:
            raise RuntimeError(f"Expert-tier bulk load failed ({self.error})")

        # Ensure subsequent default-stream work observes all bulk-stream GPU writes.
        torch.cuda.current_stream(self.device).wait_stream(stream)
        for layer in self.plan.layers.values():
            _ = layer.use_padded_loading

        res = self.copy_result or {}
        host_gib = res.get("bytes", 0) / GIB
        hot_gib = self.plan.hot_slot_bytes / GIB
        elapsed = max(self.elapsed, 1e-6)
        logger.info(
            "Expert-tier bulk load: %d files, %.3f GiB host + %.3f GiB hot GPU in %.3f s "
            "(%.3f GiB/s; read=%.3fs reg=%.3fs scatter=%.3fs chunks=%d chunk_mb=%d)",
            res.get("files", 0),
            host_gib,
            hot_gib,
            elapsed,
            host_gib / elapsed,
            res.get("read_seconds", 0.0),
            res.get("register_seconds", 0.0),
            res.get("scatter_seconds", 0.0),
            res.get("chunks", 0),
            res.get("chunk_mb", 0),
        )
        if self.plan.check:
            _check_expert_tier_slices(self.plan)
            torch.cuda.empty_cache()

    def _run(self, stream: torch.cuda.Stream):
        started = time.perf_counter()
        hot_copies_gpu = hot_ncopy_gpu = None
        try:
            torch.cuda.set_device(self.device)
            plan = self.plan
            source = plan.source
            scalar_table = source.scalar_table

            # Preallocate per-layer GPU copy tables on `stream` so pin_worker's
            # kernels.gather() on `stream` always observes initialized data.
            hot_copies_gpu = {}
            hot_ncopy_gpu = {}
            with torch.inference_mode(), torch.cuda.stream(stream):
                for l in range(48):
                    hot = plan.hot_experts[l]
                    k_l = len(hot)
                    pairs = torch.empty((k_l, 2), dtype=torch.int32, device="cpu")
                    pairs[:, 0] = torch.arange(k_l, dtype=torch.int32)
                    pairs[:, 1] = torch.tensor(hot, dtype=torch.int32)
                    hot_copies_gpu[l] = pairs.to(self.device)
                    hot_ncopy_gpu[l] = torch.tensor([k_l], dtype=torch.int32, device=self.device)

            pin_api = pin.CudaApi()

            def on_layer_ready(layer_id, region, layout, base, offsets):
                layer = plan.layers[layer_id]
                file_starts = [start for _, start, _ in layout]
                st = scalar_table[layer_id]  # [512, 6, 2] -> (fi, pos)

                # Extract all 512 experts' 4-byte float32 scalars straight from host memory:
                # SCALAR_KINDS order:
                #   0: down.weight_scale_2, 1: gate.weight_scale_2, 2: up.weight_scale_2
                #   3: down.input_scale,    4: gate.input_scale,    5: up.input_scale
                w2_ws2 = np.empty(512, dtype=np.float32)
                w13_ws2 = np.empty((512, 2), dtype=np.float32)
                w2_is = np.empty(512, dtype=np.float32)
                w13_is = np.empty((512, 2), dtype=np.float32)
                unpack = struct.unpack_from
                for e in range(512):
                    fi0, p0 = int(st[e, 0, 0]), int(st[e, 0, 1])
                    fi1, p1 = int(st[e, 1, 0]), int(st[e, 1, 1])
                    fi2, p2 = int(st[e, 2, 0]), int(st[e, 2, 1])
                    fi3, p3 = int(st[e, 3, 0]), int(st[e, 3, 1])
                    fi5, p5 = int(st[e, 5, 0]), int(st[e, 5, 1])
                    w2_ws2[e] = unpack("<f", region, file_starts[fi0] + p0)[0]
                    w13_ws2[e, 0] = unpack("<f", region, file_starts[fi1] + p1)[0]
                    w13_ws2[e, 1] = unpack("<f", region, file_starts[fi2] + p2)[0]
                    w2_is[e] = unpack("<f", region, file_starts[fi3] + p3)[0]
                    # gate_proj.input_scale < up_proj.input_scale in sorted key order;
                    # both assign the entire [e, :] row so up_proj is the final writer.
                    v_in = unpack("<f", region, file_starts[fi5] + p5)[0]
                    w13_is[e, 0] = v_in
                    w13_is[e, 1] = v_in

                with torch.inference_mode(), torch.cuda.stream(stream):
                    layer.w2_weight_scale_2.data.copy_(torch.from_numpy(w2_ws2))
                    layer.w13_weight_scale_2.data.copy_(torch.from_numpy(w13_ws2))
                    layer.w2_input_scale.data.copy_(torch.from_numpy(w2_is))
                    layer.w13_input_scale.data.copy_(torch.from_numpy(w13_is))

                    # Scatter hot K experts straight from pinned host arena into GPU slots,
                    # writing blockscales already swizzled into w13_weight_scale / w2_weight_scale.
                    slots = (
                        layer.w13_weight,
                        layer.w2_weight,
                        layer.w13_weight_scale,
                        layer.w2_weight_scale,
                    )
                    kernels.gather(
                        base,
                        offsets,
                        layer_id,
                        hot_copies_gpu[layer_id],
                        hot_ncopy_gpu[layer_id],
                        slots,
                        variant=plan.gather_variant,
                        chunk=plan.gather_chunk,
                        ctas=plan.gather_ctas,
                    )
                    layer._expert_tier_preloaded_swizzled = True

            with torch.inference_mode():
                base, offsets, copy_result = hostcopy.load_pipelined(
                    source,
                    plan.copy_settings,
                    pin_api,
                    device=self.device,
                    on_layer_ready=on_layer_ready,
                    cancel=self.cancel,
                )
            stream.synchronize()
            self.copy_result = copy_result
            integration.set_preloaded_hostcopy(
                plan.weights_dir, source, base, offsets, copy_result, pin_api
            )
        except BaseException as error:
            logger.exception("Expert-tier bulk load worker error")
            self.error = f"{_error_kind(error)}: {error}"
        finally:
            del hot_copies_gpu, hot_ncopy_gpu
            self.elapsed = time.perf_counter() - started


def _check_expert_tier_slices(plan: ExpertTierBulkPlan):
    """Bit-exact check of sampled hot experts + scalars against safetensors + swizzle_blockscale."""
    from sglang.srt.layers.quantization.modelopt_quant import swizzle_blockscale

    rng = random.Random(0)
    source = plan.source
    matches = total = 0
    for l in range(48):
        layer = plan.layers[l]
        hot = plan.hot_experts[l]
        sample_slots = rng.sample(range(len(hot)), min(plan.check, len(hot)))
        with ExitStack() as stack:
            opened = {}
            for slot in sample_slots:
                e = hot[slot]
                fi = int(source.table[l, e, 0, 0])
                if fi not in opened:
                    opened[fi] = stack.enter_context(
                        safetensors.safe_open(
                            str(source.files[fi]), framework="pt", device="cpu"
                        )
                    )
                sf = opened[fi]
                prefix = f"model.language_model.layers.{l}.mlp.experts.{e}"
                w_down = sf.get_tensor(f"{prefix}.down_proj.weight").to(layer.w2_weight.device)
                w_gate = sf.get_tensor(f"{prefix}.gate_proj.weight").to(layer.w13_weight.device)
                w_up = sf.get_tensor(f"{prefix}.up_proj.weight").to(layer.w13_weight.device)
                s_down = sf.get_tensor(f"{prefix}.down_proj.weight_scale").to(layer.w2_weight_scale.device)
                s_gate = sf.get_tensor(f"{prefix}.gate_proj.weight_scale").to(layer.w13_weight_scale.device)
                s_up = sf.get_tensor(f"{prefix}.up_proj.weight_scale").to(layer.w13_weight_scale.device)

                exp_w13 = torch.cat([w_up, w_gate], dim=0)
                exp_s13 = swizzle_blockscale(torch.cat([s_up, s_gate], dim=0).unsqueeze(0))[0]
                exp_s2 = swizzle_blockscale(s_down.unsqueeze(0))[0]

                checks = [
                    torch.equal(layer.w2_weight.data[slot], w_down),
                    torch.equal(layer.w13_weight.data[slot], exp_w13),
                    torch.equal(layer.w13_weight_scale.data[slot].view(torch.uint8), exp_s13.view(torch.uint8)),
                    torch.equal(layer.w2_weight_scale.data[slot].view(torch.uint8), exp_s2.view(torch.uint8)),
                    torch.equal(
                        layer.w2_weight_scale_2.data[e].cpu(),
                        sf.get_tensor(f"{prefix}.down_proj.weight_scale_2").reshape(()),
                    ),
                    torch.equal(
                        layer.w13_weight_scale_2.data[e, 0].cpu(),
                        sf.get_tensor(f"{prefix}.gate_proj.weight_scale_2").reshape(()),
                    ),
                    torch.equal(
                        layer.w13_weight_scale_2.data[e, 1].cpu(),
                        sf.get_tensor(f"{prefix}.up_proj.weight_scale_2").reshape(()),
                    ),
                    torch.equal(
                        layer.w2_input_scale.data[e].cpu(),
                        sf.get_tensor(f"{prefix}.down_proj.input_scale").reshape(()),
                    ),
                    torch.equal(
                        layer.w13_input_scale.data[e, 0].cpu(),
                        sf.get_tensor(f"{prefix}.up_proj.input_scale").reshape(()),
                    ),
                ]
                total += len(checks)
                matches += sum(int(ok) for ok in checks)

    logger.info("expert-tier bulk check: %d/%d slices identical", matches, total)
    if matches != total:
        raise RuntimeError(f"Expert-tier bulk check mismatch ({matches}/{total})")
