# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Optional, target-only NVFP4 copy of the processed GDN input projections."""
import atexit
import hashlib
import json
import logging
from ctypes import c_ubyte
from functools import partial

import torch

LOG = logging.getLogger(__name__)
SHAPE = (16384, 2560)
LAYERS = 36


def emit(event, **fields):
    LOG.info("gdn_qkvz_nvfp4 %s", json.dumps(dict(event=event, **fields), separators=(",", ":")))


def checksum(tensors):
    digest = hashlib.sha256()
    size = 0
    for tensor in tensors:  # wq, block scales, global scale (including scalar storage)
        raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
        digest.update((c_ubyte * raw.numel()).from_address(raw.data_ptr()))
        size += raw.numel()
    return dict(bytes=size, sha256=digest.hexdigest())


def pack_layers(owners, dequantize, quantize, *, shape=SHAPE, count=LAYERS, device="cuda"):
    """Validate every projection before allocating any packed weights."""
    n, k = shape
    if len(owners) != count or len({owner.layer_id for owner in owners}) != count:
        raise ValueError(f"expected {count} distinct GDN layers, found {len(owners)} entries")
    for owner in owners:
        proj = owner.in_proj_qkvz
        w = getattr(proj, "weight", None)
        scale = getattr(proj, "weight_scale", None)
        if (w is None or tuple(w.shape) != (k, n) or w.dtype != torch.float8_e4m3fn
                or w.device.type != device):
            raise ValueError(f"layer {owner.layer_id}: expected processed FP8 [{k},{n}] on {device}")
        if scale is None or scale.numel() != n or scale.device != w.device:
            raise ValueError(f"layer {owner.layer_id}: expected {n} channel scales on weight device")

    pending = []
    with torch.no_grad():
        for owner in owners:
            proj = owner.in_proj_qkvz
            bf = dequantize(proj.weight.t(), proj.weight_scale.reshape(n, 1)).to(torch.bfloat16)
            packed = quantize(bf.contiguous(), row_chunk=128)
            del bf
            if sum(t.numel() * t.element_size() for t in packed) != n * (k // 2 + k // 16) + 4:
                raise ValueError(f"layer {owner.layer_id}: unexpected packed size")
            pending.append(packed)
    return pending


def dispatch(packed, mode, bias, x, out, out2, split_n, kernel, max_m=32):
    if (packed is None or bias is not None or not 0 < len(x) <= min(32, max_m) or mode is None
            or not (mode.is_decode() or mode.is_target_verify())):
        return False
    kernel(x, *packed, out=out, out2=out2, split_n=split_n)
    return True


def forward_mode(batch):
    from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context

    mode = get_forward_context().forward_mode if has_forward_context() else None
    if mode is None:
        mode = getattr(batch, "_original_forward_mode", None)
    return getattr(batch, "forward_mode", None) if mode is None else mode


class RouteCounts:
    """Observe the whole forward, including shapes for which direct layout is bypassed."""
    def __init__(self, mode_for=forward_mode, capturing=torch.cuda.is_current_stream_capturing):
        self.mode_for = mode_for
        self.capturing = capturing
        self.key = None
        self.hits = 0
        self.eager = {}
        atexit.register(self.flush)

    def start(self, module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        batch = args[1] if len(args) > 1 else kwargs["forward_batch"]
        mode = self.mode_for(batch)
        m = (x[0] if isinstance(x, tuple) else x).shape[0]
        bs = int(batch.batch_size) if self.capturing() else None
        self.key = (mode.name.lower() if mode is not None else "unknown", m, bs)
        self.hits = 0

    def finish(self, module, args, result):
        if self.key is None:
            emit("incomplete_forward")
            return
        mode, m, bs = self.key
        if bs is not None:
            emit("capture", mode=mode, m=m, bs=bs, count=self.hits)
        else:
            key = (mode, m)
            forwards, total = self.eager.get(key, (0, 0))
            self.eager[key] = (forwards + 1, total + self.hits)
            if forwards % 128 == 0 or (total == 0 and self.hits):
                self.report(key)
        self.key = None

    def report(self, key):
        forwards, count = self.eager[key]
        emit("eager", mode=key[0], m=key[1], forwards=forwards, count=count)

    def flush(self):
        for key in self.eager:
            self.report(key)


def split(packed, kernel, max_m, counts, batch, proj, x, out, out2, split_n):
    written = dispatch(packed, forward_mode(batch), getattr(proj, "bias", None),
                       x, out, out2, split_n, kernel, max_m)
    if written and counts is not None:
        counts.hits += 1
    return written


def prepare(runner, enabled, check):
    if not (enabled or check) or runner.is_draft_worker:
        return
    if runner.device != "cuda" or runner.startup_weight_load is not None:
        LOG.warning("GDN qkvz stays FP8: requires CUDA and completed weight loading before KV sizing")
        return
    owners = sorted(
        (m for name, m in runner.model.named_modules()
         if name.endswith(".linear_attn") and hasattr(m, "_nvfp4_split") and hasattr(m, "in_proj_qkvz")
         and hasattr(m, "layer_id")),
        key=lambda m: m.layer_id,
    )
    if not owners:
        LOG.warning("GDN qkvz stays FP8: found no target GDN layers")
        return
    if getattr(owners[0], "_nvfp4_prepared", False):
        return
    if getattr(owners[0].in_proj_qkvz, "nvfp4_wq", None) is not None:
        owners[0]._nvfp4_prepared = True
        LOG.info("GDN qkvz already packed in-place via NVFP4DenseLinearMethod; skipping duplicate copy")
        return
    counts = RouteCounts() if check else None
    if check:
        owners[0].register_forward_pre_hook(counts.start, with_kwargs=True)
        owners[-1].register_forward_hook(counts.finish)
    owners[0]._nvfp4_prepared = True
    if not enabled:
        return

    from sglang.srt.layers.quantization.utils import per_tensor_dequantize
    from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import (
        NVFP4_GEMV_MAX_M, quantize_nvfp4, w4a16_nvfp4_gemv,
    )

    try:
        packed = pack_layers(owners, per_tensor_dequantize, quantize_nvfp4)
    except (ValueError, torch.OutOfMemoryError) as exc:
        LOG.warning("GDN qkvz stays FP8: %s", exc)
    else:
        for owner, tensors in zip(owners, packed):
            if check:
                emit("pack", layer=owner.layer_id, **checksum(tensors))
            owner._nvfp4_split = partial(split, tensors, w4a16_nvfp4_gemv, NVFP4_GEMV_MAX_M, counts)
    finally:
        torch.cuda.empty_cache()
