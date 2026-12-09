# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""Load-time NVFP4 packing for dense weights, with an on-disk cache.

Used by the N1 stages to move a dense FP8 weight-only path to the NVFP4 format the
experts already use (see `w4a16_nvfp4_gemv`).

Two things this module exists to get right:

**Quantise from BF16, not from FP8.** By the time the EAGLE worker reaches the draft
head, `Fp8LinearMethod.process_weights_after_loading` has already replaced the target's
`lm_head.weight` in place, so the obvious implementation would quantise the *already
FP8* rows and compound two lossy steps. Measured on the real head, that costs ~2 points
of argmax agreement against quantising from BF16 (N1_LOG.md 4). So the rows are re-read
straight from the checkpoint shard instead -- `safetensors` slices lazily, so only the
rows that are wanted are ever materialised and there is no 1.27 GB transient.

**Cache the packed result.** Packing 49152x2560 costs a few seconds and is entirely
deterministic, so it is written next to the token map under a key derived from the
model shard's identity, the tensor name, and the exact row set. Any change to the model
directory, the tensor, or the token map yields a different key, so a stale cache cannot
be picked up silently.
"""

from contextlib import contextmanager
import hashlib
import json
import logging
import mmap
import os
import struct
import sys
import threading
import time
from typing import Dict, Optional, Sequence, Tuple

import torch

from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import (
    FP4_SCALE_BLOCK,
    quantize_nvfp4,
)

logger = logging.getLogger(__name__)
_HB_1K_H22_OPT = os.environ.get("HB_1K_H22_OPT", "0") == "1"
_HB_1K_DRAFT_MISC_FUSED = os.environ.get("HB_1K_DRAFT_MISC_FUSED", "0") == "1"

#: Where packed weights are cached. Defaults to the user's application cache.
CACHE_DIR = os.environ.get(
    "SGLANG_NVFP4_CACHE_DIR",
    os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "flash-next-fast", "nvfp4"),
)


def _index_path(model_dir: str) -> Optional[str]:
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        p = os.path.join(model_dir, name)
        if os.path.exists(p):
            return p
    return None


def find_shard(model_dir: str, tensor_name: str) -> str:
    """Absolute path of the safetensors shard holding `tensor_name`.

    Prefers the index json; falls back to opening each shard's header, which is cheap
    because `safe_open` reads only the metadata block.
    """
    idx = _index_path(model_dir)
    if idx is not None:
        from sglang.srt.model_loader.boot_fast_utils import load_safetensors_index_cached

        wm = load_safetensors_index_cached(idx).get("weight_map", {})
        if tensor_name in wm:
            return os.path.join(model_dir, wm[tensor_name])
    from safetensors import safe_open

    shards = sorted(
        os.path.join(model_dir, f)
        for f in os.listdir(model_dir)
        if f.endswith(".safetensors")
    )
    for p in shards:
        with safe_open(p, framework="pt", device="cpu") as fh:
            if tensor_name in fh.keys():
                return p
    raise FileNotFoundError(f"{tensor_name} not found in any shard under {model_dir}")


def _shard_sig(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.basename(path)}:{st.st_size}:{int(st.st_mtime)}"


def _rows_sig(rows: Optional[torch.Tensor]) -> str:
    if rows is None:
        return "all"
    r = rows.detach().to("cpu", torch.int64).contiguous()
    h = hashlib.sha256(r.numpy().tobytes()).hexdigest()[:16]
    return f"{r.numel()}-{h}"


def cache_key(model_dir: str, tensor_name: str, rows: Optional[torch.Tensor]) -> str:
    shard = find_shard(model_dir, tensor_name)
    raw = "|".join(
        [os.path.realpath(model_dir), tensor_name, _shard_sig(shard), _rows_sig(rows)]
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


def read_bf16_rows(
    model_dir: str, tensor_name: str, rows: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """`tensor_name`'s rows straight from the checkpoint, in its stored dtype.

    `get_slice` keeps this lazy: for a row subset only those rows are read off disk, so
    the peak transient is the subset, not the whole [248320, 2560] tensor.
    """
    from safetensors import safe_open

    path = find_shard(model_dir, tensor_name)
    with safe_open(path, framework="pt", device="cpu") as fh:
        if rows is None:
            return fh.get_tensor(tensor_name)
        sl = fh.get_slice(tensor_name)
        idx = rows.detach().to("cpu", torch.int64)
        # One contiguous read per row; the hot map is ~49k rows of 5 KB, ~250 MB total.
        return torch.cat([sl[int(i) : int(i) + 1, :] for i in idx.tolist()], dim=0)


def _torch_load_fast(path: str, device):
    """Zero-copy mmap torch.load under SGLANG_FAST_FRONT=1 (kill switch: SGLANG_DENSE_CACHE_ZEROCOPY_MMAP=0)."""
    use_mmap = (
        os.environ.get("SGLANG_FAST_FRONT") == "1"
        and os.environ.get("SGLANG_DENSE_CACHE_ZEROCOPY_MMAP", "1").strip().lower()
        not in ("0", "false", "no", "off")
    )
    if use_mmap:
        try:
            blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if isinstance(blob, dict):
                return {
                    k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                    for k, v in blob.items()
                }
            return blob.to(device, non_blocking=True) if isinstance(blob, torch.Tensor) else blob
        except Exception:
            pass
    return torch.load(path, map_location=device, weights_only=True)


def build_or_load(
    model_dir: str,
    tensor_name: str,
    rows: Optional[torch.Tensor] = None,
    device: str = "cuda",
    label: str = "",
):
    """-> (wq [N, K/2] uint8, bs [N, K/16] uint8 e4m3, gscale [1] fp32), all on `device`.

    Deterministic: same shard + same row set -> byte-identical output, which is what
    makes the cache safe and the offline acceptance measurement transferable.
    """
    import time

    key = cache_key(model_dir, tensor_name, rows)
    path = os.path.join(CACHE_DIR, f"{tensor_name.replace('/', '_')}.{key}.pt")
    tag = label or tensor_name
    if os.path.exists(path):
        t0 = time.time()
        blob = _torch_load_fast(path, device)
        logger.info(
            "NVFP4 %s: loaded packed weight from cache in %.2fs (%s)",
            tag, time.time() - t0, os.path.basename(path),
        )
        return blob["wq"], blob["bs"], blob["gscale"]

    t0 = time.time()
    w = read_bf16_rows(model_dir, tensor_name, rows)
    t_read = time.time() - t0
    t0 = time.time()
    # Packed on the CPU, then only the *packed* tensors go to the device. The server
    # runs at mem_fraction 0.935 and reaches this with ~2 GB of VRAM free, while the
    # full target head would need 1.27 GB bf16 + an fp32 working set on top of it.
    # The packed result is 0.5625 B/element, and host RAM is not the constraint here.
    wq, bs, gscale = quantize_nvfp4(w)
    del w
    wq, bs, gscale = wq.to(device), bs.to(device), gscale.to(device)
    t_pack = time.time() - t0
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    torch.save(
        {"wq": wq.cpu(), "bs": bs.cpu(), "gscale": gscale.cpu()}, tmp
    )
    os.replace(tmp, path)  # atomic, so two concurrent starts cannot read a partial file
    logger.info(
        "NVFP4 %s: packed %s from BF16 in %.2fs (read %.2fs) -> %s",
        tag, tuple(wq.shape), t_pack, t_read, os.path.basename(path),
    )
    return wq, bs, gscale


# ---------------------------------------------------------------------------
# Serving-side linear method
# ---------------------------------------------------------------------------

#: Rows dequantised at a time in the large-M fallback, bounding its transient.
_FALLBACK_ROW_CHUNK = 16384
#: Up to this many rows, the fallback loops the GEMV instead of dequantising; this is
#: the CUDA-graph-captured draft-extend regime, where a dequant is not capture-safe.
_CHUNK_M_MAX = 128
#: Minimum eager (non-captured) M at which `_wide_m` skips the chunked GEMV loop and
#: goes directly to Triton PTX dequant + BF16 cuBLAS mm (129 preserves legacy behavior).
_WIDE_DEQ_MIN_M = int(os.environ.get("SGLANG_NVFP4_WIDE_DEQ_MIN_M", "129"))
#: Minimum eager (non-captured) M for SM120 FP4 prefill GEMM.
#: Keeping 129 preserves exact W4A16 (unquantized BF16 activations) for short queries M<=128
#: (e.g. 64-tok 48K/250K needle queries, matching v3 baseline logprobs) while routing
#: M>=129 prefill chunks through SM120 CUTLASS FP4xFP4.
_NVFP4_PREFILL_MIN_M = int(os.environ.get("SGLANG_NVFP4_PREFILL_MIN_M", "129"))
#: Defer fp4_pertok per-token `y.mul_(tok_scale)` into downstream kernels when supported.
_NVFP4_DEFER_SCALE = os.environ.get("SGLANG_DENSE_NVFP4_DEFER_SCALE", "1") == "1"
#: Cache static interleaved block scales `bsf` per layer (saves 98 launches/short, 392/32K).
_NVFP4_CACHE_BSF = os.environ.get("SGLANG_NVFP4_CACHE_BSF", "1") == "1"
_WIDE_DEQ_LOGGED = [False]

_FP4_GEMM_RUNNER_STATE = None
_FP4_GEMM_WORKSPACES: dict = {}
_FP4_PREFILL_LOGGED: set = set()


def _in_cuda_graph_capture() -> bool:
    if torch.cuda.is_current_stream_capturing():
        return True
    try:
        from sglang.srt.model_executor.runner import get_is_capture_mode

        return bool(get_is_capture_mode())
    except Exception:
        return False


def _dense_nvfp4_prefill_mode() -> str:
    """Large-M prefill execution mode for NVFP4DenseLinearMethod.

    - ``fp4_pertok`` : (default) SM120 FP4xFP4 with per-token dynamic activation quant on
                       all layers; avoids 8K-chunk per-tensor outlier scale crushing on QKV.
    - ``fp4``        : Blackwell SM120 native CUTLASS FP4xFP4 GEMM (per-token on K>N RHT
                       out, per-tensor on N>=K QKV; ~3-4% faster, slightly noisier at 48K+).
    - ``hybrid``     : SM120 FP4xFP4 on RHT-rotated layers (gdn_out, attn_o) +
                       NVFP4->FP8 dequant + fp8_scaled_mm on non-RHT layers (gdn_qkvz, attn_qkv).
    - ``fp8``        : NVFP4->FP8 dequant + fp8_scaled_mm on all layers.
    - ``bf16``/``0`` : Legacy BF16 dequant + torch.mm.
    """
    raw = os.environ.get("SGLANG_DENSE_NVFP4_PREFILL", "fp4_pertok").strip().lower()
    if raw in ("", "0", "off", "false", "bf16", "none"):
        return "bf16"
    if raw in ("fp4", "fp4_pertok", "hybrid", "fp8"):
        return raw
    return "fp4_pertok"


def _get_sm120_fp4_gemm():
    """Return (fp4_gemm_fn, num_tactics, nvfp4_quantize, block_scale_interleave, SfLayout) or None."""
    global _FP4_GEMM_RUNNER_STATE
    if _FP4_GEMM_RUNNER_STATE is not None:
        return _FP4_GEMM_RUNNER_STATE if _FP4_GEMM_RUNNER_STATE is not False else None
    try:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
            _FP4_GEMM_RUNNER_STATE = False
            return None
        from flashinfer import SfLayout, block_scale_interleave, nvfp4_quantize
        from flashinfer.gemm.gemm_base import get_cutlass_fp4_gemm_module
        from flashinfer.quantization.fp4_quantization import get_fp4_quantization_module

        major, minor = torch.cuda.get_device_capability()
        mod = get_cutlass_fp4_gemm_module(12, 0)
        runner = mod.cutlass_fp4_gemm_runner()
        n_tactics = len(runner.get_valid_tactics([], None))
        qmod = get_fp4_quantization_module(f"{major * 10 + minor}")
        quant_pertok_fn = getattr(qmod, "nvfp4_quant_and_per_token_scale_sm100", None)
        _FP4_GEMM_RUNNER_STATE = (
            runner._fp4_gemm_runner,
            n_tactics,
            nvfp4_quantize,
            block_scale_interleave,
            SfLayout,
            quant_pertok_fn,
            SfLayout.layout_128x4.value,
        )
        return _FP4_GEMM_RUNNER_STATE
    except Exception as exc:
        logger.warning(
            "[hb-prefill-fast] SM120 FP4 dense prefill unavailable (%s: %s); falling back",
            type(exc).__name__,
            exc,
        )
        _FP4_GEMM_RUNNER_STATE = False
        return None


def _get_fp4_workspace(device: torch.device) -> torch.Tensor:
    ws = _FP4_GEMM_WORKSPACES.get(device)
    if ws is None:
        ws = torch.empty(32 * 1024 * 1024, dtype=torch.uint8, device=device)
        _FP4_GEMM_WORKSPACES[device] = ws
    return ws


def _sm120_fp4_tactic(M: int, N: int, K: int, n_tactics: int) -> int:
    """Blackwell RTX PRO 6000 (SM120) measured optimal CUTLASS FP4 tactic IDs."""
    tid = -1
    if (N, K) == (16384, 2560):
        tid = 26 if M >= 3072 else 16
    elif (N, K) == (13312, 2560):
        tid = 24 if M >= 6144 else (25 if M >= 3072 else 16)
    elif (N, K) == (2560, 6144):
        tid = 24 if M >= 6144 else (25 if M >= 3072 else 19)
    return tid if (0 <= tid < n_tactics) else -1


class NVFP4DenseLinearMethod:
    """Weight-only NVFP4 for an lm_head, matching the dispatch in `logits_processor`.

    `_compute_lm_head` needs exactly three things of a quant method: the layer must have
    a `.weight` attribute, `apply(layer, x, bias)` must return logits, and the optional
    `apply_into(layer, x, out, bias)` may write straight into the shared fp32 next-token
    buffer (returning None to decline). The packed tensors live on the *layer*
    (`nvfp4_wq` / `nvfp4_bs` / `nvfp4_gscale`), following the convention the FP8 method
    uses for `weight_scale`, so one method instance can serve several layers.

    `layer.weight` is set to the packed codes. Nothing downstream interprets the draft
    head's `.weight` shape -- the FP8 path already stores it transposed as [K, H] -- but
    the attribute has to exist for `should_apply_lm_head_quant_method` to say yes.
    """

    def __init__(self, name: str = "lm_head"):
        self.name = name

    @staticmethod
    def attach(layer, wq, bs, gscale) -> None:
        layer.nvfp4_wq = wq
        layer.nvfp4_bs = bs
        layer.nvfp4_gscale = gscale

    @staticmethod
    def _ok(layer, x) -> bool:
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import _m_limit

        wq = getattr(layer, "nvfp4_wq", None)
        return (
            wq is not None
            and x.dim() == 2
            and x.shape[0] <= _m_limit(wq.shape[0])
            and x.shape[0] <= 64
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.stride(1) == 1
        )

    def _apply_rotated(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ):
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import w4a16_nvfp4_gemv

        if (
            getattr(layer, "_hb_is_draft", False)
            and bias is None
            and x.shape == (1, 2560)
            and self._ok(layer, x)
            and layer.nvfp4_wq.is_contiguous()
            and layer.nvfp4_bs.is_contiguous()
        ):
            from sglang.kernels.triton_pdl import PDL
            from sglang.srt.speculative.sm120_draft_fast import (
                DRAFT_QKV_RPC,
                SM120_DRAFT_PDL,
                SM120_DRAFT_QKV,
                load_sm120_draft_fast,
            )

            if SM120_DRAFT_QKV:
                ext = load_sm120_draft_fast()
                if ext is not None:
                    out = torch.empty(
                        (1, layer.nvfp4_wq.shape[0]),
                        dtype=torch.bfloat16,
                        device=x.device,
                    )
                    g = layer.nvfp4_gscale.reshape(-1)
                    if g.dtype != torch.float32 or not g.is_contiguous():
                        g = g.contiguous().float()
                    ext.run_nvfp4_gemv_m1(
                        x,
                        layer.nvfp4_wq,
                        layer.nvfp4_bs,
                        g,
                        out,
                        DRAFT_QKV_RPC,
                        SM120_DRAFT_PDL and bool(PDL),
                    )
                    return out
        if self._ok(layer, x):
            cfg = getattr(layer, "_gemv_cfg", None)
            if callable(cfg):
                cfg = cfg(x.shape[0])
            y = w4a16_nvfp4_gemv(
                x,
                layer.nvfp4_wq,
                layer.nvfp4_bs,
                layer.nvfp4_gscale,
                cfg=cfg,
                allow_outproj_v3=not getattr(layer, "_loop_disable_sub5ms", False),
            )
        else:
            y = self._wide_m(layer, x)
        if bias is not None:
            y = y + bias
        return y

    def apply(self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None):
        rht_signs = getattr(layer, "_rht_signs", None)
        if rht_signs is not None:
            from sglang.srt.layers.quantization.rht_4bit_gemv import rht_forward

            x = rht_forward(x, rht_signs)
        return self._apply_rotated(layer, x, bias)

    def apply_pre_rotated(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ):
        """Apply when caller already rotated `x` (e.g. fused_sigmoid_mul_rht256)."""
        return self._apply_rotated(layer, x, bias)

    def apply_deferred_scale(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Like `apply`, returning `(y, tok_scale_or_None)` so downstream kernels fold fp4_pertok scaling."""
        if bias is not None or not _NVFP4_DEFER_SCALE:
            return self.apply(layer, x, bias), None
        rht_signs = getattr(layer, "_rht_signs", None)
        if rht_signs is not None:
            from sglang.srt.layers.quantization.rht_4bit_gemv import rht_forward

            x = rht_forward(x, rht_signs)
        return self.apply_pre_rotated_deferred_scale(layer, x, None)

    def apply_pre_rotated_deferred_scale(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Like `apply_pre_rotated`, deferring fp4_pertok `y.mul_(tok_scale)` when eligible."""
        if bias is not None or not _NVFP4_DEFER_SCALE:
            return self._apply_rotated(layer, x, bias), None
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import w4a16_nvfp4_gemv

        if self._ok(layer, x):
            cfg = getattr(layer, "_gemv_cfg", None)
            if callable(cfg):
                cfg = cfg(x.shape[0])
            y = w4a16_nvfp4_gemv(
                x,
                layer.nvfp4_wq,
                layer.nvfp4_bs,
                layer.nvfp4_gscale,
                cfg=cfg,
                allow_outproj_v3=not getattr(layer, "_loop_disable_sub5ms", False),
            )
            return y, None
        return self._wide_m(layer, x, defer_scale=True)

    def apply_sigmoid_gated(
        self,
        layer,
        attn_output: torch.Tensor,
        gate: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Fused (attn * sigmoid(gate)) + unrotated NVFP4 PTX GEMV (head_dim=256)."""
        if (
            not _HB_1K_DRAFT_MISC_FUSED
            or bias is not None
            or getattr(layer, "_rht_signs", None) is not None
            or attn_output.shape[0] > 32
            or not self._ok(layer, attn_output)
            or attn_output.shape[1] % 256 != 0
            or not gate.is_cuda
            or gate.dtype != attn_output.dtype
        ):
            return None
        if gate.ndim == 3:
            if (
                gate.shape[0] != attn_output.shape[0]
                or gate.shape[2] != 256
                or gate.shape[1] * 256 != attn_output.shape[1]
                or gate.stride(2) != 1
            ):
                return None
        elif gate.ndim == 2:
            if tuple(gate.shape) != tuple(attn_output.shape) or gate.stride(1) != 1:
                return None
        else:
            return None
        if (
            getattr(layer, "_hb_is_draft", False)
            and attn_output.shape == (1, 6144)
            and layer.nvfp4_wq.is_contiguous()
            and layer.nvfp4_bs.is_contiguous()
        ):
            from sglang.kernels.triton_pdl import PDL
            from sglang.srt.speculative.sm120_draft_fast import (
                DRAFT_O_RPC,
                SM120_DRAFT_O,
                SM120_DRAFT_PDL,
                load_sm120_draft_fast,
            )

            if SM120_DRAFT_O:
                ext = load_sm120_draft_fast()
                if ext is not None:
                    stride_gh = gate.stride(1) if gate.ndim == 3 else 256
                    if stride_gh % 8 == 0:
                        out = torch.empty(
                            (1, layer.nvfp4_wq.shape[0]),
                            dtype=torch.bfloat16,
                            device=attn_output.device,
                        )
                        g = layer.nvfp4_gscale.reshape(-1)
                        if g.dtype != torch.float32 or not g.is_contiguous():
                            g = g.contiguous().float()
                        ext.run_nvfp4_sigmoid_gemv_m1(
                            attn_output,
                            gate,
                            stride_gh,
                            layer.nvfp4_wq,
                            layer.nvfp4_bs,
                            g,
                            out,
                            DRAFT_O_RPC,
                            SM120_DRAFT_PDL and bool(PDL),
                        )
                        return out
        from sglang.srt.layers.quantization.hb_1k_kernels import (
            w4a16_nvfp4_gemv_sigmoid_gated,
        )

        cfg = getattr(layer, "_gemv_cfg", None)
        if callable(cfg):
            cfg = cfg(attn_output.shape[0])
        return w4a16_nvfp4_gemv_sigmoid_gated(
            attn_output,
            gate,
            layer.nvfp4_wq,
            layer.nvfp4_bs,
            layer.nvfp4_gscale,
            cfg=cfg,
        )

    def apply_norm_gated(
        self,
        layer,
        x: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        group_size: int,
        eps: float,
        sigmoid_gate: bool = False,
        bias: Optional[torch.Tensor] = None,
        normed_out: Optional[torch.Tensor] = None,
        z_scale: Optional[torch.Tensor] = None,
        defer_scale: bool = False,
    ):
        """H1-B fused gated RMSNorm (+ optional RHT) for GDN out_proj in NVFP4."""
        if bias is not None:
            return None
        is_gemv = self._ok(layer, x)
        is_wide_prefill = (
            not is_gemv
            and getattr(layer, "nvfp4_wq", None) is not None
            and getattr(layer, "_rht_signs", None) is not None
            and x.dim() == 2
            and x.shape[0] >= _NVFP4_PREFILL_MIN_M
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.is_contiguous()
            and _dense_nvfp4_prefill_mode() != "bf16"
            and not _in_cuda_graph_capture()
        )
        if not is_gemv and not is_wide_prefill:
            return None
        if (
            group_size != 128
            or x.shape[1] % 128 != 0
            or tuple(z.shape) != tuple(x.shape)
            or z.dtype != x.dtype
            or z.stride(1) != 1
            or (z.stride(0) % 8 != 0)
            or norm_weight.numel() != group_size
            or not norm_weight.is_contiguous()
        ):
            return None
        from sglang.srt.layers.quantization.rht_4bit_gemv import (
            fused_gated_rmsnorm_rht,
            w4a16_nvfp4_gemv_norm_gated,
        )
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import w4a16_nvfp4_gemv

        rht_signs = getattr(layer, "_rht_signs", None)
        if is_wide_prefill:
            if "gdn_norm_rht_prefill" not in _FP4_PREFILL_LOGGED:
                _FP4_PREFILL_LOGGED.add("gdn_norm_rht_prefill")
                logger.info(
                    "[hb-prefill-fast] GDN_NORM_RHT_PREFILL active: M=%d K=%d rht=%d",
                    x.shape[0], x.shape[1], rht_signs.shape[0],
                )
            x_rot = fused_gated_rmsnorm_rht(
                x,
                z,
                norm_weight,
                eps,
                rht_signs,
                head_dim=group_size,
                sigmoid_gate=sigmoid_gate,
                normed_out=normed_out,
                z_scale=z_scale,
            )
            return self._wide_m(layer, x_rot, defer_scale=defer_scale)
        gdn_mode = getattr(layer, "_rht_gdn_mode", "fused_norht" if rht_signs is None else "2k_256")
        if rht_signs is None or gdn_mode == "fused_norht":
            if normed_out is not None or x.shape[0] > 32:
                return None
            z_in = (z * z_scale.to(z.dtype)[:, None]) if z_scale is not None else z
            out = w4a16_nvfp4_gemv_norm_gated(
                x,
                z_in,
                norm_weight,
                eps,
                layer.nvfp4_wq,
                layer.nvfp4_bs,
                layer.nvfp4_gscale,
                sigmoid_gate=sigmoid_gate,
                rmat_t_bf16=None,
            )
            return (out, None) if defer_scale else out
        if gdn_mode == "fused_128" and x.shape[0] <= 32 and normed_out is None:
            z_in = (z * z_scale.to(z.dtype)[:, None]) if z_scale is not None else z
            out = w4a16_nvfp4_gemv_norm_gated(
                x,
                z_in,
                norm_weight,
                eps,
                layer.nvfp4_wq,
                layer.nvfp4_bs,
                layer.nvfp4_gscale,
                sigmoid_gate=sigmoid_gate,
                rmat_t_bf16=layer._rht_mat_t_bf16,
            )
            return (out, None) if defer_scale else out
        # 2-kernel fused_gated_rmsnorm_rht (D=128 or 256) + PTX NVFP4 GEMV
        x_rot = fused_gated_rmsnorm_rht(
            x,
            z,
            norm_weight,
            eps,
            rht_signs,
            head_dim=group_size,
            sigmoid_gate=sigmoid_gate,
            normed_out=normed_out,
            z_scale=z_scale,
        )
        cfg = getattr(layer, "_gemv_cfg", None)
        if callable(cfg):
            cfg = cfg(x.shape[0])
        out = w4a16_nvfp4_gemv(
            x_rot,
            layer.nvfp4_wq,
            layer.nvfp4_bs,
            layer.nvfp4_gscale,
            cfg=cfg,
            allow_outproj_v3=not getattr(layer, "_loop_disable_sub5ms", False),
        )
        return (out, None) if defer_scale else out

    def apply_into(
        self, layer, x: torch.Tensor, out: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import w4a16_nvfp4_gemv

        if bias is not None or not self._ok(layer, x):
            return None
        N = layer.nvfp4_wq.shape[0]
        if (
            tuple(out.shape) != (x.shape[0], N)
            or out.dtype not in (torch.bfloat16, torch.float32)
            or out.device != x.device
            or out.stride(1) != 1
        ):
            return None
        return w4a16_nvfp4_gemv(
            x, layer.nvfp4_wq, layer.nvfp4_bs, layer.nvfp4_gscale, out=out
        )

    def apply_into_split(
        self,
        layer,
        x: torch.Tensor,
        out: torch.Tensor,
        out2: torch.Tensor,
        split_n: int,
        bias: Optional[torch.Tensor] = None,
    ) -> bool:
        """Two-destination store matching Fp8LinearMethod.apply_into_split (GDN direct layout)."""
        if bias is not None or not self._ok(layer, x):
            return False
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import w4a16_nvfp4_gemv

        N = layer.nvfp4_wq.shape[0]
        M = x.shape[0]
        if (
            not (0 < split_n < N)
            or tuple(out.shape) != (M, split_n)
            or tuple(out2.shape) != (M, N - split_n)
            or out.dtype is not torch.bfloat16
            or out2.dtype is not torch.bfloat16
            or out.device != x.device
            or out2.device != x.device
            or out.stride(1) != 1
            or out2.stride(1) != 1
        ):
            return False
        w4a16_nvfp4_gemv(
            x, layer.nvfp4_wq, layer.nvfp4_bs, layer.nvfp4_gscale,
            out=out, out2=out2, split_n=split_n,
        )
        return True

    def _wide_m(self, layer, x: torch.Tensor, *, defer_scale: bool = False):
        """The M > NVFP4_GEMV_MAX_M path the decode GEMV cannot serve.

        Two regimes, because they have different constraints:

        - **Modest M (<= _CHUNK_M_MAX) under capture (or bf16 mode): loop the GEMV over
          knob-sized slices.** Capture-safe -- no host->device copies, no syncs, no
          data-dependent shapes.
        - **Eager prefill (M >= _NVFP4_PREFILL_MIN_M): Blackwell SM120 CUTLASS FP4xFP4
          GEMM (with optional deferred per-token scale and cached interleaved `bsf`).**
        """
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import (
            _m_limit,
            dequantize_nvfp4,
            dequantize_nvfp4_bf16,
            w4a16_nvfp4_gemv,
        )

        wq, bs, gs = layer.nvfp4_wq, layer.nvfp4_bs, layer.nvfp4_gscale
        M, N = x.shape[0], wq.shape[0]
        K = wq.shape[1] * 2
        chunk_m = min(_m_limit(N), 64)
        use_fast_deq = x.is_cuda and (K % 256 == 0)
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import NVFP4_EXTEND_OPT

        in_capture = _in_cuda_graph_capture()
        prefill_mode = (
            _dense_nvfp4_prefill_mode()
            if (not in_capture and x.is_cuda and gs.numel() == 1 and M >= _NVFP4_PREFILL_MIN_M)
            else "bf16"
        )
        eager_deq_cutoff = (65 if N <= 4096 else 129) if NVFP4_EXTEND_OPT else _WIDE_DEQ_MIN_M
        skip_chunk_for_eager_deq = (
            (prefill_mode != "bf16")
            or (
                use_fast_deq
                and M >= eager_deq_cutoff
                and not in_capture
            )
        )
        if skip_chunk_for_eager_deq and M <= _CHUNK_M_MAX and not _WIDE_DEQ_LOGGED[0]:
            _WIDE_DEQ_LOGGED[0] = True
            logger.info(
                "[hb-nvfp4-wide] active eager prefill: mode=%s M=%d N=%d K=%d min_m=%d chunk_m=%d",
                prefill_mode, M, N, K, _NVFP4_PREFILL_MIN_M, chunk_m,
            )
        if (
            not skip_chunk_for_eager_deq
            and M <= _CHUNK_M_MAX
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and chunk_m > 0
        ):
            y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            for m0 in range(0, M, chunk_m):
                m1 = min(M, m0 + chunk_m)
                w4a16_nvfp4_gemv(
                    x[m0:m1],
                    wq,
                    bs,
                    gs,
                    out=y[m0:m1],
                    allow_outproj_v3=not getattr(layer, "_loop_disable_sub5ms", False),
                )
            return (y, None) if defer_scale else y

        mode = prefill_mode
        if mode != "bf16":
            has_rht = getattr(layer, "_rht_signs", None) is not None
            want_fp4 = (mode in ("fp4", "fp4_pertok")) or (mode == "hybrid" and has_rht)
            want_fp8 = (mode == "fp8") or (mode == "hybrid" and not has_rht)
            xb = (
                x
                if (x.dtype == torch.bfloat16 and x.is_contiguous())
                else x.to(torch.bfloat16).contiguous()
            )
            if want_fp4 and N % 128 == 0 and K % 64 == 0:
                sm120 = _get_sm120_fp4_gemm()
                if sm120 is not None:
                    (
                        fp4_gemm_fn,
                        n_tactics,
                        nvfp4_quantize,
                        block_scale_interleave,
                        SfLayout,
                        quant_pertok_fn,
                        sf_layout_128x4_val,
                    ) = sm120
                    ws = _get_fp4_workspace(xb.device)
                    gs_f32 = gs.reshape(1)
                    if gs_f32.dtype != torch.float32:
                        gs_f32 = gs_f32.float()
                    if _NVFP4_CACHE_BSF:
                        cached_bsf = getattr(layer, "_nvfp4_bsf_cache", None)
                        bs_ptr = bs.data_ptr()
                        if cached_bsf is not None and cached_bsf[0] == bs_ptr:
                            bsf = cached_bsf[1]
                        else:
                            bsf = block_scale_interleave(bs).view(N, K // 16)
                            layer._nvfp4_bsf_cache = (bs_ptr, bsf)
                    else:
                        bsf = block_scale_interleave(bs).view(N, K // 16)
                    tid = _sm120_fp4_tactic(M, N, K, n_tactics)
                    y = torch.empty((M, N), dtype=torch.bfloat16, device=xb.device)
                    # K > N (gdn_out, attn_o) or explicit fp4_pertok: per-token dynamic quant
                    # skips amax pass and isolates each row from BOS/outlier tokens.
                    # N >= K (gdn_qkvz, attn_qkv) in fp4 mode: per-tensor skips [M, N] post-scale.
                    if K > N or mode == "fp4_pertok":
                        if quant_pertok_fn is not None:
                            a_fp4, a_sf, tok_scale = quant_pertok_fn(
                                xb, 1.0 / 2688.0, None, sf_layout_128x4_val
                            )
                        else:
                            a_fp4, a_sf, tok_scale = nvfp4_quantize(
                                xb,
                                1.0 / 2688.0,
                                sfLayout=SfLayout.layout_128x4,
                                do_shuffle=False,
                                per_token_activation=True,
                            )
                        fp4_gemm_fn(a_fp4, wq, a_sf.view(torch.uint8), bsf, gs_f32, y, ws, tid)
                        if defer_scale and _NVFP4_DEFER_SCALE:
                            tag = f"fp4_pertok_def_{N}x{K}"
                            if tag not in _FP4_PREFILL_LOGGED:
                                _FP4_PREFILL_LOGGED.add(tag)
                                logger.info(
                                    "[hb-prefill-fast] DENSE_NVFP4_PREFILL active: mode=%s path=%s M=%d N=%d K=%d rht=%d tactic=%d",
                                    mode, tag, M, N, K, int(has_rht), tid,
                                )
                            return y, tok_scale
                        y.mul_(tok_scale.to(torch.bfloat16)[:, None])
                        tag = f"fp4_pertok_{N}x{K}"
                    else:
                        amax = xb.abs().amax().float().clamp(min=1e-12)
                        a_gsf = (2688.0 / amax).reshape(1)
                        a_fp4, a_sf = nvfp4_quantize(
                            xb,
                            a_gsf,
                            sfLayout=SfLayout.layout_128x4,
                            do_shuffle=False,
                        )
                        alpha = (gs_f32 / a_gsf).reshape(1)
                        fp4_gemm_fn(a_fp4, wq, a_sf.view(torch.uint8), bsf, alpha, y, ws, tid)
                        tag = f"fp4_pt_{N}x{K}"
                    if tag not in _FP4_PREFILL_LOGGED:
                        _FP4_PREFILL_LOGGED.add(tag)
                        logger.info(
                            "[hb-prefill-fast] DENSE_NVFP4_PREFILL active: mode=%s path=%s M=%d N=%d K=%d rht=%d tactic=%d",
                            mode, tag, M, N, K, int(has_rht), tid,
                        )
                    return (y, None) if defer_scale else y
                want_fp8 = True  # graceful fallback if SM120 FP4 runner unavailable
            if want_fp8 and K % 256 == 0 and N <= _FALLBACK_ROW_CHUNK:
                from sgl_kernel import fp8_scaled_mm
                from sglang.srt.layers.quantization.fp8_utils import (
                    sglang_per_token_quant_fp8,
                )
                from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import (
                    dequantize_nvfp4_fp8,
                )

                w_fp8 = dequantize_nvfp4_fp8(wq, bs)
                w_scale = getattr(layer, "_nvfp4_fp8_wscale", None)
                if w_scale is None:
                    w_scale = (gs.reshape(1).float() * 6.0).expand(1, N).contiguous()
                    layer._nvfp4_fp8_wscale = w_scale
                qx, xs = sglang_per_token_quant_fp8(xb)
                out_fp8 = fp8_scaled_mm(qx, w_fp8.t(), xs, w_scale, out_dtype=torch.bfloat16)
                tag = f"fp8_deq_{N}x{K}"
                if tag not in _FP4_PREFILL_LOGGED:
                    _FP4_PREFILL_LOGGED.add(tag)
                    logger.info(
                        "[hb-prefill-fast] DENSE_NVFP4_PREFILL active: mode=%s path=%s M=%d N=%d K=%d rht=%d",
                        mode, tag, M, N, K, int(has_rht),
                    )
                return (out_fp8, None) if defer_scale else out_fp8

        y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        use_fast_deq = x.is_cuda and (K % 256 == 0)
        for r0 in range(0, N, _FALLBACK_ROW_CHUNK):
            r1 = min(N, r0 + _FALLBACK_ROW_CHUNK)
            if use_fast_deq:
                w = dequantize_nvfp4_bf16(wq[r0:r1], bs[r0:r1], gs)
            else:
                w = dequantize_nvfp4(wq[r0:r1], bs[r0:r1], gs).to(torch.bfloat16)
            torch.mm(x.to(torch.bfloat16), w.t(), out=y[:, r0:r1])
            del w
        return (y, None) if defer_scale else y


# ---------------------------------------------------------------------------
# Pillar 2 (hb-c1-band): OCP MXFP4 (4.25-bit) dense method & H22 Hybrid lm_head
# ---------------------------------------------------------------------------


class MXFP4DenseLinearMethod:
    """Weight-only OCP MXFP4 (4.25-bit, per-32 E8M0) + RHT for dense projections."""

    def __init__(self, name: str = "dense_mxfp4"):
        self.name = name

    @staticmethod
    def attach(layer, wq, e8m0) -> None:
        layer.mxfp4_wq = wq
        layer.mxfp4_e8m0 = e8m0

    @staticmethod
    def _ok(layer, x) -> bool:
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import _m_limit

        wq = getattr(layer, "mxfp4_wq", None)
        return (
            wq is not None
            and x.dim() == 2
            and x.shape[0] <= _m_limit(wq.shape[0])
            and x.shape[0] <= 64
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.stride(1) == 1
        )

    def _apply_rotated(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ):
        from sglang.srt.layers.quantization.rht_4bit_gemv import w4a16_mxfp4_gemv

        if self._ok(layer, x):
            cfg = getattr(layer, "_gemv_cfg", None)
            if callable(cfg):
                cfg = cfg(x.shape[0])
            y = w4a16_mxfp4_gemv(x, layer.mxfp4_wq, layer.mxfp4_e8m0, cfg=cfg)
        else:
            y = self._wide_m(layer, x)
        if bias is not None:
            y = y + bias
        return y

    def apply(self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None):
        rht_signs = getattr(layer, "_rht_signs", None)
        if rht_signs is not None:
            from sglang.srt.layers.quantization.rht_4bit_gemv import rht_forward

            x = rht_forward(x, rht_signs)
        return self._apply_rotated(layer, x, bias)

    def apply_pre_rotated(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ):
        return self._apply_rotated(layer, x, bias)

    def apply_norm_gated(
        self,
        layer,
        x: torch.Tensor,
        z: torch.Tensor,
        norm_weight: torch.Tensor,
        group_size: int,
        eps: float,
        sigmoid_gate: bool = False,
        bias: Optional[torch.Tensor] = None,
        normed_out: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if bias is not None or not self._ok(layer, x):
            return None
        rht_signs = getattr(layer, "_rht_signs", None)
        if (
            rht_signs is None
            or group_size != 128
            or x.shape[1] % 128 != 0
            or tuple(z.shape) != tuple(x.shape)
            or z.dtype != x.dtype
            or not z.is_contiguous()
            or norm_weight.numel() != group_size
            or not norm_weight.is_contiguous()
        ):
            return None
        from sglang.srt.layers.quantization.rht_4bit_gemv import (
            fused_gated_rmsnorm_rht,
            w4a16_mxfp4_gemv,
        )

        x_rot = fused_gated_rmsnorm_rht(
            x,
            z,
            norm_weight,
            eps,
            rht_signs,
            head_dim=group_size,
            sigmoid_gate=sigmoid_gate,
            normed_out=normed_out,
        )
        cfg = getattr(layer, "_gemv_cfg", None)
        if callable(cfg):
            cfg = cfg(x.shape[0])
        return w4a16_mxfp4_gemv(x_rot, layer.mxfp4_wq, layer.mxfp4_e8m0, cfg=cfg)

    def _wide_m(self, layer, x: torch.Tensor) -> torch.Tensor:
        from sglang.srt.layers.quantization.rht_4bit_gemv import (
            dequantize_mxfp4_bf16,
            dequantize_mxfp4_ref,
            w4a16_mxfp4_gemv,
        )
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import _m_limit

        wq, e8 = layer.mxfp4_wq, layer.mxfp4_e8m0
        M, N = x.shape[0], wq.shape[0]
        K = wq.shape[1] * 2
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        chunk_m = min(_m_limit(), 32 if N > 4096 else 64)
        if M <= _CHUNK_M_MAX and x.dtype == torch.bfloat16 and x.is_cuda and chunk_m > 0:
            for m0 in range(0, M, chunk_m):
                m1 = min(M, m0 + chunk_m)
                w4a16_mxfp4_gemv(x[m0:m1], wq, e8, out=y[m0:m1])
            return y
        use_fast_deq = x.is_cuda and (K % 256 == 0)
        for r0 in range(0, N, _FALLBACK_ROW_CHUNK):
            r1 = min(N, r0 + _FALLBACK_ROW_CHUNK)
            if use_fast_deq:
                w = dequantize_mxfp4_bf16(wq[r0:r1], e8[r0:r1])
            else:
                w = dequantize_mxfp4_ref(wq[r0:r1], e8[r0:r1]).to(torch.bfloat16)
            torch.mm(x.to(torch.bfloat16), w.t(), out=y[:, r0:r1])
            del w
        return y


H22_CACHE_DIR = os.environ.get(
    "SGLANG_LMHEAD_H22_CACHE_DIR",
    os.path.expanduser("~/.cache/sglang/h22"),
)
H22_DEFAULT_HOT_MAP = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "..", "..", "..",
        "tokenmaps", "public_32768.pt",
    )
)


def build_or_load_h22_cold(
    model_dir: str,
    tensor_name: str,
    cold_idx_cpu: torch.Tensor,
    mode: str = "nvfp4",
    device: str = "cuda",
    rht_dim: int = 256,
    seed: int = 20261201,
):
    """Stream cold BF16 rows lazily from safetensors, apply RHT + MSE-opt 4-bit, cache atomically."""
    import time

    assert mode in ("nvfp4", "mxfp4"), f"Invalid H22 mode: {mode}"
    shard = find_shard(model_dir, tensor_name)
    raw = "|".join(
        [
            "h22_v1",
            os.path.realpath(model_dir),
            tensor_name,
            _shard_sig(shard),
            _rows_sig(cold_idx_cpu),
            mode,
            str(rht_dim),
            str(seed),
            str(_ALPHAS_NV4_MSE),
        ]
    )
    key = hashlib.sha256(raw.encode()).hexdigest()[:32]
    path = os.path.join(H22_CACHE_DIR, f"h22_{mode}_{rht_dim}.{key}.pt")
    if os.path.exists(path):
        t0 = time.time()
        blob = _torch_load_fast(path, device)
        logger.info(
            "H22 target lm_head (%s): loaded %d cold rows from cache in %.2fs (%s)",
            mode,
            blob["wq"].shape[0],
            time.time() - t0,
            os.path.basename(path),
        )
        return blob

    from safetensors import safe_open
    from sglang.srt.layers.quantization.rht_4bit_gemv import (
        apply_rht_torch,
        build_rht_signs,
        quantize_mxfp4_mse,
        quantize_nvfp4_mse,
    )

    t0 = time.time()
    cold_list = cold_idx_cpu.tolist()
    n_cold = len(cold_list)
    # Chunked contiguous reads from safetensors (avoids 215k per-row slices and bounds CPU RAM)
    with safe_open(shard, framework="pt", device="cpu") as fh:
        sl = fh.get_slice(tensor_name)
        v_tot, k = sl.get_shape()
        cold_mask = torch.zeros(v_tot, dtype=torch.bool)
        cold_mask[cold_idx_cpu.long()] = True

        # Assemble cold rows in BF16 (215552 * 2560 * 2 B = 1.10 GB transient on CPU)
        w_cold = torch.empty((n_cold, k), dtype=torch.bfloat16, device="cpu")
        pos = 0
        block_rows = 8192
        for r0 in range(0, v_tot, block_rows):
            r1 = min(v_tot, r0 + block_rows)
            m_blk = cold_mask[r0:r1]
            cnt = int(m_blk.sum().item())
            if cnt == 0:
                continue
            chunk = sl[r0:r1, :]
            w_cold[pos : pos + cnt] = chunk[m_blk]
            pos += cnt
        assert pos == n_cold, f"Expected {n_cold} cold rows, got {pos}"
    t_read = time.time() - t0

    t1 = time.time()
    signs_cpu = build_rht_signs(rht_dim, seed=seed)
    cdev = torch.device(device) if str(device).startswith("cuda") else torch.device("cpu")
    if mode == "nvfp4":
        wq, bs, gs = quantize_nvfp4_mse(
            w_cold, chunk_rows=4096, rht_signs=signs_cpu, compute_device=cdev
        )
        blob_cpu = {"mode": mode, "wq": wq, "bs": bs, "gs": gs}
    else:
        wq, e8 = quantize_mxfp4_mse(
            w_cold, chunk_rows=4096, rht_signs=signs_cpu, compute_device=cdev
        )
        blob_cpu = {"mode": mode, "wq": wq, "e8": e8}
    del w_cold
    t_pack = time.time() - t1

    os.makedirs(H22_CACHE_DIR, exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    torch.save(blob_cpu, tmp)
    os.replace(tmp, path)
    logger.info(
        "H22 target lm_head (%s): packed %d cold rows from BF16 in %.2fs (read %.2fs) -> %s",
        mode,
        n_cold,
        t_pack,
        t_read,
        os.path.basename(path),
    )
    return {k_: (v.to(device) if isinstance(v, torch.Tensor) else v) for k_, v in blob_cpu.items()}


class H22HybridLMHeadLinearMethod:
    """H22 Hybrid Target LM Head: hot-32K bit-exact FP8 + cold-216K RHT-256 4-bit (NVFP4/MXFP4)."""

    def __init__(self, mode: str = "nvfp4", vocab_size: int = 248320):
        self.mode = mode
        self.vocab_size = vocab_size
        self.name = f"h22_{mode}_lm_head"

    @staticmethod
    def _ok(layer, x: torch.Tensor) -> bool:
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import _m_limit

        return (
            hasattr(layer, "h22_hot_w")
            and x.dim() == 2
            and x.shape[0] <= min(_m_limit(), 64)
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.stride(1) == 1
        )

    def _run_fast_into(self, layer, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        from sglang.srt.layers.quantization.rht_4bit_gemv import (
            rht_forward,
            w4a16_mxfp4_gemv,
            w4a16_nvfp4_gemv_indexed,
            w8a16_gemv_indexed,
        )

        side = getattr(layer, "_h22_stream", None) if _HB_1K_H22_OPT else None
        if side is not None:
            cur = torch.cuda.current_stream(x.device)
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                w8a16_gemv_indexed(
                    x, layer.h22_hot_w, layer.h22_hot_scale, out, layer.h22_hot_idx
                )
            x_rot = rht_forward(x, layer.h22_rht_signs)
        else:
            x_rot = rht_forward(x, layer.h22_rht_signs)
            w8a16_gemv_indexed(
                x, layer.h22_hot_w, layer.h22_hot_scale, out, layer.h22_hot_idx
            )
        cold_cfg = getattr(layer, "h22_cold_cfg", None)
        if callable(cold_cfg):
            cold_cfg = cold_cfg(x.shape[0], out.dtype)
        if self.mode == "nvfp4":
            w4a16_nvfp4_gemv_indexed(
                x_rot,
                layer.h22_cold_wq,
                layer.h22_cold_bs,
                layer.h22_cold_gs,
                out,
                layer.h22_cold_idx,
                cfg=cold_cfg,
            )
        else:
            w4a16_mxfp4_gemv(
                x_rot,
                layer.h22_cold_wq,
                layer.h22_cold_e8,
                out=out,
                row_idx=layer.h22_cold_idx,
                cfg=cold_cfg,
            )
        if side is not None:
            cur.wait_stream(side)
        return out

    def apply_into(
        self,
        layer,
        x: torch.Tensor,
        out: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if bias is not None:
            return None
        if (
            tuple(out.shape) != (x.shape[0], self.vocab_size)
            or out.dtype not in (torch.bfloat16, torch.float32)
            or out.device != x.device
            or out.stride(1) != 1
        ):
            return None
        if self._ok(layer, x):
            return self._run_fast_into(layer, x, out)
        # Chunked direct-into path for M in (32, _CHUNK_M_MAX] (e.g. CONC=32 verify M=34..64):
        # avoids allocating a 32 MB intermediate bf16 logits buffer and extra copy.
        if (
            hasattr(layer, "h22_hot_w")
            and x.dim() == 2
            and 0 < x.shape[0] <= _CHUNK_M_MAX
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and x.stride(1) == 1
        ):
            from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import _m_limit

            m = x.shape[0]
            chunk = max(16, min(_m_limit(), 64))
            for m0 in range(0, m, chunk):
                m1 = min(m, m0 + chunk)
                self._run_fast_into(layer, x[m0:m1], out[m0:m1])
            return out
        return None

    def apply(
        self, layer, x: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self._ok(layer, x):
            y = torch.empty((x.shape[0], self.vocab_size), dtype=torch.bfloat16, device=x.device)
            self._run_fast_into(layer, x, y)
        else:
            y = self._wide_m(layer, x)
        if bias is not None:
            y = y + bias
        return y

    def _wide_m(self, layer, x: torch.Tensor) -> torch.Tensor:
        from sglang.srt.layers.quantization.rht_4bit_gemv import (
            dequantize_mxfp4_bf16,
            rht_forward,
        )
        from sglang.srt.layers.quantization.w4a16_nvfp4_gemv import dequantize_nvfp4_bf16

        M = x.shape[0]
        y = torch.empty((M, self.vocab_size), dtype=torch.bfloat16, device=x.device)
        if M <= _CHUNK_M_MAX and x.dtype == torch.bfloat16 and x.is_cuda:
            for m0 in range(0, M, 32):
                m1 = min(M, m0 + 32)
                self._run_fast_into(layer, x[m0:m1], y[m0:m1])
            return y

        # Large-M prefill (never CUDA-graph captured)
        xb = x.to(torch.bfloat16)
        w_hot_bf16 = (layer.h22_hot_w.to(torch.float32) * layer.h22_hot_scale[:, None]).to(torch.bfloat16)
        y_hot = torch.mm(xb, w_hot_bf16.t())
        y.index_copy_(1, layer.h22_hot_idx.long(), y_hot)
        del w_hot_bf16, y_hot

        x_rot = rht_forward(xb, layer.h22_rht_signs)
        n_cold = layer.h22_cold_wq.shape[0]
        for r0 in range(0, n_cold, _FALLBACK_ROW_CHUNK):
            r1 = min(n_cold, r0 + _FALLBACK_ROW_CHUNK)
            if self.mode == "nvfp4":
                w_blk = dequantize_nvfp4_bf16(
                    layer.h22_cold_wq[r0:r1], layer.h22_cold_bs[r0:r1], layer.h22_cold_gs
                )
            else:
                w_blk = dequantize_mxfp4_bf16(
                    layer.h22_cold_wq[r0:r1], layer.h22_cold_e8[r0:r1]
                )
            y_blk = torch.mm(x_rot, w_blk.t())
            y.index_copy_(1, layer.h22_cold_idx[r0:r1].long(), y_blk)
            del w_blk, y_blk
        return y


# ---------------------------------------------------------------------------
# N1 stage C + D4-Selective + Pillar 2 RHT-4bit: dense projections (BF16 -> 4-bit in-place)
# ---------------------------------------------------------------------------
#
# Packed inside `Fp8LinearMethod.process_weights_after_loading`, *before* FP8 quantises,
# so we quantise straight from the true BF16 fused tensor (no double-quantisation) and
# save VRAM by replacing the 1.0 B/el FP8 weight with 0.5625 B/el NVFP4 (or 0.53125 B/el MXFP4).

_DENSE_NVFP4_ALIASES = {
    # Gated winner (strict gsm8k200 197/200 net=+0, 200/200 agreement, +96K KV tokens):
    # input projections (gdn_qkvz, attn_qkv) + draft-only mtp_attn; keeps residual-write
    # output projections (gdn_out, attn_o) in FP8 with fused gated RMSNorm.
    "d4": ("gdn_qkvz", "attn_qkv", "mtp_attn"),
    "d4_all": ("gdn_qkvz", "gdn_out", "attn_o", "attn_qkv", "mtp_attn"),
    "d4_rht": ("gdn_qkvz", "gdn_out", "attn_o", "attn_qkv", "mtp_attn"),
    "d4_out": ("gdn_qkvz", "gdn_out", "attn_o", "attn_qkv", "mtp_attn"),
}


def _dense_nvfp4_spec():
    """Return set of active dense NVFP4 categories from env vars."""
    def on(name):
        return os.environ.get(name, "0").lower() in ("1", "true", "yes", "on")

    cats = set()
    if on("SGLANG_LINEAR_ATTN_NVFP4"):
        cats.add("gdn_qkvz")
    if on("SGLANG_ATTN_NVFP4"):
        cats.add("attn_qkv")
    raw = os.environ.get("SGLANG_DENSE_NVFP4", "").strip()
    if raw and raw not in ("0", "false", "off", "none"):
        for tok in raw.split(","):
            t = tok.strip().lower()
            if not t:
                continue
            if t in _DENSE_NVFP4_ALIASES:
                cats.update(_DENSE_NVFP4_ALIASES[t])
            else:
                cats.add(t)
    return frozenset(cats)


def _match_dense_nvfp4(prefix: str, cats: frozenset) -> bool:
    parts = tuple(p for p in prefix.split(".") if p)
    if not parts:
        return False
    is_mtp = "mtp" in parts
    if is_mtp:
        if "mtp_attn" in cats and len(parts) >= 2 and parts[-2] == "self_attn" and parts[-1] in ("qkv_proj", "o_proj"):
            return True
        return False
    if len(parts) >= 2 and parts[-2] == "linear_attn":
        if parts[-1] == "in_proj_qkvz" and "gdn_qkvz" in cats:
            return True
        if parts[-1] == "out_proj" and "gdn_out" in cats:
            return True
    elif len(parts) >= 2 and parts[-2] == "self_attn":
        if parts[-1] == "qkv_proj" and "attn_qkv" in cats:
            return True
        if parts[-1] == "o_proj" and "attn_o" in cats:
            return True
    return False


def _env_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _dense_rht_dim(prefix: str) -> int:
    """Return RHT block dim (0, 128, or 256) for `prefix` under SGLANG_DENSE_RHT."""
    raw = os.environ.get("SGLANG_DENSE_RHT", "0").strip().lower()
    if raw in ("", "0", "false", "off", "none"):
        return 0
    parts = tuple(p for p in prefix.split(".") if p)
    if "mtp" in parts:
        return 0
    is_gdn_out = len(parts) >= 2 and parts[-2] == "linear_attn" and parts[-1] == "out_proj"
    is_attn_o = len(parts) >= 2 and parts[-2] == "self_attn" and parts[-1] == "o_proj"
    if not (is_gdn_out or is_attn_o):
        return 0
    if is_attn_o:
        return 256  # Matches QSA head_dim=256 in fused_sigmoid_mul_rht256
    # gdn_out: 128 or 256 (default 256 unless fused_128 / 2k_128 / SGLANG_DENSE_RHT=128)
    gdn_mode = os.environ.get("SGLANG_DENSE_RHT_GDN_MODE", "auto").strip().lower()
    if gdn_mode == "fused_norht":
        return 0
    if gdn_mode in ("fused_128", "2k_128") or raw == "128":
        return 128
    return 256


# ---------------------------------------------------------------------------
# Atomic on-disk bundle cache for dense 4-bit packed weights (d4 / d4_rht)
# ---------------------------------------------------------------------------
#
# Mirrors H22's atomic cache pattern: a single safetensors bundle per
# (model_dir, scope, shard signatures, dense/RHT/MSE config, TP rank), read
# via multi-threaded O_DIRECT into one page-aligned buffer (~0.15s for 96
# target layers vs ~3.5s online MSE+RHT-256 quantization) and written
# atomically via temp file + fsync + os.replace on miss.

_ALPHAS_NV4_MSE = (0.68, 0.74, 0.80, 0.86, 0.92, 0.98, 1.02)
_DENSE_CACHE_FORMAT_VERSION = "d4_bundle_v1"
_DENSE_CACHE_ALIGN = 4096
_DENSE_ST_DTYPES = {
    "U8": torch.uint8,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
}
_dense_cache_tls = threading.local()


def _dense_cache_dir() -> str:
    env_dir = os.environ.get("SGLANG_DENSE_NVFP4_CACHE_DIR", "").strip()
    if env_dir:
        return env_dir
    return os.path.join(os.path.dirname(CACHE_DIR), "d4_rht")


def _dense_cache_enabled() -> bool:
    return _env_on("SGLANG_DENSE_NVFP4_CACHE", "1")


def _dense_tp_info() -> Tuple[int, int]:
    try:
        from sglang.srt.runtime_context import get_parallel

        p = get_parallel()
        return int(p.tp_size), int(p.tp_rank)
    except Exception:
        pass
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_world_size()), int(torch.distributed.get_rank())
    except Exception:
        pass
    return 1, 0


def _collect_dense_shard_paths(
    model_dir: str, shard_paths: Optional[Sequence[str]] = None
) -> Tuple[str, ...]:
    """Return sorted checkpoint shard paths whose stats determine dense weights."""
    paths = []
    if shard_paths:
        for p in shard_paths:
            if p and os.path.exists(p):
                paths.append(p)
    if not paths and os.path.isdir(model_dir):
        all_st = sorted(
            os.path.join(model_dir, f)
            for f in os.listdir(model_dir)
            if f.endswith(".safetensors")
        )
        # Skip MoE expert and PLE shards when dense BF16 shards are separate, so
        # refreshing MoE/PLE shards does not needlessly invalidate the dense cache.
        dense_st = [
            p
            for p in all_st
            if "-experts-" not in os.path.basename(p)
            and not os.path.basename(p).startswith("model-plefp8-")
        ]
        paths = dense_st if dense_st else all_st
    return tuple(sorted(set(paths)))


def _dense_shard_sig(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.basename(path)}:{os.path.realpath(path)}:{st.st_size}:{st.st_mtime_ns}"


def dense_cache_key(
    model_dir: str,
    scope: str,
    cats: frozenset,
    shard_paths: Optional[Sequence[str]] = None,
) -> str:
    """Compute staleness-proof SHA256 cache key for packed dense 4-bit weights."""
    use_mse = _env_on("SGLANG_DENSE_NVFP4_MSE", "0")
    use_mxfp4 = _env_on("SGLANG_DENSE_MXFP4", "0")
    rht_raw = os.environ.get("SGLANG_DENSE_RHT", "0").strip().lower()
    rht_gdn_mode = os.environ.get("SGLANG_DENSE_RHT_GDN_MODE", "auto").strip().lower()
    tp_size, tp_rank = _dense_tp_info()

    sigs = [_dense_shard_sig(p) for p in _collect_dense_shard_paths(model_dir, shard_paths)]
    idx = _index_path(model_dir)
    idx_sig = _dense_shard_sig(idx) if idx is not None else "no_index"

    parts = [
        _DENSE_CACHE_FORMAT_VERSION,
        os.path.realpath(model_dir),
        scope,
        idx_sig,
        ";".join(sigs),
        ",".join(sorted(cats)),
        f"mse={int(use_mse)}",
        f"mxfp4={int(use_mxfp4)}",
        f"rht={rht_raw}",
        f"gdn_mode={rht_gdn_mode}",
        f"alphas={_ALPHAS_NV4_MSE if use_mse else (1.0,)}",
        "rht_seed=20261201",
        f"tp={tp_size}:{tp_rank}",
    ]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:32]


def _read_file_to_mmap(path: str, *, allow_zerocopy: bool = True) -> Tuple[mmap.mmap, int, bool]:
    """Read `path` into one page-aligned anonymous mmap via buffered page-cache or 4-thread O_DIRECT."""
    from concurrent.futures import ThreadPoolExecutor
    from sglang.srt.model_loader.boot_fast_utils import should_use_page_cache_reads

    size = os.path.getsize(path)
    if size <= 8:
        raise ValueError(f"dense cache file too small: {size}")
    aligned = (size + _DENSE_CACHE_ALIGN - 1) // _DENSE_CACHE_ALIGN * _DENSE_CACHE_ALIGN
    use_page_cache = should_use_page_cache_reads("SGLANG_DENSE_CACHE_PAGE_CACHE")
    use_zerocopy = (
        allow_zerocopy
        and use_page_cache
        and os.environ.get("SGLANG_FAST_FRONT") == "1"
        and os.environ.get("SGLANG_DENSE_CACHE_ZEROCOPY_MMAP", "1").strip().lower()
        not in ("0", "false", "no", "off")
    )
    if use_zerocopy:
        fd = os.open(path, os.O_RDONLY)
        try:
            mm = mmap.mmap(
                fd, size, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE
            )
            try:
                mm.madvise(mmap.MADV_SEQUENTIAL)
                if hasattr(mmap, "MADV_WILLNEED"):
                    mm.madvise(mmap.MADV_WILLNEED)
            except OSError:
                pass
            return mm, size, False
        finally:
            os.close(fd)

    direct = (
        not use_page_cache
        and hasattr(os, "O_DIRECT")
        and hasattr(os, "preadv")
        and sys.byteorder == "little"
    )
    fd = -1
    if direct:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        except OSError:
            direct = False
    if fd < 0:
        fd = os.open(path, os.O_RDONLY)

    mm = mmap.mmap(-1, aligned)
    try:
        chunk = 32 << 20
        n_chunks = (aligned + chunk - 1) // chunk
        threads = min(4, max(1, n_chunks)) if size >= (16 << 20) else 1

        def _read_one(off: int, length: int) -> None:
            needed = min(length, size - off)
            pos = 0
            read_end = off + (length if direct else needed)
            with memoryview(mm) as mv:
                while pos < needed:
                    with mv[off + pos : read_end] as sub:
                        n = os.preadv(fd, [sub], off + pos)
                    if n <= 0:
                        raise EOFError("short read from dense cache")
                    pos += n

        def _run_read() -> None:
            jobs = [(off, min(chunk, aligned - off)) for off in range(0, aligned, chunk)]
            if threads <= 1:
                for off, length in jobs:
                    _read_one(off, length)
            else:
                with ThreadPoolExecutor(max_workers=threads) as ex:
                    futs = [ex.submit(_read_one, off, length) for off, length in jobs]
                    for f in futs:
                        f.result()

        try:
            _run_read()
        except OSError:
            if not direct:
                raise
            os.close(fd)
            fd = os.open(path, os.O_RDONLY)
            direct = False
            _run_read()
        return mm, size, direct
    except BaseException:
        mm.close()
        raise
    finally:
        os.close(fd)


class _DenseCacheBundle:
    """Per-load bundle state managing lazy O_DIRECT load on hit or atomic save on miss."""

    def __init__(self, model_dir: str, scope: str, cats: frozenset, shard_paths=None):
        self.model_dir = model_dir
        self.scope = scope
        self.cats = cats
        self.key = dense_cache_key(model_dir, scope, cats, shard_paths)
        self.cache_dir = _dense_cache_dir()
        self.path = os.path.join(self.cache_dir, f"d4_{scope}.{self.key}.safetensors")
        self.loaded = False
        self.load_failed = False
        self.direct = False
        self._mm: Optional[mmap.mmap] = None
        self._views: Dict[str, torch.Tensor] = {}
        self._meta: Dict[str, str] = {}
        self._save_tensors: Dict[str, torch.Tensor] = {}
        self._save_meta: Dict[str, str] = {
            "format_version": _DENSE_CACHE_FORMAT_VERSION,
            "cache_key": self.key,
            "scope": scope,
            "cats": ",".join(sorted(cats)),
        }
        self.dirty = False
        self.hits = 0
        self.misses = 0
        self.hit_bytes = 0
        self.miss_bytes = 0
        self.t_io = 0.0
        self.t_h2d = 0.0
        self.t_pack = 0.0
        self._load_lock = threading.Lock()
        self._preload_thread: Optional[threading.Thread] = None

    def peek_verified_header(self) -> Optional[Tuple[Dict[str, str], Dict[str, dict]]]:
        """Read only the safetensors JSON header (<1 ms) and verify cache_key."""
        if not os.path.isfile(self.path):
            return None
        try:
            size = os.path.getsize(self.path)
            if size <= 8:
                return None
            with open(self.path, "rb") as fh:
                (hlen,) = struct.unpack("<Q", fh.read(8))
                if hlen <= 0 or 8 + hlen > size:
                    return None
                header = json.loads(fh.read(hlen))
            meta = header.pop("__metadata__", None) or {}
            if (
                meta.get("format_version") != _DENSE_CACHE_FORMAT_VERSION
                or meta.get("cache_key") != self.key
            ):
                return None
            return meta, header
        except Exception:
            return None

    def cached_skip_checkpoint_keys(self, model: torch.nn.Module) -> set:
        """Return checkpoint .weight keys safely skipped because this bundle has a verified hit.

        Only skips exact linear `.weight` keys whose corresponding target modules
        match `_match_dense_nvfp4`, have non-unquantized quant_method, and have
        verified metadata + tensor shapes in the on-disk bundle header.
        """
        peeked = self.peek_verified_header()
        if peeked is None:
            return set()
        meta, header = peeked
        use_mxfp4_env = _env_on("SGLANG_DENSE_MXFP4", "0")
        skip_keys: set = set()
        for _, layer in model.named_modules():
            prefix = getattr(layer, "prefix", "") or ""
            if not prefix or not _match_dense_nvfp4(prefix, self.cats):
                continue
            qm = getattr(layer, "quant_method", None)
            if qm is None or type(qm).__name__ == "UnquantizedLinearMethod":
                continue
            w = getattr(layer, "weight", None)
            if w is None or w.dim() != 2 or w.dtype not in (torch.bfloat16, torch.float16):
                continue
            n, k = int(w.shape[0]), int(w.shape[1])
            if k % FP4_SCALE_BLOCK:
                continue
            rht_dim = _dense_rht_dim(prefix)
            eff_rht_dim = rht_dim if (rht_dim > 0 and k % rht_dim == 0) else 0
            parts = tuple(p for p in prefix.split(".") if p)
            is_out_proj = (
                "mtp" not in parts
                and len(parts) >= 2
                and (
                    (parts[-2] == "linear_attn" and parts[-1] == "out_proj")
                    or (parts[-2] == "self_attn" and parts[-1] == "o_proj")
                )
            )
            use_mxfp4 = use_mxfp4_env and is_out_proj and (k % 32 == 0)
            if use_mxfp4:
                if meta.get(f"cfg.{prefix}") != f"mxfp4:{eff_rht_dim}":
                    continue
                wq_info = header.get(f"{prefix}.wq")
                e8_info = header.get(f"{prefix}.e8")
                if (
                    wq_info is None
                    or e8_info is None
                    or tuple(wq_info.get("shape", ())) != (n, k // 2)
                    or tuple(e8_info.get("shape", ())) != (n, k // 32)
                ):
                    continue
            else:
                if meta.get(f"cfg.{prefix}") != f"nvfp4:{eff_rht_dim}":
                    continue
                wq_info = header.get(f"{prefix}.wq")
                bs_info = header.get(f"{prefix}.bs")
                gs_info = header.get(f"{prefix}.gs")
                if (
                    wq_info is None
                    or bs_info is None
                    or gs_info is None
                    or tuple(wq_info.get("shape", ())) != (n, k // 2)
                    or tuple(bs_info.get("shape", ())) != (n, k // FP4_SCALE_BLOCK)
                    or tuple(gs_info.get("shape", ())) != (1,)
                ):
                    continue
            # Map fused module prefix -> exact checkpoint .weight key(s) only.
            if prefix.endswith(".self_attn.qkv_proj"):
                base = prefix[: -len("qkv_proj")]
                skip_keys.add(base + "q_proj.weight")
                skip_keys.add(base + "k_proj.weight")
                skip_keys.add(base + "v_proj.weight")
                skip_keys.add(prefix + ".weight")
            elif prefix.endswith(".linear_attn.in_proj_qkvz"):
                base = prefix[: -len("in_proj_qkvz")]
                skip_keys.add(base + "in_proj_qkv.weight")
                skip_keys.add(base + "in_proj_z.weight")
                skip_keys.add(prefix + ".weight")
            else:
                skip_keys.add(prefix + ".weight")
        return skip_keys

    def start_async_preload(self) -> None:
        """Read the on-disk bundle into memory in a background thread."""
        if self.loaded or self.load_failed or self._preload_thread is not None:
            return
        if not os.path.isfile(self.path):
            return
        t = threading.Thread(
            target=self._ensure_loaded,
            name=f"sglang-d4-preload-{self.scope}",
            daemon=True,
        )
        self._preload_thread = t
        t.start()

    def _ensure_loaded(self) -> None:
        if self.loaded or self.load_failed:
            return
        with self._load_lock:
            if self.loaded or self.load_failed:
                return
            if not os.path.isfile(self.path):
                self.load_failed = True
                return
            t0 = time.perf_counter()
            mm = None
            try:
                mm, size, direct = _read_file_to_mmap(self.path)
                (hlen,) = struct.unpack("<Q", mm[:8])
                base = 8 + hlen
                if hlen <= 0 or base > size:
                    raise ValueError("invalid safetensors header length")
                header = json.loads(bytes(mm[8:base]))
                meta = header.pop("__metadata__", None) or {}
                if (
                    meta.get("format_version") != _DENSE_CACHE_FORMAT_VERSION
                    or meta.get("cache_key") != self.key
                ):
                    raise ValueError("dense cache metadata mismatch")
                views: Dict[str, torch.Tensor] = {}
                for name, info in header.items():
                    dtype = _DENSE_ST_DTYPES.get(info["dtype"])
                    if dtype is None:
                        raise ValueError(f"unsupported dtype {info['dtype']} in dense cache")
                    s, e = info["data_offsets"]
                    if s < 0 or e < s or base + e > size:
                        raise ValueError(f"out-of-bounds tensor {name} in dense cache")
                    count = (e - s) // dtype.itemsize
                    views[name] = torch.frombuffer(
                        mm, dtype=dtype, count=count, offset=base + s
                    ).reshape(info["shape"])
                self._mm = mm
                self._views = views
                self._meta = meta
                self.direct = direct
                self.loaded = True
                self.t_io = time.perf_counter() - t0
            except Exception as exc:
                self._views.clear()
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
                self.load_failed = True
                logger.warning(
                    "DENSE_NVFP4 cache unreadable (%s), falling back to online pack: %s",
                    os.path.basename(self.path),
                    exc,
                )

    def try_get_nvfp4(
        self, prefix: str, shape: Tuple[int, int], eff_rht_dim: int, device: torch.device
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        self._ensure_loaded()
        if not self.loaded:
            return None
        if self._meta.get(f"cfg.{prefix}") != f"nvfp4:{eff_rht_dim}":
            return None
        wq_cpu = self._views.get(f"{prefix}.wq")
        bs_cpu = self._views.get(f"{prefix}.bs")
        gs_cpu = self._views.get(f"{prefix}.gs")
        if wq_cpu is None or bs_cpu is None or gs_cpu is None:
            return None
        n, k = shape
        if (
            tuple(wq_cpu.shape) != (n, k // 2)
            or tuple(bs_cpu.shape) != (n, k // FP4_SCALE_BLOCK)
            or tuple(gs_cpu.shape) != (1,)
        ):
            return None
        t0 = time.perf_counter()
        copy_cpu = device.type == "cpu"
        wq = wq_cpu.to(device=device, copy=copy_cpu)
        bs = bs_cpu.to(device=device, copy=copy_cpu)
        gs = gs_cpu.to(device=device, copy=copy_cpu)
        self.t_h2d += time.perf_counter() - t0
        self.hits += 1
        self.hit_bytes += wq.numel() * wq.element_size() + bs.numel() * bs.element_size() + gs.numel() * gs.element_size()
        return wq, bs, gs

    def try_get_mxfp4(
        self, prefix: str, shape: Tuple[int, int], eff_rht_dim: int, device: torch.device
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        self._ensure_loaded()
        if not self.loaded:
            return None
        if self._meta.get(f"cfg.{prefix}") != f"mxfp4:{eff_rht_dim}":
            return None
        wq_cpu = self._views.get(f"{prefix}.wq")
        e8_cpu = self._views.get(f"{prefix}.e8")
        if wq_cpu is None or e8_cpu is None:
            return None
        n, k = shape
        if tuple(wq_cpu.shape) != (n, k // 2) or tuple(e8_cpu.shape) != (n, k // 32):
            return None
        t0 = time.perf_counter()
        copy_cpu = device.type == "cpu"
        wq = wq_cpu.to(device=device, copy=copy_cpu)
        e8 = e8_cpu.to(device=device, copy=copy_cpu)
        self.t_h2d += time.perf_counter() - t0
        self.hits += 1
        self.hit_bytes += wq.numel() * wq.element_size() + e8.numel() * e8.element_size()
        return wq, e8

    def record_nvfp4(
        self, prefix: str, eff_rht_dim: int, wq: torch.Tensor, bs: torch.Tensor, gs: torch.Tensor, pack_s: float
    ) -> None:
        self.dirty = True
        self.misses += 1
        self.t_pack += pack_s
        self.miss_bytes += wq.numel() * wq.element_size() + bs.numel() * bs.element_size() + gs.numel() * gs.element_size()
        self._save_tensors[f"{prefix}.wq"] = wq.detach().to("cpu", copy=True).contiguous()
        self._save_tensors[f"{prefix}.bs"] = bs.detach().to("cpu", copy=True).contiguous()
        self._save_tensors[f"{prefix}.gs"] = gs.detach().to("cpu", copy=True).contiguous()
        self._save_meta[f"cfg.{prefix}"] = f"nvfp4:{eff_rht_dim}"

    def record_mxfp4(
        self, prefix: str, eff_rht_dim: int, wq: torch.Tensor, e8: torch.Tensor, pack_s: float
    ) -> None:
        self.dirty = True
        self.misses += 1
        self.t_pack += pack_s
        self.miss_bytes += wq.numel() * wq.element_size() + e8.numel() * e8.element_size()
        self._save_tensors[f"{prefix}.wq"] = wq.detach().to("cpu", copy=True).contiguous()
        self._save_tensors[f"{prefix}.e8"] = e8.detach().to("cpu", copy=True).contiguous()
        self._save_meta[f"cfg.{prefix}"] = f"mxfp4:{eff_rht_dim}"

    def finalize(self, succeeded: bool) -> None:
        try:
            if succeeded and self.dirty and self._save_tensors:
                # Merge any cached entries that hit on a partial rebuild.
                for name, t in self._views.items():
                    if name not in self._save_tensors:
                        self._save_tensors[name] = t.to("cpu", copy=True).contiguous()
                for k, v in self._meta.items():
                    if k.startswith("cfg.") and k not in self._save_meta:
                        self._save_meta[k] = v
                t_save0 = time.perf_counter()
                os.makedirs(self.cache_dir, exist_ok=True)
                tmp = f"{self.path}.tmp.{os.getpid()}.{threading.get_ident()}"
                try:
                    from safetensors.torch import save_file

                    save_file(self._save_tensors, tmp, metadata=self._save_meta)
                    with open(tmp, "rb") as fh:
                        os.fsync(fh.fileno())
                    os.replace(tmp, self.path)
                    t_save = time.perf_counter() - t_save0
                    logger.info(
                        "DENSE_NVFP4 cache MISS -> saved (scope=%s): %d layers (%.1f MB) "
                        "pack=%.3fs save=%.3fs -> %s",
                        self.scope,
                        self.misses + self.hits,
                        (self.miss_bytes + self.hit_bytes) / 1e6,
                        self.t_pack,
                        t_save,
                        os.path.basename(self.path),
                    )
                except Exception as exc:
                    try:
                        if os.path.exists(tmp):
                            os.unlink(tmp)
                    except OSError:
                        pass
                    logger.warning("DENSE_NVFP4 cache save failed (%s): %s", self.path, exc)
            elif succeeded and self.hits > 0 and self.misses == 0:
                logger.info(
                    "DENSE_NVFP4 cache HIT (scope=%s): %d layers (%.1f MB) "
                    "in %.3fs (io=%.3fs, h2d=%.3fs, direct=%s) <- %s",
                    self.scope,
                    self.hits,
                    self.hit_bytes / 1e6,
                    self.t_io + self.t_h2d,
                    self.t_io,
                    self.t_h2d,
                    self.direct,
                    os.path.basename(self.path),
                )
        finally:
            t_pre = getattr(self, "_preload_thread", None)
            if t_pre is not None and t_pre.is_alive():
                t_pre.join(timeout=30.0)
            self._preload_thread = None
            self._save_tensors.clear()
            self._views.clear()
            if self._mm is not None:
                try:
                    self._mm.close()
                except Exception:
                    pass
                self._mm = None


@contextmanager
def dense_nvfp4_cache_scope(
    model_dir: Optional[str],
    scope: str = "target",
    shard_paths: Optional[Sequence[str]] = None,
):
    """Enable atomic disk caching for all `maybe_pack_dense_nvfp4` calls in this scope."""
    cats = _dense_nvfp4_spec()
    if (
        not cats
        or not _dense_cache_enabled()
        or not model_dir
        or not os.path.isdir(model_dir)
    ):
        yield None
        return
    prev = getattr(_dense_cache_tls, "bundle", None)
    bundle = None
    try:
        bundle = _DenseCacheBundle(model_dir, scope, cats, shard_paths=shard_paths)
    except Exception as exc:
        logger.warning("DENSE_NVFP4 cache scope init failed: %s", exc)
        yield None
        return
    _dense_cache_tls.bundle = bundle
    succeeded = False
    try:
        yield bundle
        succeeded = True
    finally:
        _dense_cache_tls.bundle = prev
        bundle.finalize(succeeded)


def maybe_pack_dense_nvfp4(layer) -> bool:
    """Pack `layer` to NVFP4 (or RHT+MXFP4/NVFP4_mse) in place and install GEMV method.

    Called at the top of `Fp8LinearMethod.process_weights_after_loading`, where
    `layer.weight` is still the loaded BF16 tensor.
    """
    cats = _dense_nvfp4_spec()
    if not cats:
        return False
    prefix = getattr(layer, "prefix", "") or ""
    if not prefix:
        if type(layer).__name__ != "ParallelLMHead":
            logger.warning(
                "NVFP4 dense: %s has no .prefix, cannot match it against %s",
                type(layer).__name__, sorted(cats),
            )
        return False
    if not _match_dense_nvfp4(prefix, cats):
        return False
    w = getattr(layer, "weight", None)
    if w is None or w.dim() != 2 or w.dtype not in (torch.bfloat16, torch.float16):
        return False
    if w.shape[1] % FP4_SCALE_BLOCK:
        logger.warning("NVFP4 %s: K=%d not a multiple of 16, leaving FP8", prefix, w.shape[1])
        return False

    from sglang.srt.layers.quantization.w8a16_gemv import prealloc

    use_mse = _env_on("SGLANG_DENSE_NVFP4_MSE", "0")
    rht_dim = _dense_rht_dim(prefix)
    parts = tuple(p for p in prefix.split(".") if p)
    is_out_proj = (
        "mtp" not in parts
        and len(parts) >= 2
        and (
            (parts[-2] == "linear_attn" and parts[-1] == "out_proj")
            or (parts[-2] == "self_attn" and parts[-1] == "o_proj")
        )
    )
    use_mxfp4 = _env_on("SGLANG_DENSE_MXFP4", "0") and is_out_proj and (w.shape[1] % 32 == 0)

    rht_signs = None
    eff_rht_dim = 0
    if rht_dim > 0 and w.shape[1] % rht_dim == 0:
        from sglang.srt.layers.quantization.rht_4bit_gemv import (
            get_rht_matrix_t_bf16,
            get_rht_signs,
        )

        eff_rht_dim = rht_dim
        rht_signs = get_rht_signs(rht_dim, w.device)
        layer._rht_signs = rht_signs
        if parts[-2] == "self_attn" and parts[-1] == "o_proj" and rht_dim == 256:
            layer._rht_signs_256 = rht_signs
        if parts[-2] == "linear_attn" and parts[-1] == "out_proj":
            gdn_mode = os.environ.get("SGLANG_DENSE_RHT_GDN_MODE", "auto").strip().lower()
            if gdn_mode == "auto":
                gdn_mode = "2k_128" if rht_dim == 128 else "2k_256"
            layer._rht_gdn_mode = gdn_mode
            if gdn_mode == "fused_128":
                layer._rht_mat_t_bf16 = get_rht_matrix_t_bf16(128, w.device)

    bundle: Optional[_DenseCacheBundle] = getattr(_dense_cache_tls, "bundle", None)
    w_shape = (int(w.shape[0]), int(w.shape[1]))

    if use_mxfp4:
        cached = (
            bundle.try_get_mxfp4(prefix, w_shape, eff_rht_dim, w.device)
            if bundle is not None
            else None
        )
        if cached is not None:
            wq, e8 = cached
            cache_hit = True
        else:
            from sglang.srt.layers.quantization.rht_4bit_gemv import quantize_mxfp4_mse

            t_p0 = time.perf_counter()
            shifts = (-1.0, 0.0, 1.0) if use_mse else (0.0,)
            wq, e8 = quantize_mxfp4_mse(w.data, shifts=shifts, rht_signs=rht_signs)
            if bundle is not None:
                bundle.record_mxfp4(prefix, eff_rht_dim, wq, e8, time.perf_counter() - t_p0)
            cache_hit = False
        prealloc(wq.device)
        MXFP4DenseLinearMethod.attach(layer, wq, e8)
        try:
            del layer.weight
        except AttributeError:
            pass
        layer.weight = wq
        layer.weight_scale = None
        layer.input_scale = None
        layer.quant_method = MXFP4DenseLinearMethod(prefix)
        logger.info(
            "DENSE_MXFP4 packed %s %s (rht=%d, mse=%d, cache=%s, cats=%s)",
            prefix, tuple(wq.shape), eff_rht_dim, int(use_mse), "hit" if cache_hit else "miss", ",".join(sorted(cats)),
        )
        return True

    cached = (
        bundle.try_get_nvfp4(prefix, w_shape, eff_rht_dim, w.device)
        if bundle is not None
        else None
    )
    if cached is not None:
        wq, bs, gscale = cached
        cache_hit = True
    else:
        t_p0 = time.perf_counter()
        if use_mse or rht_signs is not None:
            from sglang.srt.layers.quantization.rht_4bit_gemv import (
                ALPHAS_NV4_MSE,
                quantize_nvfp4_mse,
            )

            alphas = ALPHAS_NV4_MSE if use_mse else (1.0,)
            wq, bs, gscale = quantize_nvfp4_mse(w.data, alphas=alphas, rht_signs=rht_signs)
        else:
            wq, bs, gscale = quantize_nvfp4(w.data)
        if bundle is not None:
            bundle.record_nvfp4(prefix, eff_rht_dim, wq, bs, gscale, time.perf_counter() - t_p0)
        cache_hit = False
    prealloc(wq.device)
    NVFP4DenseLinearMethod.attach(layer, wq, bs, gscale)
    # Attach Blackwell-tuned tile config for [2560, 6144] out_proj / o_proj (~1 us/layer faster)
    is_mtp_o_proj = (
        _HB_1K_DRAFT_MISC_FUSED
        and "mtp" in parts
        and len(parts) >= 2
        and parts[-2] == "self_attn"
        and parts[-1] == "o_proj"
    )
    if is_out_proj and wq.shape == (2560, 3072):
        # For M > 32 (CONC=32 verify M=34..64) or when SGLANG_NVFP4_OUTPROJ_USE_TABLE=1,
        # return None to use _TUNED_PTX table (handles both c=2..8 and CONC=32 M>32 cleanly).
        if _env_on("SGLANG_NVFP4_OUTPROJ_USE_TABLE", "0"):
            layer._gemv_cfg = lambda m: (32, 256, 6, False, 8, 3) if m <= 1 else None
        else:
            layer._gemv_cfg = (
                lambda m: (32, 256, 6, False, 8, 3)
                if m <= 1
                else ((32, 256, 4, True, 4, 3) if m <= 32 else None)
            )
    elif is_mtp_o_proj and wq.shape == (2560, 3072):
        layer._gemv_cfg = (
            lambda m: (16, 256, 4, False, 4, 2)
            if m <= 1
            else ((32, 256, 4, True, 4, 3) if m <= 32 else None)
        )
    try:
        del layer.weight
    except AttributeError:
        pass
    layer.weight = wq
    layer.weight_scale = None
    layer.input_scale = None
    layer.quant_method = NVFP4DenseLinearMethod(prefix)
    logger.info(
        "DENSE_NVFP4 packed %s %s (rht=%d, mse=%d, tuned=%d, cache=%s, cats=%s)",
        prefix, tuple(wq.shape), eff_rht_dim, int(use_mse), int(hasattr(layer, "_gemv_cfg")),
        "hit" if cache_hit else "miss", ",".join(sorted(cats)),
    )
    return True

