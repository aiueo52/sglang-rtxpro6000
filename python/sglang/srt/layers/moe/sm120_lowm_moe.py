# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors

"""SM120 Low-M NVFP4 Fused MoE v2/v3/persistent runner (hb-v4-moe-v2 + hb-v5-4ms-b12x).

Zero-copy in-place reader for ModelOpt NVFP4 weights ([512, 1280, 1280] / [512, 2560, 320])
and CUTLASS 128x4 swizzled E4M3 blockscales, with exact bit-identical VT + P2 + OEA + Q14
batch-consensus routing prologue, SMEM-coalesced linear GDDR7 streaming TC (FC1 + FC2),
and zero-atomic 100% bit-deterministic FP32 finalize.

v5 additions (opt-in via env kill switches; default OFF for strict normal tier isolation):
  - b12x-style Resident 1-Launch Persistent MoE (M=1..8, -144 launches/step, L2 prefetch,
    bit-exact FP32 W4A16 finalize, CUDA-graph-safe auto-resetting epoch barriers).
  - Validated SM120 Native FP4xFP4 OMMA.SF.16864 MoE v3 (M=16..64, dynamic per-token
    scale for 4.4x lower heavy-tail error, bit-deterministic FP32 finalize).

Controlled by environment variables (default OFF for safe opt-in):
  SGLANG_SM120_LOWM_MOE=1              enable fast path for M <= MAX_M
  SGLANG_SM120_LOWM_MOE_MAX_M=64       max token rows handled (default 64, <= 64)
  SGLANG_SM120_LOWM_MOE_VARIANT=0      0=auto (M<=4 0-SMEM GEMV; M=5..64 unified c<=2 GEMV / c>=3 TC)
  SGLANG_SM120_LOWM_MOE_DET=1          1=deterministic FP32 finalize (default 1); 0=atomic bf16x2
  SGLANG_SM120_LOWM_MOE_FP32_OUT=0     1=FP32 atomic accumulation + cast (only if DET=0)
  SGLANG_SM120_LOWM_MOE_SO=<path>      optional prebuilt sm120_lowm_moe.so path
  SGLANG_SM120_MOE_PERSISTENT=0        1=enable b12x resident 1-launch persistent MoE (M<=PERSISTENT_MAX_M)
  SGLANG_SM120_MOE_PERSISTENT_MAX_M=8  max M for persistent 1-launch MoE (1..8)
  SGLANG_SM120_MOE_PERSISTENT_CTAS=0   resident CTAs (0=auto 2*num_sms clamped to max occupancy)
  SGLANG_SM120_MOE_V3=0                1=enable SM120 native FP4xFP4 OMMA.SF.16864 MoE v3 (M>=V3_MIN_M)
  SGLANG_SM120_MOE_V3_MIN_M=16         min M for FP4xFP4 v3 path (default 16; M<=8 stays W4A16)
  SGLANG_SM120_MOE_V3_VARIANT=0        0=dyn-gs c<=2 GEMV/c>=3 TC (default); 2=all-TC; 3=static-gs
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_E = 512
_H = 2560
_I = 640
_TOPK = 10
_MAX_M_HARD = 128

_ENABLED = os.environ.get("SGLANG_SM120_LOWM_MOE", "0").lower() in ("1", "true", "yes", "on")
_MAX_M = min(_MAX_M_HARD, max(0, int(os.environ.get("SGLANG_SM120_LOWM_MOE_MAX_M", "64") or "64")))
_VARIANT = int(os.environ.get("SGLANG_SM120_LOWM_MOE_VARIANT", "0") or "0")
_DET_OUT = os.environ.get("SGLANG_SM120_LOWM_MOE_DET", "1").lower() not in ("0", "false", "no", "off")
_FP32_OUT = os.environ.get("SGLANG_SM120_LOWM_MOE_FP32_OUT", "0").lower() in ("1", "true", "yes", "on")
_OUT_MODE = 2 if _DET_OUT else (1 if _FP32_OUT else 0)
_ENABLE_PDL = os.environ.get("SGLANG_SM120_LOWM_MOE_PDL", os.environ.get("SGLANG_TRITON_PDL", "1")).lower() not in ("0", "false", "no", "off")

_PERSISTENT_ENABLED = os.environ.get("SGLANG_SM120_MOE_PERSISTENT", "0").lower() in (
    "1", "true", "yes", "on"
)
_PERSISTENT_MAX_M = min(8, max(1, int(os.environ.get("SGLANG_SM120_MOE_PERSISTENT_MAX_M", "8") or "8")))
_PERSISTENT_CTAS_OVERRIDE = max(0, int(os.environ.get("SGLANG_SM120_MOE_PERSISTENT_CTAS", "0") or "0"))

_V3_ENABLED = os.environ.get("SGLANG_SM120_MOE_V3", "0").lower() in ("1", "true", "yes", "on")
_V3_MIN_M = min(_MAX_M_HARD, max(1, int(os.environ.get("SGLANG_SM120_MOE_V3_MIN_M", "16") or "16")))
_V3_VARIANT = int(os.environ.get("SGLANG_SM120_MOE_V3_VARIANT", "0") or "0")

_LOCK = threading.RLock()
_EXT = None
_EXT_FAILED = False
_WORKSPACES: dict[torch.device, dict[str, torch.Tensor]] = {}
_PERSISTENT_CTAS_BY_DEV: dict[torch.device, int] = {}
_LOGGED_INIT = False
_LOGGED_SHAPES: set[tuple] = set()


def is_enabled() -> bool:
    return _ENABLED and _MAX_M >= 1


def _jit_cache_so_path() -> Optional[Path]:
    here = Path(__file__).resolve().parent
    src = here / "csrc" / "sm120_lowm_moe.cu"
    if not src.is_file():
        return None
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    cache_dir = Path(
        os.environ.get(
            "SGLANG_JIT_CACHE_DIR",
            os.path.expanduser("~/.cache/sglang/jit"),
        )
    )
    return cache_dir / f"sm120_lowm_moe_sm120a_{py_tag}_{src_hash}.so"


def _find_cuda_home() -> Optional[str]:
    for cand in (
        os.environ.get("CUDA_HOME"),
        str(Path(os.environ["CUDACXX"]).resolve().parent.parent) if os.environ.get("CUDACXX") else None,
        str(Path(shutil.which("nvcc")).resolve().parent.parent) if shutil.which("nvcc") else None,
        "/usr/local/cuda",
    ):
        if cand and (Path(cand) / "bin" / "nvcc").is_file():
            return cand
    return None


def _auto_build_so() -> Optional[Path]:
    here = Path(__file__).resolve().parent
    builder = here / "csrc" / "build_sm120_lowm_moe.py"
    target = _jit_cache_so_path()
    if target is None or not builder.is_file():
        return None
    if target.is_file():
        return target
    cuda_home = _find_cuda_home()
    if not cuda_home:
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target.with_suffix(f".tmp.{os.getpid()}.so")
    try:
        res = subprocess.run(
            [sys.executable, str(builder), "--out", str(tmp_out), "--cuda-home", cuda_home],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not tmp_out.is_file():
            logger.warning(
                "[hb-sm120-lowm-moe] JIT build failed (rc=%s): %s",
                res.returncode,
                (res.stderr or res.stdout)[-400:],
            )
            return None
        os.replace(tmp_out, target)
        return target
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass


def _find_prebuilt_so() -> Optional[Path]:
    env_so = os.environ.get("SGLANG_SM120_LOWM_MOE_SO", "").strip()
    if env_so:
        p = Path(env_so)
        if p.is_file():
            return p
        logger.warning("[hb-sm120-lowm-moe] SGLANG_SM120_LOWM_MOE_SO=%s not found", env_so)
    here = Path(__file__).resolve().parent
    candidates = [
        here / "sm120_lowm_moe.so",
        here / "csrc" / "sm120_lowm_moe.so",
    ]
    jit_so = _jit_cache_so_path()
    if jit_so is not None:
        candidates.append(jit_so)
    for c in candidates:
        if c.is_file():
            return c
    return _auto_build_so()


def _load_ext():
    global _EXT, _EXT_FAILED, _LOGGED_INIT
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    with _LOCK:
        if _EXT is not None:
            return _EXT
        if _EXT_FAILED:
            return None
        try:
            so_path = _find_prebuilt_so()
            if so_path is None:
                raise FileNotFoundError(
                    "sm120_lowm_moe.so not found; set SGLANG_SM120_LOWM_MOE_SO or build csrc/sm120_lowm_moe.cu"
                )
            spec = importlib.util.spec_from_file_location("sm120_lowm_moe", str(so_path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Failed to create import spec for {so_path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            if not _LOGGED_INIT:
                _LOGGED_INIT = True
                print(
                    f"[hb-sm120-lowm-moe] loaded {so_path} | max_m={_MAX_M} variant={_VARIANT} "
                    f"out_mode={_OUT_MODE} det={int(_DET_OUT)} pdl={int(_ENABLE_PDL)} "
                    f"persistent={int(_PERSISTENT_ENABLED)}(max_m={_PERSISTENT_MAX_M}) "
                    f"v3={int(_V3_ENABLED)}(min_m={_V3_MIN_M},var={_V3_VARIANT})",
                    flush=True,
                )
            return _EXT
        except Exception as exc:
            _EXT_FAILED = True
            logger.warning("[hb-sm120-lowm-moe] disabled (load failed): %s", exc)
            return None


def _get_persistent_ctas(device: torch.device, ext=None) -> int:
    dev = torch.device(device)
    cached = _PERSISTENT_CTAS_BY_DEV.get(dev)
    if cached is not None:
        return cached
    if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return max(1, int(torch.cuda.get_device_properties(dev_idx).multi_processor_count))
    with _LOCK:
        if dev not in _PERSISTENT_CTAS_BY_DEV:
            dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
            num_sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
            if ext is not None and hasattr(ext, "query_max_persistent_ctas"):
                max_ctas = int(ext.query_max_persistent_ctas(dev_idx))
            else:
                max_ctas = num_sms
            if _PERSISTENT_CTAS_OVERRIDE > 0:
                ctas = min(_PERSISTENT_CTAS_OVERRIDE, max_ctas)
            else:
                # 2 CTAs/SM (376 on 188-SM RTX PRO 6000) fits co-resident alongside
                # concurrent Shared Expert (1 CTA/SM) on current_stream -> zero deadlock.
                ctas = min(2 * num_sms, max_ctas)
            _PERSISTENT_CTAS_BY_DEV[dev] = max(1, ctas)
    return _PERSISTENT_CTAS_BY_DEV[dev]


def _get_workspace(device: torch.device) -> Optional[dict[str, torch.Tensor]]:
    dev = torch.device(device)
    ws = _WORKSPACES.get(dev)
    if ws is not None:
        return ws
    if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    with _LOCK:
        if dev not in _WORKSPACES:
            # Pre-allocated before CUDA graph capture: ~7.4 MB total
            # (6.25 MB deterministic FP32 slot buf + 315 KB v3 FP4 scratch + 64 B barrier)
            f32_buf = (
                torch.empty((_MAX_M_HARD * _TOPK, _H), dtype=torch.float32, device=dev)
                if _OUT_MODE == 2
                else (
                    torch.zeros((_MAX_M_HARD, _H), dtype=torch.float32, device=dev)
                    if _OUT_MODE == 1
                    else torch.empty((1,), dtype=torch.float32, device=dev)
                )
            )
            _WORKSPACES[dev] = dict(
                ws_int=torch.zeros((8192,), dtype=torch.int32, device=dev),
                ws_w=torch.zeros((_MAX_M_HARD * _TOPK,), dtype=torch.float32, device=dev),
                ws_act=torch.empty((_MAX_M_HARD * _TOPK, _I), dtype=torch.bfloat16, device=dev),
                ws_f32_out=f32_buf,
                ws_barrier=torch.zeros((16,), dtype=torch.int32, device=dev),
                ws_act_fp4=torch.empty((_MAX_M_HARD * _TOPK, _I // 2), dtype=torch.uint8, device=dev),
                ws_act_sf=torch.empty((_MAX_M_HARD * _TOPK, _I // 16), dtype=torch.uint8, device=dev),
                ws_x_fp4=torch.empty((_MAX_M_HARD, _H // 2), dtype=torch.uint8, device=dev),
                ws_x_sf=torch.empty((_MAX_M_HARD, _H // 16), dtype=torch.uint8, device=dev),
                ws_x_inv_gs=torch.empty((_MAX_M_HARD,), dtype=torch.float32, device=dev),
            )
    return _WORKSPACES[dev]


def _prune_params(require_in_prologue: bool = True) -> tuple[float, int, int, int]:
    from sglang.srt.layers.moe import prune_singleton

    if require_in_prologue and not prune_singleton.IN_PROLOGUE:
        return 0.0, 1, 2, 128
    tau = float(
        os.environ.get(
            "FLASHINFER_MOE_PRUNE_SINGLETON_TAU",
            os.environ.get("SGLANG_MOE_PRUNE_SINGLETON_TAU", "0"),
        )
        or "0"
    )
    min_rank = max(
        1,
        int(
            os.environ.get(
                "FLASHINFER_MOE_PRUNE_MIN_RANK",
                os.environ.get("SGLANG_MOE_PRUNE_MIN_RANK", "1"),
            )
            or "1"
        ),
    )
    min_rows = int(
        os.environ.get(
            "FLASHINFER_MOE_PRUNE_MIN_ROWS",
            os.environ.get("SGLANG_MOE_PRUNE_MIN_ROWS", "2"),
        )
        or "2"
    )
    max_rows = int(
        os.environ.get(
            "FLASHINFER_MOE_PRUNE_MAX_ROWS",
            os.environ.get("SGLANG_MOE_PRUNE_MAX_ROWS", "128"),
        )
        or "128"
    )
    return tau, min_rank, min_rows, max_rows


def run_route_only_prune(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    vt_lens: Optional[torch.Tensor] = None,
    oea_k0: Optional[torch.Tensor] = None,
    prune_tau: float = 0.0,
    prune_min_rank: int = 1,
    prune_min_rows: int = 2,
    prune_max_rows: int = 128,
) -> bool:
    """In-place VT tail mask + P2/Q14-LOEA route prune via route_compact_kernel<true, true>."""
    if not topk_ids.is_cuda or topk_ids.ndim != 2 or int(topk_ids.shape[1]) != _TOPK:
        return False
    m = int(topk_ids.shape[0])
    if m < 1 or m > _MAX_M_HARD:
        return False
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        return False
    if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
        return False
    ext = _load_ext()
    if ext is None:
        return False
    ws = _get_workspace(topk_ids.device)
    if ws is None:
        return False
    vt_arg = vt_lens if (vt_lens is not None and vt_lens.is_cuda and vt_lens.dtype == torch.int32) else None
    ext.route_only(
        topk_ids,
        topk_weights,
        ws["ws_int"],
        ws["ws_w"],
        vt_arg,
        oea_k0,
        float(prune_tau),
        int(prune_min_rank),
        int(prune_min_rows),
        int(prune_max_rows),
        _ENABLE_PDL,
        True,
    )
    return True


def run_sm120_lowm_moe_direct(
    *,
    x: torch.Tensor,
    output: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    quant_scales: list[torch.Tensor],
    variant: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Direct SM120 Low-M MoE v2 forward on already-pruned/remapped topk_ids (supports E <= 512, e.g. expert_tier slots)."""
    m = int(x.shape[0])
    if m < 1 or m > _MAX_M_HARD or int(x.shape[1]) != _H:
        return None
    if int(topk_ids.shape[1]) != _TOPK or int(topk_weights.shape[1]) != _TOPK:
        return None
    ne = int(w13_weight.shape[0])
    if ne < 1 or ne > _E:
        return None
    if tuple(w13_weight.shape) != (ne, 2 * _I, _H // 2) or tuple(w2_weight.shape) != (ne, _H, _I // 2):
        return None
    if quant_scales is None or len(quant_scales) != 6:
        return None
    a1_q, w13_sf_swz, g1_alphas, a2_q, w2_sf_swz, g2_alphas = quant_scales
    if (
        a1_q.numel() != 1
        or a2_q.numel() != 1
        or g1_alphas.numel() != ne
        or g2_alphas.numel() != ne
        or a1_q.dtype != torch.float32
        or a2_q.dtype != torch.float32
        or g1_alphas.dtype != torch.float32
        or g2_alphas.dtype != torch.float32
    ):
        return None
    ext = _load_ext()
    if ext is None:
        return None
    ws = _get_workspace(x.device)
    if ws is None:
        return None
    if not x.is_contiguous():
        x = x.contiguous()
    ids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    if not ids_i32.is_contiguous():
        ids_i32 = ids_i32.contiguous()
    w_f32 = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
    if not w_f32.is_contiguous():
        w_f32 = w_f32.contiguous()
    var = _VARIANT if variant is None else int(variant)
    ext.forward(
        x,
        ids_i32,
        w_f32,
        w13_weight,
        w13_sf_swz,
        g1_alphas,
        a1_q,
        w2_weight,
        w2_sf_swz,
        g2_alphas,
        a2_q,
        output,
        ws["ws_int"],
        ws["ws_w"],
        ws["ws_act"],
        ws["ws_f32_out"],
        None,
        None,
        0.0,
        1,
        2,
        128,
        var,
        _OUT_MODE,
        _ENABLE_PDL,
        False,
    )
    return output


def maybe_run_sm120_lowm_moe(
    *,
    x: torch.Tensor,
    x_sf: Optional[torch.Tensor],
    output: torch.Tensor,
    output_dtype: torch.dtype,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    quant_scales: Optional[list[torch.Tensor]],
    quant_info,
    runner_config,
    vt_lens: Optional[torch.Tensor],
    oea_kwargs: dict,
    enable_alltoall: bool,
    policy_kwargs: dict,
) -> Optional[torch.Tensor]:
    """Execute zero-copy SM120 Low-M NVFP4 W4A16 MoE when eligible; return None to fall back to CUTLASS."""
    if not is_enabled():
        return None
    if quant_info.quant_type != "fp4":
        return None
    if quant_info.expert_tier is not None or enable_alltoall:
        return None
    if quant_info.moe_tp_size != 1 or quant_info.moe_ep_size != 1:
        return None

    # Eagerly pre-load extension & workspace on the first non-capturing FP4 MoE call
    # (even if that call is a large prefill M > _MAX_M) so CUDA graph capture never sees a cold workspace.
    capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
    if x.is_cuda and not capturing:
        ext_warm = _load_ext()
        _get_workspace(x.device)
        if _PERSISTENT_ENABLED and ext_warm is not None:
            _get_persistent_ctas(x.device, ext_warm)

    if policy_kwargs:
        return None
    if x_sf is not None or not x.is_cuda or x.dtype != torch.bfloat16 or output_dtype != torch.bfloat16:
        return None
    if not runner_config.is_gated or str(runner_config.activation).lower() not in ("silu", "swiglu"):
        return None

    m = int(x.shape[0])
    if m < 1 or m > _MAX_M or int(x.shape[1]) != _H:
        return None
    if int(topk_ids.shape[1]) != _TOPK or int(topk_weights.shape[1]) != _TOPK:
        return None
    if w13_weight.shape != (_E, 2 * _I, _H // 2) or w2_weight.shape != (_E, _H, _I // 2):
        return None
    if quant_scales is None or len(quant_scales) != 6:
        return None
    if "oea_stats" in oea_kwargs:
        # Delegate to FlashInfer when live OEA stats instrumentation is requested.
        return None

    a1_q, w13_sf_swz, g1_alphas, a2_q, w2_sf_swz, g2_alphas = quant_scales
    if (
        a1_q.numel() != 1
        or a2_q.numel() != 1
        or g1_alphas.numel() != _E
        or g2_alphas.numel() != _E
        or a1_q.dtype != torch.float32
        or a2_q.dtype != torch.float32
        or g1_alphas.dtype != torch.float32
        or g2_alphas.dtype != torch.float32
    ):
        return None

    ext = _load_ext()
    if ext is None:
        return None
    ws = _get_workspace(x.device)
    if ws is None:
        return None

    if not x.is_contiguous():
        x = x.contiguous()
    ids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    if not ids_i32.is_contiguous():
        ids_i32 = ids_i32.contiguous()
    w_f32 = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
    if not w_f32.is_contiguous():
        w_f32 = w_f32.contiguous()

    oea_k0 = oea_kwargs.get("oea_k0", None)
    vt_arg = vt_lens if (vt_lens is not None and vt_lens.is_cuda and vt_lens.dtype == torch.int32) else None
    prune_tau, prune_min_rank, prune_min_rows, prune_max_rows = _prune_params()
    # Match FlashInfer cutlass_fused_moe_kernels.cuh:4873 exactly: when M > 32, singleton
    # pruning only runs if vt_lens is present (fused prologue stops at 32; VT fallback runs up to 64).
    if vt_arg is None and m > 32:
        prune_tau = 0.0

    use_v3 = (
        _V3_ENABLED
        and _OUT_MODE == 2
        and m >= _V3_MIN_M
        and hasattr(ext, "forward_v3")
    )
    use_persistent = (
        not use_v3
        and _PERSISTENT_ENABLED
        and _OUT_MODE == 2
        and m <= _PERSISTENT_MAX_M
        and hasattr(ext, "forward_persistent")
    )
    path_tag = "v3_fp4tc" if use_v3 else ("persistent_1k" if use_persistent else "v2_w4a16")

    key = (m, vt_arg is not None, oea_k0 is not None, capturing, path_tag)
    if key not in _LOGGED_SHAPES:
        _LOGGED_SHAPES.add(key)
        print(
            f"[hb-sm120-lowm-moe] active {path_tag}: M={m} vt={int(vt_arg is not None)} "
            f"oea={int(oea_k0 is not None)} tau={prune_tau} variant={_V3_VARIANT if use_v3 else _VARIANT} "
            f"out_mode={_OUT_MODE} capturing={int(capturing)}",
            flush=True,
        )

    if use_v3:
        ext.forward_v3(
            x,
            ids_i32,
            w_f32,
            w13_weight,
            w13_sf_swz,
            g1_alphas,
            a1_q,
            w2_weight,
            w2_sf_swz,
            g2_alphas,
            a2_q,
            output,
            ws["ws_int"],
            ws["ws_w"],
            ws["ws_act"],
            ws["ws_act_fp4"],
            ws["ws_act_sf"],
            ws["ws_x_fp4"],
            ws["ws_x_sf"],
            ws["ws_x_inv_gs"],
            ws["ws_f32_out"],
            vt_arg,
            oea_k0,
            prune_tau,
            prune_min_rank,
            prune_min_rows,
            prune_max_rows,
            _V3_VARIANT,
            _ENABLE_PDL,
            False,
        )
    elif use_persistent:
        resident_ctas = _get_persistent_ctas(x.device, ext)
        ext.forward_persistent(
            x,
            ids_i32,
            w_f32,
            w13_weight,
            w13_sf_swz,
            g1_alphas,
            a1_q,
            w2_weight,
            w2_sf_swz,
            g2_alphas,
            a2_q,
            output,
            ws["ws_int"],
            ws["ws_w"],
            ws["ws_act"],
            ws["ws_f32_out"],
            ws["ws_barrier"],
            vt_arg,
            oea_k0,
            prune_tau,
            prune_min_rank,
            prune_min_rows,
            prune_max_rows,
            resident_ctas,
            _ENABLE_PDL,
            False,
        )
    else:
        ext.forward(
            x,
            ids_i32,
            w_f32,
            w13_weight,
            w13_sf_swz,
            g1_alphas,
            a1_q,
            w2_weight,
            w2_sf_swz,
            g2_alphas,
            a2_q,
            output,
            ws["ws_int"],
            ws["ws_w"],
            ws["ws_act"],
            ws["ws_f32_out"],
            vt_arg,
            oea_k0,
            prune_tau,
            prune_min_rank,
            prune_min_rows,
            prune_max_rows,
            _VARIANT,
            _OUT_MODE,
            _ENABLE_PDL,
            False,
        )
    return output
