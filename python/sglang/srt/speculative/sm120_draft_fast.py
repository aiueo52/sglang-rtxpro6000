# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""SM120 (Blackwell) Draft-Fast CUDA extension loader & runtime wrappers.

Strictly scoped to the 1-layer MTP draft side (M=1 decode & CUDA 13 WHILE loop).
Controlled by env vars:
  SGLANG_SM120_DRAFT_FAST=1   (master switch for M=1 SM120 draft CUDA kernels)
  SGLANG_DL_WHILE=1           (CUDA 13 native WHILE conditional graph draft loop)
  SGLANG_SM120_DRAFT_PDL=1    (PDL chaining inside draft kernels; default follows SGLANG_PDL)
Individual kernel kill switches (default 1 when SGLANG_SM120_DRAFT_FAST=1):
  SGLANG_SM120_DRAFT_MOE=1
  SGLANG_SM120_DRAFT_ROUTER=1
  SGLANG_SM120_DRAFT_ENTRY=1
  SGLANG_SM120_DRAFT_HC=1
  SGLANG_SM120_DRAFT_QKV=1
  SGLANG_SM120_DRAFT_O=1
  SGLANG_SM120_DRAFT_HEAD=1
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.machinery
import importlib.util
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_EXT = None
_EXT_TRIED = False


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _int_env(name: str, default: int) -> int:
    v = os.environ.get(name, "").strip()
    return int(v) if v else default


SM120_DRAFT_FAST = _flag("SGLANG_SM120_DRAFT_FAST", "0")
DL_WHILE_ENABLED = _flag("SGLANG_DL_WHILE", "0")
SM120_DRAFT_PDL = _flag("SGLANG_SM120_DRAFT_PDL", os.environ.get("SGLANG_TRITON_PDL", "1"))

# Sub-kernel switches (active only when SM120_DRAFT_FAST=1)
# Defaults tuned from live SM120 CUPTI ablations:
#   - MOE (fc1=r4, fc2=red_s5, stream_w=1 L2::evict_first): -316 us (-14.7 us/iter) live
#   - HC (320t reg-only k0 + k1=2 + k2=16 L2::evict_last): 1.76+2.75+2.30 us vs Triton 1.57+2.88+4.06 us
#   - QKV (rpc=32 L2::evict_last) & O (rpc=16 L2::evict_last): beats Triton live (6.72 vs 8.03 us)
#   - ROUTER / ENTRY / HEAD default OFF (Triton FP8 router 4.8us, Triton entry 6.5us, Triton head 13.15us win live)
SM120_DRAFT_MOE = SM120_DRAFT_FAST and _flag("SGLANG_SM120_DRAFT_MOE", "1")
SM120_DRAFT_ROUTER = SM120_DRAFT_FAST and _flag("SGLANG_SM120_DRAFT_ROUTER", "0")
SM120_DRAFT_ENTRY = SM120_DRAFT_FAST and _flag("SGLANG_SM120_DRAFT_ENTRY", "0")
SM120_DRAFT_HC = SM120_DRAFT_FAST and _flag("SGLANG_SM120_DRAFT_HC", "1")
SM120_DRAFT_QKV = SM120_DRAFT_FAST and _flag("SGLANG_SM120_DRAFT_QKV", "1")
SM120_DRAFT_O = SM120_DRAFT_FAST and _flag("SGLANG_SM120_DRAFT_O", "1")
SM120_DRAFT_HEAD = SM120_DRAFT_FAST and _flag("SGLANG_SM120_DRAFT_HEAD", "0")

# Tunable tile/mode defaults (overridable via env; tuned from SM120 live CUPTI)
DRAFT_MOE_FC1_MODE = _int_env("SGLANG_SM120_DRAFT_MOE_FC1_MODE", 1)       # 1=r4 (400 CTAs, 14.6us live vs r8 27.3us)
DRAFT_MOE_FC2_MODE = _int_env("SGLANG_SM120_DRAFT_MOE_FC2_MODE", 4)       # 4=red_s5 (beats Triton 6.85us vs 8.10us live)
DRAFT_MOE_BF16_DOT = _flag("SGLANG_SM120_DRAFT_MOE_BF16_DOT", "1")
DRAFT_MOE_STREAM_W = _flag("SGLANG_SM120_DRAFT_MOE_STREAM_W", "1")        # L2::evict_first: -316us (-14.7us/iter) live
DRAFT_ROUTER_RPC = _int_env("SGLANG_SM120_DRAFT_ROUTER_RPC", 4)           # 4 (if explicitly enabled)
DRAFT_ENTRY_RPC = _int_env("SGLANG_SM120_DRAFT_ENTRY_RPC", 16)            # 16 (SM120 microbench: 9.38us warm / 12.29us cold, fastest)
DRAFT_HC_K1_RPC = _int_env("SGLANG_SM120_DRAFT_HC_K1_RPC", 2)             # 2 (160 CTAs = 1 wave, L2::evict_last)
DRAFT_HC_K2_JPC = _int_env("SGLANG_SM120_DRAFT_HC_K2_JPC", 16)            # 16 (160 CTAs = 1 wave, 2.30us live vs Triton 4.06us)
DRAFT_QKV_RPC = _int_env("SGLANG_SM120_DRAFT_QKV_RPC", 32)                # 32 (SM120 microbench: beats rpc=16 by -2.1us)
DRAFT_O_RPC = _int_env("SGLANG_SM120_DRAFT_O_RPC", 16)                    # 16 (160 CTAs = 1 wave, 6.72us live vs Triton 8.03us)
DRAFT_HEAD_RPC = _int_env("SGLANG_SM120_DRAFT_HEAD_RPC", 32)              # 32 (if explicitly enabled)


def _jit_cache_so_path() -> Optional[Path]:
    here = Path(__file__).resolve().parent
    src = here / "csrc" / "sm120_draft_fast.cu"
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
    return cache_dir / f"sm120_draft_fast_sm120a_{py_tag}_{src_hash}.so"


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
    builder = here / "csrc" / "build_sm120_draft_fast.py"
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
                "[sm120-draft-fast] JIT build failed (rc=%s): %s",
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


def _so_path() -> Optional[Path]:
    env_so = os.environ.get("SGLANG_SM120_DRAFT_FAST_SO", "").strip()
    if env_so:
        p = Path(env_so)
        if p.is_file():
            return p
    here = Path(__file__).resolve().parent
    candidates = [here / "csrc" / "sm120_draft_fast.so"]
    jit_so = _jit_cache_so_path()
    if jit_so is not None:
        candidates.append(jit_so)
    for c in candidates:
        if c.is_file():
            return c
    return _auto_build_so()


def load_sm120_draft_fast():
    """Load or JIT-build sm120_draft_fast.so (never compiles inside CUDA graph capture)."""
    global _EXT, _EXT_TRIED
    if _EXT is not None:
        return _EXT
    if _EXT_TRIED:
        return None
    _EXT_TRIED = True
    so = _so_path()
    if so is None or not so.is_file():
        logger.warning("[sm120-draft-fast] extension not found and auto-build unavailable")
        return None
    try:
        loader = importlib.machinery.ExtensionFileLoader("sm120_draft_fast", str(so))
        spec = importlib.util.spec_from_loader("sm120_draft_fast", loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
        _EXT = mod
        logger.info("[sm120-draft-fast] loaded SM120 CUDA extension from %s", so)
        return _EXT
    except Exception:
        logger.exception("[sm120-draft-fast] failed to load %s", so)
        return None


def is_sm120_draft_fast_available() -> bool:
    return load_sm120_draft_fast() is not None


@contextlib.contextmanager
def conditional_while(handle: int):
    """Capture the enclosed 1-iteration draft body as a native CUDA 13 WHILE node.

    Outside CUDA graph capture (`handle == 0`), executes the body directly for eager warmup.
    """
    if handle == 0 or not torch.cuda.is_current_stream_capturing():
        yield
        return
    ext = load_sm120_draft_fast()
    if ext is None:
        raise RuntimeError("SGLANG_DL_WHILE=1 requires sm120_draft_fast.so")
    ext.begin_capture_to_while_node(int(handle))
    try:
        yield
    finally:
        ext.end_capture_to_while_node()


def create_while_handle() -> int:
    if not torch.cuda.is_current_stream_capturing():
        return 0
    ext = load_sm120_draft_fast()
    if ext is None:
        raise RuntimeError("SGLANG_DL_WHILE=1 requires sm120_draft_fast.so")
    return int(ext.create_while_handle())


# Per-device reusable tiny buffers for M=1 draft ops (preallocated eagerly before capture)
_SCRATCH: dict[int, dict[str, torch.Tensor]] = {}


def get_draft_scratch(device: torch.device) -> dict[str, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    bufs = _SCRATCH.get(idx)
    if bufs is not None:
        return bufs
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("sm120_draft_fast scratch must be preallocated before CUDA graph capture")
    bufs = {
        "moe_act": torch.empty((10, 640), dtype=torch.bfloat16, device=device),
        "router_logits": torch.empty((1, 512), dtype=torch.float32, device=device),
        "router_weights": torch.empty((1, 10), dtype=torch.float32, device=device),
        "router_ids": torch.empty((1, 10), dtype=torch.int32, device=device),
        "hc_t_act": torch.empty((320,), dtype=torch.bfloat16, device=device),
        "hc_inv_rms": torch.empty((1, 4), dtype=torch.float32, device=device),
    }
    _SCRATCH[idx] = bufs
    return bufs


def prealloc_draft_scratch(device: torch.device) -> None:
    if SM120_DRAFT_FAST or DL_WHILE_ENABLED:
        load_sm120_draft_fast()
        get_draft_scratch(device)


def parse_tau_vec(steps: int, default_tau: float, device: torch.device) -> torch.Tensor:
    """Build [steps] fp32 per-step DL threshold vector.

    Supports optional env `SGLANG_DL_TAU_VEC_<S>` (comma-separated floats of length <= steps;
    missing tail entries repeat the last value) for per-step Early-Exit thresholds tau_k!
    Otherwise fills all `steps` entries with `default_tau` (bit-identical to scalar DL).
    """
    raw = os.environ.get(f"SGLANG_DL_TAU_VEC_{steps}", "").strip()
    if not raw:
        raw = os.environ.get("SGLANG_DL_TAU_VEC", "").strip()
    if not raw:
        return torch.full((steps,), float(default_tau), dtype=torch.float32, device=device)
    vals = [float(x) for x in raw.split(",") if x.strip()]
    if not vals:
        return torch.full((steps,), float(default_tau), dtype=torch.float32, device=device)
    while len(vals) < steps:
        vals.append(vals[-1])
    return torch.tensor(vals[:steps], dtype=torch.float32, device=device)
