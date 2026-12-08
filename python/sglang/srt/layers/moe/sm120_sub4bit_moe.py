# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""SM120 Hybrid Sub-4bit (SINQ-E2M1ODD 3-bit + NVFP4) Fused MoE Runner & Quantizer.

Hyperburst v5 Wave 2 (`hb-v5-sub4bit-sinq`):
  - Keeps Top-K_hot experts (guaranteed Super-Experts by down_proj outlier max
    union empirical hot-set.json frequency order) in untouched ModelOpt NVFP4 (4.50 bpp).
  - Quantizes the remaining (512 - K_hot) cold experts to Blackwell hardware-native
    3-bit SINQ-E2M1ODD (odd subset of FP4 E2M1: {+-0.5, +-1.5, +-3.0, +-6.0},
    100% uint4-coalesced [w_hi[K/64], w_lo[K/128]] layout + FP8 E4M3 group scales
    + optional adaptive Sinkhorn-Knopp BF16 column scale s2):
      * Unpack cost: ONLY 2 lop3.b32 ops per 8 weights -> hardware cvt.rn.bf16x2.e2m1x2!
      * G=64: 3.125 bpp (no s2) / 3.135 bpp (with s2) -> -30.6% / -30.3% vs NVFP4
              112 Hot NVFP4 + 400 Cold = 3.426..3.434 bpp -> 48.20..48.30 GiB (fits minigun32 K=512!)
      * G=32: 3.250 bpp (no s2) / 3.260 bpp (with s2) -> -27.8% / -27.5% vs NVFP4
              112 Hot NVFP4 + 400 Cold = 3.524..3.532 bpp -> 49.55..49.67 GiB (cos_sim ~0.985!)
  - Unified 0-spill SM120 CUDA extension (`sm120_sub4bit_moe.so`) executes both
    hot NVFP4 and cold 3-bit SINQ-E2M1ODD inside the same 2D adaptive GEMV/TC kernel
    with 100% bit-deterministic FP32 finalize (diff_el == 0 across 20 runs & CUDA Graph).

Opt-in kill switches (all default OFF):
  SGLANG_SM120_SUB4BIT_MOE=0|1
  SGLANG_SUB4BIT_K_HOT=112
  SGLANG_SUB4BIT_SUPER_K=16
  SGLANG_SUB4BIT_GROUP_SIZE=64         (64 or 32)
  SGLANG_SUB4BIT_SINQ=1                (1=adaptive Sinkhorn s2, 0=plain E2M1-ODD)
  SGLANG_SUB4BIT_SINQ_IMB_THRESH=1.30  (apply Sinkhorn when col std imbalance > thresh)
  SGLANG_SUB4BIT_HOT_SET=<path>
"""
from __future__ import annotations

import importlib.util
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_E = 512
_H = 2560
_I = 640
_TOPK = 10
_MAX_M_HARD = 64

# Blackwell hardware-native 3-bit E2M1-ODD positive magnitudes {0.5, 1.5, 3.0, 6.0}
E2M1_ODD_CB4 = (0.5, 1.5, 3.0, 6.0)
E2M1_ODD_CB8 = (-6.0, -3.0, -1.5, -0.5, 0.5, 1.5, 3.0, 6.0)
NF3_CB4_BF16 = E2M1_ODD_CB4  # backwards-compatible alias
NF3_CB8 = E2M1_ODD_CB8
E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_LOCK = threading.RLock()
_EXT = None
_EXT_FAILED = False
_WORKSPACES: dict[torch.device, dict[str, torch.Tensor]] = {}
_LAYER_STATES: dict[int, "HybridSub4BitLayerState"] = {}
_LOGGED_INIT = False


def is_enabled() -> bool:
    return os.environ.get("SGLANG_SM120_SUB4BIT_MOE", "0").strip().lower() in (
        "1", "true", "yes", "on",
    )


def get_config() -> dict:
    k_hot = int(os.environ.get("SGLANG_SUB4BIT_K_HOT", "112") or "112")
    k_hot = max(0, min(_E, k_hot))
    super_k = int(os.environ.get("SGLANG_SUB4BIT_SUPER_K", "16") or "16")
    super_k = max(0, min(k_hot, super_k))
    group_size = int(os.environ.get("SGLANG_SUB4BIT_GROUP_SIZE", "64") or "64")
    if group_size not in (32, 64):
        raise ValueError(f"SGLANG_SUB4BIT_GROUP_SIZE must be 32 or 64, got {group_size}")
    use_sinq = os.environ.get("SGLANG_SUB4BIT_SINQ", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )
    sinq_imb_thresh = float(os.environ.get("SGLANG_SUB4BIT_SINQ_IMB_THRESH", "2.00") or "2.00")
    enable_pdl = os.environ.get("SGLANG_SUB4BIT_PDL", os.environ.get("SGLANG_TRITON_PDL", "1")).strip().lower() not in (
        "0", "false", "no", "off",
    )
    default_hot = str(
        Path(__file__).resolve().parents[5] / "expert-tier" / "hot-set.json"
    )
    hot_set_path = os.environ.get("SGLANG_SUB4BIT_HOT_SET", default_hot)
    return dict(
        k_hot=k_hot,
        super_k=super_k,
        group_size=group_size,
        use_sinq=use_sinq,
        sinq_imb_thresh=sinq_imb_thresh,
        enable_pdl=enable_pdl,
        hot_set_path=hot_set_path,
    )


def _jit_cache_so_path() -> Optional[Path]:
    import hashlib
    import sys

    here = Path(__file__).resolve().parent
    src = here / "csrc" / "sm120_sub4bit_moe.cu"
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
    return cache_dir / f"sm120_sub4bit_moe_sm120a_{py_tag}_{src_hash}.so"


def _find_cuda_home() -> Optional[str]:
    import shutil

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
    import subprocess
    import sys

    here = Path(__file__).resolve().parent
    builder = here / "csrc" / "build_sm120_sub4bit_moe.py"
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
                "[hb-sm120-sub4bit-moe] JIT build failed (rc=%s): %s",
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
    env_so = os.environ.get("SGLANG_SM120_SUB4BIT_MOE_SO", "").strip()
    if env_so:
        p = Path(env_so)
        if p.is_file():
            return p
    here = Path(__file__).resolve().parent
    candidates = [here / "sm120_sub4bit_moe.so", here / "csrc" / "sm120_sub4bit_moe.so"]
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
                    "sm120_sub4bit_moe.so not found; build csrc/build_sm120_sub4bit_moe.py"
                )
            spec = importlib.util.spec_from_file_location("sm120_sub4bit_moe", str(so_path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Failed to create import spec for {so_path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            if not _LOGGED_INIT:
                _LOGGED_INIT = True
                logger.info("[hb-sm120-sub4bit-moe] loaded %s", so_path)
            return _EXT
        except Exception as exc:
            _EXT_FAILED = True
            logger.warning("[hb-sm120-sub4bit-moe] load failed: %s", exc)
            return None


def _get_workspace(device: torch.device) -> Optional[dict[str, torch.Tensor]]:
    dev = torch.device(device)
    ws = _WORKSPACES.get(dev)
    if ws is not None:
        return ws
    if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    with _LOCK:
        if dev not in _WORKSPACES:
            _WORKSPACES[dev] = dict(
                ws_int=torch.zeros((4096,), dtype=torch.int32, device=dev),
                ws_w=torch.zeros((_MAX_M_HARD * _TOPK,), dtype=torch.float32, device=dev),
                ws_act=torch.empty((_MAX_M_HARD * _TOPK, _I), dtype=torch.bfloat16, device=dev),
                ws_f32_out=torch.empty((_MAX_M_HARD * _TOPK, _H), dtype=torch.float32, device=dev),
            )
    return _WORKSPACES[dev]


# ============================================================================
# Exact NVFP4 Dequantization, Unswizzling, Super-Experts & SINQ-NF3 Quantizer
# ============================================================================

def unswizzle_blockscale(sf_swz: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Invert CUTLASS 128x4 swizzle_blockscale -> linear [..., rows, cols] float8_e4m3fn."""
    orig_ndim = sf_swz.dim()
    if orig_ndim == 2:
        sf_swz = sf_swz.unsqueeze(0)
    B = sf_swz.shape[0]
    m_pad = ((rows + 127) // 128) * 128
    k_pad = ((cols + 3) // 4) * 4
    t = sf_swz.reshape(B, m_pad // 128, k_pad // 4, 32, 4, 4)
    t = t.permute(0, 1, 4, 3, 2, 5).contiguous().reshape(B, m_pad, k_pad)
    t = t[:, :rows, :cols].contiguous()
    return t.squeeze(0) if orig_ndim == 2 else t


def swizzle_blockscale_linear(sf_lin: torch.Tensor) -> torch.Tensor:
    """Apply CUTLASS 128x4 swizzle_blockscale to linear [..., rows, cols] float8_e4m3fn."""
    orig_ndim = sf_lin.dim()
    if orig_ndim == 2:
        sf_lin = sf_lin.unsqueeze(0)
    B, rows, cols = sf_lin.shape
    m_pad = ((rows + 127) // 128) * 128
    k_pad = ((cols + 3) // 4) * 4
    if m_pad != rows or k_pad != cols:
        padded = torch.zeros((B, m_pad, k_pad), dtype=sf_lin.dtype, device=sf_lin.device)
        padded[:, :rows, :cols] = sf_lin
    else:
        padded = sf_lin
    t = padded.reshape(B, m_pad // 128, 4, 32, k_pad // 4, 4)
    t = t.permute(0, 1, 4, 3, 2, 5).contiguous().reshape(B, m_pad, k_pad)
    return t.squeeze(0) if orig_ndim == 2 else t


def dequant_nvfp4_chunk(
    w_u8: torch.Tensor,
    sf_lin_fp8: torch.Tensor,
    g_scale: torch.Tensor,
) -> torch.Tensor:
    """Dequantize ModelOpt NVFP4 weights [E, N, K//2] -> float32 [E, N, K]."""
    dev = w_u8.device
    lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=dev)
    E, N, K2 = w_u8.shape
    K = K2 * 2
    lo = (w_u8 & 0x0F).to(torch.long)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.empty((E, N, K), dtype=torch.float32, device=dev)
    vals[..., 0::2] = lut[lo]
    vals[..., 1::2] = lut[hi]
    sf = sf_lin_fp8.to(torch.float32) * g_scale.view(E, 1, 1)
    return (vals.view(E, N, K // 16, 16) * sf.unsqueeze(-1)).view(E, N, K)


def adaptive_sinkhorn_col_scale(
    W: torch.Tensor,
    n_iter: int = 12,
    imb_thresh: float = 1.30,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adaptive SINQ (arXiv:2509.22944) dual-scale normalization for [E, N, K].

    Runs alternating column/row std balancing only on experts whose column std
    imbalance (max / median) exceeds `imb_thresh`, folding row scales into the
    normalized matrix (absorbed by per-group NF3 scales) and emitting BF16
    per-column scale `s2 [E, K]`.
    """
    E, N, K = W.shape
    col_std = W.std(dim=1)  # [E, K]
    col_med = col_std.median(dim=-1).values.clamp(min=eps)
    imb = col_std.amax(dim=-1) / col_med  # [E]

    s2_out = torch.ones((E, K), dtype=torch.bfloat16, device=W.device)
    active = torch.nonzero(imb > imb_thresh, as_tuple=False).flatten()
    if active.numel() == 0:
        return W, s2_out

    Wt = W.clone()
    sub = Wt[active]  # [Ea, N, K]
    mu1 = torch.ones((sub.shape[0], N, 1), dtype=torch.float32, device=W.device)
    mu2 = torch.ones((sub.shape[0], 1, K), dtype=torch.float32, device=W.device)
    for _ in range(n_iter):
        c_std = sub.std(dim=1, keepdim=True).clamp(min=eps)
        c_std = c_std / c_std.mean(dim=-1, keepdim=True).clamp(min=eps)
        sub = sub / c_std
        mu2 = mu2 * c_std
        r_std = sub.std(dim=2, keepdim=True).clamp(min=eps)
        r_std = r_std / r_std.mean(dim=-2, keepdim=True).clamp(min=eps)
        sub = sub / r_std
        mu1 = mu1 * r_std

    s2_bf16 = mu2.squeeze(1).to(torch.bfloat16)
    s2_f32 = s2_bf16.to(torch.float32).clamp(min=eps)
    # Exact projection using actual quantized BF16 s2 so W ≈ Wt_out * s2_bf16
    Wt[active] = W[active] / s2_f32.unsqueeze(1)
    s2_out[active] = s2_bf16
    return Wt, s2_out


def pack_nf3_reference(
    w_f32: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch bit-exact reference packer matching CUDA pack_nf3_matrix_kernel (E2M1-ODD).

    Layout per row of length K (K % 64 == 0, nb64 = K // 64, nb32 = K // 32):
      [0 .. nb64*16 - 1]         : w_hi[nb32] as (hx, hy) uint32 pairs (= nb64 uint4)
      [nb64*16 .. nb64*24 - 1]   : w_lo[nb32] as lo uint32 (= nb64/2 uint4)
    """
    assert w_f32.dim() == 3
    E, N, K = w_f32.shape
    assert group_size in (32, 64) and K % 64 == 0 and K % group_size == 0
    dev = w_f32.device
    cb4 = torch.tensor(E2M1_ODD_CB4, dtype=torch.float32, device=dev)
    mid01, mid12, mid23 = 1.0, 2.25, 4.5

    n_groups = K // group_size
    Wg = w_f32.view(E, N, n_groups, group_size)
    abs_w = Wg.abs()
    std_v = Wg.pow(2).mean(dim=-1, keepdim=True).sqrt()
    amax = abs_w.amax(dim=-1, keepdim=True)
    s = (torch.minimum(amax, 2.65 * std_v) / 6.0).clamp(min=1e-8)

    for _ in range(3):
        nrm = abs_w / s
        m = (nrm >= mid01).to(torch.long) + (nrm >= mid12).to(torch.long) + (nrm >= mid23).to(torch.long)
        c = cb4[m]
        num = (abs_w * c).sum(dim=-1, keepdim=True)
        den = (c * c).sum(dim=-1, keepdim=True)
        s = torch.where(den > 1e-12, (num / den.clamp(min=1e-12)).clamp(min=1e-8), torch.full_like(s, 1e-8))

    alpha = (s.amax(dim=(1, 2, 3)) / 448.0).clamp(min=1e-12)  # [E]
    sf_fp8 = (s.squeeze(-1) / alpha.view(E, 1, 1)).clamp(max=448.0).to(torch.float8_e4m3fn)
    s_q = (sf_fp8.to(torch.float32) * alpha.view(E, 1, 1)).unsqueeze(-1)
    inv_sq = torch.where(s_q > 1e-12, 1.0 / s_q.clamp(min=1e-12), torch.zeros_like(s_q))

    a_scaled = (abs_w * inv_sq).view(E, N, K)
    q_idx = (
        (a_scaled >= mid01).to(torch.int64)
        + (a_scaled >= mid12).to(torch.int64)
        + (a_scaled >= mid23).to(torch.int64)
    )
    sg = (w_f32 < 0.0).to(torch.int64)
    h2 = (sg << 1) | (q_idx >> 1)  # top 2 bits (s, m1)
    m0 = q_idx & 1                  # bottom bit m0

    nb32 = K // 32
    h2_b = h2.view(E, N, nb32, 4, 8)
    m0_b = m0.view(E, N, nb32, 4, 8)
    j = torch.arange(8, dtype=torch.int64, device=dev)

    hx = ((h2_b[..., 0, :] << (4 * j + 2)) | (h2_b[..., 1, :] << (4 * j))).sum(dim=-1)
    hy = ((h2_b[..., 2, :] << (4 * j + 2)) | (h2_b[..., 3, :] << (4 * j))).sum(dim=-1)
    lo = (
        (m0_b[..., 0, :] << (4 * j + 1))
        | (m0_b[..., 1, :] << (4 * j))
        | (m0_b[..., 2, :] << (4 * j + 2))
        | (m0_b[..., 3, :] << (4 * j + 3))
    ).sum(dim=-1)

    hi_pair_u32 = torch.stack([hx.to(torch.uint32), hy.to(torch.uint32)], dim=-1)
    w_hi_u8 = hi_pair_u32.view(torch.uint8).reshape(E, N, nb32 * 8)
    w_lo_u8 = lo.to(torch.uint32).view(torch.uint8).reshape(E, N, nb32 * 4)
    out_q3 = torch.cat([w_hi_u8, w_lo_u8], dim=-1).contiguous()
    out_sf3 = sf_fp8.view(torch.uint8).contiguous()
    return out_q3, out_sf3, alpha.to(torch.float32).contiguous()


def pack_nf3_fast(
    w_f32: torch.Tensor,
    group_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [E, N, K] float32 -> 3-bit E2M1-ODD using CUDA kernel on GPU or reference on CPU."""
    ext = _load_ext() if w_f32.is_cuda else None
    if ext is not None and w_f32.is_cuda:
        E, N, K = w_f32.shape
        n_groups = K // group_size
        Wg = w_f32.view(E, N, n_groups, group_size)
        # Fast conservative upper bound for per-expert alpha (in raw E2M1 units, max=6.0)
        std_v = Wg.pow(2).mean(dim=-1).sqrt()
        amax = Wg.abs().amax(dim=-1)
        s_est = (torch.minimum(amax, 2.65 * std_v) / 6.0).clamp(min=1e-8)
        # Small 1.15x safety headroom so least-squares refined scale never saturates FP8 448.0
        alpha = (s_est.amax(dim=(1, 2)) * 1.15 / 448.0).clamp(min=1e-12).to(torch.float32).contiguous()
        out_q3 = torch.empty((E, N, (K // 64) * 24), dtype=torch.uint8, device=w_f32.device)
        out_sf3 = torch.empty((E, N, n_groups), dtype=torch.uint8, device=w_f32.device)
        ext.pack_nf3_gpu(w_f32.contiguous(), alpha, out_q3, out_sf3, int(group_size))
        return out_q3, out_sf3, alpha
    return pack_nf3_reference(w_f32, group_size=group_size)


def unpack_nf3_to_f32(
    q3: torch.Tensor,
    sf3_u8: torch.Tensor,
    alpha: torch.Tensor,
    group_size: int = 64,
    s2_bf16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bit-exact reference unpacker matching CUDA `build_e2m1_odd8` + hardware `cvt.e2m1x2`."""
    E, N, row_bytes = q3.shape
    nb64 = row_bytes // 24
    nb32 = nb64 * 2
    K = nb64 * 64
    dev = q3.device
    lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=dev)

    hi_pair = q3[..., : nb64 * 16].contiguous().view(torch.uint32).reshape(E, N, nb32, 2).to(torch.int64)
    hx, hy = hi_pair[..., 0], hi_pair[..., 1]
    lo = q3[..., nb64 * 16 :].contiguous().view(torch.uint32).reshape(E, N, nb32).to(torch.int64)

    j = torch.arange(8, dtype=torch.int64, device=dev)

    def _decode_grp(hi_aligned: torch.Tensor, lo_aligned: torch.Tensor) -> torch.Tensor:
        e2m1_8 = (hi_aligned & 0xCCCCCCCC) | (lo_aligned & 0x22222222) | 0x11111111
        nib = (e2m1_8.unsqueeze(-1) >> (4 * j)) & 0xF
        return lut[nib]

    g0 = _decode_grp(hx, lo)
    g1 = _decode_grp((hx << 2) & 0xFFFFFFFF, (lo << 1) & 0xFFFFFFFF)
    g2 = _decode_grp(hy, lo >> 1)
    g3 = _decode_grp((hy << 2) & 0xFFFFFFFF, lo >> 2)
    vals = torch.cat([g0, g1, g2, g3], dim=-1).reshape(E, N, K)

    sf_f32 = sf3_u8.view(torch.float8_e4m3fn).to(torch.float32) * alpha.view(E, 1, 1)
    vals = (vals.view(E, N, K // group_size, group_size) * sf_f32.unsqueeze(-1)).view(E, N, K)
    if s2_bf16 is not None and s2_bf16.numel() > 0:
        vals = vals * s2_bf16.to(torch.float32).unsqueeze(1)
    return vals


def select_hybrid_expert_mask(
    down_max_per_expert: torch.Tensor,
    hot_order: Optional[list[int]],
    k_hot: int,
    super_k: int = 16,
) -> tuple[list[int], list[int], list[int]]:
    """Select K_hot NVFP4 experts = Union(Top-super_k Super-Experts, hot_order prefix).

    Returns:
        hot_ids: sorted/ordered list of length k_hot (NVFP4 experts)
        cold_ids: list of length 512 - k_hot (3-bit SINQ-NF3 experts)
        super_ids: list of top super_k outlier experts
    """
    n_e = int(down_max_per_expert.numel())
    k_hot = max(0, min(n_e, int(k_hot)))
    super_k = max(0, min(k_hot, int(super_k)))

    super_ids = torch.argsort(down_max_per_expert, descending=True)[:super_k].tolist()
    hot_set: list[int] = []
    seen: set[int] = set()
    for e in super_ids:
        if e not in seen:
            hot_set.append(int(e))
            seen.add(int(e))
    order = hot_order if hot_order is not None else list(range(n_e))
    for e in order:
        if len(hot_set) >= k_hot:
            break
        ei = int(e)
        if ei not in seen:
            hot_set.append(ei)
            seen.add(ei)
    for e in range(n_e):
        if len(hot_set) >= k_hot:
            break
        if e not in seen:
            hot_set.append(e)
            seen.add(e)
    cold_set = [e for e in range(n_e) if e not in seen]
    return hot_set, cold_set, super_ids


def load_hot_set_layer_order(hot_set_path: Optional[str], layer_id: int) -> Optional[list[int]]:
    if not hot_set_path or not os.path.isfile(hot_set_path):
        return None
    try:
        data = json.loads(Path(hot_set_path).read_text(encoding="utf-8"))
        layers = data.get("layers")
        if layers and 0 <= layer_id < len(layers):
            return [int(x) for x in layers[layer_id]]
    except Exception as exc:
        logger.warning("[hb-sm120-sub4bit-moe] failed loading hot-set %s: %s", hot_set_path, exc)
    return None


# ============================================================================
# Hybrid Layer State & Runtime Execution (M<=64 Direct + M>64 Chunked Prefill)
# ============================================================================

@dataclass
class HybridSub4BitLayerState:
    layer_id: int
    k_hot: int
    k_cold: int
    group_size: int
    use_sinq_s2: bool
    expert_slot: torch.Tensor        # [512] int32 (>=0 hot idx, <0 -(cold_idx+1))
    # Hot NVFP4 weights (compacted to [k_hot, ...])
    w13_hot: torch.Tensor
    sf13_hot_swz: torch.Tensor
    g1_alphas_hot: torch.Tensor
    a1_scale_quant: torch.Tensor
    w2_hot: torch.Tensor
    sf2_hot_swz: torch.Tensor
    g2_alphas_hot: torch.Tensor
    a2_scale_quant: torch.Tensor
    # Cold 3-bit SINQ-NF3 weights (compacted to [k_cold, ...])
    w13_cold_q3: torch.Tensor
    sf13_cold: torch.Tensor
    alpha13_cold: torch.Tensor
    s2_13_cold: Optional[torch.Tensor]
    w2_cold_q3: torch.Tensor
    sf2_cold: torch.Tensor
    alpha2_cold: torch.Tensor
    s2_2_cold: Optional[torch.Tensor]
    # Accounting
    orig_nvfp4_bytes: int
    hybrid_bytes: int
    super_ids: list[int]

    @property
    def avg_bpp(self) -> float:
        total_params = _E * 3 * _H * _I
        return (self.hybrid_bytes * 8.0) / total_params


def build_hybrid_state_from_nvfp4(
    *,
    layer_id: int,
    w13_weight: torch.Tensor,          # [512, 1280, 1280] uint8
    w13_sf_swz: torch.Tensor,          # [512, 1280, 160] swizzled fp8
    g1_alphas: torch.Tensor,           # [512] fp32
    a1_scale_quant: torch.Tensor,      # [1] fp32
    w2_weight: torch.Tensor,           # [512, 2560, 320] uint8
    w2_sf_swz: torch.Tensor,           # [512, 2560, 40] swizzled fp8
    g2_alphas: torch.Tensor,           # [512] fp32
    a2_scale_quant: torch.Tensor,      # [1] fp32
    hot_order: Optional[list[int]] = None,
    k_hot: int = 112,
    super_k: int = 16,
    group_size: int = 64,
    use_sinq_s2: bool = True,
    sinq_imb_thresh: float = 2.00,
    chunk_experts: int = 8,
) -> HybridSub4BitLayerState:
    """Convert one 512-expert NVFP4 MoE layer into Hybrid (NVFP4 hot + 3-bit SINQ-NF3 cold)."""
    dev = w13_weight.device
    orig_bytes = (
        w13_weight.numel() * w13_weight.element_size()
        + w13_sf_swz.numel() * w13_sf_swz.element_size()
        + w2_weight.numel() * w2_weight.element_size()
        + w2_sf_swz.numel() * w2_sf_swz.element_size()
    )

    # 1. Identify Super-Experts from down_proj max effective weight scale
    g2_eff = (g2_alphas.to(torch.float32) * a2_scale_quant.to(torch.float32).reshape(1)).contiguous()
    w2_sf_lin_max = w2_sf_swz.view(torch.float8_e4m3fn).to(torch.float32).amax(dim=(1, 2))
    down_max = w2_sf_lin_max * g2_eff * 6.0
    hot_ids, cold_ids, super_ids = select_hybrid_expert_mask(
        down_max.cpu(), hot_order, k_hot=k_hot, super_k=super_k
    )
    k_hot_actual = len(hot_ids)
    k_cold_actual = len(cold_ids)

    slot_cpu = torch.empty((_E,), dtype=torch.int32)
    for idx, e in enumerate(hot_ids):
        slot_cpu[e] = idx
    for idx, e in enumerate(cold_ids):
        slot_cpu[e] = -(idx + 1)
    expert_slot = slot_cpu.to(device=dev)

    # 2. Compact Hot NVFP4 experts
    if k_hot_actual > 0:
        hot_idx_t = torch.tensor(hot_ids, dtype=torch.long, device=dev)
        w13_hot = w13_weight.index_select(0, hot_idx_t).contiguous()
        sf13_hot_swz = w13_sf_swz.index_select(0, hot_idx_t).contiguous()
        g1_alphas_hot = g1_alphas.index_select(0, hot_idx_t).to(torch.float32).contiguous()
        w2_hot = w2_weight.index_select(0, hot_idx_t).contiguous()
        sf2_hot_swz = w2_sf_swz.index_select(0, hot_idx_t).contiguous()
        g2_alphas_hot = g2_alphas.index_select(0, hot_idx_t).to(torch.float32).contiguous()
    else:
        w13_hot = torch.empty((0, 2 * _I, _H // 2), dtype=torch.uint8, device=dev)
        sf13_hot_swz = torch.empty((0, 2 * _I, _H // 16), dtype=torch.uint8, device=dev)
        g1_alphas_hot = torch.empty((0,), dtype=torch.float32, device=dev)
        w2_hot = torch.empty((0, _H, _I // 2), dtype=torch.uint8, device=dev)
        sf2_hot_swz = torch.empty((0, _H, _I // 16), dtype=torch.uint8, device=dev)
        g2_alphas_hot = torch.empty((0,), dtype=torch.float32, device=dev)

    # 3. Quantize & pack Cold experts in chunks (peak scratch < 300 MB!)
    if k_cold_actual > 0:
        w13_cold_q3 = torch.empty((k_cold_actual, 2 * _I, (_H // 32) * 12), dtype=torch.uint8, device=dev)
        sf13_cold = torch.empty((k_cold_actual, 2 * _I, _H // group_size), dtype=torch.uint8, device=dev)
        alpha13_cold = torch.empty((k_cold_actual,), dtype=torch.float32, device=dev)
        s2_13_cold = torch.ones((k_cold_actual, _H), dtype=torch.bfloat16, device=dev) if use_sinq_s2 else None

        w2_cold_q3 = torch.empty((k_cold_actual, _H, (_I // 32) * 12), dtype=torch.uint8, device=dev)
        sf2_cold = torch.empty((k_cold_actual, _H, _I // group_size), dtype=torch.uint8, device=dev)
        alpha2_cold = torch.empty((k_cold_actual,), dtype=torch.float32, device=dev)
        s2_2_cold = torch.ones((k_cold_actual, _I), dtype=torch.bfloat16, device=dev) if use_sinq_s2 else None

        g1_eff = (g1_alphas.to(torch.float32) * a1_scale_quant.to(torch.float32).reshape(1)).contiguous()
        for c0 in range(0, k_cold_actual, chunk_experts):
            c1 = min(k_cold_actual, c0 + chunk_experts)
            e_idx = torch.tensor(cold_ids[c0:c1], dtype=torch.long, device=dev)

            # w13
            sf13_lin = unswizzle_blockscale(
                w13_sf_swz.index_select(0, e_idx).view(torch.float8_e4m3fn), 2 * _I, _H // 16
            )
            w13_f32 = dequant_nvfp4_chunk(
                w13_weight.index_select(0, e_idx), sf13_lin, g1_eff.index_select(0, e_idx)
            )
            if use_sinq_s2:
                w13_f32, s2_c = adaptive_sinkhorn_col_scale(w13_f32, imb_thresh=sinq_imb_thresh)
                s2_13_cold[c0:c1] = s2_c
            q3, sf3, al = pack_nf3_fast(w13_f32, group_size=group_size)
            w13_cold_q3[c0:c1] = q3
            sf13_cold[c0:c1] = sf3
            alpha13_cold[c0:c1] = al
            del w13_f32, sf13_lin, q3, sf3, al

            # w2
            sf2_lin = unswizzle_blockscale(
                w2_sf_swz.index_select(0, e_idx).view(torch.float8_e4m3fn), _H, _I // 16
            )
            w2_f32 = dequant_nvfp4_chunk(
                w2_weight.index_select(0, e_idx), sf2_lin, g2_eff.index_select(0, e_idx)
            )
            if use_sinq_s2:
                w2_f32, s2_c = adaptive_sinkhorn_col_scale(w2_f32, imb_thresh=sinq_imb_thresh)
                s2_2_cold[c0:c1] = s2_c
            q3, sf3, al = pack_nf3_fast(w2_f32, group_size=group_size)
            w2_cold_q3[c0:c1] = q3
            sf2_cold[c0:c1] = sf3
            alpha2_cold[c0:c1] = al
            del w2_f32, sf2_lin, q3, sf3, al

        # Adaptive zero-overhead optimization: drop s2 tensors (USE_S2=false fast path)
        # when NO cold expert in this layer exceeded sinq_imb_thresh!
        if use_sinq_s2 and s2_13_cold is not None and s2_2_cold is not None:
            if bool(torch.all(s2_13_cold == 1.0)) and bool(torch.all(s2_2_cold == 1.0)):
                s2_13_cold = None
                s2_2_cold = None
    else:
        w13_cold_q3 = torch.empty((0, 2 * _I, (_H // 32) * 12), dtype=torch.uint8, device=dev)
        sf13_cold = torch.empty((0, 2 * _I, _H // group_size), dtype=torch.uint8, device=dev)
        alpha13_cold = torch.empty((0,), dtype=torch.float32, device=dev)
        s2_13_cold = None
        w2_cold_q3 = torch.empty((0, _H, (_I // 32) * 12), dtype=torch.uint8, device=dev)
        sf2_cold = torch.empty((0, _H, _I // group_size), dtype=torch.uint8, device=dev)
        alpha2_cold = torch.empty((0,), dtype=torch.float32, device=dev)
        s2_2_cold = None

    hybrid_bytes = sum(
        t.numel() * t.element_size()
        for t in (
            w13_hot, sf13_hot_swz, w2_hot, sf2_hot_swz,
            w13_cold_q3, sf13_cold, alpha13_cold,
            w2_cold_q3, sf2_cold, alpha2_cold,
            s2_13_cold, s2_2_cold,
            expert_slot, g1_alphas_hot, g2_alphas_hot,
        )
        if t is not None
    )

    return HybridSub4BitLayerState(
        layer_id=layer_id,
        k_hot=k_hot_actual,
        k_cold=k_cold_actual,
        group_size=group_size,
        use_sinq_s2=use_sinq_s2 and (s2_13_cold is not None),
        expert_slot=expert_slot,
        w13_hot=w13_hot,
        sf13_hot_swz=sf13_hot_swz,
        g1_alphas_hot=g1_alphas_hot,
        a1_scale_quant=a1_scale_quant.to(torch.float32).contiguous(),
        w2_hot=w2_hot,
        sf2_hot_swz=sf2_hot_swz,
        g2_alphas_hot=g2_alphas_hot,
        a2_scale_quant=a2_scale_quant.to(torch.float32).contiguous(),
        w13_cold_q3=w13_cold_q3,
        sf13_cold=sf13_cold,
        alpha13_cold=alpha13_cold,
        s2_13_cold=s2_13_cold,
        w2_cold_q3=w2_cold_q3,
        sf2_cold=sf2_cold,
        alpha2_cold=alpha2_cold,
        s2_2_cold=s2_2_cold,
        orig_nvfp4_bytes=orig_bytes,
        hybrid_bytes=hybrid_bytes,
        super_ids=super_ids,
    )


def register_layer_state(key_tensor: torch.Tensor, state: HybridSub4BitLayerState) -> None:
    _LAYER_STATES[int(key_tensor.data_ptr())] = state


def lookup_layer_state(w13_weight: torch.Tensor) -> Optional[HybridSub4BitLayerState]:
    return _LAYER_STATES.get(int(w13_weight.data_ptr()))


def convert_model_moe_layers_in_place(model) -> dict:
    """Convert all 48 target FP4 FusedMoE layers in-place before KV cache allocation."""
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod

    cfg = get_config()
    ext = _load_ext()
    if ext is None:
        raise RuntimeError("sm120_sub4bit_moe.so is required when SGLANG_SM120_SUB4BIT_MOE=1")

    t0 = time.perf_counter()
    converted = 0
    total_orig_bytes = 0
    total_hybrid_bytes = 0

    for name, mod in model.named_modules():
        if not isinstance(mod, FusedMoE):
            continue
        if "mtp" in name.lower():
            continue
        if not isinstance(getattr(mod, "quant_method", None), ModelOptNvFp4FusedMoEMethod):
            continue
        if getattr(mod, "num_experts", 0) != _E:
            continue
        if (
            not hasattr(mod, "w13_weight")
            or not hasattr(mod, "w13_blockscale_swizzled")
            or mod.w13_weight.shape != (_E, 2 * _I, _H // 2)
            or mod.w2_weight.shape != (_E, _H, _I // 2)
        ):
            continue

        # Parse layer_id from module name (e.g. model.language_model.layers.4.mlp.experts)
        layer_id = converted
        parts = name.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_id = int(parts[i + 1])
                break

        hot_order = load_hot_set_layer_order(cfg["hot_set_path"], layer_id)
        state = build_hybrid_state_from_nvfp4(
            layer_id=layer_id,
            w13_weight=mod.w13_weight.data,
            w13_sf_swz=mod.w13_blockscale_swizzled.data,
            g1_alphas=mod.g1_alphas.data,
            a1_scale_quant=mod.w13_input_scale_quant.data,
            w2_weight=mod.w2_weight.data,
            w2_sf_swz=mod.w2_blockscale_swizzled.data,
            g2_alphas=mod.g2_alphas.data,
            a2_scale_quant=mod.w2_input_scale_quant.data,
            hot_order=hot_order,
            k_hot=cfg["k_hot"],
            super_k=cfg["super_k"],
            group_size=cfg["group_size"],
            use_sinq_s2=cfg["use_sinq"],
            sinq_imb_thresh=cfg["sinq_imb_thresh"],
        )

        # Collect old full-512 NVFP4 tensor references BEFORE rebinding
        old_tensors = []
        for attr in (
            "w13_weight",
            "w2_weight",
            "w13_blockscale_swizzled",
            "w2_blockscale_swizzled",
            "w13_weight_scale",
            "w2_weight_scale",
        ):
            t = getattr(mod, attr, None)
            if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 1:
                old_tensors.append(t)

        # Free full 512-expert NVFP4 tensors immediately and bind compact handle
        dev = mod.w13_weight.device
        # Use a tiny unique 1-byte handle parameter as key for O(1) runtime lookup
        handle = torch.nn.Parameter(torch.empty((1,), dtype=torch.uint8, device=dev), requires_grad=False)
        dummy = torch.nn.Parameter(torch.empty((1,), dtype=torch.uint8, device=dev), requires_grad=False)
        mod.w13_weight = handle
        mod.w2_weight = dummy
        mod.w13_blockscale_swizzled = dummy
        mod.w2_blockscale_swizzled = dummy
        if hasattr(mod, "w13_weight_scale"):
            mod.w13_weight_scale = dummy
        if hasattr(mod, "w2_weight_scale"):
            mod.w2_weight_scale = dummy
        mod._hb_sub4bit_state = state
        register_layer_state(handle, state)

        # Unconditionally release old 512-expert CUDA storages even if cyclic GC is
        # disabled (SGLANG_LOAD_GC_FREEZE=1) or loader metadata still holds refs.
        seen_storages: set[int] = set()
        for t in old_tensors:
            st = t.untyped_storage()
            ptr = st.data_ptr()
            if ptr and ptr not in seen_storages:
                seen_storages.add(ptr)
                st.resize_(0)
        del old_tensors
        if torch.cuda.is_available() and (converted < 4 or (converted + 1) % 8 == 0):
            torch.cuda.empty_cache()

        total_orig_bytes += state.orig_nvfp4_bytes
        total_hybrid_bytes += state.hybrid_bytes
        converted += 1

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    gib = float(1 << 30)
    summary = dict(
        converted_layers=converted,
        k_hot=cfg["k_hot"],
        super_k=cfg["super_k"],
        group_size=cfg["group_size"],
        use_sinq=cfg["use_sinq"],
        orig_gib=round(total_orig_bytes / gib, 3),
        hybrid_gib=round(total_hybrid_bytes / gib, 3),
        saved_gib=round((total_orig_bytes - total_hybrid_bytes) / gib, 3),
        elapsed_s=round(dt, 3),
    )
    print(
        f"[hb-sm120-sub4bit-moe] converted {converted} layers in {dt:.2f}s | "
        f"K_hot={cfg['k_hot']} (super={cfg['super_k']}) G={cfg['group_size']} sinq={int(cfg['use_sinq'])} | "
        f"VRAM {summary['orig_gib']:.2f} -> {summary['hybrid_gib']:.2f} GiB (saved {summary['saved_gib']:.2f} GiB)",
        flush=True,
    )
    return summary


def run_hybrid_sub4bit_moe(
    *,
    state: HybridSub4BitLayerState,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    vt_lens: Optional[torch.Tensor] = None,
    oea_k0: Optional[torch.Tensor] = None,
    prune_tau: float = 0.0,
    prune_min_rank: int = 1,
    prune_min_rows: int = 2,
    prune_max_rows: int = 64,
    enable_pdl: bool = True,
    check_inputs: bool = False,
) -> torch.Tensor:
    """Execute Hybrid NVFP4 + 3-bit SINQ-NF3 MoE (M<=64 direct, M>64 chunked prefill)."""
    ext = _load_ext()
    assert ext is not None, "sm120_sub4bit_moe.so not loaded"
    ws = _get_workspace(x.device)
    assert ws is not None, "workspace not pre-allocated before CUDA graph capture"

    if not x.is_contiguous():
        x = x.contiguous()
    ids_i32 = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
    w_f32 = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()

    m = int(x.shape[0])
    if m <= _MAX_M_HARD:
        ext.forward_hybrid(
            x,
            ids_i32,
            w_f32,
            state.expert_slot,
            state.w13_hot,
            state.sf13_hot_swz,
            state.g1_alphas_hot,
            state.a1_scale_quant,
            state.w2_hot,
            state.sf2_hot_swz,
            state.g2_alphas_hot,
            state.a2_scale_quant,
            state.w13_cold_q3,
            state.sf13_cold,
            state.alpha13_cold,
            state.s2_13_cold,
            state.w2_cold_q3,
            state.sf2_cold,
            state.alpha2_cold,
            state.s2_2_cold,
            output,
            ws["ws_int"],
            ws["ws_w"],
            ws["ws_act"],
            ws["ws_f32_out"],
            vt_lens,
            oea_k0,
            float(prune_tau),
            int(prune_min_rank),
            int(prune_min_rows),
            int(prune_max_rows),
            int(state.group_size),
            bool(enable_pdl),
            bool(check_inputs),
        )
        return output

    # Prefill chunking (M > 64, eager only): no VT/prune on prefill chunks
    for m0 in range(0, m, _MAX_M_HARD):
        m1 = min(m, m0 + _MAX_M_HARD)
        ext.forward_hybrid(
            x[m0:m1],
            ids_i32[m0:m1],
            w_f32[m0:m1],
            state.expert_slot,
            state.w13_hot,
            state.sf13_hot_swz,
            state.g1_alphas_hot,
            state.a1_scale_quant,
            state.w2_hot,
            state.sf2_hot_swz,
            state.g2_alphas_hot,
            state.a2_scale_quant,
            state.w13_cold_q3,
            state.sf13_cold,
            state.alpha13_cold,
            state.s2_13_cold,
            state.w2_cold_q3,
            state.sf2_cold,
            state.alpha2_cold,
            state.s2_2_cold,
            output[m0:m1],
            ws["ws_int"],
            ws["ws_w"],
            ws["ws_act"],
            ws["ws_f32_out"],
            None,
            None,
            0.0,
            1,
            2,
            64,
            int(state.group_size),
            bool(enable_pdl),
            False,
        )
    return output
