# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Quality-only low-bit KV fake-quantization for QSA (Qwen3.8-Flash-Next).

Supports CUDA-graph-capturable, zero-host-sync round-trip simulation on a BF16
KV pool so we can accurately measure FP8-equivalent quality before writing
packed CUDA/Triton kernels.

Supported modes for SGLANG_QSA_FAKEQUANT_K / SGLANG_QSA_FAKEQUANT_V:
  - "" / unset   : disabled (identity)
  - "nvfp4"      : per-token-head NVFP4 (16-elem block, E4M3 scale, E2M1 RNE), no rotation
  - "rht_nvfp4"  : RHT-256 + NVFP4 (4.50 bit/elem)
  - "rht_mxfp4"  : RHT-256 + OCP MXFP4 (32-elem block, E8M0 scale, E2M1 RNE, 4.25 bit/elem)
  - "rht_mxfp4_noclip" : RHT-256 + no-clip E8M0 MXFP4 (4.25 bit/elem)
  - "tq4_mse"    : RHT-256 + 4-bit d=256 sphere Lloyd-Max (4.06 bit/elem)
  - "tq4_qjl"    : RHT-256 + 3-bit Lloyd-Max + 1-bit QJL unbiased inner-product (4.06 bit/elem)
  - "tq3_mse"    : RHT-256 + 3-bit d=256 sphere Lloyd-Max (3.06 bit/elem)
  - "tq3_qjl"    : RHT-256 + 2-bit Lloyd-Max + 1-bit QJL unbiased inner-product (3.06 bit/elem)
  - "tq2_mse"    : RHT-256 + 2-bit d=256 sphere Lloyd-Max (2.06 bit/elem)

Mathematical note on rotation & QJL exactness at write time:
  Because R is orthogonal (R^T R = I):
    - Key:   <q, R^T (k_mse + r_qjl)> = <R q, k_mse> + <R q, r_qjl>
             where r_qjl = (sqrt(pi/2)/D) * ||r||_2 * S^T sign(S r)
             so <R q, r_qjl> = (sqrt(pi/2)/D) * ||r||_2 * <S R q, sign(S r)>,
             matching the exact online TurboQuant QJL inner-product estimator!
    - Value: sum_j p_j (R^T v_mse_j) = R^T (sum_j p_j v_mse_j),
             matching the exact online rotated-space value accumulation!
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Tuple

import torch

from sglang.srt.environ import envs

VALID_MODES = frozenset(
    {
        "",
        "nvfp4",
        "rht_nvfp4",
        "rht_mxfp4",
        "rht_mxfp4_noclip",
        "tq4_mse",
        "tq4_qjl",
        "tq3_mse",
        "tq3_qjl",
        "tq2_mse",
    }
)

_RHT_MODES = frozenset(
    {
        "rht_nvfp4",
        "rht_mxfp4",
        "rht_mxfp4_noclip",
        "tq4_mse",
        "tq4_qjl",
        "tq3_mse",
        "tq3_qjl",
        "tq2_mse",
    }
)

_QJL_MODES = frozenset({"tq4_qjl", "tq3_qjl"})

# Exact Lloyd-Max optimal scalar centroids for a coordinate of a uniform point
# on the unit sphere S^{255} scaled by sqrt(256) (density ~ (1 - t^2/256)^126.5).
_SPHERE256_CENTROIDS = {
    2: (
        -1.507732,
        -0.452582,
        0.452582,
        1.507732,
    ),
    3: (
        -2.141497,
        -1.340045,
        -0.754491,
        -0.244688,
        0.244688,
        0.754491,
        1.340045,
        2.141497,
    ),
    4: (
        -2.709819,
        -2.056562,
        -1.610285,
        -1.251125,
        -0.938913,
        -0.654511,
        -0.386744,
        -0.127960,
        0.127960,
        0.386744,
        0.654511,
        0.938913,
        1.251125,
        1.610285,
        2.056562,
        2.709819,
    ),
}

_SQRT_PI_OVER_2 = math.sqrt(math.pi / 2.0)


def fakequant_config(dtype: torch.dtype) -> Tuple[str, str, bool]:
    """Read and validate QSA fakequant environment settings before pool alloc."""
    mode_k = (envs.SGLANG_QSA_FAKEQUANT_K.get() or "").strip().lower()
    mode_v = (envs.SGLANG_QSA_FAKEQUANT_V.get() or "").strip().lower()
    if mode_k not in VALID_MODES or mode_v not in VALID_MODES:
        raise ValueError(
            f"Unsupported QSA fakequant mode: K={mode_k!r}, V={mode_v!r}. "
            f"Valid modes: {sorted(VALID_MODES)}"
        )
    if (mode_k or mode_v) and dtype != torch.bfloat16:
        raise ValueError(
            f"QSA fakequant (K={mode_k!r}, V={mode_v!r}) requires --kv-cache-dtype bfloat16, "
            f"got {dtype}"
        )
    skip_rope = bool(envs.SGLANG_QSA_FAKEQUANT_K_SKIP_ROPE.get())
    return mode_k, mode_v, skip_rope


def _build_hadamard(dim: int) -> torch.Tensor:
    """Normalized Sylvester-Hadamard matrix H of shape [dim, dim] in float32."""
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard transform requires power-of-2 dim, got {dim}")
    h = torch.tensor([[1.0]], dtype=torch.float64)
    while h.shape[0] < dim:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
    return (h / math.sqrt(dim)).to(torch.float32)


def _e2m1_rne(magnitude: torch.Tensor) -> torch.Tensor:
    """Round nonnegative magnitude to E2M1 positive levels with ties-to-even."""
    rounded = torch.zeros_like(magnitude)
    for code, (boundary, value) in enumerate(
        zip(
            (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0),
            (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
        )
    ):
        above = (magnitude > boundary) if (code % 2 == 0) else (magnitude >= boundary)
        rounded = torch.where(above, value, rounded)
    return rounded


def _nvfp4_roundtrip_f32(x: torch.Tensor) -> torch.Tensor:
    """Per-token-head NVFP4 (16-elem block, E4M3 scale, power-of-2 G, E2M1 RNE)."""
    blocks = x.reshape(*x.shape[:-1], -1, 16)
    amax_head = blocks.abs().amax(dim=(-2, -1), keepdim=True)
    safe_head = torch.where(amax_head == 0, torch.ones_like(amax_head), amax_head)
    global_scale = torch.pow(
        2.0, torch.ceil(torch.log2(safe_head / (6.0 * 448.0))).clamp(min=-123.0)
    )
    raw_scale = blocks.abs().amax(dim=-1, keepdim=True) / (6.0 * global_scale)
    scale = raw_scale.to(torch.float8_e4m3fn).to(torch.float32) * global_scale
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.copysign(_e2m1_rne(blocks.abs() / safe_scale) * scale, blocks)
    return q.reshape_as(x)


def _mxfp4_roundtrip_f32(x: torch.Tensor, *, ocp_floor: bool = True) -> torch.Tensor:
    """OCP MXFP4 (32-elem block, E8M0 shared exponent, E2M1 RNE)."""
    blocks = x.reshape(*x.shape[:-1], -1, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    safe_amax = torch.where(amax == 0, torch.ones_like(amax), amax)
    if ocp_floor:
        # OCP Microscaling (MX) v1.0 spec §6.3: shared_exp = floor(log2(amax)) - emax(E2M1=2)
        exp = torch.floor(torch.log2(safe_amax)).clamp(min=-125.0, max=127.0) - 2.0
    else:
        exp = torch.ceil(torch.log2(safe_amax / 6.0)).clamp(min=-127.0, max=127.0)
    scale = torch.where(amax == 0, torch.zeros_like(amax), torch.pow(2.0, exp))
    safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.copysign(_e2m1_rne(blocks.abs() / safe_scale) * scale, blocks)
    return q.reshape_as(x)


class QSAFakeQuantState:
    """Pre-allocated per-layer rotation/QJL matrices and Lloyd-Max tables.

    All GPU tensors are allocated once at pool construction time so decode/verify
    CUDA graph capture sees zero lazy allocations and zero host synchronizations.
    """

    def __init__(
        self,
        *,
        mode_k: str,
        mode_v: str,
        skip_rope: bool,
        head_dim: int,
        layer_ids: Iterable[int],
        device: torch.device,
    ) -> None:
        self.mode_k = mode_k
        self.mode_v = mode_v
        self.skip_rope = skip_rope
        self.head_dim = int(head_dim)
        self.device = torch.device(device)
        self.active = bool(mode_k or mode_v)

        self._rot_k: Dict[int, torch.Tensor] = {}
        self._rot_v: Dict[int, torch.Tensor] = {}
        self._qjl_k: Dict[int, torch.Tensor] = {}
        self._qjl_v: Dict[int, torch.Tensor] = {}
        self._centroids: Dict[int, torch.Tensor] = {}
        self._boundaries: Dict[int, torch.Tensor] = {}

        if not self.active:
            return

        if self.head_dim != 256:
            raise ValueError(
                f"QSA fakequant currently expects head_dim=256, got {self.head_dim}"
            )

        need_rht_k = mode_k in _RHT_MODES
        need_rht_v = mode_v in _RHT_MODES
        need_qjl_k = mode_k in _QJL_MODES
        need_qjl_v = mode_v in _QJL_MODES

        h_mat: Optional[torch.Tensor] = None
        if need_rht_k or need_rht_v:
            h_mat = _build_hadamard(self.head_dim)

        for lid in layer_ids:
            lid = int(lid)
            if need_rht_k:
                self._rot_k[lid] = self._make_rot(h_mat, seed=20261201 + lid * 31)
            if need_rht_v:
                self._rot_v[lid] = self._make_rot(h_mat, seed=20261201 + lid * 31 + 17)
            if need_qjl_k:
                self._qjl_k[lid] = self._make_qjl(seed=30261201 + lid * 31)
            if need_qjl_v:
                self._qjl_v[lid] = self._make_qjl(seed=30261201 + lid * 31 + 17)

        for bits, vals in _SPHERE256_CENTROIDS.items():
            c = torch.tensor(vals, dtype=torch.float32, device=self.device)
            b = 0.5 * (c[:-1] + c[1:])
            self._centroids[bits] = c
            self._boundaries[bits] = b

    def _make_rot(self, h_mat: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        signs = (torch.randint(0, 2, (self.head_dim,), generator=g) * 2 - 1).to(
            torch.float32
        )
        # R = H @ diag(signs), orthogonal (R @ R.T = I)
        return (h_mat * signs[None, :]).to(device=self.device, dtype=torch.float32).contiguous()

    def _make_qjl(self, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        s = torch.randn((self.head_dim, self.head_dim), generator=g, dtype=torch.float32)
        return s.to(device=self.device, dtype=torch.float32).contiguous()

    def _apply_one(
        self,
        x: torch.Tensor,
        mode: str,
        layer_id: int,
        *,
        is_v: bool,
    ) -> torch.Tensor:
        if not mode or x.numel() == 0:
            return x
        orig_shape = x.shape
        orig_dtype = x.dtype
        # Reshape to [..., head_dim] (handles [T, H, D] and flattened [T, H*D])
        xf = x.to(torch.float32).reshape(-1, self.head_dim)

        if mode == "nvfp4":
            out = _nvfp4_roundtrip_f32(xf)
        else:
            rot = (self._rot_v if is_v else self._rot_k)[layer_id]
            xr = torch.matmul(xf, rot.t())
            if mode == "rht_nvfp4":
                xq = _nvfp4_roundtrip_f32(xr)
            elif mode == "rht_mxfp4":
                xq = _mxfp4_roundtrip_f32(xr, ocp_floor=True)
            elif mode == "rht_mxfp4_noclip":
                xq = _mxfp4_roundtrip_f32(xr, ocp_floor=False)
            elif mode in ("tq4_mse", "tq3_mse", "tq2_mse", "tq4_qjl", "tq3_qjl"):
                mse_bits = {
                    "tq4_mse": 4,
                    "tq3_mse": 3,
                    "tq2_mse": 2,
                    "tq4_qjl": 3,
                    "tq3_qjl": 2,
                }[mode]
                rms = torch.sqrt((xr * xr).mean(dim=-1, keepdim=True))
                safe_rms = torch.where(rms == 0, torch.ones_like(rms), rms)
                x_norm = xr / safe_rms
                idx = torch.bucketize(x_norm, self._boundaries[mse_bits])
                xq = self._centroids[mse_bits][idx] * rms
                if mode in _QJL_MODES:
                    s_mat = (self._qjl_v if is_v else self._qjl_k)[layer_id]
                    r = xr - xq
                    r_norm = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
                    proj = torch.matmul(r, s_mat.t())
                    z = torch.where(proj >= 0.0, 1.0, -1.0)
                    r_hat = (_SQRT_PI_OVER_2 / self.head_dim) * r_norm * torch.matmul(z, s_mat)
                    xq = xq + r_hat
            else:
                raise ValueError(f"Unknown mode: {mode}")
            out = torch.matmul(xq, rot)

        return out.reshape(orig_shape).to(orig_dtype)

    def quantize_kv(
        self,
        layer_id: int,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode_k:
            orig_k = cache_k.to(torch.bfloat16)
            qk = self._apply_one(orig_k, self.mode_k, layer_id, is_v=False)
            if self.skip_rope:
                shape = orig_k.shape
                ok_v = orig_k.reshape(*shape[:-1], -1, self.head_dim)
                qk_v = qk.reshape_as(ok_v)
                qk = torch.cat((ok_v[..., :64], qk_v[..., 64:]), dim=-1).reshape(shape)
            cache_k = qk
        if self.mode_v:
            cache_v = self._apply_one(
                cache_v.to(torch.bfloat16), self.mode_v, layer_id, is_v=True
            )
        return cache_k, cache_v
