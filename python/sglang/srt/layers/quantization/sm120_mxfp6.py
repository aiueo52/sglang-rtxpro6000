# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 aiueo52 and contributors
"""Blackwell SM120 MXFP6 (E2M3, block-32 UE8M0, 6.25 bpp) packer & dequantizer.

Packs [N, K] (K % 64 == 0) weights into a zero-shuffle 4+2 bitplane layout
directly consumable by SM120 native hardware MMA:
  mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0

Layout per K=64 chunk (4 quadrants p=0..3 of 16 elements = 4 lanes g=0..3 x 4 bytes i=0..3):
  - wq4: uint8[N, K // 2]  (viewed as [N, K // 64, 4, 8] -> uint2 per (row, k64, g))
      byte 0..3 (q4.x): lo4[p=0] | (lo4[p=1] << 4)
      byte 4..7 (q4.y): lo4[p=2] | (lo4[p=3] << 4)
  - wq2: uint8[N, K // 4]  (viewed as [N, K // 64, 4, 4] -> uint32 per (row, k64, g))
      byte 0..3 (q2)  : hi2[p=0] | (hi2[p=1] << 2) | (hi2[p=2] << 4) | (hi2[p=3] << 6)
  - sf : uint8[N, K // 32] (UE8M0 power-of-2 scales, 1 byte per 32 elements)

Effective storage: 4.0 + 2.0 + 0.25 = 6.25 bits/param (-21.875% vs FP8) with
FP8-equivalent accuracy on Qwen3.8 HC Mix2 & Shared Expert (cos ~ 0.9996).
"""
from __future__ import annotations

from typing import Tuple

import torch

# Exact OCP FP6 E2M3 positive representable magnitudes (32 entries, max = 7.5).
# Encoding: bits[4:3] = exponent (bias=1), bits[2:0] = mantissa, bit[5] = sign.
_E2M3_POS_LIST = [
    (m / 8.0) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 1))
    for e in range(4)
    for m in range(8)
]
# Midpoints between consecutive representable values for fast bucketize/searchsorted.
_E2M3_MID_LIST = [
    0.5 * (_E2M3_POS_LIST[i] + _E2M3_POS_LIST[i + 1]) for i in range(31)
]
_E2M3_MAX = 7.5
_TABLE_CACHE: dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_tables(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    tbl = _TABLE_CACHE.get(device)
    if tbl is None:
        pos = torch.tensor(_E2M3_POS_LIST, dtype=torch.float32, device=device)
        mids = torch.tensor(_E2M3_MID_LIST, dtype=torch.float32, device=device)
        tbl = (pos, mids)
        _TABLE_CACHE[device] = tbl
    return tbl


@torch.no_grad()
def pack_mxfp6_e2m3(
    w: torch.Tensor,
    *,
    scale_fp8: torch.Tensor | None = None,
    chunk_rows: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack [N, K] tensor (BF16/FP32 or FP8 + per-row/scalar scale) to (wq4, wq2, sf).

    Returns contiguous tensors on `w.device`:
      wq4: uint8[N, K // 2]
      wq2: uint8[N, K // 4]
      sf : uint8[N, K // 32] (UE8M0 exponents, bias 127)
    """
    if w.dim() != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(w.shape)}")
    n, k = int(w.shape[0]), int(w.shape[1])
    if k % 64 != 0:
        raise ValueError(f"K={k} must be divisible by 64 for SM120 MXFP6 layout")
    dev = w.device
    _, mids = _get_tables(dev)

    wq4 = torch.empty((n, k // 2), dtype=torch.uint8, device=dev)
    wq2 = torch.empty((n, k // 4), dtype=torch.uint8, device=dev)
    sf = torch.empty((n, k // 32), dtype=torch.uint8, device=dev)

    scale_1d = None
    if scale_fp8 is not None:
        scale_1d = scale_fp8.reshape(-1).to(device=dev, dtype=torch.float32)

    k64 = k // 64
    for r0 in range(0, n, chunk_rows):
        r1 = min(n, r0 + chunk_rows)
        rows = r1 - r0
        wf = w[r0:r1].to(torch.float32)
        if scale_1d is not None:
            if scale_1d.numel() == 1:
                wf = wf * scale_1d[0]
            else:
                wf = wf * scale_1d[r0:r1, None]

        wb = wf.reshape(rows, k // 32, 32)
        bmax = wb.abs().amax(dim=-1)  # [rows, K // 32]
        # Ceiling power-of-2 scale so max(|wb|) / scale <= 7.5
        target = (bmax * (1.0 / _E2M3_MAX)).clamp(min=2.0 ** -126)
        exp_u = torch.ceil(torch.log2(target)).clamp(-126.0, 127.0).to(torch.int32)
        # Preserve exact zeros cleanly
        exp_u = torch.where(bmax > 0.0, exp_u, torch.full_like(exp_u, -126))
        sf_chunk = (exp_u + 127).to(torch.uint8)
        sf[r0:r1] = sf_chunk

        inv_sc = torch.pow(2.0, (-exp_u).to(torch.float32)).unsqueeze(-1)
        u = wb * inv_sc
        sgn = (u < 0.0).to(torch.uint8) << 5
        mag_idx = torch.bucketize(u.abs().clamp(max=_E2M3_MAX), mids).to(torch.uint8)
        # Zero values get +0 (code 0)
        code = torch.where(mag_idx == 0, torch.zeros_like(mag_idx), sgn | mag_idx)

        # Reshape to [rows, k64, 4 (p), 4 (g), 4 (i)]
        c5 = code.reshape(rows, k64, 4, 4, 4)
        lo4 = c5 & 0x0F
        hi2 = (c5 >> 4) & 0x03

        q4_x = lo4[:, :, 0, :, :] | (lo4[:, :, 1, :, :] << 4)  # [rows, k64, 4, 4]
        q4_y = lo4[:, :, 2, :, :] | (lo4[:, :, 3, :, :] << 4)  # [rows, k64, 4, 4]
        # Concatenate along last dim -> [rows, k64, 4, 8] -> uint2 per (row, k64, g)
        wq4[r0:r1] = torch.cat([q4_x, q4_y], dim=-1).reshape(rows, k // 2)

        q2_c = (
            hi2[:, :, 0, :, :]
            | (hi2[:, :, 1, :, :] << 2)
            | (hi2[:, :, 2, :, :] << 4)
            | (hi2[:, :, 3, :, :] << 6)
        )
        wq2[r0:r1] = q2_c.reshape(rows, k // 4)

    return wq4.contiguous(), wq2.contiguous(), sf.contiguous()


@torch.no_grad()
def dequant_mxfp6_e2m3(
    wq4: torch.Tensor,
    wq2: torch.Tensor,
    sf: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact dequantizer from SM120 MXFP6 bitplane layout back to [N, K] tensor."""
    n = int(wq4.shape[0])
    k = int(wq4.shape[1]) * 2
    k64 = k // 64
    dev = wq4.device
    pos, _ = _get_tables(dev)

    q4 = wq4.reshape(n, k64, 4, 8)
    q4_x = q4[:, :, :, 0:4]
    q4_y = q4[:, :, :, 4:8]
    q2 = wq2.reshape(n, k64, 4, 4)

    p0 = (q4_x & 0x0F) | ((q2 & 0x03) << 4)
    p1 = ((q4_x >> 4) & 0x0F) | (((q2 >> 2) & 0x03) << 4)
    p2 = (q4_y & 0x0F) | (((q2 >> 4) & 0x03) << 4)
    p3 = ((q4_y >> 4) & 0x0F) | (((q2 >> 6) & 0x03) << 4)

    codes = torch.stack([p0, p1, p2, p3], dim=2).reshape(n, k // 32, 32)
    sgn = torch.where((codes & 0x20) != 0, -1.0, 1.0)
    vals = sgn * pos[(codes & 0x1F).to(torch.long)]
    sc = torch.pow(2.0, sf.to(torch.int32) - 127).to(torch.float32).unsqueeze(-1)
    return (vals * sc).reshape(n, k).to(dtype)
