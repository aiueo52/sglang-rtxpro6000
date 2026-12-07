// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 aiueo52 and contributors
// CPU 4-bit N-gram PLE PTQ (arXiv:2610.31646, Chung & Du 2026)
//   - Zero GPU / Zero VRAM!
//   - Packs FP8 E4M3 PLE table [N, 160] (51.2 GB) -> 4-bit Gaussian Lloyd-Max
//     + 3-iter Error-fitted FP16 per-row scale [N, 82] (26.24 GB, -48.75% RAM).
//   - Fast OpenMP multi-threaded CPU packer & on-the-fly decode gatherer.

#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace hb_ple_q4 {

// Exact 16-level Gaussian N(0,1) Lloyd-Max codebook (arXiv:2610.31646)
static constexpr float LM4_POS[8] = {
    0.128397f, 0.388047f, 0.656756f, 0.942343f,
    1.256173f, 1.618050f, 2.069017f, 2.732596f,
};

static constexpr float LM4_POS_MID[7] = {
    0.5f * (LM4_POS[0] + LM4_POS[1]),
    0.5f * (LM4_POS[1] + LM4_POS[2]),
    0.5f * (LM4_POS[2] + LM4_POS[3]),
    0.5f * (LM4_POS[3] + LM4_POS[4]),
    0.5f * (LM4_POS[4] + LM4_POS[5]),
    0.5f * (LM4_POS[5] + LM4_POS[6]),
    0.5f * (LM4_POS[6] + LM4_POS[7]),
};

static constexpr float LM4_CB[16] = {
    -2.732596f, -2.069017f, -1.618050f, -1.256173f,
    -0.942343f, -0.656756f, -0.388047f, -0.128397f,
     0.128397f,  0.388047f,  0.656756f,  0.942343f,
     1.256173f,  1.618050f,  2.069017f,  2.732596f,
};

// Exact IEEE/OCP float8_e4m3fn -> float32 table (256 entries, 1 KB L1 resident)
struct Fp8Lut {
  float e4m3[256];
  float lm4_lo[256];
  float lm4_hi[256];

  Fp8Lut() {
    for (int i = 0; i < 256; ++i) {
      int s = (i >> 7) & 1;
      int e = (i >> 3) & 0xF;
      int m = i & 0x7;
      float val = 0.f;
      if (e == 15 && m == 7) {
        val = 0.f;  // NaN mapped cleanly to 0 for safe PTQ
      } else if (e == 0) {
        val = std::ldexp(static_cast<float>(m) / 8.0f, -6);
      } else {
        val = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
      }
      e4m3[i] = s ? -val : val;
      lm4_lo[i] = LM4_CB[i & 0xF];
      lm4_hi[i] = LM4_CB[(i >> 4) & 0xF];
    }
  }
};

static const Fp8Lut g_lut;

static inline uint16_t f32_to_f16_bits(float v) {
  c10::Half h(v);
  return h.x;
}

static inline float f16_bits_to_f32(uint16_t bits) {
  c10::Half h;
  h.x = bits;
  return static_cast<float>(h);
}

static inline uint16_t f32_to_bf16_bits(float v) {
  c10::BFloat16 b(v);
  return b.x;
}

// Pack [num_rows, dim] FP8 E4M3 (raw uint8 view) -> [num_rows, dim/2 + 2] packed Q4
void pack_fp8_to_q4_cpu(
    torch::Tensor src_fp8,
    torch::Tensor dst_q4,
    int64_t n_iter,
    int64_t num_threads) {
  TORCH_CHECK(src_fp8.device().is_cpu() && src_fp8.is_contiguous());
  TORCH_CHECK(dst_q4.device().is_cpu() && dst_q4.is_contiguous() && dst_q4.scalar_type() == torch::kUInt8);
  TORCH_CHECK(src_fp8.dim() == 2 && dst_q4.dim() == 2);

  int64_t const num_rows = src_fp8.size(0);
  int64_t const dim = src_fp8.size(1);
  TORCH_CHECK(dim > 0 && (dim % 2 == 0) && dim <= 1024);
  int64_t const packed_w = dim / 2;
  int64_t const row_bytes = packed_w + 2;
  TORCH_CHECK(dst_q4.size(0) == num_rows && dst_q4.size(1) == row_bytes);

  uint8_t const* src_ptr = reinterpret_cast<uint8_t const*>(src_fp8.data_ptr());
  uint8_t* dst_ptr = dst_q4.data_ptr<uint8_t>();
  float const* e4m3_lut = g_lut.e4m3;
  int const iters = static_cast<int>(std::max<int64_t>(0, std::min<int64_t>(n_iter, 8)));

#ifdef _OPENMP
  int nthr = (num_threads > 0) ? static_cast<int>(num_threads) : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
  for (int64_t r = 0; r < num_rows; ++r) {
    uint8_t const* srow = src_ptr + r * dim;
    uint8_t* drow = dst_ptr + r * row_bytes;
    float vals[1024];
    float sum_sq = 0.f;
    for (int64_t j = 0; j < dim; ++j) {
      float v = e4m3_lut[srow[j]];
      vals[j] = v;
      sum_sq += v * v;
    }
    float s = std::sqrt(sum_sq / static_cast<float>(dim));
    if (s < 1e-8f) s = 1e-8f;

    // Alternating least-squares Error-fitted row scale (arXiv:2610.31646)
    for (int it = 0; it < iters; ++it) {
      float inv_s = 1.0f / s;
      float num = 0.f, den = 0.f;
      for (int64_t j = 0; j < dim; ++j) {
        float av = std::fabs(vals[j]);
        float nrm = av * inv_s;
        int m = (nrm >= LM4_POS_MID[0]) + (nrm >= LM4_POS_MID[1]) +
                (nrm >= LM4_POS_MID[2]) + (nrm >= LM4_POS_MID[3]) +
                (nrm >= LM4_POS_MID[4]) + (nrm >= LM4_POS_MID[5]) +
                (nrm >= LM4_POS_MID[6]);
        float c = LM4_POS[m];
        num += av * c;
        den += c * c;
      }
      s = (den > 1e-12f) ? std::max(num / den, 1e-8f) : 1e-8f;
    }

    // Quantize row scale to FP16 and pack final 4-bit indices against the FP16 scale
    uint16_t s16_bits = f32_to_f16_bits(s);
    float s_q = f16_bits_to_f32(s16_bits);
    float inv_sq = (s_q > 1e-12f) ? (1.0f / s_q) : 0.0f;

    for (int64_t j = 0; j < packed_w; ++j) {
      float v0 = vals[2 * j];
      float v1 = vals[2 * j + 1];
      float a0 = std::fabs(v0) * inv_sq;
      float a1 = std::fabs(v1) * inv_sq;
      int m0 = (a0 >= LM4_POS_MID[0]) + (a0 >= LM4_POS_MID[1]) +
               (a0 >= LM4_POS_MID[2]) + (a0 >= LM4_POS_MID[3]) +
               (a0 >= LM4_POS_MID[4]) + (a0 >= LM4_POS_MID[5]) +
               (a0 >= LM4_POS_MID[6]);
      int m1 = (a1 >= LM4_POS_MID[0]) + (a1 >= LM4_POS_MID[1]) +
               (a1 >= LM4_POS_MID[2]) + (a1 >= LM4_POS_MID[3]) +
               (a1 >= LM4_POS_MID[4]) + (a1 >= LM4_POS_MID[5]) +
               (a1 >= LM4_POS_MID[6]);
      uint8_t q0 = static_cast<uint8_t>((v0 < 0.f) ? (7 - m0) : (8 + m0));
      uint8_t q1 = static_cast<uint8_t>((v1 < 0.f) ? (7 - m1) : (8 + m1));
      drow[j] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
    }
    drow[packed_w] = static_cast<uint8_t>(s16_bits & 0xFFu);
    drow[packed_w + 1] = static_cast<uint8_t>((s16_bits >> 8) & 0xFFu);
  }
}

// Fast CPU on-the-fly 4-bit Lloyd-Max gather -> BF16
void gather_q4_to_bf16_cpu(
    torch::Tensor table_q4,
    torch::Tensor ids_i64,
    torch::Tensor out_bf16,
    double weight_scale,
    int64_t num_threads) {
  TORCH_CHECK(table_q4.device().is_cpu() && table_q4.is_contiguous() && table_q4.scalar_type() == torch::kUInt8);
  TORCH_CHECK(ids_i64.device().is_cpu() && ids_i64.is_contiguous() && ids_i64.scalar_type() == torch::kInt64);
  TORCH_CHECK(out_bf16.device().is_cpu() && out_bf16.is_contiguous() && out_bf16.scalar_type() == torch::kBFloat16);

  int64_t const num_rows = table_q4.size(0);
  int64_t const row_bytes = table_q4.size(1);
  int64_t const packed_w = row_bytes - 2;
  int64_t const dim = packed_w * 2;
  int64_t const num_ids = ids_i64.numel();
  TORCH_CHECK(out_bf16.numel() == num_ids * dim);

  uint8_t const* tbl = table_q4.data_ptr<uint8_t>();
  int64_t const* ids = ids_i64.data_ptr<int64_t>();
  uint16_t* out = reinterpret_cast<uint16_t*>(out_bf16.data_ptr<at::BFloat16>());
  float const ws = static_cast<float>(weight_scale);
  float const* lo_lut = g_lut.lm4_lo;
  float const* hi_lut = g_lut.lm4_hi;

#ifdef _OPENMP
  int nthr = (num_threads > 0) ? static_cast<int>(num_threads) : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nthr) if (num_ids >= 64)
#endif
  for (int64_t i = 0; i < num_ids; ++i) {
    int64_t const idx = ids[i];
    uint16_t* dst = out + i * dim;
    if (idx < 0 || idx >= num_rows) {
      std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(uint16_t));
      continue;
    }
    uint8_t const* srow = tbl + idx * row_bytes;
    uint16_t s16 = static_cast<uint16_t>(srow[packed_w]) |
                   (static_cast<uint16_t>(srow[packed_w + 1]) << 8);
    float const scale = f16_bits_to_f32(s16) * ws;
    for (int64_t j = 0; j < packed_w; ++j) {
      uint8_t b = srow[j];
      dst[2 * j] = f32_to_bf16_bits(lo_lut[b] * scale);
      dst[2 * j + 1] = f32_to_bf16_bits(hi_lut[b] * scale);
    }
  }
}

// Fast CPU FP8 baseline gather -> BF16 (for exact apples-to-apples latency comparison)
void gather_fp8_to_bf16_cpu(
    torch::Tensor table_fp8,
    torch::Tensor ids_i64,
    torch::Tensor out_bf16,
    double weight_scale,
    int64_t num_threads) {
  TORCH_CHECK(table_fp8.device().is_cpu() && table_fp8.is_contiguous());
  TORCH_CHECK(ids_i64.device().is_cpu() && ids_i64.is_contiguous() && ids_i64.scalar_type() == torch::kInt64);
  TORCH_CHECK(out_bf16.device().is_cpu() && out_bf16.is_contiguous() && out_bf16.scalar_type() == torch::kBFloat16);

  int64_t const num_rows = table_fp8.size(0);
  int64_t const dim = table_fp8.size(1);
  int64_t const num_ids = ids_i64.numel();
  TORCH_CHECK(out_bf16.numel() == num_ids * dim);

  uint8_t const* tbl = reinterpret_cast<uint8_t const*>(table_fp8.data_ptr());
  int64_t const* ids = ids_i64.data_ptr<int64_t>();
  uint16_t* out = reinterpret_cast<uint16_t*>(out_bf16.data_ptr<at::BFloat16>());
  float const ws = static_cast<float>(weight_scale);
  float const* e4m3_lut = g_lut.e4m3;

#ifdef _OPENMP
  int nthr = (num_threads > 0) ? static_cast<int>(num_threads) : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nthr) if (num_ids >= 64)
#endif
  for (int64_t i = 0; i < num_ids; ++i) {
    int64_t const idx = ids[i];
    uint16_t* dst = out + i * dim;
    if (idx < 0 || idx >= num_rows) {
      std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(uint16_t));
      continue;
    }
    uint8_t const* srow = tbl + idx * dim;
    for (int64_t j = 0; j < dim; ++j) {
      dst[j] = f32_to_bf16_bits(e4m3_lut[srow[j]] * ws);
    }
  }
}

}  // namespace hb_ple_q4

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_fp8_to_q4_cpu", &hb_ple_q4::pack_fp8_to_q4_cpu,
        "Pack FP8 E4M3 PLE rows [N, dim] -> 4-bit Lloyd-Max + FP16 scale [N, dim/2+2]");
  m.def("gather_q4_to_bf16_cpu", &hb_ple_q4::gather_q4_to_bf16_cpu,
        "Gather & dequantize 4-bit Lloyd-Max PLE rows on CPU -> BF16");
  m.def("gather_fp8_to_bf16_cpu", &hb_ple_q4::gather_fp8_to_bf16_cpu,
        "Gather & dequantize FP8 E4M3 PLE rows on CPU -> BF16");
}
