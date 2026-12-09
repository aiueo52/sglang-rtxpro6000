// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 aiueo52 and contributors
// CPU 4-bit N-gram PLE PTQ (arXiv:2610.31646, Chung & Du 2026)
//   - Zero GPU / Zero VRAM!
//   - Packs FP8 E4M3 PLE table [N, 160] (51.2 GB) -> 4-bit Gaussian Lloyd-Max
//     + 3-iter Error-fitted FP16 per-row scale [N, 82] (26.24 GB, -48.75% RAM).
//   - Zen 5 AVX-512 / AVX-512-BF16 / F16C SIMD + software prefetch + THP madvise
//     + adaptive CCD-aware OpenMP packer & on-the-fly decode gatherer.

#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace hb_ple_q4 {

// Exact 16-level Gaussian N(0,1) Lloyd-Max codebook (arXiv:2610.31646)
alignas(64) static constexpr float LM4_POS[16] = {
    0.128397f, 0.388047f, 0.656756f, 0.942343f,
    1.256173f, 1.618050f, 2.069017f, 2.732596f,
    0.128397f, 0.388047f, 0.656756f, 0.942343f,
    1.256173f, 1.618050f, 2.069017f, 2.732596f,
};

alignas(64) static constexpr float LM4_POS_SQ[16] = {
    0.128397f * 0.128397f, 0.388047f * 0.388047f,
    0.656756f * 0.656756f, 0.942343f * 0.942343f,
    1.256173f * 1.256173f, 1.618050f * 1.618050f,
    2.069017f * 2.069017f, 2.732596f * 2.732596f,
    0.128397f * 0.128397f, 0.388047f * 0.388047f,
    0.656756f * 0.656756f, 0.942343f * 0.942343f,
    1.256173f * 1.256173f, 1.618050f * 1.618050f,
    2.069017f * 2.069017f, 2.732596f * 2.732596f,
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

alignas(64) static constexpr float LM4_CB[16] = {
    -2.732596f, -2.069017f, -1.618050f, -1.256173f,
    -0.942343f, -0.656756f, -0.388047f, -0.128397f,
     0.128397f,  0.388047f,  0.656756f,  0.942343f,
     1.256173f,  1.618050f,  2.069017f,  2.732596f,
};

// Exact IEEE/OCP float8_e4m3fn -> float32 table (256 entries, 1 KB L1 resident)
// plus 128-entry non-negative E4M3 -> exact FP16 bits table (256 B = 4 ZMMs)
// since every E4M3 magnitude is represented with zero rounding error in FP16.
struct Fp8Lut {
  alignas(64) float e4m3[256];
  alignas(64) uint16_t e4m3_abs_fp16[128];
  alignas(64) float lm4_lo[256];
  alignas(64) float lm4_hi[256];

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
      if (i < 128) {
        c10::Half h(val);
        e4m3_abs_fp16[i] = h.x;
      }
      lm4_lo[i] = LM4_CB[i & 0xF];
      lm4_hi[i] = LM4_CB[(i >> 4) & 0xF];
    }
  }
};

static const Fp8Lut g_lut;

static inline uint16_t f32_to_f16_bits(float v) {
#if defined(__F16C__)
  return static_cast<uint16_t>(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
  c10::Half h(v);
  return h.x;
#endif
}

static inline float f16_bits_to_f32(uint16_t bits) {
#if defined(__F16C__)
  return _cvtsh_ss(bits);
#else
  c10::Half h;
  h.x = bits;
  return static_cast<float>(h);
#endif
}

static inline uint16_t f32_to_bf16_bits(float v) {
  c10::BFloat16 b(v);
  return b.x;
}

static inline void prefetch_row_lines(uint8_t const* ptr, int64_t row_bytes) {
#if defined(__x86_64__) || defined(_M_X64)
  char const* p = reinterpret_cast<char const*>(ptr);
  _mm_prefetch(p, _MM_HINT_T0);
  if (row_bytes > 64) {
    _mm_prefetch(p + 64, _MM_HINT_T0);
  }
  if (row_bytes > 128) {
    _mm_prefetch(p + 128, _MM_HINT_T0);
  }
  // Always prefetch the tail byte so unaligned rows crossing a 64B boundary
  // pull their final cache line as well.
  if (row_bytes > 1) {
    _mm_prefetch(p + row_bytes - 1, _MM_HINT_T0);
  }
#else
  (void)ptr;
  (void)row_bytes;
#endif
}

// Choose an OpenMP thread count that avoids barrier overhead on small batches,
// stays inside a single 6-core Zen 5 CCD on medium batches, and avoids SMT
// oversubscription on memory-latency-bound gathers.
static inline int choose_gather_threads(int64_t num_ids, int64_t num_threads) {
#ifdef _OPENMP
  if (num_ids < 64) {
    return 1;
  }
  int max_t = (num_threads > 0) ? static_cast<int>(num_threads) : omp_get_max_threads();
  if (num_threads <= 0) {
    // Cap default gather threads to physical cores (half of SMT threads if > 24).
    int phys_cap = (max_t > 24) ? (max_t / 2) : max_t;
    max_t = std::max(1, phys_cap);
    if (num_ids < 512) {
      // Stay within one CCD (6 cores on Threadripper 9960X) to avoid cross-CCD barrier.
      int ccd_cap = std::min(max_t, 6);
      int by_work = static_cast<int>(num_ids / 32);
      return std::max(1, std::min(ccd_cap, by_work));
    }
    int by_work = static_cast<int>(std::max<int64_t>(6, num_ids / 64));
    return std::max(1, std::min(max_t, by_work));
  }
  int by_work = static_cast<int>(num_ids / 16);
  return std::max(1, std::min(max_t, by_work));
#else
  (void)num_ids;
  (void)num_threads;
  return 1;
#endif
}

// Page-aligned madvise helper for large host PLE tables (THP 2MB + WILLNEED).
int64_t advise_table_cpu(torch::Tensor table, bool hugepage, bool willneed) {
  TORCH_CHECK(table.device().is_cpu() && table.is_contiguous());
#if defined(__linux__)
  size_t const nbytes = static_cast<size_t>(table.numel()) * static_cast<size_t>(table.element_size());
  if (nbytes == 0) {
    return 0;
  }
  long const ps = sysconf(_SC_PAGESIZE);
  size_t const page_size = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
  uintptr_t const raw_addr = reinterpret_cast<uintptr_t>(table.data_ptr());
  uintptr_t const aligned_addr = raw_addr & ~(page_size - 1);
  size_t const aligned_len = ((raw_addr + nbytes - aligned_addr) + page_size - 1) & ~(page_size - 1);
  int rc = 0;
#ifdef MADV_HUGEPAGE
  if (hugepage) {
    if (madvise(reinterpret_cast<void*>(aligned_addr), aligned_len, MADV_HUGEPAGE) != 0) {
      rc = -1;
    }
  }
#else
  (void)hugepage;
#endif
#ifdef MADV_WILLNEED
  if (willneed) {
    if (madvise(reinterpret_cast<void*>(aligned_addr), aligned_len, MADV_WILLNEED) != 0) {
      rc = -1;
    }
  }
#else
  (void)willneed;
#endif
  return rc;
#else
  (void)hugepage;
  (void)willneed;
  return 0;
#endif
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)

// 3-level binary search over 7 sorted positive Lloyd-Max midpoints (3 vcmpps vs 7).
static inline __m512i bucketize_pos8_avx512(
    __m512 const nrm,
    __m512 const m0,
    __m512 const m1,
    __m512 const m2,
    __m512 const m3,
    __m512 const m4,
    __m512 const m5,
    __m512 const m6) {
  __mmask16 const k_hi = _mm512_cmp_ps_mask(nrm, m3, _CMP_GE_OQ);
  __m512 const t1 = _mm512_mask_blend_ps(k_hi, m1, m5);
  __mmask16 const k_mid = _mm512_cmp_ps_mask(nrm, t1, _CMP_GE_OQ);
  __m512 const t0_lo = _mm512_mask_blend_ps(k_mid, m0, m2);
  __m512 const t0_hi = _mm512_mask_blend_ps(k_mid, m4, m6);
  __m512 const t0 = _mm512_mask_blend_ps(k_hi, t0_lo, t0_hi);
  __mmask16 const k_lo = _mm512_cmp_ps_mask(nrm, t0, _CMP_GE_OQ);
  __m512i idx = _mm512_maskz_mov_epi32(k_hi, _mm512_set1_epi32(4));
  idx = _mm512_mask_or_epi32(idx, k_mid, idx, _mm512_set1_epi32(2));
  idx = _mm512_mask_or_epi32(idx, k_lo, idx, _mm512_set1_epi32(1));
  return idx;
}

// Pack 16 float32 values into 8 packed Q4 bytes (2 nibbles per byte).
static inline uint64_t pack_16_q4_avx512(
    __m512 const av,
    __mmask16 const neg_mask,
    __m512 const v_inv_sq,
    __m512 const m0,
    __m512 const m1,
    __m512 const m2,
    __m512 const m3,
    __m512 const m4,
    __m512 const m5,
    __m512 const m6) {
  __m512 const a = _mm512_mul_ps(av, v_inv_sq);
  __m512i const idx = bucketize_pos8_avx512(a, m0, m1, m2, m3, m4, m5, m6);

  // q = neg ? (7 - m) : (8 + m)
  __m512i const q_pos = _mm512_add_epi32(_mm512_set1_epi32(8), idx);
  __m512i const q = _mm512_mask_sub_epi32(q_pos, neg_mask, _mm512_set1_epi32(7), idx);
  __m128i const q8 = _mm512_cvtepi32_epi8(q);

  // Pack pairs (q8[2k] | (q8[2k+1] << 4)) into low 8 bytes via maddubs:
  // multiply even bytes by 1, odd bytes by 16, sum pairs into 8 uint16 lanes, packus -> 8 bytes!
  __m128i const mul_pair = _mm_set1_epi16(0x1001);  // lo byte=1, hi byte=16
  __m128i const pairs16 = _mm_maddubs_epi16(q8, mul_pair);
  __m128i const packed8 = _mm_packus_epi16(pairs16, pairs16);
  return static_cast<uint64_t>(_mm_cvtsi128_si64(packed8));
}

// Fast AVX-512 specialized packer for dim == 160 (10 ZMMs, 0 vgather, 3-step binsearch!)
static inline void pack_row_dim160_avx512(
    uint8_t const* srow,
    uint8_t* drow,
    int const iters,
    __m512i const fp16_lut0,
    __m512i const fp16_lut1,
    __m512i const fp16_lut2,
    __m512i const fp16_lut3,
    __m512 const m0,
    __m512 const m1,
    __m512 const m2,
    __m512 const m3,
    __m512 const m4,
    __m512 const m5,
    __m512 const m6,
    __m512 const pos_cb,
    __m512 const pos_cb_sq) {
  __m512 av[10];
  __mmask16 neg_m[10];
  __m512 const zero_f = _mm512_setzero_ps();
  __m512i const mask7f = _mm512_set1_epi16(0x007F);
  __m512i const bit6 = _mm512_set1_epi16(0x0040);
  __m512i const bit7 = _mm512_set1_epi16(0x0080);
  __m512 sum_sq_v0 = zero_f;
  __m512 sum_sq_v1 = zero_f;

  // Decode 32 FP8 bytes/iter (5 x 32 = 160) via in-register 4-ZMM vpermi2w FP16 LUT.
  for (int g = 0; g < 5; ++g) {
    __m256i const b32 = _mm256_loadu_si256(reinterpret_cast<__m256i const*>(srow + g * 32));
    __m512i const w32 = _mm512_cvtepu8_epi16(b32);
    __mmask32 const sign32 = _mm512_test_epi16_mask(w32, bit7);
    __m512i const abs16 = _mm512_and_si512(w32, mask7f);
    __mmask32 const hi_m = _mm512_test_epi16_mask(abs16, bit6);
    __m512i const h_lo = _mm512_permutex2var_epi16(fp16_lut0, abs16, fp16_lut1);
    __m512i const h_hi = _mm512_permutex2var_epi16(fp16_lut2, abs16, fp16_lut3);
    __m512i const h32 = _mm512_mask_mov_epi16(h_lo, hi_m, h_hi);
    __m512 const f0 = _mm512_cvtph_ps(_mm512_castsi512_si256(h32));
    __m512 const f1 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(h32, 1));
    av[2 * g] = f0;
    av[2 * g + 1] = f1;
    // Match exact scalar `v < 0.0f` (exclude -0.0 and -NaN which both map to 0.0f).
    neg_m[2 * g] = static_cast<__mmask16>(sign32 & 0xFFFFu) & _mm512_cmp_ps_mask(f0, zero_f, _CMP_GT_OQ);
    neg_m[2 * g + 1] = static_cast<__mmask16>(sign32 >> 16) & _mm512_cmp_ps_mask(f1, zero_f, _CMP_GT_OQ);
    sum_sq_v0 = _mm512_fmadd_ps(f0, f0, sum_sq_v0);
    sum_sq_v1 = _mm512_fmadd_ps(f1, f1, sum_sq_v1);
  }
  float sum_sq = _mm512_reduce_add_ps(_mm512_add_ps(sum_sq_v0, sum_sq_v1));
  float s = std::sqrt(sum_sq * (1.0f / 160.0f));
  if (s < 1e-8f) s = 1e-8f;

  for (int it = 0; it < iters; ++it) {
    __m512 const v_inv_s = _mm512_set1_ps(1.0f / s);
    __m512 num_v0 = zero_f, num_v1 = zero_f;
    __m512 den_v0 = zero_f, den_v1 = zero_f;
    for (int k = 0; k < 10; ++k) {
      __m512 const nrm = _mm512_mul_ps(av[k], v_inv_s);
      __m512i const idx = bucketize_pos8_avx512(nrm, m0, m1, m2, m3, m4, m5, m6);
      __m512 const c = _mm512_permutexvar_ps(idx, pos_cb);
      __m512 const c2 = _mm512_permutexvar_ps(idx, pos_cb_sq);
      if (k & 1) {
        num_v1 = _mm512_fmadd_ps(av[k], c, num_v1);
        den_v1 = _mm512_add_ps(den_v1, c2);
      } else {
        num_v0 = _mm512_fmadd_ps(av[k], c, num_v0);
        den_v0 = _mm512_add_ps(den_v0, c2);
      }
    }
    float const num = _mm512_reduce_add_ps(_mm512_add_ps(num_v0, num_v1));
    float const den = _mm512_reduce_add_ps(_mm512_add_ps(den_v0, den_v1));
    s = (den > 1e-12f) ? std::max(num / den, 1e-8f) : 1e-8f;
  }

  uint16_t const s16_bits = f32_to_f16_bits(s);
  float const s_q = f16_bits_to_f32(s16_bits);
  __m512 const v_inv_sq = _mm512_set1_ps((s_q > 1e-12f) ? (1.0f / s_q) : 0.0f);

  for (int k = 0; k < 10; ++k) {
    uint64_t const p8 = pack_16_q4_avx512(
        av[k], neg_m[k], v_inv_sq, m0, m1, m2, m3, m4, m5, m6);
    std::memcpy(drow + k * 8, &p8, sizeof(uint64_t));
  }
  drow[80] = static_cast<uint8_t>(s16_bits & 0xFFu);
  drow[81] = static_cast<uint8_t>((s16_bits >> 8) & 0xFFu);
}

// Convert 2x16 finite float32 -> 32 packed bfloat16 (lo16 in lanes 0..15, hi16 in lanes 16..31).
static inline __m512i cvt2_f32_to_bf16_exact(__m512 lo16, __m512 hi16, bool can_use_bf16_hw) {
#if defined(__AVX512BF16__)
  if (can_use_bf16_hw) {
    // _mm512_cvtne2ps_pbh(a, b) puts b in lower 16 lanes, a in upper 16 lanes.
    return reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(hi16, lo16));
  }
#else
  (void)can_use_bf16_hw;
#endif
  // 100% bit-exact IEEE RNE matching c10::BFloat16 for all finite floats (incl. subnormals)
  __m512i const u0 = _mm512_castps_si512(lo16);
  __m512i const u1 = _mm512_castps_si512(hi16);
  __m512i const bias = _mm512_set1_epi32(0x7FFF);
  __m512i const one = _mm512_set1_epi32(1);
  __m512i const b0 = _mm512_srli_epi32(
      _mm512_add_epi32(u0, _mm512_add_epi32(bias, _mm512_and_si512(_mm512_srli_epi32(u0, 16), one))),
      16);
  __m512i const b1 = _mm512_srli_epi32(
      _mm512_add_epi32(u1, _mm512_add_epi32(bias, _mm512_and_si512(_mm512_srli_epi32(u1, 16), one))),
      16);
  __m256i const h0 = _mm512_cvtepi32_epi16(b0);
  __m256i const h1 = _mm512_cvtepi32_epi16(b1);
  return _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1);
}

#endif  // AVX-512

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

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
  if (dim == 160) {
    uint16_t const* fp16_lut = g_lut.e4m3_abs_fp16;
#ifdef _OPENMP
    int nthr = (num_threads > 0) ? static_cast<int>(num_threads) : omp_get_max_threads();
#pragma omp parallel num_threads(nthr)
#endif
    {
      __m512i const fp16_lut0 = _mm512_load_si512(fp16_lut + 0);
      __m512i const fp16_lut1 = _mm512_load_si512(fp16_lut + 32);
      __m512i const fp16_lut2 = _mm512_load_si512(fp16_lut + 64);
      __m512i const fp16_lut3 = _mm512_load_si512(fp16_lut + 96);
      __m512 const m0 = _mm512_set1_ps(LM4_POS_MID[0]);
      __m512 const m1 = _mm512_set1_ps(LM4_POS_MID[1]);
      __m512 const m2 = _mm512_set1_ps(LM4_POS_MID[2]);
      __m512 const m3 = _mm512_set1_ps(LM4_POS_MID[3]);
      __m512 const m4 = _mm512_set1_ps(LM4_POS_MID[4]);
      __m512 const m5 = _mm512_set1_ps(LM4_POS_MID[5]);
      __m512 const m6 = _mm512_set1_ps(LM4_POS_MID[6]);
      __m512 const pos_cb = _mm512_load_ps(LM4_POS);
      __m512 const pos_cb_sq = _mm512_load_ps(LM4_POS_SQ);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int64_t r = 0; r < num_rows; ++r) {
        if (r + 4 < num_rows) {
          _mm_prefetch(reinterpret_cast<char const*>(src_ptr + (r + 4) * 160), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<char const*>(src_ptr + (r + 4) * 160 + 64), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<char const*>(src_ptr + (r + 4) * 160 + 128), _MM_HINT_T0);
        }
        pack_row_dim160_avx512(
            src_ptr + r * 160,
            dst_ptr + r * 82,
            iters,
            fp16_lut0, fp16_lut1, fp16_lut2, fp16_lut3,
            m0, m1, m2, m3, m4, m5, m6,
            pos_cb, pos_cb_sq);
      }
    }
    return;
  }
#endif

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

// Fast CPU on-the-fly 4-bit Lloyd-Max gather -> BF16 (100% bit-exact with scalar)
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
  if (num_ids == 0) {
    return;
  }

  uint8_t const* tbl = table_q4.data_ptr<uint8_t>();
  int64_t const* ids = ids_i64.data_ptr<int64_t>();
  uint16_t* out = reinterpret_cast<uint16_t*>(out_bf16.data_ptr<at::BFloat16>());
  float const ws = static_cast<float>(weight_scale);
  float const* lo_lut = g_lut.lm4_lo;
  float const* hi_lut = g_lut.lm4_hi;
  bool const ws_finite = std::isfinite(ws);
  bool const ws_safe_bf16_hw = ws_finite && (ws == 0.0f || std::fabs(ws) >= 1e-25f);
  int const nthr = choose_gather_threads(num_ids, num_threads);
  constexpr int64_t PF = 8;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
#ifdef _OPENMP
#pragma omp parallel num_threads(nthr) if (nthr > 1)
#endif
  {
    __m512 const cb_zmm = _mm512_load_ps(LM4_CB);
    __m512i const mask_0f = _mm512_set1_epi32(0x0F);
    // Interleave v_lo[0..15] and v_hi[0..15] into sequential [0..15] and [16..31]
    __m512i const perm_lo = _mm512_setr_epi32(
        0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    __m512i const perm_hi = _mm512_setr_epi32(
        8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);

#ifdef _OPENMP
    int const tid = omp_get_thread_num();
    int const nt = omp_get_num_threads();
#else
    int const tid = 0;
    int const nt = 1;
#endif
    int64_t const start = (num_ids * tid) / nt;
    int64_t const end = (num_ids * (tid + 1)) / nt;

    // Prefetch prologue: saturate DRAM MLP before row 0 stalls.
    int64_t const pf_init_end = std::min(end, start + PF);
    for (int64_t p = start; p < pf_init_end; ++p) {
      int64_t const pidx = ids[p];
      if (pidx >= 0 && pidx < num_rows) {
        prefetch_row_lines(tbl + pidx * row_bytes, row_bytes);
      }
    }

    for (int64_t i = start; i < end; ++i) {
      if (i + PF < end) {
        int64_t const pidx = ids[i + PF];
        if (pidx >= 0 && pidx < num_rows) {
          prefetch_row_lines(tbl + pidx * row_bytes, row_bytes);
        }
      }

      int64_t const idx = ids[i];
      uint16_t* dst = out + i * dim;
      if (idx < 0 || idx >= num_rows) {
        std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(uint16_t));
        continue;
      }
      uint8_t const* srow = tbl + idx * row_bytes;
      uint16_t const s16 = static_cast<uint16_t>(srow[packed_w]) |
                           (static_cast<uint16_t>(srow[packed_w + 1]) << 8);
      float const scale = f16_bits_to_f32(s16) * ws;

      // Keep NaN/Inf edge cases 100% bit-identical via scalar c10::BFloat16.
      if (__builtin_expect(((s16 & 0x7C00u) == 0x7C00u) || !ws_finite || !std::isfinite(scale), 0)) {
        for (int64_t j = 0; j < packed_w; ++j) {
          uint8_t b = srow[j];
          dst[2 * j] = f32_to_bf16_bits(lo_lut[b] * scale);
          dst[2 * j + 1] = f32_to_bf16_bits(hi_lut[b] * scale);
        }
        continue;
      }

      __m512 const v_scale = _mm512_set1_ps(scale);
      int64_t j = 0;
      for (; j + 16 <= packed_w; j += 16) {
        __m128i const raw16 = _mm_loadu_si128(reinterpret_cast<__m128i const*>(srow + j));
        __m512i const bytes32 = _mm512_cvtepu8_epi32(raw16);
        __m512i const lo_idx = _mm512_and_si512(bytes32, mask_0f);
        __m512i const hi_idx = _mm512_srli_epi32(bytes32, 4);
        __m512 const v_lo = _mm512_mul_ps(_mm512_permutexvar_ps(lo_idx, cb_zmm), v_scale);
        __m512 const v_hi = _mm512_mul_ps(_mm512_permutexvar_ps(hi_idx, cb_zmm), v_scale);
        __m512 const v_first16 = _mm512_permutex2var_ps(v_lo, perm_lo, v_hi);
        __m512 const v_second16 = _mm512_permutex2var_ps(v_lo, perm_hi, v_hi);
        __m512i const out32 = cvt2_f32_to_bf16_exact(v_first16, v_second16, ws_safe_bf16_hw);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + 2 * j), out32);
      }
      for (; j < packed_w; ++j) {
        uint8_t b = srow[j];
        dst[2 * j] = f32_to_bf16_bits(lo_lut[b] * scale);
        dst[2 * j + 1] = f32_to_bf16_bits(hi_lut[b] * scale);
      }
    }
  }
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr) if (nthr > 1)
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
#endif
}

// Fast CPU FP8 baseline gather -> BF16 (100% bit-exact, register-LUT AVX-512 + prefetch)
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
  if (num_ids == 0) {
    return;
  }

  uint8_t const* tbl = reinterpret_cast<uint8_t const*>(table_fp8.data_ptr());
  int64_t const* ids = ids_i64.data_ptr<int64_t>();
  uint16_t* out = reinterpret_cast<uint16_t*>(out_bf16.data_ptr<at::BFloat16>());
  float const ws = static_cast<float>(weight_scale);
  uint32_t ws_bits = 0;
  std::memcpy(&ws_bits, &ws, sizeof(ws_bits));

  // Build exact 256-entry FP8 -> BF16 LUT once per unique weight_scale (thread-local).
  thread_local bool tl_lut_valid = false;
  thread_local uint32_t tl_ws_bits = 0;
  alignas(64) thread_local uint16_t tl_bf16_lut[256];
  if (!tl_lut_valid || tl_ws_bits != ws_bits) {
    float const* e4m3_lut = g_lut.e4m3;
    for (int k = 0; k < 256; ++k) {
      tl_bf16_lut[k] = f32_to_bf16_bits(e4m3_lut[k] * ws);
    }
    tl_ws_bits = ws_bits;
    tl_lut_valid = true;
  }
  uint16_t const* bf16_lut = tl_bf16_lut;
  int const nthr = choose_gather_threads(num_ids, num_threads);
  constexpr int64_t PF = 8;

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#ifdef _OPENMP
#pragma omp parallel num_threads(nthr) if (nthr > 1)
#endif
  {
    // Entire 256-entry uint16 BF16 LUT sits in 8 ZMM registers (0 L1d LUT reads!).
    __m512i const t0 = _mm512_load_si512(reinterpret_cast<__m512i const*>(bf16_lut + 0));
    __m512i const t1 = _mm512_load_si512(reinterpret_cast<__m512i const*>(bf16_lut + 32));
    __m512i const t2 = _mm512_load_si512(reinterpret_cast<__m512i const*>(bf16_lut + 64));
    __m512i const t3 = _mm512_load_si512(reinterpret_cast<__m512i const*>(bf16_lut + 96));
    __m512i const t4 = _mm512_load_si512(reinterpret_cast<__m512i const*>(bf16_lut + 128));
    __m512i const t5 = _mm512_load_si512(reinterpret_cast<__m512i const*>(bf16_lut + 160));
    __m512i const t6 = _mm512_load_si512(reinterpret_cast<__m512i const*>(bf16_lut + 192));
    __m512i const t7 = _mm512_load_si512(reinterpret_cast<__m512i const*>(bf16_lut + 224));
    __m512i const v_bit6 = _mm512_set1_epi16(0x40);
    __m512i const v_bit7 = _mm512_set1_epi16(0x80);

#ifdef _OPENMP
    int const tid = omp_get_thread_num();
    int const nt = omp_get_num_threads();
#else
    int const tid = 0;
    int const nt = 1;
#endif
    int64_t const start = (num_ids * tid) / nt;
    int64_t const end = (num_ids * (tid + 1)) / nt;

    int64_t const pf_init_end = std::min(end, start + PF);
    for (int64_t p = start; p < pf_init_end; ++p) {
      int64_t const pidx = ids[p];
      if (pidx >= 0 && pidx < num_rows) {
        prefetch_row_lines(tbl + pidx * dim, dim);
      }
    }

    for (int64_t i = start; i < end; ++i) {
      if (i + PF < end) {
        int64_t const pidx = ids[i + PF];
        if (pidx >= 0 && pidx < num_rows) {
          prefetch_row_lines(tbl + pidx * dim, dim);
        }
      }

      int64_t const idx = ids[i];
      uint16_t* dst = out + i * dim;
      if (idx < 0 || idx >= num_rows) {
        std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(uint16_t));
        continue;
      }
      uint8_t const* srow = tbl + idx * dim;
      int64_t j = 0;
      for (; j + 32 <= dim; j += 32) {
        __m256i const raw32 = _mm256_loadu_si256(reinterpret_cast<__m256i const*>(srow + j));
        __m512i const idx16 = _mm512_cvtepu8_epi16(raw32);
        __m512i const r01 = _mm512_permutex2var_epi16(t0, idx16, t1);
        __m512i const r23 = _mm512_permutex2var_epi16(t2, idx16, t3);
        __m512i const r45 = _mm512_permutex2var_epi16(t4, idx16, t5);
        __m512i const r67 = _mm512_permutex2var_epi16(t6, idx16, t7);
        __mmask32 const m6 = _mm512_test_epi16_mask(idx16, v_bit6);
        __mmask32 const m7 = _mm512_test_epi16_mask(idx16, v_bit7);
        __m512i const r_lo = _mm512_mask_mov_epi16(r01, m6, r23);
        __m512i const r_hi = _mm512_mask_mov_epi16(r45, m6, r67);
        __m512i const res = _mm512_mask_mov_epi16(r_lo, m7, r_hi);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + j), res);
      }
      for (; j < dim; ++j) {
        dst[j] = bf16_lut[srow[j]];
      }
    }
  }
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr) if (nthr > 1)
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
      dst[j] = bf16_lut[srow[j]];
    }
  }
#endif
}

}  // namespace hb_ple_q4

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_fp8_to_q4_cpu", &hb_ple_q4::pack_fp8_to_q4_cpu,
        "Pack FP8 E4M3 PLE rows [N, dim] -> 4-bit Lloyd-Max + FP16 scale [N, dim/2+2]");
  m.def("gather_q4_to_bf16_cpu", &hb_ple_q4::gather_q4_to_bf16_cpu,
        "Gather & dequantize 4-bit Lloyd-Max PLE rows on CPU -> BF16 (AVX-512)");
  m.def("gather_fp8_to_bf16_cpu", &hb_ple_q4::gather_fp8_to_bf16_cpu,
        "Gather & dequantize FP8 E4M3 PLE rows on CPU -> BF16 (AVX-512)");
  m.def("advise_table_cpu", &hb_ple_q4::advise_table_cpu,
        "Apply page-aligned madvise(MADV_HUGEPAGE / MADV_WILLNEED) to a host PLE table");
}
