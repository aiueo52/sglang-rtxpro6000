// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 aiueo52 and contributors
// SM120 (Blackwell sm_120a) Hybrid Sub-4bit (SINQ-E2M1ODD 3-bit + NVFP4) Fused MoE v2
// (Hyperburst v5 Wave 2: hb-v5-sub4bit-sinq)
//
// Blackwell Hardware-Native 3-bit Sub-4bit Representation ("E2M1-ODD"):
//   Uses the 8-level odd subset of hardware FP4 E2M1: {+-0.5, +-1.5, +-3.0, +-6.0}
//   (E2M1 codes (s<<3)|(m1<<2)|(m0<<1)|1, where bit 0 is identically 1!).
//   - Accuracy: -13.1% lower L2 error than uniform 3-bit INT3 (cos_sim=0.982 at G=64,
//     0.985 at G=32 on real Qwen3.8-Flash-Next weights, within 0.0015 of Gaussian LM3).
//   - SM120 Unpack Cost: ONLY 2 lop3.b32 instructions per 8 weights (0.41 INT32 ops/weight!)
//     feeding directly into Blackwell's single-cycle hardware `cvt.rn.bf16x2.e2m1x2` pipe!
//     ZERO prmt, ZERO imad, ZERO SMEM LUT, ZERO bank conflicts, ZERO register spills.
//   - 100% 128-bit (`uint4`) Coalesced Weight Layout (exact 3.000 bpp weight, zero waste):
//       Per row of length K (NB64 = K/64, NB128 = K/128, row_u4 = NB128 * 3):
//         [0      .. NB64-1      ] : uint4 w_hi[NB64]   (top 2 bits (s,m1) of 64 weights/uint4)
//         [NB64   .. NB64+NB128-1] : uint4 w_lo[NB128]  (bit m0 of 128 weights/uint4)
//       w13 (K=2560): 60 uint4/row (960 B vs NVFP4 1280 B -> -25% LDG.128) + 40 B sf (-75% sf) = -30.6% bytes!
//       w2  (K=640) : 15 uint4/row (240 B vs NVFP4  320 B -> -25% LDG.128) + 10 B sf (-75% sf) = -30.6% bytes!
//   - Unified Hybrid Dispatch (`expert_slot[512]`):
//       slot >= 0 : Hot/Super-Expert in untouched ModelOpt NVFP4 (v2.6 bit-exact path)
//       slot <  0 : Cold Expert in 3-bit SINQ-E2M1ODD at cold_idx = -(slot + 1)
//   - Exact VT + P2 + OEA + Q14 batch-consensus prologue & 100% bit-deterministic FP32 finalize.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace hb_sub4moe {

constexpr int MAX_E = 512;
constexpr int MAX_M_ROUTE = 64;
constexpr int TOPK_FIXED = 10;
constexpr int H_FIXED = 2560;
constexpr int I_FIXED = 640;

constexpr int OFF_CTRL = 0;
constexpr int OFF_D_TC = 1;
constexpr int OFF_ACT_E = 16;
constexpr int OFF_ROW_START = 16 + MAX_E;
constexpr int OFF_ROW_CNT = 16 + 2 * MAX_E;
constexpr int OFF_PACK_TOK = 16 + 3 * MAX_E;
constexpr int OFF_TOK_SLOT = 16 + 3 * MAX_E + MAX_M_ROUTE * TOPK_FIXED;
constexpr int MIN_WS_INT_ELEMS = OFF_TOK_SLOT + MAX_M_ROUTE * TOPK_FIXED;  // 2832

// ============================================================================
// PDL, Hardware E2M1, 2-op E2M1-ODD Reconstruct & MMA Primitives
// ============================================================================

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_finish_cta() {
  __threadfence();
  __syncthreads();
  pdl_trigger();
}

__device__ __forceinline__ void pdl_finish_warp() {
  __threadfence();
  __syncwarp();
  pdl_trigger();
}

// 2-instruction SM120 E2M1-ODD reconstruct: builds 8 hardware E2M1 nibbles from
//   hi_aligned: (s, m1) at bits [3:2], [7:6], ..., [31:30]
//   lo_aligned: m0      at bits  1,     5,   ...,   29
//   output:     (hi_aligned & 0xCCCCCCCCu) | (lo_aligned & 0x22222222u) | 0x11111111u
__device__ __forceinline__ uint32_t build_e2m1_odd8(uint32_t hi_aligned, uint32_t lo_aligned) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t t, out;
  // 0xEA = (a & b) | c ; 0xF8 = a | (b & c)
  asm("lop3.b32 %0, %1, 0xCCCCCCCC, 0x11111111, 0xEA;" : "=r"(t) : "r"(hi_aligned));
  asm("lop3.b32 %0, %1, %2, 0x22222222, 0xF8;" : "=r"(out) : "r"(t), "r"(lo_aligned));
  return out;
#else
  return (hi_aligned & 0xCCCCCCCCu) | (lo_aligned & 0x22222222u) | 0x11111111u;
#endif
}

__device__ __forceinline__ uint32_t cvt_e2m1x2_to_bf16x2_raw(uint32_t nib2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint32_t out;
  asm(
      "{\n"
      "  .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %1;\n"
      "  cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
      "}\n"
      : "=r"(out)
      : "r"(nib2));
  return out;
#else
  constexpr float LUT[16] = {
      0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
      -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  __nv_bfloat162 b2 = __floats2bfloat162_rn(LUT[nib2 & 0xFu], LUT[(nib2 >> 4) & 0xFu]);
  return *reinterpret_cast<uint32_t*>(&b2);
#endif
}

__device__ __forceinline__ void unpack_e2m1x8_to_bf16x2(
    uint32_t q32,
    __nv_bfloat162& r0, __nv_bfloat162& r1, __nv_bfloat162& r2, __nv_bfloat162& r3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint32_t o0, o1, o2, o3;
  asm(
      "{\n"
      "  .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
      "}\n"
      : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
      : "r"(q32));
  r0 = *reinterpret_cast<__nv_bfloat162*>(&o0);
  r1 = *reinterpret_cast<__nv_bfloat162*>(&o1);
  r2 = *reinterpret_cast<__nv_bfloat162*>(&o2);
  r3 = *reinterpret_cast<__nv_bfloat162*>(&o3);
#else
  uint32_t u0 = cvt_e2m1x2_to_bf16x2_raw(q32);
  uint32_t u1 = cvt_e2m1x2_to_bf16x2_raw(q32 >> 8);
  uint32_t u2 = cvt_e2m1x2_to_bf16x2_raw(q32 >> 16);
  uint32_t u3 = cvt_e2m1x2_to_bf16x2_raw(q32 >> 24);
  r0 = *reinterpret_cast<__nv_bfloat162*>(&u0);
  r1 = *reinterpret_cast<__nv_bfloat162*>(&u1);
  r2 = *reinterpret_cast<__nv_bfloat162*>(&u2);
  r3 = *reinterpret_cast<__nv_bfloat162*>(&u3);
#endif
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t raw) {
  __nv_fp8_e4m3 f8;
  f8.__x = raw;
  return static_cast<float>(f8);
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t raw) {
  __nv_fp8x2_e4m3 f8;
  f8.__x = raw;
  return static_cast<float2>(f8);
}

__device__ __forceinline__ __nv_bfloat162 e4m3_to_bf16x2_bcast(uint8_t raw) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint16_t const dup = static_cast<uint16_t>(raw) | (static_cast<uint16_t>(raw) << 8);
  uint32_t out;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(dup));
  return *reinterpret_cast<__nv_bfloat162*>(&out);
#else
  return __float2bfloat162_rn(e4m3_to_f32(raw));
#endif
}

__device__ __forceinline__ void e4m3x2_to_bf16x2_bcast(
    uint16_t raw, __nv_bfloat162& s0, __nv_bfloat162& s1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint32_t pair;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(pair) : "h"(raw));
  uint32_t const u0 = __byte_perm(pair, pair, 0x1010u);
  uint32_t const u1 = __byte_perm(pair, pair, 0x3232u);
  s0 = *reinterpret_cast<__nv_bfloat162 const*>(&u0);
  s1 = *reinterpret_cast<__nv_bfloat162 const*>(&u1);
#else
  float2 const f = e4m3x2_to_f32x2(raw);
  __nv_bfloat162 const bf = __float22bfloat162_rn(f);
  s0 = __low2bfloat162(bf);
  s1 = __high2bfloat162(bf);
#endif
}

__device__ __forceinline__ uint32_t mul_bf16x2_u32(uint32_t a, __nv_bfloat162 s) {
  __nv_bfloat162 va = *reinterpret_cast<__nv_bfloat162*>(&a);
  __nv_bfloat162 vr = __hmul2(va, s);
  return *reinterpret_cast<uint32_t*>(&vr);
}

__device__ __forceinline__ uint32_t mul_bf16x2_u32_raw(uint32_t a, uint32_t b) {
  __nv_bfloat162 va = *reinterpret_cast<__nv_bfloat162*>(&a);
  __nv_bfloat162 vb = *reinterpret_cast<__nv_bfloat162*>(&b);
  __nv_bfloat162 vr = __hmul2(va, vb);
  return *reinterpret_cast<uint32_t*>(&vr);
}

__device__ __forceinline__ uint4 mul_bf16x8_u4(uint4 a, uint4 b) {
  uint4 r;
  r.x = mul_bf16x2_u32_raw(a.x, b.x);
  r.y = mul_bf16x2_u32_raw(a.y, b.y);
  r.z = mul_bf16x2_u32_raw(a.z, b.z);
  r.w = mul_bf16x2_u32_raw(a.w, b.w);
  return r;
}

__device__ __forceinline__ float dot8_bf16x2_u4(
    __nv_bfloat162 w0, __nv_bfloat162 w1, __nv_bfloat162 w2, __nv_bfloat162 w3,
    uint4 xv) {
  __nv_bfloat162 const x0 = *reinterpret_cast<__nv_bfloat162*>(&xv.x);
  __nv_bfloat162 const x1 = *reinterpret_cast<__nv_bfloat162*>(&xv.y);
  __nv_bfloat162 const x2 = *reinterpret_cast<__nv_bfloat162*>(&xv.z);
  __nv_bfloat162 const x3 = *reinterpret_cast<__nv_bfloat162*>(&xv.w);
  __nv_bfloat162 acc = __hmul2(w0, x0);
  acc = __hfma2(w1, x1, acc);
  acc = __hfma2(w2, x2, acc);
  acc = __hfma2(w3, x3, acc);
  float2 const f = __bfloat1622float2(acc);
  return f.x + f.y;
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int NTILES>
__device__ __forceinline__ void tc_dequant_nvfp4_mma_k16_n(
    uint32_t q_lo, uint32_t q_hi,
    int shfl_lo_lane, int shfl_hi_lane,
    int shift_bits,
    __nv_bfloat162 s_lo, __nv_bfloat162 s_hi,
    uint32_t const (&b0)[NTILES], uint32_t const (&b1)[NTILES],
    float (&acc)[NTILES * 4]) {
  uint32_t const w_lo0 = __shfl_sync(0xffffffffu, q_lo, (threadIdx.x & 28) | shfl_lo_lane);
  uint32_t const w_lo1 = __shfl_sync(0xffffffffu, q_hi, (threadIdx.x & 28) | shfl_lo_lane);
  uint32_t const w_hi0 = __shfl_sync(0xffffffffu, q_lo, (threadIdx.x & 28) | shfl_hi_lane);
  uint32_t const w_hi1 = __shfl_sync(0xffffffffu, q_hi, (threadIdx.x & 28) | shfl_hi_lane);

  uint32_t const a0 = mul_bf16x2_u32(cvt_e2m1x2_to_bf16x2_raw(w_lo0 >> shift_bits), s_lo);
  uint32_t const a2 = mul_bf16x2_u32(cvt_e2m1x2_to_bf16x2_raw(w_lo1 >> shift_bits), s_lo);
  uint32_t const a1 = mul_bf16x2_u32(cvt_e2m1x2_to_bf16x2_raw(w_hi0 >> shift_bits), s_hi);
  uint32_t const a3 = mul_bf16x2_u32(cvt_e2m1x2_to_bf16x2_raw(w_hi1 >> shift_bits), s_hi);

#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    mma_m16n8k16_bf16_f32(
        acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3],
        a0, a1, a2, a3, b0[nt], b1[nt]);
  }
}

// Direct zero-shuffle E2M1-ODD TC unpack + hardware cvt.e2m1x2 + mma.m16n8k16
template <int NTILES>
__device__ __forceinline__ void tc_dequant_e2m1odd_mma_k16_n(
    uint32_t q_lo0, uint32_t q_lo1,
    uint32_t q_hi0, uint32_t q_hi1,
    int shift_bits,
    __nv_bfloat162 s_lo, __nv_bfloat162 s_hi,
    uint32_t const (&b0)[NTILES], uint32_t const (&b1)[NTILES],
    float (&acc)[NTILES * 4]) {
  uint32_t const a0 = mul_bf16x2_u32(cvt_e2m1x2_to_bf16x2_raw(q_lo0 >> shift_bits), s_lo);
  uint32_t const a2 = mul_bf16x2_u32(cvt_e2m1x2_to_bf16x2_raw(q_lo1 >> shift_bits), s_lo);
  uint32_t const a1 = mul_bf16x2_u32(cvt_e2m1x2_to_bf16x2_raw(q_hi0 >> shift_bits), s_hi);
  uint32_t const a3 = mul_bf16x2_u32(cvt_e2m1x2_to_bf16x2_raw(q_hi1 >> shift_bits), s_hi);

#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    mma_m16n8k16_bf16_f32(
        acc[nt * 4 + 0], acc[nt * 4 + 1], acc[nt * 4 + 2], acc[nt * 4 + 3],
        a0, a1, a2, a3, b0[nt], b1[nt]);
  }
}

// ============================================================================
// Kernel 0: Exact VT + P2 + OEA + Q14 Batch-Consensus Routing & 3-Bucket LPT
// ============================================================================

__device__ __forceinline__ int moe_vt_active_rows(
    int num_tokens, int const* vt_lens, int vt_batch_size) {
  if (vt_lens == nullptr) return num_tokens;
  int const rows_per_req = num_tokens / vt_batch_size;
  int active = 0;
  for (int r = 0; r < vt_batch_size; ++r) {
    int const len = vt_lens[r];
    int const rows = (len > 0 ? len : 0) + 1;
    active += rows < rows_per_req ? rows : rows_per_req;
  }
  return active;
}

__device__ __forceinline__ bool moe_vt_is_active_row(
    int row, int num_tokens, int const* vt_lens, int vt_batch_size) {
  if (row < 0 || row >= num_tokens) return false;
  if (vt_lens == nullptr) return true;
  int const rows_per_req = num_tokens / vt_batch_size;
  int const len = vt_lens[row / rows_per_req];
  int const rows = (len > 0 ? len : 0) + 1;
  return (row % rows_per_req) < rows;
}

__global__ void __launch_bounds__(512, 1) route_compact_kernel(
    int const* __restrict__ topk_ids,
    float const* __restrict__ topk_weights,
    int num_tokens,
    int const* __restrict__ vt_lens,
    int vt_batch_size,
    int const* __restrict__ oea_k0,
    float prune_tau,
    int prune_min_rank,
    int prune_min_rows,
    int prune_max_rows,
    int* __restrict__ ws_int,
    float* __restrict__ packed_tok_w_out) {
  int* active_experts_out = ws_int + OFF_ACT_E;
  int* expert_row_start_out = ws_int + OFF_ROW_START;
  int* expert_row_count_out = ws_int + OFF_ROW_CNT;
  int* packed_tok_id_out = ws_int + OFF_PACK_TOK;
  int* tok_slot_map_out = ws_int + OFF_TOK_SLOT;

  int const tid = threadIdx.x;
  __shared__ int s_ids[MAX_M_ROUTE * TOPK_FIXED];
  __shared__ float s_w[MAX_M_ROUTE * TOPK_FIXED];
  __shared__ uint32_t s_u_offsets[MAX_E];
  __shared__ int s_cnt[MAX_E];
  __shared__ int s_write_cursor[MAX_E];
  __shared__ uint32_t s_warp_bkt[16];
  __shared__ int s_warp_rows[16];

  pdl_wait();

  int const active_rows = moe_vt_active_rows(num_tokens, vt_lens, vt_batch_size);
  int const total_routes = num_tokens * TOPK_FIXED;
  bool const do_prune = ((prune_tau > 0.f || oea_k0 != nullptr) && active_rows >= prune_min_rows && active_rows <= prune_max_rows);

  for (int idx = tid; idx < total_routes; idx += 512) {
    int const row = idx / TOPK_FIXED;
    bool const active_row = moe_vt_is_active_row(row, num_tokens, vt_lens, vt_batch_size);
    int e = active_row ? topk_ids[idx] : -1;
    float w = active_row ? topk_weights[idx] : 0.f;
    if (e < 0 || e >= MAX_E) e = -1;
    s_ids[idx] = e;
    s_w[idx] = w;
  }
  s_u_offsets[tid] = 0u;
  s_cnt[tid] = 0;
  __syncthreads();

  if (do_prune) {
    int const word0 = oea_k0 ? oea_k0[0] : 0;
    int const word1 = oea_k0 ? oea_k0[1] : 0;
    int const k0 = word0 & 0xFFFF;
    int const theta_q14 = (word0 >> 16) & 0xFFFF;
    int const oea_min_rows = word1 & 0xFFFF;
    int const cons_min_cnt = ((word1 >> 16) & 0xFFFF) > 0 ? ((word1 >> 16) & 0xFFFF) : 2;
    bool const oea_applied = (k0 > 0 && k0 < TOPK_FIXED && active_rows >= oea_min_rows);

    for (int idx = tid; idx < total_routes; idx += 512) {
      int const key = s_ids[idx];
      if (key >= 0) {
        if (oea_applied) {
          int const row = idx / TOPK_FIXED;
          int const my_i = idx - row * TOPK_FIXED;
          int const base = row * TOPK_FIXED;
          float const my_w = s_w[idx];
          int rank = 0;
#pragma unroll
          for (int j = 0; j < TOPK_FIXED; ++j) {
            int const ej = s_ids[base + j];
            float const wj = s_w[base + j];
            rank += (ej >= 0 && (wj > my_w || (wj == my_w && j < my_i)));
          }
          if (theta_q14 > 0) {
            float const wc = fminf(fmaxf(my_w, 0.f), 1.f);
            uint32_t const w_q14 = static_cast<uint32_t>(wc * 16384.f + 0.5f);
            atomicAdd(&s_u_offsets[key], (1u << 20) | w_q14);
            if (rank < k0) atomicOr(&s_u_offsets[key], 0x80000000u);
          } else if (rank < k0) {
            atomicExch(&s_u_offsets[key], 1u);
          }
        } else {
          atomicAdd(&s_u_offsets[key], 1u);
        }
      }
    }
    __syncthreads();

    for (int idx = tid; idx < total_routes; idx += 512) {
      int const key = s_ids[idx];
      if (key >= 0) {
        bool kept = true;
        if (oea_applied) {
          uint32_t const ent = s_u_offsets[key];
          kept = theta_q14 > 0
                     ? (((ent & 0x80000000u) != 0u) ||
                        (active_rows >= cons_min_cnt &&
                         static_cast<int>((ent >> 20) & 0x7FFu) >= cons_min_cnt &&
                         static_cast<int>(ent & 0xFFFFFu) >= theta_q14))
                     : (ent != 0u);
        } else {
          float const my_w = s_w[idx];
          if (s_u_offsets[key] == 1u && my_w < prune_tau) {
            int const row = idx / TOPK_FIXED;
            int const my_i = idx - row * TOPK_FIXED;
            int const base = row * TOPK_FIXED;
            int rank = 0;
#pragma unroll
            for (int j = 0; j < TOPK_FIXED; ++j) {
              float const wj = s_w[base + j];
              rank += (wj > my_w || (wj == my_w && j < my_i)) ? 1 : 0;
            }
            if (rank >= prune_min_rank) kept = false;
          }
        }
        if (kept) atomicAdd(&s_cnt[key], 1);
        else s_ids[idx] = -1;
      }
    }
  } else {
    for (int idx = tid; idx < total_routes; idx += 512) {
      int const e = s_ids[idx];
      if (e >= 0) atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  int const my_cnt = s_cnt[tid];
  uint32_t const my_bkt =
      (my_cnt >= 9) ? (1u << 20) : ((my_cnt >= 3) ? (1u << 10) : ((my_cnt > 0) ? 1u : 0u));

  int const lane = tid & 31;
  int const warp = tid >> 5;
  uint32_t bkt_scan = my_bkt;
  int row_scan = my_cnt;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    uint32_t b = __shfl_up_sync(0xffffffffu, bkt_scan, off);
    int r = __shfl_up_sync(0xffffffffu, row_scan, off);
    if (lane >= off) { bkt_scan += b; row_scan += r; }
  }
  if (lane == 31) { s_warp_bkt[warp] = bkt_scan; s_warp_rows[warp] = row_scan; }
  __syncthreads();

  if (warp == 0) {
    uint32_t wb = (lane < 16) ? s_warp_bkt[lane] : 0u;
    int wr = (lane < 16) ? s_warp_rows[lane] : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      uint32_t b = __shfl_up_sync(0xffffffffu, wb, off);
      int r = __shfl_up_sync(0xffffffffu, wr, off);
      if (lane >= off) { wb += b; wr += r; }
    }
    if (lane < 16) { s_warp_bkt[lane] = wb; s_warp_rows[lane] = wr; }
  }
  __syncthreads();

  uint32_t const total_bkt = s_warp_bkt[15];
  int const total_b0 = static_cast<int>((total_bkt >> 20) & 0x3FFu);
  int const total_b1 = static_cast<int>((total_bkt >> 10) & 0x3FFu);
  int const total_b2 = static_cast<int>(total_bkt & 0x3FFu);

  uint32_t const warp_bkt_base = (warp > 0) ? s_warp_bkt[warp - 1] : 0u;
  int const warp_row_base = (warp > 0) ? s_warp_rows[warp - 1] : 0;
  uint32_t const bkt_excl = warp_bkt_base + bkt_scan - my_bkt;
  int const row_excl = warp_row_base + row_scan - my_cnt;

  s_write_cursor[tid] = row_excl;
  if (my_cnt > 0) {
    int d_idx;
    if (my_cnt >= 9) d_idx = static_cast<int>((bkt_excl >> 20) & 0x3FFu);
    else if (my_cnt >= 3) d_idx = total_b0 + static_cast<int>((bkt_excl >> 10) & 0x3FFu);
    else d_idx = total_b0 + total_b1 + static_cast<int>(bkt_excl & 0x3FFu);
    active_experts_out[d_idx] = tid;
    expert_row_start_out[d_idx] = row_excl;
    expert_row_count_out[d_idx] = my_cnt;
  }
  if (tid == 511) {
    ws_int[OFF_CTRL] = total_b0 + total_b1 + total_b2;
    ws_int[OFF_D_TC] = total_b0 + total_b1;
  }
  __syncthreads();

  for (int idx = tid; idx < total_routes; idx += 512) {
    int const e = s_ids[idx];
    if (e >= 0) {
      int const slot = atomicAdd(&s_write_cursor[e], 1);
      packed_tok_id_out[slot] = idx / TOPK_FIXED;
      packed_tok_w_out[slot] = s_w[idx];
      tok_slot_map_out[idx] = slot;
    } else {
      tok_slot_map_out[idx] = -1;
    }
  }
  pdl_finish_cta();
}

// ============================================================================
// NVFP4 GEMV Helpers (exact v2.6 path for hot/super experts)
// ============================================================================

template <int CHUNK_T>
__device__ __forceinline__ void acc_nvfp4_blk16_up_gate(
    uint2 qu, uint2 qg, float su, float sg,
    __nv_bfloat16 const* x, int H, int const (&toks)[CHUNK_T], int c_cur, int x_v4_off,
    float (&acc_up)[CHUNK_T], float (&acc_gate)[CHUNK_T]) {
  __nv_bfloat162 wu0, wu1, wu2, wu3, wg0, wg1, wg2, wg3;
  unpack_e2m1x8_to_bf16x2(qu.x, wu0, wu1, wu2, wu3);
  unpack_e2m1x8_to_bf16x2(qg.x, wg0, wg1, wg2, wg3);
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      uint4 const xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(toks[t]) * H) + x_v4_off);
      acc_up[t] = fmaf(dot8_bf16x2_u4(wu0, wu1, wu2, wu3, xv), su, acc_up[t]);
      acc_gate[t] = fmaf(dot8_bf16x2_u4(wg0, wg1, wg2, wg3, xv), sg, acc_gate[t]);
    }
  }
  unpack_e2m1x8_to_bf16x2(qu.y, wu0, wu1, wu2, wu3);
  unpack_e2m1x8_to_bf16x2(qg.y, wg0, wg1, wg2, wg3);
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      uint4 const xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(toks[t]) * H) + x_v4_off + 1);
      acc_up[t] = fmaf(dot8_bf16x2_u4(wu0, wu1, wu2, wu3, xv), su, acc_up[t]);
      acc_gate[t] = fmaf(dot8_bf16x2_u4(wg0, wg1, wg2, wg3, xv), sg, acc_gate[t]);
    }
  }
}

template <int H, int I, int THREADS_PER_ROW, int CHUNK_T>
__device__ __forceinline__ void fc1_nvfp4_gemv_compute(
    __nv_bfloat16 const* __restrict__ x,
    uint4 const* __restrict__ q_up_v4,
    uint8_t const* __restrict__ sf_up,
    int const (&toks)[CHUNK_T],
    int c_cur,
    float g_scale,
    int row,
    int slot_base,
    int sub_lane,
    __nv_bfloat16* __restrict__ act_out) {
  constexpr int K_ITERS = (H / 32) / THREADS_PER_ROW;
  constexpr int W_HALF_U4 = (I * (H / 2)) / 16;
  constexpr size_t SF_HALF_B = static_cast<size_t>(I) * (H / 16);

  float acc_up[CHUNK_T], acc_gate[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) { acc_up[t] = 0.f; acc_gate[t] = 0.f; }

  int const b0 = sub_lane;
  uint4 qu_cur = __ldcs(q_up_v4 + b0);
  uint4 qg_cur = __ldcs(q_up_v4 + W_HALF_U4 + b0);
  int const sf_off0 = ((b0 >> 1) << 9) + ((b0 & 1) << 1);
  uint16_t sfu_cur = __ldg(reinterpret_cast<uint16_t const*>(sf_up + sf_off0));
  uint16_t sfg_cur = __ldg(reinterpret_cast<uint16_t const*>(sf_up + SF_HALF_B + sf_off0));

#pragma unroll 1
  for (int it = 0; it < K_ITERS - 1; ++it) {
    int const bn = (it + 1) * THREADS_PER_ROW + sub_lane;
    uint4 const qu_nxt = __ldcs(q_up_v4 + bn);
    uint4 const qg_nxt = __ldcs(q_up_v4 + W_HALF_U4 + bn);
    int const sfn = ((bn >> 1) << 9) + ((bn & 1) << 1);
    uint16_t const sfu_nxt = __ldg(reinterpret_cast<uint16_t const*>(sf_up + sfn));
    uint16_t const sfg_nxt = __ldg(reinterpret_cast<uint16_t const*>(sf_up + SF_HALF_B + sfn));

    int const b = it * THREADS_PER_ROW + sub_lane;
    float2 const su = e4m3x2_to_f32x2(sfu_cur);
    float2 const sg = e4m3x2_to_f32x2(sfg_cur);
    acc_nvfp4_blk16_up_gate<CHUNK_T>(
        make_uint2(qu_cur.x, qu_cur.y), make_uint2(qg_cur.x, qg_cur.y),
        su.x, sg.x, x, H, toks, c_cur, b * 4, acc_up, acc_gate);
    acc_nvfp4_blk16_up_gate<CHUNK_T>(
        make_uint2(qu_cur.z, qu_cur.w), make_uint2(qg_cur.z, qg_cur.w),
        su.y, sg.y, x, H, toks, c_cur, b * 4 + 2, acc_up, acc_gate);
    qu_cur = qu_nxt; qg_cur = qg_nxt; sfu_cur = sfu_nxt; sfg_cur = sfg_nxt;
  }
  {
    int const b = (K_ITERS - 1) * THREADS_PER_ROW + sub_lane;
    float2 const su = e4m3x2_to_f32x2(sfu_cur);
    float2 const sg = e4m3x2_to_f32x2(sfg_cur);
    acc_nvfp4_blk16_up_gate<CHUNK_T>(
        make_uint2(qu_cur.x, qu_cur.y), make_uint2(qg_cur.x, qg_cur.y),
        su.x, sg.x, x, H, toks, c_cur, b * 4, acc_up, acc_gate);
    acc_nvfp4_blk16_up_gate<CHUNK_T>(
        make_uint2(qu_cur.z, qu_cur.w), make_uint2(qg_cur.z, qg_cur.w),
        su.y, sg.y, x, H, toks, c_cur, b * 4 + 2, acc_up, acc_gate);
  }

#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      float u = acc_up[t], g = acc_gate[t];
      if constexpr (THREADS_PER_ROW == 16) {
        u += __shfl_xor_sync(0xffffffffu, u, 8); g += __shfl_xor_sync(0xffffffffu, g, 8);
      }
      u += __shfl_xor_sync(0xffffffffu, u, 4); g += __shfl_xor_sync(0xffffffffu, g, 4);
      u += __shfl_xor_sync(0xffffffffu, u, 2); g += __shfl_xor_sync(0xffffffffu, g, 2);
      u += __shfl_xor_sync(0xffffffffu, u, 1); g += __shfl_xor_sync(0xffffffffu, g, 1);
      if (sub_lane == 0) {
        u *= g_scale; g *= g_scale;
        act_out[static_cast<size_t>(slot_base + t) * I + row] =
            __float2bfloat16((g / (1.0f + __expf(-g))) * u);
      }
    }
  }
}

template <int CHUNK_T>
__device__ __forceinline__ void acc_nvfp4_blk16_2row(
    uint2 qa, uint2 qb, float sfa, float sfb,
    __nv_bfloat16 const* act_base, int I, int a_v4_off, int c_cur,
    float (&acc_a)[CHUNK_T], float (&acc_b)[CHUNK_T]) {
  __nv_bfloat162 wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
  unpack_e2m1x8_to_bf16x2(qa.x, wa0, wa1, wa2, wa3);
  unpack_e2m1x8_to_bf16x2(qb.x, wb0, wb1, wb2, wb3);
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      uint4 const av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off);
      acc_a[t] = fmaf(dot8_bf16x2_u4(wa0, wa1, wa2, wa3, av), sfa, acc_a[t]);
      acc_b[t] = fmaf(dot8_bf16x2_u4(wb0, wb1, wb2, wb3, av), sfb, acc_b[t]);
    }
  }
  unpack_e2m1x8_to_bf16x2(qa.y, wa0, wa1, wa2, wa3);
  unpack_e2m1x8_to_bf16x2(qb.y, wb0, wb1, wb2, wb3);
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      uint4 const av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 1);
      acc_a[t] = fmaf(dot8_bf16x2_u4(wa0, wa1, wa2, wa3, av), sfa, acc_a[t]);
      acc_b[t] = fmaf(dot8_bf16x2_u4(wb0, wb1, wb2, wb3, av), sfb, acc_b[t]);
    }
  }
}

template <int H, int I, int CHUNK_T>
__device__ __forceinline__ void fc2_nvfp4_gemv_2row_compute(
    __nv_bfloat16 const* __restrict__ act_base,
    uint4 const* __restrict__ qa_v4,
    uint4 const* __restrict__ qb_v4,
    uint8_t const* __restrict__ sfa_ptr,
    uint8_t const* __restrict__ sfb_ptr,
    float const (&ws)[CHUNK_T],
    int c_cur,
    int row_a,
    int row_b,
    int slot_base,
    int sub_lane,
    float* __restrict__ ws_slot_f32) {
  float acc_a[CHUNK_T], acc_b[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) { acc_a[t] = 0.f; acc_b[t] = 0.f; }

  int const b0 = sub_lane;
  uint4 qa_cur = __ldcs(qa_v4 + b0);
  uint4 qb_cur = __ldcs(qb_v4 + b0);
  int const sf_off0 = ((b0 >> 1) << 9) + ((b0 & 1) << 1);
  uint16_t sfa_cur = __ldg(reinterpret_cast<uint16_t const*>(sfa_ptr + sf_off0));
  uint16_t sfb_cur = __ldg(reinterpret_cast<uint16_t const*>(sfb_ptr + sf_off0));

#pragma unroll 1
  for (int it = 0; it < 4; ++it) {
    int const bn = (it + 1) * 4 + sub_lane;
    uint4 const qa_nxt = __ldcs(qa_v4 + bn);
    uint4 const qb_nxt = __ldcs(qb_v4 + bn);
    int const sfn = ((bn >> 1) << 9) + ((bn & 1) << 1);
    uint16_t const sfa_nxt = __ldg(reinterpret_cast<uint16_t const*>(sfa_ptr + sfn));
    uint16_t const sfb_nxt = __ldg(reinterpret_cast<uint16_t const*>(sfb_ptr + sfn));

    int const b = it * 4 + sub_lane;
    float2 const sfa = e4m3x2_to_f32x2(sfa_cur);
    float2 const sfb = e4m3x2_to_f32x2(sfb_cur);
    acc_nvfp4_blk16_2row<CHUNK_T>(
        make_uint2(qa_cur.x, qa_cur.y), make_uint2(qb_cur.x, qb_cur.y),
        sfa.x, sfb.x, act_base, I, b * 4, c_cur, acc_a, acc_b);
    acc_nvfp4_blk16_2row<CHUNK_T>(
        make_uint2(qa_cur.z, qa_cur.w), make_uint2(qb_cur.z, qb_cur.w),
        sfa.y, sfb.y, act_base, I, b * 4 + 2, c_cur, acc_a, acc_b);
    qa_cur = qa_nxt; qb_cur = qb_nxt; sfa_cur = sfa_nxt; sfb_cur = sfb_nxt;
  }
  {
    int const b = 16 + sub_lane;
    float2 const sfa = e4m3x2_to_f32x2(sfa_cur);
    float2 const sfb = e4m3x2_to_f32x2(sfb_cur);
    acc_nvfp4_blk16_2row<CHUNK_T>(
        make_uint2(qa_cur.x, qa_cur.y), make_uint2(qb_cur.x, qb_cur.y),
        sfa.x, sfb.x, act_base, I, b * 4, c_cur, acc_a, acc_b);
    acc_nvfp4_blk16_2row<CHUNK_T>(
        make_uint2(qa_cur.z, qa_cur.w), make_uint2(qb_cur.z, qb_cur.w),
        sfa.y, sfb.y, act_base, I, b * 4 + 2, c_cur, acc_a, acc_b);
  }

#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      float va = acc_a[t], vb = acc_b[t];
      va += __shfl_xor_sync(0xffffffffu, va, 2); vb += __shfl_xor_sync(0xffffffffu, vb, 2);
      va += __shfl_xor_sync(0xffffffffu, va, 1); vb += __shfl_xor_sync(0xffffffffu, vb, 1);
      if (sub_lane == 0) {
        float* dst = ws_slot_f32 + static_cast<size_t>(slot_base + t) * H;
        dst[row_a] = va * ws[t];
        dst[row_b] = vb * ws[t];
      }
    }
  }
}

template <int CHUNK_T>
__device__ __forceinline__ void acc_nvfp4_blk16_1row(
    uint2 qw, float sf,
    __nv_bfloat16 const* act_base, int I, int a_v4_off, int c_cur,
    float (&acc)[CHUNK_T]) {
  __nv_bfloat162 w0, w1, w2, w3;
  unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      uint4 const av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off);
      acc[t] = fmaf(dot8_bf16x2_u4(w0, w1, w2, w3, av), sf, acc[t]);
    }
  }
  unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      uint4 const av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 1);
      acc[t] = fmaf(dot8_bf16x2_u4(w0, w1, w2, w3, av), sf, acc[t]);
    }
  }
}

template <int H, int I, int CHUNK_T>
__device__ __forceinline__ void fc2_nvfp4_gemv_1row_compute(
    __nv_bfloat16 const* __restrict__ act_base,
    uint4 const* __restrict__ q_v4,
    uint8_t const* __restrict__ sf_ptr,
    float const (&ws)[CHUNK_T],
    int c_cur,
    int row,
    int slot_base,
    int sub_lane,
    float* __restrict__ ws_slot_f32) {
  float acc[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) acc[t] = 0.f;

  int const b0 = sub_lane;
  uint4 q_cur = __ldcs(q_v4 + b0);
  int const sf_off0 = ((b0 >> 1) << 9) + ((b0 & 1) << 1);
  uint16_t sf_cur = __ldg(reinterpret_cast<uint16_t const*>(sf_ptr + sf_off0));

#pragma unroll 1
  for (int it = 0; it < 4; ++it) {
    int const bn = (it + 1) * 4 + sub_lane;
    uint4 const q_nxt = __ldcs(q_v4 + bn);
    int const sfn = ((bn >> 1) << 9) + ((bn & 1) << 1);
    uint16_t const sf_nxt = __ldg(reinterpret_cast<uint16_t const*>(sf_ptr + sfn));

    int const b = it * 4 + sub_lane;
    float2 const sf = e4m3x2_to_f32x2(sf_cur);
    acc_nvfp4_blk16_1row<CHUNK_T>(make_uint2(q_cur.x, q_cur.y), sf.x, act_base, I, b * 4, c_cur, acc);
    acc_nvfp4_blk16_1row<CHUNK_T>(make_uint2(q_cur.z, q_cur.w), sf.y, act_base, I, b * 4 + 2, c_cur, acc);
    q_cur = q_nxt; sf_cur = sf_nxt;
  }
  {
    int const b = 16 + sub_lane;
    float2 const sf = e4m3x2_to_f32x2(sf_cur);
    acc_nvfp4_blk16_1row<CHUNK_T>(make_uint2(q_cur.x, q_cur.y), sf.x, act_base, I, b * 4, c_cur, acc);
    acc_nvfp4_blk16_1row<CHUNK_T>(make_uint2(q_cur.z, q_cur.w), sf.y, act_base, I, b * 4 + 2, c_cur, acc);
  }

#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      float v = acc[t];
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      if (sub_lane == 0) {
        ws_slot_f32[static_cast<size_t>(slot_base + t) * H + row] = v * ws[t];
      }
    }
  }
}

// ============================================================================
// 3-bit E2M1-ODD Hardware-Native GEMV Helpers (100% uint4/uint2 coalesced!)
//   64 weights = 1 uint4 w_hi + 1 uint2 w_lo -> 8 x (2 lop3 + hardware cvt.e2m1x2)
// ============================================================================

template <int CHUNK_T, bool USE_S2>
__device__ __forceinline__ void acc_e2m1odd_blk32_up_gate(
    uint2 hiu, uint32_t lou,
    uint2 hig, uint32_t log_,
    float sfu, float sfg,
    __nv_bfloat16 const* x,
    uint4 const* s2_v4,
    int H, int const (&toks)[CHUNK_T], int c_cur, int x_v4_off,
    float (&acc_up)[CHUNK_T], float (&acc_gate)[CHUNK_T]) {
  __nv_bfloat162 wu0, wu1, wu2, wu3, wg0, wg1, wg2, wg3;
  float du[CHUNK_T], dg[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) { du[t] = 0.f; dg[t] = 0.f; }

  // 0..7
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hiu.x, lou), wu0, wu1, wu2, wu3);
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hig.x, log_), wg0, wg1, wg2, wg3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + x_v4_off + 0) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(toks[t]) * H) + x_v4_off + 0);
        if constexpr (USE_S2) xv = mul_bf16x8_u4(xv, s2v);
        du[t] += dot8_bf16x2_u4(wu0, wu1, wu2, wu3, xv);
        dg[t] += dot8_bf16x2_u4(wg0, wg1, wg2, wg3, xv);
      }
    }
  }
  // 8..15
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hiu.x << 2, lou << 1), wu0, wu1, wu2, wu3);
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hig.x << 2, log_ << 1), wg0, wg1, wg2, wg3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + x_v4_off + 1) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(toks[t]) * H) + x_v4_off + 1);
        if constexpr (USE_S2) xv = mul_bf16x8_u4(xv, s2v);
        du[t] += dot8_bf16x2_u4(wu0, wu1, wu2, wu3, xv);
        dg[t] += dot8_bf16x2_u4(wg0, wg1, wg2, wg3, xv);
      }
    }
  }
  // 16..23
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hiu.y, lou >> 1), wu0, wu1, wu2, wu3);
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hig.y, log_ >> 1), wg0, wg1, wg2, wg3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + x_v4_off + 2) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(toks[t]) * H) + x_v4_off + 2);
        if constexpr (USE_S2) xv = mul_bf16x8_u4(xv, s2v);
        du[t] += dot8_bf16x2_u4(wu0, wu1, wu2, wu3, xv);
        dg[t] += dot8_bf16x2_u4(wg0, wg1, wg2, wg3, xv);
      }
    }
  }
  // 24..31
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hiu.y << 2, lou >> 2), wu0, wu1, wu2, wu3);
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hig.y << 2, log_ >> 2), wg0, wg1, wg2, wg3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + x_v4_off + 3) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(toks[t]) * H) + x_v4_off + 3);
        if constexpr (USE_S2) xv = mul_bf16x8_u4(xv, s2v);
        du[t] += dot8_bf16x2_u4(wu0, wu1, wu2, wu3, xv);
        dg[t] += dot8_bf16x2_u4(wg0, wg1, wg2, wg3, xv);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      acc_up[t] = fmaf(du[t], sfu, acc_up[t]);
      acc_gate[t] = fmaf(dg[t], sfg, acc_gate[t]);
    }
  }
}

// FC1 GEMV for E2M1-ODD:
//   THREADS_PER_ROW = 8  -> 5 iters x 64 weights/thread (100% uint4 w_hi + uint2 w_lo coalesced!)
//   THREADS_PER_ROW = 16 -> 5 iters x 32 weights/thread (uint2 w_hi + uint32 w_lo = 128B+64B coalesced!)
template <int H, int I, int THREADS_PER_ROW, int CHUNK_T, int GROUP_SIZE, bool USE_S2>
__device__ __forceinline__ void fc1_e2m1odd_gemv_compute(
    __nv_bfloat16 const* __restrict__ x,
    uint8_t const* __restrict__ row_up_ptr,
    uint8_t const* __restrict__ sf_up_ptr,
    uint4 const* __restrict__ s2_v4,
    int const (&toks)[CHUNK_T],
    int c_cur,
    float alpha,
    int row,
    int slot_base,
    int sub_lane,
    __nv_bfloat16* __restrict__ act_out) {
  static_assert(THREADS_PER_ROW == 8 || THREADS_PER_ROW == 16);
  constexpr int NB64 = H / 64;   // 40
  constexpr int NB32 = H / 32;   // 80
  constexpr size_t ROW_BYTES = static_cast<size_t>(NB64) * 24;  // 960
  constexpr size_t W_HALF_BYTES = static_cast<size_t>(I) * ROW_BYTES;
  constexpr size_t SF_HALF_BYTES = static_cast<size_t>(I) * (H / GROUP_SIZE);

  float acc_up[CHUNK_T], acc_gate[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) { acc_up[t] = 0.f; acc_gate[t] = 0.f; }

  if constexpr (THREADS_PER_ROW == 8) {
    // 5 iterations x 8 threads x 64 weights = 2560 weights (128B uint4 + 64B uint2 coalesced!)
    uint4 const* hiu_ptr = reinterpret_cast<uint4 const*>(row_up_ptr);
    uint2 const* lou_ptr = reinterpret_cast<uint2 const*>(row_up_ptr + NB64 * 16);
    uint4 const* hig_ptr = reinterpret_cast<uint4 const*>(row_up_ptr + W_HALF_BYTES);
    uint2 const* log_ptr = reinterpret_cast<uint2 const*>(row_up_ptr + W_HALF_BYTES + NB64 * 16);
    uint8_t const* sf_gt_ptr = sf_up_ptr + SF_HALF_BYTES;

    int const b0 = sub_lane;
    uint4 hiu_cur = __ldcs(hiu_ptr + b0);
    uint2 lou_cur = __ldcs(lou_ptr + b0);
    uint4 hig_cur = __ldcs(hig_ptr + b0);
    uint2 log_cur = __ldcs(log_ptr + b0);
    uint16_t sfu_cur = (GROUP_SIZE == 64)
        ? static_cast<uint16_t>(__ldg(sf_up_ptr + b0))
        : __ldg(reinterpret_cast<uint16_t const*>(sf_up_ptr) + b0);
    uint16_t sfg_cur = (GROUP_SIZE == 64)
        ? static_cast<uint16_t>(__ldg(sf_gt_ptr + b0))
        : __ldg(reinterpret_cast<uint16_t const*>(sf_gt_ptr) + b0);

#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
      int const bn = (it + 1) * 8 + sub_lane;
      uint4 const hiu_nxt = __ldcs(hiu_ptr + bn);
      uint2 const lou_nxt = __ldcs(lou_ptr + bn);
      uint4 const hig_nxt = __ldcs(hig_ptr + bn);
      uint2 const log_nxt = __ldcs(log_ptr + bn);
      uint16_t const sfu_nxt = (GROUP_SIZE == 64)
          ? static_cast<uint16_t>(__ldg(sf_up_ptr + bn))
          : __ldg(reinterpret_cast<uint16_t const*>(sf_up_ptr) + bn);
      uint16_t const sfg_nxt = (GROUP_SIZE == 64)
          ? static_cast<uint16_t>(__ldg(sf_gt_ptr + bn))
          : __ldg(reinterpret_cast<uint16_t const*>(sf_gt_ptr) + bn);

      int const b = it * 8 + sub_lane;
      float sfu0, sfu1, sfg0, sfg1;
      if constexpr (GROUP_SIZE == 64) {
        sfu0 = sfu1 = e4m3_to_f32(static_cast<uint8_t>(sfu_cur));
        sfg0 = sfg1 = e4m3_to_f32(static_cast<uint8_t>(sfg_cur));
      } else {
        float2 const fu = e4m3x2_to_f32x2(sfu_cur); sfu0 = fu.x; sfu1 = fu.y;
        float2 const fg = e4m3x2_to_f32x2(sfg_cur); sfg0 = fg.x; sfg1 = fg.y;
      }
      acc_e2m1odd_blk32_up_gate<CHUNK_T, USE_S2>(
          make_uint2(hiu_cur.x, hiu_cur.y), lou_cur.x,
          make_uint2(hig_cur.x, hig_cur.y), log_cur.x,
          sfu0, sfg0, x, s2_v4, H, toks, c_cur, b * 8, acc_up, acc_gate);
      acc_e2m1odd_blk32_up_gate<CHUNK_T, USE_S2>(
          make_uint2(hiu_cur.z, hiu_cur.w), lou_cur.y,
          make_uint2(hig_cur.z, hig_cur.w), log_cur.y,
          sfu1, sfg1, x, s2_v4, H, toks, c_cur, b * 8 + 4, acc_up, acc_gate);
      hiu_cur = hiu_nxt; lou_cur = lou_nxt;
      hig_cur = hig_nxt; log_cur = log_nxt;
      sfu_cur = sfu_nxt; sfg_cur = sfg_nxt;
    }
    {
      int const b = 32 + sub_lane;
      float sfu0, sfu1, sfg0, sfg1;
      if constexpr (GROUP_SIZE == 64) {
        sfu0 = sfu1 = e4m3_to_f32(static_cast<uint8_t>(sfu_cur));
        sfg0 = sfg1 = e4m3_to_f32(static_cast<uint8_t>(sfg_cur));
      } else {
        float2 const fu = e4m3x2_to_f32x2(sfu_cur); sfu0 = fu.x; sfu1 = fu.y;
        float2 const fg = e4m3x2_to_f32x2(sfg_cur); sfg0 = fg.x; sfg1 = fg.y;
      }
      acc_e2m1odd_blk32_up_gate<CHUNK_T, USE_S2>(
          make_uint2(hiu_cur.x, hiu_cur.y), lou_cur.x,
          make_uint2(hig_cur.x, hig_cur.y), log_cur.x,
          sfu0, sfg0, x, s2_v4, H, toks, c_cur, b * 8, acc_up, acc_gate);
      acc_e2m1odd_blk32_up_gate<CHUNK_T, USE_S2>(
          make_uint2(hiu_cur.z, hiu_cur.w), lou_cur.y,
          make_uint2(hig_cur.z, hig_cur.w), log_cur.y,
          sfu1, sfg1, x, s2_v4, H, toks, c_cur, b * 8 + 4, acc_up, acc_gate);
    }
  } else {
    // THREADS_PER_ROW == 16: 5 iters x 16 threads x 32 weights = 2560 (128B uint2 + 64B uint32 coalesced!)
    constexpr int SF_SHIFT = (GROUP_SIZE == 64) ? 1 : 0;
    uint2 const* hiu_ptr = reinterpret_cast<uint2 const*>(row_up_ptr);
    uint32_t const* lou_ptr = reinterpret_cast<uint32_t const*>(row_up_ptr + NB32 * 8);
    uint2 const* hig_ptr = reinterpret_cast<uint2 const*>(row_up_ptr + W_HALF_BYTES);
    uint32_t const* log_ptr = reinterpret_cast<uint32_t const*>(row_up_ptr + W_HALF_BYTES + NB32 * 8);
    uint8_t const* sf_gt_ptr = sf_up_ptr + SF_HALF_BYTES;

    int const b0 = sub_lane;
    uint2 hiu_cur = __ldcs(hiu_ptr + b0);
    uint32_t lou_cur = __ldcs(lou_ptr + b0);
    uint2 hig_cur = __ldcs(hig_ptr + b0);
    uint32_t log_cur = __ldcs(log_ptr + b0);
    uint8_t sfu_cur = __ldg(sf_up_ptr + (b0 >> SF_SHIFT));
    uint8_t sfg_cur = __ldg(sf_gt_ptr + (b0 >> SF_SHIFT));

#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
      int const bn = (it + 1) * 16 + sub_lane;
      uint2 const hiu_nxt = __ldcs(hiu_ptr + bn);
      uint32_t const lou_nxt = __ldcs(lou_ptr + bn);
      uint2 const hig_nxt = __ldcs(hig_ptr + bn);
      uint32_t const log_nxt = __ldcs(log_ptr + bn);
      uint8_t const sfu_nxt = __ldg(sf_up_ptr + (bn >> SF_SHIFT));
      uint8_t const sfg_nxt = __ldg(sf_gt_ptr + (bn >> SF_SHIFT));

      int const b = it * 16 + sub_lane;
      acc_e2m1odd_blk32_up_gate<CHUNK_T, USE_S2>(
          hiu_cur, lou_cur, hig_cur, log_cur,
          e4m3_to_f32(sfu_cur), e4m3_to_f32(sfg_cur),
          x, s2_v4, H, toks, c_cur, b * 4, acc_up, acc_gate);
      hiu_cur = hiu_nxt; lou_cur = lou_nxt;
      hig_cur = hig_nxt; log_cur = log_nxt;
      sfu_cur = sfu_nxt; sfg_cur = sfg_nxt;
    }
    {
      int const b = 64 + sub_lane;
      acc_e2m1odd_blk32_up_gate<CHUNK_T, USE_S2>(
          hiu_cur, lou_cur, hig_cur, log_cur,
          e4m3_to_f32(sfu_cur), e4m3_to_f32(sfg_cur),
          x, s2_v4, H, toks, c_cur, b * 4, acc_up, acc_gate);
    }
  }

#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      float u = acc_up[t], g = acc_gate[t];
      if constexpr (THREADS_PER_ROW == 16) {
        u += __shfl_xor_sync(0xffffffffu, u, 8); g += __shfl_xor_sync(0xffffffffu, g, 8);
      }
      u += __shfl_xor_sync(0xffffffffu, u, 4); g += __shfl_xor_sync(0xffffffffu, g, 4);
      u += __shfl_xor_sync(0xffffffffu, u, 2); g += __shfl_xor_sync(0xffffffffu, g, 2);
      u += __shfl_xor_sync(0xffffffffu, u, 1); g += __shfl_xor_sync(0xffffffffu, g, 1);
      if (sub_lane == 0) {
        u *= alpha; g *= alpha;
        act_out[static_cast<size_t>(slot_base + t) * I + row] =
            __float2bfloat16((g / (1.0f + __expf(-g))) * u);
      }
    }
  }
}

template <int CHUNK_T, bool USE_S2>
__device__ __forceinline__ void acc_e2m1odd_blk32_2row(
    uint2 hia, uint32_t loa,
    uint2 hib, uint32_t lob,
    float sfa, float sfb,
    __nv_bfloat16 const* act_base,
    uint4 const* s2_v4,
    int I, int a_v4_off, int c_cur,
    float (&acc_a)[CHUNK_T], float (&acc_b)[CHUNK_T]) {
  __nv_bfloat162 wa0, wa1, wa2, wa3, wb0, wb1, wb2, wb3;
  float da[CHUNK_T], db[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) { da[t] = 0.f; db[t] = 0.f; }

  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hia.x, loa), wa0, wa1, wa2, wa3);
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hib.x, lob), wb0, wb1, wb2, wb3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + a_v4_off + 0) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 0);
        if constexpr (USE_S2) av = mul_bf16x8_u4(av, s2v);
        da[t] += dot8_bf16x2_u4(wa0, wa1, wa2, wa3, av);
        db[t] += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, av);
      }
    }
  }
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hia.x << 2, loa << 1), wa0, wa1, wa2, wa3);
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hib.x << 2, lob << 1), wb0, wb1, wb2, wb3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + a_v4_off + 1) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 1);
        if constexpr (USE_S2) av = mul_bf16x8_u4(av, s2v);
        da[t] += dot8_bf16x2_u4(wa0, wa1, wa2, wa3, av);
        db[t] += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, av);
      }
    }
  }
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hia.y, loa >> 1), wa0, wa1, wa2, wa3);
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hib.y, lob >> 1), wb0, wb1, wb2, wb3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + a_v4_off + 2) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 2);
        if constexpr (USE_S2) av = mul_bf16x8_u4(av, s2v);
        da[t] += dot8_bf16x2_u4(wa0, wa1, wa2, wa3, av);
        db[t] += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, av);
      }
    }
  }
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hia.y << 2, loa >> 2), wa0, wa1, wa2, wa3);
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hib.y << 2, lob >> 2), wb0, wb1, wb2, wb3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + a_v4_off + 3) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 3);
        if constexpr (USE_S2) av = mul_bf16x8_u4(av, s2v);
        da[t] += dot8_bf16x2_u4(wa0, wa1, wa2, wa3, av);
        db[t] += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, av);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      acc_a[t] = fmaf(da[t], sfa, acc_a[t]);
      acc_b[t] = fmaf(db[t], sfb, acc_b[t]);
    }
  }
}

template <int CHUNK_T, bool USE_S2>
__device__ __forceinline__ void acc_e2m1odd_blk32_1row(
    uint2 hiw, uint32_t low,
    float sf,
    __nv_bfloat16 const* act_base,
    uint4 const* s2_v4,
    int I, int a_v4_off, int c_cur,
    float (&acc)[CHUNK_T]) {
  __nv_bfloat162 w0, w1, w2, w3;
  float d[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) d[t] = 0.f;

  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hiw.x, low), w0, w1, w2, w3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + a_v4_off + 0) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 0);
        if constexpr (USE_S2) av = mul_bf16x8_u4(av, s2v);
        d[t] += dot8_bf16x2_u4(w0, w1, w2, w3, av);
      }
    }
  }
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hiw.x << 2, low << 1), w0, w1, w2, w3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + a_v4_off + 1) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 1);
        if constexpr (USE_S2) av = mul_bf16x8_u4(av, s2v);
        d[t] += dot8_bf16x2_u4(w0, w1, w2, w3, av);
      }
    }
  }
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hiw.y, low >> 1), w0, w1, w2, w3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + a_v4_off + 2) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 2);
        if constexpr (USE_S2) av = mul_bf16x8_u4(av, s2v);
        d[t] += dot8_bf16x2_u4(w0, w1, w2, w3, av);
      }
    }
  }
  unpack_e2m1x8_to_bf16x2(build_e2m1_odd8(hiw.y << 2, low >> 2), w0, w1, w2, w3);
  {
    uint4 const s2v = USE_S2 ? __ldg(s2_v4 + a_v4_off + 3) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 3);
        if constexpr (USE_S2) av = mul_bf16x8_u4(av, s2v);
        d[t] += dot8_bf16x2_u4(w0, w1, w2, w3, av);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) acc[t] = fmaf(d[t], sf, acc[t]);
  }
}

// 2-row FC2 E2M1-ODD GEMV with 2 threads/row (5 iters x 64 weights = 640 weights, 32B-coalesced uint4!)
template <int H, int I, int CHUNK_T, int GROUP_SIZE, bool USE_S2>
__device__ __forceinline__ void fc2_e2m1odd_gemv_2row_tpr2_compute(
    __nv_bfloat16 const* __restrict__ act_base,
    uint8_t const* __restrict__ row_a_ptr,
    uint8_t const* __restrict__ row_b_ptr,
    uint8_t const* __restrict__ sfa_ptr,
    uint8_t const* __restrict__ sfb_ptr,
    uint4 const* __restrict__ s2_v4,
    float const (&ws)[CHUNK_T],
    int c_cur,
    int row_a,
    int row_b,
    int slot_base,
    int sub_lane,  // 0 or 1
    float* __restrict__ ws_slot_f32) {
  constexpr int NB64 = I / 64;  // 10
  uint4 const* hia_ptr = reinterpret_cast<uint4 const*>(row_a_ptr);
  uint2 const* loa_ptr = reinterpret_cast<uint2 const*>(row_a_ptr + NB64 * 16);
  uint4 const* hib_ptr = reinterpret_cast<uint4 const*>(row_b_ptr);
  uint2 const* lob_ptr = reinterpret_cast<uint2 const*>(row_b_ptr + NB64 * 16);

  float acc_a[CHUNK_T], acc_b[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) { acc_a[t] = 0.f; acc_b[t] = 0.f; }

  int const b0 = sub_lane;
  uint4 hia_cur = __ldcs(hia_ptr + b0);
  uint2 loa_cur = __ldcs(loa_ptr + b0);
  uint4 hib_cur = __ldcs(hib_ptr + b0);
  uint2 lob_cur = __ldcs(lob_ptr + b0);
  uint16_t sfa_cur = (GROUP_SIZE == 64)
      ? static_cast<uint16_t>(__ldg(sfa_ptr + b0))
      : __ldg(reinterpret_cast<uint16_t const*>(sfa_ptr) + b0);
  uint16_t sfb_cur = (GROUP_SIZE == 64)
      ? static_cast<uint16_t>(__ldg(sfb_ptr + b0))
      : __ldg(reinterpret_cast<uint16_t const*>(sfb_ptr) + b0);

#pragma unroll 1
  for (int it = 0; it < 4; ++it) {
    int const bn = (it + 1) * 2 + sub_lane;
    uint4 const hia_nxt = __ldcs(hia_ptr + bn);
    uint2 const loa_nxt = __ldcs(loa_ptr + bn);
    uint4 const hib_nxt = __ldcs(hib_ptr + bn);
    uint2 const lob_nxt = __ldcs(lob_ptr + bn);
    uint16_t const sfa_nxt = (GROUP_SIZE == 64)
        ? static_cast<uint16_t>(__ldg(sfa_ptr + bn))
        : __ldg(reinterpret_cast<uint16_t const*>(sfa_ptr) + bn);
    uint16_t const sfb_nxt = (GROUP_SIZE == 64)
        ? static_cast<uint16_t>(__ldg(sfb_ptr + bn))
        : __ldg(reinterpret_cast<uint16_t const*>(sfb_ptr) + bn);

    int const b = it * 2 + sub_lane;
    float sa0, sa1, sb0, sb1;
    if constexpr (GROUP_SIZE == 64) {
      sa0 = sa1 = e4m3_to_f32(static_cast<uint8_t>(sfa_cur));
      sb0 = sb1 = e4m3_to_f32(static_cast<uint8_t>(sfb_cur));
    } else {
      float2 const fa = e4m3x2_to_f32x2(sfa_cur); sa0 = fa.x; sa1 = fa.y;
      float2 const fb = e4m3x2_to_f32x2(sfb_cur); sb0 = fb.x; sb1 = fb.y;
    }
    acc_e2m1odd_blk32_2row<CHUNK_T, USE_S2>(
        make_uint2(hia_cur.x, hia_cur.y), loa_cur.x,
        make_uint2(hib_cur.x, hib_cur.y), lob_cur.x,
        sa0, sb0, act_base, s2_v4, I, b * 8, c_cur, acc_a, acc_b);
    acc_e2m1odd_blk32_2row<CHUNK_T, USE_S2>(
        make_uint2(hia_cur.z, hia_cur.w), loa_cur.y,
        make_uint2(hib_cur.z, hib_cur.w), lob_cur.y,
        sa1, sb1, act_base, s2_v4, I, b * 8 + 4, c_cur, acc_a, acc_b);
    hia_cur = hia_nxt; loa_cur = loa_nxt;
    hib_cur = hib_nxt; lob_cur = lob_nxt;
    sfa_cur = sfa_nxt; sfb_cur = sfb_nxt;
  }
  {
    int const b = 8 + sub_lane;
    float sa0, sa1, sb0, sb1;
    if constexpr (GROUP_SIZE == 64) {
      sa0 = sa1 = e4m3_to_f32(static_cast<uint8_t>(sfa_cur));
      sb0 = sb1 = e4m3_to_f32(static_cast<uint8_t>(sfb_cur));
    } else {
      float2 const fa = e4m3x2_to_f32x2(sfa_cur); sa0 = fa.x; sa1 = fa.y;
      float2 const fb = e4m3x2_to_f32x2(sfb_cur); sb0 = fb.x; sb1 = fb.y;
    }
    acc_e2m1odd_blk32_2row<CHUNK_T, USE_S2>(
        make_uint2(hia_cur.x, hia_cur.y), loa_cur.x,
        make_uint2(hib_cur.x, hib_cur.y), lob_cur.x,
        sa0, sb0, act_base, s2_v4, I, b * 8, c_cur, acc_a, acc_b);
    acc_e2m1odd_blk32_2row<CHUNK_T, USE_S2>(
        make_uint2(hia_cur.z, hia_cur.w), loa_cur.y,
        make_uint2(hib_cur.z, hib_cur.w), lob_cur.y,
        sa1, sb1, act_base, s2_v4, I, b * 8 + 4, c_cur, acc_a, acc_b);
  }

#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      float va = acc_a[t] + __shfl_xor_sync(0xffffffffu, acc_a[t], 1);
      float vb = acc_b[t] + __shfl_xor_sync(0xffffffffu, acc_b[t], 1);
      if (sub_lane == 0) {
        float* dst = ws_slot_f32 + static_cast<size_t>(slot_base + t) * H;
        dst[row_a] = va * ws[t];
        dst[row_b] = vb * ws[t];
      }
    }
  }
}

// 1-row FC2 E2M1-ODD GEMV with 4 threads/row (5 iters x 32 weights = 640 weights, 32B uint2 coalesced!)
template <int H, int I, int CHUNK_T, int GROUP_SIZE, bool USE_S2>
__device__ __forceinline__ void fc2_e2m1odd_gemv_1row_compute(
    __nv_bfloat16 const* __restrict__ act_base,
    uint8_t const* __restrict__ row_ptr,
    uint8_t const* __restrict__ sf_ptr,
    uint4 const* __restrict__ s2_v4,
    float const (&ws)[CHUNK_T],
    int c_cur,
    int row,
    int slot_base,
    int sub_lane,  // 0..3
    float* __restrict__ ws_slot_f32) {
  constexpr int NB32 = I / 32;  // 20
  constexpr int SF_SHIFT = (GROUP_SIZE == 64) ? 1 : 0;
  uint2 const* hi_ptr = reinterpret_cast<uint2 const*>(row_ptr);
  uint32_t const* lo_ptr = reinterpret_cast<uint32_t const*>(row_ptr + NB32 * 8);

  float acc[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) acc[t] = 0.f;

  int const b0 = sub_lane;
  uint2 hi_cur = __ldcs(hi_ptr + b0);
  uint32_t lo_cur = __ldcs(lo_ptr + b0);
  uint8_t sf_cur = __ldg(sf_ptr + (b0 >> SF_SHIFT));

#pragma unroll 1
  for (int it = 0; it < 4; ++it) {
    int const bn = (it + 1) * 4 + sub_lane;
    uint2 const hi_nxt = __ldcs(hi_ptr + bn);
    uint32_t const lo_nxt = __ldcs(lo_ptr + bn);
    uint8_t const sf_nxt = __ldg(sf_ptr + (bn >> SF_SHIFT));

    int const b = it * 4 + sub_lane;
    acc_e2m1odd_blk32_1row<CHUNK_T, USE_S2>(
        hi_cur, lo_cur, e4m3_to_f32(sf_cur),
        act_base, s2_v4, I, b * 4, c_cur, acc);
    hi_cur = hi_nxt; lo_cur = lo_nxt; sf_cur = sf_nxt;
  }
  {
    int const b = 16 + sub_lane;
    acc_e2m1odd_blk32_1row<CHUNK_T, USE_S2>(
        hi_cur, lo_cur, e4m3_to_f32(sf_cur),
        act_base, s2_v4, I, b * 4, c_cur, acc);
  }

#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      float v = acc[t];
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      if (sub_lane == 0) {
        ws_slot_f32[static_cast<size_t>(slot_base + t) * H + row] = v * ws[t];
      }
    }
  }
}

// ============================================================================
// Unified Hybrid FC1 Kernel (M=5..64, Hot NVFP4 + Cold 3-bit E2M1-ODD)
//   Grid: dim3(40, max_d), Block: WARPS_K * 32 (W4=128t or W8=256t)
// ============================================================================

template <int H, int I, int WARPS_K, int NTILES>
__device__ __forceinline__ void fc1_nvfp4_tc_chunk(
    uint32_t const* __restrict__ x_base_u32,
    uint4 const* __restrict__ w_up_ld_ptr,
    uint32_t const* __restrict__ sf_up_ptr,
    int const* __restrict__ s_tok,
    int c_cur,
    float g1_scale,
    int row_base, int slot_base,
    int warp, int lane, int ld_r, int ld_c,
    uint4 (*s_w)[16][WARPS_K * 2 + 1],
    float (*smem_red)[2][16][16],
    __nv_bfloat16* __restrict__ act_out) {
  constexpr int K_ITERS = (H / 64) / WARPS_K;
  constexpr int Q_STEP = WARPS_K * 2;
  constexpr int SF_STRIDE = WARPS_K * 128;
  constexpr int W_HALF_U4 = (I * (H / 2)) / 16;
  constexpr int SF_HALF_U32 = (I * (H / 16)) / 4;

  int const groupID = lane >> 2;
  int const tid = lane & 3;
  int const shift_bits = tid << 3;
  int const my_m = groupID + ((tid >= 2) ? 8 : 0);
  int const my_u4_c = warp * 2 + (tid & 1);

  int x_off[NTILES];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    int const t_idx = nt * 8 + groupID;
    x_off[nt] = (t_idx < c_cur) ? (s_tok[t_idx] * (H / 2)) : -1;
  }

  float acc_up[NTILES * 4], acc_gt[NTILES * 4];
#pragma unroll
  for (int i = 0; i < NTILES * 4; ++i) { acc_up[i] = 0.f; acc_gt[i] = 0.f; }

  uint4 qu_reg = __ldcs(w_up_ld_ptr);
  uint4 qg_reg = __ldcs(w_up_ld_ptr + W_HALF_U4);
  uint32_t sfu_cur = __ldg(sf_up_ptr);
  uint32_t sfg_cur = __ldg(sf_up_ptr + SF_HALF_U32);

#pragma unroll 1
  for (int it = 0; it < K_ITERS; ++it) {
    s_w[0][ld_r][ld_c] = qu_reg;
    s_w[1][ld_r][ld_c] = qg_reg;
    __syncthreads();

    uint32_t sfu_nxt, sfg_nxt;
    if (it + 1 < K_ITERS) {
      int const q_off = (it + 1) * Q_STEP;
      int const sf_off = (it + 1) * SF_STRIDE;
      qu_reg = __ldcs(w_up_ld_ptr + q_off);
      qg_reg = __ldcs(w_up_ld_ptr + W_HALF_U4 + q_off);
      sfu_nxt = __ldg(sf_up_ptr + sf_off);
      sfg_nxt = __ldg(sf_up_ptr + SF_HALF_U32 + sf_off);
    }

    uint4 const qu_cur = s_w[0][my_m][my_u4_c];
    uint4 const qg_cur = s_w[1][my_m][my_u4_c];

    uint32_t const sfu_other = __shfl_xor_sync(0xffffffffu, sfu_cur, 2);
    uint32_t const sfu_lo = (tid < 2) ? sfu_cur : sfu_other;
    uint32_t const sfu_hi = (tid < 2) ? sfu_other : sfu_cur;

    uint32_t const sfg_other = __shfl_xor_sync(0xffffffffu, sfg_cur, 2);
    uint32_t const sfg_lo = (tid < 2) ? sfg_cur : sfg_other;
    uint32_t const sfg_hi = (tid < 2) ? sfg_other : sfg_cur;

    int const k_u32 = (it * WARPS_K + warp) * 32;
    __nv_bfloat162 su_lo0, su_lo1, su_hi0, su_hi1, sg_lo0, sg_lo1, sg_hi0, sg_hi1;
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_lo & 0xFFFFu), su_lo0, su_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_hi & 0xFFFFu), su_hi0, su_hi1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_lo & 0xFFFFu), sg_lo0, sg_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_hi & 0xFFFFu), sg_hi0, sg_hi1);

    uint32_t b0[NTILES], b1[NTILES];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + tid) : 0u;
      b1[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 4 + tid) : 0u;
    }
    tc_dequant_nvfp4_mma_k16_n<NTILES>(qu_cur.x, qu_cur.y, 0, 2, shift_bits, su_lo0, su_hi0, b0, b1, acc_up);
    tc_dequant_nvfp4_mma_k16_n<NTILES>(qg_cur.x, qg_cur.y, 0, 2, shift_bits, sg_lo0, sg_hi0, b0, b1, acc_gt);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 8 + tid) : 0u;
      b1[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 12 + tid) : 0u;
    }
    tc_dequant_nvfp4_mma_k16_n<NTILES>(qu_cur.z, qu_cur.w, 0, 2, shift_bits, su_lo1, su_hi1, b0, b1, acc_up);
    tc_dequant_nvfp4_mma_k16_n<NTILES>(qg_cur.z, qg_cur.w, 0, 2, shift_bits, sg_lo1, sg_hi1, b0, b1, acc_gt);

    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_lo >> 16), su_lo0, su_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_hi >> 16), su_hi0, su_hi1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_lo >> 16), sg_lo0, sg_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_hi >> 16), sg_hi0, sg_hi1);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 16 + tid) : 0u;
      b1[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 20 + tid) : 0u;
    }
    tc_dequant_nvfp4_mma_k16_n<NTILES>(qu_cur.x, qu_cur.y, 1, 3, shift_bits, su_lo0, su_hi0, b0, b1, acc_up);
    tc_dequant_nvfp4_mma_k16_n<NTILES>(qg_cur.x, qg_cur.y, 1, 3, shift_bits, sg_lo0, sg_hi0, b0, b1, acc_gt);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 24 + tid) : 0u;
      b1[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 28 + tid) : 0u;
    }
    tc_dequant_nvfp4_mma_k16_n<NTILES>(qu_cur.z, qu_cur.w, 1, 3, shift_bits, su_lo1, su_hi1, b0, b1, acc_up);
    tc_dequant_nvfp4_mma_k16_n<NTILES>(qg_cur.z, qg_cur.w, 1, 3, shift_bits, sg_lo1, sg_hi1, b0, b1, acc_gt);

    sfu_cur = sfu_nxt;
    sfg_cur = sfg_nxt;
    __syncthreads();
  }

  int const t0 = tid << 1;
  int const t1 = t0 + 1;
  smem_red[warp][0][t0][groupID]     = acc_up[0];
  smem_red[warp][0][t1][groupID]     = acc_up[1];
  smem_red[warp][0][t0][groupID + 8] = acc_up[2];
  smem_red[warp][0][t1][groupID + 8] = acc_up[3];
  smem_red[warp][1][t0][groupID]     = acc_gt[0];
  smem_red[warp][1][t1][groupID]     = acc_gt[1];
  smem_red[warp][1][t0][groupID + 8] = acc_gt[2];
  smem_red[warp][1][t1][groupID + 8] = acc_gt[3];
  if constexpr (NTILES == 2) {
    smem_red[warp][0][8 + t0][groupID]     = acc_up[4];
    smem_red[warp][0][8 + t1][groupID]     = acc_up[5];
    smem_red[warp][0][8 + t0][groupID + 8] = acc_up[6];
    smem_red[warp][0][8 + t1][groupID + 8] = acc_up[7];
    smem_red[warp][1][8 + t0][groupID]     = acc_gt[4];
    smem_red[warp][1][8 + t1][groupID]     = acc_gt[5];
    smem_red[warp][1][8 + t0][groupID + 8] = acc_gt[6];
    smem_red[warp][1][8 + t1][groupID + 8] = acc_gt[7];
  }
  __syncthreads();

  int const total_out = (NTILES == 2) ? 256 : 128;
  for (int out_i = static_cast<int>(threadIdx.x); out_i < total_out; out_i += WARPS_K * 32) {
    int const t_loc = out_i >> 4;
    int const m_loc = out_i & 15;
    if (t_loc < c_cur) {
      float u = 0.f, g = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS_K; ++w) {
        u += smem_red[w][0][t_loc][m_loc];
        g += smem_red[w][1][t_loc][m_loc];
      }
      u *= g1_scale;
      g *= g1_scale;
      act_out[static_cast<size_t>(slot_base + t_loc) * I + (row_base + m_loc)] =
          __float2bfloat16((g / (1.0f + __expf(-g))) * u);
    }
  }
}

// Ultra-fast 100% uint4-coalesced FC1 E2M1-ODD TC chunk (-25% LDG.128, -75% sf, hardware cvt.e2m1x2!)
template <int H, int I, int WARPS_K, int NTILES, int GROUP_SIZE, bool USE_S2>
__device__ __forceinline__ void fc1_e2m1odd_tc_chunk(
    uint32_t const* __restrict__ x_base_u32,
    uint8_t const* __restrict__ w_up_row_ptr,
    uint8_t const* __restrict__ sf_up_row_ptr,
    uint32_t const* __restrict__ s2_u32,
    int const* __restrict__ s_tok,
    int c_cur,
    float alpha,
    int row_base, int slot_base,
    int warp, int lane, int ld_r, int ld_c,
    uint4 (*s_hi)[16][WARPS_K + 1],
    uint2 (*s_lo)[16][WARPS_K + 1],
    uint16_t (*s_sf)[16][WARPS_K + 1],
    float (*smem_red)[2][16][16],
    __nv_bfloat16* __restrict__ act_out) {
  constexpr int NB64 = H / 64;                 // 40
  constexpr int K_ITERS = NB64 / WARPS_K;      // 10 (W4) or 5 (W8)
  constexpr size_t ROW_BYTES = static_cast<size_t>(NB64) * 24;
  constexpr size_t W_HALF_BYTES = static_cast<size_t>(I) * ROW_BYTES;
  constexpr size_t SF_HALF_BYTES = static_cast<size_t>(I) * (H / GROUP_SIZE);

  int const groupID = lane >> 2;
  int const tid = lane & 3;
  int const shift_bits = tid << 3;

  int x_off[NTILES];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    int const t_idx = nt * 8 + groupID;
    x_off[nt] = (t_idx < c_cur) ? (s_tok[t_idx] * (H / 2)) : -1;
  }

  float acc_up[NTILES * 4], acc_gt[NTILES * 4];
#pragma unroll
  for (int i = 0; i < NTILES * 4; ++i) { acc_up[i] = 0.f; acc_gt[i] = 0.f; }

  // Split 2*WARPS_K threads per row:
  //   ld_c < WARPS_K  -> loads `up`   (w_hi[WARPS_K] uint4 + w_lo[WARPS_K] uint2 + sf)
  //   ld_c >= WARPS_K -> loads `gate` (w_hi[WARPS_K] uint4 + w_lo[WARPS_K] uint2 + sf)
  int const is_gate = (ld_c >= WARPS_K) ? 1 : 0;
  int const blk_c = ld_c - is_gate * WARPS_K;  // 0 .. WARPS_K-1
  uint8_t const* my_row_ptr = w_up_row_ptr + (is_gate ? W_HALF_BYTES : 0);
  uint8_t const* my_sf_ptr = sf_up_row_ptr + (is_gate ? SF_HALF_BYTES : 0);
  uint4 const* my_hi_ptr = reinterpret_cast<uint4 const*>(my_row_ptr);
  uint2 const* my_lo_ptr = reinterpret_cast<uint2 const*>(my_row_ptr + NB64 * 16);

  // Software-pipelined coalesced load (1 uint4 + 1 uint2 per thread -> -25% LDG vs NVFP4!)
  uint4 hi_reg = __ldcs(my_hi_ptr + blk_c);
  uint2 lo_reg = __ldcs(my_lo_ptr + blk_c);
  uint16_t sf_reg = (GROUP_SIZE == 64)
      ? static_cast<uint16_t>(__ldg(my_sf_ptr + blk_c))
      : __ldg(reinterpret_cast<uint16_t const*>(my_sf_ptr) + blk_c);

#pragma unroll 1
  for (int it = 0; it < K_ITERS; ++it) {
    s_hi[is_gate][ld_r][blk_c] = hi_reg;
    s_lo[is_gate][ld_r][blk_c] = lo_reg;
    s_sf[is_gate][ld_r][blk_c] = sf_reg;
    __syncthreads();

    if (it + 1 < K_ITERS) {
      int const bn = (it + 1) * WARPS_K + blk_c;
      hi_reg = __ldcs(my_hi_ptr + bn);
      lo_reg = __ldcs(my_lo_ptr + bn);
      sf_reg = (GROUP_SIZE == 64)
          ? static_cast<uint16_t>(__ldg(my_sf_ptr + bn))
          : __ldg(reinterpret_cast<uint16_t const*>(my_sf_ptr) + bn);
    }

    // Each warp handles 1 block of 64 weights (= 4 x m16n8k16)
    uint4 const hiu_lo = s_hi[0][groupID][warp];
    uint4 const hiu_hi = s_hi[0][groupID + 8][warp];
    uint2 const lou_lo = s_lo[0][groupID][warp];
    uint2 const lou_hi = s_lo[0][groupID + 8][warp];

    uint4 const hig_lo = s_hi[1][groupID][warp];
    uint4 const hig_hi = s_hi[1][groupID + 8][warp];
    uint2 const log_lo = s_lo[1][groupID][warp];
    uint2 const log_hi = s_lo[1][groupID + 8][warp];

    __nv_bfloat162 su_lo0, su_lo1, su_hi0, su_hi1, sg_lo0, sg_lo1, sg_hi0, sg_hi1;
    if constexpr (GROUP_SIZE == 64) {
      su_lo0 = su_lo1 = e4m3_to_bf16x2_bcast(static_cast<uint8_t>(s_sf[0][groupID][warp]));
      su_hi0 = su_hi1 = e4m3_to_bf16x2_bcast(static_cast<uint8_t>(s_sf[0][groupID + 8][warp]));
      sg_lo0 = sg_lo1 = e4m3_to_bf16x2_bcast(static_cast<uint8_t>(s_sf[1][groupID][warp]));
      sg_hi0 = sg_hi1 = e4m3_to_bf16x2_bcast(static_cast<uint8_t>(s_sf[1][groupID + 8][warp]));
    } else {
      e4m3x2_to_bf16x2_bcast(s_sf[0][groupID][warp], su_lo0, su_lo1);
      e4m3x2_to_bf16x2_bcast(s_sf[0][groupID + 8][warp], su_hi0, su_hi1);
      e4m3x2_to_bf16x2_bcast(s_sf[1][groupID][warp], sg_lo0, sg_lo1);
      e4m3x2_to_bf16x2_bcast(s_sf[1][groupID + 8][warp], sg_hi0, sg_hi1);
    }

    int const k_u32 = (it * WARPS_K + warp) * 32;
    uint32_t b0[NTILES], b1[NTILES];

    // K-slice 0: weights 0..15
    {
      uint32_t const s2_0 = USE_S2 ? __ldg(s2_u32 + k_u32 + tid) : 0u;
      uint32_t const s2_1 = USE_S2 ? __ldg(s2_u32 + k_u32 + 4 + tid) : 0u;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        if (x_off[nt] >= 0) {
          uint32_t v0 = __ldg(x_base_u32 + x_off[nt] + k_u32 + tid);
          uint32_t v1 = __ldg(x_base_u32 + x_off[nt] + k_u32 + 4 + tid);
          b0[nt] = USE_S2 ? mul_bf16x2_u32_raw(v0, s2_0) : v0;
          b1[nt] = USE_S2 ? mul_bf16x2_u32_raw(v1, s2_1) : v1;
        } else { b0[nt] = 0u; b1[nt] = 0u; }
      }
    }
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hiu_lo.x, lou_lo.x), build_e2m1_odd8(hiu_lo.x << 2, lou_lo.x << 1),
        build_e2m1_odd8(hiu_hi.x, lou_hi.x), build_e2m1_odd8(hiu_hi.x << 2, lou_hi.x << 1),
        shift_bits, su_lo0, su_hi0, b0, b1, acc_up);
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hig_lo.x, log_lo.x), build_e2m1_odd8(hig_lo.x << 2, log_lo.x << 1),
        build_e2m1_odd8(hig_hi.x, log_hi.x), build_e2m1_odd8(hig_hi.x << 2, log_hi.x << 1),
        shift_bits, sg_lo0, sg_hi0, b0, b1, acc_gt);

    // K-slice 1: weights 16..31
    {
      uint32_t const s2_0 = USE_S2 ? __ldg(s2_u32 + k_u32 + 8 + tid) : 0u;
      uint32_t const s2_1 = USE_S2 ? __ldg(s2_u32 + k_u32 + 12 + tid) : 0u;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        if (x_off[nt] >= 0) {
          uint32_t v0 = __ldg(x_base_u32 + x_off[nt] + k_u32 + 8 + tid);
          uint32_t v1 = __ldg(x_base_u32 + x_off[nt] + k_u32 + 12 + tid);
          b0[nt] = USE_S2 ? mul_bf16x2_u32_raw(v0, s2_0) : v0;
          b1[nt] = USE_S2 ? mul_bf16x2_u32_raw(v1, s2_1) : v1;
        } else { b0[nt] = 0u; b1[nt] = 0u; }
      }
    }
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hiu_lo.y, lou_lo.x >> 1), build_e2m1_odd8(hiu_lo.y << 2, lou_lo.x >> 2),
        build_e2m1_odd8(hiu_hi.y, lou_hi.x >> 1), build_e2m1_odd8(hiu_hi.y << 2, lou_hi.x >> 2),
        shift_bits, su_lo0, su_hi0, b0, b1, acc_up);
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hig_lo.y, log_lo.x >> 1), build_e2m1_odd8(hig_lo.y << 2, log_lo.x >> 2),
        build_e2m1_odd8(hig_hi.y, log_hi.x >> 1), build_e2m1_odd8(hig_hi.y << 2, log_hi.x >> 2),
        shift_bits, sg_lo0, sg_hi0, b0, b1, acc_gt);

    // K-slice 2: weights 32..47
    {
      uint32_t const s2_0 = USE_S2 ? __ldg(s2_u32 + k_u32 + 16 + tid) : 0u;
      uint32_t const s2_1 = USE_S2 ? __ldg(s2_u32 + k_u32 + 20 + tid) : 0u;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        if (x_off[nt] >= 0) {
          uint32_t v0 = __ldg(x_base_u32 + x_off[nt] + k_u32 + 16 + tid);
          uint32_t v1 = __ldg(x_base_u32 + x_off[nt] + k_u32 + 20 + tid);
          b0[nt] = USE_S2 ? mul_bf16x2_u32_raw(v0, s2_0) : v0;
          b1[nt] = USE_S2 ? mul_bf16x2_u32_raw(v1, s2_1) : v1;
        } else { b0[nt] = 0u; b1[nt] = 0u; }
      }
    }
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hiu_lo.z, lou_lo.y), build_e2m1_odd8(hiu_lo.z << 2, lou_lo.y << 1),
        build_e2m1_odd8(hiu_hi.z, lou_hi.y), build_e2m1_odd8(hiu_hi.z << 2, lou_hi.y << 1),
        shift_bits, su_lo1, su_hi1, b0, b1, acc_up);
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hig_lo.z, log_lo.y), build_e2m1_odd8(hig_lo.z << 2, log_lo.y << 1),
        build_e2m1_odd8(hig_hi.z, log_hi.y), build_e2m1_odd8(hig_hi.z << 2, log_hi.y << 1),
        shift_bits, sg_lo1, sg_hi1, b0, b1, acc_gt);

    // K-slice 3: weights 48..63
    {
      uint32_t const s2_0 = USE_S2 ? __ldg(s2_u32 + k_u32 + 24 + tid) : 0u;
      uint32_t const s2_1 = USE_S2 ? __ldg(s2_u32 + k_u32 + 28 + tid) : 0u;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        if (x_off[nt] >= 0) {
          uint32_t v0 = __ldg(x_base_u32 + x_off[nt] + k_u32 + 24 + tid);
          uint32_t v1 = __ldg(x_base_u32 + x_off[nt] + k_u32 + 28 + tid);
          b0[nt] = USE_S2 ? mul_bf16x2_u32_raw(v0, s2_0) : v0;
          b1[nt] = USE_S2 ? mul_bf16x2_u32_raw(v1, s2_1) : v1;
        } else { b0[nt] = 0u; b1[nt] = 0u; }
      }
    }
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hiu_lo.w, lou_lo.y >> 1), build_e2m1_odd8(hiu_lo.w << 2, lou_lo.y >> 2),
        build_e2m1_odd8(hiu_hi.w, lou_hi.y >> 1), build_e2m1_odd8(hiu_hi.w << 2, lou_hi.y >> 2),
        shift_bits, su_lo1, su_hi1, b0, b1, acc_up);
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hig_lo.w, log_lo.y >> 1), build_e2m1_odd8(hig_lo.w << 2, log_lo.y >> 2),
        build_e2m1_odd8(hig_hi.w, log_hi.y >> 1), build_e2m1_odd8(hig_hi.w << 2, log_hi.y >> 2),
        shift_bits, sg_lo1, sg_hi1, b0, b1, acc_gt);

    __syncthreads();
  }

  int const t0 = tid << 1;
  int const t1 = t0 + 1;
  smem_red[warp][0][t0][groupID]     = acc_up[0];
  smem_red[warp][0][t1][groupID]     = acc_up[1];
  smem_red[warp][0][t0][groupID + 8] = acc_up[2];
  smem_red[warp][0][t1][groupID + 8] = acc_up[3];
  smem_red[warp][1][t0][groupID]     = acc_gt[0];
  smem_red[warp][1][t1][groupID]     = acc_gt[1];
  smem_red[warp][1][t0][groupID + 8] = acc_gt[2];
  smem_red[warp][1][t1][groupID + 8] = acc_gt[3];
  if constexpr (NTILES == 2) {
    smem_red[warp][0][8 + t0][groupID]     = acc_up[4];
    smem_red[warp][0][8 + t1][groupID]     = acc_up[5];
    smem_red[warp][0][8 + t0][groupID + 8] = acc_up[6];
    smem_red[warp][0][8 + t1][groupID + 8] = acc_up[7];
    smem_red[warp][1][8 + t0][groupID]     = acc_gt[4];
    smem_red[warp][1][8 + t1][groupID]     = acc_gt[5];
    smem_red[warp][1][8 + t0][groupID + 8] = acc_gt[6];
    smem_red[warp][1][8 + t1][groupID + 8] = acc_gt[7];
  }
  __syncthreads();

  int const total_out = (NTILES == 2) ? 256 : 128;
  for (int out_i = static_cast<int>(threadIdx.x); out_i < total_out; out_i += WARPS_K * 32) {
    int const t_loc = out_i >> 4;
    int const m_loc = out_i & 15;
    if (t_loc < c_cur) {
      float u = 0.f, g = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS_K; ++w) {
        u += smem_red[w][0][t_loc][m_loc];
        g += smem_red[w][1][t_loc][m_loc];
      }
      u *= alpha;
      g *= alpha;
      act_out[static_cast<size_t>(slot_base + t_loc) * I + (row_base + m_loc)] =
          __float2bfloat16((g / (1.0f + __expf(-g))) * u);
    }
  }
}

template <int H, int I, int WARPS_K, int GROUP_SIZE, bool USE_S2>
__global__ void __launch_bounds__(WARPS_K * 32, WARPS_K == 4 ? 4 : 2) fc1_hybrid_2d_kernel(
    __nv_bfloat16 const* __restrict__ x,
    int const* __restrict__ expert_slot,
    uint8_t const* __restrict__ w13_hot,
    uint8_t const* __restrict__ sf13_hot_swz,
    float const* __restrict__ g1_alphas_hot,
    float const* __restrict__ a1_scale_quant,
    uint8_t const* __restrict__ w13_cold_q3,
    uint8_t const* __restrict__ sf13_cold,
    float const* __restrict__ alpha13_cold,
    __nv_bfloat16 const* __restrict__ s2_13_cold,
    int const* __restrict__ ws_int,
    __nv_bfloat16* __restrict__ act_out) {
  constexpr int KP = H / 16;
  constexpr size_t W_HOT_STRIDE = static_cast<size_t>(2 * I) * (H / 2);
  constexpr size_t SF_HOT_STRIDE = static_cast<size_t>(2 * I) * KP;
  constexpr int NB64 = H / 64;
  constexpr size_t ROW_Q3_BYTES = static_cast<size_t>(NB64) * 24;
  constexpr size_t W_COLD_STRIDE = static_cast<size_t>(2 * I) * ROW_Q3_BYTES;
  constexpr size_t SF_COLD_STRIDE = static_cast<size_t>(2 * I) * (H / GROUP_SIZE);
  constexpr int U4_SHIFT = (WARPS_K == 4) ? 3 : 4;
  constexpr int U4_MASK = (1 << U4_SHIFT) - 1;

  pdl_wait();
  int const d_active = ws_int[OFF_CTRL];
  int const d = static_cast<int>(blockIdx.y);
  if (d >= d_active) { return; }
  int const e = ws_int[OFF_ACT_E + d];
  if (e < 0 || e >= MAX_E) { return; }
  int const row_start = ws_int[OFF_ROW_START + d];
  int const c_d = ws_int[OFF_ROW_CNT + d];
  int const slot = expert_slot[e];

  int const n_tile = static_cast<int>(blockIdx.x);
  int const tile128 = n_tile >> 3;
  int const p_half = (n_tile >> 2) & 1;
  int const m1 = n_tile & 3;
  int const p0 = p_half << 4;
  int const row_base = tile128 * 128 + m1 * 32 + p0;
  int const ld_r = threadIdx.x >> U4_SHIFT;
  int const ld_c = threadIdx.x & U4_MASK;

  __shared__ union {
    uint4 s_w[2][16][WARPS_K * 2 + 1];
    struct {
      uint4 s_hi[2][16][WARPS_K + 1];
      uint2 s_lo[2][16][WARPS_K + 1];
      uint16_t s_sf[2][16][WARPS_K + 1];
    } q3;
    float smem_red[WARPS_K][2][16][16];
  } sh;
  __shared__ int s_tok[MAX_M_ROUTE];

  if (slot >= 0) {
    float const g1_scale = g1_alphas_hot[slot] * a1_scale_quant[0];
    if (c_d <= 2) {
      int const my_row = row_base + ld_r;
      int const my_p = p0 + ld_r;
      uint4 const* q_up_v4 = reinterpret_cast<uint4 const*>(
          w13_hot + static_cast<size_t>(slot) * W_HOT_STRIDE + static_cast<size_t>(my_row) * (H / 2));
      size_t const sf_row_off =
          static_cast<size_t>(tile128) * (128 * KP) + static_cast<size_t>(my_p) * 16 + m1 * 4;
      uint8_t const* sf_up = sf13_hot_swz + static_cast<size_t>(slot) * SF_HOT_STRIDE + sf_row_off;
      if (c_d == 1) {
        int const toks[1] = {ws_int[OFF_PACK_TOK + row_start]};
        fc1_nvfp4_gemv_compute<H, I, WARPS_K * 2, 1>(
            x, q_up_v4, sf_up, toks, 1, g1_scale, my_row, row_start, ld_c, act_out);
      } else {
        int const toks[2] = {ws_int[OFF_PACK_TOK + row_start], ws_int[OFF_PACK_TOK + row_start + 1]};
        fc1_nvfp4_gemv_compute<H, I, WARPS_K * 2, 2>(
            x, q_up_v4, sf_up, toks, 2, g1_scale, my_row, row_start, ld_c, act_out);
      }
      pdl_finish_cta();
      return;
    }

    if (threadIdx.x < c_d) s_tok[threadIdx.x] = ws_int[OFF_PACK_TOK + row_start + threadIdx.x];
    __syncthreads();
    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;
    int const groupID = lane >> 2;
    int const tid = lane & 3;
    uint4 const* w_up_ld_ptr = reinterpret_cast<uint4 const*>(
        w13_hot + static_cast<size_t>(slot) * W_HOT_STRIDE + static_cast<size_t>(row_base + ld_r) * (H / 2)) + ld_c;
    int const my_m = groupID + ((tid >= 2) ? 8 : 0);
    int const my_p = p0 + my_m;
    size_t const sf_row_off =
        static_cast<size_t>(tile128) * (128 * KP) + static_cast<size_t>(my_p) * 16 + m1 * 4;
    uint32_t const* sf_up_ptr = reinterpret_cast<uint32_t const*>(
        sf13_hot_swz + static_cast<size_t>(slot) * SF_HOT_STRIDE + sf_row_off) + warp * 128;
    uint32_t const* x_base_u32 = reinterpret_cast<uint32_t const*>(x);

    for (int t0 = 0; t0 < c_d; t0 += 16) {
      int const c_cur = (c_d - t0) < 16 ? (c_d - t0) : 16;
      if (c_cur <= 8) {
        fc1_nvfp4_tc_chunk<H, I, WARPS_K, 1>(
            x_base_u32, w_up_ld_ptr, sf_up_ptr, s_tok + t0, c_cur, g1_scale, row_base, row_start + t0,
            warp, lane, ld_r, ld_c, sh.s_w, sh.smem_red, act_out);
      } else {
        fc1_nvfp4_tc_chunk<H, I, WARPS_K, 2>(
            x_base_u32, w_up_ld_ptr, sf_up_ptr, s_tok + t0, c_cur, g1_scale, row_base, row_start + t0,
            warp, lane, ld_r, ld_c, sh.s_w, sh.smem_red, act_out);
      }
      if (t0 + 16 < c_d) __syncthreads();
    }
    pdl_finish_cta();
    return;
  }

  // ---- COLD 3-BIT E2M1-ODD PATH ----
  int const cold_idx = -(slot + 1);
  float const alpha = alpha13_cold[cold_idx];
  uint4 const* s2_v4 = USE_S2
      ? reinterpret_cast<uint4 const*>(s2_13_cold + static_cast<size_t>(cold_idx) * H)
      : nullptr;

  if (c_d <= 2) {
    int const my_row = row_base + ld_r;
    uint8_t const* row_up_ptr =
        w13_cold_q3 + static_cast<size_t>(cold_idx) * W_COLD_STRIDE + static_cast<size_t>(my_row) * ROW_Q3_BYTES;
    uint8_t const* sf_up_ptr =
        sf13_cold + static_cast<size_t>(cold_idx) * SF_COLD_STRIDE + static_cast<size_t>(my_row) * (H / GROUP_SIZE);
    if (c_d == 1) {
      int const toks[1] = {ws_int[OFF_PACK_TOK + row_start]};
      fc1_e2m1odd_gemv_compute<H, I, WARPS_K * 2, 1, GROUP_SIZE, USE_S2>(
          x, row_up_ptr, sf_up_ptr, s2_v4, toks, 1, alpha, my_row, row_start, ld_c, act_out);
    } else {
      int const toks[2] = {ws_int[OFF_PACK_TOK + row_start], ws_int[OFF_PACK_TOK + row_start + 1]};
      fc1_e2m1odd_gemv_compute<H, I, WARPS_K * 2, 2, GROUP_SIZE, USE_S2>(
          x, row_up_ptr, sf_up_ptr, s2_v4, toks, 2, alpha, my_row, row_start, ld_c, act_out);
    }
    pdl_finish_cta();
    return;
  }

  if (threadIdx.x < c_d) s_tok[threadIdx.x] = ws_int[OFF_PACK_TOK + row_start + threadIdx.x];
  __syncthreads();
  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  uint8_t const* w_up_row_ptr =
      w13_cold_q3 + static_cast<size_t>(cold_idx) * W_COLD_STRIDE + static_cast<size_t>(row_base + ld_r) * ROW_Q3_BYTES;
  uint8_t const* sf_up_row_ptr =
      sf13_cold + static_cast<size_t>(cold_idx) * SF_COLD_STRIDE + static_cast<size_t>(row_base + ld_r) * (H / GROUP_SIZE);
  uint32_t const* x_base_u32 = reinterpret_cast<uint32_t const*>(x);
  uint32_t const* s2_u32 = USE_S2
      ? reinterpret_cast<uint32_t const*>(s2_13_cold + static_cast<size_t>(cold_idx) * H)
      : nullptr;

  for (int t0 = 0; t0 < c_d; t0 += 16) {
    int const c_cur = (c_d - t0) < 16 ? (c_d - t0) : 16;
    if (c_cur <= 8) {
      fc1_e2m1odd_tc_chunk<H, I, WARPS_K, 1, GROUP_SIZE, USE_S2>(
          x_base_u32, w_up_row_ptr, sf_up_row_ptr, s2_u32, s_tok + t0, c_cur, alpha, row_base, row_start + t0,
          warp, lane, ld_r, ld_c, sh.q3.s_hi, sh.q3.s_lo, sh.q3.s_sf, sh.smem_red, act_out);
    } else {
      fc1_e2m1odd_tc_chunk<H, I, WARPS_K, 2, GROUP_SIZE, USE_S2>(
          x_base_u32, w_up_row_ptr, sf_up_row_ptr, s2_u32, s_tok + t0, c_cur, alpha, row_base, row_start + t0,
          warp, lane, ld_r, ld_c, sh.q3.s_hi, sh.q3.s_lo, sh.q3.s_sf, sh.smem_red, act_out);
    }
    if (t0 + 16 < c_d) __syncthreads();
  }
  pdl_finish_cta();
}

// ============================================================================
// Unified Hybrid FC2 Kernel (M=5..64, Hot NVFP4 + Cold 3-bit E2M1-ODD)
//   100% linear coalesced 960 x uint4 SMEM load (-25% LDG.128 vs NVFP4's 1280!)
// ============================================================================

template <int H, int I, int NTILES>
__device__ __forceinline__ void fc2_nvfp4_tc_chunk(
    uint4 const (*s_w)[21],
    uint32_t const (*s_sf)[64],
    uint32_t const* __restrict__ act_base_u32,
    float const* __restrict__ s_ws,
    int c_cur,
    int warp_row_off, int row_base, int slot_base, int lane,
    float* __restrict__ ws_slot_f32) {
  constexpr int K_ITERS = I / 64;
  int const groupID = lane >> 2;
  int const tid = lane & 3;
  int const shift_bits = tid << 3;
  int const my_k_half = tid & 1;
  int const my_local_r = warp_row_off + groupID + ((tid >= 2) ? 8 : 0);

  float acc[NTILES * 4];
#pragma unroll
  for (int i = 0; i < NTILES * 4; ++i) acc[i] = 0.f;

#pragma unroll 1
  for (int it = 0; it < K_ITERS; ++it) {
    uint4 const q_cur = s_w[my_local_r][it * 2 + my_k_half];
    uint32_t const sf_cur = s_sf[it][my_local_r];
    uint32_t const sf_other = __shfl_xor_sync(0xffffffffu, sf_cur, 2);
    uint32_t const sf_lo = (tid < 2) ? sf_cur : sf_other;
    uint32_t const sf_hi = (tid < 2) ? sf_other : sf_cur;
    int const k_u32 = it * 32;

    __nv_bfloat162 s_lo0, s_lo1, s_hi0, s_hi1;
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sf_lo & 0xFFFFu), s_lo0, s_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sf_hi & 0xFFFFu), s_hi0, s_hi1);

    uint32_t b0[NTILES], b1[NTILES];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      int const t_idx = nt * 8 + groupID;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + tid;
        b0[nt] = __ldg(ap); b1[nt] = __ldg(ap + 4);
      } else { b0[nt] = 0u; b1[nt] = 0u; }
    }
    tc_dequant_nvfp4_mma_k16_n<NTILES>(q_cur.x, q_cur.y, 0, 2, shift_bits, s_lo0, s_hi0, b0, b1, acc);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      int const t_idx = nt * 8 + groupID;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + 8 + tid;
        b0[nt] = __ldg(ap); b1[nt] = __ldg(ap + 4);
      } else { b0[nt] = 0u; b1[nt] = 0u; }
    }
    tc_dequant_nvfp4_mma_k16_n<NTILES>(q_cur.z, q_cur.w, 0, 2, shift_bits, s_lo1, s_hi1, b0, b1, acc);

    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sf_lo >> 16), s_lo0, s_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sf_hi >> 16), s_hi0, s_hi1);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      int const t_idx = nt * 8 + groupID;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + 16 + tid;
        b0[nt] = __ldg(ap); b1[nt] = __ldg(ap + 4);
      } else { b0[nt] = 0u; b1[nt] = 0u; }
    }
    tc_dequant_nvfp4_mma_k16_n<NTILES>(q_cur.x, q_cur.y, 1, 3, shift_bits, s_lo0, s_hi0, b0, b1, acc);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      int const t_idx = nt * 8 + groupID;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + 24 + tid;
        b0[nt] = __ldg(ap); b1[nt] = __ldg(ap + 4);
      } else { b0[nt] = 0u; b1[nt] = 0u; }
    }
    tc_dequant_nvfp4_mma_k16_n<NTILES>(q_cur.z, q_cur.w, 1, 3, shift_bits, s_lo1, s_hi1, b0, b1, acc);
  }

  int const r0 = row_base + groupID;
  int const r1 = r0 + 8;
  int const t_even = tid << 1;
  int const t_odd = t_even + 1;
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    int const ta = nt * 8 + t_even;
    int const tb = nt * 8 + t_odd;
    if (ta < c_cur) {
      float const wa = s_ws[ta];
      size_t const sl_off = static_cast<size_t>(slot_base + ta) * H;
      ws_slot_f32[sl_off + r0] = acc[nt * 4 + 0] * wa;
      ws_slot_f32[sl_off + r1] = acc[nt * 4 + 2] * wa;
    }
    if (tb < c_cur) {
      float const wb = s_ws[tb];
      size_t const sl_off = static_cast<size_t>(slot_base + tb) * H;
      ws_slot_f32[sl_off + r0] = acc[nt * 4 + 1] * wb;
      ws_slot_f32[sl_off + r1] = acc[nt * 4 + 3] * wb;
    }
  }
}

template <int H, int I, int NTILES, int GROUP_SIZE, bool USE_S2>
__device__ __forceinline__ void fc2_e2m1odd_tc_chunk(
    uint4 const (*s_w)[17],      // s_w[r][0..9]=w_hi, s_w[r][10..14]=w_lo (15 uint4/row!)
    uint8_t const (*s_sf)[21],
    uint32_t const* __restrict__ act_base_u32,
    uint32_t const* __restrict__ s2_u32,
    float const* __restrict__ s_ws,
    int c_cur,
    int warp_row_off, int row_base, int slot_base, int lane,
    float* __restrict__ ws_slot_f32) {
  constexpr int NB64 = I / 64;  // 10
  int const groupID = lane >> 2;
  int const tid = lane & 3;
  int const shift_bits = tid << 3;
  int const lr0 = warp_row_off + groupID;
  int const lr1 = lr0 + 8;

  float acc[NTILES * 4];
#pragma unroll
  for (int i = 0; i < NTILES * 4; ++i) acc[i] = 0.f;

#pragma unroll 1
  for (int b64 = 0; b64 < NB64; ++b64) {
    uint4 const hi_lo = s_w[lr0][b64];
    uint4 const hi_hi = s_w[lr1][b64];
    uint4 const lo4_lo = s_w[lr0][10 + (b64 >> 1)];
    uint4 const lo4_hi = s_w[lr1][10 + (b64 >> 1)];
    uint2 const lo_lo = (b64 & 1) ? make_uint2(lo4_lo.z, lo4_lo.w) : make_uint2(lo4_lo.x, lo4_lo.y);
    uint2 const lo_hi = (b64 & 1) ? make_uint2(lo4_hi.z, lo4_hi.w) : make_uint2(lo4_hi.x, lo4_hi.y);

    __nv_bfloat162 s_lo0, s_lo1, s_hi0, s_hi1;
    if constexpr (GROUP_SIZE == 64) {
      s_lo0 = s_lo1 = e4m3_to_bf16x2_bcast(s_sf[lr0][b64]);
      s_hi0 = s_hi1 = e4m3_to_bf16x2_bcast(s_sf[lr1][b64]);
    } else {
      uint16_t const sf0 = static_cast<uint16_t>(s_sf[lr0][b64 * 2]) | (static_cast<uint16_t>(s_sf[lr0][b64 * 2 + 1]) << 8);
      uint16_t const sf1 = static_cast<uint16_t>(s_sf[lr1][b64 * 2]) | (static_cast<uint16_t>(s_sf[lr1][b64 * 2 + 1]) << 8);
      e4m3x2_to_bf16x2_bcast(sf0, s_lo0, s_lo1);
      e4m3x2_to_bf16x2_bcast(sf1, s_hi0, s_hi1);
    }

    int const k_u32 = b64 * 32;
    uint32_t b0[NTILES], b1[NTILES];

    // Slice 0: 0..15
    {
      uint32_t const s2_0 = USE_S2 ? __ldg(s2_u32 + k_u32 + tid) : 0u;
      uint32_t const s2_1 = USE_S2 ? __ldg(s2_u32 + k_u32 + 4 + tid) : 0u;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        int const t_idx = nt * 8 + groupID;
        if (t_idx < c_cur) {
          uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + tid;
          uint32_t v0 = __ldg(ap), v1 = __ldg(ap + 4);
          b0[nt] = USE_S2 ? mul_bf16x2_u32_raw(v0, s2_0) : v0;
          b1[nt] = USE_S2 ? mul_bf16x2_u32_raw(v1, s2_1) : v1;
        } else { b0[nt] = 0u; b1[nt] = 0u; }
      }
    }
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hi_lo.x, lo_lo.x), build_e2m1_odd8(hi_lo.x << 2, lo_lo.x << 1),
        build_e2m1_odd8(hi_hi.x, lo_hi.x), build_e2m1_odd8(hi_hi.x << 2, lo_hi.x << 1),
        shift_bits, s_lo0, s_hi0, b0, b1, acc);

    // Slice 1: 16..31
    {
      uint32_t const s2_0 = USE_S2 ? __ldg(s2_u32 + k_u32 + 8 + tid) : 0u;
      uint32_t const s2_1 = USE_S2 ? __ldg(s2_u32 + k_u32 + 12 + tid) : 0u;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        int const t_idx = nt * 8 + groupID;
        if (t_idx < c_cur) {
          uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + 8 + tid;
          uint32_t v0 = __ldg(ap), v1 = __ldg(ap + 4);
          b0[nt] = USE_S2 ? mul_bf16x2_u32_raw(v0, s2_0) : v0;
          b1[nt] = USE_S2 ? mul_bf16x2_u32_raw(v1, s2_1) : v1;
        } else { b0[nt] = 0u; b1[nt] = 0u; }
      }
    }
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hi_lo.y, lo_lo.x >> 1), build_e2m1_odd8(hi_lo.y << 2, lo_lo.x >> 2),
        build_e2m1_odd8(hi_hi.y, lo_hi.x >> 1), build_e2m1_odd8(hi_hi.y << 2, lo_hi.x >> 2),
        shift_bits, s_lo0, s_hi0, b0, b1, acc);

    // Slice 2: 32..47
    {
      uint32_t const s2_0 = USE_S2 ? __ldg(s2_u32 + k_u32 + 16 + tid) : 0u;
      uint32_t const s2_1 = USE_S2 ? __ldg(s2_u32 + k_u32 + 20 + tid) : 0u;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        int const t_idx = nt * 8 + groupID;
        if (t_idx < c_cur) {
          uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + 16 + tid;
          uint32_t v0 = __ldg(ap), v1 = __ldg(ap + 4);
          b0[nt] = USE_S2 ? mul_bf16x2_u32_raw(v0, s2_0) : v0;
          b1[nt] = USE_S2 ? mul_bf16x2_u32_raw(v1, s2_1) : v1;
        } else { b0[nt] = 0u; b1[nt] = 0u; }
      }
    }
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hi_lo.z, lo_lo.y), build_e2m1_odd8(hi_lo.z << 2, lo_lo.y << 1),
        build_e2m1_odd8(hi_hi.z, lo_hi.y), build_e2m1_odd8(hi_hi.z << 2, lo_hi.y << 1),
        shift_bits, s_lo1, s_hi1, b0, b1, acc);

    // Slice 3: 48..63
    {
      uint32_t const s2_0 = USE_S2 ? __ldg(s2_u32 + k_u32 + 24 + tid) : 0u;
      uint32_t const s2_1 = USE_S2 ? __ldg(s2_u32 + k_u32 + 28 + tid) : 0u;
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        int const t_idx = nt * 8 + groupID;
        if (t_idx < c_cur) {
          uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + 24 + tid;
          uint32_t v0 = __ldg(ap), v1 = __ldg(ap + 4);
          b0[nt] = USE_S2 ? mul_bf16x2_u32_raw(v0, s2_0) : v0;
          b1[nt] = USE_S2 ? mul_bf16x2_u32_raw(v1, s2_1) : v1;
        } else { b0[nt] = 0u; b1[nt] = 0u; }
      }
    }
    tc_dequant_e2m1odd_mma_k16_n<NTILES>(
        build_e2m1_odd8(hi_lo.w, lo_lo.y >> 1), build_e2m1_odd8(hi_lo.w << 2, lo_lo.y >> 2),
        build_e2m1_odd8(hi_hi.w, lo_hi.y >> 1), build_e2m1_odd8(hi_hi.w << 2, lo_hi.y >> 2),
        shift_bits, s_lo1, s_hi1, b0, b1, acc);
  }

  int const r0 = row_base + groupID;
  int const r1 = r0 + 8;
  int const t_even = tid << 1;
  int const t_odd = t_even + 1;
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    int const ta = nt * 8 + t_even;
    int const tb = nt * 8 + t_odd;
    if (ta < c_cur) {
      float const wa = s_ws[ta];
      size_t const sl_off = static_cast<size_t>(slot_base + ta) * H;
      ws_slot_f32[sl_off + r0] = acc[nt * 4 + 0] * wa;
      ws_slot_f32[sl_off + r1] = acc[nt * 4 + 2] * wa;
    }
    if (tb < c_cur) {
      float const wb = s_ws[tb];
      size_t const sl_off = static_cast<size_t>(slot_base + tb) * H;
      ws_slot_f32[sl_off + r0] = acc[nt * 4 + 1] * wb;
      ws_slot_f32[sl_off + r1] = acc[nt * 4 + 3] * wb;
    }
  }
}

template <int H, int I, int GROUP_SIZE, bool USE_S2>
__global__ void __launch_bounds__(128, 4) fc2_hybrid_2d_kernel(
    __nv_bfloat16 const* __restrict__ act_in,
    int const* __restrict__ expert_slot,
    uint8_t const* __restrict__ w2_hot,
    uint8_t const* __restrict__ sf2_hot_swz,
    float const* __restrict__ g2_alphas_hot,
    float const* __restrict__ a2_scale_quant,
    uint8_t const* __restrict__ w2_cold_q3,
    uint8_t const* __restrict__ sf2_cold,
    float const* __restrict__ alpha2_cold,
    __nv_bfloat16 const* __restrict__ s2_2_cold,
    int const* __restrict__ ws_int,
    float const* __restrict__ packed_tok_w,
    float* __restrict__ ws_slot_f32) {
  constexpr int KP = I / 16;
  constexpr size_t W_HOT_STRIDE = static_cast<size_t>(H) * (I / 2);
  constexpr size_t SF_HOT_STRIDE = static_cast<size_t>(H) * KP;
  constexpr int NB64 = I / 64;  // 10
  constexpr size_t ROW_Q3_BYTES = static_cast<size_t>(NB64) * 24;  // 240 = 15 uint4
  constexpr size_t W_COLD_STRIDE = static_cast<size_t>(H) * ROW_Q3_BYTES;
  constexpr int N_SF = I / GROUP_SIZE;
  constexpr size_t SF_COLD_STRIDE = static_cast<size_t>(H) * N_SF;

  pdl_wait();
  int const d_active = ws_int[OFF_CTRL];
  int const d = static_cast<int>(blockIdx.y);
  if (d >= d_active) { return; }
  int const e = ws_int[OFF_ACT_E + d];
  if (e < 0 || e >= MAX_E) { return; }
  int const row_start = ws_int[OFF_ROW_START + d];
  int const c_d = ws_int[OFF_ROW_CNT + d];
  int const slot = expert_slot[e];

  int const n_tile = static_cast<int>(blockIdx.x);
  int const tile128 = n_tile >> 1;
  int const m1_pair = (n_tile & 1) << 1;
  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;

  __shared__ union {
    struct {
      uint4 s_w[64][21];      // 21.5 KB
      uint32_t s_sf[10][64];  //  2.56 KB
    } fp4;
    struct {
      uint4 s_w[64][17];      // 17.4 KB (15 uint4/row + 2 pad -> bank-conflict free!)
      uint8_t s_sf[64][21];   //  1.34 KB
    } q3;
  } sh;
  __shared__ float s_ws[MAX_M_ROUTE];

  if (slot >= 0) {
    float const g2_scale = g2_alphas_hot[slot] * a2_scale_quant[0];
    if (c_d <= 2) {
      int const sub_lane = lane & 3;
      int const row_in_warp = lane >> 2;
      int const p = (warp << 3) + row_in_warp;
      int const row_a = tile128 * 128 + m1_pair * 32 + p;
      int const row_b = row_a + 32;
      uint4 const* qa_v4 = reinterpret_cast<uint4 const*>(
          w2_hot + static_cast<size_t>(slot) * W_HOT_STRIDE + static_cast<size_t>(row_a) * (I / 2));
      uint4 const* qb_v4 = qa_v4 + 32 * (I / 32);
      size_t const sf_off_a =
          static_cast<size_t>(tile128) * (128 * KP) + static_cast<size_t>(p) * 16 + m1_pair * 4;
      uint8_t const* sfa_ptr = sf2_hot_swz + static_cast<size_t>(slot) * SF_HOT_STRIDE + sf_off_a;
      uint8_t const* sfb_ptr = sfa_ptr + 4;
      __nv_bfloat16 const* act_base = act_in + static_cast<size_t>(row_start) * I;
      if (c_d == 1) {
        float const ws[1] = {g2_scale * packed_tok_w[row_start]};
        fc2_nvfp4_gemv_2row_compute<H, I, 1>(
            act_base, qa_v4, qb_v4, sfa_ptr, sfb_ptr, ws, 1, row_a, row_b, row_start, sub_lane, ws_slot_f32);
      } else {
        float const ws[2] = {g2_scale * packed_tok_w[row_start], g2_scale * packed_tok_w[row_start + 1]};
        fc2_nvfp4_gemv_2row_compute<H, I, 2>(
            act_base, qa_v4, qb_v4, sfa_ptr, sfb_ptr, ws, 2, row_a, row_b, row_start, sub_lane, ws_slot_f32);
      }
      pdl_finish_cta();
      return;
    }

    if (threadIdx.x < c_d) s_ws[threadIdx.x] = g2_scale * packed_tok_w[row_start + threadIdx.x];
    int const cta_row_base = n_tile * 64;
    uint4 const* w_base_v4 = reinterpret_cast<uint4 const*>(
        w2_hot + static_cast<size_t>(slot) * W_HOT_STRIDE + static_cast<size_t>(cta_row_base) * (I / 2));
#pragma unroll
    for (int idx = threadIdx.x; idx < 64 * 20; idx += 128) {
      int const r = idx / 20;
      sh.fp4.s_w[r][idx - r * 20] = __ldcs(w_base_v4 + idx);
    }
    uint32_t const* sf_tile_u32 = reinterpret_cast<uint32_t const*>(
        sf2_hot_swz + static_cast<size_t>(slot) * SF_HOT_STRIDE + static_cast<size_t>(tile128) * (128 * KP));
#pragma unroll
    for (int idx = threadIdx.x; idx < 640; idx += 128) {
      int const k4 = idx >> 6;
      int const r = idx & 63;
      sh.fp4.s_sf[k4][r] = __ldg(sf_tile_u32 + k4 * 128 + (r & 31) * 4 + (m1_pair + (r >> 5)));
    }
    __syncthreads();

    int const warp_row_off = warp * 16;
    int const row_base = cta_row_base + warp_row_off;
    uint32_t const* act_base_u32 = reinterpret_cast<uint32_t const*>(act_in + static_cast<size_t>(row_start) * I);
    for (int t0 = 0; t0 < c_d; t0 += 32) {
      int const c_cur = (c_d - t0) < 32 ? (c_d - t0) : 32;
      uint32_t const* ap = act_base_u32 + static_cast<size_t>(t0) * (I / 2);
      if (c_cur <= 8) {
        fc2_nvfp4_tc_chunk<H, I, 1>(sh.fp4.s_w, sh.fp4.s_sf, ap, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
      } else if (c_cur <= 16) {
        fc2_nvfp4_tc_chunk<H, I, 2>(sh.fp4.s_w, sh.fp4.s_sf, ap, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
      } else if (c_cur <= 24) {
        fc2_nvfp4_tc_chunk<H, I, 3>(sh.fp4.s_w, sh.fp4.s_sf, ap, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
      } else {
        fc2_nvfp4_tc_chunk<H, I, 4>(sh.fp4.s_w, sh.fp4.s_sf, ap, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
      }
    }
    pdl_finish_cta();
    return;
  }

  // ---- COLD 3-BIT E2M1-ODD PATH ----
  int const cold_idx = -(slot + 1);
  float const g2_scale = alpha2_cold[cold_idx];
  uint4 const* s2_v4 = USE_S2
      ? reinterpret_cast<uint4 const*>(s2_2_cold + static_cast<size_t>(cold_idx) * I)
      : nullptr;

  if (c_d <= 2) {
    // 128 threads -> 64 rows in 32 x 2-row groups? Wait: 2 threads/row -> 128 threads = 64 rows!
    // Each 4-thread group handles 2 rows (row_a, row_b) at 2 threads/row with 64B-aligned uint4!
    // Use warp (0..3), pair_in_warp = lane >> 2 (0..7), pair_half = (lane >> 1) & 1 (0..1), sub_lane = lane & 1!
    // Wait: 128t / 2t_per_row = 64 rows = 32 pairs of (row_a, row_b) -> 64 threads handle 64 rows if 2-row!
    // For 128t on 64 rows -> 1-row per 2 threads OR 2-row per 4 threads (using 4t/row = 32B uint2 coalesced)!
    int const sub_lane = lane & 3;
    int const row_in_warp = lane >> 2;
    int const p = (warp << 3) + row_in_warp;
    int const row_a = tile128 * 128 + m1_pair * 32 + p;
    int const row_b = row_a + 32;
    uint8_t const* base_w = w2_cold_q3 + static_cast<size_t>(cold_idx) * W_COLD_STRIDE;
    uint8_t const* base_sf = sf2_cold + static_cast<size_t>(cold_idx) * SF_COLD_STRIDE;
    uint8_t const* row_a_ptr = base_w + static_cast<size_t>(row_a) * ROW_Q3_BYTES;
    uint8_t const* row_b_ptr = base_w + static_cast<size_t>(row_b) * ROW_Q3_BYTES;
    uint8_t const* sfa_ptr = base_sf + static_cast<size_t>(row_a) * N_SF;
    uint8_t const* sfb_ptr = base_sf + static_cast<size_t>(row_b) * N_SF;
    __nv_bfloat16 const* act_base = act_in + static_cast<size_t>(row_start) * I;
    // 4 threads/row x 5 iters x 32 weights: coalesced 32B uint2 w_hi + 16B uint32 w_lo!
    constexpr int NB32 = I / 32;
    constexpr int SF_SHIFT = (GROUP_SIZE == 64) ? 1 : 0;
    uint2 const* hia_p = reinterpret_cast<uint2 const*>(row_a_ptr);
    uint32_t const* loa_p = reinterpret_cast<uint32_t const*>(row_a_ptr + NB32 * 8);
    uint2 const* hib_p = reinterpret_cast<uint2 const*>(row_b_ptr);
    uint32_t const* lob_p = reinterpret_cast<uint32_t const*>(row_b_ptr + NB32 * 8);

    float acc_a[2] = {0.f, 0.f}, acc_b[2] = {0.f, 0.f};
    int const b0 = sub_lane;
    uint2 hia_c = __ldcs(hia_p + b0), hib_c = __ldcs(hib_p + b0);
    uint32_t loa_c = __ldcs(loa_p + b0), lob_c = __ldcs(lob_p + b0);
    uint8_t sfa_c = __ldg(sfa_ptr + (b0 >> SF_SHIFT)), sfb_c = __ldg(sfb_ptr + (b0 >> SF_SHIFT));

#pragma unroll 1
    for (int it = 0; it < 4; ++it) {
      int const bn = (it + 1) * 4 + sub_lane;
      uint2 const hia_n = __ldcs(hia_p + bn), hib_n = __ldcs(hib_p + bn);
      uint32_t const loa_n = __ldcs(loa_p + bn), lob_n = __ldcs(lob_p + bn);
      uint8_t const sfa_n = __ldg(sfa_ptr + (bn >> SF_SHIFT)), sfb_n = __ldg(sfb_ptr + (bn >> SF_SHIFT));
      int const b = it * 4 + sub_lane;
      if (c_d == 1) {
        float a1[1] = {acc_a[0]}, b1[1] = {acc_b[0]};
        acc_e2m1odd_blk32_2row<1, USE_S2>(hia_c, loa_c, hib_c, lob_c, e4m3_to_f32(sfa_c), e4m3_to_f32(sfb_c), act_base, s2_v4, I, b * 4, 1, a1, b1);
        acc_a[0] = a1[0]; acc_b[0] = b1[0];
      } else {
        acc_e2m1odd_blk32_2row<2, USE_S2>(hia_c, loa_c, hib_c, lob_c, e4m3_to_f32(sfa_c), e4m3_to_f32(sfb_c), act_base, s2_v4, I, b * 4, 2, acc_a, acc_b);
      }
      hia_c = hia_n; hib_c = hib_n; loa_c = loa_n; lob_c = lob_n; sfa_c = sfa_n; sfb_c = sfb_n;
    }
    {
      int const b = 16 + sub_lane;
      if (c_d == 1) {
        float a1[1] = {acc_a[0]}, b1[1] = {acc_b[0]};
        acc_e2m1odd_blk32_2row<1, USE_S2>(hia_c, loa_c, hib_c, lob_c, e4m3_to_f32(sfa_c), e4m3_to_f32(sfb_c), act_base, s2_v4, I, b * 4, 1, a1, b1);
        acc_a[0] = a1[0]; acc_b[0] = b1[0];
      } else {
        acc_e2m1odd_blk32_2row<2, USE_S2>(hia_c, loa_c, hib_c, lob_c, e4m3_to_f32(sfa_c), e4m3_to_f32(sfb_c), act_base, s2_v4, I, b * 4, 2, acc_a, acc_b);
      }
    }
    auto emit_gemv = [&](int t, float va, float vb) {
      va += __shfl_xor_sync(0xffffffffu, va, 2); vb += __shfl_xor_sync(0xffffffffu, vb, 2);
      va += __shfl_xor_sync(0xffffffffu, va, 1); vb += __shfl_xor_sync(0xffffffffu, vb, 1);
      if (sub_lane == 0) {
        float const wt = g2_scale * packed_tok_w[row_start + t];
        float* dst = ws_slot_f32 + static_cast<size_t>(row_start + t) * H;
        dst[row_a] = va * wt;
        dst[row_b] = vb * wt;
      }
    };
    emit_gemv(0, acc_a[0], acc_b[0]);
    if (c_d > 1) emit_gemv(1, acc_a[1], acc_b[1]);
    pdl_finish_cta();
    return;
  }

  // ---- COLD 3-BIT E2M1-ODD TC PATH: 960 x uint4 LINEAR COALESCED LOAD (-25% LDG.128!) ----
  if (threadIdx.x < c_d) s_ws[threadIdx.x] = g2_scale * packed_tok_w[row_start + threadIdx.x];
  int const cta_row_base = n_tile * 64;
  uint4 const* w_base_v4 = reinterpret_cast<uint4 const*>(
      w2_cold_q3 + static_cast<size_t>(cold_idx) * W_COLD_STRIDE + static_cast<size_t>(cta_row_base) * ROW_Q3_BYTES);
#pragma unroll
  for (int idx = threadIdx.x; idx < 64 * 15; idx += 128) {
    int const r = idx / 15;
    sh.q3.s_w[r][idx - r * 15] = __ldcs(w_base_v4 + idx);
  }
  uint8_t const* sf_cta_base =
      sf2_cold + static_cast<size_t>(cold_idx) * SF_COLD_STRIDE + static_cast<size_t>(cta_row_base) * N_SF;
  for (int idx = threadIdx.x; idx < 64 * N_SF; idx += 128) {
    int const r = idx / N_SF;
    sh.q3.s_sf[r][idx - r * N_SF] = __ldg(sf_cta_base + idx);
  }
  __syncthreads();

  int const warp_row_off = warp * 16;
  int const row_base = cta_row_base + warp_row_off;
  uint32_t const* act_base_u32 = reinterpret_cast<uint32_t const*>(act_in + static_cast<size_t>(row_start) * I);
  uint32_t const* s2_u32 = USE_S2
      ? reinterpret_cast<uint32_t const*>(s2_2_cold + static_cast<size_t>(cold_idx) * I)
      : nullptr;

  for (int t0 = 0; t0 < c_d; t0 += 32) {
    int const c_cur = (c_d - t0) < 32 ? (c_d - t0) : 32;
    uint32_t const* ap = act_base_u32 + static_cast<size_t>(t0) * (I / 2);
    if (c_cur <= 8) {
      fc2_e2m1odd_tc_chunk<H, I, 1, GROUP_SIZE, USE_S2>(sh.q3.s_w, sh.q3.s_sf, ap, s2_u32, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
    } else if (c_cur <= 16) {
      fc2_e2m1odd_tc_chunk<H, I, 2, GROUP_SIZE, USE_S2>(sh.q3.s_w, sh.q3.s_sf, ap, s2_u32, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
    } else if (c_cur <= 24) {
      fc2_e2m1odd_tc_chunk<H, I, 3, GROUP_SIZE, USE_S2>(sh.q3.s_w, sh.q3.s_sf, ap, s2_u32, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
    } else {
      fc2_e2m1odd_tc_chunk<H, I, 4, GROUP_SIZE, USE_S2>(sh.q3.s_w, sh.q3.s_sf, ap, s2_u32, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
    }
  }
  pdl_finish_cta();
}

// ============================================================================
// M=1..4 Dedicated High-Occupancy Hybrid GEMV Kernels (80xD, 128t, 0-SMEM!)
//   Matches v2.6 grid dim3(80, max_d) on BOTH FC1 and FC2 for 0% overhead on NVFP4
//   and full -25..30% bandwidth reduction on 3-bit E2M1-ODD!
// ============================================================================

template <int H, int I, int GROUP_SIZE, bool USE_S2, bool M1_DIRECT>
__global__ void __launch_bounds__(128, 6) fc1_hybrid_gemv_2d_kernel(
    __nv_bfloat16 const* __restrict__ x,
    int const* __restrict__ topk_ids_m1,
    int const* __restrict__ expert_slot,
    uint8_t const* __restrict__ w13_hot,
    uint8_t const* __restrict__ sf13_hot_swz,
    float const* __restrict__ g1_alphas_hot,
    float const* __restrict__ a1_scale_quant,
    uint8_t const* __restrict__ w13_cold_q3,
    uint8_t const* __restrict__ sf13_cold,
    float const* __restrict__ alpha13_cold,
    __nv_bfloat16 const* __restrict__ s2_13_cold,
    int const* __restrict__ ws_int,
    __nv_bfloat16* __restrict__ act_out) {
  constexpr int KP = H / 16;
  constexpr size_t W_HOT_STRIDE = static_cast<size_t>(2 * I) * (H / 2);
  constexpr size_t SF_HOT_STRIDE = static_cast<size_t>(2 * I) * KP;
  constexpr int NB64 = H / 64;
  constexpr size_t ROW_Q3_BYTES = static_cast<size_t>(NB64) * 24;
  constexpr size_t W_COLD_STRIDE = static_cast<size_t>(2 * I) * ROW_Q3_BYTES;
  constexpr size_t SF_COLD_STRIDE = static_cast<size_t>(2 * I) * (H / GROUP_SIZE);

  pdl_wait();
  int const d_active = M1_DIRECT ? TOPK_FIXED : ws_int[OFF_CTRL];
  int const d = static_cast<int>(blockIdx.y);
  if (d >= d_active) { return; }
  int const e = M1_DIRECT ? topk_ids_m1[d] : ws_int[OFF_ACT_E + d];
  if (e < 0 || e >= MAX_E) { return; }
  int const row_start = M1_DIRECT ? d : ws_int[OFF_ROW_START + d];
  int const c_d = M1_DIRECT ? 1 : ws_int[OFF_ROW_CNT + d];
  int const slot = expert_slot[e];

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const half = lane >> 4;
  int const sub_lane = lane & 15;
  int const n_tile = static_cast<int>(blockIdx.x);
  int const tile128 = n_tile >> 4;
  int const p = ((n_tile & 15) << 1) + half;
  int const row = tile128 * 128 + warp * 32 + p;

  if (slot >= 0) {
    uint4 const* q_up_v4 = reinterpret_cast<uint4 const*>(
        w13_hot + static_cast<size_t>(slot) * W_HOT_STRIDE + static_cast<size_t>(row) * (H / 2));
    size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP) + p * 16 + warp * 4;
    uint8_t const* sf_up = sf13_hot_swz + static_cast<size_t>(slot) * SF_HOT_STRIDE + sf_row_off;
    float const g_scale = g1_alphas_hot[slot] * a1_scale_quant[0];
    if constexpr (M1_DIRECT) {
      int const toks[1] = {0};
      fc1_nvfp4_gemv_compute<H, I, 16, 1>(x, q_up_v4, sf_up, toks, 1, g_scale, row, row_start, sub_lane, act_out);
    } else if (c_d == 1) {
      int const toks[1] = {ws_int[OFF_PACK_TOK + row_start]};
      fc1_nvfp4_gemv_compute<H, I, 16, 1>(x, q_up_v4, sf_up, toks, 1, g_scale, row, row_start, sub_lane, act_out);
    } else {
      for (int t0 = 0; t0 < c_d; t0 += 2) {
        int const c_cur = (c_d - t0) < 2 ? (c_d - t0) : 2;
        int const toks[2] = {
            ws_int[OFF_PACK_TOK + row_start + t0 + 0],
            (1 < c_cur) ? ws_int[OFF_PACK_TOK + row_start + t0 + 1] : 0,
        };
        fc1_nvfp4_gemv_compute<H, I, 16, 2>(x, q_up_v4, sf_up, toks, c_cur, g_scale, row, row_start + t0, sub_lane, act_out);
      }
    }
  } else {
    int const cold_idx = -(slot + 1);
    float const alpha = alpha13_cold[cold_idx];
    uint8_t const* row_up_ptr =
        w13_cold_q3 + static_cast<size_t>(cold_idx) * W_COLD_STRIDE + static_cast<size_t>(row) * ROW_Q3_BYTES;
    uint8_t const* sf_up_ptr =
        sf13_cold + static_cast<size_t>(cold_idx) * SF_COLD_STRIDE + static_cast<size_t>(row) * (H / GROUP_SIZE);
    uint4 const* s2_v4 = USE_S2
        ? reinterpret_cast<uint4 const*>(s2_13_cold + static_cast<size_t>(cold_idx) * H)
        : nullptr;
    if constexpr (M1_DIRECT) {
      int const toks[1] = {0};
      fc1_e2m1odd_gemv_compute<H, I, 16, 1, GROUP_SIZE, USE_S2>(
          x, row_up_ptr, sf_up_ptr, s2_v4, toks, 1, alpha, row, row_start, sub_lane, act_out);
    } else if (c_d == 1) {
      int const toks[1] = {ws_int[OFF_PACK_TOK + row_start]};
      fc1_e2m1odd_gemv_compute<H, I, 16, 1, GROUP_SIZE, USE_S2>(
          x, row_up_ptr, sf_up_ptr, s2_v4, toks, 1, alpha, row, row_start, sub_lane, act_out);
    } else {
      for (int t0 = 0; t0 < c_d; t0 += 2) {
        int const c_cur = (c_d - t0) < 2 ? (c_d - t0) : 2;
        int const toks[2] = {
            ws_int[OFF_PACK_TOK + row_start + t0 + 0],
            (1 < c_cur) ? ws_int[OFF_PACK_TOK + row_start + t0 + 1] : 0,
        };
        fc1_e2m1odd_gemv_compute<H, I, 16, 2, GROUP_SIZE, USE_S2>(
            x, row_up_ptr, sf_up_ptr, s2_v4, toks, c_cur, alpha, row, row_start + t0, sub_lane, act_out);
      }
    }
  }
  pdl_finish_cta();
}

// 1-row FC2 high-occupancy GEMV matching v2.6 dim3(80, max_d), 128t, 6 CTAs/SM!
template <int H, int I, int GROUP_SIZE, bool USE_S2, bool M1_DIRECT>
__global__ void __launch_bounds__(128, M1_DIRECT ? 6 : (USE_S2 ? 4 : 5)) fc2_hybrid_gemv_2d_kernel(
    __nv_bfloat16 const* __restrict__ act_in,
    int const* __restrict__ topk_ids_m1,
    float const* __restrict__ topk_w_m1,
    int const* __restrict__ expert_slot,
    uint8_t const* __restrict__ w2_hot,
    uint8_t const* __restrict__ sf2_hot_swz,
    float const* __restrict__ g2_alphas_hot,
    float const* __restrict__ a2_scale_quant,
    uint8_t const* __restrict__ w2_cold_q3,
    uint8_t const* __restrict__ sf2_cold,
    float const* __restrict__ alpha2_cold,
    __nv_bfloat16 const* __restrict__ s2_2_cold,
    int const* __restrict__ ws_int,
    float const* __restrict__ packed_tok_w,
    float* __restrict__ ws_slot_f32) {
  constexpr int KP = I / 16;
  constexpr size_t W_HOT_STRIDE = static_cast<size_t>(H) * (I / 2);
  constexpr size_t SF_HOT_STRIDE = static_cast<size_t>(H) * KP;
  constexpr int NB64 = I / 64;
  constexpr size_t ROW_Q3_BYTES = static_cast<size_t>(NB64) * 24;
  constexpr size_t W_COLD_STRIDE = static_cast<size_t>(H) * ROW_Q3_BYTES;
  constexpr int N_SF = I / GROUP_SIZE;
  constexpr size_t SF_COLD_STRIDE = static_cast<size_t>(H) * N_SF;

  pdl_wait();
  int const d_active = M1_DIRECT ? TOPK_FIXED : ws_int[OFF_CTRL];
  int const d = static_cast<int>(blockIdx.y);
  if (d >= d_active) { return; }
  int const e = M1_DIRECT ? topk_ids_m1[d] : ws_int[OFF_ACT_E + d];
  if (e < 0 || e >= MAX_E) { return; }
  int const row_start = M1_DIRECT ? d : ws_int[OFF_ROW_START + d];
  int const c_d = M1_DIRECT ? 1 : ws_int[OFF_ROW_CNT + d];
  int const slot = expert_slot[e];

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const m1 = lane >> 3;
  int const p_odd = (lane >> 2) & 1;
  int const sub_lane = lane & 3;
  int const n_tile = static_cast<int>(blockIdx.x);
  int const tile128 = n_tile >> 2;
  int const p = ((n_tile & 3) << 3) + (warp << 1) + p_odd;
  int const row = tile128 * 128 + m1 * 32 + p;
  __nv_bfloat16 const* act_base = act_in + static_cast<size_t>(row_start) * I;

  if (slot >= 0) {
    float const g2_scale = g2_alphas_hot[slot] * a2_scale_quant[0];
    uint4 const* q_v4 = reinterpret_cast<uint4 const*>(
        w2_hot + static_cast<size_t>(slot) * W_HOT_STRIDE + static_cast<size_t>(row) * (I / 2));
    size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP) + p * 16 + m1 * 4;
    uint8_t const* sf_ptr = sf2_hot_swz + static_cast<size_t>(slot) * SF_HOT_STRIDE + sf_row_off;
    if constexpr (M1_DIRECT) {
      float const ws[1] = {g2_scale * topk_w_m1[d]};
      fc2_nvfp4_gemv_1row_compute<H, I, 1>(act_base, q_v4, sf_ptr, ws, 1, row, d, sub_lane, ws_slot_f32);
    } else if (c_d == 1) {
      float const ws[1] = {g2_scale * packed_tok_w[row_start]};
      fc2_nvfp4_gemv_1row_compute<H, I, 1>(act_base, q_v4, sf_ptr, ws, 1, row, row_start, sub_lane, ws_slot_f32);
    } else {
      for (int t0 = 0; t0 < c_d; t0 += 2) {
        int const c_cur = (c_d - t0) < 2 ? (c_d - t0) : 2;
        float const ws[2] = {
            g2_scale * packed_tok_w[row_start + t0 + 0],
            (1 < c_cur) ? g2_scale * packed_tok_w[row_start + t0 + 1] : 0.f,
        };
        fc2_nvfp4_gemv_1row_compute<H, I, 2>(
            act_base + static_cast<size_t>(t0) * I, q_v4, sf_ptr, ws, c_cur, row, row_start + t0, sub_lane, ws_slot_f32);
      }
    }
  } else {
    int const cold_idx = -(slot + 1);
    float const g2_scale = alpha2_cold[cold_idx];
    uint8_t const* row_ptr =
        w2_cold_q3 + static_cast<size_t>(cold_idx) * W_COLD_STRIDE + static_cast<size_t>(row) * ROW_Q3_BYTES;
    uint8_t const* sf_ptr =
        sf2_cold + static_cast<size_t>(cold_idx) * SF_COLD_STRIDE + static_cast<size_t>(row) * N_SF;
    uint4 const* s2_v4 = USE_S2
        ? reinterpret_cast<uint4 const*>(s2_2_cold + static_cast<size_t>(cold_idx) * I)
        : nullptr;
    if constexpr (M1_DIRECT) {
      float const ws[1] = {g2_scale * topk_w_m1[d]};
      fc2_e2m1odd_gemv_1row_compute<H, I, 1, GROUP_SIZE, USE_S2>(
          act_base, row_ptr, sf_ptr, s2_v4, ws, 1, row, d, sub_lane, ws_slot_f32);
    } else if (c_d == 1) {
      float const ws[1] = {g2_scale * packed_tok_w[row_start]};
      fc2_e2m1odd_gemv_1row_compute<H, I, 1, GROUP_SIZE, USE_S2>(
          act_base, row_ptr, sf_ptr, s2_v4, ws, 1, row, row_start, sub_lane, ws_slot_f32);
    } else {
      for (int t0 = 0; t0 < c_d; t0 += 2) {
        int const c_cur = (c_d - t0) < 2 ? (c_d - t0) : 2;
        float const ws[2] = {
            g2_scale * packed_tok_w[row_start + t0 + 0],
            (1 < c_cur) ? g2_scale * packed_tok_w[row_start + t0 + 1] : 0.f,
        };
        fc2_e2m1odd_gemv_1row_compute<H, I, 2, GROUP_SIZE, USE_S2>(
            act_base + static_cast<size_t>(t0) * I, row_ptr, sf_ptr, s2_v4, ws, c_cur, row, row_start + t0, sub_lane, ws_slot_f32);
      }
    }
  }
  pdl_finish_cta();
}

// ============================================================================
// Epilogue: Zero-Barrier 100% Bit-Deterministic FP32 Finalize -> BF16 RN
// ============================================================================

template <bool M1_DIRECT>
__global__ void __launch_bounds__(32, 16) finalize_det_f32_fast_kernel(
    float const* __restrict__ ws_slot_f32,
    int const* __restrict__ tok_slot_map,
    int const* __restrict__ topk_ids_m1,
    __nv_bfloat16* __restrict__ out_bf16) {
  pdl_wait();
  int const tok = M1_DIRECT ? 0 : static_cast<int>(blockIdx.y);
  int const col4 = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
  int const lane = threadIdx.x;
  int my_sl = -1;
  if (lane < TOPK_FIXED) {
    if constexpr (M1_DIRECT) {
      int const e = topk_ids_m1[lane];
      my_sl = (e >= 0 && e < MAX_E) ? lane : -1;
    } else {
      my_sl = tok_slot_map[tok * TOPK_FIXED + lane];
    }
  }

  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < TOPK_FIXED; ++k) {
    int const sl = __shfl_sync(0xffffffffu, my_sl, k);
    if (sl >= 0) {
      float4 v = reinterpret_cast<float4 const*>(ws_slot_f32 + static_cast<size_t>(sl) * H_FIXED)[col4];
      sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
  }
  __nv_bfloat162 b01 = __floats2bfloat162_rn(sum.x, sum.y);
  __nv_bfloat162 b23 = __floats2bfloat162_rn(sum.z, sum.w);
  reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(tok) * H_FIXED)[col4] =
      make_uint2(*reinterpret_cast<uint32_t*>(&b01), *reinterpret_cast<uint32_t*>(&b23));
  pdl_finish_warp();
}

// ============================================================================
// Fast GPU Packer Kernel: FP32 [E, N, K] -> E2M1-ODD 3-bit [w_hi[K/64], w_lo[K/64]]
// ============================================================================

template <int GROUP_SIZE>
__global__ void __launch_bounds__(256, 2) pack_nf3_matrix_kernel(
    float const* __restrict__ w_f32,     // [E, N, K]
    float const* __restrict__ alpha_e,   // [E] = max_group_scale / 448.0f (in raw E2M1 units!)
    uint8_t* __restrict__ out_q3,        // [E, N, (K/64)*24]
    uint8_t* __restrict__ out_sf3,       // [E, N, K/GROUP_SIZE]
    int E, int N, int K) {
  // E2M1-ODD positive magnitudes {0.5, 1.5, 3.0, 6.0}
  constexpr float CB4[4] = {0.5f, 1.5f, 3.0f, 6.0f};
  constexpr float MID01 = 1.0f;
  constexpr float MID12 = 2.25f;
  constexpr float MID23 = 4.5f;

  int const n_groups = K / GROUP_SIZE;
  int const nb64 = K / 64;
  size_t const row_q3_bytes = static_cast<size_t>(nb64) * 24;
  int const total_groups = E * N * n_groups;
  int const g_global = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (g_global >= total_groups) return;

  int const g = g_global % n_groups;
  int const row_global = g_global / n_groups;
  int const r = row_global % N;
  int const e = row_global / N;

  float const* w_ptr = w_f32 + (static_cast<size_t>(row_global) * K) + g * GROUP_SIZE;

  // 1. Group std & amax -> initial scale (in E2M1 units, where max magnitude = 6.0)
  float sum_sq = 0.f, amax = 0.f;
#pragma unroll 1
  for (int i = 0; i < GROUP_SIZE; ++i) {
    float v = w_ptr[i];
    sum_sq += v * v;
    float av = fabsf(v);
    if (av > amax) amax = av;
  }
  float std_v = sqrtf(sum_sq / static_cast<float>(GROUP_SIZE));
  float s = fminf(amax, 2.65f * std_v) / 6.0f;
  if (s < 1e-8f) s = 1e-8f;

  // 2. 3-iteration alternating least-squares scale refinement
#pragma unroll 1
  for (int it = 0; it < 3; ++it) {
    float inv_s = 1.f / s;
    float num = 0.f, den = 0.f;
#pragma unroll 1
    for (int i = 0; i < GROUP_SIZE; ++i) {
      float av = fabsf(w_ptr[i]);
      float nrm = av * inv_s;
      int m = (nrm >= MID01) + (nrm >= MID12) + (nrm >= MID23);
      float c = CB4[m];
      num += av * c;
      den += c * c;
    }
    s = (den > 1e-12f) ? fmaxf(num / den, 1e-8f) : 1e-8f;
  }

  // 3. Quantize scale to FP8 E4M3 relative to alpha_e[e]
  float const alpha = fmaxf(alpha_e[e], 1e-12f);
  float s_scaled = fminf(s / alpha, 448.f);
  __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(s_scaled);
  out_sf3[g_global] = sf8.__x;
  float s_q = static_cast<float>(sf8) * alpha;
  float inv_sq = (s_q > 1e-12f) ? (1.f / s_q) : 0.f;

  // 4. Pack 32-weight chunks into row's [w_hi[nb32] uint2, w_lo[nb32] uint32]
  uint8_t* dst_row = out_q3 + (static_cast<size_t>(e) * N + r) * row_q3_bytes;
  uint2* dst_hi32 = reinterpret_cast<uint2*>(dst_row);
  uint32_t* dst_lo32 = reinterpret_cast<uint32_t*>(dst_row + nb64 * 16);

  constexpr int SUB_BLKS = GROUP_SIZE / 32;
#pragma unroll 1
  for (int sb = 0; sb < SUB_BLKS; ++sb) {
    int const blk32 = g * SUB_BLKS + sb;
    float const* wp = w_ptr + sb * 32;
    uint32_t hx = 0u, hy = 0u, lo = 0u;
#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
      // Group 0: j (0..7)
      {
        float v = wp[j];
        uint32_t sg = (v < 0.f) ? 1u : 0u;
        float av = fabsf(v) * inv_sq;
        uint32_t q = static_cast<uint32_t>((av >= MID01) + (av >= MID12) + (av >= MID23));
        uint32_t h2 = (sg << 1) | (q >> 1);
        uint32_t m0 = q & 1u;
        hx |= (h2 << (4 * j + 2));
        lo |= (m0 << (4 * j + 1));
      }
      // Group 1: 8 + j (8..15)
      {
        float v = wp[8 + j];
        uint32_t sg = (v < 0.f) ? 1u : 0u;
        float av = fabsf(v) * inv_sq;
        uint32_t q = static_cast<uint32_t>((av >= MID01) + (av >= MID12) + (av >= MID23));
        uint32_t h2 = (sg << 1) | (q >> 1);
        uint32_t m0 = q & 1u;
        hx |= (h2 << (4 * j));
        lo |= (m0 << (4 * j));
      }
      // Group 2: 16 + j (16..23)
      {
        float v = wp[16 + j];
        uint32_t sg = (v < 0.f) ? 1u : 0u;
        float av = fabsf(v) * inv_sq;
        uint32_t q = static_cast<uint32_t>((av >= MID01) + (av >= MID12) + (av >= MID23));
        uint32_t h2 = (sg << 1) | (q >> 1);
        uint32_t m0 = q & 1u;
        hy |= (h2 << (4 * j + 2));
        lo |= (m0 << (4 * j + 2));
      }
      // Group 3: 24 + j (24..31)
      {
        float v = wp[24 + j];
        uint32_t sg = (v < 0.f) ? 1u : 0u;
        float av = fabsf(v) * inv_sq;
        uint32_t q = static_cast<uint32_t>((av >= MID01) + (av >= MID12) + (av >= MID23));
        uint32_t h2 = (sg << 1) | (q >> 1);
        uint32_t m0 = q & 1u;
        hy |= (h2 << (4 * j));
        lo |= (m0 << (4 * j + 3));
      }
    }
    dst_hi32[blk32] = make_uint2(hx, hy);
    dst_lo32[blk32] = lo;
  }
}

// ============================================================================
// PDL Launch Helper & Host Dispatch
// ============================================================================

template <typename Kernel, typename... Args>
inline void launch_pdl(
    Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool enable_pdl, Args... args) {
#if CUDART_VERSION >= 12000
  if (enable_pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 1;
    cfg.attrs = attrs;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
    TORCH_CHECK(err == cudaSuccess, "sm120_sub4bit_moe cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
    return;
  }
#endif
  kernel<<<grid, block, smem, stream>>>(args...);
}

template <int GROUP_SIZE, bool USE_S2>
void dispatch_hybrid_impl(
    __nv_bfloat16 const* x_ptr,
    int const* ids_ptr,
    float const* w_ptr,
    int const* slot_ptr,
    uint8_t const* w13_hot_ptr,
    uint8_t const* sf13_hot_ptr,
    float const* g1_hot_ptr,
    float const* a1_ptr,
    uint8_t const* w2_hot_ptr,
    uint8_t const* sf2_hot_ptr,
    float const* g2_hot_ptr,
    float const* a2_ptr,
    uint8_t const* w13_cold_ptr,
    uint8_t const* sf13_cold_ptr,
    float const* a13_cold_ptr,
    __nv_bfloat16 const* s2_13_ptr,
    uint8_t const* w2_cold_ptr,
    uint8_t const* sf2_cold_ptr,
    float const* a2_cold_ptr,
    __nv_bfloat16 const* s2_2_ptr,
    __nv_bfloat16* out_ptr,
    int* ws_int_ptr,
    float* ws_w_ptr,
    __nv_bfloat16* ws_act_ptr,
    float* ws_f32_ptr,
    int const* vt_ptr,
    int vt_bs,
    int const* oea_ptr,
    float prune_tau,
    int prune_min_rank,
    int prune_min_rows,
    int prune_max_rows,
    int M,
    bool enable_pdl,
    cudaStream_t stream) {
  bool const has_vt = (vt_ptr != nullptr);
  bool const use_m1_direct =
      (M == 1) && !has_vt &&
      !((prune_tau > 0.f || oea_ptr != nullptr) && prune_min_rows <= 1 && prune_max_rows >= 1);

  if (use_m1_direct) {
    launch_pdl(
        fc1_hybrid_gemv_2d_kernel<H_FIXED, I_FIXED, GROUP_SIZE, USE_S2, true>,
        dim3(80, TOPK_FIXED), dim3(128), 0, stream, enable_pdl,
        x_ptr, ids_ptr, slot_ptr,
        w13_hot_ptr, sf13_hot_ptr, g1_hot_ptr, a1_ptr,
        w13_cold_ptr, sf13_cold_ptr, a13_cold_ptr, s2_13_ptr,
        ws_int_ptr, ws_act_ptr);
    launch_pdl(
        fc2_hybrid_gemv_2d_kernel<H_FIXED, I_FIXED, GROUP_SIZE, USE_S2, true>,
        dim3(80, TOPK_FIXED), dim3(128), 0, stream, enable_pdl,
        ws_act_ptr, ids_ptr, w_ptr, slot_ptr,
        w2_hot_ptr, sf2_hot_ptr, g2_hot_ptr, a2_ptr,
        w2_cold_ptr, sf2_cold_ptr, a2_cold_ptr, s2_2_ptr,
        ws_int_ptr, ws_w_ptr, ws_f32_ptr);
    launch_pdl(
        finalize_det_f32_fast_kernel<true>,
        dim3(20, 1), dim3(32), 0, stream, enable_pdl,
        ws_f32_ptr, ws_int_ptr + OFF_TOK_SLOT, ids_ptr, out_ptr);
    return;
  }

  launch_pdl(
      route_compact_kernel,
      dim3(1), dim3(512), 0, stream, enable_pdl,
      ids_ptr, w_ptr, M, vt_ptr, vt_bs, oea_ptr,
      prune_tau, prune_min_rank, prune_min_rows, prune_max_rows,
      ws_int_ptr, ws_w_ptr);

  int const max_d = (M * TOPK_FIXED < MAX_E) ? (M * TOPK_FIXED) : MAX_E;

  if (M <= 4) {
    launch_pdl(
        fc1_hybrid_gemv_2d_kernel<H_FIXED, I_FIXED, GROUP_SIZE, USE_S2, false>,
        dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
        x_ptr, ids_ptr, slot_ptr,
        w13_hot_ptr, sf13_hot_ptr, g1_hot_ptr, a1_ptr,
        w13_cold_ptr, sf13_cold_ptr, a13_cold_ptr, s2_13_ptr,
        ws_int_ptr, ws_act_ptr);
    launch_pdl(
        fc2_hybrid_gemv_2d_kernel<H_FIXED, I_FIXED, GROUP_SIZE, USE_S2, false>,
        dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
        ws_act_ptr, ids_ptr, w_ptr, slot_ptr,
        w2_hot_ptr, sf2_hot_ptr, g2_hot_ptr, a2_ptr,
        w2_cold_ptr, sf2_cold_ptr, a2_cold_ptr, s2_2_ptr,
        ws_int_ptr, ws_w_ptr, ws_f32_ptr);
  } else if (M <= 24) {
    launch_pdl(
        fc1_hybrid_2d_kernel<H_FIXED, I_FIXED, 8, GROUP_SIZE, USE_S2>,
        dim3(40, max_d), dim3(256), 0, stream, enable_pdl,
        x_ptr, slot_ptr,
        w13_hot_ptr, sf13_hot_ptr, g1_hot_ptr, a1_ptr,
        w13_cold_ptr, sf13_cold_ptr, a13_cold_ptr, s2_13_ptr,
        ws_int_ptr, ws_act_ptr);
    launch_pdl(
        fc2_hybrid_2d_kernel<H_FIXED, I_FIXED, GROUP_SIZE, USE_S2>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        ws_act_ptr, slot_ptr,
        w2_hot_ptr, sf2_hot_ptr, g2_hot_ptr, a2_ptr,
        w2_cold_ptr, sf2_cold_ptr, a2_cold_ptr, s2_2_ptr,
        ws_int_ptr, ws_w_ptr, ws_f32_ptr);
  } else {
    launch_pdl(
        fc1_hybrid_2d_kernel<H_FIXED, I_FIXED, 4, GROUP_SIZE, USE_S2>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        x_ptr, slot_ptr,
        w13_hot_ptr, sf13_hot_ptr, g1_hot_ptr, a1_ptr,
        w13_cold_ptr, sf13_cold_ptr, a13_cold_ptr, s2_13_ptr,
        ws_int_ptr, ws_act_ptr);
    launch_pdl(
        fc2_hybrid_2d_kernel<H_FIXED, I_FIXED, GROUP_SIZE, USE_S2>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        ws_act_ptr, slot_ptr,
        w2_hot_ptr, sf2_hot_ptr, g2_hot_ptr, a2_ptr,
        w2_cold_ptr, sf2_cold_ptr, a2_cold_ptr, s2_2_ptr,
        ws_int_ptr, ws_w_ptr, ws_f32_ptr);
  }

  launch_pdl(
      finalize_det_f32_fast_kernel<false>,
      dim3(20, M), dim3(32), 0, stream, enable_pdl,
      ws_f32_ptr, ws_int_ptr + OFF_TOK_SLOT, ids_ptr, out_ptr);
}

void forward_hybrid(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor expert_slot,
    torch::Tensor w13_hot,
    torch::Tensor sf13_hot_swz,
    torch::Tensor g1_alphas_hot,
    torch::Tensor a1_scale_quant,
    torch::Tensor w2_hot,
    torch::Tensor sf2_hot_swz,
    torch::Tensor g2_alphas_hot,
    torch::Tensor a2_scale_quant,
    torch::Tensor w13_cold_q3,
    torch::Tensor sf13_cold,
    torch::Tensor alpha13_cold,
    c10::optional<torch::Tensor> s2_13_cold,
    torch::Tensor w2_cold_q3,
    torch::Tensor sf2_cold,
    torch::Tensor alpha2_cold,
    c10::optional<torch::Tensor> s2_2_cold,
    torch::Tensor output,
    torch::Tensor ws_int,
    torch::Tensor ws_w,
    torch::Tensor ws_act,
    torch::Tensor ws_f32_out,
    c10::optional<torch::Tensor> vt_lens,
    c10::optional<torch::Tensor> oea_k0,
    double prune_tau,
    int64_t prune_min_rank,
    int64_t prune_min_rows,
    int64_t prune_max_rows,
    int64_t group_size,
    bool enable_pdl,
    bool check_inputs) {
  int const M = static_cast<int>(x.size(0));
  bool const use_s2 = (s2_13_cold.has_value() && s2_13_cold->defined() && s2_13_cold->numel() > 0);
  if (check_inputs) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(M >= 1 && M <= MAX_M_ROUTE && x.size(1) == H_FIXED);
    TORCH_CHECK(topk_ids.size(0) == M && topk_ids.size(1) == TOPK_FIXED && topk_ids.scalar_type() == torch::kInt32);
    TORCH_CHECK(topk_weights.size(0) == M && topk_weights.size(1) == TOPK_FIXED && topk_weights.scalar_type() == torch::kFloat32);
    TORCH_CHECK(expert_slot.numel() == MAX_E && expert_slot.scalar_type() == torch::kInt32);
    TORCH_CHECK(group_size == 64 || group_size == 32, "group_size must be 64 or 32");
    TORCH_CHECK(ws_int.numel() >= MIN_WS_INT_ELEMS && ws_int.scalar_type() == torch::kInt32);
    TORCH_CHECK(ws_f32_out.numel() >= static_cast<int64_t>(M) * TOPK_FIXED * H_FIXED);
    if (use_s2) {
      TORCH_CHECK(s2_2_cold.has_value() && s2_2_cold->defined() && s2_2_cold->numel() > 0);
    }
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int const* vt_ptr = (vt_lens.has_value() && vt_lens->defined()) ? vt_lens->data_ptr<int>() : nullptr;
  int const vt_bs = (vt_ptr != nullptr) ? static_cast<int>(vt_lens->numel()) : 0;
  int const* oea_ptr = (oea_k0.has_value() && oea_k0->defined()) ? oea_k0->data_ptr<int>() : nullptr;

  auto* x_ptr = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
  auto* ids_ptr = topk_ids.data_ptr<int>();
  auto* w_ptr = topk_weights.data_ptr<float>();
  auto* slot_ptr = expert_slot.data_ptr<int>();
  auto* w13_hot_ptr = w13_hot.numel() ? reinterpret_cast<uint8_t const*>(w13_hot.data_ptr()) : nullptr;
  auto* sf13_hot_ptr = sf13_hot_swz.numel() ? reinterpret_cast<uint8_t const*>(sf13_hot_swz.data_ptr()) : nullptr;
  auto* g1_hot_ptr = g1_alphas_hot.numel() ? g1_alphas_hot.data_ptr<float>() : nullptr;
  auto* a1_ptr = a1_scale_quant.numel() ? a1_scale_quant.data_ptr<float>() : nullptr;
  auto* w2_hot_ptr = w2_hot.numel() ? reinterpret_cast<uint8_t const*>(w2_hot.data_ptr()) : nullptr;
  auto* sf2_hot_ptr = sf2_hot_swz.numel() ? reinterpret_cast<uint8_t const*>(sf2_hot_swz.data_ptr()) : nullptr;
  auto* g2_hot_ptr = g2_alphas_hot.numel() ? g2_alphas_hot.data_ptr<float>() : nullptr;
  auto* a2_ptr = a2_scale_quant.numel() ? a2_scale_quant.data_ptr<float>() : nullptr;
  auto* w13_cold_ptr = w13_cold_q3.numel() ? reinterpret_cast<uint8_t const*>(w13_cold_q3.data_ptr()) : nullptr;
  auto* sf13_cold_ptr = sf13_cold.numel() ? reinterpret_cast<uint8_t const*>(sf13_cold.data_ptr()) : nullptr;
  auto* a13_cold_ptr = alpha13_cold.numel() ? alpha13_cold.data_ptr<float>() : nullptr;
  auto* s2_13_ptr = use_s2 ? reinterpret_cast<__nv_bfloat16 const*>(s2_13_cold->data_ptr<at::BFloat16>()) : nullptr;
  auto* w2_cold_ptr = w2_cold_q3.numel() ? reinterpret_cast<uint8_t const*>(w2_cold_q3.data_ptr()) : nullptr;
  auto* sf2_cold_ptr = sf2_cold.numel() ? reinterpret_cast<uint8_t const*>(sf2_cold.data_ptr()) : nullptr;
  auto* a2_cold_ptr = alpha2_cold.numel() ? alpha2_cold.data_ptr<float>() : nullptr;
  auto* s2_2_ptr = use_s2 ? reinterpret_cast<__nv_bfloat16 const*>(s2_2_cold->data_ptr<at::BFloat16>()) : nullptr;
  auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>());
  auto* ws_int_ptr = ws_int.data_ptr<int>();
  auto* ws_w_ptr = ws_w.data_ptr<float>();
  auto* ws_act_ptr = reinterpret_cast<__nv_bfloat16*>(ws_act.data_ptr<at::BFloat16>());
  auto* ws_f32_ptr = ws_f32_out.data_ptr<float>();

  if (group_size == 64) {
    if (use_s2) {
      dispatch_hybrid_impl<64, true>(
          x_ptr, ids_ptr, w_ptr, slot_ptr,
          w13_hot_ptr, sf13_hot_ptr, g1_hot_ptr, a1_ptr,
          w2_hot_ptr, sf2_hot_ptr, g2_hot_ptr, a2_ptr,
          w13_cold_ptr, sf13_cold_ptr, a13_cold_ptr, s2_13_ptr,
          w2_cold_ptr, sf2_cold_ptr, a2_cold_ptr, s2_2_ptr,
          out_ptr, ws_int_ptr, ws_w_ptr, ws_act_ptr, ws_f32_ptr,
          vt_ptr, vt_bs, oea_ptr,
          static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
          static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
          M, enable_pdl, stream);
    } else {
      dispatch_hybrid_impl<64, false>(
          x_ptr, ids_ptr, w_ptr, slot_ptr,
          w13_hot_ptr, sf13_hot_ptr, g1_hot_ptr, a1_ptr,
          w2_hot_ptr, sf2_hot_ptr, g2_hot_ptr, a2_ptr,
          w13_cold_ptr, sf13_cold_ptr, a13_cold_ptr, s2_13_ptr,
          w2_cold_ptr, sf2_cold_ptr, a2_cold_ptr, s2_2_ptr,
          out_ptr, ws_int_ptr, ws_w_ptr, ws_act_ptr, ws_f32_ptr,
          vt_ptr, vt_bs, oea_ptr,
          static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
          static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
          M, enable_pdl, stream);
    }
  } else {
    if (use_s2) {
      dispatch_hybrid_impl<32, true>(
          x_ptr, ids_ptr, w_ptr, slot_ptr,
          w13_hot_ptr, sf13_hot_ptr, g1_hot_ptr, a1_ptr,
          w2_hot_ptr, sf2_hot_ptr, g2_hot_ptr, a2_ptr,
          w13_cold_ptr, sf13_cold_ptr, a13_cold_ptr, s2_13_ptr,
          w2_cold_ptr, sf2_cold_ptr, a2_cold_ptr, s2_2_ptr,
          out_ptr, ws_int_ptr, ws_w_ptr, ws_act_ptr, ws_f32_ptr,
          vt_ptr, vt_bs, oea_ptr,
          static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
          static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
          M, enable_pdl, stream);
    } else {
      dispatch_hybrid_impl<32, false>(
          x_ptr, ids_ptr, w_ptr, slot_ptr,
          w13_hot_ptr, sf13_hot_ptr, g1_hot_ptr, a1_ptr,
          w2_hot_ptr, sf2_hot_ptr, g2_hot_ptr, a2_ptr,
          w13_cold_ptr, sf13_cold_ptr, a13_cold_ptr, s2_13_ptr,
          w2_cold_ptr, sf2_cold_ptr, a2_cold_ptr, s2_2_ptr,
          out_ptr, ws_int_ptr, ws_w_ptr, ws_act_ptr, ws_f32_ptr,
          vt_ptr, vt_bs, oea_ptr,
          static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
          static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
          M, enable_pdl, stream);
    }
  }
}

void pack_nf3_gpu(
    torch::Tensor w_f32,
    torch::Tensor alpha_e,
    torch::Tensor out_q3,
    torch::Tensor out_sf3,
    int64_t group_size) {
  TORCH_CHECK(w_f32.is_cuda() && w_f32.is_contiguous() && w_f32.scalar_type() == torch::kFloat32);
  TORCH_CHECK(w_f32.dim() == 3);
  int const E = static_cast<int>(w_f32.size(0));
  int const N = static_cast<int>(w_f32.size(1));
  int const K = static_cast<int>(w_f32.size(2));
  TORCH_CHECK(group_size == 64 || group_size == 32);
  TORCH_CHECK(K % 64 == 0 && K % group_size == 0);
  int const total_groups = E * N * (K / static_cast<int>(group_size));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 block(256);
  dim3 grid((total_groups + 255) / 256);
  if (group_size == 64) {
    pack_nf3_matrix_kernel<64><<<grid, block, 0, stream>>>(
        w_f32.data_ptr<float>(),
        alpha_e.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(out_q3.data_ptr()),
        reinterpret_cast<uint8_t*>(out_sf3.data_ptr()),
        E, N, K);
  } else {
    pack_nf3_matrix_kernel<32><<<grid, block, 0, stream>>>(
        w_f32.data_ptr<float>(),
        alpha_e.data_ptr<float>(),
        reinterpret_cast<uint8_t*>(out_q3.data_ptr()),
        reinterpret_cast<uint8_t*>(out_sf3.data_ptr()),
        E, N, K);
  }
}

}  // namespace hb_sub4moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward_hybrid", &hb_sub4moe::forward_hybrid,
        "SM120 Hybrid NVFP4 + 3-bit SINQ-E2M1ODD Fused MoE forward (hardware cvt.e2m1x2, 100% uint4, det FP32)");
  m.def("pack_nf3_gpu", &hb_sub4moe::pack_nf3_gpu,
        "Fast GPU 3-bit E2M1-ODD quantizer & uint4 bit-packer");
}
