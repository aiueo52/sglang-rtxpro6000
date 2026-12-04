// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 aiueo52 and contributors

// SM120 Low-M NVFP4 W4A16 Fused MoE Kernels for Qwen3.8-Flash-Next (E=512, H=2560, I=640)
// Zero-copy in-place reader for ModelOpt NVFP4 weights + CUTLASS 128x4 swizzled E4M3 scales.
// Exact bit-identical VT + P2 + OEA + Q14 batch-consensus routing prologue.
//
// Round 3 (V4) upgrades based on Round 2 isolated profiling:
//   - Kernel 0 V4: Fully parallelized OEA/P2 over M*10 threads (10x less serial rank work) +
//                  merged route-count pass + 3-bucket LPT ordering + 0 output zeroing
//   - V4 (FC1 + FC2): Coalesced LDG.128 (256B FC1 / 64B FC2 bursts, 100% scale sector util,
//                     80 tiles/expert) upgraded with CHUNK_T in {1, 2, 4, 8, 16} (0 weight re-reads
//                     for ALL c_d <= 16!), SMEM s_tok/s_ws, peeled MLP=2 loop, and STREAM_W (__ldcs)
//   - V4-Hybrid (variant 45): FC1 V3-TC (SM120 BF16 mma.m16n8k16 WARPS_K=8) + FC2 V4

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cstdio>

namespace hb_fp4moe {

// ============================================================================
// PTX Helpers (Blackwell sm_120a)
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

template <bool STREAM_W>
__device__ __forceinline__ uint4 load_w_u4(uint4 const* ptr) {
  if constexpr (STREAM_W) {
    return __ldcs(ptr);
  } else {
    return __ldg(ptr);
  }
}

__device__ __forceinline__ void unpack_e2m1x8_to_bf16x2(
    uint32_t word,
    __nv_bfloat162& r0,
    __nv_bfloat162& r1,
    __nv_bfloat162& r2,
    __nv_bfloat162& r3) {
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
      : "r"(word));
  r0 = *reinterpret_cast<__nv_bfloat162*>(&o0);
  r1 = *reinterpret_cast<__nv_bfloat162*>(&o1);
  r2 = *reinterpret_cast<__nv_bfloat162*>(&o2);
  r3 = *reinterpret_cast<__nv_bfloat162*>(&o3);
#else
  r0 = r1 = r2 = r3 = __float2bfloat162_rn(0.0f);
#endif
}

__device__ __forceinline__ uint32_t unpack_e2m1x2_at_byte(uint32_t word, int shift_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint32_t const shifted = word >> shift_bits;
  uint32_t out;
  asm(
      "{\n"
      "  .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %1;\n"
      "  cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
      "}\n"
      : "=r"(out)
      : "r"(shifted));
  return out;
#else
  (void)word;
  (void)shift_bits;
  return 0u;
#endif
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t raw2) {
  __nv_fp8x2_e4m3 v;
  v.__x = raw2;
  return static_cast<float2>(v);
}

__device__ __forceinline__ void e4m3x2_to_bf16x2_bcast(
    uint16_t raw2, __nv_bfloat162& s0_bcast, __nv_bfloat162& s1_bcast) {
  float2 const f = e4m3x2_to_f32x2(raw2);
  __nv_bfloat162 const bf = __float22bfloat162_rn(f);
  s0_bcast = __low2bfloat162(bf);
  s1_bcast = __high2bfloat162(bf);
}

__device__ __forceinline__ uint32_t bf16x2_mul_u32(uint32_t a_bits, __nv_bfloat162 scale2) {
  __nv_bfloat162 const a = *reinterpret_cast<__nv_bfloat162*>(&a_bits);
  __nv_bfloat162 const r = __hmul2(a, scale2);
  return *reinterpret_cast<uint32_t const*>(&r);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void red_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t bits = *reinterpret_cast<uint32_t*>(&val);
  asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(addr), "r"(bits) : "memory");
#else
  atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ float dot8_f32_bf16u4(
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    uint4 xv) {
  float2 x01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.x));
  float2 x23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.y));
  float2 x45 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.z));
  float2 x67 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.w));
  float s = w0 * x01.x;
  s = fmaf(w1, x01.y, s);
  s = fmaf(w2, x23.x, s);
  s = fmaf(w3, x23.y, s);
  s = fmaf(w4, x45.x, s);
  s = fmaf(w5, x45.y, s);
  s = fmaf(w6, x67.x, s);
  s = fmaf(w7, x67.y, s);
  return s;
}

__device__ __forceinline__ float dot8_bf16x2_u4(
    __nv_bfloat162 w0, __nv_bfloat162 w1, __nv_bfloat162 w2, __nv_bfloat162 w3,
    uint4 xv) {
  __nv_bfloat162 x0 = *reinterpret_cast<__nv_bfloat162*>(&xv.x);
  __nv_bfloat162 x1 = *reinterpret_cast<__nv_bfloat162*>(&xv.y);
  __nv_bfloat162 x2 = *reinterpret_cast<__nv_bfloat162*>(&xv.z);
  __nv_bfloat162 x3 = *reinterpret_cast<__nv_bfloat162*>(&xv.w);
  __nv_bfloat162 acc = __hmul2(w0, x0);
  acc = __hfma2(w1, x1, acc);
  acc = __hfma2(w2, x2, acc);
  acc = __hfma2(w3, x3, acc);
  float2 f = __bfloat1622float2(acc);
  return f.x + f.y;
}

// ============================================================================
// VT Helpers (exact match with cutlass_fused_moe_kernels.cuh)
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

template <int H, bool USE_FP32_OUT>
__device__ __forceinline__ void zero_final_output_subset(
    void* __restrict__ final_output, int num_tokens, int cta_id, int total_ctas) {
  int const z_ctas = total_ctas < 16 ? total_ctas : 16;
  if (cta_id < z_ctas) {
    size_t const out_bytes =
        static_cast<size_t>(num_tokens) * H * (USE_FP32_OUT ? sizeof(float) : sizeof(__nv_bfloat16));
    int const num_vec4 = static_cast<int>(out_bytes >> 4);
    uint4* out_v4 = reinterpret_cast<uint4*>(final_output);
    uint4 const zero4 = make_uint4(0u, 0u, 0u, 0u);
    int const stride = z_ctas * static_cast<int>(blockDim.x);
    for (int i = cta_id * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
         i < num_vec4; i += stride) {
      out_v4[i] = zero4;
    }
  }
}

// ============================================================================
// Kernel 0 V4: Fully Parallelized Route + VT + P2 + OEA/Q14-Consensus + 3-Bucket LPT
// Parallelizes OEA/P2 rank across M*10 threads (10x less serial work than V3!)
// and merges expert route counting directly into the pruning pass (1 fewer barrier!).
// ============================================================================

constexpr int MAX_E = 512;
constexpr int MAX_M_ROUTE = 64;
constexpr int TOPK_FIXED = 10;

template <bool WRITEBACK_PRUNE>
__global__ void __launch_bounds__(512, 1) route_pack_vtoea_v4_kernel(
    int* __restrict__ topk_ids,          // [M, 10]
    float* __restrict__ topk_weights,    // [M, 10]
    int num_tokens,
    int const* __restrict__ vt_lens,     // nullptr or [vt_batch_size]
    int vt_batch_size,
    int const* __restrict__ oea_k0,      // nullptr or int32[2]
    float prune_tau,
    int prune_min_rank,
    int prune_min_rows,
    int prune_max_rows,
    int* __restrict__ num_active_out,        // [16]
    int* __restrict__ active_experts_out,    // [MAX_E]
    int* __restrict__ expert_row_start_out,  // [MAX_E]
    int* __restrict__ expert_row_count_out,  // [MAX_E]
    int* __restrict__ packed_tok_id_out,     // [M * 10]
    float* __restrict__ packed_tok_w_out) {  // [M * 10]
  int const tid = threadIdx.x;  // 0..511

  __shared__ int s_ids[MAX_M_ROUTE * TOPK_FIXED];
  __shared__ float s_w[MAX_M_ROUTE * TOPK_FIXED];
  __shared__ uint32_t s_u_offsets[MAX_E];
  __shared__ int s_cnt[MAX_E];
  __shared__ uint32_t s_warp_bkt[16];
  __shared__ int s_warp_rows[16];
  __shared__ int s_write_cursor[MAX_E];

  pdl_wait();

  int const active_rows = moe_vt_active_rows(num_tokens, vt_lens, vt_batch_size);
  int const total_routes = num_tokens * TOPK_FIXED;
  bool const do_prune =
      (prune_tau > 0.f && active_rows >= prune_min_rows && active_rows <= prune_max_rows);

  // 1. Load routes into SMEM & mask inactive VT tail rows.
  for (int idx = tid; idx < total_routes; idx += 512) {
    int const row = idx / TOPK_FIXED;
    bool const active_row = moe_vt_is_active_row(row, num_tokens, vt_lens, vt_batch_size);
    int e = active_row ? topk_ids[idx] : -1;
    float w = active_row ? topk_weights[idx] : 0.f;
    if (e < 0 || e >= MAX_E) {
      e = -1;
    }
    s_ids[idx] = e;
    s_w[idx] = w;
    if constexpr (WRITEBACK_PRUNE) {
      if (vt_lens != nullptr && !active_row) {
        topk_ids[idx] = -1;
        topk_weights[idx] = 0.f;
      }
    }
  }
  s_u_offsets[tid] = 0u;
  s_cnt[tid] = 0;
  __syncthreads();

  // 2. Parallelized P2 / OEA / Q14 batch consensus pruning + merged expert route counting!
  // Note: s_w[] is NEVER mutated during pass 2 so parallel rank reads in P2 are 100% race-free.
  if (do_prune) {
    int const word0 = oea_k0 ? oea_k0[0] : 0;
    int const word1 = oea_k0 ? oea_k0[1] : 0;
    int const k0 = word0 & 0xFFFF;
    int const theta_q14 = (word0 >> 16) & 0xFFFF;
    int const oea_min_rows = word1 & 0xFFFF;
    int const cons_min_cnt = ((word1 >> 16) & 0xFFFF) > 0 ? ((word1 >> 16) & 0xFFFF) : 2;
    bool const oea_applied = (k0 > 0 && k0 < TOPK_FIXED && active_rows >= oea_min_rows);

    // Pass 1: parallelize over ALL M*10 routes (10x parallel vs V3!)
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

    // Pass 2: parallelize over ALL M*10 routes + count kept routes directly into s_cnt[]!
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
            if (rank >= prune_min_rank) {
              kept = false;
            }
          }
        }
        if (kept) {
          atomicAdd(&s_cnt[key], 1);
        } else {
          s_ids[idx] = -1;
          if constexpr (WRITEBACK_PRUNE) {
            topk_ids[idx] = -1;
            topk_weights[idx] = 0.f;
          }
        }
      }
    }
  } else {
    // No pruning: count kept routes directly
    for (int idx = tid; idx < total_routes; idx += 512) {
      int const e = s_ids[idx];
      if (e >= 0) {
        atomicAdd(&s_cnt[e], 1);
      }
    }
  }
  __syncthreads();

  // 3. Packed 3-bucket LPT + row_count exclusive prefix sum over 512 experts.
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
    if (lane >= off) {
      bkt_scan += b;
      row_scan += r;
    }
  }
  if (lane == 31) {
    s_warp_bkt[warp] = bkt_scan;
    s_warp_rows[warp] = row_scan;
  }
  __syncthreads();

  if (warp == 0) {
    uint32_t wb = (lane < 16) ? s_warp_bkt[lane] : 0u;
    int wr = (lane < 16) ? s_warp_rows[lane] : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      uint32_t b = __shfl_up_sync(0xffffffffu, wb, off);
      int r = __shfl_up_sync(0xffffffffu, wr, off);
      if (lane >= off) {
        wb += b;
        wr += r;
      }
    }
    if (lane < 16) {
      s_warp_bkt[lane] = wb;
      s_warp_rows[lane] = wr;
    }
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
    if (my_cnt >= 9) {
      d_idx = static_cast<int>((bkt_excl >> 20) & 0x3FFu);
    } else if (my_cnt >= 3) {
      d_idx = total_b0 + static_cast<int>((bkt_excl >> 10) & 0x3FFu);
    } else {
      d_idx = total_b0 + total_b1 + static_cast<int>(bkt_excl & 0x3FFu);
    }
    active_experts_out[d_idx] = tid;
    expert_row_start_out[d_idx] = row_excl;
    expert_row_count_out[d_idx] = my_cnt;
  }
  if (tid == 511) {
    num_active_out[0] = total_b0 + total_b1 + total_b2;
  }
  __syncthreads();

  // 4. Scatter packed (tok_id, weight) lists per active expert.
  for (int idx = tid; idx < total_routes; idx += 512) {
    int const e = s_ids[idx];
    if (e >= 0) {
      int const slot = atomicAdd(&s_write_cursor[e], 1);
      packed_tok_id_out[slot] = idx / TOPK_FIXED;
      packed_tok_w_out[slot] = s_w[idx];
    }
  }

  pdl_trigger();
}

// ============================================================================
// V4 Coalesced LDG.128 FC1 & FC2 Kernels (CHUNK_T up to 16 -> 0 weight re-reads!)
// ============================================================================

template <bool USE_BF16_DOT, int CHUNK_T>
__device__ __forceinline__ void accumulate_block16_up_gate_smem(
    uint2 qw_u, uint2 qw_g, float s_u, float s_g,
    __nv_bfloat16 const* __restrict__ x, int H,
    int const* s_tok, int x_v4_off, int c_cur,
    float (&acc_up)[CHUNK_T], float (&acc_gate)[CHUNK_T]) {
  __nv_bfloat162 wu0, wu1, wu2, wu3, wg0, wg1, wg2, wg3;
  if constexpr (USE_BF16_DOT) {
    unpack_e2m1x8_to_bf16x2(qw_u.x, wu0, wu1, wu2, wu3);
    unpack_e2m1x8_to_bf16x2(qw_g.x, wg0, wg1, wg2, wg3);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(s_tok[t]) * H) + x_v4_off);
        acc_up[t] = fmaf(dot8_bf16x2_u4(wu0, wu1, wu2, wu3, xv), s_u, acc_up[t]);
        acc_gate[t] = fmaf(dot8_bf16x2_u4(wg0, wg1, wg2, wg3, xv), s_g, acc_gate[t]);
      }
    }
    unpack_e2m1x8_to_bf16x2(qw_u.y, wu0, wu1, wu2, wu3);
    unpack_e2m1x8_to_bf16x2(qw_g.y, wg0, wg1, wg2, wg3);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(s_tok[t]) * H) + x_v4_off + 1);
        acc_up[t] = fmaf(dot8_bf16x2_u4(wu0, wu1, wu2, wu3, xv), s_u, acc_up[t]);
        acc_gate[t] = fmaf(dot8_bf16x2_u4(wg0, wg1, wg2, wg3, xv), s_g, acc_gate[t]);
      }
    }
  } else {
    unpack_e2m1x8_to_bf16x2(qw_u.x, wu0, wu1, wu2, wu3);
    unpack_e2m1x8_to_bf16x2(qw_g.x, wg0, wg1, wg2, wg3);
    float2 fu0 = __bfloat1622float2(wu0);
    float2 fu1 = __bfloat1622float2(wu1);
    float2 fu2 = __bfloat1622float2(wu2);
    float2 fu3 = __bfloat1622float2(wu3);
    float2 fg0 = __bfloat1622float2(wg0);
    float2 fg1 = __bfloat1622float2(wg1);
    float2 fg2 = __bfloat1622float2(wg2);
    float2 fg3 = __bfloat1622float2(wg3);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(s_tok[t]) * H) + x_v4_off);
        acc_up[t] = fmaf(dot8_f32_bf16u4(fu0.x, fu0.y, fu1.x, fu1.y, fu2.x, fu2.y, fu3.x, fu3.y, xv), s_u, acc_up[t]);
        acc_gate[t] = fmaf(dot8_f32_bf16u4(fg0.x, fg0.y, fg1.x, fg1.y, fg2.x, fg2.y, fg3.x, fg3.y, xv), s_g, acc_gate[t]);
      }
    }
    unpack_e2m1x8_to_bf16x2(qw_u.y, wu0, wu1, wu2, wu3);
    unpack_e2m1x8_to_bf16x2(qw_g.y, wg0, wg1, wg2, wg3);
    fu0 = __bfloat1622float2(wu0);
    fu1 = __bfloat1622float2(wu1);
    fu2 = __bfloat1622float2(wu2);
    fu3 = __bfloat1622float2(wu3);
    fg0 = __bfloat1622float2(wg0);
    fg1 = __bfloat1622float2(wg1);
    fg2 = __bfloat1622float2(wg2);
    fg3 = __bfloat1622float2(wg3);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 xv = __ldg(reinterpret_cast<uint4 const*>(x + static_cast<size_t>(s_tok[t]) * H) + x_v4_off + 1);
        acc_up[t] = fmaf(dot8_f32_bf16u4(fu0.x, fu0.y, fu1.x, fu1.y, fu2.x, fu2.y, fu3.x, fu3.y, xv), s_u, acc_up[t]);
        acc_gate[t] = fmaf(dot8_f32_bf16u4(fg0.x, fg0.y, fg1.x, fg1.y, fg2.x, fg2.y, fg3.x, fg3.y, xv), s_g, acc_gate[t]);
      }
    }
  }
}

template <bool USE_BF16_DOT, int CHUNK_T>
__device__ __forceinline__ void accumulate_block16_single(
    uint2 qw, float sf,
    __nv_bfloat16 const* act_base, int I, int a_v4_off, int c_cur,
    float (&acc)[CHUNK_T]) {
  __nv_bfloat162 w0, w1, w2, w3;
  if constexpr (USE_BF16_DOT) {
    unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off);
        acc[t] = fmaf(dot8_bf16x2_u4(w0, w1, w2, w3, av), sf, acc[t]);
      }
    }
    unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 1);
        acc[t] = fmaf(dot8_bf16x2_u4(w0, w1, w2, w3, av), sf, acc[t]);
      }
    }
  } else {
    unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
    float2 f0 = __bfloat1622float2(w0);
    float2 f1 = __bfloat1622float2(w1);
    float2 f2 = __bfloat1622float2(w2);
    float2 f3 = __bfloat1622float2(w3);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off);
        acc[t] = fmaf(dot8_f32_bf16u4(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y, av), sf, acc[t]);
      }
    }
    unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
    f0 = __bfloat1622float2(w0);
    f1 = __bfloat1622float2(w1);
    f2 = __bfloat1622float2(w2);
    f3 = __bfloat1622float2(w3);
#pragma unroll
    for (int t = 0; t < CHUNK_T; ++t) {
      if (t < c_cur) {
        uint4 av = __ldg(reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 1);
        acc[t] = fmaf(dot8_f32_bf16u4(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y, av), sf, acc[t]);
      }
    }
  }
}

template <int H, int I, bool USE_BF16_DOT, bool STREAM_W, int CHUNK_T>
__device__ __forceinline__ void fc1_v4_run_chunk(
    __nv_bfloat16 const* __restrict__ x,
    uint4 const* __restrict__ q_up_v4,
    uint8_t const* __restrict__ sf_up_base,
    int const* s_tok,
    int c_cur,
    float g_scale,
    int row,
    int sub_lane,
    __nv_bfloat16* __restrict__ act_out,
    int slot_base) {
  constexpr int K_ITERS = (H / 32) / 16;          // 5
  constexpr int W_HALF_U4 = (I * (H / 2)) / 16;   // 51200
  constexpr size_t SF_HALF_B = static_cast<size_t>(I) * (H / 16);

  float acc_up[CHUNK_T];
  float acc_gate[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    acc_up[t] = 0.f;
    acc_gate[t] = 0.f;
  }

  int const b0 = sub_lane;
  uint4 qu_cur = load_w_u4<STREAM_W>(q_up_v4 + b0);
  uint4 qg_cur = load_w_u4<STREAM_W>(q_up_v4 + W_HALF_U4 + b0);
  int const sf_off0 = ((b0 >> 1) << 9) + ((b0 & 1) << 1);
  uint16_t sfu_cur = __ldg(reinterpret_cast<uint16_t const*>(sf_up_base + sf_off0));
  uint16_t sfg_cur = __ldg(reinterpret_cast<uint16_t const*>(sf_up_base + SF_HALF_B + sf_off0));

#pragma unroll 1
  for (int it = 0; it < K_ITERS - 1; ++it) {
    int const bn = (it + 1) * 16 + sub_lane;
    uint4 const qu_nxt = load_w_u4<STREAM_W>(q_up_v4 + bn);
    uint4 const qg_nxt = load_w_u4<STREAM_W>(q_up_v4 + W_HALF_U4 + bn);
    int const sfn = ((bn >> 1) << 9) + ((bn & 1) << 1);
    uint16_t const sfu_nxt = __ldg(reinterpret_cast<uint16_t const*>(sf_up_base + sfn));
    uint16_t const sfg_nxt = __ldg(reinterpret_cast<uint16_t const*>(sf_up_base + SF_HALF_B + sfn));

    int const b = it * 16 + sub_lane;
    float2 const su = e4m3x2_to_f32x2(sfu_cur);
    float2 const sg = e4m3x2_to_f32x2(sfg_cur);
    accumulate_block16_up_gate_smem<USE_BF16_DOT, CHUNK_T>(
        make_uint2(qu_cur.x, qu_cur.y), make_uint2(qg_cur.x, qg_cur.y),
        su.x, sg.x, x, H, s_tok, b * 4, c_cur, acc_up, acc_gate);
    accumulate_block16_up_gate_smem<USE_BF16_DOT, CHUNK_T>(
        make_uint2(qu_cur.z, qu_cur.w), make_uint2(qg_cur.z, qg_cur.w),
        su.y, sg.y, x, H, s_tok, b * 4 + 2, c_cur, acc_up, acc_gate);

    qu_cur = qu_nxt;
    qg_cur = qg_nxt;
    sfu_cur = sfu_nxt;
    sfg_cur = sfg_nxt;
  }

  // Peeled last iteration (it = K_ITERS - 1)
  {
    int const b = (K_ITERS - 1) * 16 + sub_lane;
    float2 const su = e4m3x2_to_f32x2(sfu_cur);
    float2 const sg = e4m3x2_to_f32x2(sfg_cur);
    accumulate_block16_up_gate_smem<USE_BF16_DOT, CHUNK_T>(
        make_uint2(qu_cur.x, qu_cur.y), make_uint2(qg_cur.x, qg_cur.y),
        su.x, sg.x, x, H, s_tok, b * 4, c_cur, acc_up, acc_gate);
    accumulate_block16_up_gate_smem<USE_BF16_DOT, CHUNK_T>(
        make_uint2(qu_cur.z, qu_cur.w), make_uint2(qg_cur.z, qg_cur.w),
        su.y, sg.y, x, H, s_tok, b * 4 + 2, c_cur, acc_up, acc_gate);
  }

#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      float u = acc_up[t];
      float g = acc_gate[t];
      u += __shfl_xor_sync(0xffffffffu, u, 8);
      g += __shfl_xor_sync(0xffffffffu, g, 8);
      u += __shfl_xor_sync(0xffffffffu, u, 4);
      g += __shfl_xor_sync(0xffffffffu, g, 4);
      u += __shfl_xor_sync(0xffffffffu, u, 2);
      g += __shfl_xor_sync(0xffffffffu, g, 2);
      u += __shfl_xor_sync(0xffffffffu, u, 1);
      g += __shfl_xor_sync(0xffffffffu, g, 1);
      if (sub_lane == 0) {
        u *= g_scale;
        g *= g_scale;
        float act = (g / (1.0f + __expf(-g))) * u;
        act_out[static_cast<size_t>(slot_base + t) * I + row] = __float2bfloat16(act);
      }
    }
  }
}

template <int H, int I, bool USE_BF16_DOT, bool STREAM_W, int MAX_CHUNK, bool USE_FP32_OUT>
__global__ void __launch_bounds__(128, MAX_CHUNK >= 16 ? 3 : (MAX_CHUNK >= 8 ? 4 : 6)) fc1_v4_2d_kernel(
    __nv_bfloat16 const* __restrict__ x,
    uint8_t const* __restrict__ w13_weight,
    uint8_t const* __restrict__ w13_sf_swizzled,
    float const* __restrict__ g1_alphas,
    float const* __restrict__ a1_scale_quant,
    int const* __restrict__ num_active,
    int const* __restrict__ active_experts,
    int const* __restrict__ expert_row_start,
    int const* __restrict__ expert_row_count,
    int const* __restrict__ packed_tok_id,
    __nv_bfloat16* __restrict__ act_out,
    void* __restrict__ final_output,
    int num_tokens) {
  constexpr int KP = H / 16;  // 160
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(2 * I) * (H / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(2 * I) * KP;

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const half = lane >> 4;
  int const sub_lane = lane & 15;

  __shared__ int s_tok[MAX_M_ROUTE];

  pdl_wait();

  int const cta_id = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
  int const total_ctas = static_cast<int>(gridDim.x) * static_cast<int>(gridDim.y);
  zero_final_output_subset<H, USE_FP32_OUT>(final_output, num_tokens, cta_id, total_ctas);

  int const d_active = num_active[0];
  int const d = static_cast<int>(blockIdx.y);
  if (d >= d_active) {
    pdl_trigger();
    return;
  }

  int const n_tile = static_cast<int>(blockIdx.x);
  int const e = active_experts[d];
  int const row_start = expert_row_start[d];
  int const c_d = expert_row_count[d];

  if (threadIdx.x < c_d) {
    s_tok[threadIdx.x] = packed_tok_id[row_start + threadIdx.x];
  }
  __syncthreads();

  int const tile128 = n_tile >> 4;
  int const p = ((n_tile & 15) << 1) + half;
  int const row = tile128 * 128 + warp * 32 + p;

  uint4 const* q_up_v4 = reinterpret_cast<uint4 const*>(
      w13_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row) * (H / 2));
  size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP) + p * 16 + warp * 4;
  uint8_t const* sf_up = w13_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off;
  float const g_scale = g1_alphas[e] * a1_scale_quant[0];

  if (c_d == 1) {
    fc1_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, 1>(
        x, q_up_v4, sf_up, s_tok, 1, g_scale, row, sub_lane, act_out, row_start);
  } else if (c_d == 2) {
    fc1_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, 2>(
        x, q_up_v4, sf_up, s_tok, 2, g_scale, row, sub_lane, act_out, row_start);
  } else if constexpr (MAX_CHUNK == 4) {
    for (int t0 = 0; t0 < c_d; t0 += 4) {
      int const c_cur = (c_d - t0) < 4 ? (c_d - t0) : 4;
      fc1_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, 4>(
          x, q_up_v4, sf_up, s_tok + t0, c_cur, g_scale, row, sub_lane, act_out, row_start + t0);
    }
  } else if constexpr (MAX_CHUNK == 8) {
    if (c_d <= 4) {
      fc1_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, 4>(
          x, q_up_v4, sf_up, s_tok, c_d, g_scale, row, sub_lane, act_out, row_start);
    } else {
      for (int t0 = 0; t0 < c_d; t0 += 8) {
        int const c_cur = (c_d - t0) < 8 ? (c_d - t0) : 8;
        fc1_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, 8>(
            x, q_up_v4, sf_up, s_tok + t0, c_cur, g_scale, row, sub_lane, act_out, row_start + t0);
      }
    }
  } else {
    if (c_d <= 4) {
      fc1_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, 4>(
          x, q_up_v4, sf_up, s_tok, c_d, g_scale, row, sub_lane, act_out, row_start);
    } else if (c_d <= 8) {
      fc1_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, 8>(
          x, q_up_v4, sf_up, s_tok, c_d, g_scale, row, sub_lane, act_out, row_start);
    } else {
      for (int t0 = 0; t0 < c_d; t0 += MAX_CHUNK) {
        int const c_cur = (c_d - t0) < MAX_CHUNK ? (c_d - t0) : MAX_CHUNK;
        fc1_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, MAX_CHUNK>(
            x, q_up_v4, sf_up, s_tok + t0, c_cur, g_scale, row, sub_lane, act_out, row_start + t0);
      }
    }
  }

  pdl_trigger();
}

template <int H, int I, bool USE_BF16_DOT, bool STREAM_W, bool USE_FP32_OUT, int CHUNK_T>
__device__ __forceinline__ void fc2_v4_run_chunk(
    __nv_bfloat16 const* __restrict__ act_base,
    uint4 const* __restrict__ q_v4,
    uint8_t const* __restrict__ sf_base,
    int const* s_tok,
    float const* s_ws,
    int c_cur,
    int row,
    int p_odd,
    int sub_lane,
    void* __restrict__ final_output) {
  constexpr int K_ITERS = (I / 32) / 4;  // 5

  float acc[CHUNK_T];
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) acc[t] = 0.f;

  int const b0 = sub_lane;
  uint4 q_cur = load_w_u4<STREAM_W>(q_v4 + b0);
  int const sf_off0 = ((b0 >> 1) << 9) + ((b0 & 1) << 1);
  uint16_t sf_cur = __ldg(reinterpret_cast<uint16_t const*>(sf_base + sf_off0));

#pragma unroll 1
  for (int it = 0; it < K_ITERS - 1; ++it) {
    int const bn = (it + 1) * 4 + sub_lane;
    uint4 const q_nxt = load_w_u4<STREAM_W>(q_v4 + bn);
    int const sfn = ((bn >> 1) << 9) + ((bn & 1) << 1);
    uint16_t const sf_nxt = __ldg(reinterpret_cast<uint16_t const*>(sf_base + sfn));

    int const b = it * 4 + sub_lane;
    float2 const sf = e4m3x2_to_f32x2(sf_cur);
    accumulate_block16_single<USE_BF16_DOT, CHUNK_T>(make_uint2(q_cur.x, q_cur.y), sf.x, act_base, I, b * 4, c_cur, acc);
    accumulate_block16_single<USE_BF16_DOT, CHUNK_T>(make_uint2(q_cur.z, q_cur.w), sf.y, act_base, I, b * 4 + 2, c_cur, acc);

    q_cur = q_nxt;
    sf_cur = sf_nxt;
  }

  // Peeled last iteration
  {
    int const b = (K_ITERS - 1) * 4 + sub_lane;
    float2 const sf = e4m3x2_to_f32x2(sf_cur);
    accumulate_block16_single<USE_BF16_DOT, CHUNK_T>(make_uint2(q_cur.x, q_cur.y), sf.x, act_base, I, b * 4, c_cur, acc);
    accumulate_block16_single<USE_BF16_DOT, CHUNK_T>(make_uint2(q_cur.z, q_cur.w), sf.y, act_base, I, b * 4 + 2, c_cur, acc);
  }

#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      float v = acc[t];
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      float const scaled = v * s_ws[t];
      if constexpr (USE_FP32_OUT) {
        if (sub_lane == 0) {
          atomicAdd(reinterpret_cast<float*>(final_output) + static_cast<size_t>(s_tok[t]) * H + row, scaled);
        }
      } else {
        float const partner = __shfl_xor_sync(0xffffffffu, scaled, 4);
        if (sub_lane == 0 && p_odd == 0) {
          __nv_bfloat16* out_bf16 = reinterpret_cast<__nv_bfloat16*>(final_output);
          __nv_bfloat162 pair = __floats2bfloat162_rn(scaled, partner);
          red_add_bf16x2(
              reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(s_tok[t]) * H + row),
              pair);
        }
      }
    }
  }
}

template <int H, int I, bool USE_BF16_DOT, bool STREAM_W, int MAX_CHUNK, bool USE_FP32_OUT>
__global__ void __launch_bounds__(128, MAX_CHUNK >= 16 ? 4 : (MAX_CHUNK >= 8 ? 5 : 6)) fc2_v4_2d_kernel(
    __nv_bfloat16 const* __restrict__ act_in,
    uint8_t const* __restrict__ w2_weight,
    uint8_t const* __restrict__ w2_sf_swizzled,
    float const* __restrict__ g2_alphas,
    float const* __restrict__ a2_scale_quant,
    int const* __restrict__ num_active,
    int const* __restrict__ active_experts,
    int const* __restrict__ expert_row_start,
    int const* __restrict__ expert_row_count,
    int const* __restrict__ packed_tok_id,
    float const* __restrict__ packed_tok_w,
    void* __restrict__ final_output) {
  constexpr int KP = I / 16;  // 40
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(H) * (I / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(H) * KP;

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const m1 = lane >> 3;
  int const p_odd = (lane >> 2) & 1;
  int const sub_lane = lane & 3;

  __shared__ int s_tok[MAX_M_ROUTE];
  __shared__ float s_ws[MAX_M_ROUTE];

  pdl_wait();

  int const d_active = num_active[0];
  int const d = static_cast<int>(blockIdx.y);
  if (d >= d_active) {
    pdl_trigger();
    return;
  }

  int const n_tile = static_cast<int>(blockIdx.x);
  int const e = active_experts[d];
  int const row_start = expert_row_start[d];
  int const c_d = expert_row_count[d];
  float const g2_scale = g2_alphas[e] * a2_scale_quant[0];

  if (threadIdx.x < c_d) {
    s_tok[threadIdx.x] = packed_tok_id[row_start + threadIdx.x];
    s_ws[threadIdx.x] = g2_scale * packed_tok_w[row_start + threadIdx.x];
  }
  __syncthreads();

  int const tile128 = n_tile >> 2;
  int const p = ((n_tile & 3) << 3) + (warp << 1) + p_odd;
  int const row = tile128 * 128 + m1 * 32 + p;

  uint4 const* q_v4 = reinterpret_cast<uint4 const*>(
      w2_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row) * (I / 2));
  size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP) + p * 16 + m1 * 4;
  uint8_t const* sf_ptr = w2_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off;

  if (c_d == 1) {
    fc2_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, USE_FP32_OUT, 1>(
        act_in + static_cast<size_t>(row_start) * I, q_v4, sf_ptr, s_tok, s_ws, 1, row, p_odd, sub_lane, final_output);
  } else if (c_d == 2) {
    fc2_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, USE_FP32_OUT, 2>(
        act_in + static_cast<size_t>(row_start) * I, q_v4, sf_ptr, s_tok, s_ws, 2, row, p_odd, sub_lane, final_output);
  } else if constexpr (MAX_CHUNK == 4) {
    for (int t0 = 0; t0 < c_d; t0 += 4) {
      int const c_cur = (c_d - t0) < 4 ? (c_d - t0) : 4;
      fc2_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, USE_FP32_OUT, 4>(
          act_in + static_cast<size_t>(row_start + t0) * I, q_v4, sf_ptr,
          s_tok + t0, s_ws + t0, c_cur, row, p_odd, sub_lane, final_output);
    }
  } else if constexpr (MAX_CHUNK == 8) {
    if (c_d <= 4) {
      fc2_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, USE_FP32_OUT, 4>(
          act_in + static_cast<size_t>(row_start) * I, q_v4, sf_ptr, s_tok, s_ws, c_d, row, p_odd, sub_lane, final_output);
    } else {
      for (int t0 = 0; t0 < c_d; t0 += 8) {
        int const c_cur = (c_d - t0) < 8 ? (c_d - t0) : 8;
        fc2_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, USE_FP32_OUT, 8>(
            act_in + static_cast<size_t>(row_start + t0) * I, q_v4, sf_ptr,
            s_tok + t0, s_ws + t0, c_cur, row, p_odd, sub_lane, final_output);
      }
    }
  } else {
    if (c_d <= 4) {
      fc2_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, USE_FP32_OUT, 4>(
          act_in + static_cast<size_t>(row_start) * I, q_v4, sf_ptr, s_tok, s_ws, c_d, row, p_odd, sub_lane, final_output);
    } else if (c_d <= 8) {
      fc2_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, USE_FP32_OUT, 8>(
          act_in + static_cast<size_t>(row_start) * I, q_v4, sf_ptr, s_tok, s_ws, c_d, row, p_odd, sub_lane, final_output);
    } else {
      for (int t0 = 0; t0 < c_d; t0 += MAX_CHUNK) {
        int const c_cur = (c_d - t0) < MAX_CHUNK ? (c_d - t0) : MAX_CHUNK;
        fc2_v4_run_chunk<H, I, USE_BF16_DOT, STREAM_W, USE_FP32_OUT, MAX_CHUNK>(
            act_in + static_cast<size_t>(row_start + t0) * I, q_v4, sf_ptr,
            s_tok + t0, s_ws + t0, c_cur, row, p_odd, sub_lane, final_output);
      }
    }
  }

  pdl_trigger();
}

// ============================================================================
// V3-TC FC1 (WARPS_K = 8, SM120 BF16 Tensor Core MMA) for Hybrid Comparison
// ============================================================================

template <int NTILES>
__device__ __forceinline__ void tc_dequant_mma_k16(
    uint32_t q_src_0, uint32_t q_src_1, int src_lo, int src_hi,
    int shift_bits,
    __nv_bfloat162 s_lo_2, __nv_bfloat162 s_hi_2,
    uint32_t b0_0, uint32_t b1_0,
    uint32_t b0_1, uint32_t b1_1,
    float (&acc)[NTILES * 4]) {
  uint32_t const lo_0 = __shfl_sync(0xffffffffu, q_src_0, src_lo, 4);
  uint32_t const lo_1 = __shfl_sync(0xffffffffu, q_src_1, src_lo, 4);
  uint32_t const hi_0 = __shfl_sync(0xffffffffu, q_src_0, src_hi, 4);
  uint32_t const hi_1 = __shfl_sync(0xffffffffu, q_src_1, src_hi, 4);

  uint32_t const a0 = bf16x2_mul_u32(unpack_e2m1x2_at_byte(lo_0, shift_bits), s_lo_2);
  uint32_t const a1 = bf16x2_mul_u32(unpack_e2m1x2_at_byte(hi_0, shift_bits), s_hi_2);
  uint32_t const a2 = bf16x2_mul_u32(unpack_e2m1x2_at_byte(lo_1, shift_bits), s_lo_2);
  uint32_t const a3 = bf16x2_mul_u32(unpack_e2m1x2_at_byte(hi_1, shift_bits), s_hi_2);

  mma_m16n8k16_bf16_f32(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0_0, b1_0);
  if constexpr (NTILES == 2) {
    mma_m16n8k16_bf16_f32(acc[4], acc[5], acc[6], acc[7], a0, a1, a2, a3, b0_1, b1_1);
  }
}

template <int H, int I, int WARPS_K, bool STREAM_W, int NTILES>
__device__ __forceinline__ void fc1_v3_tc_run_chunk(
    uint32_t const* __restrict__ x_base_u32,
    uint4 const* __restrict__ q_up_ptr,
    uint32_t const* __restrict__ sf_up_ptr,
    int const* __restrict__ tok_ids,
    int c_cur,
    float g1_scale,
    int row_base,
    int slot_base,
    int warp,
    int lane,
    float (*smem_red)[2][8][16],
    __nv_bfloat16* __restrict__ act_out) {
  constexpr int K_TILES = H / 64;             // 40
  constexpr int K_ITERS = K_TILES / WARPS_K;  // 5
  constexpr int Q_STRIDE = WARPS_K * 2;
  constexpr int SF_STRIDE = WARPS_K * 128;
  constexpr int W_HALF_U4 = (I * (H / 2)) / 16;
  constexpr int SF_HALF_U32 = (I * (H / 16)) / 4;

  int const groupID = lane >> 2;
  int const tid = lane & 3;
  int const shift_bits = tid << 3;

  int const x_off0 = (groupID < c_cur) ? (tok_ids[groupID] * (H / 2)) : -1;
  int x_off1 = -1;
  if constexpr (NTILES == 2) {
    if ((groupID + 8) < c_cur) {
      x_off1 = tok_ids[groupID + 8] * (H / 2);
    }
  }

  float acc_up[NTILES * 4];
  float acc_gt[NTILES * 4];
#pragma unroll
  for (int i = 0; i < NTILES * 4; ++i) {
    acc_up[i] = 0.f;
    acc_gt[i] = 0.f;
  }

  uint4 qu_cur = load_w_u4<STREAM_W>(q_up_ptr);
  uint4 qg_cur = load_w_u4<STREAM_W>(q_up_ptr + W_HALF_U4);

#pragma unroll 1
  for (int it = 0; it < K_ITERS; ++it) {
    int const sf_off_cur = it * SF_STRIDE;
    uint32_t const sfu_cur = __ldg(sf_up_ptr + sf_off_cur);
    uint32_t const sfg_cur = __ldg(sf_up_ptr + SF_HALF_U32 + sf_off_cur);

    uint4 qu_nxt, qg_nxt;
    if (it + 1 < K_ITERS) {
      int const q_off = (it + 1) * Q_STRIDE;
      qu_nxt = load_w_u4<STREAM_W>(q_up_ptr + q_off);
      qg_nxt = load_w_u4<STREAM_W>(q_up_ptr + W_HALF_U4 + q_off);
    }

    uint32_t const sfu_other = __shfl_xor_sync(0xffffffffu, sfu_cur, 2);
    uint32_t const sfu_lo = (tid < 2) ? sfu_cur : sfu_other;
    uint32_t const sfu_hi = (tid < 2) ? sfu_other : sfu_cur;

    uint32_t const sfg_other = __shfl_xor_sync(0xffffffffu, sfg_cur, 2);
    uint32_t const sfg_lo = (tid < 2) ? sfg_cur : sfg_other;
    uint32_t const sfg_hi = (tid < 2) ? sfg_other : sfg_cur;

    int const k_u32 = (it * WARPS_K + warp) * 32;

    __nv_bfloat162 su_lo0, su_lo1, su_hi0, su_hi1;
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_lo & 0xFFFFu), su_lo0, su_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_hi & 0xFFFFu), su_hi0, su_hi1);

    __nv_bfloat162 sg_lo0, sg_lo1, sg_hi0, sg_hi1;
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_lo & 0xFFFFu), sg_lo0, sg_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_hi & 0xFFFFu), sg_hi0, sg_hi1);

    {
      uint32_t const b0_0 = (x_off0 >= 0) ? __ldg(x_base_u32 + x_off0 + k_u32 + tid) : 0u;
      uint32_t const b1_0 = (x_off0 >= 0) ? __ldg(x_base_u32 + x_off0 + k_u32 + 4 + tid) : 0u;
      uint32_t b0_1 = 0u, b1_1 = 0u;
      if constexpr (NTILES == 2) {
        b0_1 = (x_off1 >= 0) ? __ldg(x_base_u32 + x_off1 + k_u32 + tid) : 0u;
        b1_1 = (x_off1 >= 0) ? __ldg(x_base_u32 + x_off1 + k_u32 + 4 + tid) : 0u;
      }
      tc_dequant_mma_k16<NTILES>(qu_cur.x, qu_cur.y, 0, 2, shift_bits, su_lo0, su_hi0, b0_0, b1_0, b0_1, b1_1, acc_up);
      tc_dequant_mma_k16<NTILES>(qg_cur.x, qg_cur.y, 0, 2, shift_bits, sg_lo0, sg_hi0, b0_0, b1_0, b0_1, b1_1, acc_gt);
    }
    {
      uint32_t const b0_0 = (x_off0 >= 0) ? __ldg(x_base_u32 + x_off0 + k_u32 + 8 + tid) : 0u;
      uint32_t const b1_0 = (x_off0 >= 0) ? __ldg(x_base_u32 + x_off0 + k_u32 + 12 + tid) : 0u;
      uint32_t b0_1 = 0u, b1_1 = 0u;
      if constexpr (NTILES == 2) {
        b0_1 = (x_off1 >= 0) ? __ldg(x_base_u32 + x_off1 + k_u32 + 8 + tid) : 0u;
        b1_1 = (x_off1 >= 0) ? __ldg(x_base_u32 + x_off1 + k_u32 + 12 + tid) : 0u;
      }
      tc_dequant_mma_k16<NTILES>(qu_cur.z, qu_cur.w, 0, 2, shift_bits, su_lo1, su_hi1, b0_0, b1_0, b0_1, b1_1, acc_up);
      tc_dequant_mma_k16<NTILES>(qg_cur.z, qg_cur.w, 0, 2, shift_bits, sg_lo1, sg_hi1, b0_0, b1_0, b0_1, b1_1, acc_gt);
    }

    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_lo >> 16), su_lo0, su_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_hi >> 16), su_hi0, su_hi1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_lo >> 16), sg_lo0, sg_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_hi >> 16), sg_hi0, sg_hi1);

    {
      uint32_t const b0_0 = (x_off0 >= 0) ? __ldg(x_base_u32 + x_off0 + k_u32 + 16 + tid) : 0u;
      uint32_t const b1_0 = (x_off0 >= 0) ? __ldg(x_base_u32 + x_off0 + k_u32 + 20 + tid) : 0u;
      uint32_t b0_1 = 0u, b1_1 = 0u;
      if constexpr (NTILES == 2) {
        b0_1 = (x_off1 >= 0) ? __ldg(x_base_u32 + x_off1 + k_u32 + 16 + tid) : 0u;
        b1_1 = (x_off1 >= 0) ? __ldg(x_base_u32 + x_off1 + k_u32 + 20 + tid) : 0u;
      }
      tc_dequant_mma_k16<NTILES>(qu_cur.x, qu_cur.y, 1, 3, shift_bits, su_lo0, su_hi0, b0_0, b1_0, b0_1, b1_1, acc_up);
      tc_dequant_mma_k16<NTILES>(qg_cur.x, qg_cur.y, 1, 3, shift_bits, sg_lo0, sg_hi0, b0_0, b1_0, b0_1, b1_1, acc_gt);
    }
    {
      uint32_t const b0_0 = (x_off0 >= 0) ? __ldg(x_base_u32 + x_off0 + k_u32 + 24 + tid) : 0u;
      uint32_t const b1_0 = (x_off0 >= 0) ? __ldg(x_base_u32 + x_off0 + k_u32 + 28 + tid) : 0u;
      uint32_t b0_1 = 0u, b1_1 = 0u;
      if constexpr (NTILES == 2) {
        b0_1 = (x_off1 >= 0) ? __ldg(x_base_u32 + x_off1 + k_u32 + 24 + tid) : 0u;
        b1_1 = (x_off1 >= 0) ? __ldg(x_base_u32 + x_off1 + k_u32 + 28 + tid) : 0u;
      }
      tc_dequant_mma_k16<NTILES>(qu_cur.z, qu_cur.w, 1, 3, shift_bits, su_lo1, su_hi1, b0_0, b1_0, b0_1, b1_1, acc_up);
      tc_dequant_mma_k16<NTILES>(qg_cur.z, qg_cur.w, 1, 3, shift_bits, sg_lo1, sg_hi1, b0_0, b1_0, b0_1, b1_1, acc_gt);
    }

    qu_cur = qu_nxt;
    qg_cur = qg_nxt;
  }

  int const t0 = tid << 1;
  int const t1 = t0 + 1;
#pragma unroll
  for (int tt = 0; tt < NTILES; ++tt) {
    smem_red[warp][0][t0][groupID]     = acc_up[tt * 4 + 0];
    smem_red[warp][0][t1][groupID]     = acc_up[tt * 4 + 1];
    smem_red[warp][0][t0][groupID + 8] = acc_up[tt * 4 + 2];
    smem_red[warp][0][t1][groupID + 8] = acc_up[tt * 4 + 3];
    smem_red[warp][1][t0][groupID]     = acc_gt[tt * 4 + 0];
    smem_red[warp][1][t1][groupID]     = acc_gt[tt * 4 + 1];
    smem_red[warp][1][t0][groupID + 8] = acc_gt[tt * 4 + 2];
    smem_red[warp][1][t1][groupID + 8] = acc_gt[tt * 4 + 3];
    __syncthreads();

    if (threadIdx.x < 128) {
      int const t_loc = threadIdx.x >> 4;
      int const m_loc = threadIdx.x & 15;
      int const t_global = tt * 8 + t_loc;
      if (t_global < c_cur) {
        float u = 0.f;
        float g = 0.f;
#pragma unroll
        for (int w = 0; w < WARPS_K; ++w) {
          u += smem_red[w][0][t_loc][m_loc];
          g += smem_red[w][1][t_loc][m_loc];
        }
        u *= g1_scale;
        g *= g1_scale;
        float const act = (g / (1.0f + __expf(-g))) * u;
        act_out[static_cast<size_t>(slot_base + t_global) * I + (row_base + m_loc)] =
            __float2bfloat16(act);
      }
    }
    __syncthreads();
  }
}

template <int H, int I, int WARPS_K, bool STREAM_W, bool USE_FP32_OUT>
__global__ void __launch_bounds__(WARPS_K * 32, WARPS_K == 4 ? 5 : 2) fc1_v3_tc_2d_kernel(
    __nv_bfloat16 const* __restrict__ x,
    uint8_t const* __restrict__ w13_weight,
    uint8_t const* __restrict__ w13_sf_swizzled,
    float const* __restrict__ g1_alphas,
    float const* __restrict__ a1_scale_quant,
    int const* __restrict__ num_active,
    int const* __restrict__ active_experts,
    int const* __restrict__ expert_row_start,
    int const* __restrict__ expert_row_count,
    int const* __restrict__ packed_tok_id,
    __nv_bfloat16* __restrict__ act_out,
    void* __restrict__ final_output,
    int num_tokens) {
  constexpr int KP = H / 16;  // 160
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(2 * I) * (H / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(2 * I) * KP;

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const groupID = lane >> 2;
  int const tid = lane & 3;
  int const my_k_half = tid & 1;

  __shared__ float smem_red[WARPS_K][2][8][16];

  pdl_wait();

  int const cta_id = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
  int const total_ctas = static_cast<int>(gridDim.x) * static_cast<int>(gridDim.y);
  zero_final_output_subset<H, USE_FP32_OUT>(final_output, num_tokens, cta_id, total_ctas);

  int const d_active = num_active[0];
  int const d = static_cast<int>(blockIdx.y);
  if (d >= d_active) {
    pdl_trigger();
    return;
  }

  int const n_tile = static_cast<int>(blockIdx.x);
  int const e = active_experts[d];
  int const row_start = expert_row_start[d];
  int const c_d = expert_row_count[d];

  int const tile128 = n_tile >> 3;
  int const p_half = (n_tile >> 2) & 1;
  int const m1 = n_tile & 3;
  int const p0 = p_half << 4;
  int const row_base = tile128 * 128 + m1 * 32 + p0;

  int const my_m = groupID + ((tid >= 2) ? 8 : 0);
  int const my_row = row_base + my_m;
  int const my_p = p0 + my_m;

  uint8_t const* w_up_row =
      w13_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(my_row) * (H / 2);
  uint4 const* q_up_ptr = reinterpret_cast<uint4 const*>(w_up_row) + (warp * 2 + my_k_half);

  size_t const sf_row_off =
      static_cast<size_t>(tile128) * (128 * KP) + static_cast<size_t>(my_p) * 16 + m1 * 4;
  uint8_t const* sf_up_base = w13_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off;
  uint32_t const* sf_up_ptr = reinterpret_cast<uint32_t const*>(sf_up_base) + warp * 128;

  float const g1_scale = g1_alphas[e] * a1_scale_quant[0];
  uint32_t const* x_base_u32 = reinterpret_cast<uint32_t const*>(x);

  for (int t0 = 0; t0 < c_d; t0 += 16) {
    int const c_cur = (c_d - t0) < 16 ? (c_d - t0) : 16;
    if (c_cur <= 8) {
      fc1_v3_tc_run_chunk<H, I, WARPS_K, STREAM_W, 1>(
          x_base_u32, q_up_ptr, sf_up_ptr,
          packed_tok_id + row_start + t0, c_cur, g1_scale, row_base, row_start + t0,
          warp, lane, smem_red, act_out);
    } else {
      fc1_v3_tc_run_chunk<H, I, WARPS_K, STREAM_W, 2>(
          x_base_u32, q_up_ptr, sf_up_ptr,
          packed_tok_id + row_start + t0, c_cur, g1_scale, row_base, row_start + t0,
          warp, lane, smem_red, act_out);
    }
  }

  pdl_trigger();
}

// Fast FP32 -> BF16 cast kernel (only used when USE_FP32_OUT=true)
__global__ void cast_f32_to_bf16_kernel(
    float const* __restrict__ in_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_pairs) {
  pdl_wait();
  int const idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n_pairs) {
    float2 v = reinterpret_cast<float2 const*>(in_f32)[idx];
    reinterpret_cast<__nv_bfloat162*>(out_bf16)[idx] = __float22bfloat162_rn(v);
  }
  pdl_trigger();
}

// ============================================================================
// PDL Launch Helper
// ============================================================================

template <typename KernelFn, typename... Args>
void launch_with_pdl(
    KernelFn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool enable_pdl,
    Args... args) {
  if (!enable_pdl) {
    kernel<<<grid, block, smem, stream>>>(args...);
    return;
  }
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  config.numAttrs = 1;
  config.attrs = attrs;
  cudaLaunchKernelEx(&config, kernel, args...);
}

// ============================================================================
// Host Entry Points
// variant:
//   40 = V4 bf16dot, MAX_CHUNK=16, __ldg weights
//   41 = V4 bf16dot, MAX_CHUNK=16, __ldcs streaming weights
//   42 = V4 bf16dot, MAX_CHUNK=8,  __ldg weights
//   43 = V4 f32dot,  MAX_CHUNK=8,  __ldg weights
//   44 = V4 f32dot,  MAX_CHUNK=8,  __ldcs streaming weights
//   45 = Hybrid: FC1 V3-TC (WARPS_K=8, __ldg) + FC2 V4 (bf16dot, MAX_CHUNK=16, __ldg)
//   46 = Hybrid: FC1 V3-TC (WARPS_K=8, __ldcs) + FC2 V4 (bf16dot, MAX_CHUNK=16, __ldcs)
//   47 = Hybrid: FC1 V3-TC (WARPS_K=4, __ldg) + FC2 V4 (bf16dot, MAX_CHUNK=16, __ldg)
// ============================================================================

void sm120_lowm_nvfp4_moe_forward(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor w13_weight,
    torch::Tensor w13_sf_swizzled,
    torch::Tensor g1_alphas,
    torch::Tensor a1_scale_quant,
    torch::Tensor w2_weight,
    torch::Tensor w2_sf_swizzled,
    torch::Tensor g2_alphas,
    torch::Tensor a2_scale_quant,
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
    int64_t variant,
    bool use_fp32_out,
    bool enable_pdl,
    bool writeback_prune) {
  constexpr int H = 2560;
  constexpr int I = 640;
  int const M = static_cast<int>(x.size(0));
  TORCH_CHECK(M >= 1 && M <= MAX_M_ROUTE, "M must be in [1, 64]");
  TORCH_CHECK(x.size(1) == H, "H must be 2560");
  TORCH_CHECK(topk_ids.size(1) == TOPK_FIXED, "topk must be 10");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  int* ws_i = ws_int.data_ptr<int>();
  int* num_active_ptr = ws_i;
  int* active_experts_ptr = ws_i + 16;
  int* expert_row_start_ptr = ws_i + 16 + MAX_E;
  int* expert_row_count_ptr = ws_i + 16 + 2 * MAX_E;
  int* packed_tok_id_ptr = ws_i + 16 + 3 * MAX_E;
  float* packed_tok_w_ptr = ws_w.data_ptr<float>();

  int const* vt_lens_ptr = vt_lens.has_value() ? vt_lens->data_ptr<int>() : nullptr;
  int const vt_bs = vt_lens.has_value() ? static_cast<int>(vt_lens->numel()) : 0;
  int const* oea_k0_ptr = oea_k0.has_value() ? oea_k0->data_ptr<int>() : nullptr;

  void* accum_out_ptr =
      use_fp32_out ? static_cast<void*>(ws_f32_out.data_ptr<float>())
                   : static_cast<void*>(output.data_ptr<at::BFloat16>());

  // Kernel 0 V4: parallelized OEA/P2 + merged count + 3-bucket LPT
  if (writeback_prune) {
    launch_with_pdl(
        route_pack_vtoea_v4_kernel<true>, dim3(1), dim3(512), 0, stream, enable_pdl,
        topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(), M,
        vt_lens_ptr, vt_bs, oea_k0_ptr,
        static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
        static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
        num_active_ptr, active_experts_ptr, expert_row_start_ptr, expert_row_count_ptr,
        packed_tok_id_ptr, packed_tok_w_ptr);
  } else {
    launch_with_pdl(
        route_pack_vtoea_v4_kernel<false>, dim3(1), dim3(512), 0, stream, enable_pdl,
        topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(), M,
        vt_lens_ptr, vt_bs, oea_k0_ptr,
        static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
        static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
        num_active_ptr, active_experts_ptr, expert_row_start_ptr, expert_row_count_ptr,
        packed_tok_id_ptr, packed_tok_w_ptr);
  }

  auto* x_ptr = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
  auto* w13_ptr = reinterpret_cast<uint8_t const*>(w13_weight.data_ptr());
  auto* w13_sf_ptr = reinterpret_cast<uint8_t const*>(w13_sf_swizzled.data_ptr());
  auto* w2_ptr = reinterpret_cast<uint8_t const*>(w2_weight.data_ptr());
  auto* w2_sf_ptr = reinterpret_cast<uint8_t const*>(w2_sf_swizzled.data_ptr());
  auto* act_ptr = reinterpret_cast<__nv_bfloat16*>(ws_act.data_ptr<at::BFloat16>());
  float const* g1_ptr = g1_alphas.data_ptr<float>();
  float const* a1_ptr = a1_scale_quant.data_ptr<float>();
  float const* g2_ptr = g2_alphas.data_ptr<float>();
  float const* a2_ptr = a2_scale_quant.data_ptr<float>();

  int const max_d = (M * TOPK_FIXED < MAX_E) ? (M * TOPK_FIXED) : MAX_E;
  dim3 g80(80, static_cast<unsigned>(max_d));
  dim3 g40(40, static_cast<unsigned>(max_d));

  if (variant == 0) {
    // Auto-dispatch across SM120 low-M regimes:
    //   M <= 4  : V4 bf16dot MAX_CHUNK=4 STREAM_W=true (6 CTAs/SM, 0 spills)
    //   M >= 5  : Hybrid FC1 V3-TC (WARPS_K=8, STREAM_W=true, 0 spills) +
    //             FC2 V4 (bf16dot, MAX_CHUNK=8, STREAM_W=true, 5 CTAs/SM, 0 spills)
    if (M <= 4) {
      if (!use_fp32_out) {
        launch_with_pdl(fc1_v4_2d_kernel<H, I, true, true, 4, false>, g80, dim3(128), 0, stream, enable_pdl,
                        x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                        expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
        launch_with_pdl(fc2_v4_2d_kernel<H, I, true, true, 4, false>, g80, dim3(128), 0, stream, enable_pdl,
                        act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                        expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
      } else {
        launch_with_pdl(fc1_v4_2d_kernel<H, I, true, true, 4, true>, g80, dim3(128), 0, stream, enable_pdl,
                        x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                        expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
        launch_with_pdl(fc2_v4_2d_kernel<H, I, true, true, 4, true>, g80, dim3(128), 0, stream, enable_pdl,
                        act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                        expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
      }
    } else {
      if (!use_fp32_out) {
        launch_with_pdl(fc1_v3_tc_2d_kernel<H, I, 8, true, false>, g40, dim3(256), 0, stream, enable_pdl,
                        x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                        expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
        launch_with_pdl(fc2_v4_2d_kernel<H, I, true, true, 8, false>, g80, dim3(128), 0, stream, enable_pdl,
                        act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                        expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
      } else {
        launch_with_pdl(fc1_v3_tc_2d_kernel<H, I, 8, true, true>, g40, dim3(256), 0, stream, enable_pdl,
                        x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                        expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
        launch_with_pdl(fc2_v4_2d_kernel<H, I, true, true, 8, true>, g80, dim3(128), 0, stream, enable_pdl,
                        act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                        expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
      }
    }
  } else if (variant == 40) {
    if (!use_fp32_out) {
      launch_with_pdl(fc1_v4_2d_kernel<H, I, true, false, 16, false>, g80, dim3(128), 0, stream, enable_pdl,
                      x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                      expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
      launch_with_pdl(fc2_v4_2d_kernel<H, I, true, false, 16, false>, g80, dim3(128), 0, stream, enable_pdl,
                      act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                      expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
    } else {
      launch_with_pdl(fc1_v4_2d_kernel<H, I, true, false, 16, true>, g80, dim3(128), 0, stream, enable_pdl,
                      x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                      expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
      launch_with_pdl(fc2_v4_2d_kernel<H, I, true, false, 16, true>, g80, dim3(128), 0, stream, enable_pdl,
                      act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                      expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
    }
  } else if (variant == 41) {
    launch_with_pdl(fc1_v4_2d_kernel<H, I, true, true, 16, false>, g80, dim3(128), 0, stream, enable_pdl,
                    x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
    launch_with_pdl(fc2_v4_2d_kernel<H, I, true, true, 16, false>, g80, dim3(128), 0, stream, enable_pdl,
                    act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
  } else if (variant == 42) {
    launch_with_pdl(fc1_v4_2d_kernel<H, I, true, false, 8, false>, g80, dim3(128), 0, stream, enable_pdl,
                    x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
    launch_with_pdl(fc2_v4_2d_kernel<H, I, true, false, 8, false>, g80, dim3(128), 0, stream, enable_pdl,
                    act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
  } else if (variant == 48) {
    // Control: V4 bf16dot MAX_CHUNK=4 (6 CTAs/SM, 0 spills, with parallelized route_v4 + peeled loop!)
    launch_with_pdl(fc1_v4_2d_kernel<H, I, true, false, 4, false>, g80, dim3(128), 0, stream, enable_pdl,
                    x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
    launch_with_pdl(fc2_v4_2d_kernel<H, I, true, false, 4, false>, g80, dim3(128), 0, stream, enable_pdl,
                    act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
  } else if (variant == 43) {
    if (!use_fp32_out) {
      launch_with_pdl(fc1_v4_2d_kernel<H, I, false, false, 8, false>, g80, dim3(128), 0, stream, enable_pdl,
                      x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                      expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
      launch_with_pdl(fc2_v4_2d_kernel<H, I, false, false, 8, false>, g80, dim3(128), 0, stream, enable_pdl,
                      act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                      expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
    } else {
      launch_with_pdl(fc1_v4_2d_kernel<H, I, false, false, 8, true>, g80, dim3(128), 0, stream, enable_pdl,
                      x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                      expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
      launch_with_pdl(fc2_v4_2d_kernel<H, I, false, false, 8, true>, g80, dim3(128), 0, stream, enable_pdl,
                      act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                      expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
    }
  } else if (variant == 44) {
    launch_with_pdl(fc1_v4_2d_kernel<H, I, false, true, 8, false>, g80, dim3(128), 0, stream, enable_pdl,
                    x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
    launch_with_pdl(fc2_v4_2d_kernel<H, I, false, true, 8, false>, g80, dim3(128), 0, stream, enable_pdl,
                    act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
  } else if (variant == 45) {
    // Hybrid: FC1 V3-TC (WARPS_K=8, __ldg) + FC2 V4 (bf16dot, MAX_CHUNK=16, __ldg)
    launch_with_pdl(fc1_v3_tc_2d_kernel<H, I, 8, false, false>, g40, dim3(256), 0, stream, enable_pdl,
                    x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
    launch_with_pdl(fc2_v4_2d_kernel<H, I, true, false, 16, false>, g80, dim3(128), 0, stream, enable_pdl,
                    act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
  } else if (variant == 46) {
    // Hybrid: FC1 V3-TC (WARPS_K=8, __ldcs) + FC2 V4 (bf16dot, MAX_CHUNK=16, __ldcs)
    launch_with_pdl(fc1_v3_tc_2d_kernel<H, I, 8, true, false>, g40, dim3(256), 0, stream, enable_pdl,
                    x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
    launch_with_pdl(fc2_v4_2d_kernel<H, I, true, true, 16, false>, g80, dim3(128), 0, stream, enable_pdl,
                    act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
  } else {
    // variant 47: Hybrid FC1 V3-TC (WARPS_K=4, __ldg) + FC2 V4 (bf16dot, MAX_CHUNK=16, __ldg)
    launch_with_pdl(fc1_v3_tc_2d_kernel<H, I, 4, false, false>, g40, dim3(128), 0, stream, enable_pdl,
                    x_ptr, w13_ptr, w13_sf_ptr, g1_ptr, a1_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, act_ptr, accum_out_ptr, M);
    launch_with_pdl(fc2_v4_2d_kernel<H, I, true, false, 16, false>, g80, dim3(128), 0, stream, enable_pdl,
                    act_ptr, w2_ptr, w2_sf_ptr, g2_ptr, a2_ptr, num_active_ptr, active_experts_ptr,
                    expert_row_start_ptr, expert_row_count_ptr, packed_tok_id_ptr, packed_tok_w_ptr, accum_out_ptr);
  }

  if (use_fp32_out) {
    int const n_pairs = (M * H) / 2;
    int const blocks = (n_pairs + 255) / 256;
    launch_with_pdl(
        cast_f32_to_bf16_kernel, dim3(blocks), dim3(256), 0, stream, enable_pdl,
        ws_f32_out.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>()),
        n_pairs);
  }
}

void route_pack_vtoea_only(
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor ws_int,
    torch::Tensor ws_w,
    c10::optional<torch::Tensor> vt_lens,
    c10::optional<torch::Tensor> oea_k0,
    double prune_tau,
    int64_t prune_min_rank,
    int64_t prune_min_rows,
    int64_t prune_max_rows,
    bool enable_pdl,
    bool writeback_prune) {
  int const M = static_cast<int>(topk_ids.size(0));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int* ws_i = ws_int.data_ptr<int>();
  int const* vt_lens_ptr = vt_lens.has_value() ? vt_lens->data_ptr<int>() : nullptr;
  int const vt_bs = vt_lens.has_value() ? static_cast<int>(vt_lens->numel()) : 0;
  int const* oea_k0_ptr = oea_k0.has_value() ? oea_k0->data_ptr<int>() : nullptr;
  if (writeback_prune) {
    launch_with_pdl(
        route_pack_vtoea_v4_kernel<true>, dim3(1), dim3(512), 0, stream, enable_pdl,
        topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(), M,
        vt_lens_ptr, vt_bs, oea_k0_ptr,
        static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
        static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
        ws_i, ws_i + 16, ws_i + 16 + MAX_E, ws_i + 16 + 2 * MAX_E,
        ws_i + 16 + 3 * MAX_E, ws_w.data_ptr<float>());
  } else {
    launch_with_pdl(
        route_pack_vtoea_v4_kernel<false>, dim3(1), dim3(512), 0, stream, enable_pdl,
        topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(), M,
        vt_lens_ptr, vt_bs, oea_k0_ptr,
        static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
        static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
        ws_i, ws_i + 16, ws_i + 16 + MAX_E, ws_i + 16 + 2 * MAX_E,
        ws_i + 16 + 3 * MAX_E, ws_w.data_ptr<float>());
  }
}

void fc1_v4_only(
    torch::Tensor x,
    torch::Tensor w13_weight,
    torch::Tensor w13_sf_swizzled,
    torch::Tensor g1_alphas,
    torch::Tensor a1_scale_quant,
    torch::Tensor ws_int,
    torch::Tensor ws_act,
    torch::Tensor output,
    int64_t mode,
    bool enable_pdl) {
  constexpr int H = 2560;
  constexpr int I = 640;
  int const M = static_cast<int>(x.size(0));
  int const max_d = (M * TOPK_FIXED < MAX_E) ? (M * TOPK_FIXED) : MAX_E;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int* ws_i = ws_int.data_ptr<int>();
  auto* x_ptr = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
  auto* w13_ptr = reinterpret_cast<uint8_t const*>(w13_weight.data_ptr());
  auto* w13_sf_ptr = reinterpret_cast<uint8_t const*>(w13_sf_swizzled.data_ptr());
  auto* act_ptr = reinterpret_cast<__nv_bfloat16*>(ws_act.data_ptr<at::BFloat16>());
  void* out_ptr = static_cast<void*>(output.data_ptr<at::BFloat16>());
  if (mode == 0) {
    launch_with_pdl(fc1_v4_2d_kernel<H, I, true, false, 16, false>, dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
                    x_ptr, w13_ptr, w13_sf_ptr, g1_alphas.data_ptr<float>(), a1_scale_quant.data_ptr<float>(),
                    ws_i, ws_i + 16, ws_i + 16 + MAX_E, ws_i + 16 + 2 * MAX_E, ws_i + 16 + 3 * MAX_E,
                    act_ptr, out_ptr, M);
  } else if (mode == 1) {
    launch_with_pdl(fc1_v4_2d_kernel<H, I, false, false, 8, false>, dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
                    x_ptr, w13_ptr, w13_sf_ptr, g1_alphas.data_ptr<float>(), a1_scale_quant.data_ptr<float>(),
                    ws_i, ws_i + 16, ws_i + 16 + MAX_E, ws_i + 16 + 2 * MAX_E, ws_i + 16 + 3 * MAX_E,
                    act_ptr, out_ptr, M);
  } else {
    launch_with_pdl(fc1_v3_tc_2d_kernel<H, I, 8, false, false>, dim3(40, max_d), dim3(256), 0, stream, enable_pdl,
                    x_ptr, w13_ptr, w13_sf_ptr, g1_alphas.data_ptr<float>(), a1_scale_quant.data_ptr<float>(),
                    ws_i, ws_i + 16, ws_i + 16 + MAX_E, ws_i + 16 + 2 * MAX_E, ws_i + 16 + 3 * MAX_E,
                    act_ptr, out_ptr, M);
  }
}

void fc2_v4_only(
    torch::Tensor ws_act,
    torch::Tensor w2_weight,
    torch::Tensor w2_sf_swizzled,
    torch::Tensor g2_alphas,
    torch::Tensor a2_scale_quant,
    torch::Tensor ws_int,
    torch::Tensor ws_w,
    torch::Tensor output,
    int64_t mode,
    bool enable_pdl) {
  constexpr int H = 2560;
  constexpr int I = 640;
  int const M = static_cast<int>(output.size(0));
  int const max_d = (M * TOPK_FIXED < MAX_E) ? (M * TOPK_FIXED) : MAX_E;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int* ws_i = ws_int.data_ptr<int>();
  auto* act_ptr = reinterpret_cast<__nv_bfloat16 const*>(ws_act.data_ptr<at::BFloat16>());
  auto* w2_ptr = reinterpret_cast<uint8_t const*>(w2_weight.data_ptr());
  auto* w2_sf_ptr = reinterpret_cast<uint8_t const*>(w2_sf_swizzled.data_ptr());
  void* out_ptr = static_cast<void*>(output.data_ptr<at::BFloat16>());
  if (mode == 0) {
    launch_with_pdl(fc2_v4_2d_kernel<H, I, true, false, 16, false>, dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
                    act_ptr, w2_ptr, w2_sf_ptr, g2_alphas.data_ptr<float>(), a2_scale_quant.data_ptr<float>(),
                    ws_i, ws_i + 16, ws_i + 16 + MAX_E, ws_i + 16 + 2 * MAX_E, ws_i + 16 + 3 * MAX_E,
                    ws_w.data_ptr<float>(), out_ptr);
  } else {
    launch_with_pdl(fc2_v4_2d_kernel<H, I, false, false, 8, false>, dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
                    act_ptr, w2_ptr, w2_sf_ptr, g2_alphas.data_ptr<float>(), a2_scale_quant.data_ptr<float>(),
                    ws_i, ws_i + 16, ws_i + 16 + MAX_E, ws_i + 16 + 2 * MAX_E, ws_i + 16 + 3 * MAX_E,
                    ws_w.data_ptr<float>(), out_ptr);
  }
}

}  // namespace hb_fp4moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &hb_fp4moe::sm120_lowm_nvfp4_moe_forward, "SM120 Low-M NVFP4 W4A16 MoE forward (V4 & V4-Hybrid)");
  m.def("route_only", &hb_fp4moe::route_pack_vtoea_only, "Route V4 + parallelized OEA/P2 + 3-bucket LPT");
  m.def("fc1_v4_only", &hb_fp4moe::fc1_v4_only, "Isolated FC1 V4/V3-TC kernel timing");
  m.def("fc2_v4_only", &hb_fp4moe::fc2_v4_only, "Isolated FC2 V4 kernel timing");
}
