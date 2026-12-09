// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 aiueo52 and contributors

// SM120 (Blackwell sm_120a) Low-M NVFP4 W4A16 Fused MoE v2 (hb-v4-moe-v2)
//
// Zero-copy in-place reader for ModelOpt NVFP4 weights ([512, 1280, 1280] / [512, 2560, 320])
// and CUTLASS 128x4 swizzled E4M3 block-scales with exact bit-identical VT + P2 + OEA + Q14
// batch-consensus routing prologue, unified single-kernel per-expert c_d-adaptive FC1 & FC2
// (0-SMEM 0-barrier BF16x2-FMA GEMV for c_d<=2, SMEM-coalesced linear GDDR7 streaming BF16
// Tensor Core MMA for c_d>=3), 2D hardware-scheduled uncapped grids, and zero-atomic 100%
// bit-deterministic FP32 finalize.
//
// Architecture (only 4 kernels/layer; 3 kernels/layer for M=1 direct):
//   - Kernel 0 (route_compact_kernel): Exact VT + P2 + OEA + Q14 consensus + 3-bucket LPT.
//   - Kernel 1 (FC1, 2D uncapped grid):
//       * M=1 (!vt,!prune): M1_DIRECT 0-SMEM 0-barrier BF16x2-FMA GEMV (skips Kernel 0).
//       * M=2..4:           2D 0-SMEM 0-barrier BF16x2-FMA GEMV (80xD, 6-8 CTAs/SM).
//       * M=5..64:          Unified 2D FC1 (40xD, W8 for M<=24, W4 for M>=25):
//                             c_d <= 2 -> 0-SMEM 0-barrier 256B/128B full-line BF16x2 GEMV
//                             c_d >= 3 -> SMEM-coalesced linear streaming BF16 TC MMA
//   - Kernel 2 (FC2, SINGLE unified 2D uncapped grid, 40xD, 128t):
//       * M=1 (!vt,!prune): M1_DIRECT 0-SMEM 0-barrier BF16x2-FMA GEMV (80x10).
//       * M=2..64:          Unified 2D FC2 (40xD, 64 rows/CTA):
//                             c_d <= 2 -> 0-SMEM 0-barrier 2-row activation-reusing BF16x2 GEMV
//                             c_d >= 3 -> SMEM-coalesced R64 linear streaming BF16 TC (NTILES=1..4)
//   - Kernel 3 (finalize_det_f32_fast_kernel, OUT_MODE=2 default):
//       Zero-SMEM, zero-barrier warp-shuffle FP32 sum in fixed rank order k=0..9 -> BF16 RN.
//       100% bit-deterministic (diff_el=0 across runs & CUDA Graph), relL2 ~ 0.003.

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace hb_fp4moe {

constexpr int MAX_E = 512;
constexpr int MAX_M_ROUTE = 128;
constexpr int TOPK_FIXED = 10;
constexpr int H_FIXED = 2560;
constexpr int I_FIXED = 640;

// Workspace ws_int layout (>= 4112 ints, caller allocates 8192 ints = 32 KB):
//   [0]              : D_active (total active experts = b0 + b1 + b2)
//   [1]              : D_tc     (experts with c_d >= 3 = b0 + b1)
//   [16 .. 527]      : active_experts[512]
//   [528 .. 1039]    : expert_row_start[512]
//   [1040 .. 1551]   : expert_row_count[512]
//   [1552 .. 2831]   : packed_tok_id[1280]
//   [2832 .. 4111]   : tok_slot_map[1280] (token*10 + k -> compact slot in [0..1279], or -1)
constexpr int OFF_CTRL = 0;
constexpr int OFF_D_TC = 1;
constexpr int OFF_ACT_E = 16;
constexpr int OFF_ROW_START = 16 + MAX_E;
constexpr int OFF_ROW_CNT = 16 + 2 * MAX_E;
constexpr int OFF_PACK_TOK = 16 + 3 * MAX_E;
constexpr int OFF_TOK_SLOT = 16 + 3 * MAX_E + MAX_M_ROUTE * TOPK_FIXED;
// [4128 .. 4207]   : tile_cnt[80] (zeroed in route_compact_kernel for inline FC2 det finalize)
constexpr int OFF_TILE_CNT = ((OFF_TOK_SLOT + MAX_M_ROUTE * TOPK_FIXED + 31) / 32) * 32;  // 4128
constexpr int MIN_WS_INT_ELEMS = OFF_TILE_CNT + 80;  // 4208

// ============================================================================
// PDL Helpers & Native SM120 (sm_120a) Dequant / Dot / MMA Primitives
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

// Clean CTA-wide PDL completion (SM120 C5F): all call sites are at kernel exit;
// omitting MEMBAR.SC.GPU + CCTL.IVALL + BAR.SYNC + PREEXIT preserves SM L1
// while hardware CTA EXIT guarantees full stream-order L2 visibility.
__device__ __forceinline__ void pdl_finish_cta() {}

__device__ __forceinline__ void pdl_finish_warp() {}

// b12x (blackwell_sm12x) Resident Grid Barrier & Explicit L2 Prefetch Primitives
__device__ __forceinline__ void prefetch_l2(void const* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
#else
  (void)ptr;
#endif
}

__device__ __forceinline__ int ld_global_acquire_i32(int const* addr) {
  int val;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("ld.global.acquire.gpu.s32 %0, [%1];\n" : "=r"(val) : "l"(addr) : "memory");
#else
  val = *reinterpret_cast<int const volatile*>(addr);
#endif
  return val;
}

__device__ __forceinline__ void st_global_i32(int* addr, int val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.s32 [%0], %1;\n" :: "l"(addr), "r"(val) : "memory");
#else
  *reinterpret_cast<int volatile*>(addr) = val;
#endif
}

__device__ __forceinline__ void st_global_release_i32(int* addr, int val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.global.release.gpu.s32 [%0], %1;\n" :: "l"(addr), "r"(val) : "memory");
#else
  __threadfence();
  *reinterpret_cast<int volatile*>(addr) = val;
#endif
}

__device__ __forceinline__ void spin_wait_global_eq_i32(int const* addr, int expected) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile(
      "{\n"
      "  .reg .pred %%p0;\n"
      "  .reg .s32 %%val;\n"
      "spin_loop_%=:\n"
      "  ld.global.acquire.gpu.s32 %%val, [%0];\n"
      "  setp.eq.s32 %%p0, %%val, %1;\n"
      "  @%%p0 bra spin_loop_%=;\n"
      "}\n"
      :: "l"(addr), "r"(expected) : "memory");
#else
  while (ld_global_acquire_i32(addr) == expected) {}
#endif
}

// CUDA-graph-safe auto-resetting software epoch grid barrier (matches FlashInfer b12x).
__device__ __forceinline__ void resident_grid_barrier(
    int* barrier_count, int* barrier_epoch, int grid_size) {
  __syncthreads();
  __threadfence();
  if (threadIdx.x == 0) {
    int const old_epoch = ld_global_acquire_i32(barrier_epoch);
    int const arrived = atomicAdd(barrier_count, 1);
    if (arrived == grid_size - 1) {
      st_global_i32(barrier_count, 0);
      st_global_release_i32(barrier_epoch, old_epoch + 1);
    } else {
      spin_wait_global_eq_i32(barrier_epoch, old_epoch);
    }
  }
  __syncthreads();
}

// Native SM120 FP4/UE4M3/OMMA.SF.16864 helpers (for MoE v3, M >= 16)
__device__ __forceinline__ uint8_t f32_to_ue4m3(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t tmp;
  float const zero = 0.0f;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(tmp) : "f"(zero), "f"(v));
  return static_cast<uint8_t>(tmp & 0x7Fu);
#else
  __nv_fp8_e4m3 f8(v);
  return f8.__x & 0x7Fu;
#endif
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t raw) {
  __nv_fp8_e4m3 f8;
  f8.__x = raw;
  return static_cast<float>(f8);
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_byte(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint16_t out16;
  asm(
      "{\n"
      "  .reg .b8 b0;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "  mov.b16 %0, {b0, 0};\n"
      "}\n"
      : "=h"(out16)
      : "f"(lo), "f"(hi));
  return static_cast<uint8_t>(out16);
#else
  (void)lo; (void)hi;
  return 0u;
#endif
}

__device__ __forceinline__ uint32_t pack_f32x8_to_e2m1x8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint32_t out;
  asm(
      "{\n"
      "  .reg .b8 b0, b1, b2, b3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "  mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(out)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return out;
#else
  (void)f0; (void)f1; (void)f2; (void)f3;
  (void)f4; (void)f5; (void)f6; (void)f7;
  return 0u;
#endif
}

template <uint16_t TID_B>
__device__ __forceinline__ void mma_m16n8k64_nvf4_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa0, uint32_t sfb0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr uint16_t bidA = 0;
  constexpr uint16_t tidA = 0;
  constexpr uint16_t bidB = 0;
  constexpr uint16_t tidB = TID_B;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "r"(sfa0), "h"(bidA), "h"(tidA),
        "r"(sfb0), "h"(bidB), "h"(tidB));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sfa0; (void)sfb0;
#endif
}

__device__ __forceinline__ void red_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t const v = *reinterpret_cast<uint32_t const*>(&val);
  asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
#else
  atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void red_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val) : "memory");
#else
  atomicAdd(addr, val);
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

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t raw) {
  __nv_fp8x2_e4m3 f8;
  f8.__x = raw;
  return static_cast<float2>(f8);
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
__device__ __forceinline__ void tc_dequant_mma_k16_n(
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

template <int H, int OUT_MODE>
__device__ __forceinline__ void zero_accum_output_subset(
    void* __restrict__ accum_output, int num_tokens, int block_id, int grid_size) {
  if constexpr (OUT_MODE == 2) {
    return;
  } else {
    int const z_ctas = grid_size < 16 ? grid_size : 16;
    if (block_id >= z_ctas) return;
    if constexpr (OUT_MODE == 1) {
      int const n_f4 = (num_tokens * H) / 4;
      float4* dst = reinterpret_cast<float4*>(accum_output);
      float4 const z4 = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int i = block_id * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
           i < n_f4;
           i += z_ctas * static_cast<int>(blockDim.x)) {
        dst[i] = z4;
      }
    } else {
      int const n_u4 = (num_tokens * H) / 8;
      uint4* dst = reinterpret_cast<uint4*>(accum_output);
      uint4 const z4 = make_uint4(0u, 0u, 0u, 0u);
      for (int i = block_id * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
           i < n_u4;
           i += z_ctas * static_cast<int>(blockDim.x)) {
        dst[i] = z4;
      }
    }
  }
}

// ============================================================================
// Kernel 0: Exact VT + P2 + OEA + Q14 Batch-Consensus Routing & 3-Bucket LPT
//   (VT helpers match cutlass_fused_moe_kernels.cuh bit-for-bit)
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

template <bool RECORD_SLOTS, bool WRITEBACK_PRUNE = false>
__global__ void __launch_bounds__(512, 1) route_compact_kernel(
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int num_tokens,
    int num_experts,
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

  int const tid = threadIdx.x;  // 0..511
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
  bool const do_prune =
      ((prune_tau > 0.f || oea_k0 != nullptr) &&
       active_rows >= prune_min_rows && active_rows <= prune_max_rows);

  for (int idx = tid; idx < total_routes; idx += 512) {
    int const row = idx / TOPK_FIXED;
    bool const active_row = moe_vt_is_active_row(row, num_tokens, vt_lens, vt_batch_size);
    int e = active_row ? topk_ids[idx] : -1;
    float w = active_row ? topk_weights[idx] : 0.f;
    if (e < 0 || e >= num_experts) e = -1;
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
        } else if (prune_tau > 0.f) {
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
  if constexpr (WRITEBACK_PRUNE) {
    for (int idx = tid; idx < total_routes; idx += 512) {
      int const e = s_ids[idx];
      topk_ids[idx] = e;
      if (e < 0) topk_weights[idx] = 0.f;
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
  if (tid < 80) {
    ws_int[OFF_TILE_CNT + tid] = 0;
  }
  __syncthreads();

  for (int idx = tid; idx < total_routes; idx += 512) {
    int const e = s_ids[idx];
    if (e >= 0) {
      int const slot = atomicAdd(&s_write_cursor[e], 1);
      packed_tok_id_out[slot] = idx / TOPK_FIXED;
      packed_tok_w_out[slot] = s_w[idx];
      if constexpr (RECORD_SLOTS) tok_slot_map_out[idx] = slot;
    } else if constexpr (RECORD_SLOTS) {
      tok_slot_map_out[idx] = -1;
    }
  }
  pdl_finish_cta();
}

// ============================================================================
// Shared BF16x2-FMA GEMV Primitives (0-SMEM, 0-Barrier, Peeled Prefetch Loop)
// ============================================================================

template <int CHUNK_T>
__device__ __forceinline__ void acc_blk16_bf16_up_gate(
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
__device__ __forceinline__ void fc1_gemv_bf16_compute(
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
  static_assert(THREADS_PER_ROW == 8 || THREADS_PER_ROW == 16);
  constexpr int K_ITERS = (H / 32) / THREADS_PER_ROW;  // 10 (TPR=8) or 5 (TPR=16)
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
    acc_blk16_bf16_up_gate<CHUNK_T>(
        make_uint2(qu_cur.x, qu_cur.y), make_uint2(qg_cur.x, qg_cur.y),
        su.x, sg.x, x, H, toks, c_cur, b * 4, acc_up, acc_gate);
    acc_blk16_bf16_up_gate<CHUNK_T>(
        make_uint2(qu_cur.z, qu_cur.w), make_uint2(qg_cur.z, qg_cur.w),
        su.y, sg.y, x, H, toks, c_cur, b * 4 + 2, acc_up, acc_gate);
    qu_cur = qu_nxt; qg_cur = qg_nxt; sfu_cur = sfu_nxt; sfg_cur = sfg_nxt;
  }

  // Peeled last iteration
  {
    int const b = (K_ITERS - 1) * THREADS_PER_ROW + sub_lane;
    float2 const su = e4m3x2_to_f32x2(sfu_cur);
    float2 const sg = e4m3x2_to_f32x2(sfg_cur);
    acc_blk16_bf16_up_gate<CHUNK_T>(
        make_uint2(qu_cur.x, qu_cur.y), make_uint2(qg_cur.x, qg_cur.y),
        su.x, sg.x, x, H, toks, c_cur, b * 4, acc_up, acc_gate);
    acc_blk16_bf16_up_gate<CHUNK_T>(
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

// 2-row simultaneous FC2 BF16x2-FMA GEMV (shares activation __ldg loads across row_a & row_b!)
template <int CHUNK_T>
__device__ __forceinline__ void acc_blk16_bf16_2row(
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

template <int H, int I, int OUT_MODE, int CHUNK_T>
__device__ __forceinline__ void fc2_gemv_2row_bf16_compute(
    __nv_bfloat16 const* __restrict__ act_base,
    uint4 const* __restrict__ qa_v4,
    uint4 const* __restrict__ qb_v4,
    uint8_t const* __restrict__ sfa_ptr,
    uint8_t const* __restrict__ sfb_ptr,
    int const (&toks)[CHUNK_T],
    float const (&ws)[CHUNK_T],
    int c_cur,
    int row_a,
    int row_b,
    int slot_base,
    int p_odd,
    int sub_lane,
    void* __restrict__ final_output,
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
    acc_blk16_bf16_2row<CHUNK_T>(
        make_uint2(qa_cur.x, qa_cur.y), make_uint2(qb_cur.x, qb_cur.y),
        sfa.x, sfb.x, act_base, I, b * 4, c_cur, acc_a, acc_b);
    acc_blk16_bf16_2row<CHUNK_T>(
        make_uint2(qa_cur.z, qa_cur.w), make_uint2(qb_cur.z, qb_cur.w),
        sfa.y, sfb.y, act_base, I, b * 4 + 2, c_cur, acc_a, acc_b);
    qa_cur = qa_nxt; qb_cur = qb_nxt; sfa_cur = sfa_nxt; sfb_cur = sfb_nxt;
  }

  // Peeled last iteration (it = 4)
  {
    int const b = 16 + sub_lane;
    float2 const sfa = e4m3x2_to_f32x2(sfa_cur);
    float2 const sfb = e4m3x2_to_f32x2(sfb_cur);
    acc_blk16_bf16_2row<CHUNK_T>(
        make_uint2(qa_cur.x, qa_cur.y), make_uint2(qb_cur.x, qb_cur.y),
        sfa.x, sfb.x, act_base, I, b * 4, c_cur, acc_a, acc_b);
    acc_blk16_bf16_2row<CHUNK_T>(
        make_uint2(qa_cur.z, qa_cur.w), make_uint2(qb_cur.z, qb_cur.w),
        sfa.y, sfb.y, act_base, I, b * 4 + 2, c_cur, acc_a, acc_b);
  }

#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      float va = acc_a[t], vb = acc_b[t];
      va += __shfl_xor_sync(0xffffffffu, va, 2); vb += __shfl_xor_sync(0xffffffffu, vb, 2);
      va += __shfl_xor_sync(0xffffffffu, va, 1); vb += __shfl_xor_sync(0xffffffffu, vb, 1);
      float const sa = va * ws[t];
      float const sb = vb * ws[t];
      if constexpr (OUT_MODE == 0) {
        float const pa = __shfl_xor_sync(0xffffffffu, sa, 4);
        float const pb = __shfl_xor_sync(0xffffffffu, sb, 4);
        if (sub_lane == 0 && p_odd == 0) {
          __nv_bfloat16* out_bf16 = reinterpret_cast<__nv_bfloat16*>(final_output) + static_cast<size_t>(toks[t]) * H;
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + row_a), __floats2bfloat162_rn(sa, pa));
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + row_b), __floats2bfloat162_rn(sb, pb));
        }
      } else if constexpr (OUT_MODE == 1) {
        if (sub_lane == 0) {
          float* out_f32 = reinterpret_cast<float*>(final_output) + static_cast<size_t>(toks[t]) * H;
          red_add_f32(out_f32 + row_a, sa);
          red_add_f32(out_f32 + row_b, sb);
        }
      } else {
        if (sub_lane == 0) {
          float* dst = ws_slot_f32 + static_cast<size_t>(slot_base + t) * H;
          dst[row_a] = sa;
          dst[row_b] = sb;
        }
      }
    }
  }
}

template <int CHUNK_T, bool COHERENT_ACT = false>
__device__ __forceinline__ void acc_blk16_bf16_1row(
    uint2 qw, float sf,
    __nv_bfloat16 const* act_base, int I, int a_v4_off, int c_cur,
    float (&acc)[CHUNK_T]) {
  __nv_bfloat162 w0, w1, w2, w3;
  unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      uint4 const* ap = reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off;
      uint4 const av = COHERENT_ACT ? __ldcg(ap) : __ldg(ap);
      acc[t] = fmaf(dot8_bf16x2_u4(w0, w1, w2, w3, av), sf, acc[t]);
    }
  }
  unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      uint4 const* ap = reinterpret_cast<uint4 const*>(act_base + static_cast<size_t>(t) * I) + a_v4_off + 1;
      uint4 const av = COHERENT_ACT ? __ldcg(ap) : __ldg(ap);
      acc[t] = fmaf(dot8_bf16x2_u4(w0, w1, w2, w3, av), sf, acc[t]);
    }
  }
}

template <int H, int I, int OUT_MODE, int CHUNK_T, bool COHERENT_ACT = false>
__device__ __forceinline__ void fc2_gemv_1row_bf16_compute(
    __nv_bfloat16 const* __restrict__ act_base,
    uint4 const* __restrict__ q_v4,
    uint8_t const* __restrict__ sf_ptr,
    int const (&toks)[CHUNK_T],
    float const (&ws)[CHUNK_T],
    int c_cur,
    int row,
    int slot_base,
    int p_odd,
    int sub_lane,
    void* __restrict__ final_output,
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
    acc_blk16_bf16_1row<CHUNK_T, COHERENT_ACT>(make_uint2(q_cur.x, q_cur.y), sf.x, act_base, I, b * 4, c_cur, acc);
    acc_blk16_bf16_1row<CHUNK_T, COHERENT_ACT>(make_uint2(q_cur.z, q_cur.w), sf.y, act_base, I, b * 4 + 2, c_cur, acc);
    q_cur = q_nxt; sf_cur = sf_nxt;
  }

  {
    int const b = 16 + sub_lane;
    float2 const sf = e4m3x2_to_f32x2(sf_cur);
    acc_blk16_bf16_1row<CHUNK_T, COHERENT_ACT>(make_uint2(q_cur.x, q_cur.y), sf.x, act_base, I, b * 4, c_cur, acc);
    acc_blk16_bf16_1row<CHUNK_T, COHERENT_ACT>(make_uint2(q_cur.z, q_cur.w), sf.y, act_base, I, b * 4 + 2, c_cur, acc);
  }

#pragma unroll
  for (int t = 0; t < CHUNK_T; ++t) {
    if (t < c_cur) {
      float v = acc[t];
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      float const scaled = v * ws[t];
      if constexpr (OUT_MODE == 0) {
        float const partner = __shfl_xor_sync(0xffffffffu, scaled, 4);
        if (sub_lane == 0 && p_odd == 0) {
          __nv_bfloat16* out_bf16 = reinterpret_cast<__nv_bfloat16*>(final_output);
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(toks[t]) * H + row),
                         __floats2bfloat162_rn(scaled, partner));
        }
      } else if constexpr (OUT_MODE == 1) {
        if (sub_lane == 0) {
          red_add_f32(reinterpret_cast<float*>(final_output) + static_cast<size_t>(toks[t]) * H + row, scaled);
        }
      } else {
        if (sub_lane == 0) {
          ws_slot_f32[static_cast<size_t>(slot_base + t) * H + row] = scaled;
        }
      }
    }
  }
}

// ============================================================================
// Kernel 1 (FC1 Unified): 2D Uncapped Per-Expert Adaptive FC1 (WARPS_K = 4 or 8)
//   c_d <= GEMV_MAX_C -> 0-SMEM 0-Barrier full-cacheline (128B/256B) BF16x2 GEMV
//   c_d >  GEMV_MAX_C -> SMEM-Coalesced Linear Streaming BF16 Tensor Core MMA
// ============================================================================

template <int H, int I, int WARPS_K, int NTILES>
__device__ __forceinline__ void fc1_smem_wk_run_chunk(
    uint32_t const* __restrict__ x_base_u32,
    uint4 const* __restrict__ w_up_ld_ptr,
    uint32_t const* __restrict__ sf_up_ptr,
    int const* __restrict__ s_tok,
    int c_cur,
    float g1_scale,
    int row_base,
    int slot_base,
    int warp,
    int lane,
    int ld_r,
    int ld_c,
    uint4 (*s_w)[16][WARPS_K * 2 + 1],
    float (*smem_red)[2][16][16],
    __nv_bfloat16* __restrict__ act_out) {
  static_assert(WARPS_K == 4 || WARPS_K == 8);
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

  float acc_up[NTILES * 4];
  float acc_gt[NTILES * 4];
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

    __nv_bfloat162 su_lo0, su_lo1, su_hi0, su_hi1;
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_lo & 0xFFFFu), su_lo0, su_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_hi & 0xFFFFu), su_hi0, su_hi1);

    __nv_bfloat162 sg_lo0, sg_lo1, sg_hi0, sg_hi1;
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_lo & 0xFFFFu), sg_lo0, sg_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_hi & 0xFFFFu), sg_hi0, sg_hi1);

    uint32_t b0[NTILES], b1[NTILES];

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + tid) : 0u;
      b1[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 4 + tid) : 0u;
    }
    tc_dequant_mma_k16_n<NTILES>(qu_cur.x, qu_cur.y, 0, 2, shift_bits, su_lo0, su_hi0, b0, b1, acc_up);
    tc_dequant_mma_k16_n<NTILES>(qg_cur.x, qg_cur.y, 0, 2, shift_bits, sg_lo0, sg_hi0, b0, b1, acc_gt);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 8 + tid) : 0u;
      b1[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 12 + tid) : 0u;
    }
    tc_dequant_mma_k16_n<NTILES>(qu_cur.z, qu_cur.w, 0, 2, shift_bits, su_lo1, su_hi1, b0, b1, acc_up);
    tc_dequant_mma_k16_n<NTILES>(qg_cur.z, qg_cur.w, 0, 2, shift_bits, sg_lo1, sg_hi1, b0, b1, acc_gt);

    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_lo >> 16), su_lo0, su_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfu_hi >> 16), su_hi0, su_hi1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_lo >> 16), sg_lo0, sg_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sfg_hi >> 16), sg_hi0, sg_hi1);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 16 + tid) : 0u;
      b1[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 20 + tid) : 0u;
    }
    tc_dequant_mma_k16_n<NTILES>(qu_cur.x, qu_cur.y, 1, 3, shift_bits, su_lo0, su_hi0, b0, b1, acc_up);
    tc_dequant_mma_k16_n<NTILES>(qg_cur.x, qg_cur.y, 1, 3, shift_bits, sg_lo0, sg_hi0, b0, b1, acc_gt);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 24 + tid) : 0u;
      b1[nt] = (x_off[nt] >= 0) ? __ldg(x_base_u32 + x_off[nt] + k_u32 + 28 + tid) : 0u;
    }
    tc_dequant_mma_k16_n<NTILES>(qu_cur.z, qu_cur.w, 1, 3, shift_bits, su_lo1, su_hi1, b0, b1, acc_up);
    tc_dequant_mma_k16_n<NTILES>(qg_cur.z, qg_cur.w, 1, 3, shift_bits, sg_lo1, sg_hi1, b0, b1, acc_gt);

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

template <int H, int I, int WARPS_K, int OUT_MODE, int GEMV_MAX_C, bool COMPACT_1D = false>
__global__ void __launch_bounds__(WARPS_K * 32, WARPS_K == 4 ? 4 : 2) fc1_unified_wk_2d_kernel(
    __nv_bfloat16 const* __restrict__ x,
    uint8_t const* __restrict__ w13_weight,
    uint8_t const* __restrict__ w13_sf_swizzled,
    float const* __restrict__ g1_alphas,
    float const* __restrict__ a1_scale_quant,
    int const* __restrict__ ws_int,
    __nv_bfloat16* __restrict__ act_out,
    void* __restrict__ accum_output,
    int num_tokens) {
  constexpr int KP = H / 16;  // 160
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(2 * I) * (H / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(2 * I) * KP;
  constexpr int U4_SHIFT = (WARPS_K == 4) ? 3 : 4;
  constexpr int U4_MASK = (1 << U4_SHIFT) - 1;

  pdl_wait();
  if constexpr (OUT_MODE != 2) {
    int const bid = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    int const gsz = static_cast<int>(gridDim.x) * static_cast<int>(gridDim.y);
    zero_accum_output_subset<H, OUT_MODE>(accum_output, num_tokens, bid, gsz);
  }

  int const d_active = ws_int[OFF_CTRL];
  __shared__ union {
    uint4 s_w[2][16][WARPS_K * 2 + 1];
    float smem_red[WARPS_K][2][16][16];
  } sh;
  __shared__ int s_tok[MAX_M_ROUTE];

  int const ld_r = threadIdx.x >> U4_SHIFT;  // 0..15
  int const ld_c = threadIdx.x & U4_MASK;    // 0..7 (W4) or 0..15 (W8)
  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const groupID = lane >> 2;
  int const tid = lane & 3;
  uint32_t const* x_base_u32 = reinterpret_cast<uint32_t const*>(x);

  int const total_tasks = COMPACT_1D ? (d_active * 40) : 1;
  int const task_start = COMPACT_1D ? static_cast<int>(blockIdx.x) : 0;
  int const task_step = COMPACT_1D ? static_cast<int>(gridDim.x) : 1;

  for (int task = task_start; task < total_tasks; task += task_step) {
    int const d = COMPACT_1D ? (task / 40) : static_cast<int>(blockIdx.y);
    int const n_tile = COMPACT_1D ? (task - d * 40) : static_cast<int>(blockIdx.x);
    if constexpr (!COMPACT_1D) {
      if (d >= d_active) {
        return;
      }
    }

    int const e = ws_int[OFF_ACT_E + d];
    if (e < 0 || e >= MAX_E) {
      if constexpr (!COMPACT_1D) {
        return;
      } else {
        continue;
      }
    }
    int const row_start = ws_int[OFF_ROW_START + d];
    int const c_d = ws_int[OFF_ROW_CNT + d];

    int const tile128 = n_tile >> 3;
    int const p_half = (n_tile >> 2) & 1;
    int const m1 = n_tile & 3;
    int const p0 = p_half << 4;
    int const row_base = tile128 * 128 + m1 * 32 + p0;
    float const g1_scale = g1_alphas[e] * a1_scale_quant[0];

    // Fast path: c_d <= GEMV_MAX_C -> ZERO SMEM, ZERO __syncthreads(), full 128B/256B coalesced bursts!
    bool ran_gemv = false;
    if constexpr (GEMV_MAX_C > 0) {
      if (c_d <= GEMV_MAX_C) {
        ran_gemv = true;
        int const my_row = row_base + ld_r;
        int const my_p = p0 + ld_r;
        uint4 const* q_up_v4 = reinterpret_cast<uint4 const*>(
            w13_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(my_row) * (H / 2));
        size_t const sf_row_off =
            static_cast<size_t>(tile128) * (128 * KP) + static_cast<size_t>(my_p) * 16 + m1 * 4;
        uint8_t const* sf_up = w13_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off;
        if (c_d == 1) {
          int const toks[1] = {ws_int[OFF_PACK_TOK + row_start]};
          fc1_gemv_bf16_compute<H, I, WARPS_K * 2, 1>(
              x, q_up_v4, sf_up, toks, 1, g1_scale, my_row, row_start, ld_c, act_out);
        } else {
          int const toks[2] = {ws_int[OFF_PACK_TOK + row_start], ws_int[OFF_PACK_TOK + row_start + 1]};
          fc1_gemv_bf16_compute<H, I, WARPS_K * 2, 2>(
              x, q_up_v4, sf_up, toks, 2, g1_scale, my_row, row_start, ld_c, act_out);
        }
      }
    }

    if (!ran_gemv) {
      for (int i = static_cast<int>(threadIdx.x); i < c_d; i += static_cast<int>(blockDim.x)) {
        s_tok[i] = ws_int[OFF_PACK_TOK + row_start + i];
      }
      __syncthreads();

      uint4 const* w_up_ld_ptr = reinterpret_cast<uint4 const*>(
          w13_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row_base + ld_r) * (H / 2)) + ld_c;

      int const my_m = groupID + ((tid >= 2) ? 8 : 0);
      int const my_p = p0 + my_m;
      size_t const sf_row_off =
          static_cast<size_t>(tile128) * (128 * KP) + static_cast<size_t>(my_p) * 16 + m1 * 4;
      uint32_t const* sf_up_ptr = reinterpret_cast<uint32_t const*>(
          w13_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off) + warp * 128;

      for (int t0 = 0; t0 < c_d; t0 += 16) {
        int const c_cur = (c_d - t0) < 16 ? (c_d - t0) : 16;
        if (c_cur <= 8) {
          fc1_smem_wk_run_chunk<H, I, WARPS_K, 1>(
              x_base_u32, w_up_ld_ptr, sf_up_ptr, s_tok + t0, c_cur, g1_scale, row_base, row_start + t0,
              warp, lane, ld_r, ld_c, sh.s_w, sh.smem_red, act_out);
        } else {
          fc1_smem_wk_run_chunk<H, I, WARPS_K, 2>(
              x_base_u32, w_up_ld_ptr, sf_up_ptr, s_tok + t0, c_cur, g1_scale, row_base, row_start + t0,
              warp, lane, ld_r, ld_c, sh.s_w, sh.smem_red, act_out);
        }
        if (t0 + 16 < c_d) __syncthreads();
      }
      if constexpr (COMPACT_1D) __syncthreads();
    }
  }
  pdl_finish_cta();
}

// ============================================================================
// Kernel 2 (FC2 Unified): SINGLE 2D Uncapped Per-Expert Adaptive FC2 (40xD, 128t)
//   c_d <= GEMV_MAX_C -> 0-SMEM 0-Barrier 2-row activation-reusing BF16x2 GEMV
//   c_d >  GEMV_MAX_C -> SMEM-Coalesced R64 Linear Streaming BF16 TC (NTILES=1..4)
//   ZERO second kernel launch, ZERO extra PDL barrier, ZERO empty split CTAs!
// ============================================================================

template <int H, int I, int OUT_MODE, int NTILES>
__device__ __forceinline__ void fc2_smem_r64_compute_chunk(
    uint4 const (*s_w)[21],
    uint32_t const (*s_sf)[64],
    uint32_t const* __restrict__ act_base_u32,
    int const* __restrict__ s_tok,
    float const* __restrict__ s_ws,
    int c_cur,
    int warp_row_off,
    int row_base,
    int slot_base,
    int lane,
    void* __restrict__ final_output,
    float* __restrict__ ws_slot_f32) {
  constexpr int K_ITERS = I / 64;  // 10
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
        b0[nt] = __ldg(ap);
        b1[nt] = __ldg(ap + 4);
      } else { b0[nt] = 0u; b1[nt] = 0u; }
    }
    tc_dequant_mma_k16_n<NTILES>(q_cur.x, q_cur.y, 0, 2, shift_bits, s_lo0, s_hi0, b0, b1, acc);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      int const t_idx = nt * 8 + groupID;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + 8 + tid;
        b0[nt] = __ldg(ap);
        b1[nt] = __ldg(ap + 4);
      } else { b0[nt] = 0u; b1[nt] = 0u; }
    }
    tc_dequant_mma_k16_n<NTILES>(q_cur.z, q_cur.w, 0, 2, shift_bits, s_lo1, s_hi1, b0, b1, acc);

    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sf_lo >> 16), s_lo0, s_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sf_hi >> 16), s_hi0, s_hi1);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      int const t_idx = nt * 8 + groupID;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + 16 + tid;
        b0[nt] = __ldg(ap);
        b1[nt] = __ldg(ap + 4);
      } else { b0[nt] = 0u; b1[nt] = 0u; }
    }
    tc_dequant_mma_k16_n<NTILES>(q_cur.x, q_cur.y, 1, 3, shift_bits, s_lo0, s_hi0, b0, b1, acc);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      int const t_idx = nt * 8 + groupID;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + k_u32 + 24 + tid;
        b0[nt] = __ldg(ap);
        b1[nt] = __ldg(ap + 4);
      } else { b0[nt] = 0u; b1[nt] = 0u; }
    }
    tc_dequant_mma_k16_n<NTILES>(q_cur.z, q_cur.w, 1, 3, shift_bits, s_lo1, s_hi1, b0, b1, acc);
  }

  int const r0 = row_base + groupID;
  int const r1 = r0 + 8;
  int const t_even = tid << 1;
  int const t_odd = t_even + 1;

#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    int const ta = nt * 8 + t_even;
    int const tb = nt * 8 + t_odd;
    bool const va = (ta < c_cur);
    bool const vb = (tb < c_cur);

    float const wa = va ? s_ws[ta] : 0.f;
    float const wb = vb ? s_ws[tb] : 0.f;

    float const v00 = acc[nt * 4 + 0] * wa;
    float const v01 = acc[nt * 4 + 1] * wb;
    float const v10 = acc[nt * 4 + 2] * wa;
    float const v11 = acc[nt * 4 + 3] * wb;

    if constexpr (OUT_MODE == 0) {
      float const p00 = __shfl_xor_sync(0xffffffffu, v00, 4);
      float const p01 = __shfl_xor_sync(0xffffffffu, v01, 4);
      float const p10 = __shfl_xor_sync(0xffffffffu, v10, 4);
      float const p11 = __shfl_xor_sync(0xffffffffu, v11, 4);
      if ((groupID & 1) == 0) {
        __nv_bfloat16* out_bf16 = reinterpret_cast<__nv_bfloat16*>(final_output);
        if (va) {
          size_t const tok_off = static_cast<size_t>(s_tok[ta]) * H;
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + tok_off + r0),
                         __floats2bfloat162_rn(v00, p00));
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + tok_off + r1),
                         __floats2bfloat162_rn(v10, p10));
        }
        if (vb) {
          size_t const tok_off = static_cast<size_t>(s_tok[tb]) * H;
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + tok_off + r0),
                         __floats2bfloat162_rn(v01, p01));
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + tok_off + r1),
                         __floats2bfloat162_rn(v11, p11));
        }
      }
    } else if constexpr (OUT_MODE == 1) {
      float* out_f32 = reinterpret_cast<float*>(final_output);
      if (va) {
        size_t const tok_off = static_cast<size_t>(s_tok[ta]) * H;
        red_add_f32(out_f32 + tok_off + r0, v00);
        red_add_f32(out_f32 + tok_off + r1, v10);
      }
      if (vb) {
        size_t const tok_off = static_cast<size_t>(s_tok[tb]) * H;
        red_add_f32(out_f32 + tok_off + r0, v01);
        red_add_f32(out_f32 + tok_off + r1, v11);
      }
    } else {
      if (va) {
        size_t const sl_off = static_cast<size_t>(slot_base + ta) * H;
        ws_slot_f32[sl_off + r0] = v00;
        ws_slot_f32[sl_off + r1] = v10;
      }
      if (vb) {
        size_t const sl_off = static_cast<size_t>(slot_base + tb) * H;
        ws_slot_f32[sl_off + r0] = v01;
        ws_slot_f32[sl_off + r1] = v11;
      }
    }
  }
}

// Inline lockless per-tile deterministic FP32 finalize (64 contiguous cols = 16 float4).
// Triggered by the exact last (n_tile, d) CTA for n_tile in 0..39 -> eliminates finalize_det launch!
// 100% bit-identical to finalize_det_f32_fast_kernel (fixed rank order k=0..9, L2-coherent __ldcg).
__device__ __forceinline__ void fc2_inline_finalize_tile64(
    int* __restrict__ ws_int,
    float const* __restrict__ ws_slot_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_tile,
    int d_active,
    int M) {
  __syncthreads();
  __threadfence();
  __shared__ int s_is_last;
  if (threadIdx.x == 0) {
    int const done = atomicAdd(ws_int + OFF_TILE_CNT + n_tile, 1);
    s_is_last = (done == d_active - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_is_last) {
    int const grp = static_cast<int>(threadIdx.x) >> 4;  // 0..7 (8 tokens in parallel)
    int const sub = static_cast<int>(threadIdx.x) & 15;  // 0..15 (16 float4 = 64 cols)
    int const col4 = n_tile * 16 + sub;
    for (int tok = grp; tok < M; tok += 8) {
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < TOPK_FIXED; ++k) {
        int const sl = ws_int[OFF_TOK_SLOT + tok * TOPK_FIXED + k];
        if (sl >= 0) {
          float4 const v = __ldcg(
              reinterpret_cast<float4 const*>(ws_slot_f32 + static_cast<size_t>(sl) * H_FIXED) + col4);
          sum.x += v.x;
          sum.y += v.y;
          sum.z += v.z;
          sum.w += v.w;
        }
      }
      __nv_bfloat162 const b01 = __floats2bfloat162_rn(sum.x, sum.y);
      __nv_bfloat162 const b23 = __floats2bfloat162_rn(sum.z, sum.w);
      reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(tok) * H_FIXED)[col4] =
          make_uint2(*reinterpret_cast<uint32_t const*>(&b01), *reinterpret_cast<uint32_t const*>(&b23));
    }
  }
}

__device__ __forceinline__ void fc2_zero_out_tile64(
    __nv_bfloat16* __restrict__ out_bf16, int n_tile, int M) {
  int const grp = static_cast<int>(threadIdx.x) >> 4;
  int const sub = static_cast<int>(threadIdx.x) & 15;
  int const col4 = n_tile * 16 + sub;
  for (int tok = grp; tok < M; tok += 8) {
    reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(tok) * H_FIXED)[col4] = make_uint2(0u, 0u);
  }
}

// Inline lockless per-tile deterministic FP32 finalize for fc2_gemv_bf16 (80 n_tiles x 32 cols = 8 float4).
__device__ __forceinline__ void fc2_inline_finalize_tile32(
    int* __restrict__ ws_int,
    float const* __restrict__ ws_slot_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int n_tile,
    int d_active,
    int M) {
  __syncthreads();
  __threadfence();
  __shared__ int s_is_last;
  if (threadIdx.x == 0) {
    int const done = atomicAdd(ws_int + OFF_TILE_CNT + n_tile, 1);
    s_is_last = (done == d_active - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_is_last) {
    int const grp = static_cast<int>(threadIdx.x) >> 3;  // 0..15 (16 tokens in parallel)
    int const sub = static_cast<int>(threadIdx.x) & 7;   // 0..7  (4 m1 x 2 float4 = 32 cols)
    int const tile128 = n_tile >> 2;
    int const m1_f = sub >> 1;
    int const half4 = sub & 1;
    int const col4 = tile128 * 32 + m1_f * 8 + ((n_tile & 3) << 1) + half4;
    for (int tok = grp; tok < M; tok += 16) {
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < TOPK_FIXED; ++k) {
        int const sl = ws_int[OFF_TOK_SLOT + tok * TOPK_FIXED + k];
        if (sl >= 0) {
          float4 const v = __ldcg(
              reinterpret_cast<float4 const*>(ws_slot_f32 + static_cast<size_t>(sl) * H_FIXED) + col4);
          sum.x += v.x;
          sum.y += v.y;
          sum.z += v.z;
          sum.w += v.w;
        }
      }
      __nv_bfloat162 const b01 = __floats2bfloat162_rn(sum.x, sum.y);
      __nv_bfloat162 const b23 = __floats2bfloat162_rn(sum.z, sum.w);
      reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(tok) * H_FIXED)[col4] =
          make_uint2(*reinterpret_cast<uint32_t const*>(&b01), *reinterpret_cast<uint32_t const*>(&b23));
    }
  }
}

__device__ __forceinline__ void fc2_zero_out_tile32(
    __nv_bfloat16* __restrict__ out_bf16, int n_tile, int M) {
  int const grp = static_cast<int>(threadIdx.x) >> 3;
  int const sub = static_cast<int>(threadIdx.x) & 7;
  int const tile128 = n_tile >> 2;
  int const col4 = tile128 * 32 + (sub >> 1) * 8 + ((n_tile & 3) << 1) + (sub & 1);
  for (int tok = grp; tok < M; tok += 16) {
    reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(tok) * H_FIXED)[col4] = make_uint2(0u, 0u);
  }
}

// 0-SMEM, 0-barrier direct-register pipelined FC2 chunk (SM120):
// Each lane directly loads its own uint4 weight (32B-sector coalesced across lane pairs)
// and uint32 scale factor, overlapping next K-iter LDG.128.EF with current HMMA.16816.
template <int H, int I, int OUT_MODE, int NTILES>
__device__ __forceinline__ void fc2_regdirect_r64_compute_chunk(
    uint4 const* __restrict__ w_lane_ptr,
    uint32_t const* __restrict__ sf_lane_ptr,
    uint32_t const* __restrict__ act_base_u32,
    int const* __restrict__ packed_tok_id,
    float const* __restrict__ packed_tok_w,
    float g2_scale,
    bool use_cs,
    int c_cur,
    int row_base,
    int slot_base,
    int lane,
    void* __restrict__ final_output,
    float* __restrict__ ws_slot_f32) {
  constexpr int K_ITERS = I / 64;  // 10
  int const groupID = lane >> 2;
  int const tid = lane & 3;
  int const shift_bits = tid << 3;

  uint32_t const* act_p[NTILES];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    int const t_idx = nt * 8 + groupID;
    act_p[nt] = (t_idx < c_cur) ? (act_base_u32 + static_cast<size_t>(t_idx) * (I / 2) + tid) : nullptr;
  }

  float acc[NTILES * 4];
#pragma unroll
  for (int i = 0; i < NTILES * 4; ++i) acc[i] = 0.f;

  uint4 q_cur = use_cs ? __ldcs(w_lane_ptr) : __ldg(w_lane_ptr);
  uint32_t sf_cur = __ldg(sf_lane_ptr);

#pragma unroll 1
  for (int it = 0; it < K_ITERS; ++it) {
    uint4 q_nxt;
    uint32_t sf_nxt;
    if (it + 1 < K_ITERS) {
      w_lane_ptr += 2;
      sf_lane_ptr += 128;
      q_nxt = use_cs ? __ldcs(w_lane_ptr) : __ldg(w_lane_ptr);
      sf_nxt = __ldg(sf_lane_ptr);
    }

    uint32_t const sf_other = __shfl_xor_sync(0xffffffffu, sf_cur, 2);
    uint32_t const sf_lo = (tid < 2) ? sf_cur : sf_other;
    uint32_t const sf_hi = (tid < 2) ? sf_other : sf_cur;

    __nv_bfloat162 s_lo0, s_lo1, s_hi0, s_hi1;
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sf_lo & 0xFFFFu), s_lo0, s_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sf_hi & 0xFFFFu), s_hi0, s_hi1);

    uint32_t b0[NTILES], b1[NTILES];

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (act_p[nt] != nullptr) ? __ldg(act_p[nt] + 0) : 0u;
      b1[nt] = (act_p[nt] != nullptr) ? __ldg(act_p[nt] + 4) : 0u;
    }
    tc_dequant_mma_k16_n<NTILES>(q_cur.x, q_cur.y, 0, 2, shift_bits, s_lo0, s_hi0, b0, b1, acc);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (act_p[nt] != nullptr) ? __ldg(act_p[nt] + 8) : 0u;
      b1[nt] = (act_p[nt] != nullptr) ? __ldg(act_p[nt] + 12) : 0u;
    }
    tc_dequant_mma_k16_n<NTILES>(q_cur.z, q_cur.w, 0, 2, shift_bits, s_lo1, s_hi1, b0, b1, acc);

    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sf_lo >> 16), s_lo0, s_lo1);
    e4m3x2_to_bf16x2_bcast(static_cast<uint16_t>(sf_hi >> 16), s_hi0, s_hi1);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (act_p[nt] != nullptr) ? __ldg(act_p[nt] + 16) : 0u;
      b1[nt] = (act_p[nt] != nullptr) ? __ldg(act_p[nt] + 20) : 0u;
    }
    tc_dequant_mma_k16_n<NTILES>(q_cur.x, q_cur.y, 1, 3, shift_bits, s_lo0, s_hi0, b0, b1, acc);

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
      b0[nt] = (act_p[nt] != nullptr) ? __ldg(act_p[nt] + 24) : 0u;
      b1[nt] = (act_p[nt] != nullptr) ? __ldg(act_p[nt] + 28) : 0u;
    }
    tc_dequant_mma_k16_n<NTILES>(q_cur.z, q_cur.w, 1, 3, shift_bits, s_lo1, s_hi1, b0, b1, acc);

    if (it + 1 < K_ITERS) {
#pragma unroll
      for (int nt = 0; nt < NTILES; ++nt) {
        if (act_p[nt] != nullptr) act_p[nt] += 32;
      }
      q_cur = q_nxt;
      sf_cur = sf_nxt;
    }
  }

  int const r0 = row_base + groupID;
  int const r1 = r0 + 8;
  int const t_even = tid << 1;
  int const t_odd = t_even + 1;

#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    int const ta = nt * 8 + t_even;
    int const tb = nt * 8 + t_odd;
    bool const va = (ta < c_cur);
    bool const vb = (tb < c_cur);

    float const wa = va ? (g2_scale * __ldg(packed_tok_w + slot_base + ta)) : 0.f;
    float const wb = vb ? (g2_scale * __ldg(packed_tok_w + slot_base + tb)) : 0.f;

    float const v00 = acc[nt * 4 + 0] * wa;
    float const v01 = acc[nt * 4 + 1] * wb;
    float const v10 = acc[nt * 4 + 2] * wa;
    float const v11 = acc[nt * 4 + 3] * wb;

    if constexpr (OUT_MODE == 0) {
      float const p00 = __shfl_xor_sync(0xffffffffu, v00, 4);
      float const p01 = __shfl_xor_sync(0xffffffffu, v01, 4);
      float const p10 = __shfl_xor_sync(0xffffffffu, v10, 4);
      float const p11 = __shfl_xor_sync(0xffffffffu, v11, 4);
      if ((groupID & 1) == 0) {
        __nv_bfloat16* out_bf16 = reinterpret_cast<__nv_bfloat16*>(final_output);
        if (va) {
          size_t const tok_off = static_cast<size_t>(__ldg(packed_tok_id + slot_base + ta)) * H;
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + tok_off + r0),
                         __floats2bfloat162_rn(v00, p00));
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + tok_off + r1),
                         __floats2bfloat162_rn(v10, p10));
        }
        if (vb) {
          size_t const tok_off = static_cast<size_t>(__ldg(packed_tok_id + slot_base + tb)) * H;
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + tok_off + r0),
                         __floats2bfloat162_rn(v01, p01));
          red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out_bf16 + tok_off + r1),
                         __floats2bfloat162_rn(v11, p11));
        }
      }
    } else if constexpr (OUT_MODE == 1) {
      float* out_f32 = reinterpret_cast<float*>(final_output);
      if (va) {
        size_t const tok_off = static_cast<size_t>(__ldg(packed_tok_id + slot_base + ta)) * H;
        red_add_f32(out_f32 + tok_off + r0, v00);
        red_add_f32(out_f32 + tok_off + r1, v10);
      }
      if (vb) {
        size_t const tok_off = static_cast<size_t>(__ldg(packed_tok_id + slot_base + tb)) * H;
        red_add_f32(out_f32 + tok_off + r0, v01);
        red_add_f32(out_f32 + tok_off + r1, v11);
      }
    } else {
      if (va) {
        size_t const sl_off = static_cast<size_t>(slot_base + ta) * H;
        ws_slot_f32[sl_off + r0] = v00;
        ws_slot_f32[sl_off + r1] = v10;
      }
      if (vb) {
        size_t const sl_off = static_cast<size_t>(slot_base + tb) * H;
        ws_slot_f32[sl_off + r0] = v01;
        ws_slot_f32[sl_off + r1] = v11;
      }
    }
  }
}

template <int H, int I, int OUT_MODE, int GEMV_MAX_C, bool FUSE_FINALIZE = false, bool COMPACT_1D = false, int MAX_NTILES = 4>
__global__ void __launch_bounds__(128, (MAX_NTILES == 1 ? 6 : 4)) fc2_unified_2d_kernel(
    __nv_bfloat16 const* __restrict__ act_in,
    uint8_t const* __restrict__ w2_weight,
    uint8_t const* __restrict__ w2_sf_swizzled,
    float const* __restrict__ g2_alphas,
    float const* __restrict__ a2_scale_quant,
    int* __restrict__ ws_int,
    float const* __restrict__ packed_tok_w,
    void* __restrict__ final_output,
    float* __restrict__ ws_slot_f32,
    int M = 0) {
  constexpr int KP = I / 16;  // 40
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(H) * (I / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(H) * KP;

  pdl_wait();

  int const d_active = ws_int[OFF_CTRL];
  if constexpr (FUSE_FINALIZE) {
    if (d_active == 0) {
      if constexpr (COMPACT_1D) {
        if (static_cast<int>(blockIdx.x) < 40) {
          fc2_zero_out_tile64(reinterpret_cast<__nv_bfloat16*>(final_output), static_cast<int>(blockIdx.x), M);
        }
      } else {
        if (blockIdx.y == 0) {
          fc2_zero_out_tile64(reinterpret_cast<__nv_bfloat16*>(final_output), static_cast<int>(blockIdx.x), M);
        }
      }
      pdl_finish_cta();
      return;
    }
  }

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;

  int const total_tasks = COMPACT_1D ? (d_active * 40) : 1;
  int const task_start = COMPACT_1D ? static_cast<int>(blockIdx.x) : 0;
  int const task_step = COMPACT_1D ? static_cast<int>(gridDim.x) : 1;

  for (int task = task_start; task < total_tasks; task += task_step) {
    int const d = COMPACT_1D ? (task / 40) : static_cast<int>(blockIdx.y);
    int const n_tile = COMPACT_1D ? (task - d * 40) : static_cast<int>(blockIdx.x);
    if constexpr (!COMPACT_1D) {
      if (d >= d_active) {
        return;
      }
    }

    int const e = ws_int[OFF_ACT_E + d];
    if (e >= 0 && e < MAX_E) {
      int const row_start = ws_int[OFF_ROW_START + d];
      int const c_d = ws_int[OFF_ROW_CNT + d];
      float const g2_scale = g2_alphas[e] * a2_scale_quant[0];

      int const tile128 = n_tile >> 1;
      int const m1_pair = (n_tile & 1) << 1;

      bool ran_gemv = false;
      if constexpr (GEMV_MAX_C > 0) {
        if (c_d <= GEMV_MAX_C) {
          ran_gemv = true;
          int const sub_lane = lane & 3;
          int const row_in_warp = lane >> 2;  // 0..7
          int const p_odd = row_in_warp & 1;
          int const p = (warp << 3) + row_in_warp;  // 0..31
          int const row_a = tile128 * 128 + m1_pair * 32 + p;
          int const row_b = row_a + 32;

          uint4 const* qa_v4 = reinterpret_cast<uint4 const*>(
              w2_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row_a) * (I / 2));
          uint4 const* qb_v4 = qa_v4 + 32 * (I / 32);
          size_t const sf_off_a =
              static_cast<size_t>(tile128) * (128 * KP) + static_cast<size_t>(p) * 16 + m1_pair * 4;
          uint8_t const* sfa_ptr = w2_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_off_a;
          uint8_t const* sfb_ptr = sfa_ptr + 4;
          __nv_bfloat16 const* act_base = act_in + static_cast<size_t>(row_start) * I;

          if (c_d == 1) {
            int const toks[1] = {ws_int[OFF_PACK_TOK + row_start]};
            float const ws[1] = {g2_scale * packed_tok_w[row_start]};
            fc2_gemv_2row_bf16_compute<H, I, OUT_MODE, 1>(
                act_base, qa_v4, qb_v4, sfa_ptr, sfb_ptr, toks, ws, 1,
                row_a, row_b, row_start, p_odd, sub_lane, final_output, ws_slot_f32);
          } else {
            int const toks[2] = {ws_int[OFF_PACK_TOK + row_start], ws_int[OFF_PACK_TOK + row_start + 1]};
            float const ws[2] = {g2_scale * packed_tok_w[row_start], g2_scale * packed_tok_w[row_start + 1]};
            fc2_gemv_2row_bf16_compute<H, I, OUT_MODE, 2>(
                act_base, qa_v4, qb_v4, sfa_ptr, sfb_ptr, toks, ws, 2,
                row_a, row_b, row_start, p_odd, sub_lane, final_output, ws_slot_f32);
          }
        }
      }

      if (!ran_gemv) {
        int const cta_row_base = n_tile * 64;
        int const warp_row_off = warp * 16;
        int const row_base = cta_row_base + warp_row_off;
        int const groupID = lane >> 2;
        int const tid = lane & 3;
        int const my_k_half = tid & 1;
        int const my_local_r = warp_row_off + groupID + ((tid >= 2) ? 8 : 0);
        uint4 const* w_lane_ptr = reinterpret_cast<uint4 const*>(
            w2_weight + static_cast<size_t>(e) * W_EXP_STRIDE +
            static_cast<size_t>(cta_row_base + my_local_r) * (I / 2)) + my_k_half;
        int const m1_loc = m1_pair + (warp >> 1);
        int const p_loc = ((warp & 1) << 4) + groupID + ((tid >= 2) ? 8 : 0);
        uint32_t const* sf_lane_ptr = reinterpret_cast<uint32_t const*>(
            w2_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE +
            static_cast<size_t>(tile128) * (128 * KP)) + p_loc * 4 + m1_loc;
        uint32_t const* act_base_u32 =
            reinterpret_cast<uint32_t const*>(act_in + static_cast<size_t>(row_start) * I);
        int const* packed_tok_id = ws_int + OFF_PACK_TOK;

        if constexpr (MAX_NTILES == 1) {
          bool const use_cs = (c_d <= 8);
          for (int t0 = 0; t0 < c_d; t0 += 8) {
            int const c_cur = (c_d - t0) < 8 ? (c_d - t0) : 8;
            uint32_t const* ap = act_base_u32 + static_cast<size_t>(t0) * (I / 2);
            fc2_regdirect_r64_compute_chunk<H, I, OUT_MODE, 1>(
                w_lane_ptr, sf_lane_ptr, ap, packed_tok_id, packed_tok_w, g2_scale, use_cs,
                c_cur, row_base, row_start + t0, lane, final_output, ws_slot_f32);
          }
        } else {
          bool const use_cs = (c_d <= 32);
          for (int t0 = 0; t0 < c_d; t0 += 32) {
            int const c_cur = (c_d - t0) < 32 ? (c_d - t0) : 32;
            uint32_t const* ap = act_base_u32 + static_cast<size_t>(t0) * (I / 2);
            if (c_cur <= 8) {
              fc2_regdirect_r64_compute_chunk<H, I, OUT_MODE, 1>(
                  w_lane_ptr, sf_lane_ptr, ap, packed_tok_id, packed_tok_w, g2_scale, use_cs,
                  c_cur, row_base, row_start + t0, lane, final_output, ws_slot_f32);
            } else if (c_cur <= 16) {
              fc2_regdirect_r64_compute_chunk<H, I, OUT_MODE, 2>(
                  w_lane_ptr, sf_lane_ptr, ap, packed_tok_id, packed_tok_w, g2_scale, use_cs,
                  c_cur, row_base, row_start + t0, lane, final_output, ws_slot_f32);
            } else if (c_cur <= 24) {
              fc2_regdirect_r64_compute_chunk<H, I, OUT_MODE, 3>(
                  w_lane_ptr, sf_lane_ptr, ap, packed_tok_id, packed_tok_w, g2_scale, use_cs,
                  c_cur, row_base, row_start + t0, lane, final_output, ws_slot_f32);
            } else {
              fc2_regdirect_r64_compute_chunk<H, I, OUT_MODE, 4>(
                  w_lane_ptr, sf_lane_ptr, ap, packed_tok_id, packed_tok_w, g2_scale, use_cs,
                  c_cur, row_base, row_start + t0, lane, final_output, ws_slot_f32);
            }
          }
        }
      }
    }

    if constexpr (FUSE_FINALIZE && OUT_MODE == 2) {
      fc2_inline_finalize_tile64(
          ws_int, ws_slot_f32, reinterpret_cast<__nv_bfloat16*>(final_output), n_tile, d_active, M);
    }
    if constexpr (COMPACT_1D) __syncthreads();
  }
  pdl_finish_cta();
}

// ============================================================================
// M=1..4 Dedicated 0-SMEM 0-Barrier High-Occupancy BF16x2-FMA GEMV Kernels
//   Grid: dim3(80, max_d), Block: 128t -> 6-8 CTAs/SM, 1,128-1,504 CTAs/wave!
// ============================================================================

template <int H, int I, int OUT_MODE, bool M1_DIRECT, bool COMPACT_1D = false>
__global__ void __launch_bounds__(128, (OUT_MODE != 2 ? 5 : 6)) fc1_gemv_bf16_2d_kernel(
    __nv_bfloat16 const* __restrict__ x,
    int const* __restrict__ topk_ids_m1,
    uint8_t const* __restrict__ w13_weight,
    uint8_t const* __restrict__ w13_sf_swizzled,
    float const* __restrict__ g1_alphas,
    float const* __restrict__ a1_scale_quant,
    int const* __restrict__ ws_int,
    __nv_bfloat16* __restrict__ act_out,
    void* __restrict__ accum_output,
    int num_tokens,
    int num_experts) {
  constexpr int KP = H / 16;
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(2 * I) * (H / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(2 * I) * KP;

  pdl_wait();
  if constexpr (OUT_MODE != 2) {
    int const bid = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
    int const gsz = static_cast<int>(gridDim.x) * static_cast<int>(gridDim.y);
    zero_accum_output_subset<H, OUT_MODE>(accum_output, num_tokens, bid, gsz);
  }

  int const d_active = M1_DIRECT ? TOPK_FIXED : ws_int[OFF_CTRL];
  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const half = lane >> 4;
  int const sub_lane = lane & 15;

  int const total_tasks = COMPACT_1D ? (d_active * 80) : 1;
  int const task_start = COMPACT_1D ? static_cast<int>(blockIdx.x) : 0;
  int const task_step = COMPACT_1D ? static_cast<int>(gridDim.x) : 1;

  for (int task = task_start; task < total_tasks; task += task_step) {
    int const d = COMPACT_1D ? (task / 80) : static_cast<int>(blockIdx.y);
    int const n_tile = COMPACT_1D ? (task - d * 80) : static_cast<int>(blockIdx.x);
    if constexpr (!COMPACT_1D) {
      if (d >= d_active) {
        return;
      }
    }

    int const e = M1_DIRECT ? topk_ids_m1[d] : ws_int[OFF_ACT_E + d];
    if (e < 0 || e >= num_experts) {
      if constexpr (!COMPACT_1D) { return; }
      else continue;
    }
    int const row_start = M1_DIRECT ? d : ws_int[OFF_ROW_START + d];
    int const c_d = M1_DIRECT ? 1 : ws_int[OFF_ROW_CNT + d];

    int const tile128 = n_tile >> 4;
    int const p = ((n_tile & 15) << 1) + half;
    int const row = tile128 * 128 + warp * 32 + p;

    uint4 const* q_up_v4 = reinterpret_cast<uint4 const*>(
        w13_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row) * (H / 2));
    size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP) + p * 16 + warp * 4;
    uint8_t const* sf_up = w13_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off;
    float const g_scale = g1_alphas[e] * a1_scale_quant[0];

    if constexpr (M1_DIRECT) {
      int const toks[1] = {0};
      fc1_gemv_bf16_compute<H, I, 16, 1>(x, q_up_v4, sf_up, toks, 1, g_scale, row, row_start, sub_lane, act_out);
    } else if (c_d == 1) {
      int const toks[1] = {ws_int[OFF_PACK_TOK + row_start]};
      fc1_gemv_bf16_compute<H, I, 16, 1>(x, q_up_v4, sf_up, toks, 1, g_scale, row, row_start, sub_lane, act_out);
    } else if (c_d == 2) {
      int const toks[2] = {ws_int[OFF_PACK_TOK + row_start], ws_int[OFF_PACK_TOK + row_start + 1]};
      fc1_gemv_bf16_compute<H, I, 16, 2>(x, q_up_v4, sf_up, toks, 2, g_scale, row, row_start, sub_lane, act_out);
    } else {
      for (int t0 = 0; t0 < c_d; t0 += 4) {
        int const c_cur = (c_d - t0) < 4 ? (c_d - t0) : 4;
        int const toks[4] = {
            ws_int[OFF_PACK_TOK + row_start + t0 + 0],
            (1 < c_cur) ? ws_int[OFF_PACK_TOK + row_start + t0 + 1] : 0,
            (2 < c_cur) ? ws_int[OFF_PACK_TOK + row_start + t0 + 2] : 0,
            (3 < c_cur) ? ws_int[OFF_PACK_TOK + row_start + t0 + 3] : 0,
        };
        fc1_gemv_bf16_compute<H, I, 16, 4>(x, q_up_v4, sf_up, toks, c_cur, g_scale, row, row_start + t0, sub_lane, act_out);
      }
    }
  }
  pdl_finish_cta();
}

template <int H, int I, int OUT_MODE, bool M1_DIRECT, bool FUSE_FINALIZE = false, bool COMPACT_1D = false>
__global__ void __launch_bounds__(128, (OUT_MODE != 2 ? 4 : (COMPACT_1D ? 5 : 6))) fc2_gemv_bf16_2d_kernel(
    __nv_bfloat16 const* __restrict__ act_in,
    int const* __restrict__ topk_ids_m1,
    float const* __restrict__ topk_w_m1,
    uint8_t const* __restrict__ w2_weight,
    uint8_t const* __restrict__ w2_sf_swizzled,
    float const* __restrict__ g2_alphas,
    float const* __restrict__ a2_scale_quant,
    int* __restrict__ ws_int,
    float const* __restrict__ packed_tok_w,
    void* __restrict__ final_output,
    float* __restrict__ ws_slot_f32,
    int M = 0,
    int num_experts = MAX_E) {
  constexpr int KP = I / 16;
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(H) * (I / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(H) * KP;

  pdl_wait();

  int const d_active = M1_DIRECT ? TOPK_FIXED : ws_int[OFF_CTRL];
  if constexpr (FUSE_FINALIZE && !M1_DIRECT) {
    if (d_active == 0) {
      if constexpr (COMPACT_1D) {
        if (static_cast<int>(blockIdx.x) < 80) {
          fc2_zero_out_tile32(reinterpret_cast<__nv_bfloat16*>(final_output), static_cast<int>(blockIdx.x), M);
        }
      } else {
        if (blockIdx.y == 0) {
          fc2_zero_out_tile32(reinterpret_cast<__nv_bfloat16*>(final_output), static_cast<int>(blockIdx.x), M);
        }
      }
      pdl_finish_cta();
      return;
    }
  }

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const m1 = lane >> 3;
  int const p_odd = (lane >> 2) & 1;
  int const sub_lane = lane & 3;

  int const total_tasks = COMPACT_1D ? (d_active * 80) : 1;
  int const task_start = COMPACT_1D ? static_cast<int>(blockIdx.x) : 0;
  int const task_step = COMPACT_1D ? static_cast<int>(gridDim.x) : 1;

  for (int task = task_start; task < total_tasks; task += task_step) {
    int const d = COMPACT_1D ? (task / 80) : static_cast<int>(blockIdx.y);
    int const n_tile = COMPACT_1D ? (task - d * 80) : static_cast<int>(blockIdx.x);
    if constexpr (!COMPACT_1D) {
      if (d >= d_active) {
        return;
      }
    }

    int const e = M1_DIRECT ? topk_ids_m1[d] : ws_int[OFF_ACT_E + d];
    if (e >= 0 && e < num_experts) {
      int const row_start = M1_DIRECT ? d : ws_int[OFF_ROW_START + d];
      int const c_d = M1_DIRECT ? 1 : ws_int[OFF_ROW_CNT + d];
      float const g2_scale = g2_alphas[e] * a2_scale_quant[0];

      int const tile128 = n_tile >> 2;
      int const p = ((n_tile & 3) << 3) + (warp << 1) + p_odd;
      int const row = tile128 * 128 + m1 * 32 + p;

      uint4 const* q_v4 = reinterpret_cast<uint4 const*>(
          w2_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row) * (I / 2));
      size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP) + p * 16 + m1 * 4;
      uint8_t const* sf_ptr = w2_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off;
      __nv_bfloat16 const* act_base = act_in + static_cast<size_t>(row_start) * I;

      if constexpr (M1_DIRECT) {
        int const toks[1] = {0};
        float const ws[1] = {g2_scale * topk_w_m1[d]};
        fc2_gemv_1row_bf16_compute<H, I, OUT_MODE, 1>(
            act_base, q_v4, sf_ptr, toks, ws, 1, row, d, p_odd, sub_lane, final_output, ws_slot_f32);
      } else if (c_d == 1) {
        int const toks[1] = {ws_int[OFF_PACK_TOK + row_start]};
        float const ws[1] = {g2_scale * packed_tok_w[row_start]};
        fc2_gemv_1row_bf16_compute<H, I, OUT_MODE, 1>(
            act_base, q_v4, sf_ptr, toks, ws, 1, row, row_start, p_odd, sub_lane, final_output, ws_slot_f32);
      } else if (c_d == 2) {
        int const toks[2] = {ws_int[OFF_PACK_TOK + row_start], ws_int[OFF_PACK_TOK + row_start + 1]};
        float const ws[2] = {g2_scale * packed_tok_w[row_start], g2_scale * packed_tok_w[row_start + 1]};
        fc2_gemv_1row_bf16_compute<H, I, OUT_MODE, 2>(
            act_base, q_v4, sf_ptr, toks, ws, 2, row, row_start, p_odd, sub_lane, final_output, ws_slot_f32);
      } else {
        for (int t0 = 0; t0 < c_d; t0 += 4) {
          int const c_cur = (c_d - t0) < 4 ? (c_d - t0) : 4;
          int const toks[4] = {
              ws_int[OFF_PACK_TOK + row_start + t0 + 0],
              (1 < c_cur) ? ws_int[OFF_PACK_TOK + row_start + t0 + 1] : 0,
              (2 < c_cur) ? ws_int[OFF_PACK_TOK + row_start + t0 + 2] : 0,
              (3 < c_cur) ? ws_int[OFF_PACK_TOK + row_start + t0 + 3] : 0,
          };
          float const ws[4] = {
              g2_scale * packed_tok_w[row_start + t0 + 0],
              (1 < c_cur) ? g2_scale * packed_tok_w[row_start + t0 + 1] : 0.f,
              (2 < c_cur) ? g2_scale * packed_tok_w[row_start + t0 + 2] : 0.f,
              (3 < c_cur) ? g2_scale * packed_tok_w[row_start + t0 + 3] : 0.f,
          };
          fc2_gemv_1row_bf16_compute<H, I, OUT_MODE, 4>(
              act_base + static_cast<size_t>(t0) * I, q_v4, sf_ptr, toks, ws, c_cur,
              row, row_start + t0, p_odd, sub_lane, final_output, ws_slot_f32);
        }
      }
    }

    if constexpr (FUSE_FINALIZE && OUT_MODE == 2 && !M1_DIRECT) {
      fc2_inline_finalize_tile32(
          ws_int, ws_slot_f32, reinterpret_cast<__nv_bfloat16*>(final_output), n_tile, d_active, M);
    }
  }
  pdl_finish_cta();
}

// ============================================================================
// Epilogue Kernels: Zero-Barrier Deterministic FP32 Finalize & FP32->BF16 Cast
// ============================================================================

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
  pdl_finish_cta();
}

// Grid: dim3(20, M), Block: dim3(32) -> 20 warps/token, ZERO SMEM, ZERO barriers.
template <bool M1_DIRECT>
__global__ void __launch_bounds__(32, 16) finalize_det_f32_fast_kernel(
    float const* __restrict__ ws_slot_f32,
    int const* __restrict__ tok_slot_map,
    int const* __restrict__ topk_ids_m1,
    __nv_bfloat16* __restrict__ out_bf16,
    int num_experts) {
  pdl_wait();

  int const tok = M1_DIRECT ? 0 : static_cast<int>(blockIdx.y);
  int const col4 = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);  // 0..639

  int const lane = threadIdx.x;
  int my_sl = -1;
  if (lane < TOPK_FIXED) {
    if constexpr (M1_DIRECT) {
      int const e = topk_ids_m1[lane];
      my_sl = (e >= 0 && e < num_experts) ? lane : -1;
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
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
  }
  __nv_bfloat162 b01 = __floats2bfloat162_rn(sum.x, sum.y);
  __nv_bfloat162 b23 = __floats2bfloat162_rn(sum.z, sum.w);
  reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(tok) * H_FIXED)[col4] =
      make_uint2(*reinterpret_cast<uint32_t*>(&b01), *reinterpret_cast<uint32_t*>(&b23));

  pdl_finish_warp();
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
    TORCH_CHECK(err == cudaSuccess, "sm120_lowm_moe cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
    return;
  }
#endif
  kernel<<<grid, block, smem, stream>>>(args...);
}

template <int OUT_MODE>
void dispatch_v2_impl(
    __nv_bfloat16 const* x_ptr,
    int* ids_ptr,
    float* w_ptr,
    uint8_t const* w13_ptr,
    uint8_t const* sf13_ptr,
    float const* g1_ptr,
    float const* a1_ptr,
    uint8_t const* w2_ptr,
    uint8_t const* sf2_ptr,
    float const* g2_ptr,
    float const* a2_ptr,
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
    int num_experts,
    int variant,
    bool enable_pdl,
    cudaStream_t stream) {
  void* accum_ptr = (OUT_MODE == 1) ? static_cast<void*>(ws_f32_ptr) : static_cast<void*>(out_ptr);
  bool const has_vt = (vt_ptr != nullptr);
  bool const use_m1_direct =
      (variant == 0 || variant == 3 || variant == 4 || variant == 5 || variant == 55) && (M == 1) && !has_vt &&
      !((prune_tau > 0.f || oea_ptr != nullptr) && prune_min_rows <= 1 && prune_max_rows >= 1);

  if (use_m1_direct) {
    launch_pdl(
        fc1_gemv_bf16_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, true>,
        dim3(80, TOPK_FIXED), dim3(128), 0, stream, enable_pdl,
        x_ptr, ids_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, 1, num_experts);
    launch_pdl(
        fc2_gemv_bf16_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, true>,
        dim3(80, TOPK_FIXED), dim3(128), 0, stream, enable_pdl,
        ws_act_ptr, ids_ptr, w_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, 1, num_experts);
    if constexpr (OUT_MODE == 2) {
      launch_pdl(
          finalize_det_f32_fast_kernel<true>,
          dim3(20, 1), dim3(32), 0, stream, enable_pdl,
          ws_f32_ptr, ws_int_ptr + OFF_TOK_SLOT, ids_ptr, out_ptr, num_experts);
    } else if constexpr (OUT_MODE == 1) {
      int const n_pairs = (M * H_FIXED) / 2;
      launch_pdl(
          cast_f32_to_bf16_kernel,
          dim3((n_pairs + 255) / 256), dim3(256), 0, stream, enable_pdl,
          ws_f32_ptr, out_ptr, n_pairs);
    }
    return;
  }

  // Kernel 0: Exact VT + P2 + OEA + Q14 batch-consensus routing & 3-bucket LPT compaction
  launch_pdl(
      route_compact_kernel<OUT_MODE == 2, false>,
      dim3(1), dim3(512), 0, stream, enable_pdl,
      ids_ptr, w_ptr, M, num_experts, vt_ptr, vt_bs, oea_ptr,
      prune_tau, prune_min_rank, prune_min_rows, prune_max_rows,
      ws_int_ptr, ws_w_ptr);

  int const max_d = (M * TOPK_FIXED < num_experts) ? (M * TOPK_FIXED) : num_experts;
  bool fused_finalized = false;

  // Variants:
  //   0 / 55 (default auto, v2.6 unified adaptive):
  //       M <= 4   : 0-SMEM BF16x2 GEMV FC1 (80xD) + 0-SMEM BF16x2 GEMV FC2 (80xD)
  //       M = 5..24: Unified W8 FC1 (40xD, c<=2 GEMV / c>=3 TC) + Unified FC2 (40xD, c<=2 2-row GEMV / c>=3 R64 TC)
  //       M >= 25  : Unified W4 FC1 (40xD, c<=2 GEMV / c>=3 TC) + Unified FC2 (40xD, c<=2 2-row GEMV / c>=3 R64 TC)
  //   1: Always Unified W4 FC1 (c<=2 GEMV / c>=3 TC) + Unified FC2 (c<=2 GEMV / c>=3 TC)
  //   2: Pure TC control (GEMV_MAX_C=0: W8 for M<=24, W4 for M>=25 + Pure R64 TC FC2)
  //   3: M <= 4 GEMV FC1 + Unified FC2 (c<=2/c>=3); M >= 5 Unified W8 FC1 + Unified FC2
  //   4: Auto 2D + Inline Per-Tile Det Finalize inside FC2 (OUT_MODE==2, skips finalize_det launch!)
  //   5: Compact 1D Zero-Empty-CTA Grid + Inline Per-Tile Det Finalize inside FC2 (OUT_MODE==2)
  if (variant == 4 && OUT_MODE == 2) {
    if constexpr (OUT_MODE == 2) {
      fused_finalized = true;
      if (M <= 4) {
        launch_pdl(
            fc1_gemv_bf16_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, false, false>,
            dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
            x_ptr, ids_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M, num_experts);
        launch_pdl(
            fc2_gemv_bf16_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, false, true, false>,
            dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
            ws_act_ptr, ids_ptr, w_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M, num_experts);
      } else if (M <= 24) {
        launch_pdl(
            fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 8, OUT_MODE, 2, false>,
            dim3(40, max_d), dim3(256), 0, stream, enable_pdl,
            x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
        launch_pdl(
            fc2_unified_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, 2, true, false>,
            dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
            ws_act_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M);
      } else {
        launch_pdl(
            fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 4, OUT_MODE, 2, false>,
            dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
            x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
        launch_pdl(
            fc2_unified_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, 2, true, false>,
            dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
            ws_act_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M);
      }
    }
  } else if (variant == 5 && OUT_MODE == 2) {
    if constexpr (OUT_MODE == 2) {
      fused_finalized = true;
      if (M <= 4) {
        int const g80 = (max_d * 80 < 940) ? (max_d * 80) : 940;
        launch_pdl(
            fc1_gemv_bf16_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, false, true>,
            dim3(g80), dim3(128), 0, stream, enable_pdl,
            x_ptr, ids_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M, num_experts);
        launch_pdl(
            fc2_gemv_bf16_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, false, true, true>,
            dim3(g80), dim3(128), 0, stream, enable_pdl,
            ws_act_ptr, ids_ptr, w_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M, num_experts);
      } else if (M <= 24) {
        int const g40 = (max_d * 40 < 752) ? (max_d * 40) : 752;
        launch_pdl(
            fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 8, OUT_MODE, 2, true>,
            dim3(g40), dim3(256), 0, stream, enable_pdl,
            x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
        launch_pdl(
            fc2_unified_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, 2, true, true>,
            dim3(g40), dim3(128), 0, stream, enable_pdl,
            ws_act_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M);
      } else {
        int const g40 = (max_d * 40 < 752) ? (max_d * 40) : 752;
        launch_pdl(
            fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 4, OUT_MODE, 2, true>,
            dim3(g40), dim3(128), 0, stream, enable_pdl,
            x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
        launch_pdl(
            fc2_unified_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, 2, true, true>,
            dim3(g40), dim3(128), 0, stream, enable_pdl,
            ws_act_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M);
      }
    }
  } else if (variant == 0 || variant == 4 || variant == 5 || variant == 55) {
    if (M <= 4) {
      launch_pdl(
          fc1_gemv_bf16_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, false>,
          dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
          x_ptr, ids_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M, num_experts);
      launch_pdl(
          fc2_gemv_bf16_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, false>,
          dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
          ws_act_ptr, ids_ptr, w_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M, num_experts);
    } else if (M <= 8) {
      launch_pdl(
          fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 8, OUT_MODE, 2>,
          dim3(40, max_d), dim3(256), 0, stream, enable_pdl,
          x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
      launch_pdl(
          fc2_unified_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, 2, false, false, 1>,
          dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
          ws_act_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M);
    } else if (M <= 24) {
      launch_pdl(
          fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 8, OUT_MODE, 2>,
          dim3(40, max_d), dim3(256), 0, stream, enable_pdl,
          x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
      launch_pdl(
          fc2_unified_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, 2>,
          dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
          ws_act_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M);
    } else {
      launch_pdl(
          fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 4, OUT_MODE, 2>,
          dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
          x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
      launch_pdl(
          fc2_unified_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, 2>,
          dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
          ws_act_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M);
    }
  } else if (variant == 1) {
    launch_pdl(
        fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 4, OUT_MODE, 2>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
    launch_pdl(
        fc2_unified_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, 2>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        ws_act_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M);
  } else if (variant == 2) {
    if (M <= 24) {
      launch_pdl(
          fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 8, OUT_MODE, 0>,
          dim3(40, max_d), dim3(256), 0, stream, enable_pdl,
          x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
    } else {
      launch_pdl(
          fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 4, OUT_MODE, 0>,
          dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
          x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
    }
    launch_pdl(
        fc2_unified_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, 0>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        ws_act_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M);
  } else {
    if (M <= 4) {
      launch_pdl(
          fc1_gemv_bf16_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, false>,
          dim3(80, max_d), dim3(128), 0, stream, enable_pdl,
          x_ptr, ids_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M, num_experts);
    } else {
      launch_pdl(
          fc1_unified_wk_2d_kernel<H_FIXED, I_FIXED, 8, OUT_MODE, 2>,
          dim3(40, max_d), dim3(256), 0, stream, enable_pdl,
          x_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr, ws_int_ptr, ws_act_ptr, accum_ptr, M);
    }
    launch_pdl(
        fc2_unified_2d_kernel<H_FIXED, I_FIXED, OUT_MODE, 2>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        ws_act_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, accum_ptr, ws_f32_ptr, M);
  }

  // Kernel 3: Epilogue (skipped when FUSE_FINALIZE already finalized inline inside FC2!)
  if constexpr (OUT_MODE == 2) {
    if (!fused_finalized) {
      launch_pdl(
          finalize_det_f32_fast_kernel<false>,
          dim3(20, M), dim3(32), 0, stream, enable_pdl,
          ws_f32_ptr, ws_int_ptr + OFF_TOK_SLOT, ids_ptr, out_ptr, num_experts);
    }
  } else if constexpr (OUT_MODE == 1) {
    int const n_pairs = (M * H_FIXED) / 2;
    launch_pdl(
        cast_f32_to_bf16_kernel,
        dim3((n_pairs + 255) / 256), dim3(256), 0, stream, enable_pdl,
        ws_f32_ptr, out_ptr, n_pairs);
  }
}

void route_only(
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
  TORCH_CHECK(M >= 1 && M <= MAX_M_ROUTE, "M must be in [1, 128]");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int const* vt_ptr = (vt_lens.has_value() && vt_lens->defined()) ? vt_lens->data_ptr<int>() : nullptr;
  int const vt_bs = (vt_ptr != nullptr) ? static_cast<int>(vt_lens->numel()) : 0;
  int const* oea_ptr = (oea_k0.has_value() && oea_k0->defined()) ? oea_k0->data_ptr<int>() : nullptr;

  if (writeback_prune) {
    launch_pdl(
        route_compact_kernel<true, true>,
        dim3(1), dim3(512), 0, stream, enable_pdl,
        topk_ids.data_ptr<int>(),
        topk_weights.data_ptr<float>(),
        M,
        MAX_E,
        vt_ptr,
        vt_bs,
        oea_ptr,
        static_cast<float>(prune_tau),
        static_cast<int>(prune_min_rank),
        static_cast<int>(prune_min_rows),
        static_cast<int>(prune_max_rows),
        ws_int.data_ptr<int>(),
        ws_w.data_ptr<float>());
  } else {
    launch_pdl(
        route_compact_kernel<true, false>,
        dim3(1), dim3(512), 0, stream, enable_pdl,
        topk_ids.data_ptr<int>(),
        topk_weights.data_ptr<float>(),
        M,
        MAX_E,
        vt_ptr,
        vt_bs,
        oea_ptr,
        static_cast<float>(prune_tau),
        static_cast<int>(prune_min_rank),
        static_cast<int>(prune_min_rows),
        static_cast<int>(prune_max_rows),
        ws_int.data_ptr<int>(),
        ws_w.data_ptr<float>());
  }
}

void forward(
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
    int64_t out_mode,
    bool enable_pdl,
    bool check_inputs) {
  int const M = static_cast<int>(x.size(0));
  int const num_experts = static_cast<int>(w13_weight.size(0));
  if (check_inputs) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(M >= 1 && M <= MAX_M_ROUTE && x.size(1) == H_FIXED);
    TORCH_CHECK(num_experts >= 1 && num_experts <= MAX_E, "num_experts must be in [1, 512]");
    TORCH_CHECK(topk_ids.size(0) == M && topk_ids.size(1) == TOPK_FIXED && topk_ids.scalar_type() == torch::kInt32);
    TORCH_CHECK(topk_weights.size(0) == M && topk_weights.size(1) == TOPK_FIXED && topk_weights.scalar_type() == torch::kFloat32);
    TORCH_CHECK(output.size(0) == M && output.size(1) == H_FIXED && output.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(ws_int.numel() >= MIN_WS_INT_ELEMS && ws_int.scalar_type() == torch::kInt32);
    TORCH_CHECK(ws_w.numel() >= M * TOPK_FIXED && ws_w.scalar_type() == torch::kFloat32);
    TORCH_CHECK(ws_act.numel() >= static_cast<int64_t>(M) * TOPK_FIXED * I_FIXED && ws_act.scalar_type() == torch::kBFloat16);
    if (out_mode == 2) {
      TORCH_CHECK(ws_f32_out.numel() >= static_cast<int64_t>(M) * TOPK_FIXED * H_FIXED && ws_f32_out.scalar_type() == torch::kFloat32);
    } else if (out_mode == 1) {
      TORCH_CHECK(ws_f32_out.numel() >= static_cast<int64_t>(M) * H_FIXED && ws_f32_out.scalar_type() == torch::kFloat32);
    }
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int const* vt_ptr = (vt_lens.has_value() && vt_lens->defined()) ? vt_lens->data_ptr<int>() : nullptr;
  int const vt_bs = (vt_ptr != nullptr) ? static_cast<int>(vt_lens->numel()) : 0;
  int const* oea_ptr = (oea_k0.has_value() && oea_k0->defined()) ? oea_k0->data_ptr<int>() : nullptr;

  auto* x_ptr = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
  auto* ids_ptr = topk_ids.data_ptr<int>();
  auto* w_ptr = topk_weights.data_ptr<float>();
  auto* w13_ptr = reinterpret_cast<uint8_t const*>(w13_weight.data_ptr());
  auto* sf13_ptr = reinterpret_cast<uint8_t const*>(w13_sf_swizzled.data_ptr());
  auto* g1_ptr = g1_alphas.data_ptr<float>();
  auto* a1_ptr = a1_scale_quant.data_ptr<float>();
  auto* w2_ptr = reinterpret_cast<uint8_t const*>(w2_weight.data_ptr());
  auto* sf2_ptr = reinterpret_cast<uint8_t const*>(w2_sf_swizzled.data_ptr());
  auto* g2_ptr = g2_alphas.data_ptr<float>();
  auto* a2_ptr = a2_scale_quant.data_ptr<float>();
  auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>());
  auto* ws_int_ptr = ws_int.data_ptr<int>();
  auto* ws_w_ptr = ws_w.data_ptr<float>();
  auto* ws_act_ptr = reinterpret_cast<__nv_bfloat16*>(ws_act.data_ptr<at::BFloat16>());
  auto* ws_f32_ptr = ws_f32_out.data_ptr<float>();

  if (out_mode == 0) {
    dispatch_v2_impl<0>(
        x_ptr, ids_ptr, w_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr,
        w2_ptr, sf2_ptr, g2_ptr, a2_ptr, out_ptr, ws_int_ptr, ws_w_ptr,
        ws_act_ptr, ws_f32_ptr, vt_ptr, vt_bs, oea_ptr,
        static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
        static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
        M, num_experts, static_cast<int>(variant), enable_pdl, stream);
  } else if (out_mode == 1) {
    dispatch_v2_impl<1>(
        x_ptr, ids_ptr, w_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr,
        w2_ptr, sf2_ptr, g2_ptr, a2_ptr, out_ptr, ws_int_ptr, ws_w_ptr,
        ws_act_ptr, ws_f32_ptr, vt_ptr, vt_bs, oea_ptr,
        static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
        static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
        M, num_experts, static_cast<int>(variant), enable_pdl, stream);
  } else {
    dispatch_v2_impl<2>(
        x_ptr, ids_ptr, w_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr,
        w2_ptr, sf2_ptr, g2_ptr, a2_ptr, out_ptr, ws_int_ptr, ws_w_ptr,
        ws_act_ptr, ws_f32_ptr, vt_ptr, vt_bs, oea_ptr,
        static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
        static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
        M, num_experts, static_cast<int>(variant), enable_pdl, stream);
  }
}

}  // namespace hb_fp4moe

// ============================================================================
// b12x-Style Resident 1-Launch Persistent MoE (M = 1..8, 100% Bit-Exact FP32)
//   - Collapses 4 launches/layer -> 1 launch/layer (-144 launches/step)
//   - Zero empty early-exit CTAs (exact d_active * 80 task loop across resident CTAs)
//   - Software epoch grid barriers (CUDA Graph safe, auto-resetting)
//   - Explicit prefetch.global.L2 for next task weights + ld.global.cs L2 protection
// ============================================================================

namespace hb_fp4moe {

template <int H, int I>
__global__ void __launch_bounds__(128, 6) moe_persistent_m1_direct_kernel(
    __nv_bfloat16 const* __restrict__ x,
    int const* __restrict__ topk_ids_m1,
    float const* __restrict__ topk_w_m1,
    uint8_t const* __restrict__ w13_weight,
    uint8_t const* __restrict__ w13_sf_swizzled,
    float const* __restrict__ g1_alphas,
    float const* __restrict__ a1_scale_quant,
    uint8_t const* __restrict__ w2_weight,
    uint8_t const* __restrict__ w2_sf_swizzled,
    float const* __restrict__ g2_alphas,
    float const* __restrict__ a2_scale_quant,
    __nv_bfloat16* __restrict__ ws_act,
    float* __restrict__ ws_slot_f32,
    int* __restrict__ ws_barrier,  // [16]: (cnt0, ep0, cnt1, ep1, cnt2, ep2, ...)
    __nv_bfloat16* __restrict__ out_bf16) {
  constexpr int KP1 = H / 16;
  constexpr size_t W13_EXP_STRIDE = static_cast<size_t>(2 * I) * (H / 2);
  constexpr size_t SF13_EXP_STRIDE = static_cast<size_t>(2 * I) * KP1;
  constexpr int KP2 = I / 16;
  constexpr size_t W2_EXP_STRIDE = static_cast<size_t>(H) * (I / 2);
  constexpr size_t SF2_EXP_STRIDE = static_cast<size_t>(H) * KP2;

  int const bid = static_cast<int>(blockIdx.x);
  int const grid_sz = static_cast<int>(gridDim.x);
  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;

  pdl_wait();

  // Cache 10 active experts & router weights in SMEM once per CTA
  __shared__ int s_e[TOPK_FIXED];
  __shared__ float s_g1[TOPK_FIXED];
  __shared__ float s_g2w[TOPK_FIXED];
  if (tid < TOPK_FIXED) {
    int const e = topk_ids_m1[tid];
    bool const valid = (e >= 0 && e < MAX_E);
    s_e[tid] = valid ? e : -1;
    s_g1[tid] = valid ? (g1_alphas[e] * a1_scale_quant[0]) : 0.f;
    s_g2w[tid] = valid ? (g2_alphas[e] * a2_scale_quant[0] * topk_w_m1[tid]) : 0.f;
  }
  __syncthreads();

  // ---- Phase 1: FC1 (800 tasks = 10 experts x 80 tiles of 8 rows, 16 threads/row) ----
  {
    int const half = lane >> 4;
    int const sub_lane = lane & 15;
    constexpr int TOTAL_FC1 = TOPK_FIXED * 80;
    int const toks[1] = {0};
    for (int task = bid; task < TOTAL_FC1; task += grid_sz) {
      int const d = task / 80;
      int const n_tile = task - d * 80;
      int const e = s_e[d];
      // Prefetch next task's weight rows into L2 while computing current task
      int const nxt = task + grid_sz;
      if (nxt < TOTAL_FC1 && sub_lane == 0) {
        int const dn = nxt / 80;
        int const en = s_e[dn];
        if (en >= 0) {
          int const ntn = nxt - dn * 80;
          int const row_n = (ntn >> 4) * 128 + warp * 32 + (((ntn & 15) << 1) + half);
          uint8_t const* base_n = w13_weight + static_cast<size_t>(en) * W13_EXP_STRIDE +
                                  static_cast<size_t>(row_n) * (H / 2);
          prefetch_l2(base_n);
          prefetch_l2(base_n + static_cast<size_t>(I) * (H / 2));
        }
      }
      if (e >= 0) {
        int const tile128 = n_tile >> 4;
        int const p = ((n_tile & 15) << 1) + half;
        int const row = tile128 * 128 + warp * 32 + p;
        uint4 const* q_up_v4 = reinterpret_cast<uint4 const*>(
            w13_weight + static_cast<size_t>(e) * W13_EXP_STRIDE + static_cast<size_t>(row) * (H / 2));
        size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP1) + p * 16 + warp * 4;
        uint8_t const* sf_up = w13_sf_swizzled + static_cast<size_t>(e) * SF13_EXP_STRIDE + sf_row_off;
        fc1_gemv_bf16_compute<H, I, 16, 1>(
            x, q_up_v4, sf_up, toks, 1, s_g1[d], row, d, sub_lane, ws_act);
      }
    }
  }

  resident_grid_barrier(ws_barrier + 0, ws_barrier + 1, grid_sz);

  // ---- Phase 2: FC2 (800 tasks = 10 experts x 80 tiles of 32 rows, 4 threads/row) ----
  {
    int const m1 = lane >> 3;
    int const p_odd = (lane >> 2) & 1;
    int const sub_lane = lane & 3;
    constexpr int TOTAL_FC2 = TOPK_FIXED * 80;
    int const toks[1] = {0};
    for (int task = bid; task < TOTAL_FC2; task += grid_sz) {
      int const d = task / 80;
      int const n_tile = task - d * 80;
      int const e = s_e[d];
      int const nxt = task + grid_sz;
      if (nxt < TOTAL_FC2 && sub_lane == 0) {
        int const dn = nxt / 80;
        int const en = s_e[dn];
        if (en >= 0) {
          int const ntn = nxt - dn * 80;
          int const p_n = ((ntn & 3) << 3) + (warp << 1) + p_odd;
          int const row_n = (ntn >> 2) * 128 + m1 * 32 + p_n;
          prefetch_l2(w2_weight + static_cast<size_t>(en) * W2_EXP_STRIDE +
                      static_cast<size_t>(row_n) * (I / 2));
        }
      }
      if (e >= 0) {
        int const tile128 = n_tile >> 2;
        int const p = ((n_tile & 3) << 3) + (warp << 1) + p_odd;
        int const row = tile128 * 128 + m1 * 32 + p;
        uint4 const* q_v4 = reinterpret_cast<uint4 const*>(
            w2_weight + static_cast<size_t>(e) * W2_EXP_STRIDE + static_cast<size_t>(row) * (I / 2));
        size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP2) + p * 16 + m1 * 4;
        uint8_t const* sf_ptr = w2_sf_swizzled + static_cast<size_t>(e) * SF2_EXP_STRIDE + sf_row_off;
        __nv_bfloat16 const* act_base = ws_act + static_cast<size_t>(d) * I;
        float const ws[1] = {s_g2w[d]};
        fc2_gemv_1row_bf16_compute<H, I, 2, 1, true>(
            act_base, q_v4, sf_ptr, toks, ws, 1, row, d, p_odd, sub_lane, nullptr, ws_slot_f32);
      }
    }
  }

  resident_grid_barrier(ws_barrier + 2, ws_barrier + 3, grid_sz);

  // ---- Phase 3: Deterministic FP32 Finalize (20 warps = first 5 resident CTAs) ----
  {
    int const w_global = bid * 4 + warp;
    if (w_global < 20) {
      int const col4 = w_global * 32 + lane;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < TOPK_FIXED; ++k) {
        if (s_e[k] >= 0) {
          float4 const v = __ldcg(reinterpret_cast<float4 const*>(ws_slot_f32 + static_cast<size_t>(k) * H) + col4);
          sum.x += v.x;
          sum.y += v.y;
          sum.z += v.z;
          sum.w += v.w;
        }
      }
      __nv_bfloat162 b01 = __floats2bfloat162_rn(sum.x, sum.y);
      __nv_bfloat162 b23 = __floats2bfloat162_rn(sum.z, sum.w);
      reinterpret_cast<uint2*>(out_bf16)[col4] =
          make_uint2(*reinterpret_cast<uint32_t*>(&b01), *reinterpret_cast<uint32_t*>(&b23));
    }
  }

  pdl_finish_cta();
}

// Fast 128-thread Phase 0 routing for M <= 8 (100% bit-identical to route_compact_kernel!)
__device__ __forceinline__ void route_compact_m8_128t(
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
    float* __restrict__ packed_tok_w_out,
    int* s_ids,
    float* s_w,
    uint32_t* s_u_offsets,
    int* s_cnt,
    int* s_write_cursor,
    uint32_t* s_warp_bkt,
    int* s_warp_rows) {
  int* active_experts_out = ws_int + OFF_ACT_E;
  int* expert_row_start_out = ws_int + OFF_ROW_START;
  int* expert_row_count_out = ws_int + OFF_ROW_CNT;
  int* packed_tok_id_out = ws_int + OFF_PACK_TOK;
  int* tok_slot_map_out = ws_int + OFF_TOK_SLOT;

  int const tid = static_cast<int>(threadIdx.x);  // 0..127
  int const active_rows = moe_vt_active_rows(num_tokens, vt_lens, vt_batch_size);
  int const total_routes = num_tokens * TOPK_FIXED;  // <= 80
  bool const do_prune = ((prune_tau > 0.f || oea_k0 != nullptr) && active_rows >= prune_min_rows && active_rows <= prune_max_rows);

  if (tid < total_routes) {
    int const row = tid / TOPK_FIXED;
    bool const active_row = moe_vt_is_active_row(row, num_tokens, vt_lens, vt_batch_size);
    int e = active_row ? topk_ids[tid] : -1;
    float w = active_row ? topk_weights[tid] : 0.f;
    if (e < 0 || e >= MAX_E) e = -1;
    s_ids[tid] = e;
    s_w[tid] = w;
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int const e = tid * 4 + k;
    s_u_offsets[e] = 0u;
    s_cnt[e] = 0;
  }
  __syncthreads();

  if (do_prune) {
    int const word0 = oea_k0 ? oea_k0[0] : 0;
    int const word1 = oea_k0 ? oea_k0[1] : 0;
    int const k0 = word0 & 0xFFFF;
    int const theta_q14 = (word0 >> 16) & 0xFFFF;
    int const oea_min_rows = word1 & 0xFFFF;
    int const cons_min_cnt = ((word1 >> 16) & 0xFFFF) > 0 ? ((word1 >> 16) & 0xFFFF) : 2;
    bool const oea_applied = (k0 > 0 && k0 < TOPK_FIXED && active_rows >= oea_min_rows);

    if (tid < total_routes) {
      int const key = s_ids[tid];
      if (key >= 0) {
        if (oea_applied) {
          int const row = tid / TOPK_FIXED;
          int const my_i = tid - row * TOPK_FIXED;
          int const base = row * TOPK_FIXED;
          float const my_w = s_w[tid];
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

    if (tid < total_routes) {
      int const key = s_ids[tid];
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
          float const my_w = s_w[tid];
          if (s_u_offsets[key] == 1u && my_w < prune_tau) {
            int const row = tid / TOPK_FIXED;
            int const my_i = tid - row * TOPK_FIXED;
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
        else s_ids[tid] = -1;
      }
    }
  } else {
    if (tid < total_routes) {
      int const e = s_ids[tid];
      if (e >= 0) atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  // 4-warp inclusive scan over 512 experts (4 contiguous experts/thread)
  int my_cnt[4];
  uint32_t my_bkt[4];
  uint32_t sum_bkt = 0u;
  int sum_row = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int const c = s_cnt[tid * 4 + k];
    uint32_t const bk = (c >= 9) ? (1u << 20) : ((c >= 3) ? (1u << 10) : ((c > 0) ? 1u : 0u));
    my_cnt[k] = c;
    my_bkt[k] = bk;
    sum_bkt += bk;
    sum_row += c;
  }

  int const lane = tid & 31;
  int const warp = tid >> 5;
  uint32_t bkt_scan = sum_bkt;
  int row_scan = sum_row;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    uint32_t b = __shfl_up_sync(0xffffffffu, bkt_scan, off);
    int r = __shfl_up_sync(0xffffffffu, row_scan, off);
    if (lane >= off) { bkt_scan += b; row_scan += r; }
  }
  if (lane == 31) { s_warp_bkt[warp] = bkt_scan; s_warp_rows[warp] = row_scan; }
  __syncthreads();

  if (warp == 0) {
    uint32_t wb = (lane < 4) ? s_warp_bkt[lane] : 0u;
    int wr = (lane < 4) ? s_warp_rows[lane] : 0;
    uint32_t b1 = __shfl_up_sync(0xffffffffu, wb, 1);
    int r1 = __shfl_up_sync(0xffffffffu, wr, 1);
    if (lane >= 1) { wb += b1; wr += r1; }
    uint32_t b2 = __shfl_up_sync(0xffffffffu, wb, 2);
    int r2 = __shfl_up_sync(0xffffffffu, wr, 2);
    if (lane >= 2) { wb += b2; wr += r2; }
    if (lane < 4) { s_warp_bkt[lane] = wb; s_warp_rows[lane] = wr; }
  }
  __syncthreads();

  uint32_t const total_bkt = s_warp_bkt[3];
  int const total_b0 = static_cast<int>((total_bkt >> 20) & 0x3FFu);
  int const total_b1 = static_cast<int>((total_bkt >> 10) & 0x3FFu);
  int const total_b2 = static_cast<int>(total_bkt & 0x3FFu);

  uint32_t bkt_excl = ((warp > 0) ? s_warp_bkt[warp - 1] : 0u) + bkt_scan - sum_bkt;
  int row_excl = ((warp > 0) ? s_warp_rows[warp - 1] : 0) + row_scan - sum_row;

#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int const e = tid * 4 + k;
    int const c = my_cnt[k];
    s_write_cursor[e] = row_excl;
    if (c > 0) {
      int d_idx;
      if (c >= 9) d_idx = static_cast<int>((bkt_excl >> 20) & 0x3FFu);
      else if (c >= 3) d_idx = total_b0 + static_cast<int>((bkt_excl >> 10) & 0x3FFu);
      else d_idx = total_b0 + total_b1 + static_cast<int>(bkt_excl & 0x3FFu);
      active_experts_out[d_idx] = e;
      expert_row_start_out[d_idx] = row_excl;
      expert_row_count_out[d_idx] = c;
    }
    bkt_excl += my_bkt[k];
    row_excl += c;
  }
  if (tid == 127) {
    ws_int[OFF_CTRL] = total_b0 + total_b1 + total_b2;
    ws_int[OFF_D_TC] = total_b0 + total_b1;
  }
  __syncthreads();

  if (tid < total_routes) {
    int const e = s_ids[tid];
    if (e >= 0) {
      int const slot = atomicAdd(&s_write_cursor[e], 1);
      packed_tok_id_out[slot] = tid / TOPK_FIXED;
      packed_tok_w_out[slot] = s_w[tid];
      tok_slot_map_out[tid] = slot;
    } else {
      tok_slot_map_out[tid] = -1;
    }
  }
}

template <int H, int I>
__global__ void __launch_bounds__(128, 4) moe_persistent_m8_kernel(
    __nv_bfloat16 const* __restrict__ x,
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
    uint8_t const* __restrict__ w13_weight,
    uint8_t const* __restrict__ w13_sf_swizzled,
    float const* __restrict__ g1_alphas,
    float const* __restrict__ a1_scale_quant,
    uint8_t const* __restrict__ w2_weight,
    uint8_t const* __restrict__ w2_sf_swizzled,
    float const* __restrict__ g2_alphas,
    float const* __restrict__ a2_scale_quant,
    int* __restrict__ ws_int,
    float* __restrict__ ws_w,
    __nv_bfloat16* __restrict__ ws_act,
    float* __restrict__ ws_slot_f32,
    int* __restrict__ ws_barrier,  // [16]: 3 epoch barrier (cnt, epoch) pairs
    __nv_bfloat16* __restrict__ out_bf16) {
  constexpr int KP1 = H / 16;
  constexpr size_t W13_EXP_STRIDE = static_cast<size_t>(2 * I) * (H / 2);
  constexpr size_t SF13_EXP_STRIDE = static_cast<size_t>(2 * I) * KP1;
  constexpr int KP2 = I / 16;
  constexpr size_t W2_EXP_STRIDE = static_cast<size_t>(H) * (I / 2);
  constexpr size_t SF2_EXP_STRIDE = static_cast<size_t>(H) * KP2;

  __shared__ int s_ids[8 * TOPK_FIXED];
  __shared__ float s_w[8 * TOPK_FIXED];
  __shared__ uint32_t s_u_offsets[MAX_E];
  __shared__ int s_cnt[MAX_E];
  __shared__ int s_write_cursor[MAX_E];
  __shared__ uint32_t s_warp_bkt[4];
  __shared__ int s_warp_rows[4];

  int const bid = static_cast<int>(blockIdx.x);
  int const grid_sz = static_cast<int>(gridDim.x);
  int const tid = static_cast<int>(threadIdx.x);
  int const warp = tid >> 5;
  int const lane = tid & 31;

  pdl_wait();

  // ---- Phase 0: CTA 0 runs exact VT+P2+OEA+Q14 routing while others pre-arrive on bar[0] ----
  if (bid == 0) {
    route_compact_m8_128t(
        topk_ids, topk_weights, num_tokens, vt_lens, vt_batch_size, oea_k0,
        prune_tau, prune_min_rank, prune_min_rows, prune_max_rows,
        ws_int, ws_w, s_ids, s_w, s_u_offsets, s_cnt, s_write_cursor, s_warp_bkt, s_warp_rows);
  }
  resident_grid_barrier(ws_barrier + 0, ws_barrier + 1, grid_sz);

  int const d_active = __ldcg(ws_int + OFF_CTRL);
  float const a1_q = a1_scale_quant[0];
  float const a2_q = a2_scale_quant[0];

  // ---- Phase 1: FC1 (d_active * 80 tasks, 0-SMEM BF16x2 GEMV, single-pass up to c_d=8!) ----
  if (d_active > 0) {
    int const half = lane >> 4;
    int const sub_lane = lane & 15;
    int const total_fc1 = d_active * 80;
    for (int task = bid; task < total_fc1; task += grid_sz) {
      int const d = task / 80;
      int const n_tile = task - d * 80;
      int const e = __ldcg(ws_int + OFF_ACT_E + d);
      int const nxt = task + grid_sz;
      if (nxt < total_fc1 && sub_lane == 0) {
        int const dn = nxt / 80;
        int const en = __ldcg(ws_int + OFF_ACT_E + dn);
        if (en >= 0 && en < MAX_E) {
          int const ntn = nxt - dn * 80;
          int const row_n = (ntn >> 4) * 128 + warp * 32 + (((ntn & 15) << 1) + half);
          uint8_t const* base_n = w13_weight + static_cast<size_t>(en) * W13_EXP_STRIDE +
                                  static_cast<size_t>(row_n) * (H / 2);
          prefetch_l2(base_n);
          prefetch_l2(base_n + static_cast<size_t>(I) * (H / 2));
        }
      }
      if (e < 0 || e >= MAX_E) continue;
      int const row_start = __ldcg(ws_int + OFF_ROW_START + d);
      int const c_d = __ldcg(ws_int + OFF_ROW_CNT + d);
      int const tile128 = n_tile >> 4;
      int const p = ((n_tile & 15) << 1) + half;
      int const row = tile128 * 128 + warp * 32 + p;

      uint4 const* q_up_v4 = reinterpret_cast<uint4 const*>(
          w13_weight + static_cast<size_t>(e) * W13_EXP_STRIDE + static_cast<size_t>(row) * (H / 2));
      size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP1) + p * 16 + warp * 4;
      uint8_t const* sf_up = w13_sf_swizzled + static_cast<size_t>(e) * SF13_EXP_STRIDE + sf_row_off;
      float const g_scale = g1_alphas[e] * a1_q;

      if (c_d == 1) {
        int const toks[1] = {__ldcg(ws_int + OFF_PACK_TOK + row_start)};
        fc1_gemv_bf16_compute<H, I, 16, 1>(x, q_up_v4, sf_up, toks, 1, g_scale, row, row_start, sub_lane, ws_act);
      } else if (c_d == 2) {
        int const toks[2] = {__ldcg(ws_int + OFF_PACK_TOK + row_start), __ldcg(ws_int + OFF_PACK_TOK + row_start + 1)};
        fc1_gemv_bf16_compute<H, I, 16, 2>(x, q_up_v4, sf_up, toks, 2, g_scale, row, row_start, sub_lane, ws_act);
      } else if (c_d <= 4) {
        int const toks[4] = {
            __ldcg(ws_int + OFF_PACK_TOK + row_start + 0),
            __ldcg(ws_int + OFF_PACK_TOK + row_start + 1),
            __ldcg(ws_int + OFF_PACK_TOK + row_start + 2),
            (3 < c_d) ? __ldcg(ws_int + OFF_PACK_TOK + row_start + 3) : 0,
        };
        fc1_gemv_bf16_compute<H, I, 16, 4>(x, q_up_v4, sf_up, toks, c_d, g_scale, row, row_start, sub_lane, ws_act);
      } else {
        for (int t0 = 0; t0 < c_d; t0 += 4) {
          int const c_cur = (c_d - t0) < 4 ? (c_d - t0) : 4;
          int const toks[4] = {
              __ldcg(ws_int + OFF_PACK_TOK + row_start + t0 + 0),
              (1 < c_cur) ? __ldcg(ws_int + OFF_PACK_TOK + row_start + t0 + 1) : 0,
              (2 < c_cur) ? __ldcg(ws_int + OFF_PACK_TOK + row_start + t0 + 2) : 0,
              (3 < c_cur) ? __ldcg(ws_int + OFF_PACK_TOK + row_start + t0 + 3) : 0,
          };
          fc1_gemv_bf16_compute<H, I, 16, 4>(
              x, q_up_v4, sf_up, toks, c_cur, g_scale, row, row_start + t0, sub_lane, ws_act);
        }
      }
    }
  }

  resident_grid_barrier(ws_barrier + 2, ws_barrier + 3, grid_sz);

  // ---- Phase 2: FC2 (d_active * 80 tasks, 0-SMEM BF16x2 GEMV, L2-coherent act read!) ----
  if (d_active > 0) {
    int const m1 = lane >> 3;
    int const p_odd = (lane >> 2) & 1;
    int const sub_lane = lane & 3;
    int const total_fc2 = d_active * 80;
    for (int task = bid; task < total_fc2; task += grid_sz) {
      int const d = task / 80;
      int const n_tile = task - d * 80;
      int const e = __ldcg(ws_int + OFF_ACT_E + d);
      int const nxt = task + grid_sz;
      if (nxt < total_fc2 && sub_lane == 0) {
        int const dn = nxt / 80;
        int const en = __ldcg(ws_int + OFF_ACT_E + dn);
        if (en >= 0 && en < MAX_E) {
          int const ntn = nxt - dn * 80;
          int const p_n = ((ntn & 3) << 3) + (warp << 1) + p_odd;
          int const row_n = (ntn >> 2) * 128 + m1 * 32 + p_n;
          prefetch_l2(w2_weight + static_cast<size_t>(en) * W2_EXP_STRIDE +
                      static_cast<size_t>(row_n) * (I / 2));
        }
      }
      if (e < 0 || e >= MAX_E) continue;
      int const row_start = __ldcg(ws_int + OFF_ROW_START + d);
      int const c_d = __ldcg(ws_int + OFF_ROW_CNT + d);
      float const g2_scale = g2_alphas[e] * a2_q;

      int const tile128 = n_tile >> 2;
      int const p = ((n_tile & 3) << 3) + (warp << 1) + p_odd;
      int const row = tile128 * 128 + m1 * 32 + p;

      uint4 const* q_v4 = reinterpret_cast<uint4 const*>(
          w2_weight + static_cast<size_t>(e) * W2_EXP_STRIDE + static_cast<size_t>(row) * (I / 2));
      size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP2) + p * 16 + m1 * 4;
      uint8_t const* sf_ptr = w2_sf_swizzled + static_cast<size_t>(e) * SF2_EXP_STRIDE + sf_row_off;
      __nv_bfloat16 const* act_base = ws_act + static_cast<size_t>(row_start) * I;

      if (c_d == 1) {
        int const toks[1] = {0};
        float const ws[1] = {g2_scale * __ldcg(ws_w + row_start)};
        fc2_gemv_1row_bf16_compute<H, I, 2, 1, true>(
            act_base, q_v4, sf_ptr, toks, ws, 1, row, row_start, p_odd, sub_lane, nullptr, ws_slot_f32);
      } else if (c_d == 2) {
        int const toks[2] = {0, 0};
        float const ws[2] = {g2_scale * __ldcg(ws_w + row_start), g2_scale * __ldcg(ws_w + row_start + 1)};
        fc2_gemv_1row_bf16_compute<H, I, 2, 2, true>(
            act_base, q_v4, sf_ptr, toks, ws, 2, row, row_start, p_odd, sub_lane, nullptr, ws_slot_f32);
      } else if (c_d <= 4) {
        int const toks[4] = {0, 0, 0, 0};
        float const ws[4] = {
            g2_scale * __ldcg(ws_w + row_start + 0),
            g2_scale * __ldcg(ws_w + row_start + 1),
            g2_scale * __ldcg(ws_w + row_start + 2),
            (3 < c_d) ? (g2_scale * __ldcg(ws_w + row_start + 3)) : 0.f,
        };
        fc2_gemv_1row_bf16_compute<H, I, 2, 4, true>(
            act_base, q_v4, sf_ptr, toks, ws, c_d, row, row_start, p_odd, sub_lane, nullptr, ws_slot_f32);
      } else {
        for (int t0 = 0; t0 < c_d; t0 += 4) {
          int const c_cur = (c_d - t0) < 4 ? (c_d - t0) : 4;
          int const toks[4] = {0, 0, 0, 0};
          float const ws[4] = {
              g2_scale * __ldcg(ws_w + row_start + t0 + 0),
              (1 < c_cur) ? (g2_scale * __ldcg(ws_w + row_start + t0 + 1)) : 0.f,
              (2 < c_cur) ? (g2_scale * __ldcg(ws_w + row_start + t0 + 2)) : 0.f,
              (3 < c_cur) ? (g2_scale * __ldcg(ws_w + row_start + t0 + 3)) : 0.f,
          };
          fc2_gemv_1row_bf16_compute<H, I, 2, 4, true>(
              act_base + static_cast<size_t>(t0) * I, q_v4, sf_ptr, toks, ws, c_cur,
              row, row_start + t0, p_odd, sub_lane, nullptr, ws_slot_f32);
        }
      }
    }
  }

  resident_grid_barrier(ws_barrier + 4, ws_barrier + 5, grid_sz);

  // ---- Phase 3: Zero-Atomic Deterministic FP32 Finalize (M * 20 warps) ----
  {
    int const total_fin_warps = num_tokens * 20;
    int const* tok_slot_map = ws_int + OFF_TOK_SLOT;
    for (int w_global = bid * 4 + warp; w_global < total_fin_warps; w_global += grid_sz * 4) {
      int const tok = w_global / 20;
      int const col_tile = w_global - tok * 20;
      int const col4 = col_tile * 32 + lane;
      int const my_sl = (lane < TOPK_FIXED) ? __ldcg(tok_slot_map + tok * TOPK_FIXED + lane) : -1;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < TOPK_FIXED; ++k) {
        int const sl = __shfl_sync(0xffffffffu, my_sl, k);
        if (sl >= 0) {
          float4 const v = __ldcg(reinterpret_cast<float4 const*>(ws_slot_f32 + static_cast<size_t>(sl) * H) + col4);
          sum.x += v.x;
          sum.y += v.y;
          sum.z += v.z;
          sum.w += v.w;
        }
      }
      __nv_bfloat162 b01 = __floats2bfloat162_rn(sum.x, sum.y);
      __nv_bfloat162 b23 = __floats2bfloat162_rn(sum.z, sum.w);
      reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(tok) * H)[col4] =
          make_uint2(*reinterpret_cast<uint32_t*>(&b01), *reinterpret_cast<uint32_t*>(&b23));
    }
  }

  pdl_finish_cta();
}

// ============================================================================
// SM120 Native FP4xFP4 Block-Scaled Tensor Core (OMMA.SF.16864) MoE v3
//   (SM120 verified: -0.29..-1.05ms/48L on Zipfian M=16..64, det20=True,
//    4.4x lower heavy-tail outlier error via per-token dynamic global scale)
// ============================================================================

template <int H, bool USE_DYN_GS>
__global__ void __launch_bounds__(160, 8) quant_x_nvfp4_v3_kernel(
    __nv_bfloat16 const* __restrict__ x,
    float const* __restrict__ a1_scale_quant,
    int const* __restrict__ ws_int,
    uint32_t* __restrict__ x_fp4_u32,
    uint8_t* __restrict__ x_sf_u8,
    float* __restrict__ x_inv_gs) {
  constexpr int N_BLKS = H / 16;  // 160
  int const tok = static_cast<int>(blockIdx.x);
  int const blk = static_cast<int>(threadIdx.x);

  pdl_wait();
  // Zero-cost early exit when all experts have c_d <= 2 (no TC experts active!)
  if (ws_int != nullptr && ws_int[OFF_D_TC] == 0) {
    return;
  }

  uint4 const* x_row_v4 = reinterpret_cast<uint4 const*>(x + static_cast<size_t>(tok) * H);
  uint4 const v0 = __ldg(x_row_v4 + blk * 2 + 0);
  uint4 const v1 = __ldg(x_row_v4 + blk * 2 + 1);

  float2 const p0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v0.x));
  float2 const p1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v0.y));
  float2 const p2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v0.z));
  float2 const p3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v0.w));
  float2 const p4 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v1.x));
  float2 const p5 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v1.y));
  float2 const p6 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v1.z));
  float2 const p7 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&v1.w));

  float amax = fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y)));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y))));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p4.x), fabsf(p4.y)), fmaxf(fabsf(p5.x), fabsf(p5.y))));
  amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p6.x), fabsf(p6.y)), fmaxf(fabsf(p7.x), fabsf(p7.y))));

  float tok_gs;
  if constexpr (USE_DYN_GS) {
    __shared__ float s_wmax[5];
    float wm = amax;
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 16));
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 8));
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    if ((blk & 31) == 0) s_wmax[blk >> 5] = wm;
    __syncthreads();
    float tmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(fmaxf(s_wmax[2], s_wmax[3]), s_wmax[4]));
    tmax = fmaxf(tmax, 1e-6f);
    tok_gs = (448.0f * 6.0f) / tmax;
    if (blk == 0) x_inv_gs[tok] = tmax * (1.0f / (448.0f * 6.0f));
  } else {
    tok_gs = a1_scale_quant[0];
    if (blk == 0) x_inv_gs[tok] = 1.0f / tok_gs;
  }

  uint8_t const sf_u8 = f32_to_ue4m3((amax * (1.0f / 6.0f)) * tok_gs);
  float const sf_val = ue4m3_to_f32(sf_u8);
  float const inv = (sf_val > 0.f) ? (tok_gs / sf_val) : 0.f;

  uint32_t const q_lo = pack_f32x8_to_e2m1x8(
      p0.x * inv, p0.y * inv, p1.x * inv, p1.y * inv,
      p2.x * inv, p2.y * inv, p3.x * inv, p3.y * inv);
  uint32_t const q_hi = pack_f32x8_to_e2m1x8(
      p4.x * inv, p4.y * inv, p5.x * inv, p5.y * inv,
      p6.x * inv, p6.y * inv, p7.x * inv, p7.y * inv);

  reinterpret_cast<uint2*>(x_fp4_u32 + static_cast<size_t>(tok) * (H / 8))[blk] = make_uint2(q_lo, q_hi);
  x_sf_u8[static_cast<size_t>(tok) * N_BLKS + blk] = sf_u8;

  pdl_finish_cta();
}

template <int H, int I, int NTILES>
__device__ __forceinline__ void fc1_fp4tc_v3_run_chunk(
    uint32_t const* __restrict__ x_fp4_u32,
    uint32_t const* __restrict__ x_sf_u32,
    float const* __restrict__ x_inv_gs,
    uint4 const* __restrict__ w_up_ld_ptr,
    uint32_t const* __restrict__ sf_up_ptr,
    int const* __restrict__ s_tok,
    int c_cur,
    float g1_scale_w,
    float a2_gs,
    int row_base,
    int slot_base,
    int warp,
    int lane,
    int ld_r,
    int ld_c,
    uint4 (*s_w)[16][9],
    float (*smem_red)[2][32][16],
    uint32_t* __restrict__ ws_act_fp4_u32,
    uint8_t* __restrict__ ws_act_sf_u8) {
  constexpr int WARPS_K = 4;
  constexpr int K_ITERS = (H / 64) / WARPS_K;  // 10
  constexpr int Q_STEP = WARPS_K * 2;          // 8 uint4
  constexpr int SF_STRIDE = WARPS_K * 128;     // 512 uint32
  constexpr int W_HALF_U4 = (I * (H / 2)) / 16;
  constexpr int SF_HALF_U32 = (I * (H / 16)) / 4;
  constexpr int X_FP4_STRIDE = H / 8;
  constexpr int X_SF_STRIDE = H / 64;

  int const groupID = lane >> 2;
  int const tid = lane & 3;

  int x_fp4_off[NTILES];
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    int const t_idx = nt * 8 + groupID;
    x_fp4_off[nt] = (t_idx < c_cur) ? (s_tok[t_idx] * X_FP4_STRIDE) : -1;
  }
  int const sfb_t_idx = tid * 8 + groupID;
  int const sfb_off = (sfb_t_idx < c_cur) ? (s_tok[sfb_t_idx] * X_SF_STRIDE) : -1;

  float acc_up[NTILES * 4];
  float acc_gt[NTILES * 4];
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

    int const w_c0 = warp * 2;
    int const w_c1 = w_c0 + 1;
    uint32_t const au0 = reinterpret_cast<uint32_t const*>(&s_w[0][groupID][w_c0])[tid];
    uint32_t const au1 = reinterpret_cast<uint32_t const*>(&s_w[0][groupID + 8][w_c0])[tid];
    uint32_t const au2 = reinterpret_cast<uint32_t const*>(&s_w[0][groupID][w_c1])[tid];
    uint32_t const au3 = reinterpret_cast<uint32_t const*>(&s_w[0][groupID + 8][w_c1])[tid];

    uint32_t const ag0 = reinterpret_cast<uint32_t const*>(&s_w[1][groupID][w_c0])[tid];
    uint32_t const ag1 = reinterpret_cast<uint32_t const*>(&s_w[1][groupID + 8][w_c0])[tid];
    uint32_t const ag2 = reinterpret_cast<uint32_t const*>(&s_w[1][groupID][w_c1])[tid];
    uint32_t const ag3 = reinterpret_cast<uint32_t const*>(&s_w[1][groupID + 8][w_c1])[tid];

    int const k_slice = it * WARPS_K + warp;
    int const k_u32 = k_slice * 8;
    uint32_t const sfb = (sfb_off >= 0) ? __ldg(x_sf_u32 + sfb_off + k_slice) : 0u;

    {
      uint32_t const b0 = (x_fp4_off[0] >= 0) ? __ldg(x_fp4_u32 + x_fp4_off[0] + k_u32 + tid) : 0u;
      uint32_t const b1 = (x_fp4_off[0] >= 0) ? __ldg(x_fp4_u32 + x_fp4_off[0] + k_u32 + 4 + tid) : 0u;
      mma_m16n8k64_nvf4_f32<0>(acc_up[0], acc_up[1], acc_up[2], acc_up[3], au0, au1, au2, au3, b0, b1, sfu_cur, sfb);
      mma_m16n8k64_nvf4_f32<0>(acc_gt[0], acc_gt[1], acc_gt[2], acc_gt[3], ag0, ag1, ag2, ag3, b0, b1, sfg_cur, sfb);
    }
    if constexpr (NTILES >= 2) {
      uint32_t const b0 = (x_fp4_off[1] >= 0) ? __ldg(x_fp4_u32 + x_fp4_off[1] + k_u32 + tid) : 0u;
      uint32_t const b1 = (x_fp4_off[1] >= 0) ? __ldg(x_fp4_u32 + x_fp4_off[1] + k_u32 + 4 + tid) : 0u;
      mma_m16n8k64_nvf4_f32<1>(acc_up[4], acc_up[5], acc_up[6], acc_up[7], au0, au1, au2, au3, b0, b1, sfu_cur, sfb);
      mma_m16n8k64_nvf4_f32<1>(acc_gt[4], acc_gt[5], acc_gt[6], acc_gt[7], ag0, ag1, ag2, ag3, b0, b1, sfg_cur, sfb);
    }
    if constexpr (NTILES >= 3) {
      uint32_t const b0 = (x_fp4_off[2] >= 0) ? __ldg(x_fp4_u32 + x_fp4_off[2] + k_u32 + tid) : 0u;
      uint32_t const b1 = (x_fp4_off[2] >= 0) ? __ldg(x_fp4_u32 + x_fp4_off[2] + k_u32 + 4 + tid) : 0u;
      mma_m16n8k64_nvf4_f32<2>(acc_up[8], acc_up[9], acc_up[10], acc_up[11], au0, au1, au2, au3, b0, b1, sfu_cur, sfb);
      mma_m16n8k64_nvf4_f32<2>(acc_gt[8], acc_gt[9], acc_gt[10], acc_gt[11], ag0, ag1, ag2, ag3, b0, b1, sfg_cur, sfb);
    }
    if constexpr (NTILES >= 4) {
      uint32_t const b0 = (x_fp4_off[3] >= 0) ? __ldg(x_fp4_u32 + x_fp4_off[3] + k_u32 + tid) : 0u;
      uint32_t const b1 = (x_fp4_off[3] >= 0) ? __ldg(x_fp4_u32 + x_fp4_off[3] + k_u32 + 4 + tid) : 0u;
      mma_m16n8k64_nvf4_f32<3>(acc_up[12], acc_up[13], acc_up[14], acc_up[15], au0, au1, au2, au3, b0, b1, sfu_cur, sfb);
      mma_m16n8k64_nvf4_f32<3>(acc_gt[12], acc_gt[13], acc_gt[14], acc_gt[15], ag0, ag1, ag2, ag3, b0, b1, sfg_cur, sfb);
    }

    sfu_cur = sfu_nxt;
    sfg_cur = sfg_nxt;
    __syncthreads();
  }

  int const t0 = tid << 1;
  int const t1 = t0 + 1;
#pragma unroll
  for (int nt = 0; nt < NTILES; ++nt) {
    int const tb = nt * 8;
    smem_red[warp][0][tb + t0][groupID]     = acc_up[nt * 4 + 0];
    smem_red[warp][0][tb + t1][groupID]     = acc_up[nt * 4 + 1];
    smem_red[warp][0][tb + t0][groupID + 8] = acc_up[nt * 4 + 2];
    smem_red[warp][0][tb + t1][groupID + 8] = acc_up[nt * 4 + 3];
    smem_red[warp][1][tb + t0][groupID]     = acc_gt[nt * 4 + 0];
    smem_red[warp][1][tb + t1][groupID]     = acc_gt[nt * 4 + 1];
    smem_red[warp][1][tb + t0][groupID + 8] = acc_gt[nt * 4 + 2];
    smem_red[warp][1][tb + t1][groupID + 8] = acc_gt[nt * 4 + 3];
  }
  __syncthreads();

  int const hw = static_cast<int>(threadIdx.x) >> 4;
  int const m_loc = static_cast<int>(threadIdx.x) & 15;
  int const blk_idx = row_base >> 4;
  uint32_t const hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;

  for (int t_loc = hw; t_loc < c_cur; t_loc += 8) {
    float u = smem_red[0][0][t_loc][m_loc] + smem_red[1][0][t_loc][m_loc] +
              smem_red[2][0][t_loc][m_loc] + smem_red[3][0][t_loc][m_loc];
    float g = smem_red[0][1][t_loc][m_loc] + smem_red[1][1][t_loc][m_loc] +
              smem_red[2][1][t_loc][m_loc] + smem_red[3][1][t_loc][m_loc];
    float const sc = g1_scale_w * x_inv_gs[s_tok[t_loc]];
    u *= sc;
    g *= sc;
    float const val = (g / (1.0f + __expf(-g))) * u;

    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, 1));

    uint8_t const sf_u8 = f32_to_ue4m3((amax * (1.0f / 6.0f)) * a2_gs);
    float const sf_val = ue4m3_to_f32(sf_u8);
    float const qv = (sf_val > 0.f) ? (val * (a2_gs / sf_val)) : 0.f;

    float const qv_odd = __shfl_xor_sync(hw_mask, qv, 1);
    uint32_t const byte_pair = static_cast<uint32_t>(f32x2_to_e2m1x2_byte(qv, qv_odd));
    uint32_t const b1 = __shfl_down_sync(hw_mask, byte_pair, 2);
    uint32_t const b2 = __shfl_down_sync(hw_mask, byte_pair, 4);
    uint32_t const b3 = __shfl_down_sync(hw_mask, byte_pair, 6);
    uint32_t const packed4 = byte_pair | (b1 << 8) | (b2 << 16) | (b3 << 24);

    int const slot = slot_base + t_loc;
    if (m_loc == 0) {
      ws_act_fp4_u32[static_cast<size_t>(slot) * (I / 8) + blk_idx * 2 + 0] = packed4;
      ws_act_sf_u8[static_cast<size_t>(slot) * (I / 16) + blk_idx] = sf_u8;
    } else if (m_loc == 8) {
      ws_act_fp4_u32[static_cast<size_t>(slot) * (I / 8) + blk_idx * 2 + 1] = packed4;
    }
  }
}

template <int H, int I, int GEMV_MAX_C>
__global__ void __launch_bounds__(128, 4) fc1_fp4tc_v3_2d_kernel(
    __nv_bfloat16 const* __restrict__ x_bf16,
    uint32_t const* __restrict__ x_fp4_u32,
    uint32_t const* __restrict__ x_sf_u32,
    float const* __restrict__ x_inv_gs,
    uint8_t const* __restrict__ w13_weight,
    uint8_t const* __restrict__ w13_sf_swizzled,
    float const* __restrict__ g1_alphas,
    float const* __restrict__ a1_scale_quant,
    float const* __restrict__ a2_scale_quant,
    int const* __restrict__ ws_int,
    __nv_bfloat16* __restrict__ ws_act_bf16,
    uint32_t* __restrict__ ws_act_fp4_u32,
    uint8_t* __restrict__ ws_act_sf_u8) {
  constexpr int KP = H / 16;
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(2 * I) * (H / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(2 * I) * KP;

  pdl_wait();

  int const d_active = ws_int[OFF_CTRL];
  int const d = static_cast<int>(blockIdx.y);
  if (d >= d_active) {
    return;
  }

  int const e = ws_int[OFF_ACT_E + d];
  if (e < 0 || e >= MAX_E) {
    return;
  }
  int const row_start = ws_int[OFF_ROW_START + d];
  int const c_d = ws_int[OFF_ROW_CNT + d];

  int const n_tile = static_cast<int>(blockIdx.x);
  int const tile128 = n_tile >> 3;
  int const p_half = (n_tile >> 2) & 1;
  int const m1 = n_tile & 3;
  int const p0 = p_half << 4;
  int const row_base = tile128 * 128 + m1 * 32 + p0;
  float const g1_scale_w = g1_alphas[e] * a1_scale_quant[0];

  int const ld_r = static_cast<int>(threadIdx.x) >> 3;
  int const ld_c = static_cast<int>(threadIdx.x) & 7;

  if constexpr (GEMV_MAX_C > 0) {
    if (c_d <= GEMV_MAX_C) {
      int const my_row = row_base + ld_r;
      int const my_p = p0 + ld_r;
      uint4 const* q_up_v4 = reinterpret_cast<uint4 const*>(
          w13_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(my_row) * (H / 2));
      size_t const sf_row_off =
          static_cast<size_t>(tile128) * (128 * KP) + static_cast<size_t>(my_p) * 16 + m1 * 4;
      uint8_t const* sf_up = w13_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off;
      if (c_d == 1) {
        int const toks[1] = {ws_int[OFF_PACK_TOK + row_start]};
        fc1_gemv_bf16_compute<H, I, 8, 1>(
            x_bf16, q_up_v4, sf_up, toks, 1, g1_scale_w, my_row, row_start, ld_c, ws_act_bf16);
      } else {
        int const toks[2] = {ws_int[OFF_PACK_TOK + row_start], ws_int[OFF_PACK_TOK + row_start + 1]};
        fc1_gemv_bf16_compute<H, I, 8, 2>(
            x_bf16, q_up_v4, sf_up, toks, 2, g1_scale_w, my_row, row_start, ld_c, ws_act_bf16);
      }
      pdl_finish_cta();
      return;
    }
  }

  __shared__ union {
    uint4 s_w[2][16][9];
    float smem_red[4][2][32][16];
  } sh;
  __shared__ int s_tok[MAX_M_ROUTE];

  if (threadIdx.x < c_d) s_tok[threadIdx.x] = ws_int[OFF_PACK_TOK + row_start + threadIdx.x];
  __syncthreads();

  int const warp = static_cast<int>(threadIdx.x) >> 5;
  int const lane = static_cast<int>(threadIdx.x) & 31;
  int const groupID = lane >> 2;

  uint4 const* w_up_ld_ptr = reinterpret_cast<uint4 const*>(
      w13_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row_base + ld_r) * (H / 2)) + ld_c;

  int const my_sf_m = groupID + ((lane & 1) ? 8 : 0);
  int const my_p = p0 + my_sf_m;
  size_t const sf_row_off =
      static_cast<size_t>(tile128) * (128 * KP) + static_cast<size_t>(my_p) * 16 + m1 * 4;
  uint32_t const* sf_up_ptr = reinterpret_cast<uint32_t const*>(
      w13_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off) + warp * 128;

  float const a2_gs = a2_scale_quant[0];

  for (int t0 = 0; t0 < c_d; t0 += 32) {
    int const c_cur = (c_d - t0) < 32 ? (c_d - t0) : 32;
    if (c_cur <= 8) {
      fc1_fp4tc_v3_run_chunk<H, I, 1>(
          x_fp4_u32, x_sf_u32, x_inv_gs, w_up_ld_ptr, sf_up_ptr,
          s_tok + t0, c_cur, g1_scale_w, a2_gs, row_base, row_start + t0,
          warp, lane, ld_r, ld_c, sh.s_w, sh.smem_red, ws_act_fp4_u32, ws_act_sf_u8);
    } else if (c_cur <= 16) {
      fc1_fp4tc_v3_run_chunk<H, I, 2>(
          x_fp4_u32, x_sf_u32, x_inv_gs, w_up_ld_ptr, sf_up_ptr,
          s_tok + t0, c_cur, g1_scale_w, a2_gs, row_base, row_start + t0,
          warp, lane, ld_r, ld_c, sh.s_w, sh.smem_red, ws_act_fp4_u32, ws_act_sf_u8);
    } else if (c_cur <= 24) {
      fc1_fp4tc_v3_run_chunk<H, I, 3>(
          x_fp4_u32, x_sf_u32, x_inv_gs, w_up_ld_ptr, sf_up_ptr,
          s_tok + t0, c_cur, g1_scale_w, a2_gs, row_base, row_start + t0,
          warp, lane, ld_r, ld_c, sh.s_w, sh.smem_red, ws_act_fp4_u32, ws_act_sf_u8);
    } else {
      fc1_fp4tc_v3_run_chunk<H, I, 4>(
          x_fp4_u32, x_sf_u32, x_inv_gs, w_up_ld_ptr, sf_up_ptr,
          s_tok + t0, c_cur, g1_scale_w, a2_gs, row_base, row_start + t0,
          warp, lane, ld_r, ld_c, sh.s_w, sh.smem_red, ws_act_fp4_u32, ws_act_sf_u8);
    }
    if (t0 + 32 < c_d) __syncthreads();
  }
  pdl_finish_cta();
}

template <int H, int I, int NTILES>
__device__ __forceinline__ void fc2_fp4tc_v3_r64_compute_chunk(
    uint4 const (*s_w)[21],
    uint32_t const (*s_sf)[64],
    uint32_t const* __restrict__ act_fp4_base_u32,
    uint32_t const* __restrict__ act_sf_base_u32,
    float const* __restrict__ s_ws,
    int c_cur,
    int warp_row_off,
    int row_base,
    int slot_base,
    int lane,
    float* __restrict__ ws_slot_f32) {
  constexpr int K_ITERS = I / 64;
  constexpr int ACT_FP4_STRIDE = I / 8;
  constexpr int ACT_SF_STRIDE = I / 64;

  int const groupID = lane >> 2;
  int const tid = lane & 3;
  int const r0_loc = warp_row_off + groupID;
  int const r1_loc = r0_loc + 8;
  int const sf_loc = warp_row_off + groupID + ((lane & 1) ? 8 : 0);

  int const sfb_t_idx = tid * 8 + groupID;
  uint32_t const* sfb_ptr = (sfb_t_idx < c_cur)
                                ? (act_sf_base_u32 + static_cast<size_t>(sfb_t_idx) * ACT_SF_STRIDE)
                                : nullptr;

  float acc[NTILES * 4];
#pragma unroll
  for (int i = 0; i < NTILES * 4; ++i) acc[i] = 0.f;

#pragma unroll 1
  for (int it = 0; it < K_ITERS; ++it) {
    uint32_t const a0 = reinterpret_cast<uint32_t const*>(&s_w[r0_loc][it * 2 + 0])[tid];
    uint32_t const a1 = reinterpret_cast<uint32_t const*>(&s_w[r1_loc][it * 2 + 0])[tid];
    uint32_t const a2 = reinterpret_cast<uint32_t const*>(&s_w[r0_loc][it * 2 + 1])[tid];
    uint32_t const a3 = reinterpret_cast<uint32_t const*>(&s_w[r1_loc][it * 2 + 1])[tid];

    uint32_t const sfa = s_sf[it][sf_loc];
    uint32_t const sfb = (sfb_ptr != nullptr) ? __ldg(sfb_ptr + it) : 0u;

    int const k_u32 = it * 8;
    {
      int const t_idx = groupID;
      uint32_t b0 = 0u, b1 = 0u;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_fp4_base_u32 + static_cast<size_t>(t_idx) * ACT_FP4_STRIDE + k_u32 + tid;
        b0 = __ldg(ap);
        b1 = __ldg(ap + 4);
      }
      mma_m16n8k64_nvf4_f32<0>(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
    if constexpr (NTILES >= 2) {
      int const t_idx = 8 + groupID;
      uint32_t b0 = 0u, b1 = 0u;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_fp4_base_u32 + static_cast<size_t>(t_idx) * ACT_FP4_STRIDE + k_u32 + tid;
        b0 = __ldg(ap);
        b1 = __ldg(ap + 4);
      }
      mma_m16n8k64_nvf4_f32<1>(acc[4], acc[5], acc[6], acc[7], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
    if constexpr (NTILES >= 3) {
      int const t_idx = 16 + groupID;
      uint32_t b0 = 0u, b1 = 0u;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_fp4_base_u32 + static_cast<size_t>(t_idx) * ACT_FP4_STRIDE + k_u32 + tid;
        b0 = __ldg(ap);
        b1 = __ldg(ap + 4);
      }
      mma_m16n8k64_nvf4_f32<2>(acc[8], acc[9], acc[10], acc[11], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
    if constexpr (NTILES >= 4) {
      int const t_idx = 24 + groupID;
      uint32_t b0 = 0u, b1 = 0u;
      if (t_idx < c_cur) {
        uint32_t const* ap = act_fp4_base_u32 + static_cast<size_t>(t_idx) * ACT_FP4_STRIDE + k_u32 + tid;
        b0 = __ldg(ap);
        b1 = __ldg(ap + 4);
      }
      mma_m16n8k64_nvf4_f32<3>(acc[12], acc[13], acc[14], acc[15], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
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

template <int H, int I, int GEMV_MAX_C, bool FUSE_FINALIZE = false>
__global__ void __launch_bounds__(128, 4) fc2_fp4tc_v3_2d_kernel(
    __nv_bfloat16 const* __restrict__ ws_act_bf16,
    uint32_t const* __restrict__ ws_act_fp4_u32,
    uint32_t const* __restrict__ ws_act_sf_u32,
    uint8_t const* __restrict__ w2_weight,
    uint8_t const* __restrict__ w2_sf_swizzled,
    float const* __restrict__ g2_alphas,
    float const* __restrict__ a2_scale_quant,
    int* __restrict__ ws_int,
    float const* __restrict__ packed_tok_w,
    float* __restrict__ ws_slot_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    int M) {
  constexpr int KP = I / 16;
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(H) * (I / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(H) * KP;

  pdl_wait();

  int const d_active = ws_int[OFF_CTRL];
  int const d = static_cast<int>(blockIdx.y);
  int const n_tile = static_cast<int>(blockIdx.x);
  if constexpr (FUSE_FINALIZE) {
    if (d_active == 0) {
      if (d == 0) fc2_zero_out_tile64(out_bf16, n_tile, M);
      pdl_finish_cta();
      return;
    }
  }
  if (d >= d_active) {
    return;
  }

  int const e = ws_int[OFF_ACT_E + d];
  if (e >= 0 && e < MAX_E) {
    int const row_start = ws_int[OFF_ROW_START + d];
    int const c_d = ws_int[OFF_ROW_CNT + d];

    int const tile128 = n_tile >> 1;
    int const m1_pair = (n_tile & 1) << 1;
    int const warp = static_cast<int>(threadIdx.x) >> 5;
    int const lane = static_cast<int>(threadIdx.x) & 31;

    bool ran_gemv = false;
    if constexpr (GEMV_MAX_C > 0) {
      if (c_d <= GEMV_MAX_C) {
        ran_gemv = true;
        float const g2_scale_w = g2_alphas[e] * a2_scale_quant[0];
        int const sub_lane = lane & 3;
        int const row_in_warp = lane >> 2;
        int const p_odd = row_in_warp & 1;
        int const p = (warp << 3) + row_in_warp;
        int const row_a = tile128 * 128 + m1_pair * 32 + p;
        int const row_b = row_a + 32;

        uint4 const* qa_v4 = reinterpret_cast<uint4 const*>(
            w2_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row_a) * (I / 2));
        uint4 const* qb_v4 = qa_v4 + 32 * (I / 32);
        size_t const sf_off_a =
            static_cast<size_t>(tile128) * (128 * KP) + static_cast<size_t>(p) * 16 + m1_pair * 4;
        uint8_t const* sfa_ptr = w2_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_off_a;
        uint8_t const* sfb_ptr = sfa_ptr + 4;
        __nv_bfloat16 const* act_base = ws_act_bf16 + static_cast<size_t>(row_start) * I;

        if (c_d == 1) {
          int const toks[1] = {0};
          float const ws[1] = {g2_scale_w * packed_tok_w[row_start]};
          fc2_gemv_2row_bf16_compute<H, I, 2, 1>(
              act_base, qa_v4, qb_v4, sfa_ptr, sfb_ptr, toks, ws, 1,
              row_a, row_b, row_start, p_odd, sub_lane, nullptr, ws_slot_f32);
        } else {
          int const toks[2] = {0, 0};
          float const ws[2] = {g2_scale_w * packed_tok_w[row_start], g2_scale_w * packed_tok_w[row_start + 1]};
          fc2_gemv_2row_bf16_compute<H, I, 2, 2>(
              act_base, qa_v4, qb_v4, sfa_ptr, sfb_ptr, toks, ws, 2,
              row_a, row_b, row_start, p_odd, sub_lane, nullptr, ws_slot_f32);
        }
      }
    }

    if (!ran_gemv) {
      float const g2_alpha = g2_alphas[e];
      __shared__ uint4 s_w[64][21];
      __shared__ uint32_t s_sf[10][64];
      __shared__ float s_ws[MAX_M_ROUTE];

      if (threadIdx.x < c_d) {
        s_ws[threadIdx.x] = g2_alpha * packed_tok_w[row_start + threadIdx.x];
      }

      int const cta_row_base = n_tile * 64;
      uint4 const* w_base_v4 = reinterpret_cast<uint4 const*>(
          w2_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(cta_row_base) * (I / 2));
#pragma unroll
      for (int idx = static_cast<int>(threadIdx.x); idx < 64 * 20; idx += 128) {
        int const r = idx / 20;
        int const c = idx - r * 20;
        s_w[r][c] = __ldcs(w_base_v4 + idx);
      }

      uint32_t const* sf_tile_u32 = reinterpret_cast<uint32_t const*>(
          w2_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + static_cast<size_t>(tile128) * (128 * KP));
#pragma unroll
      for (int idx = static_cast<int>(threadIdx.x); idx < 640; idx += 128) {
        int const k4 = idx >> 6;
        int const r = idx & 63;
        int const m1_loc = m1_pair + (r >> 5);
        int const p_loc = r & 31;
        s_sf[k4][r] = __ldg(sf_tile_u32 + k4 * 128 + p_loc * 4 + m1_loc);
      }
      __syncthreads();

      int const warp_row_off = warp * 16;
      int const row_base = cta_row_base + warp_row_off;
      uint32_t const* act_fp4_base = ws_act_fp4_u32 + static_cast<size_t>(row_start) * (I / 8);
      uint32_t const* act_sf_base = ws_act_sf_u32 + static_cast<size_t>(row_start) * (I / 64);

      for (int t0 = 0; t0 < c_d; t0 += 32) {
        int const c_cur = (c_d - t0) < 32 ? (c_d - t0) : 32;
        uint32_t const* fp4_p = act_fp4_base + static_cast<size_t>(t0) * (I / 8);
        uint32_t const* sf_p = act_sf_base + static_cast<size_t>(t0) * (I / 64);
        if (c_cur <= 8) {
          fc2_fp4tc_v3_r64_compute_chunk<H, I, 1>(
              s_w, s_sf, fp4_p, sf_p, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
        } else if (c_cur <= 16) {
          fc2_fp4tc_v3_r64_compute_chunk<H, I, 2>(
              s_w, s_sf, fp4_p, sf_p, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
        } else if (c_cur <= 24) {
          fc2_fp4tc_v3_r64_compute_chunk<H, I, 3>(
              s_w, s_sf, fp4_p, sf_p, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
        } else {
          fc2_fp4tc_v3_r64_compute_chunk<H, I, 4>(
              s_w, s_sf, fp4_p, sf_p, s_ws + t0, c_cur, warp_row_off, row_base, row_start + t0, lane, ws_slot_f32);
        }
      }
    }
  }

  if constexpr (FUSE_FINALIZE) {
    fc2_inline_finalize_tile64(ws_int, ws_slot_f32, out_bf16, n_tile, d_active, M);
  }
  pdl_finish_cta();
}

int64_t query_max_persistent_ctas(int64_t device_idx) {
  int num_sms = 0;
  int max_b1 = 0, max_b8 = 0;
  cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, static_cast<int>(device_idx));
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_b1, moe_persistent_m1_direct_kernel<H_FIXED, I_FIXED>, 128, 0);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_b8, moe_persistent_m8_kernel<H_FIXED, I_FIXED>, 128, 0);
  int const max_b = (max_b1 < max_b8) ? max_b1 : max_b8;
  return static_cast<int64_t>(num_sms) * static_cast<int64_t>(max_b > 0 ? max_b : 1);
}

void forward_persistent(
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
    torch::Tensor ws_barrier,
    c10::optional<torch::Tensor> vt_lens,
    c10::optional<torch::Tensor> oea_k0,
    double prune_tau,
    int64_t prune_min_rank,
    int64_t prune_min_rows,
    int64_t prune_max_rows,
    int64_t resident_ctas,
    bool enable_pdl,
    bool check_inputs) {
  int const M = static_cast<int>(x.size(0));
  if (check_inputs) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(M >= 1 && M <= 8 && x.size(1) == H_FIXED);
    TORCH_CHECK(ws_barrier.numel() >= 16 && ws_barrier.scalar_type() == torch::kInt32);
    TORCH_CHECK(resident_ctas >= 1);
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int const* vt_ptr = (vt_lens.has_value() && vt_lens->defined()) ? vt_lens->data_ptr<int>() : nullptr;
  int const vt_bs = (vt_ptr != nullptr) ? static_cast<int>(vt_lens->numel()) : 0;
  int const* oea_ptr = (oea_k0.has_value() && oea_k0->defined()) ? oea_k0->data_ptr<int>() : nullptr;

  auto* x_ptr = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
  auto* ids_ptr = topk_ids.data_ptr<int>();
  auto* w_ptr = topk_weights.data_ptr<float>();
  auto* w13_ptr = reinterpret_cast<uint8_t const*>(w13_weight.data_ptr());
  auto* sf13_ptr = reinterpret_cast<uint8_t const*>(w13_sf_swizzled.data_ptr());
  auto* g1_ptr = g1_alphas.data_ptr<float>();
  auto* a1_ptr = a1_scale_quant.data_ptr<float>();
  auto* w2_ptr = reinterpret_cast<uint8_t const*>(w2_weight.data_ptr());
  auto* sf2_ptr = reinterpret_cast<uint8_t const*>(w2_sf_swizzled.data_ptr());
  auto* g2_ptr = g2_alphas.data_ptr<float>();
  auto* a2_ptr = a2_scale_quant.data_ptr<float>();
  auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>());
  auto* ws_int_ptr = ws_int.data_ptr<int>();
  auto* ws_w_ptr = ws_w.data_ptr<float>();
  auto* ws_act_ptr = reinterpret_cast<__nv_bfloat16*>(ws_act.data_ptr<at::BFloat16>());
  auto* ws_f32_ptr = ws_f32_out.data_ptr<float>();
  auto* ws_bar_ptr = ws_barrier.data_ptr<int>();

  bool const use_m1_direct =
      (M == 1) && (vt_ptr == nullptr) &&
      !((static_cast<float>(prune_tau) > 0.f || oea_ptr != nullptr) && prune_min_rows <= 1 && prune_max_rows >= 1);

  int const grid_x = static_cast<int>(resident_ctas);
  if (use_m1_direct) {
    launch_pdl(
        moe_persistent_m1_direct_kernel<H_FIXED, I_FIXED>,
        dim3(grid_x), dim3(128), 0, stream, enable_pdl,
        x_ptr, ids_ptr, w_ptr, w13_ptr, sf13_ptr, g1_ptr, a1_ptr,
        w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_act_ptr, ws_f32_ptr, ws_bar_ptr, out_ptr);
  } else {
    launch_pdl(
        moe_persistent_m8_kernel<H_FIXED, I_FIXED>,
        dim3(grid_x), dim3(128), 0, stream, enable_pdl,
        x_ptr, ids_ptr, w_ptr, M, vt_ptr, vt_bs, oea_ptr,
        static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
        static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
        w13_ptr, sf13_ptr, g1_ptr, a1_ptr, w2_ptr, sf2_ptr, g2_ptr, a2_ptr,
        ws_int_ptr, ws_w_ptr, ws_act_ptr, ws_f32_ptr, ws_bar_ptr, out_ptr);
  }
}

void forward_v3(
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
    torch::Tensor ws_act_bf16,
    torch::Tensor ws_act_fp4,
    torch::Tensor ws_act_sf,
    torch::Tensor ws_x_fp4,
    torch::Tensor ws_x_sf,
    torch::Tensor ws_x_inv_gs,
    torch::Tensor ws_f32_out,
    c10::optional<torch::Tensor> vt_lens,
    c10::optional<torch::Tensor> oea_k0,
    double prune_tau,
    int64_t prune_min_rank,
    int64_t prune_min_rows,
    int64_t prune_max_rows,
    int64_t variant,
    bool enable_pdl,
    bool check_inputs) {
  int const M = static_cast<int>(x.size(0));
  int const num_experts = static_cast<int>(w13_weight.size(0));
  if (check_inputs) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(M >= 1 && M <= MAX_M_ROUTE && x.size(1) == H_FIXED);
    TORCH_CHECK(num_experts >= 1 && num_experts <= MAX_E, "num_experts must be in [1, 512]");
    TORCH_CHECK(ws_int.numel() >= MIN_WS_INT_ELEMS && ws_int.scalar_type() == torch::kInt32);
    TORCH_CHECK(ws_act_fp4.numel() >= static_cast<int64_t>(M) * TOPK_FIXED * (I_FIXED / 2));
    TORCH_CHECK(ws_act_sf.numel() >= static_cast<int64_t>(M) * TOPK_FIXED * (I_FIXED / 16));
    TORCH_CHECK(ws_x_fp4.numel() >= static_cast<int64_t>(M) * (H_FIXED / 2));
    TORCH_CHECK(ws_x_sf.numel() >= static_cast<int64_t>(M) * (H_FIXED / 16));
    TORCH_CHECK(ws_x_inv_gs.numel() >= M);
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int const* vt_ptr = (vt_lens.has_value() && vt_lens->defined()) ? vt_lens->data_ptr<int>() : nullptr;
  int const vt_bs = (vt_ptr != nullptr) ? static_cast<int>(vt_lens->numel()) : 0;
  int const* oea_ptr = (oea_k0.has_value() && oea_k0->defined()) ? oea_k0->data_ptr<int>() : nullptr;

  auto* x_ptr = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
  auto* ids_ptr = topk_ids.data_ptr<int>();
  auto* w_ptr = topk_weights.data_ptr<float>();
  auto* w13_ptr = reinterpret_cast<uint8_t const*>(w13_weight.data_ptr());
  auto* sf13_ptr = reinterpret_cast<uint8_t const*>(w13_sf_swizzled.data_ptr());
  auto* g1_ptr = g1_alphas.data_ptr<float>();
  auto* a1_ptr = a1_scale_quant.data_ptr<float>();
  auto* w2_ptr = reinterpret_cast<uint8_t const*>(w2_weight.data_ptr());
  auto* sf2_ptr = reinterpret_cast<uint8_t const*>(w2_sf_swizzled.data_ptr());
  auto* g2_ptr = g2_alphas.data_ptr<float>();
  auto* a2_ptr = a2_scale_quant.data_ptr<float>();
  auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr<at::BFloat16>());
  auto* ws_int_ptr = ws_int.data_ptr<int>();
  auto* ws_w_ptr = ws_w.data_ptr<float>();
  auto* ws_act_bf16_ptr = reinterpret_cast<__nv_bfloat16*>(ws_act_bf16.data_ptr<at::BFloat16>());
  auto* ws_act_fp4_u32 = reinterpret_cast<uint32_t*>(ws_act_fp4.data_ptr());
  auto* ws_act_sf_u8 = reinterpret_cast<uint8_t*>(ws_act_sf.data_ptr());
  auto* ws_act_sf_u32 = reinterpret_cast<uint32_t const*>(ws_act_sf.data_ptr());
  auto* ws_x_fp4_u32 = reinterpret_cast<uint32_t*>(ws_x_fp4.data_ptr());
  auto* ws_x_sf_u8 = reinterpret_cast<uint8_t*>(ws_x_sf.data_ptr());
  auto* ws_x_sf_u32 = reinterpret_cast<uint32_t const*>(ws_x_sf.data_ptr());
  auto* ws_x_inv_gs_ptr = ws_x_inv_gs.data_ptr<float>();
  auto* ws_f32_ptr = ws_f32_out.data_ptr<float>();

  launch_pdl(
      route_compact_kernel<true, false>,
      dim3(1), dim3(512), 0, stream, enable_pdl,
      ids_ptr, w_ptr, M, num_experts, vt_ptr, vt_bs, oea_ptr,
      static_cast<float>(prune_tau), static_cast<int>(prune_min_rank),
      static_cast<int>(prune_min_rows), static_cast<int>(prune_max_rows),
      ws_int_ptr, ws_w_ptr);

  int const* d_tc_gate = (variant == 2) ? nullptr : ws_int_ptr;
  if (variant == 3) {
    launch_pdl(
        quant_x_nvfp4_v3_kernel<H_FIXED, false>,
        dim3(M), dim3(H_FIXED / 16), 0, stream, enable_pdl,
        x_ptr, a1_ptr, d_tc_gate, ws_x_fp4_u32, ws_x_sf_u8, ws_x_inv_gs_ptr);
  } else {
    launch_pdl(
        quant_x_nvfp4_v3_kernel<H_FIXED, true>,
        dim3(M), dim3(H_FIXED / 16), 0, stream, enable_pdl,
        x_ptr, a1_ptr, d_tc_gate, ws_x_fp4_u32, ws_x_sf_u8, ws_x_inv_gs_ptr);
  }

  int const max_d = (M * TOPK_FIXED < num_experts) ? (M * TOPK_FIXED) : num_experts;
  bool fused_finalized = false;
  if (variant == 2) {
    launch_pdl(
        fc1_fp4tc_v3_2d_kernel<H_FIXED, I_FIXED, 0>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        x_ptr, ws_x_fp4_u32, ws_x_sf_u32, ws_x_inv_gs_ptr,
        w13_ptr, sf13_ptr, g1_ptr, a1_ptr, a2_ptr, ws_int_ptr,
        ws_act_bf16_ptr, ws_act_fp4_u32, ws_act_sf_u8);
    launch_pdl(
        fc2_fp4tc_v3_2d_kernel<H_FIXED, I_FIXED, 0, false>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        ws_act_bf16_ptr, ws_act_fp4_u32, ws_act_sf_u32,
        w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, ws_f32_ptr, out_ptr, M);
  } else if (variant == 4) {
    fused_finalized = true;
    launch_pdl(
        fc1_fp4tc_v3_2d_kernel<H_FIXED, I_FIXED, 2>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        x_ptr, ws_x_fp4_u32, ws_x_sf_u32, ws_x_inv_gs_ptr,
        w13_ptr, sf13_ptr, g1_ptr, a1_ptr, a2_ptr, ws_int_ptr,
        ws_act_bf16_ptr, ws_act_fp4_u32, ws_act_sf_u8);
    launch_pdl(
        fc2_fp4tc_v3_2d_kernel<H_FIXED, I_FIXED, 2, true>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        ws_act_bf16_ptr, ws_act_fp4_u32, ws_act_sf_u32,
        w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, ws_f32_ptr, out_ptr, M);
  } else {
    launch_pdl(
        fc1_fp4tc_v3_2d_kernel<H_FIXED, I_FIXED, 2>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        x_ptr, ws_x_fp4_u32, ws_x_sf_u32, ws_x_inv_gs_ptr,
        w13_ptr, sf13_ptr, g1_ptr, a1_ptr, a2_ptr, ws_int_ptr,
        ws_act_bf16_ptr, ws_act_fp4_u32, ws_act_sf_u8);
    launch_pdl(
        fc2_fp4tc_v3_2d_kernel<H_FIXED, I_FIXED, 2, false>,
        dim3(40, max_d), dim3(128), 0, stream, enable_pdl,
        ws_act_bf16_ptr, ws_act_fp4_u32, ws_act_sf_u32,
        w2_ptr, sf2_ptr, g2_ptr, a2_ptr, ws_int_ptr, ws_w_ptr, ws_f32_ptr, out_ptr, M);
  }

  if (!fused_finalized) {
    launch_pdl(
        finalize_det_f32_fast_kernel<false>,
        dim3(20, M), dim3(32), 0, stream, enable_pdl,
        ws_f32_ptr, ws_int_ptr + OFF_TOK_SLOT, ids_ptr, out_ptr, num_experts);
  }
}

}  // namespace hb_fp4moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("route_only", &hb_fp4moe::route_only, "SM120 Low-M MoE v2 VT+P2+OEA+Q14 routing & compaction");
  m.def("forward", &hb_fp4moe::forward, "SM120 Low-M MoE v2 W4A16 Fused MoE forward (unified adaptive 2D det FP32)");
  m.def("forward_persistent", &hb_fp4moe::forward_persistent, "SM120 b12x-style Resident 1-Launch Persistent MoE (M=1..8, bit-exact FP32)");
  m.def("forward_v3", &hb_fp4moe::forward_v3, "SM120 Native FP4xFP4 OMMA.SF.16864 Fused MoE v3 (M=16..64, dyn-gs, det FP32)");
  m.def("query_max_persistent_ctas", &hb_fp4moe::query_max_persistent_ctas, "Query max co-resident CTAs for persistent MoE kernel");
}
