// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 aiueo52 and contributors

// Production SM120 (Blackwell) Draft-Fast CUDA Extension for hb-v4-draft-fast.
// Strictly scoped to the 1-layer MTP draft side (M=1 decode & CUDA 13 WHILE loop).
// Never touches target 48 layers. Mathematically lossless; supports both hyperpro & normal.
//
// Kernels & Facilities:
//   1. Draft MoE M=1 (W4A16 NVFP4 swizzled 128x4, FC1 + 0-atomic/red FC2, PDL)
//   2. Draft Router GEMV + Softmax + TopK=10 (M=1, H=2560, E=512, PDL)
//   3. Draft MTP Entry Fused (GemmaRMSNorm(10240) + FP8/BF16 fc_hidden + embed_table gather, M=1, PDL)
//   4. Draft HC Mix M=1 (K0 stats/apply/gate + 0-atomic NVFP4/FP8 K1 + FP8 perm K2, PDL)
//   5. Draft Linear NVFP4 GEMV M=1 (QKV K=2560 & Sigmoid-Gated O K=6144 with strided gate, PDL)
//   6. Draft Recurrent Head 4-in-1 M=1 (32K NVFP4 + 256 FP8 FIFO + mask + fp32 logits + partials, PDL)
//   7. CUDA 13 Native Graph WHILE Capture Engine + reset_chain_while_m1 + partial_topk_m1 + draft_finalize_while_m1

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stack>
#include <type_traits>
#include <vector>

namespace sglang_sm120_draft_fast {

// ============================================================================
// PTX & PDL Helpers (Blackwell sm_120a)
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

__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ULL;
#endif
}

__device__ __forceinline__ uint64_t make_l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ULL;
#endif
}

template <int CACHE_MODE>
__device__ __forceinline__ uint4 load_u4_cached(uint4 const* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (CACHE_MODE == 1) {
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr), "l"(policy));
    return out;
  } else if constexpr (CACHE_MODE == 2) {
    uint4 out;
    asm("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(ptr), "l"(policy));
    return out;
  }
#endif
  return __ldg(ptr);
}

template <int CACHE_MODE>
__device__ __forceinline__ uint16_t load_u16_cached(uint16_t const* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (CACHE_MODE == 1) {
    uint16_t out;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(out)
        : "l"(ptr), "l"(policy));
    return out;
  } else if constexpr (CACHE_MODE == 2) {
    uint16_t out;
    asm("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(out)
        : "l"(ptr), "l"(policy));
    return out;
  }
#endif
  return __ldg(ptr);
}

template <bool STREAM_W>
__device__ __forceinline__ uint4 load_w_u4(uint4 const* ptr) {
  if constexpr (STREAM_W) {
    uint64_t p = make_l2_evict_first_policy();
    return load_u4_cached<1>(ptr, p);
  } else {
    return __ldg(ptr);
  }
}

template <bool STREAM_W>
__device__ __forceinline__ uint16_t load_w_u16(uint16_t const* ptr) {
  if constexpr (STREAM_W) {
    uint64_t p = make_l2_evict_first_policy();
    return load_u16_cached<1>(ptr, p);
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

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t raw2) {
  __nv_fp8x2_e4m3 v;
  v.__x = raw2;
  return static_cast<float2>(v);
}

__device__ __forceinline__ void e4m3x8_to_f32x8(
    uint2 raw8,
    float2& f0, float2& f1, float2& f2, float2& f3) {
  __nv_fp8x2_e4m3 v0, v1, v2, v3;
  v0.__x = static_cast<uint16_t>(raw8.x & 0xFFFFu);
  v1.__x = static_cast<uint16_t>(raw8.x >> 16);
  v2.__x = static_cast<uint16_t>(raw8.y & 0xFFFFu);
  v3.__x = static_cast<uint16_t>(raw8.y >> 16);
  f0 = static_cast<float2>(v0);
  f1 = static_cast<float2>(v1);
  f2 = static_cast<float2>(v2);
  f3 = static_cast<float2>(v3);
}

__device__ __forceinline__ void e4m3x8_to_bf16x2x4(
    uint2 raw8,
    __nv_bfloat162& b0, __nv_bfloat162& b1, __nv_bfloat162& b2, __nv_bfloat162& b3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  uint32_t o0, o1, o2, o3;
  uint16_t const h0 = static_cast<uint16_t>(raw8.x & 0xFFFFu);
  uint16_t const h1 = static_cast<uint16_t>(raw8.x >> 16);
  uint16_t const h2 = static_cast<uint16_t>(raw8.y & 0xFFFFu);
  uint16_t const h3 = static_cast<uint16_t>(raw8.y >> 16);
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(o0) : "h"(h0));
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(o1) : "h"(h1));
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(o2) : "h"(h2));
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(o3) : "h"(h3));
  b0 = *reinterpret_cast<__nv_bfloat162*>(&o0);
  b1 = *reinterpret_cast<__nv_bfloat162*>(&o1);
  b2 = *reinterpret_cast<__nv_bfloat162*>(&o2);
  b3 = *reinterpret_cast<__nv_bfloat162*>(&o3);
#else
  float2 f0, f1, f2, f3;
  e4m3x8_to_f32x8(raw8, f0, f1, f2, f3);
  b0 = __float22bfloat162_rn(f0);
  b1 = __float22bfloat162_rn(f1);
  b2 = __float22bfloat162_rn(f2);
  b3 = __float22bfloat162_rn(f3);
#endif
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

__device__ __forceinline__ float dot8_f32_bf16u4(
    __nv_bfloat162 w0, __nv_bfloat162 w1, __nv_bfloat162 w2, __nv_bfloat162 w3,
    uint4 xv) {
  float2 fw0 = __bfloat1622float2(w0);
  float2 fw1 = __bfloat1622float2(w1);
  float2 fw2 = __bfloat1622float2(w2);
  float2 fw3 = __bfloat1622float2(w3);
  float2 fx0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.x));
  float2 fx1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.y));
  float2 fx2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.z));
  float2 fx3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.w));
  float s = fw0.x * fx0.x;
  s = fmaf(fw0.y, fx0.y, s);
  s = fmaf(fw1.x, fx1.x, s);
  s = fmaf(fw1.y, fx1.y, s);
  s = fmaf(fw2.x, fx2.x, s);
  s = fmaf(fw2.y, fx2.y, s);
  s = fmaf(fw3.x, fx3.x, s);
  s = fmaf(fw3.y, fx3.y, s);
  return s;
}

__device__ __forceinline__ float dot8_bf16_u4_u4(uint4 wv, uint4 xv) {
  float2 fw0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wv.x));
  float2 fw1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wv.y));
  float2 fw2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wv.z));
  float2 fw3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wv.w));
  float2 fx0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.x));
  float2 fx1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.y));
  float2 fx2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.z));
  float2 fx3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.w));
  float s = fw0.x * fx0.x;
  s = fmaf(fw0.y, fx0.y, s);
  s = fmaf(fw1.x, fx1.x, s);
  s = fmaf(fw1.y, fx1.y, s);
  s = fmaf(fw2.x, fx2.x, s);
  s = fmaf(fw2.y, fx2.y, s);
  s = fmaf(fw3.x, fx3.x, s);
  s = fmaf(fw3.y, fx3.y, s);
  return s;
}

__device__ __forceinline__ void red_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t bits = *reinterpret_cast<uint32_t*>(&val);
  asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(addr), "r"(bits) : "memory");
#else
  atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ int64_t encode_logit_key(float val, int idx) {
  if (isnan(val)) val = -INFINITY;
  if (val == 0.0f) val = 0.0f;
  uint32_t bits = __float_as_uint(val);
  uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
  int64_t hi = static_cast<int64_t>(ordered) - 0x80000000LL;
  int64_t lo = static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(idx));
  return (hi << 32) | lo;
}

__device__ __forceinline__ float decode_logit_val(int64_t key) {
  uint32_t ordered = static_cast<uint32_t>((key >> 32) + 0x80000000LL);
  uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : (ordered ^ 0xFFFFFFFFu);
  return __uint_as_float(bits);
}

__device__ __forceinline__ int decode_logit_idx(int64_t key) {
  return static_cast<int>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFLL));
}

template <typename KernelT, typename... Args>
static inline void launch_pdl(
    KernelT kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool use_pdl, Args... args) {
  if (!use_pdl) {
    kernel<<<grid, block, smem, stream>>>(args...);
    return;
  }
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attrs;
  config.numAttrs = 1;
  void* arg_ptrs[] = {&args...};
  cudaError_t err = cudaLaunchKernelExC(&config, reinterpret_cast<void const*>(kernel), arg_ptrs);
  TORCH_CHECK(err == cudaSuccess, "cudaLaunchKernelExC failed: ", cudaGetErrorString(err));
}

// ============================================================================
// 1. Draft MoE M=1 (W4A16 NVFP4 swizzled 128x4, FC1 + 0-atomic / red FC2)
// ============================================================================

template <int H, int I, int ROWS_PER_WARP, bool USE_BF16_DOT, bool STREAM_W, bool ZERO_OUT>
__global__ void __launch_bounds__(128, 6) draft_moe_fc1_m1_kernel(
    __nv_bfloat16 const* __restrict__ x,
    int const* __restrict__ topk_ids,
    uint8_t const* __restrict__ w13_weight,
    uint8_t const* __restrict__ w13_sf_swizzled,
    float const* __restrict__ w13_g2,
    int g2_stride,
    __nv_bfloat16* __restrict__ act_out,
    __nv_bfloat16* __restrict__ out_to_zero) {
  static_assert(ROWS_PER_WARP == 2 || ROWS_PER_WARP == 4 || ROWS_PER_WARP == 8);
  constexpr int THREADS_PER_ROW = 32 / ROWS_PER_WARP;
  constexpr int K_U4 = (H / 2) / 16;  // 80
  constexpr int KP = H / 16;          // 160
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(2 * I) * (H / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(2 * I) * KP;
  constexpr int TILES_PER_128 = 32 / ROWS_PER_WARP;

  __shared__ uint4 s_x[H / 8];  // 5120 bytes

  pdl_wait();

  uint4 const* x_u4 = reinterpret_cast<uint4 const*>(x);
  #pragma unroll 4
  for (int i = threadIdx.x; i < H / 8; i += 128) {
    s_x[i] = __ldg(x_u4 + i);
  }
  if constexpr (ZERO_OUT) {
    if (blockIdx.x == 0 && blockIdx.y == 0) {
      uint4 z = make_uint4(0, 0, 0, 0);
      uint4* oz = reinterpret_cast<uint4*>(out_to_zero);
      #pragma unroll 4
      for (int i = threadIdx.x; i < H / 8; i += 128) {
        oz[i] = z;
      }
    }
  }
  __syncthreads();

  int const r = static_cast<int>(blockIdx.y);
  int const e = topk_ids[r];
  if (e < 0) {
    pdl_finish_cta();
    return;
  }

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const row_in_warp = lane / THREADS_PER_ROW;
  int const sub_lane = lane % THREADS_PER_ROW;

  int const n_tile = static_cast<int>(blockIdx.x);
  int const tile128 = n_tile / TILES_PER_128;
  int const p = (n_tile % TILES_PER_128) * ROWS_PER_WARP + row_in_warp;
  int const row = tile128 * 128 + warp * 32 + p;

  size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP) + p * 16 + warp * 4;
  uint8_t const* w_base = w13_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row) * (H / 2);
  uint4 const* q_up_v4 = reinterpret_cast<uint4 const*>(w_base);
  uint4 const* q_gt_v4 = reinterpret_cast<uint4 const*>(w_base + static_cast<size_t>(I) * (H / 2));

  uint8_t const* sf_exp = w13_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE;
  uint8_t const* sf_up_base = sf_exp + sf_row_off;
  uint8_t const* sf_gt_base = sf_exp + static_cast<size_t>(I) * KP + sf_row_off;

  float acc_up = 0.f;
  float acc_gt = 0.f;

  #pragma unroll 4
  for (int b = sub_lane; b < K_U4; b += THREADS_PER_ROW) {
    uint4 const qu = load_w_u4<STREAM_W>(q_up_v4 + b);
    uint4 const qg = load_w_u4<STREAM_W>(q_gt_v4 + b);
    int const sf_off = ((b >> 1) << 9) + ((b & 1) << 1);
    uint16_t const sfu_raw = load_w_u16<STREAM_W>(reinterpret_cast<uint16_t const*>(sf_up_base + sf_off));
    uint16_t const sfg_raw = load_w_u16<STREAM_W>(reinterpret_cast<uint16_t const*>(sf_gt_base + sf_off));
    float2 const sfu = e4m3x2_to_f32x2(sfu_raw);
    float2 const sfg = e4m3x2_to_f32x2(sfg_raw);

    uint4 const x0 = s_x[b * 4 + 0];
    uint4 const x1 = s_x[b * 4 + 1];
    uint4 const x2 = s_x[b * 4 + 2];
    uint4 const x3 = s_x[b * 4 + 3];

    __nv_bfloat162 w0, w1, w2, w3;
    if constexpr (USE_BF16_DOT) {
      unpack_e2m1x8_to_bf16x2(qu.x, w0, w1, w2, w3);
      float du0 = dot8_bf16x2_u4(w0, w1, w2, w3, x0);
      unpack_e2m1x8_to_bf16x2(qu.y, w0, w1, w2, w3);
      du0 += dot8_bf16x2_u4(w0, w1, w2, w3, x1);
      acc_up = fmaf(du0, sfu.x, acc_up);

      unpack_e2m1x8_to_bf16x2(qu.z, w0, w1, w2, w3);
      float du1 = dot8_bf16x2_u4(w0, w1, w2, w3, x2);
      unpack_e2m1x8_to_bf16x2(qu.w, w0, w1, w2, w3);
      du1 += dot8_bf16x2_u4(w0, w1, w2, w3, x3);
      acc_up = fmaf(du1, sfu.y, acc_up);

      unpack_e2m1x8_to_bf16x2(qg.x, w0, w1, w2, w3);
      float dg0 = dot8_bf16x2_u4(w0, w1, w2, w3, x0);
      unpack_e2m1x8_to_bf16x2(qg.y, w0, w1, w2, w3);
      dg0 += dot8_bf16x2_u4(w0, w1, w2, w3, x1);
      acc_gt = fmaf(dg0, sfg.x, acc_gt);

      unpack_e2m1x8_to_bf16x2(qg.z, w0, w1, w2, w3);
      float dg1 = dot8_bf16x2_u4(w0, w1, w2, w3, x2);
      unpack_e2m1x8_to_bf16x2(qg.w, w0, w1, w2, w3);
      dg1 += dot8_bf16x2_u4(w0, w1, w2, w3, x3);
      acc_gt = fmaf(dg1, sfg.y, acc_gt);
    } else {
      unpack_e2m1x8_to_bf16x2(qu.x, w0, w1, w2, w3);
      float du0 = dot8_f32_bf16u4(w0, w1, w2, w3, x0);
      unpack_e2m1x8_to_bf16x2(qu.y, w0, w1, w2, w3);
      du0 += dot8_f32_bf16u4(w0, w1, w2, w3, x1);
      acc_up = fmaf(du0, sfu.x, acc_up);

      unpack_e2m1x8_to_bf16x2(qu.z, w0, w1, w2, w3);
      float du1 = dot8_f32_bf16u4(w0, w1, w2, w3, x2);
      unpack_e2m1x8_to_bf16x2(qu.w, w0, w1, w2, w3);
      du1 += dot8_f32_bf16u4(w0, w1, w2, w3, x3);
      acc_up = fmaf(du1, sfu.y, acc_up);

      unpack_e2m1x8_to_bf16x2(qg.x, w0, w1, w2, w3);
      float dg0 = dot8_f32_bf16u4(w0, w1, w2, w3, x0);
      unpack_e2m1x8_to_bf16x2(qg.y, w0, w1, w2, w3);
      dg0 += dot8_f32_bf16u4(w0, w1, w2, w3, x1);
      acc_gt = fmaf(dg0, sfg.x, acc_gt);

      unpack_e2m1x8_to_bf16x2(qg.z, w0, w1, w2, w3);
      float dg1 = dot8_f32_bf16u4(w0, w1, w2, w3, x2);
      unpack_e2m1x8_to_bf16x2(qg.w, w0, w1, w2, w3);
      dg1 += dot8_f32_bf16u4(w0, w1, w2, w3, x3);
      acc_gt = fmaf(dg1, sfg.y, acc_gt);
    }
  }

  if constexpr (THREADS_PER_ROW >= 16) {
    acc_up += __shfl_xor_sync(0xffffffffu, acc_up, 8);
    acc_gt += __shfl_xor_sync(0xffffffffu, acc_gt, 8);
  }
  if constexpr (THREADS_PER_ROW >= 8) {
    acc_up += __shfl_xor_sync(0xffffffffu, acc_up, 4);
    acc_gt += __shfl_xor_sync(0xffffffffu, acc_gt, 4);
  }
  acc_up += __shfl_xor_sync(0xffffffffu, acc_up, 2);
  acc_gt += __shfl_xor_sync(0xffffffffu, acc_gt, 2);
  acc_up += __shfl_xor_sync(0xffffffffu, acc_up, 1);
  acc_gt += __shfl_xor_sync(0xffffffffu, acc_gt, 1);

  if (sub_lane == 0) {
    float const g = w13_g2[static_cast<size_t>(e) * g2_stride];
    float const up = acc_up * g;
    float const gt = acc_gt * g;
    float const act = (gt / (1.0f + __expf(-gt))) * up;
    act_out[r * I + row] = __float2bfloat16(act);
  }

  pdl_finish_cta();
}

template <int H, int I, int R, int ROWS_PER_WARP, bool USE_BF16_DOT, bool STREAM_W>
__global__ void __launch_bounds__(128, 4) draft_moe_fc2_noatomic_m1_kernel(
    __nv_bfloat16 const* __restrict__ act_in,
    int const* __restrict__ topk_ids,
    float const* __restrict__ topk_weights,
    uint8_t const* __restrict__ w2_weight,
    uint8_t const* __restrict__ w2_sf_swizzled,
    float const* __restrict__ w2_g2,
    int g2_stride,
    __nv_bfloat16* __restrict__ out) {
  static_assert(ROWS_PER_WARP == 2 || ROWS_PER_WARP == 4 || ROWS_PER_WARP == 8);
  constexpr int THREADS_PER_ROW = 32 / ROWS_PER_WARP;
  constexpr int K_U4 = (I / 2) / 16;  // 20
  constexpr int KP = I / 16;          // 40
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(H) * (I / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(H) * KP;
  constexpr int TILES_PER_128 = 32 / ROWS_PER_WARP;

  __shared__ uint4 s_act[R * (I / 8)];  // 10 * 80 * 16 = 12800 bytes
  __shared__ int s_ids[R];
  __shared__ float s_scales[R];

  pdl_wait();

  uint4 const* act_u4 = reinterpret_cast<uint4 const*>(act_in);
  #pragma unroll 4
  for (int i = threadIdx.x; i < R * (I / 8); i += 128) {
    s_act[i] = __ldg(act_u4 + i);
  }
  if (threadIdx.x < R) {
    int e = topk_ids[threadIdx.x];
    s_ids[threadIdx.x] = e;
    s_scales[threadIdx.x] = (e >= 0) ? (topk_weights[threadIdx.x] * w2_g2[static_cast<size_t>(e) * g2_stride]) : 0.f;
  }
  __syncthreads();

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const row_in_warp = lane / THREADS_PER_ROW;
  int const sub_lane = lane % THREADS_PER_ROW;

  int const n_tile = static_cast<int>(blockIdx.x);
  int const tile128 = n_tile / TILES_PER_128;
  int const p = (n_tile % TILES_PER_128) * ROWS_PER_WARP + row_in_warp;
  int const row = tile128 * 128 + warp * 32 + p;
  size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP) + p * 16 + warp * 4;

  float total = 0.f;
  #pragma unroll 1
  for (int r = 0; r < R; ++r) {
    int const e = s_ids[r];
    if (e < 0) continue;
    float const scale = s_scales[r];
    uint4 const* q_v4 = reinterpret_cast<uint4 const*>(
        w2_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row) * (I / 2));
    uint8_t const* sf_base = w2_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off;
    uint4 const* a_base = s_act + r * (I / 8);

    float part = 0.f;
    #pragma unroll
    for (int b = sub_lane; b < K_U4; b += THREADS_PER_ROW) {
      uint4 const qw = load_w_u4<STREAM_W>(q_v4 + b);
      int const sf_off = ((b >> 1) << 9) + ((b & 1) << 1);
      uint16_t const sf_raw = load_w_u16<STREAM_W>(reinterpret_cast<uint16_t const*>(sf_base + sf_off));
      float2 const sf = e4m3x2_to_f32x2(sf_raw);
      uint4 const a0 = a_base[b * 4 + 0];
      uint4 const a1 = a_base[b * 4 + 1];
      uint4 const a2 = a_base[b * 4 + 2];
      uint4 const a3 = a_base[b * 4 + 3];
      __nv_bfloat162 w0, w1, w2, w3;
      if constexpr (USE_BF16_DOT) {
        unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
        float d0 = dot8_bf16x2_u4(w0, w1, w2, w3, a0);
        unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
        d0 += dot8_bf16x2_u4(w0, w1, w2, w3, a1);
        part = fmaf(d0, sf.x, part);
        unpack_e2m1x8_to_bf16x2(qw.z, w0, w1, w2, w3);
        float d1 = dot8_bf16x2_u4(w0, w1, w2, w3, a2);
        unpack_e2m1x8_to_bf16x2(qw.w, w0, w1, w2, w3);
        d1 += dot8_bf16x2_u4(w0, w1, w2, w3, a3);
        part = fmaf(d1, sf.y, part);
      } else {
        unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
        float d0 = dot8_f32_bf16u4(w0, w1, w2, w3, a0);
        unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
        d0 += dot8_f32_bf16u4(w0, w1, w2, w3, a1);
        part = fmaf(d0, sf.x, part);
        unpack_e2m1x8_to_bf16x2(qw.z, w0, w1, w2, w3);
        float d1 = dot8_f32_bf16u4(w0, w1, w2, w3, a2);
        unpack_e2m1x8_to_bf16x2(qw.w, w0, w1, w2, w3);
        d1 += dot8_f32_bf16u4(w0, w1, w2, w3, a3);
        part = fmaf(d1, sf.y, part);
      }
    }
    total = fmaf(part, scale, total);
  }

  if constexpr (THREADS_PER_ROW >= 16) total += __shfl_xor_sync(0xffffffffu, total, 8);
  if constexpr (THREADS_PER_ROW >= 8)  total += __shfl_xor_sync(0xffffffffu, total, 4);
  total += __shfl_xor_sync(0xffffffffu, total, 2);
  total += __shfl_xor_sync(0xffffffffu, total, 1);

  if (sub_lane == 0) {
    out[row] = __float2bfloat16(total);
  }

  pdl_finish_cta();
}

template <int H, int I, int R, int S2, bool USE_BF16_DOT, bool STREAM_W>
__global__ void __launch_bounds__(128, 6) draft_moe_fc2_red_m1_kernel(
    __nv_bfloat16 const* __restrict__ act_in,
    int const* __restrict__ topk_ids,
    float const* __restrict__ topk_weights,
    uint8_t const* __restrict__ w2_weight,
    uint8_t const* __restrict__ w2_sf_swizzled,
    float const* __restrict__ w2_g2,
    int g2_stride,
    __nv_bfloat16* __restrict__ out) {
  constexpr int KP = I / 16;  // 40
  constexpr size_t W_EXP_STRIDE = static_cast<size_t>(H) * (I / 2);
  constexpr size_t SF_EXP_STRIDE = static_cast<size_t>(H) * KP;

  pdl_wait();

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  int const row_in_warp = lane >> 2;  // 0..7
  int const sub_lane = lane & 3;      // 0..3

  int const n_tile = static_cast<int>(blockIdx.x);
  int const split = static_cast<int>(blockIdx.y);
  int const tile128 = n_tile >> 2;
  int const p = (n_tile & 3) * 8 + row_in_warp;
  int const row = tile128 * 128 + warp * 32 + p;
  size_t const sf_row_off = static_cast<size_t>(tile128) * (128 * KP) + p * 16 + warp * 4;

  float total = 0.f;
  for (int r = split; r < R; r += S2) {
    int const e = topk_ids[r];
    if (e < 0) continue;
    float const scale = topk_weights[r] * w2_g2[static_cast<size_t>(e) * g2_stride];
    uint4 const* q_v4 = reinterpret_cast<uint4 const*>(
        w2_weight + static_cast<size_t>(e) * W_EXP_STRIDE + static_cast<size_t>(row) * (I / 2));
    uint8_t const* sf_base = w2_sf_swizzled + static_cast<size_t>(e) * SF_EXP_STRIDE + sf_row_off;
    uint4 const* a_base = reinterpret_cast<uint4 const*>(act_in + static_cast<size_t>(r) * I);

    float part = 0.f;
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
      int const b = it * 4 + sub_lane;
      uint4 const qw = load_w_u4<STREAM_W>(q_v4 + b);
      int const sf_off = ((b >> 1) << 9) + ((b & 1) << 1);
      uint16_t const sf_raw = load_w_u16<STREAM_W>(reinterpret_cast<uint16_t const*>(sf_base + sf_off));
      float2 const sf = e4m3x2_to_f32x2(sf_raw);
      uint4 const a0 = __ldg(a_base + b * 4 + 0);
      uint4 const a1 = __ldg(a_base + b * 4 + 1);
      uint4 const a2 = __ldg(a_base + b * 4 + 2);
      uint4 const a3 = __ldg(a_base + b * 4 + 3);
      __nv_bfloat162 w0, w1, w2, w3;
      if constexpr (USE_BF16_DOT) {
        unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
        float d0 = dot8_bf16x2_u4(w0, w1, w2, w3, a0);
        unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
        d0 += dot8_bf16x2_u4(w0, w1, w2, w3, a1);
        part = fmaf(d0, sf.x, part);
        unpack_e2m1x8_to_bf16x2(qw.z, w0, w1, w2, w3);
        float d1 = dot8_bf16x2_u4(w0, w1, w2, w3, a2);
        unpack_e2m1x8_to_bf16x2(qw.w, w0, w1, w2, w3);
        d1 += dot8_bf16x2_u4(w0, w1, w2, w3, a3);
        part = fmaf(d1, sf.y, part);
      } else {
        unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
        float d0 = dot8_f32_bf16u4(w0, w1, w2, w3, a0);
        unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
        d0 += dot8_f32_bf16u4(w0, w1, w2, w3, a1);
        part = fmaf(d0, sf.x, part);
        unpack_e2m1x8_to_bf16x2(qw.z, w0, w1, w2, w3);
        float d1 = dot8_f32_bf16u4(w0, w1, w2, w3, a2);
        unpack_e2m1x8_to_bf16x2(qw.w, w0, w1, w2, w3);
        d1 += dot8_f32_bf16u4(w0, w1, w2, w3, a3);
        part = fmaf(d1, sf.y, part);
      }
    }
    total = fmaf(part, scale, total);
  }

  total += __shfl_xor_sync(0xffffffffu, total, 2);
  total += __shfl_xor_sync(0xffffffffu, total, 1);

  float partner = __shfl_down_sync(0xffffffffu, total, 4);
  if (sub_lane == 0 && (row_in_warp & 1) == 0) {
    __nv_bfloat162 val = __floats2bfloat162_rn(total, partner);
    red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(out + row), val);
  }

  pdl_finish_cta();
}

void run_draft_moe_m1(
    torch::Tensor x,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor w13_weight,
    torch::Tensor w13_sf_swizzled,
    torch::Tensor w13_g2,
    torch::Tensor w2_weight,
    torch::Tensor w2_sf_swizzled,
    torch::Tensor w2_g2,
    torch::Tensor act_buf,
    torch::Tensor out,
    int fc1_mode,
    int fc2_mode,
    bool use_bf16_dot,
    bool stream_w,
    bool use_pdl) {
  constexpr int H = 2560;
  constexpr int I = 640;
  constexpr int R = 10;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  auto const* x_ptr = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
  auto const* ids_ptr = topk_ids.data_ptr<int>();
  auto const* w_ptr = topk_weights.data_ptr<float>();
  auto const* w13_ptr = w13_weight.data_ptr<uint8_t>();
  auto const* sf13_ptr = reinterpret_cast<uint8_t const*>(w13_sf_swizzled.data_ptr());
  auto const* g13_ptr = w13_g2.data_ptr<float>();
  int g13_stride = static_cast<int>(w13_g2.stride(0));
  auto const* w2_ptr = w2_weight.data_ptr<uint8_t>();
  auto const* sf2_ptr = reinterpret_cast<uint8_t const*>(w2_sf_swizzled.data_ptr());
  auto const* g2_ptr = w2_g2.data_ptr<float>();
  int g2_stride = static_cast<int>(w2_g2.stride(0));
  auto* act_ptr = reinterpret_cast<__nv_bfloat16*>(act_buf.data_ptr<at::BFloat16>());
  auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  bool const need_zero = (fc2_mode >= 3);

  auto dispatch_fc1 = [&](auto rows_tag, auto dot_tag, auto sw_tag, auto zero_tag) {
    constexpr int RW = decltype(rows_tag)::value;
    constexpr bool BD = decltype(dot_tag)::value;
    constexpr bool SW = decltype(sw_tag)::value;
    constexpr bool ZO = decltype(zero_tag)::value;
    dim3 grid(I / (4 * RW), R);
    launch_pdl(
        draft_moe_fc1_m1_kernel<H, I, RW, BD, SW, ZO>,
        grid, dim3(128), 0, stream, use_pdl,
        x_ptr, ids_ptr, w13_ptr, sf13_ptr, g13_ptr, g13_stride, act_ptr, out_ptr);
  };

  auto dispatch_fc1_flags = [&](auto rows_tag) {
    if (use_bf16_dot) {
      if (stream_w) {
        if (need_zero) dispatch_fc1(rows_tag, std::true_type{}, std::true_type{}, std::true_type{});
        else dispatch_fc1(rows_tag, std::true_type{}, std::true_type{}, std::false_type{});
      } else {
        if (need_zero) dispatch_fc1(rows_tag, std::true_type{}, std::false_type{}, std::true_type{});
        else dispatch_fc1(rows_tag, std::true_type{}, std::false_type{}, std::false_type{});
      }
    } else {
      if (stream_w) {
        if (need_zero) dispatch_fc1(rows_tag, std::false_type{}, std::true_type{}, std::true_type{});
        else dispatch_fc1(rows_tag, std::false_type{}, std::true_type{}, std::false_type{});
      } else {
        if (need_zero) dispatch_fc1(rows_tag, std::false_type{}, std::false_type{}, std::true_type{});
        else dispatch_fc1(rows_tag, std::false_type{}, std::false_type{}, std::false_type{});
      }
    }
  };

  if (fc1_mode == 0) dispatch_fc1_flags(std::integral_constant<int, 2>{});
  else if (fc1_mode == 1) dispatch_fc1_flags(std::integral_constant<int, 4>{});
  else dispatch_fc1_flags(std::integral_constant<int, 8>{});

  auto dispatch_fc2_noatomic = [&](auto rows_tag, auto dot_tag, auto sw_tag) {
    constexpr int RW = decltype(rows_tag)::value;
    constexpr bool BD = decltype(dot_tag)::value;
    constexpr bool SW = decltype(sw_tag)::value;
    dim3 grid(H / (4 * RW));
    launch_pdl(
        draft_moe_fc2_noatomic_m1_kernel<H, I, R, RW, BD, SW>,
        grid, dim3(128), 0, stream, use_pdl,
        act_ptr, ids_ptr, w_ptr, w2_ptr, sf2_ptr, g2_ptr, g2_stride, out_ptr);
  };

  auto dispatch_fc2_red = [&](auto s2_tag, auto dot_tag, auto sw_tag) {
    constexpr int S2 = decltype(s2_tag)::value;
    constexpr bool BD = decltype(dot_tag)::value;
    constexpr bool SW = decltype(sw_tag)::value;
    dim3 grid(H / 32, S2);
    launch_pdl(
        draft_moe_fc2_red_m1_kernel<H, I, R, S2, BD, SW>,
        grid, dim3(128), 0, stream, use_pdl,
        act_ptr, ids_ptr, w_ptr, w2_ptr, sf2_ptr, g2_ptr, g2_stride, out_ptr);
  };

  if (fc2_mode <= 2) {
    auto go = [&](auto rows_tag) {
      if (use_bf16_dot && stream_w) dispatch_fc2_noatomic(rows_tag, std::true_type{}, std::true_type{});
      else if (use_bf16_dot) dispatch_fc2_noatomic(rows_tag, std::true_type{}, std::false_type{});
      else if (stream_w) dispatch_fc2_noatomic(rows_tag, std::false_type{}, std::true_type{});
      else dispatch_fc2_noatomic(rows_tag, std::false_type{}, std::false_type{});
    };
    if (fc2_mode == 0) go(std::integral_constant<int, 2>{});
    else if (fc2_mode == 1) go(std::integral_constant<int, 4>{});
    else go(std::integral_constant<int, 8>{});
  } else {
    auto go = [&](auto s2_tag) {
      if (use_bf16_dot && stream_w) dispatch_fc2_red(s2_tag, std::true_type{}, std::true_type{});
      else if (use_bf16_dot) dispatch_fc2_red(s2_tag, std::true_type{}, std::false_type{});
      else if (stream_w) dispatch_fc2_red(s2_tag, std::false_type{}, std::true_type{});
      else dispatch_fc2_red(s2_tag, std::false_type{}, std::false_type{});
    };
    if (fc2_mode == 3) go(std::integral_constant<int, 10>{});
    else if (fc2_mode == 4) go(std::integral_constant<int, 5>{});
    else go(std::integral_constant<int, 2>{});
  }
}

// ============================================================================
// 2. Draft Router GEMV + Softmax + TopK=10 (M=1, H=2560, E=512)
// ============================================================================

template <int H, int E, int ROWS_PER_CTA>
__global__ void __launch_bounds__(128, 8) router_gemv_m1_kernel(
    __nv_bfloat16 const* __restrict__ x,
    __nv_bfloat16 const* __restrict__ weight,
    float* __restrict__ logits_out) {
  static_assert(128 % ROWS_PER_CTA == 0);
  constexpr int TPR = 128 / ROWS_PER_CTA;
  constexpr int H_U4 = H / 8;

  pdl_wait();

  uint64_t const l2_pin = make_l2_evict_last_policy();
  int const row_local = threadIdx.x / TPR;
  int const sub = threadIdx.x % TPR;
  int const row = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + row_local;

  uint4 const* x_u4 = reinterpret_cast<uint4 const*>(x);
  uint4 const* w_u4 = reinterpret_cast<uint4 const*>(weight + static_cast<size_t>(row) * H);

  float acc = 0.f;
  #pragma unroll 4
  for (int i = sub; i < H_U4; i += TPR) {
    uint4 xv = __ldg(x_u4 + i);
    uint4 wv = load_u4_cached<2>(w_u4 + i, l2_pin);
    acc += dot8_bf16_u4_u4(wv, xv);
  }

  if constexpr (TPR == 32) acc += __shfl_xor_sync(0xffffffffu, acc, 16);
  acc += __shfl_xor_sync(0xffffffffu, acc, 8);
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);

  if (sub == 0) {
    logits_out[row] = acc;
  }

  pdl_finish_cta();
}

template <int E, int TOPK>
__global__ void __launch_bounds__(32, 1) router_softmax_topk_m1_kernel(
    float const* __restrict__ logits,
    float* __restrict__ topk_weights,
    int* __restrict__ topk_ids,
    bool renormalize) {
  static_assert(E == 512);
  constexpr int ITEMS = E / 32;  // 16 per lane, 0 __syncthreads(), 0 smem!

  pdl_wait();

  int const lane = threadIdx.x;
  float vals[ITEMS];
  float lmax = -1e30f;
  #pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    float v = logits[j * 32 + lane];
    vals[j] = v;
    lmax = fmaxf(lmax, v);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
  }

  float lsum = 0.f;
  #pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    float ex = __expf(vals[j] - lmax);
    vals[j] = ex;
    lsum += ex;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
  }
  float const inv_sum = 1.0f / lsum;
  #pragma unroll
  for (int j = 0; j < ITEMS; ++j) {
    vals[j] *= inv_sum;
  }

  float my_out_w = 0.f;
  int my_out_i = 0;
  float topk_sum = 0.f;

  #pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    float lv = vals[0];
    int lj = 0;
    #pragma unroll
    for (int j = 1; j < ITEMS; ++j) {
      if (vals[j] > lv) {
        lv = vals[j];
        lj = j;
      }
    }
    float bv = lv;
    int bi = lj * 32 + lane;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if ((bi & 31) == lane) {
      int const wj = bi >> 5;
      #pragma unroll
      for (int j = 0; j < ITEMS; ++j) {
        if (j == wj) vals[j] = -1e30f;
      }
    }
    topk_sum += bv;
    if (lane == k) {
      my_out_w = bv;
      my_out_i = bi;
    }
  }

  if (lane < TOPK) {
    float const inv_tk = renormalize ? (1.0f / topk_sum) : 1.0f;
    topk_weights[lane] = my_out_w * inv_tk;
    topk_ids[lane] = my_out_i;
  }

  pdl_finish_warp();
}

void run_router_topk_m1(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor logits_buf,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    int rows_per_cta,
    bool renormalize,
    bool use_pdl) {
  constexpr int H = 2560;
  constexpr int E = 512;
  constexpr int TOPK = 10;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  auto const* x_ptr = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
  auto const* w_ptr = reinterpret_cast<__nv_bfloat16 const*>(weight.data_ptr<at::BFloat16>());
  auto* l_ptr = logits_buf.data_ptr<float>();
  auto* tw_ptr = topk_weights.data_ptr<float>();
  auto* ti_ptr = topk_ids.data_ptr<int>();

  if (rows_per_cta == 4) {
    launch_pdl(router_gemv_m1_kernel<H, E, 4>, dim3(E / 4), dim3(128), 0, stream, use_pdl, x_ptr, w_ptr, l_ptr);
  } else {
    launch_pdl(router_gemv_m1_kernel<H, E, 8>, dim3(E / 8), dim3(128), 0, stream, use_pdl, x_ptr, w_ptr, l_ptr);
  }
  launch_pdl(router_softmax_topk_m1_kernel<E, TOPK>, dim3(1), dim3(32), 0, stream, use_pdl, l_ptr, tw_ptr, ti_ptr, renormalize);
}

// ============================================================================
// 3. Fused MTP Entry: GemmaRMSNorm(10240) + FP8/BF16 fc_hidden + embed_add (M=1)
// ============================================================================

static inline int get_sm_count_cached() {
  static int sm_cnt = []() {
    int dev = 0;
    int cnt = 188;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      cudaDeviceGetAttribute(&cnt, cudaDevAttrMultiProcessorCount, dev);
    }
    return (cnt > 0) ? cnt : 188;
  }();
  return sm_cnt;
}

template <int H, int HC, int ROWS_PER_CTA, bool W_IS_FP8, bool TOK_IS_I64>
__global__ void __launch_bounds__(128, (ROWS_PER_CTA >= 4 && W_IS_FP8 ? 2 : 3)) mtp_entry_norm_fc_m1_kernel(
    __nv_bfloat16 const* __restrict__ x_raw,
    __nv_bfloat16 const* __restrict__ norm_w,
    void const* __restrict__ w_fc,
    float const* __restrict__ s_fp8,
    void const* __restrict__ tok_id_ptr,
    __nv_bfloat16 const* __restrict__ embed_tbl,
    __nv_bfloat16* __restrict__ out,
    float eps) {
  static_assert(128 % ROWS_PER_CTA == 0);
  constexpr int TPR = 128 / ROWS_PER_CTA;
  constexpr int K_U4 = H / 8;
  constexpr int TOT_U4 = (HC * H) / 8;
  constexpr int TOTAL_TILES = H / ROWS_PER_CTA;

  __shared__ uint4 s_xn[TOT_U4];  // 20480 bytes
  __shared__ float s_wsum[4];

  pdl_wait();

  uint64_t const l2_pin = make_l2_evict_last_policy();
  uint4 const* xr_u4 = reinterpret_cast<uint4 const*>(x_raw);
  uint4 const* nw_u4 = reinterpret_cast<uint4 const*>(norm_w);

  float sq = 0.f;
  #pragma unroll 4
  for (int i = threadIdx.x; i < TOT_U4; i += 128) {
    uint4 xv = __ldg(xr_u4 + i);
    s_xn[i] = xv;
    float2 f0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xv.w));
    sq = fmaf(f0.x, f0.x, sq); sq = fmaf(f0.y, f0.y, sq);
    sq = fmaf(f1.x, f1.x, sq); sq = fmaf(f1.y, f1.y, sq);
    sq = fmaf(f2.x, f2.x, sq); sq = fmaf(f2.y, f2.y, sq);
    sq = fmaf(f3.x, f3.x, sq); sq = fmaf(f3.y, f3.y, sq);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if ((threadIdx.x & 31) == 0) s_wsum[threadIdx.x >> 5] = sq;
  __syncthreads();
  float tot_sq = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
  float inv_rms = rsqrtf(tot_sq * (1.0f / static_cast<float>(HC * H)) + eps);

  #pragma unroll 4
  for (int i = threadIdx.x; i < TOT_U4; i += 128) {
    uint4 xv = s_xn[i];
    uint4 wv = load_u4_cached<2>(nw_u4 + i, l2_pin);
    auto norm2 = [&](uint32_t xb, uint32_t wb) -> uint32_t {
      float2 xf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xb));
      float2 wf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wb));
      __nv_bfloat162 res = __floats2bfloat162_rn(
          xf.x * inv_rms * (1.0f + wf.x),
          xf.y * inv_rms * (1.0f + wf.y));
      return *reinterpret_cast<uint32_t*>(&res);
    };
    xv.x = norm2(xv.x, wv.x);
    xv.y = norm2(xv.y, wv.y);
    xv.z = norm2(xv.z, wv.z);
    xv.w = norm2(xv.w, wv.w);
    s_xn[i] = xv;
  }
  __syncthreads();

  int const row_local = threadIdx.x / TPR;
  int const sub = threadIdx.x % TPR;
  int64_t const tid_val = TOK_IS_I64
      ? reinterpret_cast<int64_t const*>(tok_id_ptr)[0]
      : static_cast<int64_t>(reinterpret_cast<int32_t const*>(tok_id_ptr)[0]);
  __nv_bfloat16 const* emb_row = embed_tbl + tid_val * H;

  for (int tile = static_cast<int>(blockIdx.x); tile < TOTAL_TILES; tile += static_cast<int>(gridDim.x)) {
    int const n = tile * ROWS_PER_CTA + row_local;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    if constexpr (W_IS_FP8) {
      uint4 const* w_u4 = reinterpret_cast<uint4 const*>(
          reinterpret_cast<uint8_t const*>(w_fc) + static_cast<size_t>(n) * H);
      #pragma unroll 2
      for (int b = sub; b < H / 16; b += TPR) {
        uint4 w16 = load_u4_cached<2>(w_u4 + b, l2_pin);
        __nv_bfloat162 wb0, wb1, wb2, wb3;
        e4m3x8_to_bf16x2x4(make_uint2(w16.x, w16.y), wb0, wb1, wb2, wb3);
        int k0 = b * 2;
        acc0 += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_xn[0 * K_U4 + k0]);
        acc1 += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_xn[1 * K_U4 + k0]);
        acc2 += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_xn[2 * K_U4 + k0]);
        acc3 += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_xn[3 * K_U4 + k0]);

        e4m3x8_to_bf16x2x4(make_uint2(w16.z, w16.w), wb0, wb1, wb2, wb3);
        int k1 = b * 2 + 1;
        acc0 += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_xn[0 * K_U4 + k1]);
        acc1 += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_xn[1 * K_U4 + k1]);
        acc2 += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_xn[2 * K_U4 + k1]);
        acc3 += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_xn[3 * K_U4 + k1]);
      }
    } else {
      uint4 const* w_u4 = reinterpret_cast<uint4 const*>(
          reinterpret_cast<__nv_bfloat16 const*>(w_fc) + static_cast<size_t>(n) * H);
      #pragma unroll 4
      for (int b = sub; b < K_U4; b += TPR) {
        uint4 wv = load_u4_cached<2>(w_u4 + b, l2_pin);
        acc0 += dot8_bf16_u4_u4(wv, s_xn[0 * K_U4 + b]);
        acc1 += dot8_bf16_u4_u4(wv, s_xn[1 * K_U4 + b]);
        acc2 += dot8_bf16_u4_u4(wv, s_xn[2 * K_U4 + b]);
        acc3 += dot8_bf16_u4_u4(wv, s_xn[3 * K_U4 + b]);
      }
    }

    if constexpr (TPR >= 32) {
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, 16);
      acc1 += __shfl_xor_sync(0xffffffffu, acc1, 16);
      acc2 += __shfl_xor_sync(0xffffffffu, acc2, 16);
      acc3 += __shfl_xor_sync(0xffffffffu, acc3, 16);
    }
    if constexpr (TPR >= 16) {
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, 8);
      acc1 += __shfl_xor_sync(0xffffffffu, acc1, 8);
      acc2 += __shfl_xor_sync(0xffffffffu, acc2, 8);
      acc3 += __shfl_xor_sync(0xffffffffu, acc3, 8);
    }
    if constexpr (TPR >= 8) {
      acc0 += __shfl_xor_sync(0xffffffffu, acc0, 4);
      acc1 += __shfl_xor_sync(0xffffffffu, acc1, 4);
      acc2 += __shfl_xor_sync(0xffffffffu, acc2, 4);
      acc3 += __shfl_xor_sync(0xffffffffu, acc3, 4);
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 2);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 2);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc2 += __shfl_xor_sync(0xffffffffu, acc2, 1);
    acc3 += __shfl_xor_sync(0xffffffffu, acc3, 1);

    if (sub == 0) {
      float sc = W_IS_FP8 ? s_fp8[n] : 1.0f;
      __nv_bfloat16 emb = emb_row[n];
      out[0 * H + n] = __hadd(__float2bfloat16(acc0 * sc), emb);
      out[1 * H + n] = __hadd(__float2bfloat16(acc1 * sc), emb);
      out[2 * H + n] = __hadd(__float2bfloat16(acc2 * sc), emb);
      out[3 * H + n] = __hadd(__float2bfloat16(acc3 * sc), emb);
    }
  }

  pdl_finish_cta();
}

void run_mtp_entry_norm_fc_m1(
    torch::Tensor x_raw,
    torch::Tensor norm_w,
    torch::Tensor w_fc,
    c10::optional<torch::Tensor> s_fp8,
    torch::Tensor tok_id,
    torch::Tensor embed_tbl,
    torch::Tensor out,
    double eps,
    int rows_per_cta,
    bool use_pdl) {
  constexpr int H = 2560;
  constexpr int HC = 4;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  auto const* xr = reinterpret_cast<__nv_bfloat16 const*>(x_raw.data_ptr<at::BFloat16>());
  auto const* nw = reinterpret_cast<__nv_bfloat16 const*>(norm_w.data_ptr<at::BFloat16>());
  void const* wf = w_fc.data_ptr();
  bool const is_fp8 = (w_fc.element_size() == 1);
  float const* sf = (is_fp8 && s_fp8.has_value() && s_fp8.value().defined())
      ? s_fp8.value().data_ptr<float>() : nullptr;
  void const* tid = tok_id.data_ptr();
  bool const is_i64 = (tok_id.scalar_type() == torch::kInt64);
  auto const* et = reinterpret_cast<__nv_bfloat16 const*>(embed_tbl.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  float feps = static_cast<float>(eps);
  int const sm_cnt = get_sm_count_cached();

  auto launch = [&](auto rpc_tag, auto fp8_tag, auto i64_tag) {
    constexpr int RPC = decltype(rpc_tag)::value;
    constexpr bool FP8 = decltype(fp8_tag)::value;
    constexpr bool I64 = decltype(i64_tag)::value;
    int const total_tiles = H / RPC;
    int const grid_x = (total_tiles > sm_cnt) ? sm_cnt : total_tiles;
    launch_pdl(
        mtp_entry_norm_fc_m1_kernel<H, HC, RPC, FP8, I64>,
        dim3(grid_x), dim3(128), 0, stream, use_pdl,
        xr, nw, wf, sf, tid, et, op, feps);
  };
  auto go_rpc = [&](auto rpc_tag) {
    if (is_fp8 && is_i64) launch(rpc_tag, std::true_type{}, std::true_type{});
    else if (is_fp8) launch(rpc_tag, std::true_type{}, std::false_type{});
    else if (is_i64) launch(rpc_tag, std::false_type{}, std::true_type{});
    else launch(rpc_tag, std::false_type{}, std::false_type{});
  };
  if (rows_per_cta == 4) go_rpc(std::integral_constant<int, 4>{});
  else if (rows_per_cta == 8) go_rpc(std::integral_constant<int, 8>{});
  else go_rpc(std::integral_constant<int, 16>{});
}

// ============================================================================
// 4. Draft HC Mix M=1 (K0 stats/apply/gate + 0-atomic NVFP4/FP8 K1 + FP8 perm K2)
// ============================================================================

template <int HS, int HC, bool FUSE_APPLY, bool FUSE_SHARED, bool FUSE_GATE>
__global__ void __launch_bounds__(320, 4) hc_k0_stats_m1_kernel(
    __nv_bfloat16 const* __restrict__ hyper_input,
    __nv_bfloat16 const* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ applied_out,
    __nv_bfloat16* __restrict__ normed_out,
    float* __restrict__ inv_rms_out,
    __nv_bfloat16 const* __restrict__ inject_w,
    float* __restrict__ gate_partials_out,
    __nv_bfloat16 const* __restrict__ apply_block,
    float const* __restrict__ apply_partials,
    int prev_splits,
    __nv_bfloat16 const* __restrict__ apply_shared,
    float const* __restrict__ apply_sgate,
    float eps) {
  constexpr int K = HS * HC;
  constexpr int HS_U4 = HS / 8;  // 320 uint4s -> 1 uint4 per thread, 0 s_x smem!
  static_assert(HS_U4 == 320);
  __shared__ float s_wred[10];
  __shared__ float s_gred[HC][10];

  pdl_wait();

  int const c = static_cast<int>(blockIdx.x);
  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;

  float a_coeff = 0.f;
  float sgate_val = 0.f;
  if constexpr (FUSE_APPLY) {
    float tot = 0.f;
    for (int ps = 0; ps < prev_splits; ++ps) {
      tot += apply_partials[ps * HC + c];
    }
    a_coeff = 2.0f / (1.0f + __expf(-tot * (1.0f / static_cast<float>(HC))));
    if constexpr (FUSE_SHARED) {
      sgate_val = apply_sgate[0];
    }
  }

  uint4 const* in_u4 = reinterpret_cast<uint4 const*>(hyper_input + c * HS);
  uint4* app_u4 = FUSE_APPLY ? reinterpret_cast<uint4*>(applied_out + c * HS) : nullptr;
  uint4 const* blk_u4 = FUSE_APPLY ? reinterpret_cast<uint4 const*>(apply_block) : nullptr;
  uint4 const* sh_u4 = (FUSE_APPLY && FUSE_SHARED) ? reinterpret_cast<uint4 const*>(apply_shared) : nullptr;

  uint4 rv = __ldg(in_u4 + tid);
  float2 r0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&rv.x));
  float2 r1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&rv.y));
  float2 r2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&rv.z));
  float2 r3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&rv.w));
  if constexpr (FUSE_APPLY) {
    uint4 yv = __ldg(blk_u4 + tid);
    float2 y0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&yv.x));
    float2 y1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&yv.y));
    float2 y2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&yv.z));
    float2 y3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&yv.w));
    if constexpr (FUSE_SHARED) {
      uint4 sv = __ldg(sh_u4 + tid);
      float2 s0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&sv.x));
      float2 s1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&sv.y));
      float2 s2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&sv.z));
      float2 s3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&sv.w));
      y0 = __bfloat1622float2(__floats2bfloat162_rn(fmaf(sgate_val, s0.x, y0.x), fmaf(sgate_val, s0.y, y0.y)));
      y1 = __bfloat1622float2(__floats2bfloat162_rn(fmaf(sgate_val, s1.x, y1.x), fmaf(sgate_val, s1.y, y1.y)));
      y2 = __bfloat1622float2(__floats2bfloat162_rn(fmaf(sgate_val, s2.x, y2.x), fmaf(sgate_val, s2.y, y2.y)));
      y3 = __bfloat1622float2(__floats2bfloat162_rn(fmaf(sgate_val, s3.x, y3.x), fmaf(sgate_val, s3.y, y3.y)));
    }
    __nv_bfloat162 b0 = __floats2bfloat162_rn(fmaf(a_coeff, y0.x, r0.x), fmaf(a_coeff, y0.y, r0.y));
    __nv_bfloat162 b1 = __floats2bfloat162_rn(fmaf(a_coeff, y1.x, r1.x), fmaf(a_coeff, y1.y, r1.y));
    __nv_bfloat162 b2 = __floats2bfloat162_rn(fmaf(a_coeff, y2.x, r2.x), fmaf(a_coeff, y2.y, r2.y));
    __nv_bfloat162 b3 = __floats2bfloat162_rn(fmaf(a_coeff, y3.x, r3.x), fmaf(a_coeff, y3.y, r3.y));
    uint4 out_v;
    out_v.x = *reinterpret_cast<uint32_t*>(&b0);
    out_v.y = *reinterpret_cast<uint32_t*>(&b1);
    out_v.z = *reinterpret_cast<uint32_t*>(&b2);
    out_v.w = *reinterpret_cast<uint32_t*>(&b3);
    app_u4[tid] = out_v;
    r0 = __bfloat1622float2(b0);
    r1 = __bfloat1622float2(b1);
    r2 = __bfloat1622float2(b2);
    r3 = __bfloat1622float2(b3);
  }
  float sq = r0.x * r0.x;
  sq = fmaf(r0.y, r0.y, sq);
  sq = fmaf(r1.x, r1.x, sq); sq = fmaf(r1.y, r1.y, sq);
  sq = fmaf(r2.x, r2.x, sq); sq = fmaf(r2.y, r2.y, sq);
  sq = fmaf(r3.x, r3.x, sq); sq = fmaf(r3.y, r3.y, sq);

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if (lane == 0) s_wred[warp] = sq;
  __syncthreads();
  float tot_sq = s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3] + s_wred[4] +
                 s_wred[5] + s_wred[6] + s_wred[7] + s_wred[8] + s_wred[9];
  float inv_rms = rsqrtf(tot_sq * (1.0f / static_cast<float>(HS)) + eps);
  if (tid == 0) inv_rms_out[c] = inv_rms;

  uint4 const* nw_u4 = reinterpret_cast<uint4 const*>(norm_w + c * HS);
  uint4* nm_u4 = reinterpret_cast<uint4*>(normed_out + c * HS);
  uint4 wv = __ldg(nw_u4 + tid);
  float2 w0 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wv.x));
  float2 w1 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wv.y));
  float2 w2 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wv.z));
  float2 w3 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&wv.w));
  __nv_bfloat162 n0 = __floats2bfloat162_rn(r0.x * inv_rms * (1.0f + w0.x), r0.y * inv_rms * (1.0f + w0.y));
  __nv_bfloat162 n1 = __floats2bfloat162_rn(r1.x * inv_rms * (1.0f + w1.x), r1.y * inv_rms * (1.0f + w1.y));
  __nv_bfloat162 n2 = __floats2bfloat162_rn(r2.x * inv_rms * (1.0f + w2.x), r2.y * inv_rms * (1.0f + w2.y));
  __nv_bfloat162 n3 = __floats2bfloat162_rn(r3.x * inv_rms * (1.0f + w3.x), r3.y * inv_rms * (1.0f + w3.y));
  uint4 nv;
  nv.x = *reinterpret_cast<uint32_t*>(&n0);
  nv.y = *reinterpret_cast<uint32_t*>(&n1);
  nv.z = *reinterpret_cast<uint32_t*>(&n2);
  nv.w = *reinterpret_cast<uint32_t*>(&n3);
  nm_u4[tid] = nv;

  if constexpr (FUSE_GATE) {
    #pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
      uint4 const* iw_u4 = reinterpret_cast<uint4 const*>(inject_w + cc * K + c * HS);
      uint4 gv = __ldg(iw_u4 + tid);
      float v = dot8_bf16_u4_u4(nv, gv);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
      if (lane == 0) s_gred[cc][warp] = v;
    }
    __syncthreads();
    if (tid < HC) {
      gate_partials_out[c * HC + tid] =
          s_gred[tid][0] + s_gred[tid][1] + s_gred[tid][2] + s_gred[tid][3] + s_gred[tid][4] +
          s_gred[tid][5] + s_gred[tid][6] + s_gred[tid][7] + s_gred[tid][8] + s_gred[tid][9];
    }
  }

  pdl_finish_cta();
}

template <int K, int LOWRANK, int ROWS_PER_CTA>
__global__ void __launch_bounds__(128, 4) hc_down_nvfp4_m1_kernel(
    __nv_bfloat16 const* __restrict__ normed,
    uint8_t const* __restrict__ wq,
    uint8_t const* __restrict__ bs,
    float const* __restrict__ gs,
    __nv_bfloat16* __restrict__ t_act,
    float inv_hc) {
  static_assert(ROWS_PER_CTA == 2 || ROWS_PER_CTA == 4);
  constexpr int TPR = 128 / ROWS_PER_CTA;
  constexpr int K_U4 = (K / 2) / 16;
  constexpr int KP = K / 16;

  __shared__ float s_red[ROWS_PER_CTA][4];

  pdl_wait();

  uint64_t const l2_pin = make_l2_evict_last_policy();
  int const row_local = threadIdx.x / TPR;
  int const sub = threadIdx.x % TPR;
  int const n = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + row_local;

  uint4 const* q_u4 = reinterpret_cast<uint4 const*>(wq + static_cast<size_t>(n) * (K / 2));
  uint16_t const* s_u16 = reinterpret_cast<uint16_t const*>(bs + static_cast<size_t>(n) * KP);
  uint4 const* x_u4 = reinterpret_cast<uint4 const*>(normed);

  float acc = 0.f;
  #pragma unroll 4
  for (int b = sub; b < K_U4; b += TPR) {
    uint4 qw = load_u4_cached<2>(q_u4 + b, l2_pin);
    uint16_t sf2 = load_u16_cached<2>(s_u16 + b, l2_pin);
    float2 sf = e4m3x2_to_f32x2(sf2);
    uint4 x0 = __ldg(x_u4 + b * 4 + 0);
    uint4 x1 = __ldg(x_u4 + b * 4 + 1);
    uint4 x2 = __ldg(x_u4 + b * 4 + 2);
    uint4 x3 = __ldg(x_u4 + b * 4 + 3);
    __nv_bfloat162 w0, w1, w2, w3;
    unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
    float d0 = dot8_bf16x2_u4(w0, w1, w2, w3, x0);
    unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
    d0 += dot8_bf16x2_u4(w0, w1, w2, w3, x1);
    acc = fmaf(d0, sf.x, acc);

    unpack_e2m1x8_to_bf16x2(qw.z, w0, w1, w2, w3);
    float d1 = dot8_bf16x2_u4(w0, w1, w2, w3, x2);
    unpack_e2m1x8_to_bf16x2(qw.w, w0, w1, w2, w3);
    d1 += dot8_bf16x2_u4(w0, w1, w2, w3, x3);
    acc = fmaf(d1, sf.y, acc);
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);

  if constexpr (TPR == 32) {
    if (sub == 0) {
      float a = acc * gs[n] * inv_hc;
      t_act[n] = __float2bfloat16(a / (1.0f + __expf(-a)));
    }
  } else {
    int w_in_row = sub >> 5;
    if ((sub & 31) == 0) s_red[row_local][w_in_row] = acc;
    __syncthreads();
    if (sub == 0) {
      float a = (s_red[row_local][0] + s_red[row_local][1]) * gs[n] * inv_hc;
      t_act[n] = __float2bfloat16(a / (1.0f + __expf(-a)));
    }
  }

  pdl_finish_cta();
}

template <int K, int LOWRANK, int ROWS_PER_CTA>
__global__ void __launch_bounds__(128, 4) hc_down_fp8_m1_kernel(
    __nv_bfloat16 const* __restrict__ normed,
    uint8_t const* __restrict__ w_down,
    float const* __restrict__ s_down,
    __nv_bfloat16* __restrict__ t_act,
    float inv_hc) {
  static_assert(ROWS_PER_CTA == 2 || ROWS_PER_CTA == 4);
  constexpr int TPR = 128 / ROWS_PER_CTA;
  constexpr int K_U4 = K / 16;  // 640 uint4s of FP8 (16 weights each)

  __shared__ float s_red[ROWS_PER_CTA][4];

  pdl_wait();

  uint64_t const l2_pin = make_l2_evict_last_policy();
  int const row_local = threadIdx.x / TPR;
  int const sub = threadIdx.x % TPR;
  int const n = static_cast<int>(blockIdx.x) * ROWS_PER_CTA + row_local;

  uint4 const* w_u4 = reinterpret_cast<uint4 const*>(w_down + static_cast<size_t>(n) * K);
  uint4 const* x_u4 = reinterpret_cast<uint4 const*>(normed);

  float acc = 0.f;
  #pragma unroll 4
  for (int b = sub; b < K_U4; b += TPR) {
    uint4 w16 = load_u4_cached<2>(w_u4 + b, l2_pin);
    uint4 x0 = __ldg(x_u4 + b * 2 + 0);
    uint4 x1 = __ldg(x_u4 + b * 2 + 1);
    __nv_bfloat162 wb0, wb1, wb2, wb3;
    e4m3x8_to_bf16x2x4(make_uint2(w16.x, w16.y), wb0, wb1, wb2, wb3);
    acc += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, x0);
    e4m3x8_to_bf16x2x4(make_uint2(w16.z, w16.w), wb0, wb1, wb2, wb3);
    acc += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, x1);
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);

  if constexpr (TPR == 32) {
    if (sub == 0) {
      float a = acc * s_down[n] * inv_hc;
      t_act[n] = __float2bfloat16(a / (1.0f + __expf(-a)));
    }
  } else {
    int w_in_row = sub >> 5;
    if ((sub & 31) == 0) s_red[row_local][w_in_row] = acc;
    __syncthreads();
    if (sub == 0) {
      float a = (s_red[row_local][0] + s_red[row_local][1]) * s_down[n] * inv_hc;
      t_act[n] = __float2bfloat16(a / (1.0f + __expf(-a)));
    }
  }

  pdl_finish_cta();
}

template <int HS, int HC, int LOWRANK, int J_PER_CTA, bool W_UP_PERMUTED>
__global__ void __launch_bounds__(128, 4) hc_up_fp8_m1_kernel(
    __nv_bfloat16 const* __restrict__ normed,
    uint8_t const* __restrict__ w_up,
    float const* __restrict__ s_up,
    __nv_bfloat16 const* __restrict__ t_act,
    __nv_bfloat16* __restrict__ out,
    float inv_hc) {
  static_assert(J_PER_CTA == 8 || J_PER_CTA == 16);
  constexpr int JC = J_PER_CTA * HC;
  constexpr int TPR = 128 / JC;
  constexpr int R_U4 = LOWRANK / 16;

  __shared__ uint4 s_t[LOWRANK / 8];
  __shared__ float s_gate[J_PER_CTA][HC];

  pdl_wait();

  uint64_t const l2_pin = make_l2_evict_last_policy();
  uint4 const* t_u4 = reinterpret_cast<uint4 const*>(t_act);
  if (threadIdx.x < LOWRANK / 8) {
    s_t[threadIdx.x] = __ldg(t_u4 + threadIdx.x);
  }
  __syncthreads();

  int const jc_local = threadIdx.x / TPR;
  int const sub = threadIdx.x % TPR;
  int const j_local = jc_local / HC;
  int const c = jc_local % HC;
  int const j = static_cast<int>(blockIdx.x) * J_PER_CTA + j_local;
  int const w_row = W_UP_PERMUTED ? (j * HC + c) : (c * HS + j);

  uint4 const* w_u4 = reinterpret_cast<uint4 const*>(w_up + static_cast<size_t>(w_row) * LOWRANK);
  float acc = 0.f;
  #pragma unroll
  for (int b = sub; b < R_U4; b += TPR) {
    uint4 w16 = load_u4_cached<2>(w_u4 + b, l2_pin);
    __nv_bfloat162 wb0, wb1, wb2, wb3;
    e4m3x8_to_bf16x2x4(make_uint2(w16.x, w16.y), wb0, wb1, wb2, wb3);
    acc += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_t[b * 2 + 0]);
    e4m3x8_to_bf16x2x4(make_uint2(w16.z, w16.w), wb0, wb1, wb2, wb3);
    acc += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_t[b * 2 + 1]);
  }
  if constexpr (TPR == 4) acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);

  if (sub == 0) {
    s_gate[j_local][c] = 1.0f / (1.0f + __expf(-(acc * s_up[w_row])));
  }
  __syncthreads();

  if (threadIdx.x < J_PER_CTA) {
    int jj = static_cast<int>(blockIdx.x) * J_PER_CTA + threadIdx.x;
    float sum = 0.f;
    #pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
      sum = fmaf(s_gate[threadIdx.x][cc], __bfloat162float(normed[cc * HS + jj]), sum);
    }
    out[jj] = __float2bfloat16(sum * inv_hc);
  }

  pdl_finish_cta();
}

void run_hc_k0_stats_m1(
    torch::Tensor hyper_input,
    torch::Tensor norm_w,
    c10::optional<torch::Tensor> applied_out,
    torch::Tensor normed_out,
    torch::Tensor inv_rms_out,
    c10::optional<torch::Tensor> inject_w,
    c10::optional<torch::Tensor> gate_partials_out,
    c10::optional<torch::Tensor> apply_block,
    c10::optional<torch::Tensor> apply_partials,
    c10::optional<torch::Tensor> apply_shared,
    c10::optional<torch::Tensor> apply_sgate,
    double eps,
    bool use_pdl) {
  constexpr int HS = 2560;
  constexpr int HC = 4;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  bool const fuse_apply = applied_out.has_value() && applied_out.value().defined();
  bool const fuse_shared = fuse_apply && apply_shared.has_value() && apply_shared.value().defined();
  bool const fuse_gate = inject_w.has_value() && inject_w.value().defined() &&
                         gate_partials_out.has_value() && gate_partials_out.value().defined();

  auto const* hi = reinterpret_cast<__nv_bfloat16 const*>(hyper_input.data_ptr<at::BFloat16>());
  auto const* nw = reinterpret_cast<__nv_bfloat16 const*>(norm_w.data_ptr<at::BFloat16>());
  auto* ao = fuse_apply ? reinterpret_cast<__nv_bfloat16*>(applied_out.value().data_ptr<at::BFloat16>()) : nullptr;
  auto* no = reinterpret_cast<__nv_bfloat16*>(normed_out.data_ptr<at::BFloat16>());
  auto* ir = inv_rms_out.data_ptr<float>();
  auto const* iw = fuse_gate ? reinterpret_cast<__nv_bfloat16 const*>(inject_w.value().data_ptr<at::BFloat16>()) : nullptr;
  auto* gp = fuse_gate ? gate_partials_out.value().data_ptr<float>() : nullptr;
  auto const* ab = fuse_apply ? reinterpret_cast<__nv_bfloat16 const*>(apply_block.value().data_ptr<at::BFloat16>()) : nullptr;
  auto const* ap = fuse_apply ? apply_partials.value().data_ptr<float>() : nullptr;
  int prev_splits = fuse_apply ? static_cast<int>(apply_partials.value().size(1)) : 0;
  auto const* ash = fuse_shared ? reinterpret_cast<__nv_bfloat16 const*>(apply_shared.value().data_ptr<at::BFloat16>()) : nullptr;
  auto const* asg = fuse_shared ? apply_sgate.value().data_ptr<float>() : nullptr;
  float feps = static_cast<float>(eps);

  auto go = [&](auto a_tag, auto s_tag, auto g_tag) {
    constexpr bool FA = decltype(a_tag)::value;
    constexpr bool FS = decltype(s_tag)::value;
    constexpr bool FG = decltype(g_tag)::value;
    launch_pdl(
        hc_k0_stats_m1_kernel<HS, HC, FA, FS, FG>,
        dim3(HC), dim3(320), 0, stream, use_pdl,
        hi, nw, ao, no, ir, iw, gp, ab, ap, prev_splits, ash, asg, feps);
  };
  if (fuse_apply) {
    if (fuse_shared) {
      if (fuse_gate) go(std::true_type{}, std::true_type{}, std::true_type{});
      else go(std::true_type{}, std::true_type{}, std::false_type{});
    } else {
      if (fuse_gate) go(std::true_type{}, std::false_type{}, std::true_type{});
      else go(std::true_type{}, std::false_type{}, std::false_type{});
    }
  } else {
    if (fuse_gate) go(std::false_type{}, std::false_type{}, std::true_type{});
    else go(std::false_type{}, std::false_type{}, std::false_type{});
  }
}

void run_hc_mix_nvfp4_k2_fp8_m1(
    torch::Tensor normed,
    torch::Tensor wq_down,
    torch::Tensor bs_down,
    torch::Tensor gs_down,
    torch::Tensor w_up_perm,
    torch::Tensor s_up_perm,
    torch::Tensor t_act_buf,
    torch::Tensor out,
    int k1_rpc,
    int k2_jpc,
    bool use_pdl) {
  constexpr int HS = 2560;
  constexpr int HC = 4;
  constexpr int K = HS * HC;
  constexpr int LOWRANK = 320;
  float inv_hc = 0.25f;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  auto const* nm = reinterpret_cast<__nv_bfloat16 const*>(normed.data_ptr<at::BFloat16>());
  auto const* wq = wq_down.data_ptr<uint8_t>();
  auto const* bs = reinterpret_cast<uint8_t const*>(bs_down.data_ptr());
  auto const* gs = gs_down.data_ptr<float>();
  auto const* wu = reinterpret_cast<uint8_t const*>(w_up_perm.data_ptr());
  auto const* su = s_up_perm.data_ptr<float>();
  auto* ta = reinterpret_cast<__nv_bfloat16*>(t_act_buf.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  if (k1_rpc == 2) {
    launch_pdl(hc_down_nvfp4_m1_kernel<K, LOWRANK, 2>, dim3(LOWRANK / 2), dim3(128), 0, stream, use_pdl,
               nm, wq, bs, gs, ta, inv_hc);
  } else {
    launch_pdl(hc_down_nvfp4_m1_kernel<K, LOWRANK, 4>, dim3(LOWRANK / 4), dim3(128), 0, stream, use_pdl,
               nm, wq, bs, gs, ta, inv_hc);
  }
  if (k2_jpc == 8) {
    launch_pdl(hc_up_fp8_m1_kernel<HS, HC, LOWRANK, 8, true>, dim3(HS / 8), dim3(128), 0, stream, use_pdl,
               nm, wu, su, ta, op, inv_hc);
  } else {
    launch_pdl(hc_up_fp8_m1_kernel<HS, HC, LOWRANK, 16, true>, dim3(HS / 16), dim3(128), 0, stream, use_pdl,
               nm, wu, su, ta, op, inv_hc);
  }
}

void run_hc_mix_fp8_m1(
    torch::Tensor normed,
    torch::Tensor w_down,
    torch::Tensor s_down,
    torch::Tensor w_up,
    torch::Tensor s_up,
    torch::Tensor t_act_buf,
    torch::Tensor out,
    bool w_up_permuted,
    int k1_rpc,
    int k2_jpc,
    bool use_pdl) {
  constexpr int HS = 2560;
  constexpr int HC = 4;
  constexpr int K = HS * HC;
  constexpr int LOWRANK = 320;
  float inv_hc = 0.25f;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  auto const* nm = reinterpret_cast<__nv_bfloat16 const*>(normed.data_ptr<at::BFloat16>());
  auto const* wd = reinterpret_cast<uint8_t const*>(w_down.data_ptr());
  auto const* sd = s_down.data_ptr<float>();
  auto const* wu = reinterpret_cast<uint8_t const*>(w_up.data_ptr());
  auto const* su = s_up.data_ptr<float>();
  auto* ta = reinterpret_cast<__nv_bfloat16*>(t_act_buf.data_ptr<at::BFloat16>());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  if (k1_rpc == 2) {
    launch_pdl(hc_down_fp8_m1_kernel<K, LOWRANK, 2>, dim3(LOWRANK / 2), dim3(128), 0, stream, use_pdl,
               nm, wd, sd, ta, inv_hc);
  } else {
    launch_pdl(hc_down_fp8_m1_kernel<K, LOWRANK, 4>, dim3(LOWRANK / 4), dim3(128), 0, stream, use_pdl,
               nm, wd, sd, ta, inv_hc);
  }
  auto launch_k2 = [&](auto jpc_tag, auto perm_tag) {
    constexpr int JPC = decltype(jpc_tag)::value;
    constexpr bool PERM = decltype(perm_tag)::value;
    launch_pdl(hc_up_fp8_m1_kernel<HS, HC, LOWRANK, JPC, PERM>, dim3(HS / JPC), dim3(128), 0, stream, use_pdl,
               nm, wu, su, ta, op, inv_hc);
  };
  if (k2_jpc == 8) {
    if (w_up_permuted) launch_k2(std::integral_constant<int, 8>{}, std::true_type{});
    else launch_k2(std::integral_constant<int, 8>{}, std::false_type{});
  } else {
    if (w_up_permuted) launch_k2(std::integral_constant<int, 16>{}, std::true_type{});
    else launch_k2(std::integral_constant<int, 16>{}, std::false_type{});
  }
}

// ============================================================================
// 5. Draft Linear NVFP4 GEMV M=1 (QKV K=2560 & Sigmoid-Gated O K=6144 strided gate)
// ============================================================================

template <int K, int ROWS_PER_CTA, bool SIGMOID_GATE, bool PER_CHANNEL>
__global__ void __launch_bounds__(128, 4) nvfp4_linear_gemv_m1_kernel(
    __nv_bfloat16 const* __restrict__ x,
    __nv_bfloat16 const* __restrict__ gate,
    int gate_head_stride_u4,  // stride_gh / 8 (head_dim=256 -> 32 uint4s per head)
    uint8_t const* __restrict__ wq,
    uint8_t const* __restrict__ bs,
    float const* __restrict__ gscale,
    __nv_bfloat16* __restrict__ out,
    int N) {
  static_assert(128 % ROWS_PER_CTA == 0);
  constexpr int TPR = 128 / ROWS_PER_CTA;
  constexpr int K_U4 = (K / 2) / 16;
  constexpr int KP = K / 16;

  __shared__ uint4 s_x[K / 8];

  pdl_wait();

  uint4 const* x_u4 = reinterpret_cast<uint4 const*>(x);
  if constexpr (SIGMOID_GATE) {
    uint4 const* g_u4 = reinterpret_cast<uint4 const*>(gate);
    #pragma unroll 4
    for (int i = threadIdx.x; i < K / 8; i += 128) {
      int const head = i >> 5;   // i / 32 (256 bf16 = 32 uint4 per head)
      int const off = i & 31;
      uint4 xv = __ldg(x_u4 + i);
      uint4 gv = __ldg(g_u4 + head * gate_head_stride_u4 + off);
      auto sigmul2 = [&](uint32_t xb, uint32_t gb) -> uint32_t {
        float2 xf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&xb));
        float2 gf = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&gb));
        __nv_bfloat162 r = __floats2bfloat162_rn(
            xf.x / (1.0f + __expf(-gf.x)),
            xf.y / (1.0f + __expf(-gf.y)));
        return *reinterpret_cast<uint32_t*>(&r);
      };
      xv.x = sigmul2(xv.x, gv.x);
      xv.y = sigmul2(xv.y, gv.y);
      xv.z = sigmul2(xv.z, gv.z);
      xv.w = sigmul2(xv.w, gv.w);
      s_x[i] = xv;
    }
  } else {
    #pragma unroll 4
    for (int i = threadIdx.x; i < K / 8; i += 128) {
      s_x[i] = __ldg(x_u4 + i);
    }
  }
  __syncthreads();

  uint64_t const l2_pin = make_l2_evict_last_policy();
  int const row_local = threadIdx.x / TPR;
  int const sub = threadIdx.x % TPR;
  int const total_tiles = (N + ROWS_PER_CTA - 1) / ROWS_PER_CTA;

  for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x)) {
    int const n = tile * ROWS_PER_CTA + row_local;
    bool const valid = (n < N);
    int const n_safe = valid ? n : (N - 1);

    uint4 const* q_u4 = reinterpret_cast<uint4 const*>(wq + static_cast<size_t>(n_safe) * (K / 2));
    uint16_t const* s_u16 = reinterpret_cast<uint16_t const*>(bs + static_cast<size_t>(n_safe) * KP);

    float acc = 0.f;
    #pragma unroll 4
    for (int b = sub; b < K_U4; b += TPR) {
      uint4 qw = load_u4_cached<2>(q_u4 + b, l2_pin);
      uint16_t sf2 = load_u16_cached<2>(s_u16 + b, l2_pin);
      float2 sf = e4m3x2_to_f32x2(sf2);
      uint4 x0 = s_x[b * 4 + 0];
      uint4 x1 = s_x[b * 4 + 1];
      uint4 x2 = s_x[b * 4 + 2];
      uint4 x3 = s_x[b * 4 + 3];
      __nv_bfloat162 w0, w1, w2, w3;
      unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
      float d0 = dot8_bf16x2_u4(w0, w1, w2, w3, x0);
      unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
      d0 += dot8_bf16x2_u4(w0, w1, w2, w3, x1);
      acc = fmaf(d0, sf.x, acc);
      unpack_e2m1x8_to_bf16x2(qw.z, w0, w1, w2, w3);
      float d1 = dot8_bf16x2_u4(w0, w1, w2, w3, x2);
      unpack_e2m1x8_to_bf16x2(qw.w, w0, w1, w2, w3);
      d1 += dot8_bf16x2_u4(w0, w1, w2, w3, x3);
      acc = fmaf(d1, sf.y, acc);
    }

    if constexpr (TPR >= 16) acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    if constexpr (TPR >= 8)  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    if constexpr (TPR >= 4)  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if constexpr (TPR >= 2)  acc += __shfl_xor_sync(0xffffffffu, acc, 1);

    if (valid && sub == 0) {
      float g = PER_CHANNEL ? gscale[n] : gscale[0];
      out[n] = __float2bfloat16(acc * g);
    }
  }

  pdl_finish_cta();
}

void run_nvfp4_gemv_m1(
    torch::Tensor x,
    torch::Tensor wq,
    torch::Tensor bs,
    torch::Tensor gscale,
    torch::Tensor out,
    int rows_per_cta,
    bool use_pdl) {
  int N = static_cast<int>(wq.size(0));
  int K = static_cast<int>(x.size(1));
  TORCH_CHECK(K == 2560, "sm120_draft_fast nvfp4_gemv expects K=2560");
  bool pc = gscale.numel() > 1;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  auto const* xp = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
  auto const* qp = wq.data_ptr<uint8_t>();
  auto const* sp = reinterpret_cast<uint8_t const*>(bs.data_ptr());
  auto const* gp = gscale.data_ptr<float>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  int const max_grid = 2 * get_sm_count_cached();

  auto go = [&](auto rpc_tag) {
    constexpr int RPC = decltype(rpc_tag)::value;
    int total_tiles = (N + RPC - 1) / RPC;
    int grid_x = (total_tiles > max_grid) ? max_grid : total_tiles;
    dim3 grid(grid_x);
    if (pc) {
      launch_pdl(nvfp4_linear_gemv_m1_kernel<2560, RPC, false, true>, grid, dim3(128), 0, stream, use_pdl,
                 xp, xp, 32, qp, sp, gp, op, N);
    } else {
      launch_pdl(nvfp4_linear_gemv_m1_kernel<2560, RPC, false, false>, grid, dim3(128), 0, stream, use_pdl,
                 xp, xp, 32, qp, sp, gp, op, N);
    }
  };
  if (rows_per_cta == 16) go(std::integral_constant<int, 16>{});
  else if (rows_per_cta == 32) go(std::integral_constant<int, 32>{});
  else go(std::integral_constant<int, 64>{});
}

void run_nvfp4_sigmoid_gemv_m1(
    torch::Tensor attn,
    torch::Tensor gate,
    int stride_gh,
    torch::Tensor wq,
    torch::Tensor bs,
    torch::Tensor gscale,
    torch::Tensor out,
    int rows_per_cta,
    bool use_pdl) {
  int N = static_cast<int>(wq.size(0));
  int K = static_cast<int>(attn.size(1));
  TORCH_CHECK(K == 6144 && (stride_gh % 8 == 0), "sm120_draft_fast nvfp4_sigmoid_gemv expects K=6144, stride_gh%8==0");
  bool pc = gscale.numel() > 1;
  int gh_u4 = stride_gh / 8;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  auto const* ap = reinterpret_cast<__nv_bfloat16 const*>(attn.data_ptr<at::BFloat16>());
  auto const* gp_in = reinterpret_cast<__nv_bfloat16 const*>(gate.data_ptr<at::BFloat16>());
  auto const* qp = wq.data_ptr<uint8_t>();
  auto const* sp = reinterpret_cast<uint8_t const*>(bs.data_ptr());
  auto const* gs = gscale.data_ptr<float>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  auto go = [&](auto rpc_tag) {
    constexpr int RPC = decltype(rpc_tag)::value;
    dim3 grid((N + RPC - 1) / RPC);
    if (pc) {
      launch_pdl(nvfp4_linear_gemv_m1_kernel<6144, RPC, true, true>, grid, dim3(128), 0, stream, use_pdl,
                 ap, gp_in, gh_u4, qp, sp, gs, op, N);
    } else {
      launch_pdl(nvfp4_linear_gemv_m1_kernel<6144, RPC, true, false>, grid, dim3(128), 0, stream, use_pdl,
                 ap, gp_in, gh_u4, qp, sp, gs, op, N);
    }
  };
  if (rows_per_cta == 8) go(std::integral_constant<int, 8>{});
  else if (rows_per_cta == 16) go(std::integral_constant<int, 16>{});
  else go(std::integral_constant<int, 32>{});
}

// ============================================================================
// 6. Draft Recurrent Head 4-in-1 M=1 (32K NVFP4 + 256 FP8 FIFO + mask + partials)
// ============================================================================

template <int K, int ROWS_PER_CTA, bool RES_IS_I64>
__global__ void __launch_bounds__(128, 4) draft_head_4in1_m1_kernel(
    __nv_bfloat16 const* __restrict__ x,
    uint8_t const* __restrict__ wq,
    uint8_t const* __restrict__ bs,
    float const* __restrict__ gscale,
    uint8_t const* __restrict__ tail_w,
    float const* __restrict__ tail_s,
    void const* __restrict__ resident,
    bool const* __restrict__ prefix_mask,
    float* __restrict__ logits_out,
    int64_t* __restrict__ pkeys_out,
    float* __restrict__ pmax_out,
    float* __restrict__ psum_out,
    int PREFIX_N,
    int CAP_N,
    int FULL_VOCAB) {
  static_assert(ROWS_PER_CTA == 32 || ROWS_PER_CTA == 64 || ROWS_PER_CTA == 128);
  constexpr int TPR = (ROWS_PER_CTA == 32) ? 4 : ((ROWS_PER_CTA == 64) ? 2 : 1);
  constexpr int K_U4 = (K / 2) / 16;
  constexpr int KP = K / 16;

  __shared__ uint4 s_x[K / 8];
  __shared__ float s_vals[ROWS_PER_CTA];
  __shared__ int64_t s_keys[ROWS_PER_CTA];
  __shared__ float s_wmax[4];
  __shared__ float s_wsum[4];
  __shared__ int64_t s_wkey[4];

  pdl_wait();

  uint4 const* x_u4 = reinterpret_cast<uint4 const*>(x);
  #pragma unroll 4
  for (int i = threadIdx.x; i < K / 8; i += 128) {
    s_x[i] = __ldg(x_u4 + i);
  }
  __syncthreads();

  int const pid = static_cast<int>(blockIdx.x);
  int const prefix_ctas = PREFIX_N / ROWS_PER_CTA;
  int const row_local = threadIdx.x / TPR;
  int const sub = threadIdx.x % TPR;

  if (pid < prefix_ctas) {
    int const n = pid * ROWS_PER_CTA + row_local;
    uint4 const* q_u4 = reinterpret_cast<uint4 const*>(wq + static_cast<size_t>(n) * (K / 2));
    uint16_t const* s_u16 = reinterpret_cast<uint16_t const*>(bs + static_cast<size_t>(n) * KP);
    float acc = 0.f;
    #pragma unroll 4
    for (int b = sub; b < K_U4; b += TPR) {
      uint4 qw = __ldg(q_u4 + b);
      uint16_t sf2 = __ldg(s_u16 + b);
      float2 sf = e4m3x2_to_f32x2(sf2);
      __nv_bfloat162 w0, w1, w2, w3;
      unpack_e2m1x8_to_bf16x2(qw.x, w0, w1, w2, w3);
      float d0 = dot8_bf16x2_u4(w0, w1, w2, w3, s_x[b * 4 + 0]);
      unpack_e2m1x8_to_bf16x2(qw.y, w0, w1, w2, w3);
      d0 += dot8_bf16x2_u4(w0, w1, w2, w3, s_x[b * 4 + 1]);
      acc = fmaf(d0, sf.x, acc);
      unpack_e2m1x8_to_bf16x2(qw.z, w0, w1, w2, w3);
      float d1 = dot8_bf16x2_u4(w0, w1, w2, w3, s_x[b * 4 + 2]);
      unpack_e2m1x8_to_bf16x2(qw.w, w0, w1, w2, w3);
      d1 += dot8_bf16x2_u4(w0, w1, w2, w3, s_x[b * 4 + 3]);
      acc = fmaf(d1, sf.y, acc);
    }
    if constexpr (TPR == 4) acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    if constexpr (TPR >= 2) acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (sub == 0) {
      float val = __bfloat162float(__float2bfloat16(acc * gscale[0]));
      logits_out[n] = val;
      s_vals[row_local] = val;
      s_keys[row_local] = encode_logit_key(val, n);
    }
  } else {
    int const slot = (pid - prefix_ctas) * ROWS_PER_CTA + row_local;
    int const out_idx = PREFIX_N + slot;
    if (slot < CAP_N) {
      uint4 const* tw_u4 = reinterpret_cast<uint4 const*>(tail_w + static_cast<size_t>(slot) * K);
      float acc = 0.f;
      #pragma unroll 4
      for (int b = sub; b < K / 16; b += TPR) {
        uint4 w16 = __ldg(tw_u4 + b);
        __nv_bfloat162 wb0, wb1, wb2, wb3;
        e4m3x8_to_bf16x2x4(make_uint2(w16.x, w16.y), wb0, wb1, wb2, wb3);
        acc += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_x[b * 2 + 0]);
        e4m3x8_to_bf16x2x4(make_uint2(w16.z, w16.w), wb0, wb1, wb2, wb3);
        acc += dot8_bf16x2_u4(wb0, wb1, wb2, wb3, s_x[b * 2 + 1]);
      }
      if constexpr (TPR == 4) acc += __shfl_xor_sync(0xffffffffu, acc, 2);
      if constexpr (TPR >= 2) acc += __shfl_xor_sync(0xffffffffu, acc, 1);
      if (sub == 0) {
        int64_t tok = RES_IS_I64
            ? reinterpret_cast<int64_t const*>(resident)[slot]
            : static_cast<int64_t>(reinterpret_cast<int32_t const*>(resident)[slot]);
        bool invalid = (tok < 0);
        if (!invalid && prefix_mask != nullptr && tok < FULL_VOCAB) {
          invalid = prefix_mask[tok];
        }
        float val = invalid ? -INFINITY : __bfloat162float(__float2bfloat16(acc * tail_s[slot]));
        logits_out[out_idx] = val;
        s_vals[row_local] = val;
        s_keys[row_local] = encode_logit_key(val, out_idx);
      }
    } else if (sub == 0) {
      s_vals[row_local] = -INFINITY;
      s_keys[row_local] = INT64_MIN;
    }
  }
  __syncthreads();

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  float v = (threadIdx.x < ROWS_PER_CTA) ? s_vals[threadIdx.x] : -INFINITY;
  int64_t k = (threadIdx.x < ROWS_PER_CTA) ? s_keys[threadIdx.x] : INT64_MIN;
  float wmax = v;
  int64_t wkey = k;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    int64_t ok = __shfl_xor_sync(0xffffffffu, wkey, off);
    if (ok > wkey) wkey = ok;
  }
  if (lane == 0) {
    s_wmax[warp] = wmax;
    s_wkey[warp] = wkey;
  }
  __syncthreads();
  float cmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  int64_t ckey = s_wkey[0];
  for (int w = 1; w < 4; ++w) if (s_wkey[w] > ckey) ckey = s_wkey[w];
  float sum_max = isinf(cmax) ? 0.0f : cmax;
  float ex = (threadIdx.x < ROWS_PER_CTA && !isinf(v)) ? __expf(v - sum_max) : 0.0f;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ex += __shfl_xor_sync(0xffffffffu, ex, off);
  if (lane == 0) s_wsum[warp] = ex;
  __syncthreads();
  if (threadIdx.x == 0) {
    pmax_out[pid] = cmax;
    psum_out[pid] = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
    pkeys_out[pid] = ckey;
  }

  pdl_finish_cta();
}

void run_draft_head_4in1_m1(
    torch::Tensor x,
    torch::Tensor wq,
    torch::Tensor bs,
    torch::Tensor gscale,
    torch::Tensor tail_w,
    torch::Tensor tail_s,
    torch::Tensor resident,
    c10::optional<torch::Tensor> prefix_mask,
    int full_vocab,
    torch::Tensor logits_out,
    torch::Tensor pkeys_out,
    torch::Tensor pmax_out,
    torch::Tensor psum_out,
    int rows_per_cta,
    bool use_pdl) {
  int prefix_n = static_cast<int>(wq.size(0));
  int cap_n = static_cast<int>(tail_w.size(0));
  bool const res_i64 = (resident.scalar_type() == torch::kInt64);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  auto const* xp = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr<at::BFloat16>());
  auto const* qp = wq.data_ptr<uint8_t>();
  auto const* sp = reinterpret_cast<uint8_t const*>(bs.data_ptr());
  auto const* gp = gscale.data_ptr<float>();
  auto const* tw = reinterpret_cast<uint8_t const*>(tail_w.data_ptr());
  auto const* ts = tail_s.data_ptr<float>();
  void const* res = resident.data_ptr();
  bool const* pmask = (prefix_mask.has_value() && prefix_mask.value().defined())
      ? prefix_mask.value().data_ptr<bool>() : nullptr;
  auto* lo = logits_out.data_ptr<float>();
  auto* pk = pkeys_out.data_ptr<int64_t>();
  auto* pm = pmax_out.data_ptr<float>();
  auto* ps = psum_out.data_ptr<float>();

  auto go = [&](auto rpc_tag) {
    constexpr int RPC = decltype(rpc_tag)::value;
    int total_ctas = (prefix_n + cap_n + RPC - 1) / RPC;
    if (res_i64) {
      launch_pdl(draft_head_4in1_m1_kernel<2560, RPC, true>, dim3(total_ctas), dim3(128), 0, stream, use_pdl,
                 xp, qp, sp, gp, tw, ts, res, pmask, lo, pk, pm, ps, prefix_n, cap_n, full_vocab);
    } else {
      launch_pdl(draft_head_4in1_m1_kernel<2560, RPC, false>, dim3(total_ctas), dim3(128), 0, stream, use_pdl,
                 xp, qp, sp, gp, tw, ts, res, pmask, lo, pk, pm, ps, prefix_n, cap_n, full_vocab);
    }
  };
  if (rows_per_cta == 32) go(std::integral_constant<int, 32>{});
  else if (rows_per_cta == 64) go(std::integral_constant<int, 64>{});
  else go(std::integral_constant<int, 128>{});
}

// ============================================================================
// 7. CUDA 13 Native Graph WHILE Capture Engine + Draft WHILE Kernels
// ============================================================================

struct WhileCaptureFrame {
  c10::DeviceIndex device;
  c10::MempoolId_t mempool_id;
  unsigned long long parent_capture_id;
  unsigned long long child_capture_id;
  c10::cuda::CUDAStream saved_parent_stream;
  cudaStream_t child_raw_stream;
};

static std::stack<WhileCaptureFrame> g_while_frames;
static std::vector<cudaStream_t> g_while_stream_pool;

static cudaStream_t get_persistent_while_stream(size_t depth) {
  while (g_while_stream_pool.size() <= depth) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    TORCH_CHECK(err == cudaSuccess, "cudaStreamCreateWithFlags failed: ", cudaGetErrorString(err));
    g_while_stream_pool.push_back(s);
  }
  return g_while_stream_pool[depth];
}

uint64_t create_while_handle() {
  cudaStream_t cur_stream = at::cuda::getCurrentCUDAStream().stream();
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  unsigned long long cid = 0;
  cudaGraph_t parent_graph = nullptr;
  cudaError_t err = cudaStreamGetCaptureInfo(
      cur_stream, &status, &cid, &parent_graph, nullptr, nullptr, nullptr);
  TORCH_CHECK(err == cudaSuccess, "cudaStreamGetCaptureInfo failed: ", cudaGetErrorString(err));
  if (status != cudaStreamCaptureStatusActive || parent_graph == nullptr) {
    return 0ULL;
  }
  cudaGraphConditionalHandle handle = 0;
  err = cudaGraphConditionalHandleCreate(
      &handle, parent_graph, 0u, cudaGraphCondAssignDefault);
  TORCH_CHECK(err == cudaSuccess, "cudaGraphConditionalHandleCreate failed: ", cudaGetErrorString(err));
  return static_cast<uint64_t>(handle);
}

struct CUDAGraphAccessor : public at::cuda::CUDAGraph {
  static c10::MempoolId_t get_mempool_id(at::cuda::CUDAGraph* g) {
    return static_cast<CUDAGraphAccessor*>(g)->mempool_id_;
  }
};

void begin_capture_to_while_node(uint64_t handle_u64) {
  TORCH_CHECK(handle_u64 != 0ULL, "begin_capture_to_while_node requires non-zero handle");
  at::cuda::CUDAGraph* cur_graph = at::cuda::CUDAGraph::get_currently_capturing_graph();
  TORCH_CHECK(cur_graph != nullptr, "No active PyTorch CUDAGraph capture found");
  c10::MempoolId_t pool_id = CUDAGraphAccessor::get_mempool_id(cur_graph);

  c10::cuda::CUDAStream parent_stream = at::cuda::getCurrentCUDAStream();
  c10::DeviceIndex dev = parent_stream.device_index();
  cudaStream_t parent_raw = parent_stream.stream();

  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  unsigned long long parent_cid = 0;
  cudaGraph_t parent_graph = nullptr;
  cudaGraphNode_t const* deps = nullptr;
  size_t num_deps = 0;
  cudaError_t err = cudaStreamGetCaptureInfo(
      parent_raw, &status, &parent_cid, &parent_graph, &deps, nullptr, &num_deps);
  TORCH_CHECK(err == cudaSuccess && status == cudaStreamCaptureStatusActive && parent_graph != nullptr,
              "Parent stream is not actively capturing");

  cudaGraphNodeParams params = {};
  params.type = cudaGraphNodeTypeConditional;
  params.conditional.handle = static_cast<cudaGraphConditionalHandle>(handle_u64);
  params.conditional.type = cudaGraphCondTypeWhile;
  params.conditional.size = 1;

  cudaGraphNode_t cond_node = nullptr;
  err = cudaGraphAddNode(&cond_node, parent_graph, deps, nullptr, num_deps, &params);
  TORCH_CHECK(err == cudaSuccess, "cudaGraphAddNode(WHILE) failed: ", cudaGetErrorString(err));

  err = cudaStreamUpdateCaptureDependencies(
      parent_raw, &cond_node, nullptr, 1, cudaStreamSetCaptureDependencies);
  TORCH_CHECK(err == cudaSuccess, "cudaStreamUpdateCaptureDependencies failed: ", cudaGetErrorString(err));

  cudaGraph_t child_graph = params.conditional.phGraph_out[0];
  TORCH_CHECK(child_graph != nullptr, "WHILE node returned null child graph");

  // Use a persistent stream that is never destroyed before CUDAGraph::capture_end():
  // PyTorch's CUDACachingAllocator tracks raw cudaStream_t pointers on allocated blocks
  // and inspects them during capture_end().
  cudaStream_t child_raw = get_persistent_while_stream(g_while_frames.size());

  err = cudaStreamBeginCaptureToGraph(
      child_raw, child_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
  TORCH_CHECK(err == cudaSuccess, "cudaStreamBeginCaptureToGraph failed: ", cudaGetErrorString(err));

  cudaStreamCaptureStatus child_status = cudaStreamCaptureStatusNone;
  unsigned long long child_cid = 0;
  err = cudaStreamGetCaptureInfo(child_raw, &child_status, &child_cid);
  TORCH_CHECK(err == cudaSuccess && child_status == cudaStreamCaptureStatusActive,
              "Child stream capture did not become active");

  auto child_filter = [parent_cid, child_cid](cudaStream_t s) -> bool {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    unsigned long long id = 0;
    if (cudaStreamGetCaptureInfo(s, &st, &id) != cudaSuccess) return false;
    return st == cudaStreamCaptureStatusActive && (id == parent_cid || id == child_cid);
  };
  c10::cuda::CUDACachingAllocator::endAllocateToPool(dev, pool_id);
  c10::cuda::CUDACachingAllocator::beginAllocateToPool(dev, pool_id, std::move(child_filter));

  g_while_frames.push(WhileCaptureFrame{
      dev, pool_id, parent_cid, child_cid, parent_stream, child_raw});

  c10::cuda::setCurrentCUDAStream(c10::cuda::getStreamFromExternal(child_raw, dev));
}

void end_capture_to_while_node() {
  TORCH_CHECK(!g_while_frames.empty(), "end_capture_to_while_node called with empty stack");
  WhileCaptureFrame frame = g_while_frames.top();
  g_while_frames.pop();

  cudaGraph_t out_graph = nullptr;
  cudaError_t err = cudaStreamEndCapture(frame.child_raw_stream, &out_graph);
  c10::cuda::setCurrentCUDAStream(frame.saved_parent_stream);

  unsigned long long parent_cid = frame.parent_capture_id;
  auto parent_filter = [parent_cid](cudaStream_t s) -> bool {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    unsigned long long id = 0;
    if (cudaStreamGetCaptureInfo(s, &st, &id) != cudaSuccess) return false;
    return st == cudaStreamCaptureStatusActive && id == parent_cid;
  };
  c10::cuda::CUDACachingAllocator::endAllocateToPool(frame.device, frame.mempool_id);
  c10::cuda::CUDACachingAllocator::beginAllocateToPool(frame.device, frame.mempool_id, std::move(parent_filter));

  TORCH_CHECK(err == cudaSuccess, "cudaStreamEndCapture(WHILE child) failed: ", cudaGetErrorString(err));
}

// ----------------------------------------------------------------------------
// reset_chain_while_m1_kernel:
//   Single-launch (256 threads) chain reset + WHILE loop state init + direct
//   cudaGraphSetConditional(handle, init_pred). ZERO separate setter kernel!
// ----------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 1) reset_chain_while_m1_kernel(
    int64_t const* __restrict__ seed_token,        // [1]
    float const* __restrict__ p0_ptr,              // [1]
    float const* __restrict__ seed_q,              // [1, K]
    int64_t const* __restrict__ seed_t,            // [1, K]
    __nv_bfloat16 const* __restrict__ seed_hidden, // [1, H_HC]
    int64_t const* __restrict__ all_cache_loc,     // [STEPS]
    int64_t* __restrict__ draft_tokens,            // [1, STEPS]
    float* __restrict__ vt_conf,                   // [VROWS, VCOLS] (stride v_stride)
    int v_rows, int v_cols, int v_stride,
    float* __restrict__ chain_conf,                // optional [CROWS, CCOLS] (stride c_stride)
    int c_rows, int c_cols, int c_stride,
    float* __restrict__ out_q,                     // [1, STEPS, K]
    int64_t* __restrict__ out_t,                   // [1, STEPS, K]
    float* __restrict__ dl_product,                // [1]
    int32_t* __restrict__ dl_lengths,              // [1]
    bool* __restrict__ dl_predicate,               // [1]
    int32_t* __restrict__ dl_forwards,             // [1]
    int64_t* __restrict__ cur_token,               // [1]
    __nv_bfloat16* __restrict__ cur_hidden,        // [1, H_HC]
    int64_t* __restrict__ cur_cache_loc,           // [1]
    int32_t* __restrict__ iter_idx,                // [1]
    float const* __restrict__ tau_vec,             // [STEPS]
    int steps,
    int K,
    int hidden_dim,
    uint64_t while_handle_u64,
    float conf_gamma0) {
  int const tid = threadIdx.x;

  // 1. Copy seed_hidden -> cur_hidden (uint4 vectorized: 10240 bf16 = 1280 uint4s)
  uint4 const* sh_u4 = reinterpret_cast<uint4 const*>(seed_hidden);
  uint4* ch_u4 = reinterpret_cast<uint4*>(cur_hidden);
  int const h_u4 = hidden_dim / 8;
  for (int i = tid; i < h_u4; i += 256) {
    ch_u4[i] = sh_u4[i];
  }

  // 2. Zero vt_conf (except col 0) and chain_conf (except col 0)
  int const v_tot = v_rows * v_cols;
  for (int i = tid; i < v_tot; i += 256) {
    int r = i / v_cols;
    int c = i % v_cols;
    if (c != 0) vt_conf[r * v_stride + c] = 0.0f;
  }
  if (chain_conf != nullptr) {
    int const c_tot = c_rows * c_cols;
    for (int i = tid; i < c_tot; i += 256) {
      int r = i / c_cols;
      int c = i % c_cols;
      if (c != 0) chain_conf[r * c_stride + c] = 0.0f;
    }
  }

  // 3. Init draft_tokens, out_q, out_t
  int const q_tot = steps * K;
  for (int i = tid; i < q_tot; i += 256) {
    out_q[i] = (i < K) ? seed_q[i] : 0.0f;
    out_t[i] = (i < K) ? seed_t[i] : 0LL;
  }
  for (int i = tid; i < steps; i += 256) {
    draft_tokens[i] = (i == 0) ? seed_token[0] : 0LL;
  }

  // 4. Scalar DL state + WHILE loop state + direct cudaGraphSetConditional
  if (tid == 0) {
    int64_t tok0 = seed_token[0];
    cur_token[0] = tok0;
    cur_cache_loc[0] = all_cache_loc[0];
    iter_idx[0] = 0;

    float p0 = p0_ptr[0];
    vt_conf[0] = p0;
    if (chain_conf != nullptr) chain_conf[0] = p0;

    float p0_cal = (conf_gamma0 != 1.0f && p0 > 0.0f && p0 < 1.0f)
        ? __powf(p0, conf_gamma0)
        : p0;
    float tau0 = tau_vec[0];
    float prod = (tau0 == 0.0f) ? 1.0f : p0_cal;
    bool keep = (tau0 == 0.0f) || ((p0 >= 0.0f) && (p0 <= 1.0f) && (prod >= tau0));
    dl_product[0] = keep ? prod : 0.0f;
    dl_lengths[0] = keep ? 1 : 0;
    bool pred = keep && (steps > 1);
    dl_predicate[0] = pred;
    dl_forwards[0] = 0;

    if (while_handle_u64 != 0ULL) {
      cudaGraphSetConditional(
          static_cast<cudaGraphConditionalHandle>(while_handle_u64),
          pred ? 1u : 0u);
    }
  }
}

void run_reset_chain_while_m1(
    torch::Tensor seed_token,
    torch::Tensor p0,
    torch::Tensor seed_q,
    torch::Tensor seed_t,
    torch::Tensor seed_hidden,
    torch::Tensor all_cache_loc,
    torch::Tensor draft_tokens,
    torch::Tensor vt_conf,
    c10::optional<torch::Tensor> chain_conf,
    torch::Tensor out_q,
    torch::Tensor out_t,
    torch::Tensor dl_product,
    torch::Tensor dl_lengths,
    torch::Tensor dl_predicate,
    torch::Tensor dl_forwards,
    torch::Tensor cur_token,
    torch::Tensor cur_hidden,
    torch::Tensor cur_cache_loc,
    torch::Tensor iter_idx,
    torch::Tensor tau_vec,
    int steps,
    uint64_t while_handle_u64,
    double conf_gamma0 = 1.0) {
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int K = static_cast<int>(seed_q.size(-1));
  int hidden_dim = static_cast<int>(seed_hidden.numel());
  TORCH_CHECK(hidden_dim % 8 == 0, "seed_hidden numel must be multiple of 8");

  float* cc_ptr = (chain_conf.has_value() && chain_conf.value().defined())
      ? chain_conf.value().data_ptr<float>() : nullptr;
  int c_rows = cc_ptr ? static_cast<int>(chain_conf.value().size(0)) : 0;
  int c_cols = cc_ptr ? static_cast<int>(chain_conf.value().size(1)) : 0;
  int c_stride = cc_ptr ? static_cast<int>(chain_conf.value().stride(0)) : 0;

  reset_chain_while_m1_kernel<<<1, 256, 0, stream>>>(
      seed_token.data_ptr<int64_t>(),
      p0.data_ptr<float>(),
      seed_q.data_ptr<float>(),
      seed_t.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16 const*>(seed_hidden.data_ptr<at::BFloat16>()),
      all_cache_loc.data_ptr<int64_t>(),
      draft_tokens.data_ptr<int64_t>(),
      vt_conf.data_ptr<float>(),
      static_cast<int>(vt_conf.size(0)),
      static_cast<int>(vt_conf.size(1)),
      static_cast<int>(vt_conf.stride(0)),
      cc_ptr, c_rows, c_cols, c_stride,
      out_q.data_ptr<float>(),
      out_t.data_ptr<int64_t>(),
      dl_product.data_ptr<float>(),
      dl_lengths.data_ptr<int32_t>(),
      dl_predicate.data_ptr<bool>(),
      dl_forwards.data_ptr<int32_t>(),
      cur_token.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16*>(cur_hidden.data_ptr<at::BFloat16>()),
      cur_cache_loc.data_ptr<int64_t>(),
      iter_idx.data_ptr<int32_t>(),
      tau_vec.data_ptr<float>(),
      steps,
      K,
      hidden_dim,
      while_handle_u64,
      static_cast<float>(conf_gamma0));
}

__global__ void __launch_bounds__(32, 1) set_while_handle_from_pred_kernel(
    bool const* __restrict__ dl_predicate,
    uint64_t while_handle_u64) {
  if (threadIdx.x == 0 && while_handle_u64 != 0ULL) {
    cudaGraphSetConditional(
        static_cast<cudaGraphConditionalHandle>(while_handle_u64),
        dl_predicate[0] ? 1u : 0u);
  }
}

void run_set_while_handle_from_pred(
    torch::Tensor dl_predicate,
    uint64_t while_handle_u64) {
  if (while_handle_u64 == 0ULL) {
    return;
  }
  TORCH_CHECK(
      dl_predicate.is_cuda() && dl_predicate.dtype() == torch::kBool &&
          dl_predicate.numel() >= 1 && dl_predicate.is_contiguous(),
      "dl_predicate must be a contiguous CUDA bool tensor");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  set_while_handle_from_pred_kernel<<<1, 32, 0, stream>>>(
      dl_predicate.data_ptr<bool>(),
      while_handle_u64);
}

// ----------------------------------------------------------------------------
// partial_blockmax_m1_kernel (for normal edition without hb_partials):
//   Computes 1-pass per-CTA max/sum/best-key over logits[1, vocab] (CTA_BN=128)
//   so draft_finalize_while_m1 runs identically for BOTH hyperpro and normal!
// ----------------------------------------------------------------------------

template <typename LogitT>
__global__ void __launch_bounds__(128, 4) partial_blockmax_m1_kernel(
    LogitT const* __restrict__ logits,
    int64_t* __restrict__ pkeys_out,
    float* __restrict__ pmax_out,
    float* __restrict__ psum_out,
    int vocab) {
  __shared__ float s_wmax[4];
  __shared__ float s_wsum[4];
  __shared__ int64_t s_wkey[4];

  pdl_wait();

  int const pid = static_cast<int>(blockIdx.x);
  int const idx = pid * 128 + threadIdx.x;
  float v = -INFINITY;
  int64_t k = INT64_MIN;
  if (idx < vocab) {
    if constexpr (std::is_same_v<LogitT, float>) {
      v = logits[idx];
    } else {
      v = __bfloat162float(logits[idx]);
    }
    k = encode_logit_key(v, idx);
    if (isnan(v)) v = -1e30f;
  }

  int const warp = threadIdx.x >> 5;
  int const lane = threadIdx.x & 31;
  float wmax = v;
  int64_t wkey = k;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
    int64_t ok = __shfl_xor_sync(0xffffffffu, wkey, off);
    if (ok > wkey) wkey = ok;
  }
  if (lane == 0) {
    s_wmax[warp] = wmax;
    s_wkey[warp] = wkey;
  }
  __syncthreads();
  float cmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  int64_t ckey = s_wkey[0];
  for (int w = 1; w < 4; ++w) if (s_wkey[w] > ckey) ckey = s_wkey[w];
  float sum_max = isinf(cmax) ? 0.0f : cmax;
  float ex = (idx < vocab && !isinf(v)) ? __expf(v - sum_max) : 0.0f;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) ex += __shfl_xor_sync(0xffffffffu, ex, off);
  if (lane == 0) s_wsum[warp] = ex;
  __syncthreads();
  if (threadIdx.x == 0) {
    pmax_out[pid] = cmax;
    psum_out[pid] = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3];
    pkeys_out[pid] = ckey;
  }

  pdl_finish_cta();
}

void run_partial_blockmax_m1(
    torch::Tensor logits,
    torch::Tensor pkeys_out,
    torch::Tensor pmax_out,
    torch::Tensor psum_out,
    bool use_pdl) {
  int vocab = static_cast<int>(logits.size(-1));
  int blocks = (vocab + 127) / 128;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  if (logits.scalar_type() == torch::kFloat32) {
    launch_pdl(
        partial_blockmax_m1_kernel<float>, dim3(blocks), dim3(128), 0, stream, use_pdl,
        logits.data_ptr<float>(),
        pkeys_out.data_ptr<int64_t>(),
        pmax_out.data_ptr<float>(),
        psum_out.data_ptr<float>(),
        vocab);
  } else {
    launch_pdl(
        partial_blockmax_m1_kernel<__nv_bfloat16>, dim3(blocks), dim3(128), 0, stream, use_pdl,
        reinterpret_cast<__nv_bfloat16 const*>(logits.data_ptr<at::BFloat16>()),
        pkeys_out.data_ptr<int64_t>(),
        pmax_out.data_ptr<float>(),
        psum_out.data_ptr<float>(),
        vocab);
  }
}

// ----------------------------------------------------------------------------
// draft_finalize_while_m1_kernel:
//   Single-CTA (256 threads) M=1 finalize + exact block-pruned top-K sampling
//   + in-place WHILE state advance (token, hidden, positions, seq_lens, cache_loc, iter)
//   + direct cudaGraphSetConditional(while_handle, keep && next_iter < steps - 1).
// ----------------------------------------------------------------------------

// Production implementation of draft_finalize_while_m1_kernel using register `consumed_mask`.
template <typename LogitT>
__global__ void __launch_bounds__(256, 2) draft_finalize_while_m1_prod_kernel(
    LogitT const* __restrict__ logits,
    int64_t const* __restrict__ pkeys,
    float const* __restrict__ pmax_in,
    float const* __restrict__ psum_in,
    float const* __restrict__ temps,
    int32_t const* __restrict__ top_ks,
    float const* __restrict__ top_ps,
    float const* __restrict__ min_ps,
    float const* __restrict__ uniforms,
    int64_t const* __restrict__ hot_tokens,
    float* __restrict__ out_probs,
    int64_t* __restrict__ out_tokens,
    int64_t* __restrict__ draft_tokens,
    float* __restrict__ vt_conf,
    float* __restrict__ chain_conf,
    int64_t* __restrict__ positions,
    int32_t* __restrict__ seq_lens,
    int64_t const* __restrict__ all_cache_loc,
    int64_t* __restrict__ cur_token,
    __nv_bfloat16 const* __restrict__ new_hidden,
    __nv_bfloat16* __restrict__ cur_hidden,
    int64_t* __restrict__ cur_cache_loc,
    int32_t* __restrict__ iter_idx,
    float* __restrict__ dl_product,
    int32_t* __restrict__ dl_lengths,
    bool* __restrict__ dl_predicate,
    int32_t* __restrict__ dl_forwards,
    float const* __restrict__ tau_vec,
    int vocab,
    int splits,
    int cta_bn,
    int K,
    int KB,
    int steps,
    int hidden_dim,
    float temp_scale,
    float onehot_above,
    bool greedy_fast,
    uint64_t while_handle_u64,
    float conf_gamma_recur) {
  extern __shared__ float s_cand_vals[];
  __shared__ int s_top_blks[64];
  __shared__ int64_t s_best_keys[64];
  __shared__ float s_wmax[8];
  __shared__ float s_wsum[8];
  __shared__ int64_t s_wkey[8];
  __shared__ int s_wtid[8];
  __shared__ int s_win_tid;
  __shared__ int64_t s_win_key;
  __shared__ int s_iter;
  __shared__ int s_top_k;
  __shared__ float s_sample_vals[64];
  __shared__ int s_sample_indices[64];
  __shared__ float s_sample_probs[64];

  pdl_wait();

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;

  if (tid == 0) {
    s_iter = iter_idx[0];
    s_top_k = top_ks[0];
  }

  // 1. Copy new_hidden -> cur_hidden (vectorized uint4)
  uint4 const* nh_u4 = reinterpret_cast<uint4 const*>(new_hidden);
  uint4* ch_u4 = reinterpret_cast<uint4*>(cur_hidden);
  int const h_u4 = hidden_dim / 8;
  #pragma unroll 4
  for (int i = tid; i < h_u4; i += 256) {
    ch_u4[i] = __ldg(nh_u4 + i);
  }

  // 2. Single-pass load of pmax_in, psum_in, pkeys into registers (splits <= 2048 -> <= 8/thread)
  // Compile-time unrolled indices guarantee 0 bytes local stack frame (0 LDL / 0 STL)!
  float r_pm[8];
  float r_ps[8];
  int64_t r_pk[8];
  float lmax = -INFINITY;
  int64_t my_bmax = INT64_MIN;
  int my_bpos = -1;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    int const i = tid + j * 256;
    if (i < splits) {
      float pm = __ldg(pmax_in + i);
      float ps = __ldg(psum_in + i);
      int64_t kv = __ldg(pkeys + i);
      r_pm[j] = pm;
      r_ps[j] = ps;
      r_pk[j] = kv;
      lmax = fmaxf(lmax, pm);
      if (kv > my_bmax) {
        my_bmax = kv;
        my_bpos = j;
      }
    } else {
      r_pm[j] = -INFINITY;
      r_ps[j] = 0.0f;
      r_pk[j] = INT64_MIN;
    }
  }

  // Warp-reduce BOTH lmax and my_bmax before Barrier #1!
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
  }
  int64_t wk = my_bmax;
  int wt = tid;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    int64_t ok = __shfl_xor_sync(0xffffffffu, wk, off);
    int ot = __shfl_xor_sync(0xffffffffu, wt, off);
    if (ok > wk) {
      wk = ok;
      wt = ot;
    }
  }
  if (lane == 0) {
    s_wmax[warp] = lmax;
    s_wkey[warp] = wk;
    s_wtid[warp] = wt;
  }
  __syncthreads();

  float gmax = s_wmax[0];
  #pragma unroll
  for (int w = 1; w < 8; ++w) gmax = fmaxf(gmax, s_wmax[w]);

  // Compute lsum directly from registers (ZERO second global pass!)
  float lsum = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    float pm = r_pm[j];
    if (pm != -INFINITY) {
      lsum += r_ps[j] * __expf(pm - gmax);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
  if (lane == 0) s_wsum[warp] = lsum;

  if (tid == 0) {
    int64_t bk = s_wkey[0];
    int bt = s_wtid[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (s_wkey[w] > bk) {
        bk = s_wkey[w];
        bt = s_wtid[w];
      }
    }
    s_win_key = bk;
    s_win_tid = bt;
  }
  __syncthreads();

  int const iter = s_iter;
  int const col = iter + 1;
  int const top_k = s_top_k;
  float const tot_sum = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] +
                        s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
  float const conf = 1.0f / tot_sum;

  auto advance_while_state = [&](int64_t target_token) {
    draft_tokens[col] = target_token;
    cur_token[0] = target_token;
    positions[0] += 1;
    seq_lens[0] += 1;

    vt_conf[col] = conf;
    if (chain_conf != nullptr) chain_conf[col] = conf;

    float conf_cal = (conf_gamma_recur != 1.0f && conf > 0.0f && conf < 1.0f)
        ? __powf(conf, conf_gamma_recur)
        : conf;
    float tau = tau_vec[col];
    float prev_prod = dl_product[0];
    float prod = (tau == 0.0f) ? 1.0f : (prev_prod * conf_cal);
    bool keep = (tau == 0.0f) || ((conf >= 0.0f) && (conf <= 1.0f) && (prod >= tau));
    dl_product[0] = keep ? prod : 0.0f;
    if (keep) {
      dl_lengths[0] = col + 1;
    }
    dl_forwards[0] += 1;

    int next_iter = iter + 1;
    bool cont = keep && (col + 1 < steps);
    dl_predicate[0] = cont;
    iter_idx[0] = next_iter;
    if (next_iter < steps - 1) {
      cur_cache_loc[0] = all_cache_loc[next_iter];
    }

    if (while_handle_u64 != 0ULL) {
      cudaGraphSetConditional(
          static_cast<cudaGraphConditionalHandle>(while_handle_u64),
          cont ? 1u : 0u);
    }
  };

  // Fast Greedy Path: ZERO extra barriers, ZERO sampling loops, parallel output stores!
  if (greedy_fast && top_k == 1) {
    if (tid < K) {
      int const best_idx = decode_logit_idx(s_win_key);
      int64_t const target_token = (hot_tokens != nullptr)
          ? __ldg(hot_tokens + best_idx)
          : static_cast<int64_t>(best_idx);
      out_probs[static_cast<size_t>(col) * K + tid] = (tid == 0) ? 1.0f : 0.0f;
      out_tokens[static_cast<size_t>(col) * K + tid] = target_token;
      if (tid == 0) {
        advance_while_state(target_token);
      }
    }
    pdl_finish_cta();
    return;
  }

  // Non-greedy (sampling) exact block-pruned Top-K path
  auto block_argmax_key = [&](int64_t my_key) {
    int64_t lw = my_key;
    int lt = tid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      int64_t ok = __shfl_xor_sync(0xffffffffu, lw, off);
      int ot = __shfl_xor_sync(0xffffffffu, lt, off);
      if (ok > lw) {
        lw = ok;
        lt = ot;
      }
    }
    if (lane == 0) {
      s_wkey[warp] = lw;
      s_wtid[warp] = lt;
    }
    __syncthreads();
    if (tid == 0) {
      int64_t bk = s_wkey[0];
      int bt = s_wtid[0];
      #pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (s_wkey[w] > bk) {
          bk = s_wkey[w];
          bt = s_wtid[w];
        }
      }
      s_win_key = bk;
      s_win_tid = bt;
    }
    __syncthreads();
  };

  // Phase 1: top-KB blocks from r_pk (r == 0 winner already in s_win_key/s_win_tid!)
  for (int r = 0; r < KB; ++r) {
    if (r > 0) block_argmax_key(my_bmax);
    if (tid == 0) {
      int64_t bk = s_win_key;
      s_top_blks[r] = (bk > INT64_MIN) ? (decode_logit_idx(bk) / cta_bn) : -1;
    }
    if (tid == s_win_tid && my_bpos >= 0) {
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j == my_bpos) r_pk[j] = INT64_MIN;
      }
      my_bmax = INT64_MIN;
      my_bpos = -1;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (r_pk[j] > my_bmax) {
          my_bmax = r_pk[j];
          my_bpos = j;
        }
      }
    }
    __syncthreads();
  }

  // Phase 2: Load KB * cta_bn logits into dynamic smem s_cand_vals
  int const total_cand = KB * cta_bn;
  uint32_t consumed_mask = 0u;
  int64_t my_cmax = INT64_MIN;
  int my_clocal = -1;
  int n_c = 0;
  for (int pos = tid; pos < total_cand; pos += 256) {
    int r_blk = pos / cta_bn;
    int sub = pos % cta_bn;
    int blk_id = s_top_blks[r_blk];
    int tok_idx = (blk_id >= 0) ? (blk_id * cta_bn + sub) : vocab;
    float fv = -INFINITY;
    int64_t ck = INT64_MIN;
    if (tok_idx < vocab) {
      if constexpr (std::is_same_v<LogitT, float>) {
        fv = logits[tok_idx];
      } else {
        fv = __bfloat162float(logits[tok_idx]);
      }
      ck = encode_logit_key(fv, tok_idx);
    }
    s_cand_vals[pos] = fv;
    if (ck > my_cmax) {
      my_cmax = ck;
      my_clocal = n_c;
    }
    ++n_c;
  }
  __syncthreads();

  for (int r = 0; r < KB; ++r) {
    block_argmax_key(my_cmax);
    if (tid == 0) {
      s_best_keys[r] = s_win_key;
    }
    if (tid == s_win_tid && my_clocal >= 0) {
      consumed_mask |= (1u << my_clocal);
      my_cmax = INT64_MIN;
      my_clocal = -1;
      for (int j = 0; j < n_c; ++j) {
        if ((consumed_mask & (1u << j)) != 0u) continue;
        int pos = tid + j * 256;
        int r_blk = pos / cta_bn;
        int sub = pos % cta_bn;
        int blk_id = s_top_blks[r_blk];
        int tok_idx = (blk_id >= 0) ? (blk_id * cta_bn + sub) : vocab;
        if (tok_idx < vocab) {
          int64_t ck = encode_logit_key(s_cand_vals[pos], tok_idx);
          if (ck > my_cmax) {
            my_cmax = ck;
            my_clocal = j;
          }
        }
      }
    }
    __syncthreads();
  }

  // Phase 3: Exact sparse-RS sampling (bit-exact with _draft_finalize_fused_m1_kernel)
  if (tid == 0) {
    float* const vals = s_sample_vals;
    int* const indices = s_sample_indices;
    float maximum = -INFINITY;
    for (int r = 0; r < KB; ++r) {
      int64_t bk = s_best_keys[r];
      indices[r] = decode_logit_idx(bk);
      float v = (r < K) ? decode_logit_val(bk) : -INFINITY;
      vals[r] = v;
      if (v > maximum) maximum = v;
    }

    float temp = temps[0];
    if (temp > 0.0f) {
      temp = (temp_scale != 1.0f) ? (temp * temp_scale) : temp;
    } else {
      temp = 1.0f;
    }

    float* const probs = s_sample_probs;
    float w_sum = 0.0f;
    for (int r = 0; r < KB; ++r) {
      float w = 0.0f;
      if (r < K && (r < top_k || top_k <= 0)) {
        w = (vals[r] == maximum) ? 1.0f : expf((vals[r] - maximum) / temp);
      }
      probs[r] = w;
      w_sum += w;
    }
    float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
    for (int r = 0; r < KB; ++r) probs[r] *= inv_w;

    float top_p = top_ps[0];
    float pref_hi = 0.0f;
    float pref_lo = 0.0f;
    for (int r = 0; r < KB; ++r) {
      float p = probs[r];
      float excl = pref_hi + pref_lo;
      if (r > 0 && !(excl < top_p)) {
        probs[r] = 0.0f;
      }
      float tot = pref_hi + p;
      float right = tot - pref_hi;
      float err = (pref_hi - (tot - right)) + (p - right);
      float lo = pref_lo + err;
      pref_hi = tot + lo;
      pref_lo = lo - (pref_hi - tot);
    }

    if (min_ps != nullptr) {
      float mp = min_ps[0];
      float p0 = probs[0];
      float thresh = p0 * mp;
      for (int r = 0; r < KB; ++r) {
        if (probs[r] < thresh) probs[r] = 0.0f;
      }
    }

    float p_sum = 0.0f;
    for (int r = 0; r < KB; ++r) p_sum += probs[r];
    float inv_p = (p_sum > 0.0f) ? (1.0f / p_sum) : 0.0f;
    for (int r = 0; r < KB; ++r) probs[r] *= inv_p;

    if (onehot_above > 0.0f && probs[0] >= onehot_above) {
      for (int r = 0; r < KB; ++r) probs[r] = (r == 0) ? 1.0f : 0.0f;
    }

    float final_sum = 0.0f;
    for (int r = 0; r < KB; ++r) final_sum += probs[r];
    float u = uniforms[iter] * final_sum;

    float cdf = 0.0f;
    int pick = KB;
    int last_pos = 0;
    for (int r = 0; r < KB; ++r) {
      float p = probs[r];
      cdf += p;
      if (p > 0.0f) {
        last_pos = r;
        if (pick == KB && cdf > u) pick = r;
      }
    }
    if (pick == KB) pick = last_pos;

    int64_t* tok_row = out_tokens + static_cast<size_t>(col) * K;
    float* prob_row = out_probs + static_cast<size_t>(col) * K;
    int64_t target_token = 0;
    for (int r = 0; r < K; ++r) {
      int64_t mapped = (hot_tokens != nullptr) ? hot_tokens[indices[r]] : static_cast<int64_t>(indices[r]);
      prob_row[r] = probs[r];
      tok_row[r] = mapped;
      if (r == pick) target_token = mapped;
    }
    advance_while_state(target_token);
  }

  pdl_finish_cta();
}

void run_draft_finalize_while_m1(
    torch::Tensor logits,
    torch::Tensor pkeys,
    torch::Tensor pmax_in,
    torch::Tensor psum_in,
    torch::Tensor temps,
    torch::Tensor top_ks,
    torch::Tensor top_ps,
    c10::optional<torch::Tensor> min_ps,
    torch::Tensor uniforms,
    c10::optional<torch::Tensor> hot_tokens,
    torch::Tensor out_probs,
    torch::Tensor out_tokens,
    torch::Tensor draft_tokens,
    torch::Tensor vt_conf,
    c10::optional<torch::Tensor> chain_conf,
    torch::Tensor positions,
    torch::Tensor seq_lens,
    torch::Tensor all_cache_loc,
    torch::Tensor cur_token,
    torch::Tensor new_hidden,
    torch::Tensor cur_hidden,
    torch::Tensor cur_cache_loc,
    torch::Tensor iter_idx,
    torch::Tensor dl_product,
    torch::Tensor dl_lengths,
    torch::Tensor dl_predicate,
    torch::Tensor dl_forwards,
    torch::Tensor tau_vec,
    int cta_bn,
    int K,
    int KB,
    int steps,
    double temp_scale,
    double onehot_above,
    bool greedy_fast,
    uint64_t while_handle_u64,
    bool use_pdl,
    double conf_gamma_recur = 1.0) {
  int vocab = static_cast<int>(logits.size(-1));
  int splits = static_cast<int>(pmax_in.numel());
  int hidden_dim = static_cast<int>(new_hidden.numel());
  TORCH_CHECK(K >= 1 && K <= KB && KB <= 64 && KB * cta_bn <= 8192 && splits <= 2048,
              "draft_finalize_while_m1 bounds exceeded: K=", K, " KB=", KB, " cta_bn=", cta_bn, " splits=", splits);
  TORCH_CHECK(hidden_dim % 8 == 0, "new_hidden numel must be multiple of 8");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  float const* mp_ptr = (min_ps.has_value() && min_ps.value().defined()) ? min_ps.value().data_ptr<float>() : nullptr;
  int64_t const* ht_ptr = (hot_tokens.has_value() && hot_tokens.value().defined()) ? hot_tokens.value().data_ptr<int64_t>() : nullptr;
  float* cc_ptr = (chain_conf.has_value() && chain_conf.value().defined()) ? chain_conf.value().data_ptr<float>() : nullptr;

  size_t const smem_bytes = static_cast<size_t>(KB) * static_cast<size_t>(cta_bn) * sizeof(float);

  if (logits.scalar_type() == torch::kFloat32) {
    launch_pdl(
        draft_finalize_while_m1_prod_kernel<float>, dim3(1), dim3(256), smem_bytes, stream, use_pdl,
        logits.data_ptr<float>(),
        pkeys.data_ptr<int64_t>(),
        pmax_in.data_ptr<float>(),
        psum_in.data_ptr<float>(),
        temps.data_ptr<float>(),
        top_ks.data_ptr<int32_t>(),
        top_ps.data_ptr<float>(),
        mp_ptr,
        uniforms.data_ptr<float>(),
        ht_ptr,
        out_probs.data_ptr<float>(),
        out_tokens.data_ptr<int64_t>(),
        draft_tokens.data_ptr<int64_t>(),
        vt_conf.data_ptr<float>(),
        cc_ptr,
        positions.data_ptr<int64_t>(),
        seq_lens.data_ptr<int32_t>(),
        all_cache_loc.data_ptr<int64_t>(),
        cur_token.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(new_hidden.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(cur_hidden.data_ptr<at::BFloat16>()),
        cur_cache_loc.data_ptr<int64_t>(),
        iter_idx.data_ptr<int32_t>(),
        dl_product.data_ptr<float>(),
        dl_lengths.data_ptr<int32_t>(),
        dl_predicate.data_ptr<bool>(),
        dl_forwards.data_ptr<int32_t>(),
        tau_vec.data_ptr<float>(),
        vocab, splits, cta_bn, K, KB, steps, hidden_dim,
        static_cast<float>(temp_scale), static_cast<float>(onehot_above),
        greedy_fast, while_handle_u64, static_cast<float>(conf_gamma_recur));
  } else {
    launch_pdl(
        draft_finalize_while_m1_prod_kernel<__nv_bfloat16>, dim3(1), dim3(256), smem_bytes, stream, use_pdl,
        reinterpret_cast<__nv_bfloat16 const*>(logits.data_ptr<at::BFloat16>()),
        pkeys.data_ptr<int64_t>(),
        pmax_in.data_ptr<float>(),
        psum_in.data_ptr<float>(),
        temps.data_ptr<float>(),
        top_ks.data_ptr<int32_t>(),
        top_ps.data_ptr<float>(),
        mp_ptr,
        uniforms.data_ptr<float>(),
        ht_ptr,
        out_probs.data_ptr<float>(),
        out_tokens.data_ptr<int64_t>(),
        draft_tokens.data_ptr<int64_t>(),
        vt_conf.data_ptr<float>(),
        cc_ptr,
        positions.data_ptr<int64_t>(),
        seq_lens.data_ptr<int32_t>(),
        all_cache_loc.data_ptr<int64_t>(),
        cur_token.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16 const*>(new_hidden.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(cur_hidden.data_ptr<at::BFloat16>()),
        cur_cache_loc.data_ptr<int64_t>(),
        iter_idx.data_ptr<int32_t>(),
        dl_product.data_ptr<float>(),
        dl_lengths.data_ptr<int32_t>(),
        dl_predicate.data_ptr<bool>(),
        dl_forwards.data_ptr<int32_t>(),
        tau_vec.data_ptr<float>(),
        vocab, splits, cta_bn, K, KB, steps, hidden_dim,
        static_cast<float>(temp_scale), static_cast<float>(onehot_above),
        greedy_fast, while_handle_u64, static_cast<float>(conf_gamma_recur));
  }
}

}  // namespace sglang_sm120_draft_fast

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run_draft_moe_m1", &sglang_sm120_draft_fast::run_draft_moe_m1);
  m.def("run_router_topk_m1", &sglang_sm120_draft_fast::run_router_topk_m1);
  m.def("run_mtp_entry_norm_fc_m1", &sglang_sm120_draft_fast::run_mtp_entry_norm_fc_m1);
  m.def("run_hc_k0_stats_m1", &sglang_sm120_draft_fast::run_hc_k0_stats_m1);
  m.def("run_hc_mix_nvfp4_k2_fp8_m1", &sglang_sm120_draft_fast::run_hc_mix_nvfp4_k2_fp8_m1);
  m.def("run_hc_mix_fp8_m1", &sglang_sm120_draft_fast::run_hc_mix_fp8_m1);
  m.def("run_nvfp4_gemv_m1", &sglang_sm120_draft_fast::run_nvfp4_gemv_m1);
  m.def("run_nvfp4_sigmoid_gemv_m1", &sglang_sm120_draft_fast::run_nvfp4_sigmoid_gemv_m1);
  m.def("run_draft_head_4in1_m1", &sglang_sm120_draft_fast::run_draft_head_4in1_m1);
  m.def("create_while_handle", &sglang_sm120_draft_fast::create_while_handle);
  m.def("begin_capture_to_while_node", &sglang_sm120_draft_fast::begin_capture_to_while_node);
  m.def("end_capture_to_while_node", &sglang_sm120_draft_fast::end_capture_to_while_node);
  m.def("run_reset_chain_while_m1", &sglang_sm120_draft_fast::run_reset_chain_while_m1,
        py::arg("seed_token"), py::arg("p0"), py::arg("seed_q"), py::arg("seed_t"),
        py::arg("seed_hidden"), py::arg("all_cache_loc"), py::arg("draft_tokens"),
        py::arg("vt_conf"), py::arg("chain_conf"), py::arg("out_q"), py::arg("out_t"),
        py::arg("dl_product"), py::arg("dl_lengths"), py::arg("dl_predicate"),
        py::arg("dl_forwards"), py::arg("cur_token"), py::arg("cur_hidden"),
        py::arg("cur_cache_loc"), py::arg("iter_idx"), py::arg("tau_vec"),
        py::arg("steps"), py::arg("while_handle_u64"), py::arg("conf_gamma0") = 1.0);
  m.def("run_set_while_handle_from_pred", &sglang_sm120_draft_fast::run_set_while_handle_from_pred);
  m.def("run_partial_blockmax_m1", &sglang_sm120_draft_fast::run_partial_blockmax_m1);
  m.def("run_draft_finalize_while_m1", &sglang_sm120_draft_fast::run_draft_finalize_while_m1,
        py::arg("logits"), py::arg("pkeys"), py::arg("pmax_in"), py::arg("psum_in"),
        py::arg("temps"), py::arg("top_ks"), py::arg("top_ps"), py::arg("min_ps"),
        py::arg("uniforms"), py::arg("hot_tokens"), py::arg("out_probs"), py::arg("out_tokens"),
        py::arg("draft_tokens"), py::arg("vt_conf"), py::arg("chain_conf"),
        py::arg("positions"), py::arg("seq_lens"), py::arg("all_cache_loc"),
        py::arg("cur_token"), py::arg("new_hidden"), py::arg("cur_hidden"),
        py::arg("cur_cache_loc"), py::arg("iter_idx"), py::arg("dl_product"),
        py::arg("dl_lengths"), py::arg("dl_predicate"), py::arg("dl_forwards"),
        py::arg("tau_vec"), py::arg("cta_bn"), py::arg("K"), py::arg("KB"), py::arg("steps"),
        py::arg("temp_scale"), py::arg("onehot_above"), py::arg("greedy_fast"),
        py::arg("while_handle_u64"), py::arg("use_pdl"), py::arg("conf_gamma_recur") = 1.0);
}
