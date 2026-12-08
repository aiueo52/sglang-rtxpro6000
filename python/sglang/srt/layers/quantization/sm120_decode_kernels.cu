// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 aiueo52 and contributors

// SM120 (RTX PRO 6000 Blackwell, sm_120a, 188 SMs) Native CUDA Decode/Verify Kernels V2.
//
// Unified Register-Direct Permuted-K `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` engine:
//   - X is MMA operand A [16 x 16] (covers M=1..16 in ONE MMA, M=17..32 in TWO MMAs reusing W)
//   - W is MMA operand B [16 x 8]  (direct in registers, ZERO sW SMEM, ZERO W warp-shuffles!)
//   - 100% coalesced LDG.128 (__ldcs) on weights, exact 32-byte L2 sectors (uint2) on NVFP4 scales
//   - Zero-bank-conflict LDS.64 on compact per-warp sX_u2 (4 KB for NVFP4 K=128, 2 KB for FP8 K=64)
//   - Full SM120 Programmatic Dependent Launch (griddepcontrol.wait / launch_dependents)
//   - Exact 1-wave grid sizing (160 CTAs on 188 SMs) to eliminate wave-2 tails and split-K atomics
//
// Kernels:
//   1. Dense NVFP4 GEMV (`out_proj` 0-atomic 160-CTA, `in_proj_qkvz` / `qkv_proj` multi-N-tile)
//   2. HyperConnection Mix2 (`hc_k0`, `hc_k1_nvfp4`, `hc_k1_fp8`, `hc_k2_fp8_perm`)
//   3. Fused MoE Router (512x2560 BF16) + Softmax Top-10 + VT MaskTail (160-CTA 1-wave TC!)
//   4. Fused Shared Expert (`gate_up + exact BF16 SiLU*mul + sgate` 161-CTA + `down_proj` 160-CTA)

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

// ============================================================================
// Low-level SM120 PTX Primitives
// ============================================================================

__device__ __forceinline__ void pdl_wait_dev(bool use_pdl) {
#if __CUDA_ARCH__ >= 900
    if (use_pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)use_pdl;
#endif
}

__device__ __forceinline__ void pdl_trigger_dev(bool use_pdl) {
#if __CUDA_ARCH__ >= 900
    if (use_pdl) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#else
    (void)use_pdl;
#endif
}

// Clean CTA-wide PDL completion (SM120):
// At the very end of a kernel with zero trailing work after STG, omitting
// `MEMBAR.SC.GPU + CCTL.IVALL + BAR.SYNC + PREEXIT` lets hardware CTA EXIT drain
// all stores cleanly with full stream-order L2 visibility (100% PDL-race-immune,
// preserves SM L1 cache across launches, verified 0/2000 PDL stress mismatches).
template <bool USE_PDL>
__device__ __forceinline__ void pdl_finish_cta() {
    (void)USE_PDL;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* ptr) {
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* ptr) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(r) : "l"(ptr));
    return r;
}

// b12x Resident Grid Barrier & Explicit L2 Prefetch Primitives (CUDA-graph safe)
__device__ __forceinline__ void prefetch_l2(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ int ld_global_acquire_i32(const int* addr) {
    int val;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.acquire.gpu.s32 %0, [%1];\n" : "=r"(val) : "l"(addr) : "memory");
#else
    val = *reinterpret_cast<const volatile int*>(addr);
#endif
    return val;
}

__device__ __forceinline__ void st_global_i32(int* addr, int val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.s32 [%0], %1;\n" :: "l"(addr), "r"(val) : "memory");
#else
    *reinterpret_cast<volatile int*>(addr) = val;
#endif
}

__device__ __forceinline__ void st_global_release_i32(int* addr, int val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.global.release.gpu.s32 [%0], %1;\n" :: "l"(addr), "r"(val) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile int*>(addr) = val;
#endif
}

__device__ __forceinline__ void spin_wait_global_eq_i32(const int* addr, int expected) {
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

__device__ __forceinline__ void resident_grid_barrier(
    int* barrier_count, int* barrier_epoch, int grid_size) {
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
        const int old_epoch = ld_global_acquire_i32(barrier_epoch);
        const int arrived = atomicAdd(barrier_count, 1);
        if (arrived == grid_size - 1) {
            st_global_i32(barrier_count, 0);
            st_global_release_i32(barrier_epoch, old_epoch + 1);
        } else {
            spin_wait_global_eq_i32(barrier_epoch, old_epoch);
        }
    }
    __syncthreads();
}

// SM120 Native MXFP8 (E4M3) x MXFP6 (E2M3) Block-Scaled MMA (16x8x32, VS=32, UE8M0)
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    __nv_fp8x2_e4m3 p0(make_float2(f0, f1));
    __nv_fp8x2_e4m3 p1(make_float2(f2, f3));
    return static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
#endif
}

__device__ __forceinline__ void mma_m16n8k32_mxf8f6f4_e4m3_e2m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa0, uint32_t sfb0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint16_t bidA = 0, tidA = 0, bidB = 0, tidB = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m3.f32.ue8m0 "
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

// Quantize 32 FP32 values owned by a 4-lane quad (8 floats/lane) into MXFP8 E4M3 + ceiling UE8M0.
__device__ __forceinline__ void quant_k32_quad_f32_to_mxfp8(
    const float f[8], uint32_t& w_lo, uint32_t& w_hi, uint8_t& sf_u8) {
    float amax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    uint32_t exp_u = 127u;
    float inv_sc = 0.0f;
    if (amax > 0.0f) {
        float target = fmaxf(amax * (1.0f / 448.0f), 1.17549435e-38f);
        uint32_t bits = __float_as_uint(target);
        exp_u = ((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1u : 0u);
        if (exp_u < 1u) exp_u = 1u;
        if (exp_u > 253u) exp_u = 253u;
        inv_sc = __uint_as_float((254u - exp_u) << 23);
    }
    sf_u8 = static_cast<uint8_t>(exp_u);
    w_lo = f32x4_to_e4m3x4(f[0] * inv_sc, f[1] * inv_sc, f[2] * inv_sc, f[3] * inv_sc);
    w_hi = f32x4_to_e4m3x4(f[4] * inv_sc, f[5] * inv_sc, f[6] * inv_sc, f[7] * inv_sc);
}

__device__ __forceinline__ void quant_k32_quad_bf16_to_mxfp8(
    uint4 xv, uint32_t& w_lo, uint32_t& w_hi, uint8_t& sf_u8) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float f[8];
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    float2 f2 = __bfloat1622float2(b2[2]);
    float2 f3 = __bfloat1622float2(b2[3]);
    f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
    f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
    quant_k32_quad_f32_to_mxfp8(f, w_lo, w_hi, sf_u8);
}

// Stage X[0..M-1, k_chunk .. k_chunk+63] into per-warp MXFP8 SMEM:
//   sX_fp8[2][2][M_MAX][4] (1 KB for M<=16, 512 B for M<=8, ZERO bank conflicts!)
//   sX_sf[2][M_MAX]        (32 B / 16 B)
template <int M_MAX>
__device__ __forceinline__ void stage_x_k64_mxfp8_warp(
    uint32_t sX_fp8[2][2][M_MAX][4],
    uint8_t sX_sf[2][M_MAX],
    const __nv_bfloat16* __restrict__ x_ptr,
    int M, int64_t stride_xm, int k_chunk, int lane) {
    const int k_u4 = k_chunk >> 3;
    const int q = lane >> 2;    // 0..7 (8 quads per warp)
    const int sub = lane & 3;   // 0..3 (4 lanes = 32 bf16 = 1 MXFP8 block)
    const int p_half = sub >> 1;
    const int g_lo = (sub & 1) << 1;
    const int total_blks = M_MAX * 2;
    #pragma unroll
    for (int blk_idx = q; blk_idx < total_blks; blk_idx += 8) {
        const int m = blk_idx >> 1;
        const int blk = blk_idx & 1;
        uint4 xv = (m < M)
            ? __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * stride_xm) + k_u4 + blk * 4 + sub)
            : make_uint4(0u, 0u, 0u, 0u);
        uint32_t w_lo, w_hi;
        uint8_t sf_u8;
        quant_k32_quad_bf16_to_mxfp8(xv, w_lo, w_hi, sf_u8);
        sX_fp8[blk][p_half][m][g_lo + 0] = w_lo;
        sX_fp8[blk][p_half][m][g_lo + 1] = w_hi;
        if (sub == 0) sX_sf[blk][m] = sf_u8;
    }
    __syncwarp();
}

// Compute 2 native SM120 mxf8f6f4.m16n8k32.e4m3.e2m3.ue8m0 MMAs for one MXFP6 K=64 chunk!
template <int MTILES, bool M_HALF, int M_MAX>
__device__ __forceinline__ void mma_mxfp6_k64_step(
    float acc[MTILES * 4],
    const uint32_t sX_fp8[2][2][M_MAX][4],
    const uint8_t sX_sf[2][M_MAX],
    uint2 q4,
    uint32_t q2,
    uint16_t sf2,
    int groupID,
    int g) {
    const uint32_t b0 = (q4.x & 0x0F0F0F0Fu)        | ((q2 << 4) & 0x30303030u);
    const uint32_t b1 = ((q4.x >> 4) & 0x0F0F0F0Fu) | ((q2 << 2) & 0x30303030u);
    const uint32_t b2 = (q4.y & 0x0F0F0F0Fu)        | (q2        & 0x30303030u);
    const uint32_t b3 = ((q4.y >> 4) & 0x0F0F0F0Fu) | ((q2 >> 2) & 0x30303030u);
    const uint32_t sfb0 = static_cast<uint32_t>(sf2 & 0xFFu);
    const uint32_t sfb1 = static_cast<uint32_t>((sf2 >> 8) & 0xFFu);
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        const int mr_sf = (!M_HALF && (g & 1)) ? (mr + 8) : mr;
        {
            const uint32_t a0 = sX_fp8[0][0][mr][g];
            const uint32_t a2 = sX_fp8[0][1][mr][g];
            const uint32_t a1 = M_HALF ? 0u : sX_fp8[0][0][mr + 8][g];
            const uint32_t a3 = M_HALF ? 0u : sX_fp8[0][1][mr + 8][g];
            const uint32_t sfa0 = static_cast<uint32_t>(sX_sf[0][mr_sf]);
            mma_m16n8k32_mxf8f6f4_e4m3_e2m3_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                a0, a1, a2, a3, b0, b1, sfa0, sfb0);
        }
        {
            const uint32_t a0 = sX_fp8[1][0][mr][g];
            const uint32_t a2 = sX_fp8[1][1][mr][g];
            const uint32_t a1 = M_HALF ? 0u : sX_fp8[1][0][mr + 8][g];
            const uint32_t a3 = M_HALF ? 0u : sX_fp8[1][1][mr + 8][g];
            const uint32_t sfa1 = static_cast<uint32_t>(sX_sf[1][mr_sf]);
            mma_m16n8k32_mxf8f6f4_e4m3_e2m3_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                a0, a1, a2, a3, b2, b3, sfa1, sfb1);
        }
    }
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_u32(uint16_t raw2) {
    uint32_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(raw2));
#else
    __nv_fp8x2_e4m3 p;
    *reinterpret_cast<uint16_t*>(&p) = raw2;
    float2 f2 = static_cast<float2>(p);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    out = *reinterpret_cast<const uint32_t*>(&b2);
#endif
    return out;
}

__device__ __forceinline__ void e4m3x2_pair_to_bf16x2_bcast(
    uint16_t raw2, uint32_t& sc0_bf, uint32_t& sc1_bf) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t pair;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;\n" : "=r"(pair) : "h"(raw2));
    sc0_bf = __byte_perm(pair, pair, 0x1010u);
    sc1_bf = __byte_perm(pair, pair, 0x3232u);
#else
    uint32_t b0 = raw2 & 0xFFu;
    uint32_t b1 = raw2 >> 8;
    sc0_bf = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(b0 | (b0 << 8)));
    sc1_bf = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(b1 | (b1 << 8)));
#endif
}

__device__ __forceinline__ uint32_t e4m3_byte_to_bf16x2_bcast(uint32_t word, int byte_idx) {
    uint32_t b = (word >> (byte_idx << 3)) & 0xFFu;
    uint16_t dup = static_cast<uint16_t>(b | (b << 8));
    return e4m3x2_to_bf16x2_u32(dup);
}

__device__ __forceinline__ uint32_t bf16x2_mul_u32(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ void unpack_e2m1x8_u32(
    uint32_t packed4, uint32_t& u0, uint32_t& u1, uint32_t& u2, uint32_t& u3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm(
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3)
        : "r"(packed4));
#else
    auto dec = [](uint32_t nib) -> float {
        static constexpr float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        float v = lut[nib & 7u];
        return (nib & 8u) ? -v : v;
    };
    auto pack2 = [&](uint32_t byte_v) -> uint32_t {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(dec(byte_v & 0xFu), dec((byte_v >> 4) & 0xFu));
        return *reinterpret_cast<const uint32_t*>(&b2);
    };
    u0 = pack2(packed4 & 0xFFu);
    u1 = pack2((packed4 >> 8) & 0xFFu);
    u2 = pack2((packed4 >> 16) & 0xFFu);
    u3 = pack2((packed4 >> 24) & 0xFFu);
#endif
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

__device__ __forceinline__ float dot8_bf16x2_f32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint4 x_u4) {
    float2 wx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0));
    float2 wx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1));
    float2 wx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w2));
    float2 wx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w3));
    float2 xx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_u4.x));
    float2 xx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_u4.y));
    float2 xx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_u4.z));
    float2 xx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_u4.w));
    float s = wx0.x * xx0.x;
    s = fmaf(wx0.y, xx0.y, s);
    s = fmaf(wx1.x, xx1.x, s);
    s = fmaf(wx1.y, xx1.y, s);
    s = fmaf(wx2.x, xx2.x, s);
    s = fmaf(wx2.y, xx2.y, s);
    s = fmaf(wx3.x, xx3.x, s);
    s = fmaf(wx3.y, xx3.y, s);
    return s;
}

__device__ __forceinline__ void store_y_bf16(
    __nv_bfloat16* y_ptr, __nv_bfloat16* y2_ptr,
    int m, int n, int split_n, int64_t stride_ym, int64_t stride_y2m, __nv_bfloat16 v) {
    if (split_n > 0) {
        if (n < split_n) {
            y_ptr[static_cast<int64_t>(m) * stride_ym + n] = v;
        } else {
            y2_ptr[static_cast<int64_t>(m) * stride_y2m + (n - split_n)] = v;
        }
    } else {
        y_ptr[static_cast<int64_t>(m) * stride_ym + n] = v;
    }
}

template <typename Fn>
inline int launch_pdl_kernel(
    Fn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool use_pdl) {
    return 0;
}

template <typename Fn, typename... Args>
inline int launch_pdl_kernel(
    Fn kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool use_pdl,
    Args... args) {
    if (!use_pdl) {
        kernel<<<grid, block, smem, stream>>>(args...);
        return static_cast<int>(cudaGetLastError());
    }
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, args...);
    return static_cast<int>(err);
}

// ============================================================================
// Shared Permuted-K Register-Direct Helpers (Per-Warp sX, Zero Bank Conflicts)
// ============================================================================

// Stage X[0..M-1, k_chunk .. k_chunk+127] into per-warp sX[8][M_MAX][4] (uint2)
// Mapping: sX[s][m][g] holds X[m, k_chunk + 32*g + 4*s + {0..3}]
// 100% coalesced uint4 loads, zero bank conflicts on LDS.64!
template <int M_MAX, bool COHERENT = false>
__device__ __forceinline__ void stage_x_k128_warp(
    uint2 sX[8][M_MAX][4],
    const __nv_bfloat16* __restrict__ x_ptr,
    int M, int64_t stride_xm, int k_chunk, int lane) {
    const int k_u4 = k_chunk >> 3;  // uint4 index
    const int total = M_MAX * 16;   // 16 uint4 per row = 128 bf16
    #pragma unroll
    for (int idx = lane; idx < total; idx += 32) {
        const int m = idx >> 4;
        const int col = idx & 15;
        const int g_x = col >> 2;
        const int s_pair = (col & 3) << 1;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (m < M) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * stride_xm) + k_u4 + col;
            xv = COHERENT ? __ldcg(xp) : __ldg(xp);
        }
        sX[s_pair][m][g_x]     = make_uint2(xv.x, xv.y);
        sX[s_pair + 1][m][g_x] = make_uint2(xv.z, xv.w);
    }
    __syncwarp();
}

// Stage X[0..M-1, k_chunk .. k_chunk+63] into per-warp sX[4][M_MAX][4] (uint2)
// Mapping: sX[s][m][g] holds X[m, k_chunk + 16*g + 4*s + {0..3}]
template <int M_MAX, bool COHERENT = false>
__device__ __forceinline__ void stage_x_k64_warp(
    uint2 sX[4][M_MAX][4],
    const __nv_bfloat16* __restrict__ x_ptr,
    int M, int64_t stride_xm, int k_chunk, int lane) {
    const int k_u4 = k_chunk >> 3;
    const int total = M_MAX * 8;  // 8 uint4 per row = 64 bf16
    #pragma unroll
    for (int idx = lane; idx < total; idx += 32) {
        const int m = idx >> 3;
        const int col = idx & 7;
        const int g_x = col >> 1;
        const int s_pair = (col & 1) << 1;
        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
        if (m < M) {
            const uint4* xp = reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * stride_xm) + k_u4 + col;
            xv = COHERENT ? __ldcg(xp) : __ldg(xp);
        }
        sX[s_pair][m][g_x]     = make_uint2(xv.x, xv.y);
        sX[s_pair + 1][m][g_x] = make_uint2(xv.z, xv.w);
    }
    __syncwarp();
}

// Compute 8 mma.m16n8k16 steps for one NVFP4 K=128 chunk (1 uint4 qw + packed bf16x2 pair sc_pair_bf)
// Extracting sc0_bf/sc1_bf lazily right before their half saves 1-2 peak registers (0 spill!).
template <int MTILES, bool M_HALF, int M_MAX>
__device__ __forceinline__ void mma_nvfp4_k128_step_pair(
    float acc[MTILES * 4],
    const uint2 sX[8][M_MAX][4],
    uint4 qw,
    uint32_t sc_pair_bf,
    int groupID,
    int g) {
    uint32_t u0, u1, u2, u3;
    auto do_word = [&](uint32_t w32, uint32_t sc_bf, int s_base) {
        unpack_e2m1x8_u32(w32, u0, u1, u2, u3);
        uint32_t b0 = bf16x2_mul_u32(u0, sc_bf);
        uint32_t b1 = bf16x2_mul_u32(u1, sc_bf);
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo = sX[s_base][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi = sX[s_base][mr + 8][g];
                a1 = hi.x; a3 = hi.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo.x, a1, lo.y, a3, b0, b1);
        }
        uint32_t b2 = bf16x2_mul_u32(u2, sc_bf);
        uint32_t b3 = bf16x2_mul_u32(u3, sc_bf);
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo = sX[s_base + 1][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi = sX[s_base + 1][mr + 8][g];
                a1 = hi.x; a3 = hi.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo.x, a1, lo.y, a3, b2, b3);
        }
    };
    const uint32_t sc0_bf = __byte_perm(sc_pair_bf, sc_pair_bf, 0x1010u);
    do_word(qw.x, sc0_bf, 0);
    do_word(qw.y, sc0_bf, 2);
    const uint32_t sc1_bf = __byte_perm(sc_pair_bf, sc_pair_bf, 0x3232u);
    do_word(qw.z, sc1_bf, 4);
    do_word(qw.w, sc1_bf, 6);
}

template <int MTILES, bool M_HALF, int M_MAX>
__device__ __forceinline__ void mma_nvfp4_k128_step_lowreg(
    float acc[MTILES * 4],
    const uint2 sX[8][M_MAX][4],
    uint4 qw,
    uint2 sc8,
    int c,
    int groupID,
    int g) {
    uint32_t s_lo4 = __shfl_sync(0xffffffffu, sc8.x, c, 4);
    uint32_t s_hi4 = __shfl_sync(0xffffffffu, sc8.y, c, 4);
    uint32_t s_pick = (g < 2) ? s_lo4 : s_hi4;
    uint32_t sc_pair = (g & 1) ? (s_pick >> 16) : (s_pick & 0xFFFFu);
    uint32_t u0, u1, u2, u3;
    auto do_word = [&](uint32_t w32, uint32_t sc_bf, int s_base) {
        unpack_e2m1x8_u32(w32, u0, u1, u2, u3);
        uint32_t b0 = bf16x2_mul_u32(u0, sc_bf);
        uint32_t b1 = bf16x2_mul_u32(u1, sc_bf);
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo = sX[s_base][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi = sX[s_base][mr + 8][g];
                a1 = hi.x; a3 = hi.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo.x, a1, lo.y, a3, b0, b1);
        }
        uint32_t b2 = bf16x2_mul_u32(u2, sc_bf);
        uint32_t b3 = bf16x2_mul_u32(u3, sc_bf);
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo = sX[s_base + 1][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi = sX[s_base + 1][mr + 8][g];
                a1 = hi.x; a3 = hi.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo.x, a1, lo.y, a3, b2, b3);
        }
    };
    const uint32_t sc0_bf = e4m3_byte_to_bf16x2_bcast(sc_pair, 0);
    do_word(qw.x, sc0_bf, 0);
    do_word(qw.y, sc0_bf, 2);
    const uint32_t sc1_bf = e4m3_byte_to_bf16x2_bcast(sc_pair, 1);
    do_word(qw.z, sc1_bf, 4);
    do_word(qw.w, sc1_bf, 6);
}

// Compute 8 mma.m16n8k16 steps for one NVFP4 K=128 chunk (1 uint4 qw + 2 scales sc0_bf, sc1_bf)
// MTILES = 1 (M <= 16) or 2 (M <= 32). If M_HALF=true (M <= 8), skips a1/a3 LDS!
template <int MTILES, bool M_HALF, int M_MAX>
__device__ __forceinline__ void mma_nvfp4_k128_step(
    float acc[MTILES * 4],
    const uint2 sX[8][M_MAX][4],
    uint4 qw,
    uint32_t sc0_bf,
    uint32_t sc1_bf,
    int groupID,
    int g) {
    uint32_t u0, u1, u2, u3;
    auto do_word = [&](uint32_t w32, uint32_t sc_bf, int s_base) {
        unpack_e2m1x8_u32(w32, u0, u1, u2, u3);
        uint32_t b0 = bf16x2_mul_u32(u0, sc_bf);
        uint32_t b1 = bf16x2_mul_u32(u1, sc_bf);
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo = sX[s_base][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi = sX[s_base][mr + 8][g];
                a1 = hi.x; a3 = hi.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo.x, a1, lo.y, a3, b0, b1);
        }
        uint32_t b2 = bf16x2_mul_u32(u2, sc_bf);
        uint32_t b3 = bf16x2_mul_u32(u3, sc_bf);
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo = sX[s_base + 1][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi = sX[s_base + 1][mr + 8][g];
                a1 = hi.x; a3 = hi.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo.x, a1, lo.y, a3, b2, b3);
        }
    };
    do_word(qw.x, sc0_bf, 0);
    do_word(qw.y, sc0_bf, 2);
    do_word(qw.z, sc1_bf, 4);
    do_word(qw.w, sc1_bf, 6);
}

// Compute 4 mma.m16n8k16 steps for one FP8 K=64 chunk (1 uint4 w8)
template <int MTILES, bool M_HALF, int M_MAX>
__device__ __forceinline__ void mma_fp8_k64_step(
    float acc[MTILES * 4],
    const uint2 sX[4][M_MAX][4],
    uint4 w8,
    int groupID,
    int g) {
    auto do_word = [&](uint32_t w32, int s) {
        uint32_t b0 = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(w32 & 0xFFFFu));
        uint32_t b1 = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(w32 >> 16));
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo = sX[s][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi = sX[s][mr + 8][g];
                a1 = hi.x; a3 = hi.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo.x, a1, lo.y, a3, b0, b1);
        }
    };
    do_word(w8.x, 0);
    do_word(w8.y, 1);
    do_word(w8.z, 2);
    do_word(w8.w, 3);
}

// Compute 4 mma.m16n8k16 steps for one NVFP4 K=64 chunk (1 uint2 qw + 1 uint8 bs per lane g)
// Matches sX[4][M_MAX][4] layout (supports K=320, K=640, any K%64==0!).
template <int MTILES, bool M_HALF, int M_MAX>
__device__ __forceinline__ void mma_nvfp4_k64_step(
    float acc[MTILES * 4],
    const uint2 sX[4][M_MAX][4],
    uint2 qw,
    uint8_t bs_byte,
    int groupID,
    int g) {
    const uint32_t sc_bf = e4m3_byte_to_bf16x2_bcast(static_cast<uint32_t>(bs_byte), 0);
    uint32_t u0, u1, u2, u3;
    auto do_word = [&](uint32_t w32, int s_base) {
        unpack_e2m1x8_u32(w32, u0, u1, u2, u3);
        uint32_t b0 = bf16x2_mul_u32(u0, sc_bf);
        uint32_t b1 = bf16x2_mul_u32(u1, sc_bf);
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo = sX[s_base][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi = sX[s_base][mr + 8][g];
                a1 = hi.x; a3 = hi.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo.x, a1, lo.y, a3, b0, b1);
        }
        uint32_t b2 = bf16x2_mul_u32(u2, sc_bf);
        uint32_t b3 = bf16x2_mul_u32(u3, sc_bf);
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo = sX[s_base + 1][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi = sX[s_base + 1][mr + 8][g];
                a1 = hi.x; a3 = hi.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo.x, a1, lo.y, a3, b2, b3);
        }
    };
    do_word(qw.x, 0);
    do_word(qw.y, 2);
}

__device__ __forceinline__ uint32_t extract_k512_scale_pair_bf(uint2 sc8, int c, int g) {
    uint32_t s_lo4 = __shfl_sync(0xffffffffu, sc8.x, c, 4);
    uint32_t s_hi4 = __shfl_sync(0xffffffffu, sc8.y, c, 4);
    uint32_t s_pick = (g < 2) ? s_lo4 : s_hi4;
    uint16_t sc_pair = static_cast<uint16_t>((g & 1) ? (s_pick >> 16) : (s_pick & 0xFFFFu));
    return e4m3x2_to_bf16x2_u32(sc_pair);
}

__device__ __forceinline__ uint32_t extract_k256_scale_pair_bf(uint32_t sc4, int c, int g) {
    uint32_t s_lo4 = __shfl_sync(0xffffffffu, sc4, c * 2 + 0, 4);
    uint32_t s_hi4 = __shfl_sync(0xffffffffu, sc4, c * 2 + 1, 4);
    uint32_t s_pick = (g < 2) ? s_lo4 : s_hi4;
    uint16_t sc_pair = static_cast<uint16_t>((g & 1) ? (s_pick >> 16) : (s_pick & 0xFFFFu));
    return e4m3x2_to_bf16x2_u32(sc_pair);
}

// Extract the 2 block scales (sc0_bf, sc1_bf) for chunk c in 0..3 from K=512 uint2 sc8
__device__ __forceinline__ void extract_k512_scales(
    uint2 sc8, int c, int g, uint32_t& sc0_bf, uint32_t& sc1_bf) {
    uint32_t s_lo4 = __shfl_sync(0xffffffffu, sc8.x, c, 4);
    uint32_t s_hi4 = __shfl_sync(0xffffffffu, sc8.y, c, 4);
    uint32_t s_pick = (g < 2) ? s_lo4 : s_hi4;
    uint16_t sc_pair = static_cast<uint16_t>((g & 1) ? (s_pick >> 16) : (s_pick & 0xFFFFu));
    e4m3x2_pair_to_bf16x2_bcast(sc_pair, sc0_bf, sc1_bf);
}

// Extract the 2 block scales (sc0_bf, sc1_bf) for chunk c in 0..1 from K=256 uint32_t sc4
// Lane g in 0..3 holds bytes [4*g .. 4*g+3] (blocks 4*g .. 4*g+3 of 16).
__device__ __forceinline__ void extract_k256_scales(
    uint32_t sc4, int c, int g, uint32_t& sc0_bf, uint32_t& sc1_bf) {
    uint32_t s_lo4 = __shfl_sync(0xffffffffu, sc4, c * 2 + 0, 4);
    uint32_t s_hi4 = __shfl_sync(0xffffffffu, sc4, c * 2 + 1, 4);
    uint32_t s_pick = (g < 2) ? s_lo4 : s_hi4;
    uint16_t sc_pair = static_cast<uint16_t>((g & 1) ? (s_pick >> 16) : (s_pick & 0xFFFFu));
    e4m3x2_pair_to_bf16x2_bcast(sc_pair, sc0_bf, sc1_bf);
}

// ============================================================================
// 1. SM120 DENSE NVFP4 GEMV V2 (Zero-sW Register-Direct Permuted-K TC!)
// ============================================================================
//
// Each CTA handles `N_TILES * 8` output rows (`N_TILES` = 2 -> 16 rows, 4 -> 32 rows, 8 -> 64 rows),
// using `WARPS_K` K-warps (e.g., 4 for K=6144 -> 0-atomic 160 CTAs! 5 for K=2560 -> 1 K512/warp!).
// Each K-warp processes `K_SUPER` tiles of K=512, reusing its own 4 KB sX_w across all `N_TILES`!

template <int N_TILES, int WARPS_K, int MTILES, bool M_HALF, bool PER_CHANNEL, bool USE_PDL>
__global__ void __launch_bounds__(WARPS_K * 32, ((N_TILES >= 8 && MTILES >= 2) ? 1 : (MTILES >= 2 || N_TILES >= 4 || WARPS_K >= 6 ? 2 : 4))) nvfp4_gemv_v2_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ wq_ptr,
    const uint8_t* __restrict__ bs_ptr,
    const float* __restrict__ gs_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    __nv_bfloat16* __restrict__ y2_ptr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_qn, int64_t stride_sn,
    int64_t stride_ym, int64_t stride_y2m, int split_n) {

    constexpr int BLOCK_N = N_TILES * 8;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid_n = blockIdx.x;
    const int n_base = pid_n * BLOCK_N;
    if (n_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;  // 0..7
    const int g = lane & 3;         // 0..3

    const int n_k512 = K >> 9;      // K / 512 (5 for 2560, 12 for 6144)
    const int64_t wq_step = 8 * stride_qn;
    const int64_t bs_step = 8 * stride_sn;
    const uint8_t* wq_row0 = wq_ptr + static_cast<int64_t>(min(n_base + groupID, N - 1)) * stride_qn;
    const uint8_t* bs_row0 = bs_ptr + static_cast<int64_t>(min(n_base + groupID, N - 1)) * stride_sn;

    // Per-warp private sX[8][M_MAX][4] aliased with s_red via union (fits <= 40 KB even at M=32!)
    __shared__ union {
        uint2 sX[WARPS_K][8][M_MAX][4];
        float s_red[WARPS_K][M_MAX][BLOCK_N];
    } smem;

    float acc[N_TILES][MTILES * 4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        #pragma unroll
        for (int i = 0; i < MTILES * 4; ++i) acc[nt][i] = 0.0f;
    }

    pdl_wait_dev(USE_PDL);

    #pragma unroll 1
    for (int ks = warp; ks < n_k512; ks += WARPS_K) {
        const int k_super = ks << 9;
        const int wq_super = ks << 4;
        const int bs_off = (ks << 2) + g;

        uint2 sc_cur[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            sc_cur[nt] = ld_cs_u2(reinterpret_cast<const uint2*>(bs_row0 + nt * bs_step) + bs_off);
        }

        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const int wq_off = wq_super + (c << 2) + g;
            // Prefetch nt=0 weights while staging sX[warp]!
            uint4 qw_cur = ld_cs_u4(reinterpret_cast<const uint4*>(wq_row0) + wq_off);
            stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, stride_xm, k_super + (c << 7), lane);

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint4 qw_nxt = (nt + 1 < N_TILES)
                    ? ld_cs_u4(reinterpret_cast<const uint4*>(wq_row0 + (nt + 1) * wq_step) + wq_off)
                    : make_uint4(0u, 0u, 0u, 0u);
                if constexpr (N_TILES * MTILES >= 8 && !M_HALF) {
                    mma_nvfp4_k128_step_lowreg<MTILES, M_HALF, M_MAX>(
                        acc[nt], smem.sX[warp], qw_cur, sc_cur[nt], c, groupID, g);
                } else {
                    uint32_t sc_pair_bf = extract_k512_scale_pair_bf(sc_cur[nt], c, g);
                    mma_nvfp4_k128_step_pair<MTILES, M_HALF, M_MAX>(
                        acc[nt], smem.sX[warp], qw_cur, sc_pair_bf, groupID, g);
                }
                qw_cur = qw_nxt;
            }
        }
    }

    __syncthreads();  // Finish all sX reads before reusing smem for s_red!
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int n0 = nt * 8 + g * 2;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            smem.s_red[warp][mr][n0 + 0] = acc[nt][mt * 4 + 0];
            smem.s_red[warp][mr][n0 + 1] = acc[nt][mt * 4 + 1];
            if constexpr (!M_HALF) {
                smem.s_red[warp][mr + 8][n0 + 0] = acc[nt][mt * 4 + 2];
                smem.s_red[warp][mr + 8][n0 + 1] = acc[nt][mt * 4 + 3];
            }
        }
    }
    __syncthreads();

    const float g_scalar = PER_CHANNEL ? 1.0f : __ldg(gs_ptr);
    const int tot = M * BLOCK_N;
    for (int idx = threadIdx.x; idx < tot; idx += WARPS_K * 32) {
        const int m = idx / BLOCK_N;
        const int nl = idx - m * BLOCK_N;
        const int n = n_base + nl;
        if (n < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_K; ++w) sum += smem.s_red[w][m][nl];
            const float gs = PER_CHANNEL ? __ldg(gs_ptr + n) : g_scalar;
            store_y_bf16(y_ptr, y2_ptr, m, n, split_n, stride_ym, stride_y2m,
                         __float2bfloat16_rn(sum * gs));
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// ============================================================================
// 1B. SM120 DENSE NVFP4 OUT_PROJ V3 (160 CTAs, 0-Atomic, 6-Warp, 2-Deep Prefetch!)
//     Targeted specifically at GDN out_proj & QSA o_proj: N=2560, K=6144 (48 calls/step!)
//     Pre-hoists 100% of block scales + 12.3 KB/CTA weights BEFORE pdl_wait (3x Little's Law)!
// ============================================================================
template <bool M_HALF, bool PER_CHANNEL, bool USE_PDL>
__global__ void __launch_bounds__(192, 2) nvfp4_outproj_v3_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ wq_ptr,
    const uint8_t* __restrict__ bs_ptr,
    const float* __restrict__ gs_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_qn, int64_t stride_sn, int64_t stride_ym) {

    constexpr int WARPS_K = 6;
    constexpr int BLOCK_N = 16;
    constexpr int M_MAX = M_HALF ? 8 : 16;

    const int pid_n = blockIdx.x;  // 0..159 (16 rows/CTA -> 2560 rows, EXACT 1 WAVE!)
    const int n_base = pid_n * BLOCK_N;
    if (n_base >= N) return;

    const int warp = threadIdx.x >> 5;  // 0..5 -> owns ks0 = warp, ks1 = warp + 6 (2 x K512 = 1024 K!)
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;      // 0..7
    const int g = lane & 3;             // 0..3

    const uint4* wq0 = reinterpret_cast<const uint4*>(
        wq_ptr + static_cast<int64_t>(n_base + groupID) * stride_qn);
    const uint4* wq1 = reinterpret_cast<const uint4*>(
        wq_ptr + static_cast<int64_t>(n_base + 8 + groupID) * stride_qn);
    const uint2* bs0 = reinterpret_cast<const uint2*>(
        bs_ptr + static_cast<int64_t>(n_base + groupID) * stride_sn);
    const uint2* bs1 = reinterpret_cast<const uint2*>(
        bs_ptr + static_cast<int64_t>(n_base + 8 + groupID) * stride_sn);

    const int ks0 = warp;
    const int ks1 = warp + 6;
    const int wq_s0 = ks0 << 4;
    const int wq_s1 = ks1 << 4;

    // PRE-PDL HOIST: 100% of block scales + chunks 0 & 1 (12.3 KB/CTA in flight BEFORE pdl_wait!)
    uint2 sc0_a = ld_cs_u2(bs0 + (ks0 << 2) + g);
    uint2 sc1_a = ld_cs_u2(bs1 + (ks0 << 2) + g);
    uint2 sc0_b = ld_cs_u2(bs0 + (ks1 << 2) + g);
    uint2 sc1_b = ld_cs_u2(bs1 + (ks1 << 2) + g);

    uint4 w0_cur = ld_cs_u4(wq0 + wq_s0 + 0 + g);
    uint4 w1_cur = ld_cs_u4(wq1 + wq_s0 + 0 + g);
    uint4 w0_mid = ld_cs_u4(wq0 + wq_s0 + 4 + g);
    uint4 w1_mid = ld_cs_u4(wq1 + wq_s0 + 4 + g);

    __shared__ union {
        uint2 sX[WARPS_K][8][M_MAX][4];
        float s_red[WARPS_K][M_MAX][BLOCK_N];
    } smem;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    pdl_wait_dev(USE_PDL);

    auto do_step = [&](int k_off, uint2 s0_u2, uint2 s1_u2, int c_in_512,
                       uint4 w0_c, uint4 w1_c,
                       bool has_nxt, int nxt_wq_off, uint4& w0_n, uint4& w1_n) {
        if (has_nxt) {
            w0_n = ld_cs_u4(wq0 + nxt_wq_off + g);
            w1_n = ld_cs_u4(wq1 + nxt_wq_off + g);
        }
        stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, stride_xm, k_off, lane);
        uint32_t sc0_bf, sc1_bf;
        extract_k512_scales(s0_u2, c_in_512, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc0, smem.sX[warp], w0_c, sc0_bf, sc1_bf, groupID, g);
        extract_k512_scales(s1_u2, c_in_512, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc1, smem.sX[warp], w1_c, sc0_bf, sc1_bf, groupID, g);
    };

    uint4 w0_nxt, w1_nxt;
    // Super-tile 0 (ks0: chunks 0..3), always 2 chunks ahead!
    do_step((ks0 << 9) +   0, sc0_a, sc1_a, 0, w0_cur, w1_cur, true,  wq_s0 +  8, w0_nxt, w1_nxt); w0_cur = w0_mid; w1_cur = w1_mid; w0_mid = w0_nxt; w1_mid = w1_nxt;
    do_step((ks0 << 9) + 128, sc0_a, sc1_a, 1, w0_cur, w1_cur, true,  wq_s0 + 12, w0_nxt, w1_nxt); w0_cur = w0_mid; w1_cur = w1_mid; w0_mid = w0_nxt; w1_mid = w1_nxt;
    do_step((ks0 << 9) + 256, sc0_a, sc1_a, 2, w0_cur, w1_cur, true,  wq_s1 +  0, w0_nxt, w1_nxt); w0_cur = w0_mid; w1_cur = w1_mid; w0_mid = w0_nxt; w1_mid = w1_nxt;
    do_step((ks0 << 9) + 384, sc0_a, sc1_a, 3, w0_cur, w1_cur, true,  wq_s1 +  4, w0_nxt, w1_nxt); w0_cur = w0_mid; w1_cur = w1_mid; w0_mid = w0_nxt; w1_mid = w1_nxt;
    // Super-tile 1 (ks1: chunks 0..3)
    do_step((ks1 << 9) +   0, sc0_b, sc1_b, 0, w0_cur, w1_cur, true,  wq_s1 +  8, w0_nxt, w1_nxt); w0_cur = w0_mid; w1_cur = w1_mid; w0_mid = w0_nxt; w1_mid = w1_nxt;
    do_step((ks1 << 9) + 128, sc0_b, sc1_b, 1, w0_cur, w1_cur, true,  wq_s1 + 12, w0_nxt, w1_nxt); w0_cur = w0_mid; w1_cur = w1_mid; w0_mid = w0_nxt; w1_mid = w1_nxt;
    do_step((ks1 << 9) + 256, sc0_b, sc1_b, 2, w0_cur, w1_cur, false, 0,          w0_nxt, w1_nxt); w0_cur = w0_mid; w1_cur = w1_mid;
    do_step((ks1 << 9) + 384, sc0_b, sc1_b, 3, w0_cur, w1_cur, false, 0,          w0_nxt, w1_nxt);

    __syncthreads();
    {
        const int n0 = g * 2;
        smem.s_red[warp][groupID][n0 + 0] = acc0[0];
        smem.s_red[warp][groupID][n0 + 1] = acc0[1];
        smem.s_red[warp][groupID][8 + n0 + 0] = acc1[0];
        smem.s_red[warp][groupID][8 + n0 + 1] = acc1[1];
        if constexpr (!M_HALF) {
            smem.s_red[warp][groupID + 8][n0 + 0] = acc0[2];
            smem.s_red[warp][groupID + 8][n0 + 1] = acc0[3];
            smem.s_red[warp][groupID + 8][8 + n0 + 0] = acc1[2];
            smem.s_red[warp][groupID + 8][8 + n0 + 1] = acc1[3];
        }
    }
    __syncthreads();

    const float g_scalar = PER_CHANNEL ? 1.0f : __ldg(gs_ptr);
    const int tot = M * BLOCK_N;
    for (int idx = threadIdx.x; idx < tot; idx += WARPS_K * 32) {
        const int m = idx >> 4;
        const int nl = idx & 15;
        const int n = n_base + nl;
        float sum = smem.s_red[0][m][nl] + smem.s_red[1][m][nl] + smem.s_red[2][m][nl]
                  + smem.s_red[3][m][nl] + smem.s_red[4][m][nl] + smem.s_red[5][m][nl];
        const float gs = PER_CHANNEL ? __ldg(gs_ptr + n) : g_scalar;
        y_ptr[static_cast<int64_t>(m) * stride_ym + n] = __float2bfloat16_rn(sum * gs);
    }
    pdl_finish_cta<USE_PDL>();
}

// ============================================================================
// 2. SM120 HYPERCONNECTION MIX2 (K0 + K1 NVFP4/FP8 V2 + K2 FP8 Perm V2)
// ============================================================================

// HC K0 (SM120 tuned: 1.65-1.81us vs 2.02us Triton)
template <bool FUSE_APPLY, bool FUSE_SHARED, bool FUSE_GATE, bool ZERO_TRAW, bool USE_PDL>
__global__ void __launch_bounds__(320, 4) hc_k0_stats_apply_2560_kernel(
    __nv_bfloat16* __restrict__ x_out_ptr,
    const __nv_bfloat16* __restrict__ norm_w_ptr,
    float* __restrict__ inv_rms_ptr,
    __nv_bfloat16* __restrict__ normed_ptr,
    float* __restrict__ t_raw_ptr,
    const __nv_bfloat16* __restrict__ inject_w_ptr,
    float* __restrict__ gate_partials_ptr,
    const __nv_bfloat16* __restrict__ apply_resid_ptr,
    const __nv_bfloat16* __restrict__ apply_block_ptr,
    const float* __restrict__ apply_part_ptr,
    const __nv_bfloat16* __restrict__ apply_shared_ptr,
    const float* __restrict__ apply_sgate_ptr,
    int num_rows, int lowrank, int prev_splits, float eps) {

    constexpr int HS = 2560;
    constexpr int HC = 4;
    constexpr int K = HC * HS;

    const int pid = blockIdx.x;
    const int m = pid >> 2;
    const int c = pid & 3;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t base_u4 = (static_cast<int64_t>(m) * K + c * HS) >> 3;
    const int64_t row_u4 = (static_cast<int64_t>(m) * HS) >> 3;

    uint4 nw_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w_ptr + c * HS) + tid);
    const __nv_bfloat162* nw_b2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u4);
    float nw[8];
    {
        float2 f0 = __bfloat1622float2(nw_b2[0]);
        float2 f1 = __bfloat1622float2(nw_b2[1]);
        float2 f2 = __bfloat1622float2(nw_b2[2]);
        float2 f3 = __bfloat1622float2(nw_b2[3]);
        nw[0] = 1.0f + f0.x; nw[1] = 1.0f + f0.y;
        nw[2] = 1.0f + f1.x; nw[3] = 1.0f + f1.y;
        nw[4] = 1.0f + f2.x; nw[5] = 1.0f + f2.y;
        nw[6] = 1.0f + f3.x; nw[7] = 1.0f + f3.y;
    }

    pdl_wait_dev(USE_PDL);

    __shared__ float s_a;
    float xv[8];
    if constexpr (FUSE_APPLY) {
        if (warp == 0) {
            float partial = 0.0f;
            for (int ps = lane; ps < prev_splits; ps += 32) {
                partial += __ldg(apply_part_ptr + (m * prev_splits + ps) * HC + c);
            }
            partial += __shfl_xor_sync(0xffffffffu, partial, 16);
            partial += __shfl_xor_sync(0xffffffffu, partial, 8);
            partial += __shfl_xor_sync(0xffffffffu, partial, 4);
            partial += __shfl_xor_sync(0xffffffffu, partial, 2);
            partial += __shfl_xor_sync(0xffffffffu, partial, 1);
            if (lane == 0) {
                s_a = 2.0f / (1.0f + __expf(-partial * 0.25f));
            }
        }

        uint4 r_u4 = __ldg(reinterpret_cast<const uint4*>(apply_resid_ptr) + base_u4 + tid);
        uint4 y_u4 = __ldg(reinterpret_cast<const uint4*>(apply_block_ptr) + row_u4 + tid);
        const __nv_bfloat162* r_b2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
        const __nv_bfloat162* y_b2 = reinterpret_cast<const __nv_bfloat162*>(&y_u4);

        uint4 sh_u4;
        float sg = 0.0f;
        if constexpr (FUSE_SHARED) {
            sh_u4 = __ldg(reinterpret_cast<const uint4*>(apply_shared_ptr) + row_u4 + tid);
            sg = __ldg(apply_sgate_ptr + m);
        }
        const __nv_bfloat162* sh_b2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
        __syncthreads();
        const float a = s_a;

        uint4 xb_u4;
        __nv_bfloat162* xb_b2 = reinterpret_cast<__nv_bfloat162*>(&xb_u4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 rf = __bfloat1622float2(r_b2[k]);
            float2 yf = __bfloat1622float2(y_b2[k]);
            if constexpr (FUSE_SHARED) {
                float2 sf = __bfloat1622float2(sh_b2[k]);
                __nv_bfloat162 ysum = __floats2bfloat162_rn(yf.x + sg * sf.x, yf.y + sg * sf.y);
                yf = __bfloat1622float2(ysum);
            }
            __nv_bfloat162 xb = __floats2bfloat162_rn(rf.x + a * yf.x, rf.y + a * yf.y);
            xb_b2[k] = xb;
            float2 xf = __bfloat1622float2(xb);
            xv[k * 2 + 0] = xf.x;
            xv[k * 2 + 1] = xf.y;
        }
        reinterpret_cast<uint4*>(x_out_ptr)[base_u4 + tid] = xb_u4;
    } else {
        uint4 x_u4 = __ldg(reinterpret_cast<const uint4*>(x_out_ptr) + base_u4 + tid);
        const __nv_bfloat162* x_b2 = reinterpret_cast<const __nv_bfloat162*>(&x_u4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(x_b2[k]);
            xv[k * 2 + 0] = xf.x;
            xv[k * 2 + 1] = xf.y;
        }
    }

    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) sq = fmaf(xv[i], xv[i], sq);
    sq += __shfl_xor_sync(0xffffffffu, sq, 16);
    sq += __shfl_xor_sync(0xffffffffu, sq, 8);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);

    __shared__ float s_warp[10];
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();

    float tot_sq = 0.0f;
    #pragma unroll
    for (int w = 0; w < 10; ++w) tot_sq += s_warp[w];
    float inv_rms = rsqrtf(tot_sq * (1.0f / static_cast<float>(HS)) + eps);
    if (tid == 0) inv_rms_ptr[pid] = inv_rms;

    uint4 nrm_u4;
    __nv_bfloat162* nrm_b2 = reinterpret_cast<__nv_bfloat162*>(&nrm_u4);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        nrm_b2[k] = __floats2bfloat162_rn(
            xv[k * 2 + 0] * inv_rms * nw[k * 2 + 0],
            xv[k * 2 + 1] * inv_rms * nw[k * 2 + 1]);
    }
    reinterpret_cast<uint4*>(normed_ptr)[base_u4 + tid] = nrm_u4;

    if constexpr (ZERO_TRAW) {
        int total_z = num_rows * lowrank;
        int num_tasks = num_rows * HC;
        for (int z = pid * 320 + tid; z < total_z; z += num_tasks * 320) {
            t_raw_ptr[z] = 0.0f;
        }
    }

    if constexpr (!FUSE_GATE) {
        pdl_finish_cta<USE_PDL>();
        return;
    }

    float nf[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(nrm_b2[k]);
        nf[k * 2 + 0] = f.x;
        nf[k * 2 + 1] = f.y;
    }
    __shared__ float s_gw[4][10];
    #pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        uint4 gw_u4 = __ldg(reinterpret_cast<const uint4*>(inject_w_ptr + cc * K + c * HS) + tid);
        const __nv_bfloat162* gw_b2 = reinterpret_cast<const __nv_bfloat162*>(&gw_u4);
        float d = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 gf = __bfloat1622float2(gw_b2[k]);
            d = fmaf(nf[k * 2 + 0], gf.x, d);
            d = fmaf(nf[k * 2 + 1], gf.y, d);
        }
        d += __shfl_xor_sync(0xffffffffu, d, 16);
        d += __shfl_xor_sync(0xffffffffu, d, 8);
        d += __shfl_xor_sync(0xffffffffu, d, 4);
        d += __shfl_xor_sync(0xffffffffu, d, 2);
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        if (lane == 0) s_gw[cc][warp] = d;
    }
    __syncthreads();
    if (tid < HC) {
        float gsum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 10; ++w) gsum += s_gw[tid][w];
        gate_partials_ptr[pid * HC + tid] = gsum;
    }
    pdl_finish_cta<USE_PDL>();
}

// HC K1 Down NVFP4 V2: 160 CTAs = 40 N-tiles (8 rows) x 4 K-splits (2560 K = 5 x 512)
// 5 warps/CTA -> EACH warp handles EXACTLY ONE K=512 super-tile (ZERO K-loop!)
// Pre-hoists ALL scales + chunk 0/1 weights BEFORE pdl_wait (overlaps K0 completely!)
// Only 4-way split-K atomic (vs Triton's 20-way) + fused SiLU -> t_act[M, 320] bf16!
template <int MTILES, bool M_HALF, bool USE_PDL>
__global__ void __launch_bounds__(160, (MTILES >= 2 ? 2 : 4)) hc_k1_down_nvfp4_v2_kernel(
    const __nv_bfloat16* __restrict__ normed_ptr,  // [M, 10240]
    const uint8_t* __restrict__ wq_ptr,            // [320, 5120]
    const uint8_t* __restrict__ bs_ptr,            // [320, 640]
    const float* __restrict__ gs_ptr,              // [320]
    __nv_bfloat16* __restrict__ t_act_ptr,         // [M, 320] bf16
    float* __restrict__ ws_ptr,
    int* __restrict__ cnt_ptr,
    int M, int K, int lowrank, float inv_hc) {

    constexpr int SPLIT_K = 4;
    constexpr int WARPS_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid_n = blockIdx.x;  // 0..39
    const int pid_k = blockIdx.y;  // 0..3
    const int n_base = pid_n * 8;
    if (n_base >= lowrank) return;

    const int warp = threadIdx.x >> 5;  // 0..4
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;      // 0..7
    const int g = lane & 3;             // 0..3

    const int ks = pid_k * WARPS_K + warp;  // 0..19 (each is K=512 -> 20 * 512 = 10240!)
    const int k_super = ks << 9;
    const int wq_super = ks << 4;

    const int row = n_base + groupID;
    const uint4* wq_row = reinterpret_cast<const uint4*>(wq_ptr + static_cast<int64_t>(row) * (K >> 1));
    const uint2* bs_row = reinterpret_cast<const uint2*>(bs_ptr + static_cast<int64_t>(row) * (K >> 4));

    // Pre-hoist scales + chunks 0..1 BEFORE pdl_wait!
    uint2 sc8 = ld_cs_u2(bs_row + (ks << 2) + g);
    uint4 qw0 = ld_cs_u4(wq_row + wq_super + 0 + g);
    uint4 qw1 = ld_cs_u4(wq_row + wq_super + 4 + g);

    __shared__ union {
        uint2 sX[WARPS_K][8][M_MAX][4];
        float s_red[WARPS_K][M_MAX][8];
    } smem;

    float acc[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) acc[i] = 0.0f;

    pdl_wait_dev(USE_PDL);

    // Issue chunks 2..3 prefetch right away while staging chunk 0!
    uint4 qw2 = ld_cs_u4(wq_row + wq_super + 8 + g);
    uint4 qw3 = ld_cs_u4(wq_row + wq_super + 12 + g);

    uint32_t sc0_bf, sc1_bf;

    // Chunk 0
    stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 0, lane);
    extract_k512_scales(sc8, 0, g, sc0_bf, sc1_bf);
    mma_nvfp4_k128_step<MTILES, M_HALF, M_MAX>(acc, smem.sX[warp], qw0, sc0_bf, sc1_bf, groupID, g);

    // Chunk 1
    stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 128, lane);
    extract_k512_scales(sc8, 1, g, sc0_bf, sc1_bf);
    mma_nvfp4_k128_step<MTILES, M_HALF, M_MAX>(acc, smem.sX[warp], qw1, sc0_bf, sc1_bf, groupID, g);

    // Chunk 2
    stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 256, lane);
    extract_k512_scales(sc8, 2, g, sc0_bf, sc1_bf);
    mma_nvfp4_k128_step<MTILES, M_HALF, M_MAX>(acc, smem.sX[warp], qw2, sc0_bf, sc1_bf, groupID, g);

    // Chunk 3
    stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 384, lane);
    extract_k512_scales(sc8, 3, g, sc0_bf, sc1_bf);
    mma_nvfp4_k128_step<MTILES, M_HALF, M_MAX>(acc, smem.sX[warp], qw3, sc0_bf, sc1_bf, groupID, g);

    // Reduce 5 warps in SMEM
    constexpr int ELEMS = M_MAX * 8;
    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        smem.s_red[warp][mr][g * 2 + 0] = acc[mt * 4 + 0];
        smem.s_red[warp][mr][g * 2 + 1] = acc[mt * 4 + 1];
        if constexpr (!M_HALF) {
            smem.s_red[warp][mr + 8][g * 2 + 0] = acc[mt * 4 + 2];
            smem.s_red[warp][mr + 8][g * 2 + 1] = acc[mt * 4 + 3];
        }
    }
    __syncthreads();

    float* ws_base = ws_ptr + static_cast<int64_t>(pid_n) * (SPLIT_K * ELEMS);
    float* ws_mine = ws_base + static_cast<int64_t>(pid_k) * ELEMS;
    for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
        const int m = idx >> 3;
        const int nl = idx & 7;
        float s = smem.s_red[0][m][nl] + smem.s_red[1][m][nl] + smem.s_red[2][m][nl]
                + smem.s_red[3][m][nl] + smem.s_red[4][m][nl];
        ws_mine[idx] = s;
    }
    __threadfence();
    __syncthreads();

    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        int done = atomicAdd(cnt_ptr + pid_n, 1);
        s_is_last = (done == SPLIT_K - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
            const int m = idx >> 3;
            const int nl = idx & 7;
            float tot = __ldcg(ws_base + 0 * ELEMS + idx)
                      + __ldcg(ws_base + 1 * ELEMS + idx)
                      + __ldcg(ws_base + 2 * ELEMS + idx)
                      + __ldcg(ws_base + 3 * ELEMS + idx);
            float gs = __ldg(gs_ptr + n_base + nl);
            float a = (tot * gs) * inv_hc;
            float act = a / (1.0f + expf(-a));
            t_act_ptr[static_cast<int64_t>(m) * lowrank + (n_base + nl)] = __float2bfloat16_rn(act);
        }
        __syncthreads();
        if (threadIdx.x == 0) cnt_ptr[pid_n] = 0;
    }
    pdl_finish_cta<USE_PDL>();
}

// HC K1 Down FP8 V2: 160 CTAs = 40 N-tiles (8 rows) x 4 K-splits (2560 K = 5 warps x 512 K)
template <int MTILES, bool M_HALF, bool USE_PDL>
__global__ void __launch_bounds__(160, (MTILES >= 2 ? 2 : 4)) hc_k1_down_fp8_v2_kernel(
    const __nv_bfloat16* __restrict__ normed_ptr,
    const uint8_t* __restrict__ w8_ptr,
    const float* __restrict__ s8_ptr,
    __nv_bfloat16* __restrict__ t_act_ptr,
    float* __restrict__ ws_ptr,
    int* __restrict__ cnt_ptr,
    int M, int K, int lowrank, float inv_hc) {

    constexpr int SPLIT_K = 4;
    constexpr int WARPS_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid_n = blockIdx.x;
    const int pid_k = blockIdx.y;
    const int n_base = pid_n * 8;
    if (n_base >= lowrank) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const int k64_begin = (pid_k * WARPS_K + warp) * 8;  // 8 x 64 = 512 K per warp!
    const int row = n_base + groupID;
    const uint4* w_row = reinterpret_cast<const uint4*>(w8_ptr + static_cast<int64_t>(row) * K);

    uint4 w_cur = ld_cs_u4(w_row + k64_begin * 4 + g);
    __shared__ union {
        uint2 sX[WARPS_K][4][M_MAX][4];
        float s_red[WARPS_K][M_MAX][8];
    } smem;

    float acc[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) acc[i] = 0.0f;

    pdl_wait_dev(USE_PDL);

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int k64 = k64_begin + s;
        uint4 w_nxt = (s + 1 < 8) ? ld_cs_u4(w_row + (k64 + 1) * 4 + g) : make_uint4(0u, 0u, 0u, 0u);
        stage_x_k64_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k64 << 6, lane);
        mma_fp8_k64_step<MTILES, M_HALF, M_MAX>(acc, smem.sX[warp], w_cur, groupID, g);
        w_cur = w_nxt;
    }

    constexpr int ELEMS = M_MAX * 8;
    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        smem.s_red[warp][mr][g * 2 + 0] = acc[mt * 4 + 0];
        smem.s_red[warp][mr][g * 2 + 1] = acc[mt * 4 + 1];
        if constexpr (!M_HALF) {
            smem.s_red[warp][mr + 8][g * 2 + 0] = acc[mt * 4 + 2];
            smem.s_red[warp][mr + 8][g * 2 + 1] = acc[mt * 4 + 3];
        }
    }
    __syncthreads();

    float* ws_base = ws_ptr + static_cast<int64_t>(pid_n) * (SPLIT_K * ELEMS);
    float* ws_mine = ws_base + static_cast<int64_t>(pid_k) * ELEMS;
    for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
        const int m = idx >> 3;
        const int nl = idx & 7;
        ws_mine[idx] = smem.s_red[0][m][nl] + smem.s_red[1][m][nl] + smem.s_red[2][m][nl]
                     + smem.s_red[3][m][nl] + smem.s_red[4][m][nl];
    }
    __threadfence();
    __syncthreads();

    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        int done = atomicAdd(cnt_ptr + pid_n, 1);
        s_is_last = (done == SPLIT_K - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
            const int m = idx >> 3;
            const int nl = idx & 7;
            float tot = __ldcg(ws_base + 0 * ELEMS + idx)
                      + __ldcg(ws_base + 1 * ELEMS + idx)
                      + __ldcg(ws_base + 2 * ELEMS + idx)
                      + __ldcg(ws_base + 3 * ELEMS + idx);
            float gs = __ldg(s8_ptr + n_base + nl);
            float a = (tot * gs) * inv_hc;
            float act = a / (1.0f + expf(-a));
            t_act_ptr[static_cast<int64_t>(m) * lowrank + (n_base + nl)] = __float2bfloat16_rn(act);
        }
        __syncthreads();
        if (threadIdx.x == 0) cnt_ptr[pid_n] = 0;
    }
    pdl_finish_cta<USE_PDL>();
}

// HC K2 Up FP8 Perm V2: 160 CTAs (WARPS_PER_CTA=4 -> 16 j-cols/CTA = 64 rows/CTA, 1 WAVE!)
// Register-Direct Permuted-K `mma.m16n8k16`: ZERO W shuffles (was 160 shuffles/warp)!
// Single-shuffle HC=4 reduction (xor 1) + coalesced uint2 store to out_ptr!
template <int MTILES, bool M_HALF, int WARPS_PER_CTA, bool T_RAW_F32, bool USE_PDL>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, (MTILES == 1 && M_HALF && WARPS_PER_CTA == 4 ? 8 : (MTILES >= 2 ? 2 : 4))) hc_k2_up_fp8_perm_v2_kernel(
    const __nv_bfloat16* __restrict__ normed_ptr,   // [M, 10240]
    const uint8_t* __restrict__ w_up_perm_ptr,      // [10240, 320]
    const void* __restrict__ t_in_ptr,              // [M, 320] bf16 (t_act) or fp32 (t_raw)
    const float* __restrict__ s_up_perm_ptr,        // [10240]
    __nv_bfloat16* __restrict__ out_ptr,            // [M, 2560]
    int M, int K, int HS, int lowrank, float inv_hc) {

    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;  // 0..7
    const int g = lane & 3;         // 0..3

    // Each warp owns 4 contiguous j-columns = 16 contiguous rows = 2 N-tiles of 8 rows!
    const int j_base = (blockIdx.x * WARPS_PER_CTA + warp) * 4;
    if (j_base >= HS) return;
    const int jc_base = j_base * 4;

    const uint4* w0_u4 = reinterpret_cast<const uint4*>(
        w_up_perm_ptr + static_cast<int64_t>(jc_base + groupID) * lowrank);
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(
        w_up_perm_ptr + static_cast<int64_t>(jc_base + 8 + groupID) * lowrank);

    // Pre-hoist k64=0 weights + scales BEFORE pdl_wait (SM120 optimal 4.608us live;
    // multi-tile pre-hoist regressed +35us/step live due to L1/TEX contention with hc_k1_down).
    uint4 w0_cur = ld_cs_u4(w0_u4 + 0 + g);
    uint4 w1_cur = ld_cs_u4(w1_u4 + 0 + g);

    // Note: in D[m, n_local], lane (groupID, g) holds n_local = 2*g and 2*g+1!
    const float s0_a = __ldg(s_up_perm_ptr + jc_base + 2 * g + 0);
    const float s0_b = __ldg(s_up_perm_ptr + jc_base + 2 * g + 1);
    const float s1_a = __ldg(s_up_perm_ptr + jc_base + 8 + 2 * g + 0);
    const float s1_b = __ldg(s_up_perm_ptr + jc_base + 8 + 2 * g + 1);

    // Stage ALL of t_act[M, 320] ONCE per CTA as sT[5][4][M_MAX][4] (5*2KB = 10 KB for M<=16!)
    __shared__ uint2 sT[5][4][M_MAX][4];

    float acc0[MTILES * 4];
    float acc1[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    pdl_wait_dev(USE_PDL);

    {
        // 320 bf16 = 40 uint4 per row; c in 0..39: k64 = c >> 3 (0..4), rem = c & 7 (0..7)
        const int tot_u4 = M_MAX * 40;
        for (int idx = threadIdx.x; idx < tot_u4; idx += WARPS_PER_CTA * 32) {
            const int m = idx / 40;
            const int c = idx - m * 40;
            const int k64 = c >> 3;
            const int rem = c & 7;
            const int g_x = rem >> 1;
            const int s_pair = (rem & 1) << 1;
            uint4 tv = make_uint4(0u, 0u, 0u, 0u);
            if (m < M) {
                if constexpr (T_RAW_F32) {
                    const float4* row_f4 = reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(t_in_ptr) + static_cast<int64_t>(m) * lowrank);
                    float4 f0 = __ldg(row_f4 + c * 2 + 0);
                    float4 f1 = __ldg(row_f4 + c * 2 + 1);
                    auto silu_sc = [&](float v) -> float {
                        float a = v * inv_hc;
                        return a / (1.0f + __expf(-a));
                    };
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(silu_sc(f0.x), silu_sc(f0.y));
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(silu_sc(f0.z), silu_sc(f0.w));
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(silu_sc(f1.x), silu_sc(f1.y));
                    __nv_bfloat162 b3 = __floats2bfloat162_rn(silu_sc(f1.z), silu_sc(f1.w));
                    tv = make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                                    *reinterpret_cast<const uint32_t*>(&b1),
                                    *reinterpret_cast<const uint32_t*>(&b2),
                                    *reinterpret_cast<const uint32_t*>(&b3));
                } else {
                    tv = __ldg(reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __nv_bfloat16*>(t_in_ptr) + static_cast<int64_t>(m) * lowrank) + c);
                }
            }
            sT[k64][s_pair][m][g_x]     = make_uint2(tv.x, tv.y);
            sT[k64][s_pair + 1][m][g_x] = make_uint2(tv.z, tv.w);
        }
        __syncthreads();
    }

    uint2 pre_nv0 = make_uint2(0u, 0u);
    uint2 pre_nv1 = make_uint2(0u, 0u);

    #pragma unroll
    for (int k64 = 0; k64 < 5; ++k64) {
        uint4 w0_nxt = (k64 + 1 < 5) ? ld_cs_u4(w0_u4 + (k64 + 1) * 4 + g) : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_nxt = (k64 + 1 < 5) ? ld_cs_u4(w1_u4 + (k64 + 1) * 4 + g) : make_uint4(0u, 0u, 0u, 0u);
        // Overlap normed_ptr LDG.E.64 L2 latency underneath the final k64=4 HMMA block!
        // Note: HS is guaranteed multiple of 4*WARPS_PER_CTA (8 or 16) and K = 4*HS -> 8B aligned!
        if (k64 == 4) {
            if constexpr (MTILES == 1) {
                const int m0 = groupID;
                if (m0 < M) {
                    pre_nv0 = __ldg(reinterpret_cast<const uint2*>(
                        normed_ptr + static_cast<int64_t>(m0) * K + static_cast<int64_t>(g) * HS + j_base));
                }
                if constexpr (!M_HALF) {
                    const int m1 = groupID + 8;
                    if (m1 < M) {
                        pre_nv1 = __ldg(reinterpret_cast<const uint2*>(
                            normed_ptr + static_cast<int64_t>(m1) * K + static_cast<int64_t>(g) * HS + j_base));
                    }
                }
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t w0_32 = (s == 0) ? w0_cur.x : ((s == 1) ? w0_cur.y : ((s == 2) ? w0_cur.z : w0_cur.w));
            uint32_t w1_32 = (s == 0) ? w1_cur.x : ((s == 1) ? w1_cur.y : ((s == 2) ? w1_cur.z : w1_cur.w));
            uint32_t b0_0 = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(w0_32 & 0xFFFFu));
            uint32_t b0_1 = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(w0_32 >> 16));
            uint32_t b1_0 = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(w1_32 & 0xFFFFu));
            uint32_t b1_1 = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(w1_32 >> 16));
            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                const int mr = mt * 16 + groupID;
                uint2 lo = sT[k64][s][mr][g];
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_HALF) {
                    uint2 hi = sT[k64][s][mr + 8][g];
                    a1 = hi.x; a3 = hi.y;
                }
                mma_m16n8k16_bf16_f32(
                    acc0[mt * 4 + 0], acc0[mt * 4 + 1], acc0[mt * 4 + 2], acc0[mt * 4 + 3],
                    lo.x, a1, lo.y, a3, b0_0, b0_1);
                mma_m16n8k16_bf16_f32(
                    acc1[mt * 4 + 0], acc1[mt * 4 + 1], acc1[mt * 4 + 2], acc1[mt * 4 + 3],
                    lo.x, a1, lo.y, a3, b1_0, b1_1);
            }
        }
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
    }

    // Epilogue:
    //   Tile 0 (n_local = 0..7): g=0 -> (j0, c=0,1); g=1 -> (j0, c=2,3); g=2 -> (j1, c=0,1); g=3 -> (j1, c=2,3)
    //   Tile 1 (n_local = 8..15): same for j2, j3!
    //   1 single __shfl_xor_sync(mask=1) finishes HC=4 sum; 1 __shfl_xor_sync(mask=2) packs 4 bf16 -> uint2 STG.64!
    const int j_lo = j_base + (g >> 1);      // j0 (g=0,1) or j1 (g=2,3)
    const int j_hi = j_base + 2 + (g >> 1);  // j2 (g=0,1) or j3 (g=2,3)
    const int c_a = (g & 1) * 2;             // 0 or 2
    const int c_b = c_a + 1;                 // 1 or 3

    auto finish_row = [&](int m, float d0_a, float d0_b, float d1_a, float d1_b, bool use_pre, uint2 pre_nv) {
        const bool valid_m = (m < M);
        uint2 nv = use_pre ? pre_nv
            : (valid_m ? __ldg(reinterpret_cast<const uint2*>(
                             normed_ptr + static_cast<int64_t>(m) * K + static_cast<int64_t>(g) * HS + j_base))
                       : make_uint2(0u, 0u));
        uint32_t x_a = __shfl_sync(0xffffffffu, nv.x, c_a, 4);
        uint32_t x_b = __shfl_sync(0xffffffffu, nv.x, c_b, 4);
        uint32_t y_a = __shfl_sync(0xffffffffu, nv.y, c_a, 4);
        uint32_t y_b = __shfl_sync(0xffffffffu, nv.y, c_b, 4);
        const uint32_t sel = (g < 2) ? 0x5410u : 0x7632u;
        uint32_t p0_u32 = __byte_perm(x_a, x_b, sel);
        uint32_t p1_u32 = __byte_perm(y_a, y_b, sel);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0_u32));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p1_u32));
        const float xa0 = f0.x, xb0 = f0.y, xa1 = f1.x, xb1 = f1.y;

        float ga0 = 1.0f / (1.0f + __expf(-(d0_a * s0_a)));
        float gb0 = 1.0f / (1.0f + __expf(-(d0_b * s0_b)));
        float ga1 = 1.0f / (1.0f + __expf(-(d1_a * s1_a)));
        float gb1 = 1.0f / (1.0f + __expf(-(d1_b * s1_b)));

        float p0 = ga0 * xa0 + gb0 * xb0;
        float p1 = ga1 * xa1 + gb1 * xb1;
        p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
        p1 += __shfl_xor_sync(0xffffffffu, p1, 1);

        // Now g=0 has (j0, j2), g=2 has (j1, j3) -> pack 4 bf16 into uint2 on g=0!
        float p0_peer = __shfl_xor_sync(0xffffffffu, p0, 2);
        float p1_peer = __shfl_xor_sync(0xffffffffu, p1, 2);
        if (valid_m && g == 0) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(p0 * inv_hc, p0_peer * inv_hc);
            __nv_bfloat162 hi2 = __floats2bfloat162_rn(p1 * inv_hc, p1_peer * inv_hc);
            uint2 pack = make_uint2(*reinterpret_cast<const uint32_t*>(&lo2),
                                    *reinterpret_cast<const uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out_ptr + static_cast<int64_t>(m) * HS + j_base) = pack;
        }
    };

    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        finish_row(mr, acc0[mt * 4 + 0], acc0[mt * 4 + 1], acc1[mt * 4 + 0], acc1[mt * 4 + 1],
                   (MTILES == 1), pre_nv0);
        if constexpr (!M_HALF) {
            finish_row(mr + 8, acc0[mt * 4 + 2], acc0[mt * 4 + 3], acc1[mt * 4 + 2], acc1[mt * 4 + 3],
                       (MTILES == 1), pre_nv1);
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// ============================================================================
// 3. FUSED MoE ROUTER V2 (512x2560 BF16 TC) + SOFTMAX TOP-10 + VT MASK_TAIL
// ============================================================================
//
// Grid = (32, 5, 1) = 160 CTAs (EXACT 1 WAVE on 188 SMs!)
// Block = 128 threads = 2 N-warps (8 experts each = 16/CTA) x 2 K-warps (256 K each = 512/CTA)
// Register-Direct Permuted-K mma.m16n8k16: FLAT across M=1..16 (~2.5-2.8 us vs 6.6-8.9 us!)

__device__ __forceinline__ int32_t bf16_to_router_key(float val, int lane_id) {
    int32_t bits = __float_as_int(val);
    int32_t h = bits >> 16;
    int32_t s = h ^ ((h >> 15) & 0x7FFF);
    int32_t v = (val == val) ? (s * 2) : -58005;
    return (v << 9) | (511 - lane_id);
}

__device__ __forceinline__ float router_key_to_val(int32_t kmax) {
    int32_t wv = kmax >> 9;
    int32_t ws = wv >> 1;
    int32_t wh = ws ^ ((ws >> 15) & 0x7FFF);
    float wb = __int_as_float(wh << 16);
    return ((wv & 1) != 0) ? -1e30f : wb;
}

template <int MTILES, bool M_HALF, bool USE_PDL>
__global__ void __launch_bounds__(128, (MTILES >= 2 ? 2 : 6)) fused_router_512x2560_tc_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,        // [M, 2560]
    const __nv_bfloat16* __restrict__ w_ptr,        // [512, 2560]
    float* __restrict__ partial_ws_ptr,             // [32 * 5 * M_MAX * 16] float
    __nv_bfloat16* __restrict__ logits_ws_ptr,      // [M, 512] bf16
    int* __restrict__ cnt_ptr,                      // [33] zero-initialized (0..31 per-N, 32 global)
    const int* __restrict__ vt_lens_ptr,            // nullptr or [vt_bs]
    int vt_bs,
    float* __restrict__ out_weights_ptr,            // [M, 10]
    int* __restrict__ out_ids_ptr,                  // [M, 10]
    int M) {

    constexpr int E = 512;
    constexpr int K = 2560;
    constexpr int TOPK = 10;
    constexpr int SPLIT_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid_n = blockIdx.x;  // 0..31 (16 experts/CTA)
    const int pid_k = blockIdx.y;  // 0..4  (512 K/CTA)
    const int tid_all = threadIdx.x;
    const int warp = tid_all >> 5;  // 0..3
    const int lane = tid_all & 31;
    const int groupID = lane >> 2;  // 0..7
    const int g = lane & 3;         // 0..3

    const int n_warp = warp & 1;    // 0 or 1 (8 experts each)
    const int k_warp = warp >> 1;   // 0 or 1 (256 K each)

    const int e_row = pid_n * 16 + n_warp * 8 + groupID;
    const int k32_base = pid_k * 16 + k_warp * 8;  // 8 tiles of K=32 = 256 K
    const uint4* w_row = reinterpret_cast<const uint4*>(w_ptr + static_cast<int64_t>(e_row) * K);

    // Pre-hoist first K=32 weights BEFORE pdl_wait!
    uint4 w_cur = ld_cs_u4(w_row + k32_base * 4 + g);

    // Stage ALL 512 K elements of X for this CTA ONCE!
    // Aliased with s_red via union: M<=8 8 KB, M<=16 16 KB, M<=32 32 KB!
    __shared__ union {
        uint2 sX[32][M_MAX][4];
        float s_red[2][M_MAX][16];
    } smem;

    float acc[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) acc[i] = 0.0f;

    pdl_wait_dev(USE_PDL);

    {
        const int x_u4_k0 = pid_k * 64;  // 512 bf16 = 64 uint4
        const int tot_u4 = M_MAX * 64;
        for (int idx = tid_all; idx < tot_u4; idx += 128) {
            const int m = idx >> 6;
            const int c = idx & 63;
            const int kc = c >> 2;  // 0..15 (K=32 chunk)
            const int gx = c & 3;
            uint4 xv = (m < M)
                ? __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K) + x_u4_k0 + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smem.sX[kc * 2 + 0][m][gx] = make_uint2(xv.x, xv.y);
            smem.sX[kc * 2 + 1][m][gx] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        uint4 w_nxt = (kc + 1 < 8)
            ? ld_cs_u4(w_row + (k32_base + kc + 1) * 4 + g)
            : make_uint4(0u, 0u, 0u, 0u);
        const int s0 = (k_warp * 8 + kc) * 2;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo0 = smem.sX[s0][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi0 = smem.sX[s0][mr + 8][g];
                a1 = hi0.x; a3 = hi0.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo0.x, a1, lo0.y, a3, w_cur.x, w_cur.y);

            uint2 lo1 = smem.sX[s0 + 1][mr][g];
            if constexpr (!M_HALF) {
                uint2 hi1 = smem.sX[s0 + 1][mr + 8][g];
                a1 = hi1.x; a3 = hi1.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo1.x, a1, lo1.y, a3, w_cur.z, w_cur.w);
        }
        w_cur = w_nxt;
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        const int nl = n_warp * 8 + g * 2;
        smem.s_red[k_warp][mr][nl + 0] = acc[mt * 4 + 0];
        smem.s_red[k_warp][mr][nl + 1] = acc[mt * 4 + 1];
        if constexpr (!M_HALF) {
            smem.s_red[k_warp][mr + 8][nl + 0] = acc[mt * 4 + 2];
            smem.s_red[k_warp][mr + 8][nl + 1] = acc[mt * 4 + 3];
        }
    }
    __syncthreads();

    constexpr int ELEMS = M_MAX * 16;
    float* ws_base = partial_ws_ptr + static_cast<int64_t>(pid_n) * (SPLIT_K * ELEMS);
    float* ws_mine = ws_base + static_cast<int64_t>(pid_k) * ELEMS;
    for (int idx = tid_all; idx < M * 16; idx += 128) {
        const int m = idx >> 4;
        const int nl = idx & 15;
        ws_mine[idx] = smem.s_red[0][m][nl] + smem.s_red[1][m][nl];
    }
    __threadfence();
    __syncthreads();

    __shared__ int s_stage;
    if (tid_all == 0) {
        int done = atomicAdd(cnt_ptr + pid_n, 1);
        s_stage = (done == SPLIT_K - 1) ? 1 : 0;
    }
    __syncthreads();

    if (!s_stage) return;

    // 5th CTA for this pid_n: sum 5 splits -> store [M, 16] bf16 to logits_ws_ptr
    for (int idx = tid_all; idx < M * 16; idx += 128) {
        const int m = idx >> 4;
        const int nl = idx & 15;
        float tot = __ldcg(ws_base + 0 * ELEMS + idx)
                  + __ldcg(ws_base + 1 * ELEMS + idx)
                  + __ldcg(ws_base + 2 * ELEMS + idx)
                  + __ldcg(ws_base + 3 * ELEMS + idx)
                  + __ldcg(ws_base + 4 * ELEMS + idx);
        logits_ws_ptr[static_cast<int64_t>(m) * E + pid_n * 16 + nl] = __float2bfloat16_rn(tot);
    }
    __threadfence();
    __syncthreads();
    if (tid_all == 0) {
        cnt_ptr[pid_n] = 0;
        int gdone = atomicAdd(cnt_ptr + 32, 1);
        s_stage = (gdone == 31) ? 1 : 0;
    }
    __syncthreads();

    if (!s_stage) return;

    // Final CTA (1 of 32): 4 warps run exact 32-bit-key Softmax Top-10 + VT MaskTail!
    const int rows_per_req = (vt_bs > 0) ? (M / vt_bs) : M;
    for (int m = warp; m < M; m += 4) {
        bool masked_row = false;
        if (vt_lens_ptr != nullptr) {
            int req = (vt_bs > 1) ? (m / rows_per_req) : 0;
            int local_r = (vt_bs > 1) ? (m % rows_per_req) : m;
            int len = __ldcg(vt_lens_ptr + req);
            masked_row = (local_r > len);
        }
        if (masked_row) {
            if (lane < TOPK) {
                out_ids_ptr[m * TOPK + lane] = -1;
                out_weights_ptr[m * TOPK + lane] = 0.0f;
            }
            continue;
        }

        const uint4* row_u4 = reinterpret_cast<const uint4*>(
            logits_ws_ptr + static_cast<int64_t>(m) * E);
        uint4 v0 = __ldcg(row_u4 + lane * 2 + 0);
        uint4 v1 = __ldcg(row_u4 + lane * 2 + 1);
        const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

        float lv[16];
        float lmax = -1e38f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b2_0[i]);
            float2 f1 = __bfloat1622float2(b2_1[i]);
            lv[i * 2 + 0] = f0.x; lv[i * 2 + 1] = f0.y;
            lv[8 + i * 2 + 0] = f1.x; lv[8 + i * 2 + 1] = f1.y;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) lmax = fmaxf(lmax, lv[i]);
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 16));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 8));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 4));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));

        float lsum = 0.0f;
        int32_t keys[16];
        const int e_base = lane * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            lsum += expf(lv[i] - lmax);
            keys[i] = bf16_to_router_key(lv[i], e_base + i);
        }
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
        lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);

        float sel_w[TOPK];
        int sel_i[TOPK];
        float routed_sum = 0.0f;
        const int32_t gone = -2147483648;
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            int32_t tmax = keys[0];
            #pragma unroll
            for (int i = 1; i < 16; ++i) tmax = (keys[i] > tmax) ? keys[i] : tmax;
            int32_t wmax = tmax;
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm("redux.sync.max.s32 %0, %1, 0xffffffff;\n" : "=r"(wmax) : "r"(tmax));
            #else
            wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, 16));
            wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, 8));
            wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, 4));
            wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, 2));
            wmax = max(wmax, __shfl_xor_sync(0xffffffffu, wmax, 1));
            #endif
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (keys[i] == wmax) keys[i] = gone;
            }
            int win_e = 511 - (wmax & 511);
            float wb = router_key_to_val(wmax);
            float act = expf(wb - lmax) / lsum;
            sel_i[k] = win_e;
            sel_w[k] = act;
            routed_sum += act;
        }
        float inv_r = (routed_sum > 0.0f) ? (1.0f / routed_sum) : 1.0f;
        if (lane < TOPK) {
            out_ids_ptr[m * TOPK + lane] = sel_i[lane];
            out_weights_ptr[m * TOPK + lane] = sel_w[lane] * inv_r;
        }
    }

    __syncthreads();
    if (tid_all == 0) cnt_ptr[32] = 0;
    pdl_finish_cta<USE_PDL>();
}

// ============================================================================
// 4. SM120 FUSED SHARED EXPERT V2 (gate_up + exact BF16 SiLU + sgate & down_proj)
// ============================================================================

// Shared Expert Fused gate_up (FP8 [2560, 2560]) + exact BF16-rounded SiLU*mul -> mid[M, 1280]
// + piggybacked sgate ([1, 2560] BF16 -> sigmoid fp32 [M]) on CTA 160!
// Grid = (161, 1, 1) -> EXACT 1 WAVE on 188 SMs! WARPS_K = 5 (each warp = 512 K = 8 x K64)
template <int MTILES, bool M_HALF, bool PER_CHANNEL, bool USE_PDL>
__global__ void __launch_bounds__(160, (MTILES >= 2 ? 2 : 4)) shared_gate_up_silu_sgate_v2_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,       // [M, 2560]
    const uint8_t* __restrict__ w8_ptr,            // [2560, 2560]
    const float* __restrict__ s8_ptr,              // [2560] or [1]
    const __nv_bfloat16* __restrict__ sgate_w_ptr, // [2560] bf16 or nullptr
    __nv_bfloat16* __restrict__ mid_out_ptr,       // [M, 1280] bf16
    float* __restrict__ sgate_out_ptr,             // [M] fp32 or nullptr
    int M, int I, int K) {

    constexpr int WARPS_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid = blockIdx.x;
    const int num_n_ctas = I >> 3;  // 160
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Piggyback CTA for shared_expert_gate (1 x 2560 bf16 -> sigmoid fp32)
    if (pid == num_n_ctas) {
        if (sgate_w_ptr == nullptr || sgate_out_ptr == nullptr) return;
        const int tid_all = threadIdx.x;  // 0..159 -> 2 uint4/thread = 2560 bf16!
        const uint4* sw_u4 = reinterpret_cast<const uint4*>(sgate_w_ptr);
        uint4 w0 = __ldg(sw_u4 + tid_all);
        uint4 w1 = __ldg(sw_u4 + tid_all + 160);
        pdl_wait_dev(USE_PDL);
        __shared__ float s_sg[M_MAX][WARPS_K];
        for (int m = 0; m < M; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K);
            float d = dot8_bf16x2_f32(w0.x, w0.y, w0.z, w0.w, __ldg(xm + tid_all))
                    + dot8_bf16x2_f32(w1.x, w1.y, w1.z, w1.w, __ldg(xm + tid_all + 160));
            d += __shfl_xor_sync(0xffffffffu, d, 16);
            d += __shfl_xor_sync(0xffffffffu, d, 8);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (lane == 0) s_sg[m][warp] = d;
        }
        __syncthreads();
        if (tid_all < M) {
            float tot = s_sg[tid_all][0] + s_sg[tid_all][1] + s_sg[tid_all][2]
                      + s_sg[tid_all][3] + s_sg[tid_all][4];
            sgate_out_ptr[tid_all] = 1.0f / (1.0f + expf(-tot));
        }
        // Note: do NOT call pdl_trigger_dev() from early-exiting piggyback CTA 160;
        // CTAs 0..159 trigger PDL at Phase 2 end after resident_grid_barrier(160).
        return;
    }

    const int n_base = pid * 8;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const uint4* w_gt_u4 = reinterpret_cast<const uint4*>(
        w8_ptr + static_cast<int64_t>(n_base + groupID) * K);
    const uint4* w_up_u4 = reinterpret_cast<const uint4*>(
        w8_ptr + static_cast<int64_t>(I + n_base + groupID) * K);

    const int k64_total = K >> 6;  // 40
    const int k64_begin = warp * (k64_total / WARPS_K);
    const int k64_end = k64_begin + (k64_total / WARPS_K);

    uint4 wg_cur = ld_cs_u4(w_gt_u4 + k64_begin * 4 + g);
    uint4 wu_cur = ld_cs_u4(w_up_u4 + k64_begin * 4 + g);

    __shared__ union {
        uint2 sX[WARPS_K][4][M_MAX][4];
        struct {
            float g[WARPS_K][M_MAX][8];
            float u[WARPS_K][M_MAX][8];
        } r;
    } smem;

    float acc_g[MTILES * 4];
    float acc_u[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    pdl_wait_dev(USE_PDL);

    #pragma unroll 1
    for (int k64 = k64_begin; k64 < k64_end; ++k64) {
        uint4 wg_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 wu_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (k64 + 1 < k64_end) {
            wg_nxt = ld_cs_u4(w_gt_u4 + (k64 + 1) * 4 + g);
            wu_nxt = ld_cs_u4(w_up_u4 + (k64 + 1) * 4 + g);
        }
        stage_x_k64_warp<M_MAX>(smem.sX[warp], x_ptr, M, K, k64 << 6, lane);
        // Reuse smem.sX[warp] across BOTH gate and up in registers!
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t wg32 = (s == 0) ? wg_cur.x : ((s == 1) ? wg_cur.y : ((s == 2) ? wg_cur.z : wg_cur.w));
            uint32_t wu32 = (s == 0) ? wu_cur.x : ((s == 1) ? wu_cur.y : ((s == 2) ? wu_cur.z : wu_cur.w));
            uint32_t bg0 = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(wg32 & 0xFFFFu));
            uint32_t bg1 = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(wg32 >> 16));
            uint32_t bu0 = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(wu32 & 0xFFFFu));
            uint32_t bu1 = e4m3x2_to_bf16x2_u32(static_cast<uint16_t>(wu32 >> 16));
            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {
                const int mr = mt * 16 + groupID;
                uint2 lo = smem.sX[warp][s][mr][g];
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!M_HALF) {
                    uint2 hi = smem.sX[warp][s][mr + 8][g];
                    a1 = hi.x; a3 = hi.y;
                }
                mma_m16n8k16_bf16_f32(
                    acc_g[mt * 4 + 0], acc_g[mt * 4 + 1], acc_g[mt * 4 + 2], acc_g[mt * 4 + 3],
                    lo.x, a1, lo.y, a3, bg0, bg1);
                mma_m16n8k16_bf16_f32(
                    acc_u[mt * 4 + 0], acc_u[mt * 4 + 1], acc_u[mt * 4 + 2], acc_u[mt * 4 + 3],
                    lo.x, a1, lo.y, a3, bu0, bu1);
            }
        }
        wg_cur = wg_nxt;
        wu_cur = wu_nxt;
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        smem.r.g[warp][mr][g * 2 + 0] = acc_g[mt * 4 + 0];
        smem.r.g[warp][mr][g * 2 + 1] = acc_g[mt * 4 + 1];
        smem.r.u[warp][mr][g * 2 + 0] = acc_u[mt * 4 + 0];
        smem.r.u[warp][mr][g * 2 + 1] = acc_u[mt * 4 + 1];
        if constexpr (!M_HALF) {
            smem.r.g[warp][mr + 8][g * 2 + 0] = acc_g[mt * 4 + 2];
            smem.r.g[warp][mr + 8][g * 2 + 1] = acc_g[mt * 4 + 3];
            smem.r.u[warp][mr + 8][g * 2 + 0] = acc_u[mt * 4 + 2];
            smem.r.u[warp][mr + 8][g * 2 + 1] = acc_u[mt * 4 + 3];
        }
    }
    __syncthreads();

    const float s_scalar = PER_CHANNEL ? 1.0f : __ldg(s8_ptr);
    for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
        const int m = idx >> 3;
        const int nl = idx & 7;
        float gv = smem.r.g[0][m][nl] + smem.r.g[1][m][nl] + smem.r.g[2][m][nl] + smem.r.g[3][m][nl] + smem.r.g[4][m][nl];
        float uv = smem.r.u[0][m][nl] + smem.r.u[1][m][nl] + smem.r.u[2][m][nl] + smem.r.u[3][m][nl] + smem.r.u[4][m][nl];
        float sg = PER_CHANNEL ? __ldg(s8_ptr + n_base + nl) : s_scalar;
        float su = PER_CHANNEL ? __ldg(s8_ptr + I + n_base + nl) : s_scalar;
        // Exact BF16 rounding before SiLU*mul to match unfused gate_up -> SiluAndMul bit-for-bit!
        float g_bf = __bfloat162float(__float2bfloat16_rn(gv * sg));
        float u_bf = __bfloat162float(__float2bfloat16_rn(uv * su));
        float mid = (g_bf / (1.0f + expf(-g_bf))) * u_bf;
        mid_out_ptr[static_cast<int64_t>(m) * I + (n_base + nl)] = __float2bfloat16_rn(mid);
    }
    pdl_finish_cta<USE_PDL>();
}

// Fast Zero-Atomic FP8 GEMV V2 (for Shared Expert down_proj [2560, 1280]: 160 CTAs = 1 WAVE!)
// N_TILES=2 (16 rows/CTA), WARPS_K=4 (each warp = 320 K = 5 x K64), ZERO global split-K!
template <int N_TILES, int WARPS_K, int MTILES, bool M_HALF, bool PER_CHANNEL, bool USE_PDL>
__global__ void __launch_bounds__(WARPS_K * 32, (MTILES >= 2 ? 2 : 4)) fp8_gemv_v2_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ w8_ptr,
    const float* __restrict__ s8_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    __nv_bfloat16* __restrict__ y2_ptr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_ym, int64_t stride_y2m, int split_n) {

    constexpr int BLOCK_N = N_TILES * 8;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid_n = blockIdx.x;
    const int n_base = pid_n * BLOCK_N;
    if (n_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const int k64_total = K >> 6;
    const uint4* w_u4[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int r = n_base + nt * 8 + groupID;
        if (r >= N) r = N - 1;
        w_u4[nt] = reinterpret_cast<const uint4*>(w8_ptr + static_cast<int64_t>(r) * K);
    }

    uint4 w_cur[N_TILES];
    if (warp < k64_total) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            w_cur[nt] = ld_cs_u4(w_u4[nt] + warp * 4 + g);
        }
    }

    __shared__ union {
        uint2 sX[WARPS_K][4][M_MAX][4];
        float s_red[WARPS_K][M_MAX][BLOCK_N];
    } smem;

    float acc[N_TILES][MTILES * 4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        #pragma unroll
        for (int i = 0; i < MTILES * 4; ++i) acc[nt][i] = 0.0f;
    }

    pdl_wait_dev(USE_PDL);

    #pragma unroll 1
    for (int k64 = warp; k64 < k64_total; k64 += WARPS_K) {
        uint4 w_nxt[N_TILES];
        if (k64 + WARPS_K < k64_total) {
            const int k64_n = k64 + WARPS_K;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                w_nxt[nt] = ld_cs_u4(w_u4[nt] + k64_n * 4 + g);
            }
        }
        stage_x_k64_warp<M_MAX>(smem.sX[warp], x_ptr, M, stride_xm, k64 << 6, lane);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            mma_fp8_k64_step<MTILES, M_HALF, M_MAX>(acc[nt], smem.sX[warp], w_cur[nt], groupID, g);
        }
        if (k64 + WARPS_K < k64_total) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) w_cur[nt] = w_nxt[nt];
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int n0 = nt * 8 + g * 2;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            smem.s_red[warp][mr][n0 + 0] = acc[nt][mt * 4 + 0];
            smem.s_red[warp][mr][n0 + 1] = acc[nt][mt * 4 + 1];
            if constexpr (!M_HALF) {
                smem.s_red[warp][mr + 8][n0 + 0] = acc[nt][mt * 4 + 2];
                smem.s_red[warp][mr + 8][n0 + 1] = acc[nt][mt * 4 + 3];
            }
        }
    }
    __syncthreads();

    const float s_scalar = PER_CHANNEL ? 1.0f : __ldg(s8_ptr);
    const int tot = M * BLOCK_N;
    for (int idx = threadIdx.x; idx < tot; idx += WARPS_K * 32) {
        const int m = idx / BLOCK_N;
        const int nl = idx - m * BLOCK_N;
        const int n = n_base + nl;
        if (n < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_K; ++w) sum += smem.s_red[w][m][nl];
            const float sc = PER_CHANNEL ? __ldg(s8_ptr + n) : s_scalar;
            store_y_bf16(y_ptr, y2_ptr, m, n, split_n, stride_ym, stride_y2m,
                         __float2bfloat16_rn(sum * sc));
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// Fast Zero-Atomic BF16 GEMV V2 (for GDN in_proj_ba [96, 2560]: 12 CTAs x 5 K-warps -> ~1.5 us!)
template <int MTILES, bool M_HALF, bool USE_PDL>
__global__ void __launch_bounds__(160, (MTILES >= 2 ? 2 : 4)) bf16_gemv_ba_v2_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    __nv_bfloat16* __restrict__ y2_ptr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_ym, int64_t stride_y2m, int split_n) {

    constexpr int WARPS_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid_n = blockIdx.x;  // 0..11 (8 rows/CTA -> 96 rows)
    const int n_base = pid_n * 8;
    if (n_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const int row = min(n_base + groupID, N - 1);
    const uint4* w_row = reinterpret_cast<const uint4*>(w_ptr + static_cast<int64_t>(row) * K);
    const int k32_begin = warp * 16;  // 16 * 32 = 512 K per warp!

    uint4 w_cur = ld_cs_u4(w_row + k32_begin * 4 + g);
    __shared__ uint2 sX[WARPS_K][2][M_MAX][4];

    float acc[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) acc[i] = 0.0f;

    pdl_wait_dev(USE_PDL);

    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int k32 = k32_begin + s;
        uint4 w_nxt = (s + 1 < 16) ? ld_cs_u4(w_row + (k32 + 1) * 4 + g) : make_uint4(0u, 0u, 0u, 0u);
        // Stage K=32 (4 uint4 per row)
        const int k_u4 = k32 << 2;
        const int tot = M_MAX * 4;
        #pragma unroll
        for (int idx = lane; idx < tot; idx += 32) {
            const int m = idx >> 2;
            const int gx = idx & 3;
            uint4 xv = (m < M)
                ? __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * stride_xm) + k_u4 + gx)
                : make_uint4(0u, 0u, 0u, 0u);
            sX[warp][0][m][gx] = make_uint2(xv.x, xv.y);
            sX[warp][1][m][gx] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();

        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo0 = sX[warp][0][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi0 = sX[warp][0][mr + 8][g];
                a1 = hi0.x; a3 = hi0.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo0.x, a1, lo0.y, a3, w_cur.x, w_cur.y);
            uint2 lo1 = sX[warp][1][mr][g];
            if constexpr (!M_HALF) {
                uint2 hi1 = sX[warp][1][mr + 8][g];
                a1 = hi1.x; a3 = hi1.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo1.x, a1, lo1.y, a3, w_cur.z, w_cur.w);
        }
        w_cur = w_nxt;
    }

    __shared__ float s_red[WARPS_K][M_MAX][8];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        s_red[warp][mr][g * 2 + 0] = acc[mt * 4 + 0];
        s_red[warp][mr][g * 2 + 1] = acc[mt * 4 + 1];
        if constexpr (!M_HALF) {
            s_red[warp][mr + 8][g * 2 + 0] = acc[mt * 4 + 2];
            s_red[warp][mr + 8][g * 2 + 1] = acc[mt * 4 + 3];
        }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
        const int m = idx >> 3;
        const int nl = idx & 7;
        const int n = n_base + nl;
        if (n < N) {
            float sum = s_red[0][m][nl] + s_red[1][m][nl] + s_red[2][m][nl]
                      + s_red[3][m][nl] + s_red[4][m][nl];
            store_y_bf16(y_ptr, y2_ptr, m, n, split_n, stride_ym, stride_y2m,
                         __float2bfloat16_rn(sum));
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// ============================================================================
// 5. ROUTER V3: 2-KERNEL PDL (160-CTA GEMV + M-CTA PARALLEL SOFTMAX+VT)
//    & 1-KERNEL 1-ATOMIC (SELF-ZEROING LOGITS_F32)
// ============================================================================

template <int MTILES, bool M_HALF, bool USE_PDL>
__global__ void __launch_bounds__(128, (MTILES >= 2 ? 2 : 6)) router_gemv_512x2560_tc_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr,
    float* __restrict__ partial_ws_ptr,
    __nv_bfloat16* __restrict__ logits_ws_ptr,
    int* __restrict__ cnt_ptr,
    int M) {

    constexpr int E = 512;
    constexpr int K = 2560;
    constexpr int SPLIT_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid_n = blockIdx.x;  // 0..31
    const int pid_k = blockIdx.y;  // 0..4
    const int tid_all = threadIdx.x;
    const int warp = tid_all >> 5;
    const int lane = tid_all & 31;
    const int groupID = lane >> 2;
    const int g = lane & 3;
    const int n_warp = warp & 1;
    const int k_warp = warp >> 1;

    const int e_row = pid_n * 16 + n_warp * 8 + groupID;
    const int k32_base = pid_k * 16 + k_warp * 8;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_ptr + static_cast<int64_t>(e_row) * K);
    uint4 w_cur = ld_cs_u4(w_row + k32_base * 4 + g);

    __shared__ union {
        uint2 sX[32][M_MAX][4];
        float s_red[2][M_MAX][16];
    } smem;

    float acc[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) acc[i] = 0.0f;

    pdl_wait_dev(USE_PDL);

    {
        const int x_u4_k0 = pid_k * 64;
        const int tot_u4 = M_MAX * 64;
        for (int idx = tid_all; idx < tot_u4; idx += 128) {
            const int m = idx >> 6;
            const int c = idx & 63;
            const int kc = c >> 2;
            const int gx = c & 3;
            uint4 xv = (m < M)
                ? __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K) + x_u4_k0 + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smem.sX[kc * 2 + 0][m][gx] = make_uint2(xv.x, xv.y);
            smem.sX[kc * 2 + 1][m][gx] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        uint4 w_nxt = (kc + 1 < 8)
            ? ld_cs_u4(w_row + (k32_base + kc + 1) * 4 + g)
            : make_uint4(0u, 0u, 0u, 0u);
        const int s0 = (k_warp * 8 + kc) * 2;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            uint2 lo0 = smem.sX[s0][mr][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi0 = smem.sX[s0][mr + 8][g];
                a1 = hi0.x; a3 = hi0.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo0.x, a1, lo0.y, a3, w_cur.x, w_cur.y);
            uint2 lo1 = smem.sX[s0 + 1][mr][g];
            if constexpr (!M_HALF) {
                uint2 hi1 = smem.sX[s0 + 1][mr + 8][g];
                a1 = hi1.x; a3 = hi1.y;
            }
            mma_m16n8k16_bf16_f32(
                acc[mt * 4 + 0], acc[mt * 4 + 1], acc[mt * 4 + 2], acc[mt * 4 + 3],
                lo1.x, a1, lo1.y, a3, w_cur.z, w_cur.w);
        }
        w_cur = w_nxt;
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        const int nl = n_warp * 8 + g * 2;
        smem.s_red[k_warp][mr][nl + 0] = acc[mt * 4 + 0];
        smem.s_red[k_warp][mr][nl + 1] = acc[mt * 4 + 1];
        if constexpr (!M_HALF) {
            smem.s_red[k_warp][mr + 8][nl + 0] = acc[mt * 4 + 2];
            smem.s_red[k_warp][mr + 8][nl + 1] = acc[mt * 4 + 3];
        }
    }
    __syncthreads();

    constexpr int ELEMS = M_MAX * 16;
    float* ws_base = partial_ws_ptr + static_cast<int64_t>(pid_n) * (SPLIT_K * ELEMS);
    float* ws_mine = ws_base + static_cast<int64_t>(pid_k) * ELEMS;
    for (int idx = tid_all; idx < M * 16; idx += 128) {
        const int m = idx >> 4;
        const int nl = idx & 15;
        ws_mine[idx] = smem.s_red[0][m][nl] + smem.s_red[1][m][nl];
    }
    __threadfence();
    __syncthreads();

    __shared__ int s_is_last;
    if (tid_all == 0) {
        int done = atomicAdd(cnt_ptr + pid_n, 1);
        s_is_last = (done == SPLIT_K - 1) ? 1 : 0;
    }
    __syncthreads();

    if (s_is_last) {
        for (int idx = tid_all; idx < M * 16; idx += 128) {
            const int m = idx >> 4;
            const int nl = idx & 15;
            float tot = __ldcg(ws_base + 0 * ELEMS + idx)
                      + __ldcg(ws_base + 1 * ELEMS + idx)
                      + __ldcg(ws_base + 2 * ELEMS + idx)
                      + __ldcg(ws_base + 3 * ELEMS + idx)
                      + __ldcg(ws_base + 4 * ELEMS + idx);
            logits_ws_ptr[static_cast<int64_t>(m) * E + pid_n * 16 + nl] = __float2bfloat16_rn(tot);
        }
        __syncthreads();
        if (tid_all == 0) cnt_ptr[pid_n] = 0;
    }
    pdl_finish_cta<USE_PDL>();
}

// Parallel M-CTA Softmax Top-10 + VT MaskTail (1 warp per row -> ALL M rows in parallel!)
template <bool USE_PDL>
__global__ void __launch_bounds__(32, 8) router_softmax_top10_vt_kernel(
    const __nv_bfloat16* __restrict__ logits_ptr,   // [M, 512]
    const int* __restrict__ vt_lens_ptr,            // nullptr or [vt_bs]
    int vt_bs,
    float* __restrict__ out_weights_ptr,            // [M, 10]
    int* __restrict__ out_ids_ptr,                  // [M, 10]
    int M) {

    constexpr int E = 512;
    constexpr int TOPK = 10;
    const int m = blockIdx.x;
    const int lane = threadIdx.x;
    if (m >= M) return;

    pdl_wait_dev(USE_PDL);

    if (vt_lens_ptr != nullptr) {
        const int rows_per_req = (vt_bs > 0) ? (M / vt_bs) : M;
        const int req = (vt_bs > 1) ? (m / rows_per_req) : 0;
        const int local_r = (vt_bs > 1) ? (m % rows_per_req) : m;
        if (local_r > __ldg(vt_lens_ptr + req)) {
            if (lane < TOPK) {
                out_ids_ptr[m * TOPK + lane] = -1;
                out_weights_ptr[m * TOPK + lane] = 0.0f;
            }
            pdl_finish_cta<USE_PDL>();
            return;
        }
    }

    const uint4* row_u4 = reinterpret_cast<const uint4*>(logits_ptr + static_cast<int64_t>(m) * E);
    uint4 v0 = __ldg(row_u4 + lane * 2 + 0);
    uint4 v1 = __ldg(row_u4 + lane * 2 + 1);
    const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&v1);

    float lv[16];
    float lmax = -1e38f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b2_0[i]);
        float2 f1 = __bfloat1622float2(b2_1[i]);
        lv[i * 2 + 0] = f0.x; lv[i * 2 + 1] = f0.y;
        lv[8 + i * 2 + 0] = f1.x; lv[8 + i * 2 + 1] = f1.y;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) lmax = fmaxf(lmax, lv[i]);
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 16));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 8));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 4));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 2));
    lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, 1));

    float lsum = 0.0f;
    int32_t keys[16];
    const int e_base = lane * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        lsum += __expf(lv[i] - lmax);
        keys[i] = bf16_to_router_key(lv[i], e_base + i);
    }
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);

    float sel_w[TOPK];
    int sel_i[TOPK];
    float routed_sum = 0.0f;
    const int32_t gone = -2147483648;
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        int32_t tmax = keys[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) tmax = (keys[i] > tmax) ? keys[i] : tmax;
        int32_t wmax = tmax;
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        asm("redux.sync.max.s32 %0, %1, 0xffffffff;\n" : "=r"(wmax) : "r"(tmax));
        #endif
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (keys[i] == wmax) keys[i] = gone;
        }
        int win_e = 511 - (wmax & 511);
        float wb = router_key_to_val(wmax);
        float act = __expf(wb - lmax) / lsum;
        sel_i[k] = win_e;
        sel_w[k] = act;
        routed_sum += act;
    }
    float inv_r = (routed_sum > 0.0f) ? (1.0f / routed_sum) : 1.0f;
    if (lane < TOPK) {
        out_ids_ptr[m * TOPK + lane] = sel_i[lane];
        out_weights_ptr[m * TOPK + lane] = sel_w[lane] * inv_r;
    }
    pdl_finish_cta<USE_PDL>();
}

// ============================================================================
// 6. SM120 SPLIT-V GDN WY OUTPUT-ONLY VERIFY KERNEL (192 CTAs + PRE-PDL H0!)
// ============================================================================

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(__nv_bfloat16 a, __nv_bfloat16 b) {
    __nv_bfloat162 p = __halves2bfloat162(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

// Grid = (V_SPLIT, HV, B), Block = 128 threads (4 warps)
// K_DIM = 128, V_DIM = 128, V_TILE = 128 / V_SPLIT (32 for V_SPLIT=4 -> 192 CTAs, 64 for V_SPLIT=2 -> 96 CTAs)
// Supports T <= 16 (verify widths 4, 8, 16) with arbitrary strided q/k/v slices (zero-copy!)
template <int V_SPLIT, bool USE_PDL>
__global__ void __launch_bounds__(128, 4) gdn_wy_output_only_v2_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,        // [B, T, HK, 128]
    const __nv_bfloat16* __restrict__ k_ptr,        // [B, T, HK, 128]
    const __nv_bfloat16* __restrict__ v_ptr,        // [B, T, HV, 128]
    const __nv_bfloat16* __restrict__ a_ptr,        // [B, T, HV]
    const __nv_bfloat16* __restrict__ b_ptr,        // [B, T, HV]
    const float* __restrict__ a_log_ptr,            // [HV] fp32
    const __nv_bfloat16* __restrict__ dt_bias_ptr,  // [HV] bf16 (or fp32? handled via template/flag!)
    const float* __restrict__ dt_bias_f32_ptr,      // optional fp32 dt_bias
    const __nv_bfloat16* __restrict__ h0_ptr,       // [pool, HV, 128, 128] bf16 K-last
    const int64_t* __restrict__ h0_idx_ptr,         // [B] int64 (or int32 handled via flag)
    const int32_t* __restrict__ h0_idx32_ptr,       // [B] int32
    __nv_bfloat16* __restrict__ out_ptr,            // [B, T, HV, 128]
    int B, int T, int HK, int HV,
    int64_t q_sb, int64_t q_st, int64_t q_sh,
    int64_t k_sb, int64_t k_st, int64_t k_sh,
    int64_t v_sb, int64_t v_st, int64_t v_sh,
    int64_t a_sb, int64_t a_st,
    int64_t b_sb, int64_t b_st,
    float q_scale) {

    constexpr int K_DIM = 128;
    constexpr int V_DIM = 128;
    constexpr int V_TILE = V_DIM / V_SPLIT;
    constexpr int K_PAD = 136;
    constexpr int V_PAD = V_TILE + 8;

    const int pid_v = blockIdx.x;   // 0..V_SPLIT-1
    const int pid_hv = blockIdx.y;  // 0..HV-1
    const int pid_b = blockIdx.z;   // 0..B-1
    const int tid = threadIdx.x;    // 0..127
    const int warp = tid >> 5;      // 0..3
    const int lane = tid & 31;
    const int groupID = lane >> 2;  // 0..7
    const int g = lane & 3;         // 0..3

    const int v_base = pid_v * V_TILE;
    const int i_h = pid_hv / (HV / HK);

    // PRE-PDL HOIST: H0 state is read-only during none-mode verify! Stream from GDDR7 NOW!
    const int64_t slot = (h0_idx_ptr != nullptr)
        ? h0_idx_ptr[pid_b]
        : static_cast<int64_t>(h0_idx32_ptr[pid_b]);
    const int64_t safe_slot = (slot >= 0) ? slot : 0;
    const __nv_bfloat16* h0_head = h0_ptr
        + ((safe_slot * HV + pid_hv) * V_DIM + v_base) * K_DIM;

    __shared__ __nv_bfloat16 sH[V_TILE][K_PAD];   // 32*136*2 = 8.5 KB (V_SPLIT=4) / 17 KB (V_SPLIT=2)
    __shared__ __nv_bfloat16 sK[16][K_PAD];       // 4.25 KB
    __shared__ __nv_bfloat16 sQ[16][K_PAD];       // 4.25 KB
    __shared__ __nv_bfloat16 sV[16][V_PAD];       // 1.28 KB
    __shared__ float sL[16][16];                  // 1 KB
    __shared__ float sW[16][16];                  // 1 KB (eliminates wcol[16] 64B stack spill!)
    __shared__ __nv_bfloat16 sP[16][24];          // 768 B
    __shared__ __nv_bfloat16 sWbt[16][24];        // 768 B (W_beta transposed: [j][i])
    __shared__ __nv_bfloat16 sQT[16][24];         // 768 B
    __shared__ __nv_bfloat16 sQTe[16][24];        // 768 B
    __shared__ float sExpG[16];
    __shared__ float sCS[16];
    __shared__ float sBeta[16];

    // Issue cp.async.cg for H0 BEFORE pdl_wait!
    // V_TILE * 16 uint4s (128 bf16 = 16 uint4 per row)
    {
        constexpr int H_U4 = V_TILE * 16;
        #pragma unroll
        for (int idx = tid; idx < H_U4; idx += 128) {
            const int vr = idx >> 4;
            const int kc = (idx & 15) << 3;
            cp_async_cg_16(&sH[vr][kc], h0_head + vr * K_DIM + kc);
        }
        cp_async_commit();
    }

    // Also pre-hoist static A_log and dt_bias BEFORE pdl_wait!
    float a_log_val = 0.0f, dt_val = 0.0f;
    if (warp == 3 && lane < 16) {
        a_log_val = __ldg(a_log_ptr + pid_hv);
        dt_val = (dt_bias_f32_ptr != nullptr)
            ? __ldg(dt_bias_f32_ptr + pid_hv)
            : __bfloat162float(__ldg(dt_bias_ptr + pid_hv));
    }

    pdl_wait_dev(USE_PDL);

    // Load Q, K (16*16 = 256 uint4 -> 2 per thread) and V (16*(V_TILE/8) uint4)
    {
        const __nv_bfloat16* qb = q_ptr + pid_b * q_sb + i_h * q_sh;
        const __nv_bfloat16* kb = k_ptr + pid_b * k_sb + i_h * k_sh;
        const __nv_bfloat16* vb = v_ptr + pid_b * v_sb + pid_hv * v_sh + v_base;
        #pragma unroll
        for (int idx = tid; idx < 256; idx += 128) {
            const int r = idx >> 4;
            const int kc = (idx & 15) << 3;
            uint4 qv = (r < T)
                ? __ldg(reinterpret_cast<const uint4*>(qb + r * q_st + kc))
                : make_uint4(0u, 0u, 0u, 0u);
            uint4 kv = (r < T)
                ? __ldg(reinterpret_cast<const uint4*>(kb + r * k_st + kc))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sQ[r][kc]) = qv;
            *reinterpret_cast<uint4*>(&sK[r][kc]) = kv;
        }
        constexpr int V_U4_ROW = V_TILE >> 3;
        constexpr int V_U4_TOT = 16 * V_U4_ROW;
        for (int idx = tid; idx < V_U4_TOT; idx += 128) {
            const int r = idx / V_U4_ROW;
            const int vc = (idx - r * V_U4_ROW) << 3;
            uint4 vv = (r < T)
                ? __ldg(reinterpret_cast<const uint4*>(vb + r * v_st + vc))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sV[r][vc]) = vv;
        }
    }

    // Warp 3 computes G[0..15], expG, invExpG, beta in parallel!
    if (warp == 3 && lane < 16) {
        float log_alpha = 0.0f;
        float beta_v = 0.0f;
        if (lane < T) {
            float av = __bfloat162float(__ldg(a_ptr + pid_b * a_sb + lane * a_st + pid_hv));
            float bv = __bfloat162float(__ldg(b_ptr + pid_b * b_sb + lane * b_st + pid_hv));
            float x = av + dt_val;
            float sp = (x > 20.0f) ? x : __logf(1.0f + __expf(x));
            log_alpha = -__expf(a_log_val) * sp;
            beta_v = 1.0f / (1.0f + __expf(-bv));
        }
        // Inclusive prefix sum over lanes 0..15 (half-warp scan!)
        float cs = log_alpha;
        float up1 = __shfl_up_sync(0x0000ffffu, cs, 1, 16);
        if (lane >= 1) cs += up1;
        float up2 = __shfl_up_sync(0x0000ffffu, cs, 2, 16);
        if (lane >= 2) cs += up2;
        float up4 = __shfl_up_sync(0x0000ffffu, cs, 4, 16);
        if (lane >= 4) cs += up4;
        float up8 = __shfl_up_sync(0x0000ffffu, cs, 8, 16);
        if (lane >= 8) cs += up8;
        float eg = __expf(cs);
        sExpG[lane] = eg;
        sCS[lane] = cs;
        sBeta[lane] = beta_v;
    }
    __syncthreads();

    // L2Norm sK (warps 0,1) and sQ * q_scale (warps 2,3): 8 rows/warp, 4 lanes/row -> 32 bf16/lane!
    // Unconditional across all 32 lanes (r >= T rows hold 0.0 -> 0*inv=0) so __shfl_xor_sync never diverges!
    {
        const int r = (warp & 1) * 8 + groupID;
        __nv_bfloat16* row_ptr = (warp < 2) ? &sK[r][0] : &sQ[r][0];
        float sq = 0.0f;
        uint4 v0 = *reinterpret_cast<const uint4*>(row_ptr + g * 32 + 0);
        uint4 v1 = *reinterpret_cast<const uint4*>(row_ptr + g * 32 + 8);
        uint4 v2 = *reinterpret_cast<const uint4*>(row_ptr + g * 32 + 16);
        uint4 v3 = *reinterpret_cast<const uint4*>(row_ptr + g * 32 + 24);
        auto acc_sq = [&](uint4 u) {
            const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(h[i]);
                sq = fmaf(f.x, f.x, sq);
                sq = fmaf(f.y, f.y, sq);
            }
        };
        acc_sq(v0); acc_sq(v1); acc_sq(v2); acc_sq(v3);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        float inv = (r < T) ? rsqrtf(sq + 1e-6f) : 0.0f;
        if (warp >= 2) inv *= q_scale;
        auto scale_u4 = [&](uint4 u) -> uint4 {
            uint4 out;
            const __nv_bfloat162* hi = reinterpret_cast<const __nv_bfloat162*>(&u);
            __nv_bfloat162* ho = reinterpret_cast<__nv_bfloat162*>(&out);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(hi[i]);
                ho[i] = __floats2bfloat162_rn(f.x * inv, f.y * inv);
            }
            return out;
        };
        if (r < T) {
            *reinterpret_cast<uint4*>(row_ptr + g * 32 + 0)  = scale_u4(v0);
            *reinterpret_cast<uint4*>(row_ptr + g * 32 + 8)  = scale_u4(v1);
            *reinterpret_cast<uint4*>(row_ptr + g * 32 + 16) = scale_u4(v2);
            *reinterpret_cast<uint4*>(row_ptr + g * 32 + 24) = scale_u4(v3);
        }
    }
    __syncthreads();

    // Phase 1: KKT (warps 0,1) || QKT (warps 2,3) -> 8 mma.m16n8k16 per warp!
    {
        const int n0 = (warp & 1) * 8;
        const __nv_bfloat16 (*A_mat)[K_PAD] = (warp < 2) ? sK : sQ;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int k0 = 0; k0 < K_DIM; k0 += 16) {
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&A_mat[groupID][k0 + g * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&A_mat[groupID + 8][k0 + g * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&A_mat[groupID][k0 + 8 + g * 2]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&A_mat[groupID + 8][k0 + 8 + g * 2]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n0 + groupID][k0 + g * 2]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n0 + groupID][k0 + 8 + g * 2]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const int r0 = groupID;
        const int r1 = groupID + 8;
        const int c0 = n0 + g * 2;
        const int c1 = c0 + 1;
        if (warp < 2) {
            // Strictly lower triangular L[i, j] = (i > j) ? beta[i] * exp(cs[i] - cs[j]) * KKT[i, j] : 0
            // Using exp(cs[i] - cs[j]) avoids 0 * inf = NaN when fast-decay heads underflow exp(cs) -> 0!
            sL[r0][c0] = (r0 > c0) ? (sBeta[r0] * __expf(sCS[r0] - sCS[c0]) * d0) : 0.0f;
            sL[r0][c1] = (r0 > c1) ? (sBeta[r0] * __expf(sCS[r0] - sCS[c1]) * d1) : 0.0f;
            sL[r1][c0] = (r1 > c0) ? (sBeta[r1] * __expf(sCS[r1] - sCS[c0]) * d2) : 0.0f;
            sL[r1][c1] = (r1 > c1) ? (sBeta[r1] * __expf(sCS[r1] - sCS[c1]) * d3) : 0.0f;
        } else {
            // Causal lower triangular P[i, j] = (i >= j) ? exp(cs[i] - cs[j]) * QKT[i, j] : 0
            sP[r0][c0] = __float2bfloat16_rn((r0 >= c0) ? (__expf(sCS[r0] - sCS[c0]) * d0) : 0.0f);
            sP[r0][c1] = __float2bfloat16_rn((r0 >= c1) ? (__expf(sCS[r0] - sCS[c1]) * d1) : 0.0f);
            sP[r1][c0] = __float2bfloat16_rn((r1 >= c0) ? (__expf(sCS[r1] - sCS[c0]) * d2) : 0.0f);
            sP[r1][c1] = __float2bfloat16_rn((r1 >= c1) ? (__expf(sCS[r1] - sCS[c1]) * d3) : 0.0f);
        }
    }
    __syncthreads();

    // Phase 2A: Exact lower-triangular forward substitution W = (I + L)^{-1} in warp 0 (16 parallel columns!)
    // Writes sWbt[j][i] = W[i, j] * beta[j] (transposed for direct mma B operand!)
    if (warp == 0 && lane < 16) {
        const int j = lane;
        const float bj = sBeta[j];
        #pragma unroll
        for (int i = 0; i < 16; ++i) sW[j][i] = 0.0f;
        sW[j][j] = 1.0f;
        for (int i = j + 1; i < T; ++i) {
            float sum = 0.0f;
            for (int r = j; r < i; ++r) {
                sum = fmaf(sL[i][r], sW[j][r], sum);
            }
            sW[j][i] = -sum;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            sWbt[j][i] = __float2bfloat16_rn(sW[j][i] * bj);
        }
    }
    __syncthreads();

    // Phase 2B: QT = sP @ sWbt^T (warps 0,1: 1 MMA each!) -> write sQT and sQTe = QT * diag(expG)
    if (warp < 2) {
        const int n0 = warp * 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sP[groupID][g * 2]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sP[groupID + 8][g * 2]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sP[groupID][8 + g * 2]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sP[groupID + 8][8 + g * 2]);
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sWbt[n0 + groupID][g * 2]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sWbt[n0 + groupID][8 + g * 2]);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        const int r0 = groupID, r1 = groupID + 8;
        const int c0 = n0 + g * 2, c1 = c0 + 1;
        sQT[r0][c0] = __float2bfloat16_rn(d0);
        sQT[r0][c1] = __float2bfloat16_rn(d1);
        sQT[r1][c0] = __float2bfloat16_rn(d2);
        sQT[r1][c1] = __float2bfloat16_rn(d3);
        const float eg0 = sExpG[c0], eg1 = sExpG[c1];
        sQTe[r0][c0] = __float2bfloat16_rn(d0 * eg0);
        sQTe[r0][c1] = __float2bfloat16_rn(d1 * eg1);
        sQTe[r1][c0] = __float2bfloat16_rn(d2 * eg0);
        sQTe[r1][c1] = __float2bfloat16_rn(d3 * eg1);
    }
    __syncthreads();

    // Phase 2C: A_full = diag(expG) @ sQ - sQTe @ sK -> overwrite sQ with A_full!
    // 4 warps x 4 blocks of 8 K-cols = 128 K-cols (4 MMAs/warp!)
    {
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQTe[groupID][g * 2]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQTe[groupID + 8][g * 2]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQTe[groupID][8 + g * 2]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQTe[groupID + 8][8 + g * 2]);
        const float eg_r0 = sExpG[groupID];
        const float eg_r1 = sExpG[groupID + 8];
        #pragma unroll
        for (int bk = 0; bk < 4; ++bk) {
            const int k_base = warp * 32 + bk * 8;
            const int kcol = k_base + groupID;
            uint32_t b0 = pack_bf16x2_u32(sK[g * 2][kcol], sK[g * 2 + 1][kcol]);
            uint32_t b1 = pack_bf16x2_u32(sK[8 + g * 2][kcol], sK[8 + g * 2 + 1][kcol]);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            const int c0 = k_base + g * 2;
            const int c1 = c0 + 1;
            sQ[groupID][c0]     = __float2bfloat16_rn(eg_r0 * __bfloat162float(sQ[groupID][c0])     - d0);
            sQ[groupID][c1]     = __float2bfloat16_rn(eg_r0 * __bfloat162float(sQ[groupID][c1])     - d1);
            sQ[groupID + 8][c0] = __float2bfloat16_rn(eg_r1 * __bfloat162float(sQ[groupID + 8][c0]) - d2);
            sQ[groupID + 8][c1] = __float2bfloat16_rn(eg_r1 * __bfloat162float(sQ[groupID + 8][c1]) - d3);
        }
    }

    // Wait for pre-hoisted H0 cp.async.cg to finish + sync A_full in sQ!
    cp_async_wait_all();
    __syncthreads();

    // Phase 3: O[T, V_TILE] = A_full(sQ)[16, 128] @ sH[V_TILE, 128]^T + sQT[16, 16] @ sV[16, V_TILE]
    // Each warp handles V_TILE / 4 rows (8 rows for V_SPLIT=4 -> 1 V-block; 16 rows for V_SPLIT=2 -> 2 V-blocks)
    {
        constexpr int V_BLOCKS_PER_WARP = V_TILE / 32;  // 1 for V_SPLIT=4, 2 for V_SPLIT=2
        uint32_t qt_a0 = *reinterpret_cast<const uint32_t*>(&sQT[groupID][g * 2]);
        uint32_t qt_a1 = *reinterpret_cast<const uint32_t*>(&sQT[groupID + 8][g * 2]);
        uint32_t qt_a2 = *reinterpret_cast<const uint32_t*>(&sQT[groupID][8 + g * 2]);
        uint32_t qt_a3 = *reinterpret_cast<const uint32_t*>(&sQT[groupID + 8][8 + g * 2]);

        const int64_t out_base = (pid_b * T * HV + pid_hv) * V_DIM;
        const int64_t out_st = static_cast<int64_t>(HV) * V_DIM;

        #pragma unroll
        for (int vb = 0; vb < V_BLOCKS_PER_WARP; ++vb) {
            const int v_loc = warp * (8 * V_BLOCKS_PER_WARP) + vb * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

            // QT @ V (1 MMA!)
            {
                const int vcol = v_loc + groupID;
                uint32_t bv0 = pack_bf16x2_u32(sV[g * 2][vcol], sV[g * 2 + 1][vcol]);
                uint32_t bv1 = pack_bf16x2_u32(sV[8 + g * 2][vcol], sV[8 + g * 2 + 1][vcol]);
                mma_m16n8k16_bf16_f32(d0, d1, d2, d3, qt_a0, qt_a1, qt_a2, qt_a3, bv0, bv1);
            }

            // A_full @ sH^T (8 MMAs!)
            #pragma unroll
            for (int k0 = 0; k0 < K_DIM; k0 += 16) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[groupID][k0 + g * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[groupID + 8][k0 + g * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[groupID][k0 + 8 + g * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[groupID + 8][k0 + 8 + g * 2]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sH[v_loc + groupID][k0 + g * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sH[v_loc + groupID][k0 + 8 + g * 2]);
                mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }

            // Store contiguous bf16x2 pairs for r0, r1 < T!
            const int vc = v_base + v_loc + g * 2;
            if (groupID < T) {
                *reinterpret_cast<__nv_bfloat162*>(out_ptr + out_base + groupID * out_st + vc) =
                    __floats2bfloat162_rn(d0, d1);
            }
            if (groupID + 8 < T) {
                *reinterpret_cast<__nv_bfloat162*>(out_ptr + out_base + (groupID + 8) * out_st + vc) =
                    __floats2bfloat162_rn(d2, d3);
            }
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// ============================================================================
// 7. SM120 v5 4ms WALL-BREAKTHROUGH KERNELS
//    7A. HC K2 Up MXFP6 Perm (native mxf8f6f4.m16n8k32.e4m3.e2m3.ue8m0, 6.25 bpp)
//    7B. 1-Launch Fused HC K1 (NVFP4) + K2 (MXFP6) (b12x grid barrier, -97 launches!)
//    7C. HC K2 Up NVFP4 Perm (4.50 bpp, K=64 coalesced 32B sectors)
//    7D. Shared Expert MXFP6 (gate_up+SiLU+sgate + down_proj, native mxf8f6f4)
//    7E. Shared Expert NVFP4 (gate_up+SiLU+sgate + K=64-aligned down_proj)
//    7F. 1-Wave Fused GDN in_proj_qkvz (NVFP4) + in_proj_ba (BF16) (0 stream sync!)
// ============================================================================

// 7A. HC K2 Up MXFP6 Perm (160 CTAs = 4 warps/CTA = 16 j-cols = 64 rows/CTA)
template <int MTILES, bool M_HALF, int WARPS_PER_CTA, bool T_RAW_F32, bool USE_PDL>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, (MTILES >= 2 ? 2 : 4)) hc_k2_up_mxfp6_perm_kernel(
    const __nv_bfloat16* __restrict__ normed_ptr,   // [M, 10240]
    const uint8_t* __restrict__ wq4_ptr,            // [10240, 160]
    const uint8_t* __restrict__ wq2_ptr,            // [10240, 80]
    const uint8_t* __restrict__ sf_ptr,             // [10240, 10] UE8M0
    const void* __restrict__ t_in_ptr,              // [M, 320] bf16 (t_act) or fp32 (t_raw)
    __nv_bfloat16* __restrict__ out_ptr,            // [M, 2560]
    int M, int K, int HS, int lowrank, float inv_hc) {

    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);
    constexpr int NUM_QUADS = WARPS_PER_CTA * 8;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;  // 0..7
    const int g = lane & 3;         // 0..3

    const int j_base = (blockIdx.x * WARPS_PER_CTA + warp) * 4;
    if (j_base >= HS) return;
    const int jc_base = j_base * 4;

    const int64_t r0 = jc_base + groupID;
    const int64_t r1 = jc_base + 8 + groupID;
    const uint2* w0_q4 = reinterpret_cast<const uint2*>(wq4_ptr + r0 * (lowrank >> 1));
    const uint2* w1_q4 = reinterpret_cast<const uint2*>(wq4_ptr + r1 * (lowrank >> 1));
    const uint32_t* w0_q2 = reinterpret_cast<const uint32_t*>(wq2_ptr + r0 * (lowrank >> 2));
    const uint32_t* w1_q2 = reinterpret_cast<const uint32_t*>(wq2_ptr + r1 * (lowrank >> 2));
    const uint16_t* w0_sf = reinterpret_cast<const uint16_t*>(sf_ptr + r0 * (lowrank >> 5));
    const uint16_t* w1_sf = reinterpret_cast<const uint16_t*>(sf_ptr + r1 * (lowrank >> 5));

    // Pre-hoist k64=0 weights + scales BEFORE pdl_wait
    uint2 q4_0 = ld_cs_u2(w0_q4 + g);
    uint2 q4_1 = ld_cs_u2(w1_q4 + g);
    uint32_t q2_0 = ld_cs_u32(w0_q2 + g);
    uint32_t q2_1 = ld_cs_u32(w1_q2 + g);
    uint16_t sf2_0 = (g == 0) ? __ldg(w0_sf + 0) : 0u;
    uint16_t sf2_1 = (g == 0) ? __ldg(w1_sf + 0) : 0u;

    __shared__ uint32_t sT_fp8[5][2][2][M_MAX][4];  // 2.5 KB (M<=8) / 5 KB (M<=16)
    __shared__ uint8_t sT_sf[5][2][M_MAX];          // 80 B / 160 B

    float acc0[MTILES * 4];
    float acc1[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    pdl_wait_dev(USE_PDL);

    // Stage ALL of t_in[M, 320] ONCE per CTA as MXFP8 E4M3 + UE8M0
    {
        const int quad = threadIdx.x >> 2;
        const int sub = threadIdx.x & 3;
        const int p_half = sub >> 1;
        const int g_lo = (sub & 1) << 1;
        const int total_blks = M_MAX * 10;
        for (int blk_idx = quad; blk_idx < total_blks; blk_idx += NUM_QUADS) {
            const int m = blk_idx / 10;
            const int b10 = blk_idx - m * 10;
            const int k64 = b10 >> 1;
            const int blk = b10 & 1;
            const int u4_c = b10 * 4 + sub;
            uint32_t w_lo, w_hi;
            uint8_t sf_u8;
            if constexpr (T_RAW_F32) {
                float f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if (m < M) {
                    const float4* row_f4 = reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(t_in_ptr) + static_cast<int64_t>(m) * lowrank);
                    float4 f0 = __ldg(row_f4 + u4_c * 2 + 0);
                    float4 f1 = __ldg(row_f4 + u4_c * 2 + 1);
                    auto silu_sc = [&](float v) -> float {
                        float a = v * inv_hc;
                        return a / (1.0f + __expf(-a));
                    };
                    f[0] = silu_sc(f0.x); f[1] = silu_sc(f0.y);
                    f[2] = silu_sc(f0.z); f[3] = silu_sc(f0.w);
                    f[4] = silu_sc(f1.x); f[5] = silu_sc(f1.y);
                    f[6] = silu_sc(f1.z); f[7] = silu_sc(f1.w);
                }
                quant_k32_quad_f32_to_mxfp8(f, w_lo, w_hi, sf_u8);
            } else {
                uint4 tv = (m < M)
                    ? __ldg(reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __nv_bfloat16*>(t_in_ptr) + static_cast<int64_t>(m) * lowrank) + u4_c)
                    : make_uint4(0u, 0u, 0u, 0u);
                quant_k32_quad_bf16_to_mxfp8(tv, w_lo, w_hi, sf_u8);
            }
            sT_fp8[k64][blk][p_half][m][g_lo + 0] = w_lo;
            sT_fp8[k64][blk][p_half][m][g_lo + 1] = w_hi;
            if (sub == 0) sT_sf[k64][blk][m] = sf_u8;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k64 = 0; k64 < 5; ++k64) {
        uint2 q4_0_n = make_uint2(0u, 0u), q4_1_n = make_uint2(0u, 0u);
        uint32_t q2_0_n = 0u, q2_1_n = 0u;
        uint16_t sf2_0_n = 0u, sf2_1_n = 0u;
        if (k64 + 1 < 5) {
            const int kn = k64 + 1;
            q4_0_n = ld_cs_u2(w0_q4 + kn * 4 + g);
            q4_1_n = ld_cs_u2(w1_q4 + kn * 4 + g);
            q2_0_n = ld_cs_u32(w0_q2 + kn * 4 + g);
            q2_1_n = ld_cs_u32(w1_q2 + kn * 4 + g);
            if (g == 0) {
                sf2_0_n = __ldg(w0_sf + kn);
                sf2_1_n = __ldg(w1_sf + kn);
            }
        }
        mma_mxfp6_k64_step<MTILES, M_HALF, M_MAX>(acc0, sT_fp8[k64], sT_sf[k64], q4_0, q2_0, sf2_0, groupID, g);
        mma_mxfp6_k64_step<MTILES, M_HALF, M_MAX>(acc1, sT_fp8[k64], sT_sf[k64], q4_1, q2_1, sf2_1, groupID, g);
        q4_0 = q4_0_n; q4_1 = q4_1_n;
        q2_0 = q2_0_n; q2_1 = q2_1_n;
        sf2_0 = sf2_0_n; sf2_1 = sf2_1_n;
    }

    const int j_lo = j_base + (g >> 1);
    const int j_hi = j_base + 2 + (g >> 1);
    const int c_a = (g & 1) * 2;
    const int c_b = c_a + 1;

    auto finish_row = [&](int m, float d0_a, float d0_b, float d1_a, float d1_b) {
        const bool valid_m = (m < M);
        const int64_t row_base = static_cast<int64_t>(valid_m ? m : 0) * K;
        __nv_bfloat16 r_xa0 = valid_m ? __ldg(normed_ptr + row_base + c_a * HS + j_lo) : __float2bfloat16_rn(0.0f);
        __nv_bfloat16 r_xb0 = valid_m ? __ldg(normed_ptr + row_base + c_b * HS + j_lo) : __float2bfloat16_rn(0.0f);
        __nv_bfloat16 r_xa1 = valid_m ? __ldg(normed_ptr + row_base + c_a * HS + j_hi) : __float2bfloat16_rn(0.0f);
        __nv_bfloat16 r_xb1 = valid_m ? __ldg(normed_ptr + row_base + c_b * HS + j_hi) : __float2bfloat16_rn(0.0f);

        float ga0 = 1.0f / (1.0f + __expf(-d0_a));
        float gb0 = 1.0f / (1.0f + __expf(-d0_b));
        float ga1 = 1.0f / (1.0f + __expf(-d1_a));
        float gb1 = 1.0f / (1.0f + __expf(-d1_b));

        float p0 = ga0 * __bfloat162float(r_xa0) + gb0 * __bfloat162float(r_xb0);
        float p1 = ga1 * __bfloat162float(r_xa1) + gb1 * __bfloat162float(r_xb1);
        p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
        p1 += __shfl_xor_sync(0xffffffffu, p1, 1);

        float p0_peer = __shfl_xor_sync(0xffffffffu, p0, 2);
        float p1_peer = __shfl_xor_sync(0xffffffffu, p1, 2);
        if (valid_m && g == 0) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(p0 * inv_hc, p0_peer * inv_hc);
            __nv_bfloat162 hi2 = __floats2bfloat162_rn(p1 * inv_hc, p1_peer * inv_hc);
            uint2 pack = make_uint2(*reinterpret_cast<const uint32_t*>(&lo2),
                                    *reinterpret_cast<const uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out_ptr + static_cast<int64_t>(m) * HS + j_base) = pack;
        }
    };

    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        finish_row(mr, acc0[mt * 4 + 0], acc0[mt * 4 + 1], acc1[mt * 4 + 0], acc1[mt * 4 + 1]);
        if constexpr (!M_HALF) {
            finish_row(mr + 8, acc0[mt * 4 + 2], acc0[mt * 4 + 3], acc1[mt * 4 + 2], acc1[mt * 4 + 3]);
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// Piggyback HC combine_gate CTA (CTAs 160..167, split = pid - 160 in 0..7).
// Computes gate_partials[M, 8, 4] BIT-IDENTICALLY to hc_combine_gate_kernel
// without launching a separate kernel or forking gate_stream!
template <bool USE_PDL>
__device__ __forceinline__ void hc_piggyback_combine_gate_cta(
    const __nv_bfloat16* __restrict__ normed_ptr,      // [M, 10240]
    const __nv_bfloat16* __restrict__ inject_w_ptr,    // [4, 10240]
    float* __restrict__ gate_partials_ptr,             // [M, 8, 4]
    int M, int K, int split) {
    const int warp = threadIdx.x >> 5;  // 0..4 (warps 0..3 own c=0..3)
    const int lane = threadIdx.x & 31;  // 0..31
    if (warp < 4) {
        const int c = warp;
        const int ref_tid = split * 32 + lane;
        const uint4* wc_u4 = reinterpret_cast<const uint4*>(
            inject_w_ptr + static_cast<int64_t>(c) * K);
        uint4 wv0 = __ldg(wc_u4 + ref_tid +   0);
        uint4 wv1 = __ldg(wc_u4 + ref_tid + 256);
        uint4 wv2 = __ldg(wc_u4 + ref_tid + 512);
        uint4 wv3 = __ldg(wc_u4 + ref_tid + 768);
        uint4 wv4 = __ldg(wc_u4 + ref_tid + 1024);
        pdl_wait_dev(USE_PDL);
        for (int m = 0; m < M; ++m) {
            const uint4* nm_u4 = reinterpret_cast<const uint4*>(
                normed_ptr + static_cast<int64_t>(m) * K);
            float sum = dot8_bf16x2_f32(wv0.x, wv0.y, wv0.z, wv0.w, __ldg(nm_u4 + ref_tid +    0))
                      + dot8_bf16x2_f32(wv1.x, wv1.y, wv1.z, wv1.w, __ldg(nm_u4 + ref_tid +  256))
                      + dot8_bf16x2_f32(wv2.x, wv2.y, wv2.z, wv2.w, __ldg(nm_u4 + ref_tid +  512))
                      + dot8_bf16x2_f32(wv3.x, wv3.y, wv3.z, wv3.w, __ldg(nm_u4 + ref_tid +  768))
                      + dot8_bf16x2_f32(wv4.x, wv4.y, wv4.z, wv4.w, __ldg(nm_u4 + ref_tid + 1024));
            sum += __shfl_xor_sync(0xffffffffu, sum, 16);
            sum += __shfl_xor_sync(0xffffffffu, sum, 8);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            if (lane == 0) {
                gate_partials_ptr[(static_cast<int64_t>(m) * 8 + split) * 4 + c] = sum;
            }
        }
    } else {
        pdl_wait_dev(USE_PDL);
    }
    // Note: do NOT call pdl_trigger_dev() from early-exiting piggyback CTAs 160..167!
    // Otherwise dependent kernels can launch onto free SMs while CTAs 0..159 are still
    // inside Phase 1 / resident_grid_barrier(160). CTAs 0..159 trigger PDL at Phase 2 end.
}

// 7B. 1-Launch Fused HC K1 (NVFP4) + K2 (MXFP6 Perm) + optional Piggyback combine_gate!
// Grid = (160 or 168, 1, 1), Block = (160, 1, 1) -> 100% co-resident on 188 SMs!
template <bool M_HALF, bool USE_PDL>
__global__ void __launch_bounds__(160, 2) hc_k1_k2_fused_mxfp6_kernel(
    const __nv_bfloat16* __restrict__ normed_ptr,   // [M, 10240]
    const uint8_t* __restrict__ wd_q_ptr,           // [320, 5120] NVFP4
    const uint8_t* __restrict__ wd_bs_ptr,          // [320, 640]  UE4M3
    const float* __restrict__ wd_gs_ptr,            // [320]       FP32
    const uint8_t* __restrict__ wu_q4_ptr,          // [10240, 160] MXFP6 q4
    const uint8_t* __restrict__ wu_q2_ptr,          // [10240, 80]  MXFP6 q2
    const uint8_t* __restrict__ wu_sf_ptr,          // [10240, 10]  UE8M0
    const __nv_bfloat16* __restrict__ inject_w_ptr, // nullptr or [4, 10240]
    float* __restrict__ gate_partials_ptr,          // nullptr or [M, 8, 4]
    __nv_bfloat16* __restrict__ t_act_ptr,          // [M, 320] L2 scratch
    float* __restrict__ ws_ptr,
    int* __restrict__ cnt_ptr,
    int* __restrict__ bar_ptr,                      // [2]: (arrived, epoch)
    __nv_bfloat16* __restrict__ out_ptr,            // [M, 2560]
    int M, int K, int HS, int lowrank, float inv_hc) {

    constexpr int SPLIT_K = 4;
    constexpr int WARPS_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : 16;

    const int pid = blockIdx.x;        // 0..159 (or 160..167 piggyback gate)
    if (pid >= 160) {
        if (inject_w_ptr != nullptr && gate_partials_ptr != nullptr) {
            hc_piggyback_combine_gate_cta<USE_PDL>(
                normed_ptr, inject_w_ptr, gate_partials_ptr, M, K, pid - 160);
        }
        return;
    }
    const int pid_n = pid >> 2;        // 0..39
    const int pid_k = pid & 3;         // 0..3
    const int n_base = pid_n * 8;

    const int warp = threadIdx.x >> 5;  // 0..4
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;      // 0..7
    const int g = lane & 3;             // 0..3

    const int ks = pid_k * WARPS_K + warp;  // 0..19
    const int k_super = ks << 9;
    const int wq_super = ks << 4;

    const int row_k1 = n_base + groupID;
    const uint4* wq_row = reinterpret_cast<const uint4*>(wd_q_ptr + static_cast<int64_t>(row_k1) * (K >> 1));
    const uint2* bs_row = reinterpret_cast<const uint2*>(wd_bs_ptr + static_cast<int64_t>(row_k1) * (K >> 4));

    // Pre-hoist K1 scales + chunks 0..1 BEFORE pdl_wait!
    uint2 sc8 = ld_cs_u2(bs_row + (ks << 2) + g);
    uint4 qw0 = ld_cs_u4(wq_row + wq_super + 0 + g);
    uint4 qw1 = ld_cs_u4(wq_row + wq_super + 4 + g);

    __shared__ union {
        uint2 sX[WARPS_K][8][M_MAX][4];
        float s_red[WARPS_K][M_MAX][8];
        struct {
            uint32_t sT_fp8[5][2][2][M_MAX][4];
            uint8_t sT_sf[5][2][M_MAX];
        } k2;
    } smem;

    float acc_k1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    pdl_wait_dev(USE_PDL);

    // ---- Phase 1: K1 Down NVFP4 ----
    {
        uint4 qw2 = ld_cs_u4(wq_row + wq_super + 8 + g);
        uint4 qw3 = ld_cs_u4(wq_row + wq_super + 12 + g);
        uint32_t sc0_bf, sc1_bf;

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 0, lane);
        extract_k512_scales(sc8, 0, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw0, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 128, lane);
        extract_k512_scales(sc8, 1, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw1, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 256, lane);
        extract_k512_scales(sc8, 2, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw2, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 384, lane);
        extract_k512_scales(sc8, 3, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw3, sc0_bf, sc1_bf, groupID, g);

        constexpr int ELEMS = M_MAX * 8;
        __syncthreads();
        smem.s_red[warp][groupID][g * 2 + 0] = acc_k1[0];
        smem.s_red[warp][groupID][g * 2 + 1] = acc_k1[1];
        if constexpr (!M_HALF) {
            smem.s_red[warp][groupID + 8][g * 2 + 0] = acc_k1[2];
            smem.s_red[warp][groupID + 8][g * 2 + 1] = acc_k1[3];
        }
        __syncthreads();

        float* ws_base = ws_ptr + static_cast<int64_t>(pid_n) * (SPLIT_K * ELEMS);
        float* ws_mine = ws_base + static_cast<int64_t>(pid_k) * ELEMS;
        for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
            const int m = idx >> 3;
            const int nl = idx & 7;
            ws_mine[idx] = smem.s_red[0][m][nl] + smem.s_red[1][m][nl] + smem.s_red[2][m][nl]
                         + smem.s_red[3][m][nl] + smem.s_red[4][m][nl];
        }
        __threadfence();
        __syncthreads();

        __shared__ int s_is_last;
        if (threadIdx.x == 0) {
            int done = atomicAdd(cnt_ptr + pid_n, 1);
            s_is_last = (done == SPLIT_K - 1) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last) {
            for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
                const int m = idx >> 3;
                const int nl = idx & 7;
                float tot = __ldcg(ws_base + 0 * ELEMS + idx)
                          + __ldcg(ws_base + 1 * ELEMS + idx)
                          + __ldcg(ws_base + 2 * ELEMS + idx)
                          + __ldcg(ws_base + 3 * ELEMS + idx);
                float gs = __ldg(wd_gs_ptr + n_base + nl);
                float a = (tot * gs) * inv_hc;
                float act = a / (1.0f + __expf(-a));
                t_act_ptr[static_cast<int64_t>(m) * lowrank + (n_base + nl)] = __float2bfloat16_rn(act);
            }
            __syncthreads();
            if (threadIdx.x == 0) st_global_i32(cnt_ptr + pid_n, 0);
        }
    }

    // Prefetch K2 MXFP6 weights into L2 while waiting at the 160-CTA grid barrier!
    const int j_base = (pid * 4 + warp) * 4;
    const int jc_base = j_base * 4;
    const int64_t r0 = jc_base + groupID;
    const int64_t r1 = jc_base + 8 + groupID;
    const uint2* w0_q4 = reinterpret_cast<const uint2*>(wu_q4_ptr + r0 * (lowrank >> 1));
    const uint2* w1_q4 = reinterpret_cast<const uint2*>(wu_q4_ptr + r1 * (lowrank >> 1));
    const uint32_t* w0_q2 = reinterpret_cast<const uint32_t*>(wu_q2_ptr + r0 * (lowrank >> 2));
    const uint32_t* w1_q2 = reinterpret_cast<const uint32_t*>(wu_q2_ptr + r1 * (lowrank >> 2));
    const uint16_t* w0_sf = reinterpret_cast<const uint16_t*>(wu_sf_ptr + r0 * (lowrank >> 5));
    const uint16_t* w1_sf = reinterpret_cast<const uint16_t*>(wu_sf_ptr + r1 * (lowrank >> 5));
    if (warp < 4 && g == 0) {
        prefetch_l2(w0_q4);
        prefetch_l2(w1_q4);
        prefetch_l2(w0_q2);
        prefetch_l2(w1_q2);
    }

    // 160-CTA software epoch barrier (includes __syncthreads + __threadfence + GPU acquire/release)
    resident_grid_barrier(bar_ptr + 0, bar_ptr + 1, 160);

    // ---- Phase 2: K2 Up MXFP6 Perm (all 5 warps stage L2-coherent t_act -> warps 0..3 compute K2) ----
    {
        const int quad = threadIdx.x >> 2;  // 0..39
        const int sub = threadIdx.x & 3;
        const int p_half = sub >> 1;
        const int g_lo = (sub & 1) << 1;
        const int total_blks = M_MAX * 10;
        for (int blk_idx = quad; blk_idx < total_blks; blk_idx += 40) {
            const int m = blk_idx / 10;
            const int b10 = blk_idx - m * 10;
            const int k64 = b10 >> 1;
            const int blk = b10 & 1;
            const int u4_c = b10 * 4 + sub;
            // CRITICAL: __ldcg (L2-coherent) because t_act_ptr was written in Phase 1 of this same launch!
            uint4 tv = (m < M)
                ? __ldcg(reinterpret_cast<const uint4*>(t_act_ptr + static_cast<int64_t>(m) * lowrank) + u4_c)
                : make_uint4(0u, 0u, 0u, 0u);
            uint32_t w_lo, w_hi;
            uint8_t sf_u8;
            quant_k32_quad_bf16_to_mxfp8(tv, w_lo, w_hi, sf_u8);
            smem.k2.sT_fp8[k64][blk][p_half][m][g_lo + 0] = w_lo;
            smem.k2.sT_fp8[k64][blk][p_half][m][g_lo + 1] = w_hi;
            if (sub == 0) smem.k2.sT_sf[k64][blk][m] = sf_u8;
        }
        __syncthreads();
    }

    if (warp < 4) {
        uint2 q4_0 = ld_cs_u2(w0_q4 + g);
        uint2 q4_1 = ld_cs_u2(w1_q4 + g);
        uint32_t q2_0 = ld_cs_u32(w0_q2 + g);
        uint32_t q2_1 = ld_cs_u32(w1_q2 + g);
        uint16_t sf2_0 = (g == 0) ? __ldg(w0_sf + 0) : 0u;
        uint16_t sf2_1 = (g == 0) ? __ldg(w1_sf + 0) : 0u;

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int k64 = 0; k64 < 5; ++k64) {
            uint2 q4_0_n = make_uint2(0u, 0u), q4_1_n = make_uint2(0u, 0u);
            uint32_t q2_0_n = 0u, q2_1_n = 0u;
            uint16_t sf2_0_n = 0u, sf2_1_n = 0u;
            if (k64 + 1 < 5) {
                const int kn = k64 + 1;
                q4_0_n = ld_cs_u2(w0_q4 + kn * 4 + g);
                q4_1_n = ld_cs_u2(w1_q4 + kn * 4 + g);
                q2_0_n = ld_cs_u32(w0_q2 + kn * 4 + g);
                q2_1_n = ld_cs_u32(w1_q2 + kn * 4 + g);
                if (g == 0) {
                    sf2_0_n = __ldg(w0_sf + kn);
                    sf2_1_n = __ldg(w1_sf + kn);
                }
            }
            mma_mxfp6_k64_step<1, M_HALF, M_MAX>(acc0, smem.k2.sT_fp8[k64], smem.k2.sT_sf[k64], q4_0, q2_0, sf2_0, groupID, g);
            mma_mxfp6_k64_step<1, M_HALF, M_MAX>(acc1, smem.k2.sT_fp8[k64], smem.k2.sT_sf[k64], q4_1, q2_1, sf2_1, groupID, g);
            q4_0 = q4_0_n; q4_1 = q4_1_n;
            q2_0 = q2_0_n; q2_1 = q2_1_n;
            sf2_0 = sf2_0_n; sf2_1 = sf2_1_n;
        }

        const int j_lo = j_base + (g >> 1);
        const int j_hi = j_base + 2 + (g >> 1);
        const int c_a = (g & 1) * 2;
        const int c_b = c_a + 1;

        auto finish_row = [&](int m, float d0_a, float d0_b, float d1_a, float d1_b) {
            const bool valid_m = (m < M);
            const int64_t row_base = static_cast<int64_t>(valid_m ? m : 0) * K;
            __nv_bfloat16 r_xa0 = valid_m ? __ldg(normed_ptr + row_base + c_a * HS + j_lo) : __float2bfloat16_rn(0.0f);
            __nv_bfloat16 r_xb0 = valid_m ? __ldg(normed_ptr + row_base + c_b * HS + j_lo) : __float2bfloat16_rn(0.0f);
            __nv_bfloat16 r_xa1 = valid_m ? __ldg(normed_ptr + row_base + c_a * HS + j_hi) : __float2bfloat16_rn(0.0f);
            __nv_bfloat16 r_xb1 = valid_m ? __ldg(normed_ptr + row_base + c_b * HS + j_hi) : __float2bfloat16_rn(0.0f);

            float ga0 = 1.0f / (1.0f + __expf(-d0_a));
            float gb0 = 1.0f / (1.0f + __expf(-d0_b));
            float ga1 = 1.0f / (1.0f + __expf(-d1_a));
            float gb1 = 1.0f / (1.0f + __expf(-d1_b));

            float p0 = ga0 * __bfloat162float(r_xa0) + gb0 * __bfloat162float(r_xb0);
            float p1 = ga1 * __bfloat162float(r_xa1) + gb1 * __bfloat162float(r_xb1);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 1);

            float p0_peer = __shfl_xor_sync(0xffffffffu, p0, 2);
            float p1_peer = __shfl_xor_sync(0xffffffffu, p1, 2);
            if (valid_m && g == 0) {
                __nv_bfloat162 lo2 = __floats2bfloat162_rn(p0 * inv_hc, p0_peer * inv_hc);
                __nv_bfloat162 hi2 = __floats2bfloat162_rn(p1 * inv_hc, p1_peer * inv_hc);
                uint2 pack = make_uint2(*reinterpret_cast<const uint32_t*>(&lo2),
                                        *reinterpret_cast<const uint32_t*>(&hi2));
                *reinterpret_cast<uint2*>(out_ptr + static_cast<int64_t>(m) * HS + j_base) = pack;
            }
        };

        finish_row(groupID, acc0[0], acc0[1], acc1[0], acc1[1]);
        if constexpr (!M_HALF) {
            finish_row(groupID + 8, acc0[2], acc0[3], acc1[2], acc1[3]);
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// 7B-FP8. 1-Launch Fused HC K1 (NVFP4) + K2 (FP8 Perm) + Piggyback combine_gate!
// Grid = (160 or 168, 1, 1), Block = (160, 1, 1) -> 100% 1-wave co-resident on 188 SMs!
// Eliminates 97 K2 launches + 96 combine_gate launches + 96 gate_stream syncs!
// Preserves 100% FP8 K2 accuracy identical to 446a66d!
template <bool M_HALF, bool USE_PDL>
__global__ void __launch_bounds__(160, 2) hc_k1_k2_fused_fp8_kernel(
    const __nv_bfloat16* __restrict__ normed_ptr,   // [M, 10240]
    const uint8_t* __restrict__ wd_q_ptr,           // [320, 5120] NVFP4
    const uint8_t* __restrict__ wd_bs_ptr,          // [320, 640]  UE4M3
    const float* __restrict__ wd_gs_ptr,            // [320]       FP32
    const uint8_t* __restrict__ wu_fp8_ptr,         // [10240, 320] FP8 E4M3 perm
    const float* __restrict__ su_fp8_ptr,           // [10240]      FP32 scale perm
    const __nv_bfloat16* __restrict__ inject_w_ptr, // nullptr or [4, 10240]
    float* __restrict__ gate_partials_ptr,          // nullptr or [M, 8, 4]
    __nv_bfloat16* __restrict__ t_act_ptr,          // [M, 320] L2 scratch
    float* __restrict__ ws_ptr,
    int* __restrict__ cnt_ptr,
    int* __restrict__ bar_ptr,                      // [2]: (arrived, epoch)
    __nv_bfloat16* __restrict__ out_ptr,            // [M, 2560]
    int M, int K, int HS, int lowrank, float inv_hc) {

    constexpr int SPLIT_K = 4;
    constexpr int WARPS_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : 16;

    const int pid = blockIdx.x;
    if (pid >= 160) {
        if (inject_w_ptr != nullptr && gate_partials_ptr != nullptr) {
            hc_piggyback_combine_gate_cta<USE_PDL>(
                normed_ptr, inject_w_ptr, gate_partials_ptr, M, K, pid - 160);
        }
        return;
    }
    const int pid_n = pid >> 2;        // 0..39
    const int pid_k = pid & 3;         // 0..3
    const int n_base = pid_n * 8;

    const int warp = threadIdx.x >> 5;  // 0..4
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;      // 0..7
    const int g = lane & 3;             // 0..3

    const int ks = pid_k * WARPS_K + warp;  // 0..19
    const int k_super = ks << 9;
    const int wq_super = ks << 4;

    const int row_k1 = n_base + groupID;
    const uint4* wq_row = reinterpret_cast<const uint4*>(wd_q_ptr + static_cast<int64_t>(row_k1) * (K >> 1));
    const uint2* bs_row = reinterpret_cast<const uint2*>(wd_bs_ptr + static_cast<int64_t>(row_k1) * (K >> 4));

    uint2 sc8 = ld_cs_u2(bs_row + (ks << 2) + g);
    uint4 qw0 = ld_cs_u4(wq_row + wq_super + 0 + g);
    uint4 qw1 = ld_cs_u4(wq_row + wq_super + 4 + g);

    __shared__ union {
        uint2 sX[WARPS_K][8][M_MAX][4];
        float s_red[WARPS_K][M_MAX][8];
        uint2 sT[5][4][M_MAX][4];
    } smem;

    float acc_k1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    pdl_wait_dev(USE_PDL);

    // ---- Phase 1: K1 Down NVFP4 ----
    {
        uint4 qw2 = ld_cs_u4(wq_row + wq_super + 8 + g);
        uint4 qw3 = ld_cs_u4(wq_row + wq_super + 12 + g);
        uint32_t sc0_bf, sc1_bf;

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 0, lane);
        extract_k512_scales(sc8, 0, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw0, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 128, lane);
        extract_k512_scales(sc8, 1, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw1, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 256, lane);
        extract_k512_scales(sc8, 2, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw2, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 384, lane);
        extract_k512_scales(sc8, 3, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw3, sc0_bf, sc1_bf, groupID, g);

        constexpr int ELEMS = M_MAX * 8;
        __syncthreads();
        smem.s_red[warp][groupID][g * 2 + 0] = acc_k1[0];
        smem.s_red[warp][groupID][g * 2 + 1] = acc_k1[1];
        if constexpr (!M_HALF) {
            smem.s_red[warp][groupID + 8][g * 2 + 0] = acc_k1[2];
            smem.s_red[warp][groupID + 8][g * 2 + 1] = acc_k1[3];
        }
        __syncthreads();

        float* ws_base = ws_ptr + static_cast<int64_t>(pid_n) * (SPLIT_K * ELEMS);
        float* ws_mine = ws_base + static_cast<int64_t>(pid_k) * ELEMS;
        for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
            const int m = idx >> 3;
            const int nl = idx & 7;
            ws_mine[idx] = smem.s_red[0][m][nl] + smem.s_red[1][m][nl] + smem.s_red[2][m][nl]
                         + smem.s_red[3][m][nl] + smem.s_red[4][m][nl];
        }
        __threadfence();
        __syncthreads();

        __shared__ int s_is_last;
        if (threadIdx.x == 0) {
            int done = atomicAdd(cnt_ptr + pid_n, 1);
            s_is_last = (done == SPLIT_K - 1) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last) {
            for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
                const int m = idx >> 3;
                const int nl = idx & 7;
                float tot = __ldcg(ws_base + 0 * ELEMS + idx)
                          + __ldcg(ws_base + 1 * ELEMS + idx)
                          + __ldcg(ws_base + 2 * ELEMS + idx)
                          + __ldcg(ws_base + 3 * ELEMS + idx);
                float gs = __ldg(wd_gs_ptr + n_base + nl);
                float a = (tot * gs) * inv_hc;
                float act = a / (1.0f + __expf(-a));
                t_act_ptr[static_cast<int64_t>(m) * lowrank + (n_base + nl)] = __float2bfloat16_rn(act);
            }
            __syncthreads();
            if (threadIdx.x == 0) st_global_i32(cnt_ptr + pid_n, 0);
        }
    }

    // Prefetch K2 FP8 weights into L2 while waiting at the 160-CTA barrier!
    const int j_base = (pid * 4 + warp) * 4;
    const int jc_base = j_base * 4;
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(
        wu_fp8_ptr + static_cast<int64_t>(jc_base + groupID) * lowrank);
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(
        wu_fp8_ptr + static_cast<int64_t>(jc_base + 8 + groupID) * lowrank);
    if (warp < 4 && g == 0) {
        prefetch_l2(w0_u4);
        prefetch_l2(w1_u4);
        prefetch_l2(w0_u4 + 4);
        prefetch_l2(w1_u4 + 4);
    }

    resident_grid_barrier(bar_ptr + 0, bar_ptr + 1, 160);

    // ---- Phase 2: K2 Up FP8 Perm (all 5 warps stage L2-coherent t_act -> warps 0..3 compute K2) ----
    {
        const int tot_u4 = M_MAX * 40;
        for (int idx = threadIdx.x; idx < tot_u4; idx += 160) {
            const int m = idx / 40;
            const int c = idx - m * 40;
            const int k64 = c >> 3;
            const int rem = c & 7;
            const int g_x = rem >> 1;
            const int s_pair = (rem & 1) << 1;
            uint4 tv = (m < M)
                ? __ldcg(reinterpret_cast<const uint4*>(t_act_ptr + static_cast<int64_t>(m) * lowrank) + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smem.sT[k64][s_pair][m][g_x]     = make_uint2(tv.x, tv.y);
            smem.sT[k64][s_pair + 1][m][g_x] = make_uint2(tv.z, tv.w);
        }
        __syncthreads();
    }

    if (warp < 4) {
        uint4 w0_cur = ld_cs_u4(w0_u4 + g);
        uint4 w1_cur = ld_cs_u4(w1_u4 + g);
        const float s0_a = __ldg(su_fp8_ptr + jc_base + 2 * g + 0);
        const float s0_b = __ldg(su_fp8_ptr + jc_base + 2 * g + 1);
        const float s1_a = __ldg(su_fp8_ptr + jc_base + 8 + 2 * g + 0);
        const float s1_b = __ldg(su_fp8_ptr + jc_base + 8 + 2 * g + 1);

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int k64 = 0; k64 < 5; ++k64) {
            uint4 w0_nxt = (k64 + 1 < 5) ? ld_cs_u4(w0_u4 + (k64 + 1) * 4 + g) : make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_nxt = (k64 + 1 < 5) ? ld_cs_u4(w1_u4 + (k64 + 1) * 4 + g) : make_uint4(0u, 0u, 0u, 0u);
            mma_fp8_k64_step<1, M_HALF, M_MAX>(acc0, smem.sT[k64], w0_cur, groupID, g);
            mma_fp8_k64_step<1, M_HALF, M_MAX>(acc1, smem.sT[k64], w1_cur, groupID, g);
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
        }

        const int j_lo = j_base + (g >> 1);
        const int j_hi = j_base + 2 + (g >> 1);
        const int c_a = (g & 1) * 2;
        const int c_b = c_a + 1;

        auto finish_row = [&](int m, float d0_a, float d0_b, float d1_a, float d1_b) {
            const bool valid_m = (m < M);
            const int64_t row_base = static_cast<int64_t>(valid_m ? m : 0) * K;
            __nv_bfloat16 r_xa0 = valid_m ? __ldg(normed_ptr + row_base + c_a * HS + j_lo) : __float2bfloat16_rn(0.0f);
            __nv_bfloat16 r_xb0 = valid_m ? __ldg(normed_ptr + row_base + c_b * HS + j_lo) : __float2bfloat16_rn(0.0f);
            __nv_bfloat16 r_xa1 = valid_m ? __ldg(normed_ptr + row_base + c_a * HS + j_hi) : __float2bfloat16_rn(0.0f);
            __nv_bfloat16 r_xb1 = valid_m ? __ldg(normed_ptr + row_base + c_b * HS + j_hi) : __float2bfloat16_rn(0.0f);

            float ga0 = 1.0f / (1.0f + __expf(-(d0_a * s0_a)));
            float gb0 = 1.0f / (1.0f + __expf(-(d0_b * s0_b)));
            float ga1 = 1.0f / (1.0f + __expf(-(d1_a * s1_a)));
            float gb1 = 1.0f / (1.0f + __expf(-(d1_b * s1_b)));

            float p0 = ga0 * __bfloat162float(r_xa0) + gb0 * __bfloat162float(r_xb0);
            float p1 = ga1 * __bfloat162float(r_xa1) + gb1 * __bfloat162float(r_xb1);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 1);

            float p0_peer = __shfl_xor_sync(0xffffffffu, p0, 2);
            float p1_peer = __shfl_xor_sync(0xffffffffu, p1, 2);
            if (valid_m && g == 0) {
                __nv_bfloat162 lo2 = __floats2bfloat162_rn(p0 * inv_hc, p0_peer * inv_hc);
                __nv_bfloat162 hi2 = __floats2bfloat162_rn(p1 * inv_hc, p1_peer * inv_hc);
                uint2 pack = make_uint2(*reinterpret_cast<const uint32_t*>(&lo2),
                                        *reinterpret_cast<const uint32_t*>(&hi2));
                *reinterpret_cast<uint2*>(out_ptr + static_cast<int64_t>(m) * HS + j_base) = pack;
            }
        };

        finish_row(groupID, acc0[0], acc0[1], acc1[0], acc1[1]);
        if constexpr (!M_HALF) {
            finish_row(groupID + 8, acc0[2], acc0[3], acc1[2], acc1[3]);
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// 7B-NVFP4. 1-Launch Fused HC K1 (NVFP4) + K2 (NVFP4 Perm, -43.8% K2 bytes!) + Piggyback combine_gate!
// Grid = (160 or 168, 1, 1), Block = (160, 1, 1) -> 100% 1-wave co-resident on 188 SMs!
template <bool M_HALF, bool USE_PDL>
__global__ void __launch_bounds__(160, 2) hc_k1_k2_fused_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ normed_ptr,   // [M, 10240]
    const uint8_t* __restrict__ wd_q_ptr,           // [320, 5120] NVFP4
    const uint8_t* __restrict__ wd_bs_ptr,          // [320, 640]  UE4M3
    const float* __restrict__ wd_gs_ptr,            // [320]       FP32
    const uint8_t* __restrict__ wu_q_ptr,           // [10240, 160] NVFP4 perm
    const uint8_t* __restrict__ wu_bs_ptr,          // [10240, 20]  UE4M3 perm
    const float* __restrict__ wu_gs_ptr,            // [10240]      FP32 perm
    const __nv_bfloat16* __restrict__ inject_w_ptr, // nullptr or [4, 10240]
    float* __restrict__ gate_partials_ptr,          // nullptr or [M, 8, 4]
    __nv_bfloat16* __restrict__ t_act_ptr,          // [M, 320] L2 scratch
    float* __restrict__ ws_ptr,
    int* __restrict__ cnt_ptr,
    int* __restrict__ bar_ptr,                      // [2]: (arrived, epoch)
    __nv_bfloat16* __restrict__ out_ptr,            // [M, 2560]
    int M, int K, int HS, int lowrank, float inv_hc) {

    constexpr int SPLIT_K = 4;
    constexpr int WARPS_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : 16;

    const int pid = blockIdx.x;
    if (pid >= 160) {
        if (inject_w_ptr != nullptr && gate_partials_ptr != nullptr) {
            hc_piggyback_combine_gate_cta<USE_PDL>(
                normed_ptr, inject_w_ptr, gate_partials_ptr, M, K, pid - 160);
        }
        return;
    }
    const int pid_n = pid >> 2;
    const int pid_k = pid & 3;
    const int n_base = pid_n * 8;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const int ks = pid_k * WARPS_K + warp;
    const int k_super = ks << 9;
    const int wq_super = ks << 4;

    const int row_k1 = n_base + groupID;
    const uint4* wq_row = reinterpret_cast<const uint4*>(wd_q_ptr + static_cast<int64_t>(row_k1) * (K >> 1));
    const uint2* bs_row = reinterpret_cast<const uint2*>(wd_bs_ptr + static_cast<int64_t>(row_k1) * (K >> 4));

    uint2 sc8 = ld_cs_u2(bs_row + (ks << 2) + g);
    uint4 qw0 = ld_cs_u4(wq_row + wq_super + 0 + g);
    uint4 qw1 = ld_cs_u4(wq_row + wq_super + 4 + g);

    __shared__ union {
        uint2 sX[WARPS_K][8][M_MAX][4];
        float s_red[WARPS_K][M_MAX][8];
        uint2 sT[5][4][M_MAX][4];
    } smem;

    float acc_k1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    pdl_wait_dev(USE_PDL);

    // ---- Phase 1: K1 Down NVFP4 ----
    {
        uint4 qw2 = ld_cs_u4(wq_row + wq_super + 8 + g);
        uint4 qw3 = ld_cs_u4(wq_row + wq_super + 12 + g);
        uint32_t sc0_bf, sc1_bf;

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 0, lane);
        extract_k512_scales(sc8, 0, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw0, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 128, lane);
        extract_k512_scales(sc8, 1, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw1, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 256, lane);
        extract_k512_scales(sc8, 2, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw2, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], normed_ptr, M, K, k_super + 384, lane);
        extract_k512_scales(sc8, 3, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc_k1, smem.sX[warp], qw3, sc0_bf, sc1_bf, groupID, g);

        constexpr int ELEMS = M_MAX * 8;
        __syncthreads();
        smem.s_red[warp][groupID][g * 2 + 0] = acc_k1[0];
        smem.s_red[warp][groupID][g * 2 + 1] = acc_k1[1];
        if constexpr (!M_HALF) {
            smem.s_red[warp][groupID + 8][g * 2 + 0] = acc_k1[2];
            smem.s_red[warp][groupID + 8][g * 2 + 1] = acc_k1[3];
        }
        __syncthreads();

        float* ws_base = ws_ptr + static_cast<int64_t>(pid_n) * (SPLIT_K * ELEMS);
        float* ws_mine = ws_base + static_cast<int64_t>(pid_k) * ELEMS;
        for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
            const int m = idx >> 3;
            const int nl = idx & 7;
            ws_mine[idx] = smem.s_red[0][m][nl] + smem.s_red[1][m][nl] + smem.s_red[2][m][nl]
                         + smem.s_red[3][m][nl] + smem.s_red[4][m][nl];
        }
        __threadfence();
        __syncthreads();

        __shared__ int s_is_last;
        if (threadIdx.x == 0) {
            int done = atomicAdd(cnt_ptr + pid_n, 1);
            s_is_last = (done == SPLIT_K - 1) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last) {
            for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
                const int m = idx >> 3;
                const int nl = idx & 7;
                float tot = __ldcg(ws_base + 0 * ELEMS + idx)
                          + __ldcg(ws_base + 1 * ELEMS + idx)
                          + __ldcg(ws_base + 2 * ELEMS + idx)
                          + __ldcg(ws_base + 3 * ELEMS + idx);
                float gs = __ldg(wd_gs_ptr + n_base + nl);
                float a = (tot * gs) * inv_hc;
                float act = a / (1.0f + __expf(-a));
                t_act_ptr[static_cast<int64_t>(m) * lowrank + (n_base + nl)] = __float2bfloat16_rn(act);
            }
            __syncthreads();
            if (threadIdx.x == 0) st_global_i32(cnt_ptr + pid_n, 0);
        }
    }

    // Prefetch K2 NVFP4 weights into L2 while waiting at the 160-CTA barrier!
    const int j_base = (pid * 4 + warp) * 4;
    const int jc_base = j_base * 4;
    const int64_t r0 = jc_base + groupID;
    const int64_t r1 = jc_base + 8 + groupID;
    const uint2* w0_u2 = reinterpret_cast<const uint2*>(wu_q_ptr + r0 * (lowrank >> 1));
    const uint2* w1_u2 = reinterpret_cast<const uint2*>(wu_q_ptr + r1 * (lowrank >> 1));
    const uint8_t* bs0 = wu_bs_ptr + r0 * (lowrank >> 4);
    const uint8_t* bs1 = wu_bs_ptr + r1 * (lowrank >> 4);
    if (warp < 4 && g == 0) {
        prefetch_l2(w0_u2);
        prefetch_l2(w1_u2);
        prefetch_l2(bs0);
        prefetch_l2(bs1);
    }

    resident_grid_barrier(bar_ptr + 0, bar_ptr + 1, 160);

    // ---- Phase 2: K2 Up NVFP4 Perm (all 5 warps stage L2-coherent t_act -> warps 0..3 compute K2) ----
    {
        const int tot_u4 = M_MAX * 40;
        for (int idx = threadIdx.x; idx < tot_u4; idx += 160) {
            const int m = idx / 40;
            const int c = idx - m * 40;
            const int k64 = c >> 3;
            const int rem = c & 7;
            const int g_x = rem >> 1;
            const int s_pair = (rem & 1) << 1;
            uint4 tv = (m < M)
                ? __ldcg(reinterpret_cast<const uint4*>(t_act_ptr + static_cast<int64_t>(m) * lowrank) + c)
                : make_uint4(0u, 0u, 0u, 0u);
            smem.sT[k64][s_pair][m][g_x]     = make_uint2(tv.x, tv.y);
            smem.sT[k64][s_pair + 1][m][g_x] = make_uint2(tv.z, tv.w);
        }
        __syncthreads();
    }

    if (warp < 4) {
        uint2 w0_cur = ld_cs_u2(w0_u2 + g);
        uint2 w1_cur = ld_cs_u2(w1_u2 + g);
        uint8_t b0_cur = __ldg(bs0 + g);
        uint8_t b1_cur = __ldg(bs1 + g);
        const float s0_a = __ldg(wu_gs_ptr + jc_base + 2 * g + 0);
        const float s0_b = __ldg(wu_gs_ptr + jc_base + 2 * g + 1);
        const float s1_a = __ldg(wu_gs_ptr + jc_base + 8 + 2 * g + 0);
        const float s1_b = __ldg(wu_gs_ptr + jc_base + 8 + 2 * g + 1);

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int k64 = 0; k64 < 5; ++k64) {
            uint2 w0_nxt = (k64 + 1 < 5) ? ld_cs_u2(w0_u2 + (k64 + 1) * 4 + g) : make_uint2(0u, 0u);
            uint2 w1_nxt = (k64 + 1 < 5) ? ld_cs_u2(w1_u2 + (k64 + 1) * 4 + g) : make_uint2(0u, 0u);
            uint8_t b0_nxt = (k64 + 1 < 5) ? __ldg(bs0 + (k64 + 1) * 4 + g) : 0u;
            uint8_t b1_nxt = (k64 + 1 < 5) ? __ldg(bs1 + (k64 + 1) * 4 + g) : 0u;
            mma_nvfp4_k64_step<1, M_HALF, M_MAX>(acc0, smem.sT[k64], w0_cur, b0_cur, groupID, g);
            mma_nvfp4_k64_step<1, M_HALF, M_MAX>(acc1, smem.sT[k64], w1_cur, b1_cur, groupID, g);
            w0_cur = w0_nxt; w1_cur = w1_nxt;
            b0_cur = b0_nxt; b1_cur = b1_nxt;
        }

        const int j_lo = j_base + (g >> 1);
        const int j_hi = j_base + 2 + (g >> 1);
        const int c_a = (g & 1) * 2;
        const int c_b = c_a + 1;

        auto finish_row = [&](int m, float d0_a, float d0_b, float d1_a, float d1_b) {
            const bool valid_m = (m < M);
            const int64_t row_base = static_cast<int64_t>(valid_m ? m : 0) * K;
            __nv_bfloat16 r_xa0 = valid_m ? __ldg(normed_ptr + row_base + c_a * HS + j_lo) : __float2bfloat16_rn(0.0f);
            __nv_bfloat16 r_xb0 = valid_m ? __ldg(normed_ptr + row_base + c_b * HS + j_lo) : __float2bfloat16_rn(0.0f);
            __nv_bfloat16 r_xa1 = valid_m ? __ldg(normed_ptr + row_base + c_a * HS + j_hi) : __float2bfloat16_rn(0.0f);
            __nv_bfloat16 r_xb1 = valid_m ? __ldg(normed_ptr + row_base + c_b * HS + j_hi) : __float2bfloat16_rn(0.0f);

            float ga0 = 1.0f / (1.0f + __expf(-(d0_a * s0_a)));
            float gb0 = 1.0f / (1.0f + __expf(-(d0_b * s0_b)));
            float ga1 = 1.0f / (1.0f + __expf(-(d1_a * s1_a)));
            float gb1 = 1.0f / (1.0f + __expf(-(d1_b * s1_b)));

            float p0 = ga0 * __bfloat162float(r_xa0) + gb0 * __bfloat162float(r_xb0);
            float p1 = ga1 * __bfloat162float(r_xa1) + gb1 * __bfloat162float(r_xb1);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 1);

            float p0_peer = __shfl_xor_sync(0xffffffffu, p0, 2);
            float p1_peer = __shfl_xor_sync(0xffffffffu, p1, 2);
            if (valid_m && g == 0) {
                __nv_bfloat162 lo2 = __floats2bfloat162_rn(p0 * inv_hc, p0_peer * inv_hc);
                __nv_bfloat162 hi2 = __floats2bfloat162_rn(p1 * inv_hc, p1_peer * inv_hc);
                uint2 pack = make_uint2(*reinterpret_cast<const uint32_t*>(&lo2),
                                        *reinterpret_cast<const uint32_t*>(&hi2));
                *reinterpret_cast<uint2*>(out_ptr + static_cast<int64_t>(m) * HS + j_base) = pack;
            }
        };

        finish_row(groupID, acc0[0], acc0[1], acc1[0], acc1[1]);
        if constexpr (!M_HALF) {
            finish_row(groupID + 8, acc0[2], acc0[3], acc1[2], acc1[3]);
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// 7C. HC K2 Up NVFP4 Perm (160 CTAs, 4.50 bpp, coalesced K=64 uint2 sectors)
template <int MTILES, bool M_HALF, int WARPS_PER_CTA, bool T_RAW_F32, bool USE_PDL>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, (MTILES >= 2 ? 2 : 4)) hc_k2_up_nvfp4_perm_kernel(
    const __nv_bfloat16* __restrict__ normed_ptr,
    const uint8_t* __restrict__ wq_ptr,             // [10240, 160]
    const uint8_t* __restrict__ bs_ptr,             // [10240, 20]
    const float* __restrict__ gs_ptr,               // [10240]
    const void* __restrict__ t_in_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int M, int K, int HS, int lowrank, float inv_hc) {

    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const int j_base = (blockIdx.x * WARPS_PER_CTA + warp) * 4;
    if (j_base >= HS) return;
    const int jc_base = j_base * 4;

    const int64_t r0 = jc_base + groupID;
    const int64_t r1 = jc_base + 8 + groupID;
    const uint2* w0_u2 = reinterpret_cast<const uint2*>(wq_ptr + r0 * (lowrank >> 1));
    const uint2* w1_u2 = reinterpret_cast<const uint2*>(wq_ptr + r1 * (lowrank >> 1));
    const uint8_t* bs0 = bs_ptr + r0 * (lowrank >> 4);
    const uint8_t* bs1 = bs_ptr + r1 * (lowrank >> 4);

    uint2 w0_cur = ld_cs_u2(w0_u2 + g);
    uint2 w1_cur = ld_cs_u2(w1_u2 + g);
    uint8_t b0_cur = __ldg(bs0 + g);
    uint8_t b1_cur = __ldg(bs1 + g);

    const float s0_a = __ldg(gs_ptr + jc_base + 2 * g + 0);
    const float s0_b = __ldg(gs_ptr + jc_base + 2 * g + 1);
    const float s1_a = __ldg(gs_ptr + jc_base + 8 + 2 * g + 0);
    const float s1_b = __ldg(gs_ptr + jc_base + 8 + 2 * g + 1);

    __shared__ uint2 sT[5][4][M_MAX][4];

    float acc0[MTILES * 4];
    float acc1[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    pdl_wait_dev(USE_PDL);

    {
        const int tot_u4 = M_MAX * 40;
        for (int idx = threadIdx.x; idx < tot_u4; idx += WARPS_PER_CTA * 32) {
            const int m = idx / 40;
            const int c = idx - m * 40;
            const int k64 = c >> 3;
            const int rem = c & 7;
            const int g_x = rem >> 1;
            const int s_pair = (rem & 1) << 1;
            uint4 tv = make_uint4(0u, 0u, 0u, 0u);
            if (m < M) {
                if constexpr (T_RAW_F32) {
                    const float4* row_f4 = reinterpret_cast<const float4*>(
                        reinterpret_cast<const float*>(t_in_ptr) + static_cast<int64_t>(m) * lowrank);
                    float4 f0 = __ldg(row_f4 + c * 2 + 0);
                    float4 f1 = __ldg(row_f4 + c * 2 + 1);
                    auto silu_sc = [&](float v) -> float {
                        float a = v * inv_hc;
                        return a / (1.0f + __expf(-a));
                    };
                    __nv_bfloat162 b0 = __floats2bfloat162_rn(silu_sc(f0.x), silu_sc(f0.y));
                    __nv_bfloat162 b1 = __floats2bfloat162_rn(silu_sc(f0.z), silu_sc(f0.w));
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(silu_sc(f1.x), silu_sc(f1.y));
                    __nv_bfloat162 b3 = __floats2bfloat162_rn(silu_sc(f1.z), silu_sc(f1.w));
                    tv = make_uint4(*reinterpret_cast<const uint32_t*>(&b0),
                                    *reinterpret_cast<const uint32_t*>(&b1),
                                    *reinterpret_cast<const uint32_t*>(&b2),
                                    *reinterpret_cast<const uint32_t*>(&b3));
                } else {
                    tv = __ldg(reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __nv_bfloat16*>(t_in_ptr) + static_cast<int64_t>(m) * lowrank) + c);
                }
            }
            sT[k64][s_pair][m][g_x]     = make_uint2(tv.x, tv.y);
            sT[k64][s_pair + 1][m][g_x] = make_uint2(tv.z, tv.w);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int k64 = 0; k64 < 5; ++k64) {
        uint2 w0_nxt = (k64 + 1 < 5) ? ld_cs_u2(w0_u2 + (k64 + 1) * 4 + g) : make_uint2(0u, 0u);
        uint2 w1_nxt = (k64 + 1 < 5) ? ld_cs_u2(w1_u2 + (k64 + 1) * 4 + g) : make_uint2(0u, 0u);
        uint8_t b0_nxt = (k64 + 1 < 5) ? __ldg(bs0 + (k64 + 1) * 4 + g) : 0u;
        uint8_t b1_nxt = (k64 + 1 < 5) ? __ldg(bs1 + (k64 + 1) * 4 + g) : 0u;
        mma_nvfp4_k64_step<MTILES, M_HALF, M_MAX>(acc0, sT[k64], w0_cur, b0_cur, groupID, g);
        mma_nvfp4_k64_step<MTILES, M_HALF, M_MAX>(acc1, sT[k64], w1_cur, b1_cur, groupID, g);
        w0_cur = w0_nxt; w1_cur = w1_nxt;
        b0_cur = b0_nxt; b1_cur = b1_nxt;
    }

    const int j_lo = j_base + (g >> 1);
    const int j_hi = j_base + 2 + (g >> 1);
    const int c_a = (g & 1) * 2;
    const int c_b = c_a + 1;

    auto finish_row = [&](int m, float d0_a, float d0_b, float d1_a, float d1_b) {
        const bool valid_m = (m < M);
        const int64_t row_base = static_cast<int64_t>(valid_m ? m : 0) * K;
        __nv_bfloat16 r_xa0 = valid_m ? __ldg(normed_ptr + row_base + c_a * HS + j_lo) : __float2bfloat16_rn(0.0f);
        __nv_bfloat16 r_xb0 = valid_m ? __ldg(normed_ptr + row_base + c_b * HS + j_lo) : __float2bfloat16_rn(0.0f);
        __nv_bfloat16 r_xa1 = valid_m ? __ldg(normed_ptr + row_base + c_a * HS + j_hi) : __float2bfloat16_rn(0.0f);
        __nv_bfloat16 r_xb1 = valid_m ? __ldg(normed_ptr + row_base + c_b * HS + j_hi) : __float2bfloat16_rn(0.0f);

        float ga0 = 1.0f / (1.0f + __expf(-(d0_a * s0_a)));
        float gb0 = 1.0f / (1.0f + __expf(-(d0_b * s0_b)));
        float ga1 = 1.0f / (1.0f + __expf(-(d1_a * s1_a)));
        float gb1 = 1.0f / (1.0f + __expf(-(d1_b * s1_b)));

        float p0 = ga0 * __bfloat162float(r_xa0) + gb0 * __bfloat162float(r_xb0);
        float p1 = ga1 * __bfloat162float(r_xa1) + gb1 * __bfloat162float(r_xb1);
        p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
        p1 += __shfl_xor_sync(0xffffffffu, p1, 1);

        float p0_peer = __shfl_xor_sync(0xffffffffu, p0, 2);
        float p1_peer = __shfl_xor_sync(0xffffffffu, p1, 2);
        if (valid_m && g == 0) {
            __nv_bfloat162 lo2 = __floats2bfloat162_rn(p0 * inv_hc, p0_peer * inv_hc);
            __nv_bfloat162 hi2 = __floats2bfloat162_rn(p1 * inv_hc, p1_peer * inv_hc);
            uint2 pack = make_uint2(*reinterpret_cast<const uint32_t*>(&lo2),
                                    *reinterpret_cast<const uint32_t*>(&hi2));
            *reinterpret_cast<uint2*>(out_ptr + static_cast<int64_t>(m) * HS + j_base) = pack;
        }
    };

    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        finish_row(mr, acc0[mt * 4 + 0], acc0[mt * 4 + 1], acc1[mt * 4 + 0], acc1[mt * 4 + 1]);
        if constexpr (!M_HALF) {
            finish_row(mr + 8, acc0[mt * 4 + 2], acc0[mt * 4 + 3], acc1[mt * 4 + 2], acc1[mt * 4 + 3]);
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// 7D-1. Shared Expert Fused gate_up (MXFP6 E2M3) + exact BF16 SiLU*mul + piggyback sgate
template <int MTILES, bool M_HALF, bool USE_PDL>
__global__ void __launch_bounds__(160, (MTILES >= 2 ? 2 : 4)) shared_gate_up_mxfp6_silu_sgate_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,        // [M, 2560]
    const uint8_t* __restrict__ wq4_ptr,            // [2*I, 1280]
    const uint8_t* __restrict__ wq2_ptr,            // [2*I, 640]
    const uint8_t* __restrict__ sf_ptr,             // [2*I, 80] UE8M0
    const __nv_bfloat16* __restrict__ sgate_w_ptr,  // [2560] bf16 or nullptr
    __nv_bfloat16* __restrict__ mid_out_ptr,        // [M, I] bf16
    float* __restrict__ sgate_out_ptr,              // [M] fp32 or nullptr
    int M, int I, int K) {

    constexpr int WARPS_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid = blockIdx.x;
    const int num_n_ctas = I >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (pid == num_n_ctas) {
        if (sgate_w_ptr == nullptr || sgate_out_ptr == nullptr) return;
        const int tid_all = threadIdx.x;
        const uint4* sw_u4 = reinterpret_cast<const uint4*>(sgate_w_ptr);
        uint4 w0 = __ldg(sw_u4 + tid_all);
        uint4 w1 = __ldg(sw_u4 + tid_all + 160);
        pdl_wait_dev(USE_PDL);
        __shared__ float s_sg[M_MAX][WARPS_K];
        for (int m = 0; m < M; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K);
            float d = dot8_bf16x2_f32(w0.x, w0.y, w0.z, w0.w, __ldg(xm + tid_all))
                    + dot8_bf16x2_f32(w1.x, w1.y, w1.z, w1.w, __ldg(xm + tid_all + 160));
            d += __shfl_xor_sync(0xffffffffu, d, 16);
            d += __shfl_xor_sync(0xffffffffu, d, 8);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (lane == 0) s_sg[m][warp] = d;
        }
        __syncthreads();
        if (tid_all < M) {
            float tot = s_sg[tid_all][0] + s_sg[tid_all][1] + s_sg[tid_all][2]
                      + s_sg[tid_all][3] + s_sg[tid_all][4];
            sgate_out_ptr[tid_all] = 1.0f / (1.0f + expf(-tot));
        }
        // Note: do NOT call pdl_trigger_dev() from early-exiting piggyback CTA 160;
        // CTAs 0..159 trigger PDL at Phase 2 end after resident_grid_barrier(160).
        return;
    }

    const int n_base = pid * 8;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const int64_t rg = n_base + groupID;
    const int64_t ru = I + n_base + groupID;
    const uint2* wg_q4 = reinterpret_cast<const uint2*>(wq4_ptr + rg * (K >> 1));
    const uint2* wu_q4 = reinterpret_cast<const uint2*>(wq4_ptr + ru * (K >> 1));
    const uint32_t* wg_q2 = reinterpret_cast<const uint32_t*>(wq2_ptr + rg * (K >> 2));
    const uint32_t* wu_q2 = reinterpret_cast<const uint32_t*>(wq2_ptr + ru * (K >> 2));
    const uint16_t* wg_sf = reinterpret_cast<const uint16_t*>(sf_ptr + rg * (K >> 5));
    const uint16_t* wu_sf = reinterpret_cast<const uint16_t*>(sf_ptr + ru * (K >> 5));

    const int k64_total = K >> 6;
    const int k64_begin = warp * (k64_total / WARPS_K);
    const int k64_end = k64_begin + (k64_total / WARPS_K);

    uint2 q4g_cur = ld_cs_u2(wg_q4 + k64_begin * 4 + g);
    uint2 q4u_cur = ld_cs_u2(wu_q4 + k64_begin * 4 + g);
    uint32_t q2g_cur = ld_cs_u32(wg_q2 + k64_begin * 4 + g);
    uint32_t q2u_cur = ld_cs_u32(wu_q2 + k64_begin * 4 + g);
    uint16_t sfg_cur = (g == 0) ? __ldg(wg_sf + k64_begin) : 0u;
    uint16_t sfu_cur = (g == 0) ? __ldg(wu_sf + k64_begin) : 0u;

    __shared__ union {
        struct {
            uint32_t fp8[WARPS_K][2][2][M_MAX][4];
            uint8_t sf[WARPS_K][2][M_MAX];
        } x;
        struct {
            float g[WARPS_K][M_MAX][8];
            float u[WARPS_K][M_MAX][8];
        } r;
    } smem;

    float acc_g[MTILES * 4];
    float acc_u[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    pdl_wait_dev(USE_PDL);

    #pragma unroll 1
    for (int k64 = k64_begin; k64 < k64_end; ++k64) {
        uint2 q4g_n = make_uint2(0u, 0u), q4u_n = make_uint2(0u, 0u);
        uint32_t q2g_n = 0u, q2u_n = 0u;
        uint16_t sfg_n = 0u, sfu_n = 0u;
        if (k64 + 1 < k64_end) {
            const int kn = k64 + 1;
            q4g_n = ld_cs_u2(wg_q4 + kn * 4 + g);
            q4u_n = ld_cs_u2(wu_q4 + kn * 4 + g);
            q2g_n = ld_cs_u32(wg_q2 + kn * 4 + g);
            q2u_n = ld_cs_u32(wu_q2 + kn * 4 + g);
            if (g == 0) {
                sfg_n = __ldg(wg_sf + kn);
                sfu_n = __ldg(wu_sf + kn);
            }
        }
        stage_x_k64_mxfp8_warp<M_MAX>(smem.x.fp8[warp], smem.x.sf[warp], x_ptr, M, K, k64 << 6, lane);
        mma_mxfp6_k64_step<MTILES, M_HALF, M_MAX>(acc_g, smem.x.fp8[warp], smem.x.sf[warp], q4g_cur, q2g_cur, sfg_cur, groupID, g);
        mma_mxfp6_k64_step<MTILES, M_HALF, M_MAX>(acc_u, smem.x.fp8[warp], smem.x.sf[warp], q4u_cur, q2u_cur, sfu_cur, groupID, g);
        q4g_cur = q4g_n; q4u_cur = q4u_n;
        q2g_cur = q2g_n; q2u_cur = q2u_n;
        sfg_cur = sfg_n; sfu_cur = sfu_n;
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        smem.r.g[warp][mr][g * 2 + 0] = acc_g[mt * 4 + 0];
        smem.r.g[warp][mr][g * 2 + 1] = acc_g[mt * 4 + 1];
        smem.r.u[warp][mr][g * 2 + 0] = acc_u[mt * 4 + 0];
        smem.r.u[warp][mr][g * 2 + 1] = acc_u[mt * 4 + 1];
        if constexpr (!M_HALF) {
            smem.r.g[warp][mr + 8][g * 2 + 0] = acc_g[mt * 4 + 2];
            smem.r.g[warp][mr + 8][g * 2 + 1] = acc_g[mt * 4 + 3];
            smem.r.u[warp][mr + 8][g * 2 + 0] = acc_u[mt * 4 + 2];
            smem.r.u[warp][mr + 8][g * 2 + 1] = acc_u[mt * 4 + 3];
        }
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
        const int m = idx >> 3;
        const int nl = idx & 7;
        float gv = smem.r.g[0][m][nl] + smem.r.g[1][m][nl] + smem.r.g[2][m][nl] + smem.r.g[3][m][nl] + smem.r.g[4][m][nl];
        float uv = smem.r.u[0][m][nl] + smem.r.u[1][m][nl] + smem.r.u[2][m][nl] + smem.r.u[3][m][nl] + smem.r.u[4][m][nl];
        float g_bf = __bfloat162float(__float2bfloat16_rn(gv));
        float u_bf = __bfloat162float(__float2bfloat16_rn(uv));
        float mid = (g_bf / (1.0f + expf(-g_bf))) * u_bf;
        mid_out_ptr[static_cast<int64_t>(m) * I + (n_base + nl)] = __float2bfloat16_rn(mid);
    }
    pdl_finish_cta<USE_PDL>();
}

// 7D-2. Zero-Atomic MXFP6 GEMV (for Shared Expert down_proj [2560, 640]: 160 CTAs = 1 WAVE!)
template <int N_TILES, int WARPS_K, int MTILES, bool M_HALF, bool USE_PDL>
__global__ void __launch_bounds__(WARPS_K * 32, (MTILES >= 2 ? 2 : 4)) mxfp6_gemv_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ wq4_ptr,
    const uint8_t* __restrict__ wq2_ptr,
    const uint8_t* __restrict__ sf_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    __nv_bfloat16* __restrict__ y2_ptr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_ym, int64_t stride_y2m, int split_n) {

    constexpr int BLOCK_N = N_TILES * 8;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid_n = blockIdx.x;
    const int n_base = pid_n * BLOCK_N;
    if (n_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const int k64_total = K >> 6;
    const uint2* w_q4[N_TILES];
    const uint32_t* w_q2[N_TILES];
    const uint16_t* w_sf[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int r = n_base + nt * 8 + groupID;
        if (r >= N) r = N - 1;
        w_q4[nt] = reinterpret_cast<const uint2*>(wq4_ptr + static_cast<int64_t>(r) * (K >> 1));
        w_q2[nt] = reinterpret_cast<const uint32_t*>(wq2_ptr + static_cast<int64_t>(r) * (K >> 2));
        w_sf[nt] = reinterpret_cast<const uint16_t*>(sf_ptr + static_cast<int64_t>(r) * (K >> 5));
    }

    uint2 q4_cur[N_TILES];
    uint32_t q2_cur[N_TILES];
    uint16_t sf_cur[N_TILES];
    if (warp < k64_total) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            q4_cur[nt] = ld_cs_u2(w_q4[nt] + warp * 4 + g);
            q2_cur[nt] = ld_cs_u32(w_q2[nt] + warp * 4 + g);
            sf_cur[nt] = (g == 0) ? __ldg(w_sf[nt] + warp) : 0u;
        }
    }

    __shared__ union {
        struct {
            uint32_t fp8[WARPS_K][2][2][M_MAX][4];
            uint8_t sf[WARPS_K][2][M_MAX];
        } x;
        float s_red[WARPS_K][M_MAX][BLOCK_N];
    } smem;

    float acc[N_TILES][MTILES * 4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        #pragma unroll
        for (int i = 0; i < MTILES * 4; ++i) acc[nt][i] = 0.0f;
    }

    pdl_wait_dev(USE_PDL);

    #pragma unroll 1
    for (int k64 = warp; k64 < k64_total; k64 += WARPS_K) {
        uint2 q4_n[N_TILES];
        uint32_t q2_n[N_TILES];
        uint16_t sf_n[N_TILES];
        if (k64 + WARPS_K < k64_total) {
            const int kn = k64 + WARPS_K;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                q4_n[nt] = ld_cs_u2(w_q4[nt] + kn * 4 + g);
                q2_n[nt] = ld_cs_u32(w_q2[nt] + kn * 4 + g);
                sf_n[nt] = (g == 0) ? __ldg(w_sf[nt] + kn) : 0u;
            }
        }
        stage_x_k64_mxfp8_warp<M_MAX>(smem.x.fp8[warp], smem.x.sf[warp], x_ptr, M, stride_xm, k64 << 6, lane);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            mma_mxfp6_k64_step<MTILES, M_HALF, M_MAX>(acc[nt], smem.x.fp8[warp], smem.x.sf[warp], q4_cur[nt], q2_cur[nt], sf_cur[nt], groupID, g);
        }
        if (k64 + WARPS_K < k64_total) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                q4_cur[nt] = q4_n[nt];
                q2_cur[nt] = q2_n[nt];
                sf_cur[nt] = sf_n[nt];
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int n0 = nt * 8 + g * 2;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            smem.s_red[warp][mr][n0 + 0] = acc[nt][mt * 4 + 0];
            smem.s_red[warp][mr][n0 + 1] = acc[nt][mt * 4 + 1];
            if constexpr (!M_HALF) {
                smem.s_red[warp][mr + 8][n0 + 0] = acc[nt][mt * 4 + 2];
                smem.s_red[warp][mr + 8][n0 + 1] = acc[nt][mt * 4 + 3];
            }
        }
    }
    __syncthreads();

    const int tot = M * BLOCK_N;
    for (int idx = threadIdx.x; idx < tot; idx += WARPS_K * 32) {
        const int m = idx / BLOCK_N;
        const int nl = idx - m * BLOCK_N;
        const int n = n_base + nl;
        if (n < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_K; ++w) sum += smem.s_red[w][m][nl];
            store_y_bf16(y_ptr, y2_ptr, m, n, split_n, stride_ym, stride_y2m,
                         __float2bfloat16_rn(sum));
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// 7E-1. Shared Expert Fused gate_up (NVFP4 4.50 bpp) + exact BF16 SiLU*mul + piggyback sgate
template <int MTILES, bool M_HALF, bool PER_CHANNEL, bool USE_PDL>
__global__ void __launch_bounds__(160, 2) shared_gate_up_nvfp4_silu_sgate_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,        // [M, 2560]
    const uint8_t* __restrict__ wq_ptr,             // [2*I, 1280]
    const uint8_t* __restrict__ bs_ptr,             // [2*I, 160]
    const float* __restrict__ gs_ptr,               // [2*I] or [1]
    const __nv_bfloat16* __restrict__ sgate_w_ptr,
    __nv_bfloat16* __restrict__ mid_out_ptr,
    float* __restrict__ sgate_out_ptr,
    int M, int I, int K) {

    constexpr int WARPS_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid = blockIdx.x;
    const int num_n_ctas = I >> 3;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (pid == num_n_ctas) {
        if (sgate_w_ptr == nullptr || sgate_out_ptr == nullptr) return;
        const int tid_all = threadIdx.x;
        const uint4* sw_u4 = reinterpret_cast<const uint4*>(sgate_w_ptr);
        uint4 w0 = __ldg(sw_u4 + tid_all);
        uint4 w1 = __ldg(sw_u4 + tid_all + 160);
        pdl_wait_dev(USE_PDL);
        __shared__ float s_sg[M_MAX][WARPS_K];
        for (int m = 0; m < M; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K);
            float d = dot8_bf16x2_f32(w0.x, w0.y, w0.z, w0.w, __ldg(xm + tid_all))
                    + dot8_bf16x2_f32(w1.x, w1.y, w1.z, w1.w, __ldg(xm + tid_all + 160));
            d += __shfl_xor_sync(0xffffffffu, d, 16);
            d += __shfl_xor_sync(0xffffffffu, d, 8);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (lane == 0) s_sg[m][warp] = d;
        }
        __syncthreads();
        if (tid_all < M) {
            float tot = s_sg[tid_all][0] + s_sg[tid_all][1] + s_sg[tid_all][2]
                      + s_sg[tid_all][3] + s_sg[tid_all][4];
            sgate_out_ptr[tid_all] = 1.0f / (1.0f + expf(-tot));
        }
        // Note: do NOT call pdl_trigger_dev() from early-exiting piggyback CTA 160;
        // CTAs 0..159 trigger PDL at Phase 2 end after resident_grid_barrier(160).
        return;
    }

    const int n_base = pid * 8;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const int64_t rg = n_base + groupID;
    const int64_t ru = I + n_base + groupID;
    const uint4* wg_q = reinterpret_cast<const uint4*>(wq_ptr + rg * (K >> 1));
    const uint4* wu_q = reinterpret_cast<const uint4*>(wq_ptr + ru * (K >> 1));
    const uint2* wg_b = reinterpret_cast<const uint2*>(bs_ptr + rg * (K >> 4));
    const uint2* wu_b = reinterpret_cast<const uint2*>(bs_ptr + ru * (K >> 4));

    const int ks = warp;  // K=2560 = 5 * 512 -> 1 K512/warp!
    const int k_super = ks << 9;
    const int wq_super = ks << 4;

    uint2 sc_g = ld_cs_u2(wg_b + (ks << 2) + g);
    uint2 sc_u = ld_cs_u2(wu_b + (ks << 2) + g);
    uint4 wg0 = ld_cs_u4(wg_q + wq_super + 0 + g);
    uint4 wu0 = ld_cs_u4(wu_q + wq_super + 0 + g);

    __shared__ union {
        uint2 sX[WARPS_K][8][M_MAX][4];
        struct {
            float g[WARPS_K][M_MAX][8];
            float u[WARPS_K][M_MAX][8];
        } r;
    } smem;

    float acc_g[MTILES * 4];
    float acc_u[MTILES * 4];
    #pragma unroll
    for (int i = 0; i < MTILES * 4; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

    pdl_wait_dev(USE_PDL);

    #pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        uint4 wg_n = (c + 1 < 4) ? ld_cs_u4(wg_q + wq_super + ((c + 1) << 2) + g) : make_uint4(0u, 0u, 0u, 0u);
        uint4 wu_n = (c + 1 < 4) ? ld_cs_u4(wu_q + wq_super + ((c + 1) << 2) + g) : make_uint4(0u, 0u, 0u, 0u);
        stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, K, k_super + (c << 7), lane);
        uint32_t sc_g_pair = extract_k512_scale_pair_bf(sc_g, c, g);
        mma_nvfp4_k128_step_pair<MTILES, M_HALF, M_MAX>(acc_g, smem.sX[warp], wg0, sc_g_pair, groupID, g);
        uint32_t sc_u_pair = extract_k512_scale_pair_bf(sc_u, c, g);
        mma_nvfp4_k128_step_pair<MTILES, M_HALF, M_MAX>(acc_u, smem.sX[warp], wu0, sc_u_pair, groupID, g);
        wg0 = wg_n; wu0 = wu_n;
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
        const int mr = mt * 16 + groupID;
        smem.r.g[warp][mr][g * 2 + 0] = acc_g[mt * 4 + 0];
        smem.r.g[warp][mr][g * 2 + 1] = acc_g[mt * 4 + 1];
        smem.r.u[warp][mr][g * 2 + 0] = acc_u[mt * 4 + 0];
        smem.r.u[warp][mr][g * 2 + 1] = acc_u[mt * 4 + 1];
        if constexpr (!M_HALF) {
            smem.r.g[warp][mr + 8][g * 2 + 0] = acc_g[mt * 4 + 2];
            smem.r.g[warp][mr + 8][g * 2 + 1] = acc_g[mt * 4 + 3];
            smem.r.u[warp][mr + 8][g * 2 + 0] = acc_u[mt * 4 + 2];
            smem.r.u[warp][mr + 8][g * 2 + 1] = acc_u[mt * 4 + 3];
        }
    }
    __syncthreads();

    const float g_scalar = PER_CHANNEL ? 1.0f : __ldg(gs_ptr);
    for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
        const int m = idx >> 3;
        const int nl = idx & 7;
        float gv = smem.r.g[0][m][nl] + smem.r.g[1][m][nl] + smem.r.g[2][m][nl] + smem.r.g[3][m][nl] + smem.r.g[4][m][nl];
        float uv = smem.r.u[0][m][nl] + smem.r.u[1][m][nl] + smem.r.u[2][m][nl] + smem.r.u[3][m][nl] + smem.r.u[4][m][nl];
        float sg = PER_CHANNEL ? __ldg(gs_ptr + n_base + nl) : g_scalar;
        float su = PER_CHANNEL ? __ldg(gs_ptr + I + n_base + nl) : g_scalar;
        float g_bf = __bfloat162float(__float2bfloat16_rn(gv * sg));
        float u_bf = __bfloat162float(__float2bfloat16_rn(uv * su));
        float mid = (g_bf / (1.0f + expf(-g_bf))) * u_bf;
        mid_out_ptr[static_cast<int64_t>(m) * I + (n_base + nl)] = __float2bfloat16_rn(mid);
    }
    pdl_finish_cta<USE_PDL>();
}

// 7E-2. Zero-Atomic NVFP4 K=64-aligned GEMV (for Shared Expert down_proj [2560, 640]: 160 CTAs!)
template <int N_TILES, int WARPS_K, int MTILES, bool M_HALF, bool PER_CHANNEL, bool USE_PDL>
__global__ void __launch_bounds__(WARPS_K * 32, (MTILES >= 2 ? 2 : 4)) nvfp4_gemv_k64_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ wq_ptr,
    const uint8_t* __restrict__ bs_ptr,
    const float* __restrict__ gs_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_qn, int64_t stride_sn, int64_t stride_ym) {

    constexpr int BLOCK_N = N_TILES * 8;
    constexpr int M_MAX = M_HALF ? 8 : (MTILES * 16);

    const int pid_n = blockIdx.x;
    const int n_base = pid_n * BLOCK_N;
    if (n_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const int k64_total = K >> 6;
    const uint2* w_u2[N_TILES];
    const uint8_t* b_ptr[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int r = n_base + nt * 8 + groupID;
        if (r >= N) r = N - 1;
        w_u2[nt] = reinterpret_cast<const uint2*>(wq_ptr + static_cast<int64_t>(r) * stride_qn);
        b_ptr[nt] = bs_ptr + static_cast<int64_t>(r) * stride_sn;
    }

    uint2 w_cur[N_TILES];
    uint8_t bs_cur[N_TILES];
    if (warp < k64_total) {
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            w_cur[nt] = ld_cs_u2(w_u2[nt] + warp * 4 + g);
            bs_cur[nt] = __ldg(b_ptr[nt] + warp * 4 + g);
        }
    }

    __shared__ union {
        uint2 sX[WARPS_K][4][M_MAX][4];
        float s_red[WARPS_K][M_MAX][BLOCK_N];
    } smem;

    float acc[N_TILES][MTILES * 4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        #pragma unroll
        for (int i = 0; i < MTILES * 4; ++i) acc[nt][i] = 0.0f;
    }

    pdl_wait_dev(USE_PDL);

    #pragma unroll 1
    for (int k64 = warp; k64 < k64_total; k64 += WARPS_K) {
        uint2 w_n[N_TILES];
        uint8_t bs_n[N_TILES];
        if (k64 + WARPS_K < k64_total) {
            const int kn = k64 + WARPS_K;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                w_n[nt] = ld_cs_u2(w_u2[nt] + kn * 4 + g);
                bs_n[nt] = __ldg(b_ptr[nt] + kn * 4 + g);
            }
        }
        stage_x_k64_warp<M_MAX>(smem.sX[warp], x_ptr, M, stride_xm, k64 << 6, lane);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            mma_nvfp4_k64_step<MTILES, M_HALF, M_MAX>(acc[nt], smem.sX[warp], w_cur[nt], bs_cur[nt], groupID, g);
        }
        if (k64 + WARPS_K < k64_total) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) { w_cur[nt] = w_n[nt]; bs_cur[nt] = bs_n[nt]; }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int n0 = nt * 8 + g * 2;
        #pragma unroll
        for (int mt = 0; mt < MTILES; ++mt) {
            const int mr = mt * 16 + groupID;
            smem.s_red[warp][mr][n0 + 0] = acc[nt][mt * 4 + 0];
            smem.s_red[warp][mr][n0 + 1] = acc[nt][mt * 4 + 1];
            if constexpr (!M_HALF) {
                smem.s_red[warp][mr + 8][n0 + 0] = acc[nt][mt * 4 + 2];
                smem.s_red[warp][mr + 8][n0 + 1] = acc[nt][mt * 4 + 3];
            }
        }
    }
    __syncthreads();

    const float g_scalar = PER_CHANNEL ? 1.0f : __ldg(gs_ptr);
    const int tot = M * BLOCK_N;
    for (int idx = threadIdx.x; idx < tot; idx += WARPS_K * 32) {
        const int m = idx / BLOCK_N;
        const int nl = idx - m * BLOCK_N;
        const int n = n_base + nl;
        if (n < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS_K; ++w) sum += smem.s_red[w][m][nl];
            const float gs = PER_CHANNEL ? __ldg(gs_ptr + n) : g_scalar;
            y_ptr[static_cast<int64_t>(m) * stride_ym + n] = __float2bfloat16_rn(sum * gs);
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// 7E-3. 1-Launch b12x Resident 160-CTA NVFP4 Shared Expert (gate_up + exact BF16 SiLU + sgate + down)
// Grid = (160 or 161, 1, 1), Block = (160, 1, 1) -> 100% 1-wave co-resident on 188 SMs!
// Phase 1: 80 N-tiles x 2 K-splits = 160 CTAs (2x SM utilization vs 81-CTA!), CTA 160 computes sgate.
// Phase 2: 160 CTAs x 16 rows = 2560 down_proj reading L2-hot mid[M, 640] via __ldcg!
// Eliminates 48 kernel launches/step + mid DRAM traffic + SM underutilization!
template <bool M_HALF, bool PER_CHANNEL, bool USE_PDL>
__global__ void __launch_bounds__(160, 2) se_fused_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,        // [M, 2560]
    const uint8_t* __restrict__ gu_wq_ptr,          // [1280, 1280] NVFP4
    const uint8_t* __restrict__ gu_bs_ptr,          // [1280, 160]  UE4M3
    const float* __restrict__ gu_gs_ptr,            // [1280] or [1]
    const uint8_t* __restrict__ dn_wq_ptr,          // [2560, 320]  NVFP4
    const uint8_t* __restrict__ dn_bs_ptr,          // [2560, 40]   UE4M3
    const float* __restrict__ dn_gs_ptr,            // [2560] or [1]
    const __nv_bfloat16* __restrict__ sgate_w_ptr,  // nullptr or [2560]
    __nv_bfloat16* __restrict__ mid_ptr,            // [M, 640] L2 scratch
    float* __restrict__ ws_ptr,                     // [80 * 4 * M_MAX * 8] L2 scratch
    int* __restrict__ cnt_ptr,                      // [80] zero-init
    int* __restrict__ bar_ptr,                      // [2] (arrived, epoch)
    __nv_bfloat16* __restrict__ out_ptr,            // [M, 2560]
    float* __restrict__ sgate_out_ptr,              // nullptr or [M]
    int M, int I, int K) {

    constexpr int WARPS_K = 5;
    constexpr int M_MAX = M_HALF ? 8 : 16;

    const int pid = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // Piggyback CTA 160: shared_expert_gate sigmoid (exits before barrier!)
    if (pid == 160) {
        if (sgate_w_ptr == nullptr || sgate_out_ptr == nullptr) return;
        const int tid_all = threadIdx.x;
        const uint4* sw_u4 = reinterpret_cast<const uint4*>(sgate_w_ptr);
        uint4 w0 = __ldg(sw_u4 + tid_all);
        uint4 w1 = __ldg(sw_u4 + tid_all + 160);
        pdl_wait_dev(USE_PDL);
        __shared__ float s_sg[M_MAX][WARPS_K];
        for (int m = 0; m < M; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * K);
            float d = dot8_bf16x2_f32(w0.x, w0.y, w0.z, w0.w, __ldg(xm + tid_all))
                    + dot8_bf16x2_f32(w1.x, w1.y, w1.z, w1.w, __ldg(xm + tid_all + 160));
            d += __shfl_xor_sync(0xffffffffu, d, 16);
            d += __shfl_xor_sync(0xffffffffu, d, 8);
            d += __shfl_xor_sync(0xffffffffu, d, 4);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (lane == 0) s_sg[m][warp] = d;
        }
        __syncthreads();
        if (tid_all < M) {
            float tot = s_sg[tid_all][0] + s_sg[tid_all][1] + s_sg[tid_all][2]
                      + s_sg[tid_all][3] + s_sg[tid_all][4];
            sgate_out_ptr[tid_all] = 1.0f / (1.0f + expf(-tot));
        }
        // Note: do NOT call pdl_trigger_dev() from early-exiting piggyback CTA 160;
        // CTAs 0..159 trigger PDL at Phase 2 end after resident_grid_barrier(160).
        return;
    }

    const int pid_n = pid >> 1;  // 0..79 (8 pairs/CTA -> I=640)
    const int pid_k = pid & 1;   // 0..1  (2 K-splits of 1280)
    const int n_base = pid_n * 8;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    const int64_t rg = n_base + groupID;
    const int64_t ru = I + n_base + groupID;
    const uint4* wg_q = reinterpret_cast<const uint4*>(gu_wq_ptr + rg * (K >> 1));
    const uint4* wu_q = reinterpret_cast<const uint4*>(gu_wq_ptr + ru * (K >> 1));
    const uint32_t* wg_b = reinterpret_cast<const uint32_t*>(gu_bs_ptr + rg * (K >> 4));
    const uint32_t* wu_b = reinterpret_cast<const uint32_t*>(gu_bs_ptr + ru * (K >> 4));

    const int k256 = pid_k * WARPS_K + warp;  // 0..9 (256 K/warp = 2 x K128)
    const int k_off = k256 << 8;
    const int wq_off = k256 << 3;

    // PRE-PDL HOIST: 100% of Phase 1 scales + BOTH K128 chunks in flight!
    uint32_t sc_g = ld_cs_u32(wg_b + (k256 << 2) + g);
    uint32_t sc_u = ld_cs_u32(wu_b + (k256 << 2) + g);
    uint4 wg0 = ld_cs_u4(wg_q + wq_off + 0 + g);
    uint4 wu0 = ld_cs_u4(wu_q + wq_off + 0 + g);
    uint4 wg1 = ld_cs_u4(wg_q + wq_off + 4 + g);
    uint4 wu1 = ld_cs_u4(wu_q + wq_off + 4 + g);

    __shared__ union {
        uint2 sX[WARPS_K][8][M_MAX][4];
        struct {
            float g[WARPS_K][M_MAX][8];
            float u[WARPS_K][M_MAX][8];
        } r;
        uint2 sX_dn[WARPS_K][4][M_MAX][4];
        float r_dn[WARPS_K][M_MAX][16];
    } smem;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    pdl_wait_dev(USE_PDL);

    // ---- Phase 1: Split-K=2 NVFP4 gate_up + exact BF16 SiLU*mul ----
    {
        stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, K, k_off + 0, lane);
        mma_nvfp4_k128_step_pair<1, M_HALF, M_MAX>(acc_g, smem.sX[warp], wg0, extract_k256_scale_pair_bf(sc_g, 0, g), groupID, g);
        mma_nvfp4_k128_step_pair<1, M_HALF, M_MAX>(acc_u, smem.sX[warp], wu0, extract_k256_scale_pair_bf(sc_u, 0, g), groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, K, k_off + 128, lane);
        mma_nvfp4_k128_step_pair<1, M_HALF, M_MAX>(acc_g, smem.sX[warp], wg1, extract_k256_scale_pair_bf(sc_g, 1, g), groupID, g);
        mma_nvfp4_k128_step_pair<1, M_HALF, M_MAX>(acc_u, smem.sX[warp], wu1, extract_k256_scale_pair_bf(sc_u, 1, g), groupID, g);

        constexpr int ELEMS = M_MAX * 8;
        __syncthreads();
        smem.r.g[warp][groupID][g * 2 + 0] = acc_g[0];
        smem.r.g[warp][groupID][g * 2 + 1] = acc_g[1];
        smem.r.u[warp][groupID][g * 2 + 0] = acc_u[0];
        smem.r.u[warp][groupID][g * 2 + 1] = acc_u[1];
        if constexpr (!M_HALF) {
            smem.r.g[warp][groupID + 8][g * 2 + 0] = acc_g[2];
            smem.r.g[warp][groupID + 8][g * 2 + 1] = acc_g[3];
            smem.r.u[warp][groupID + 8][g * 2 + 0] = acc_u[2];
            smem.r.u[warp][groupID + 8][g * 2 + 1] = acc_u[3];
        }
        __syncthreads();

        float* ws_base = ws_ptr + static_cast<int64_t>(pid_n) * (4 * ELEMS);
        float* ws_my_g = ws_base + static_cast<int64_t>(pid_k * 2 + 0) * ELEMS;
        float* ws_my_u = ws_base + static_cast<int64_t>(pid_k * 2 + 1) * ELEMS;
        for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
            const int m = idx >> 3;
            const int nl = idx & 7;
            ws_my_g[idx] = smem.r.g[0][m][nl] + smem.r.g[1][m][nl] + smem.r.g[2][m][nl]
                         + smem.r.g[3][m][nl] + smem.r.g[4][m][nl];
            ws_my_u[idx] = smem.r.u[0][m][nl] + smem.r.u[1][m][nl] + smem.r.u[2][m][nl]
                         + smem.r.u[3][m][nl] + smem.r.u[4][m][nl];
        }
        __threadfence();
        __syncthreads();

        __shared__ int s_is_last;
        if (threadIdx.x == 0) {
            int done = atomicAdd(cnt_ptr + pid_n, 1);
            s_is_last = (done == 1) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last) {
            const float gu_scalar = PER_CHANNEL ? 1.0f : __ldg(gu_gs_ptr);
            for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
                const int m = idx >> 3;
                const int nl = idx & 7;
                float gv = __ldcg(ws_base + 0 * ELEMS + idx) + __ldcg(ws_base + 2 * ELEMS + idx);
                float uv = __ldcg(ws_base + 1 * ELEMS + idx) + __ldcg(ws_base + 3 * ELEMS + idx);
                float sg = PER_CHANNEL ? __ldg(gu_gs_ptr + n_base + nl) : gu_scalar;
                float su = PER_CHANNEL ? __ldg(gu_gs_ptr + I + n_base + nl) : gu_scalar;
                float g_bf = __bfloat162float(__float2bfloat16_rn(gv * sg));
                float u_bf = __bfloat162float(__float2bfloat16_rn(uv * su));
                float mid_v = (g_bf / (1.0f + expf(-g_bf))) * u_bf;
                mid_ptr[static_cast<int64_t>(m) * I + (n_base + nl)] = __float2bfloat16_rn(mid_v);
            }
            __syncthreads();
            if (threadIdx.x == 0) st_global_i32(cnt_ptr + pid_n, 0);
        }
    }

    // Prefetch Phase 2 down_proj weights into L2 before entering 160-CTA barrier!
    const int dn_n_base = pid * 16;
    const int64_t dr0 = dn_n_base + groupID;
    const int64_t dr1 = dn_n_base + 8 + groupID;
    const uint4* dw0_u4 = reinterpret_cast<const uint4*>(dn_wq_ptr + dr0 * (I >> 1));
    const uint4* dw1_u4 = reinterpret_cast<const uint4*>(dn_wq_ptr + dr1 * (I >> 1));
    const uint16_t* db0_u16 = reinterpret_cast<const uint16_t*>(dn_bs_ptr + dr0 * (I >> 4));
    const uint16_t* db1_u16 = reinterpret_cast<const uint16_t*>(dn_bs_ptr + dr1 * (I >> 4));
    if (g == 0) {
        prefetch_l2(dw0_u4 + warp * 4);
        prefetch_l2(dw1_u4 + warp * 4);
    }

    resident_grid_barrier(bar_ptr + 0, bar_ptr + 1, 160);

    // ---- Phase 2 (K128 Vectorized): NVFP4 down_proj [2560, 640] (160 CTAs x 16 rows, 5 warps x 1 K128!) ----
    {
        uint4 w0 = ld_cs_u4(dw0_u4 + warp * 4 + g);
        uint4 w1 = ld_cs_u4(dw1_u4 + warp * 4 + g);
        uint16_t b0 = __ldg(db0_u16 + warp * 4 + g);
        uint16_t b1 = __ldg(db1_u16 + warp * 4 + g);

        float d_acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d_acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        stage_x_k128_warp<M_MAX, true>(smem.sX[warp], mid_ptr, M, I, warp << 7, lane);
        mma_nvfp4_k128_step_pair<1, M_HALF, M_MAX>(d_acc0, smem.sX[warp], w0, e4m3x2_to_bf16x2_u32(b0), groupID, g);
        mma_nvfp4_k128_step_pair<1, M_HALF, M_MAX>(d_acc1, smem.sX[warp], w1, e4m3x2_to_bf16x2_u32(b1), groupID, g);

        __syncthreads();
        const int n0 = g * 2;
        smem.r_dn[warp][groupID][n0 + 0]     = d_acc0[0];
        smem.r_dn[warp][groupID][n0 + 1]     = d_acc0[1];
        smem.r_dn[warp][groupID][8 + n0 + 0] = d_acc1[0];
        smem.r_dn[warp][groupID][8 + n0 + 1] = d_acc1[1];
        if constexpr (!M_HALF) {
            smem.r_dn[warp][groupID + 8][n0 + 0]     = d_acc0[2];
            smem.r_dn[warp][groupID + 8][n0 + 1]     = d_acc0[3];
            smem.r_dn[warp][groupID + 8][8 + n0 + 0] = d_acc1[2];
            smem.r_dn[warp][groupID + 8][8 + n0 + 1] = d_acc1[3];
        }
        __syncthreads();

        const float dn_scalar = PER_CHANNEL ? 1.0f : __ldg(dn_gs_ptr);
        const int tot2 = M * 8;  // 8 bf16x2 per row -> <= 128 threads -> 1 single pass for M<=16!
        if (threadIdx.x < tot2) {
            const int m = threadIdx.x >> 3;
            const int nl = (threadIdx.x & 7) << 1;
            const int n = dn_n_base + nl;
            float s0 = smem.r_dn[0][m][nl] + smem.r_dn[1][m][nl] + smem.r_dn[2][m][nl]
                     + smem.r_dn[3][m][nl] + smem.r_dn[4][m][nl];
            float s1 = smem.r_dn[0][m][nl + 1] + smem.r_dn[1][m][nl + 1] + smem.r_dn[2][m][nl + 1]
                     + smem.r_dn[3][m][nl + 1] + smem.r_dn[4][m][nl + 1];
            float gs0 = dn_scalar, gs1 = dn_scalar;
            if constexpr (PER_CHANNEL) {
                float2 gv = __ldg(reinterpret_cast<const float2*>(dn_gs_ptr + n));
                gs0 = gv.x; gs1 = gv.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(out_ptr + static_cast<int64_t>(m) * K + n) =
                __floats2bfloat162_rn(s0 * gs0, s1 * gs1);
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// 7F. 1-Wave Balanced Fused GDN in_proj_qkvz (NVFP4 [16384,2560]) + in_proj_ba (BF16 [96,2560])
// N_TILES=8 -> 256+12 = 268 CTAs (64 rows/CTA)
// N_TILES=4 -> 512+12 = 524 CTAs (32 rows/CTA, 4 CTAs/SM -> 752 slots, 100% 1-wave, 7% tail!)
// N_TILES=2 -> 1024+12 = 1036 CTAs (16 rows/CTA, 6 CTAs/SM -> 1128 slots, 100% 1-wave, 6x MLP!)
// Pre-hoists 100% of block scales + chunk 0 weights BEFORE pdl_wait_dev!
template <int N_TILES, bool M_HALF, bool PER_CHANNEL, bool USE_PDL>
__global__ void __launch_bounds__(160, (N_TILES >= 8 ? 2 : (M_HALF ? 4 : 3))) nvfp4_qkvz_ba_fused_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ qkvz_wq_ptr,
    const uint8_t* __restrict__ qkvz_bs_ptr,
    const float* __restrict__ qkvz_gs_ptr,
    const __nv_bfloat16* __restrict__ ba_w_ptr,
    __nv_bfloat16* __restrict__ out_qkv_ptr,
    __nv_bfloat16* __restrict__ out_z_ptr,
    __nv_bfloat16* __restrict__ out_b_ptr,
    __nv_bfloat16* __restrict__ out_a_ptr,
    int M, int N_qkvz, int split_qkv, int N_ba, int split_ba, int K,
    int64_t stride_xm, int64_t stride_qn, int64_t stride_sn,
    int64_t stride_qkv_m, int64_t stride_z_m,
    int64_t stride_b_m, int64_t stride_a_m,
    int num_qkvz_ctas) {

    constexpr int WARPS_K = 5;
    constexpr int BLOCK_N = N_TILES * 8;
    constexpr int M_MAX = M_HALF ? 8 : 16;

    const int pid = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;
    const int g = lane & 3;

    __shared__ union {
        uint2 sX[WARPS_K][8][M_MAX][4];
        float s_red[WARPS_K][M_MAX][BLOCK_N];
        struct {
            uint2 sX_ba[WARPS_K][2][M_MAX][4];
            float s_red_ba[WARPS_K][M_MAX][8];
        } ba;
    } smem;

    // ---- Piggyback BA CTAs (12 CTAs: 8 rows/CTA -> 96 rows split into b[48], a[48]) ----
    if (pid >= num_qkvz_ctas) {
        const int ba_pid = pid - num_qkvz_ctas;
        const int n_base = ba_pid * 8;
        if (n_base >= N_ba) return;

        const int row = min(n_base + groupID, N_ba - 1);
        const uint4* w_row = reinterpret_cast<const uint4*>(ba_w_ptr + static_cast<int64_t>(row) * K);
        const int k32_begin = warp * 16;

        uint4 w_cur = ld_cs_u4(w_row + k32_begin * 4 + g);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        pdl_wait_dev(USE_PDL);

        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int k32 = k32_begin + s;
            uint4 w_nxt = (s + 1 < 16) ? ld_cs_u4(w_row + (k32 + 1) * 4 + g) : make_uint4(0u, 0u, 0u, 0u);
            const int k_u4 = k32 << 2;
            const int tot = M_MAX * 4;
            #pragma unroll
            for (int idx = lane; idx < tot; idx += 32) {
                const int m = idx >> 2;
                const int gx = idx & 3;
                uint4 xv = (m < M)
                    ? __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<int64_t>(m) * stride_xm) + k_u4 + gx)
                    : make_uint4(0u, 0u, 0u, 0u);
                smem.ba.sX_ba[warp][0][m][gx] = make_uint2(xv.x, xv.y);
                smem.ba.sX_ba[warp][1][m][gx] = make_uint2(xv.z, xv.w);
            }
            __syncwarp();

            uint2 lo0 = smem.ba.sX_ba[warp][0][groupID][g];
            uint32_t a1 = 0u, a3 = 0u;
            if constexpr (!M_HALF) {
                uint2 hi0 = smem.ba.sX_ba[warp][0][groupID + 8][g];
                a1 = hi0.x; a3 = hi0.y;
            }
            mma_m16n8k16_bf16_f32(acc[0], acc[1], acc[2], acc[3], lo0.x, a1, lo0.y, a3, w_cur.x, w_cur.y);

            uint2 lo1 = smem.ba.sX_ba[warp][1][groupID][g];
            if constexpr (!M_HALF) {
                uint2 hi1 = smem.ba.sX_ba[warp][1][groupID + 8][g];
                a1 = hi1.x; a3 = hi1.y;
            }
            mma_m16n8k16_bf16_f32(acc[0], acc[1], acc[2], acc[3], lo1.x, a1, lo1.y, a3, w_cur.z, w_cur.w);
            w_cur = w_nxt;
        }

        smem.ba.s_red_ba[warp][groupID][g * 2 + 0] = acc[0];
        smem.ba.s_red_ba[warp][groupID][g * 2 + 1] = acc[1];
        if constexpr (!M_HALF) {
            smem.ba.s_red_ba[warp][groupID + 8][g * 2 + 0] = acc[2];
            smem.ba.s_red_ba[warp][groupID + 8][g * 2 + 1] = acc[3];
        }
        __syncthreads();

        for (int idx = threadIdx.x; idx < M * 8; idx += 160) {
            const int m = idx >> 3;
            const int nl = idx & 7;
            const int n = n_base + nl;
            if (n < N_ba) {
                float sum = smem.ba.s_red_ba[0][m][nl] + smem.ba.s_red_ba[1][m][nl]
                          + smem.ba.s_red_ba[2][m][nl] + smem.ba.s_red_ba[3][m][nl]
                          + smem.ba.s_red_ba[4][m][nl];
                store_y_bf16(out_b_ptr, out_a_ptr, m, n, split_ba, stride_b_m, stride_a_m,
                             __float2bfloat16_rn(sum));
            }
        }
        // Do NOT call pdl_trigger_dev() from early-exiting BA piggyback CTAs;
        // QKVZ CTAs take ~4-5x longer and trigger PDL upon completion.
        return;
    }

    // ---- Main QKVZ NVFP4 CTAs (K=2560 = 5 x 512 -> 1 K512/warp, ZERO K-loop!) ----
    const int n_base = pid * BLOCK_N;
    if (n_base >= N_qkvz) return;

    const int ks = warp;
    const int k_super = ks << 9;
    const int wq_super = ks << 4;
    const int bs_off = (ks << 2) + g;
    const int64_t wq_step = 8 * stride_qn;
    const int64_t bs_step = 8 * stride_sn;
    const float g_scalar = PER_CHANNEL ? 1.0f : __ldg(qkvz_gs_ptr);

    const uint8_t* wq_row0 = qkvz_wq_ptr + static_cast<int64_t>(min(n_base + groupID, N_qkvz - 1)) * stride_qn;
    const uint8_t* bs_row0 = qkvz_bs_ptr + static_cast<int64_t>(min(n_base + groupID, N_qkvz - 1)) * stride_sn;

    // PRE-PDL HOIST: 100% of block scales + chunk 0 tile 0 weights BEFORE pdl_wait!
    uint2 sc_cur[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        sc_cur[nt] = ld_cs_u2(reinterpret_cast<const uint2*>(bs_row0 + nt * bs_step) + bs_off);
    }
    uint4 qw_c0_t0 = ld_cs_u4(reinterpret_cast<const uint4*>(wq_row0) + wq_super + g);

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    pdl_wait_dev(USE_PDL);

    #pragma unroll 1
    for (int c = 0; c < 4; ++c) {
        const int wq_off = wq_super + (c << 2) + g;
        uint4 qw_cur = (c == 0) ? qw_c0_t0 : ld_cs_u4(reinterpret_cast<const uint4*>(wq_row0) + wq_off);
        stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, stride_xm, k_super + (c << 7), lane);

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            uint4 qw_nxt = (nt + 1 < N_TILES)
                ? ld_cs_u4(reinterpret_cast<const uint4*>(wq_row0 + (nt + 1) * wq_step) + wq_off)
                : make_uint4(0u, 0u, 0u, 0u);
            uint32_t sc_pair_bf = extract_k512_scale_pair_bf(sc_cur[nt], c, g);
            mma_nvfp4_k128_step_pair<1, M_HALF, M_MAX>(acc[nt], smem.sX[warp], qw_cur, sc_pair_bf, groupID, g);
            qw_cur = qw_nxt;
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int n0 = nt * 8 + g * 2;
        smem.s_red[warp][groupID][n0 + 0] = acc[nt][0];
        smem.s_red[warp][groupID][n0 + 1] = acc[nt][1];
        if constexpr (!M_HALF) {
            smem.s_red[warp][groupID + 8][n0 + 0] = acc[nt][2];
            smem.s_red[warp][groupID + 8][n0 + 1] = acc[nt][3];
        }
    }
    __syncthreads();

    const int tot = M * BLOCK_N;
    for (int idx = threadIdx.x; idx < tot; idx += WARPS_K * 32) {
        const int m = idx / BLOCK_N;
        const int nl = idx - m * BLOCK_N;
        const int n = n_base + nl;
        if (n < N_qkvz) {
            float sum = smem.s_red[0][m][nl] + smem.s_red[1][m][nl]
                      + smem.s_red[2][m][nl] + smem.s_red[3][m][nl]
                      + smem.s_red[4][m][nl];
            const float gs = PER_CHANNEL ? __ldg(qkvz_gs_ptr + n) : g_scalar;
            store_y_bf16(out_qkv_ptr, out_z_ptr, m, n, split_qkv, stride_qkv_m, stride_z_m,
                         __float2bfloat16_rn(sum * gs));
        }
    }
    pdl_finish_cta<USE_PDL>();
}

// 7G. SM120 DENSE NVFP4 OUT_PROJ V4 (N=2560, K=6144: 320-CTA 0-atomic OR 640-CTA lockless split-K=2!)
// Eliminates v3's 160-CTA SM underutilization (15% idle SMs + 1 CTA/SM low MLP)!
// SPLIT_K=2 -> 640 CTAs (3.4 CTAs/SM across all 188 SMs!), 1 K512/warp, ~58 regs -> 6 CTAs/SM occupancy!
template <int SPLIT_K, bool M_HALF, bool PER_CHANNEL, bool USE_PDL>
__global__ void __launch_bounds__(192, (SPLIT_K == 2 ? 4 : (M_HALF ? 3 : 2))) nvfp4_outproj_v4_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const uint8_t* __restrict__ wq_ptr,
    const uint8_t* __restrict__ bs_ptr,
    const float* __restrict__ gs_ptr,
    float* __restrict__ ws_ptr,
    int* __restrict__ cnt_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_qn, int64_t stride_sn, int64_t stride_ym) {

    constexpr int WARPS_K = 6;
    constexpr int BLOCK_N = 8;
    constexpr int M_MAX = M_HALF ? 8 : 16;

    const int pid_n = blockIdx.x;  // 0..319 (8 rows/CTA -> 2560 rows)
    const int pid_k = (SPLIT_K == 2) ? blockIdx.y : 0;  // 0..1
    const int n_base = pid_n * BLOCK_N;
    if (n_base >= N) return;

    const int warp = threadIdx.x >> 5;  // 0..5
    const int lane = threadIdx.x & 31;
    const int groupID = lane >> 2;      // 0..7
    const int g = lane & 3;             // 0..3

    const uint4* wq0 = reinterpret_cast<const uint4*>(
        wq_ptr + static_cast<int64_t>(n_base + groupID) * stride_qn);
    const uint2* bs0 = reinterpret_cast<const uint2*>(
        bs_ptr + static_cast<int64_t>(n_base + groupID) * stride_sn);

    __shared__ union {
        uint2 sX[WARPS_K][8][M_MAX][4];
        float s_red[WARPS_K][M_MAX][BLOCK_N];
    } smem;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (SPLIT_K == 2) {
        const int ks = pid_k * WARPS_K + warp;  // 0..11 -> 1 K512/warp!
        const int k_super = ks << 9;
        const int wq_super = ks << 4;

        uint2 sc8 = ld_cs_u2(bs0 + (ks << 2) + g);
        uint4 w0 = ld_cs_u4(wq0 + wq_super + 0 + g);
        uint4 w1 = ld_cs_u4(wq0 + wq_super + 4 + g);

        pdl_wait_dev(USE_PDL);

        uint4 w2 = ld_cs_u4(wq0 + wq_super + 8 + g);
        uint4 w3 = ld_cs_u4(wq0 + wq_super + 12 + g);
        uint32_t sc0_bf, sc1_bf;

        stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, stride_xm, k_super + 0, lane);
        extract_k512_scales(sc8, 0, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc, smem.sX[warp], w0, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, stride_xm, k_super + 128, lane);
        extract_k512_scales(sc8, 1, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc, smem.sX[warp], w1, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, stride_xm, k_super + 256, lane);
        extract_k512_scales(sc8, 2, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc, smem.sX[warp], w2, sc0_bf, sc1_bf, groupID, g);

        stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, stride_xm, k_super + 384, lane);
        extract_k512_scales(sc8, 3, g, sc0_bf, sc1_bf);
        mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc, smem.sX[warp], w3, sc0_bf, sc1_bf, groupID, g);

        __syncthreads();
        smem.s_red[warp][groupID][g * 2 + 0] = acc[0];
        smem.s_red[warp][groupID][g * 2 + 1] = acc[1];
        if constexpr (!M_HALF) {
            smem.s_red[warp][groupID + 8][g * 2 + 0] = acc[2];
            smem.s_red[warp][groupID + 8][g * 2 + 1] = acc[3];
        }
        __syncthreads();

        constexpr int ELEMS = M_MAX * BLOCK_N;
        float* ws_base = ws_ptr + static_cast<int64_t>(pid_n) * (2 * ELEMS);
        float* ws_mine = ws_base + static_cast<int64_t>(pid_k) * ELEMS;
        for (int idx = threadIdx.x; idx < M * BLOCK_N; idx += 192) {
            const int m = idx >> 3;
            const int nl = idx & 7;
            ws_mine[idx] = smem.s_red[0][m][nl] + smem.s_red[1][m][nl] + smem.s_red[2][m][nl]
                         + smem.s_red[3][m][nl] + smem.s_red[4][m][nl] + smem.s_red[5][m][nl];
        }
        __threadfence();
        __syncthreads();

        __shared__ int s_is_last;
        if (threadIdx.x == 0) {
            int done = atomicAdd(cnt_ptr + pid_n, 1);
            s_is_last = (done == 1) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last) {
            const float g_scalar = PER_CHANNEL ? 1.0f : __ldg(gs_ptr);
            for (int idx = threadIdx.x; idx < M * BLOCK_N; idx += 192) {
                const int m = idx >> 3;
                const int nl = idx & 7;
                const int n = n_base + nl;
                float sum = __ldcg(ws_base + 0 * ELEMS + idx) + __ldcg(ws_base + 1 * ELEMS + idx);
                const float gs = PER_CHANNEL ? __ldg(gs_ptr + n) : g_scalar;
                y_ptr[static_cast<int64_t>(m) * stride_ym + n] = __float2bfloat16_rn(sum * gs);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                st_global_i32(cnt_ptr + pid_n, 0);
            }
            __threadfence();
        }
    } else {
        const int ks0 = warp;
        const int ks1 = warp + 6;
        const int wq_s0 = ks0 << 4;
        const int wq_s1 = ks1 << 4;

        uint2 sc_a = ld_cs_u2(bs0 + (ks0 << 2) + g);
        uint2 sc_b = ld_cs_u2(bs0 + (ks1 << 2) + g);
        uint4 w_cur = ld_cs_u4(wq0 + wq_s0 + 0 + g);
        uint4 w_mid = ld_cs_u4(wq0 + wq_s0 + 4 + g);

        pdl_wait_dev(USE_PDL);

        auto do_step = [&](int k_off, uint2 s_u2, int c_in_512, uint4 w_c,
                           bool has_nxt, int nxt_wq_off, uint4& w_n) {
            if (has_nxt) w_n = ld_cs_u4(wq0 + nxt_wq_off + g);
            stage_x_k128_warp<M_MAX>(smem.sX[warp], x_ptr, M, stride_xm, k_off, lane);
            uint32_t sc0_bf, sc1_bf;
            extract_k512_scales(s_u2, c_in_512, g, sc0_bf, sc1_bf);
            mma_nvfp4_k128_step<1, M_HALF, M_MAX>(acc, smem.sX[warp], w_c, sc0_bf, sc1_bf, groupID, g);
        };

        uint4 w_nxt;
        do_step((ks0 << 9) +   0, sc_a, 0, w_cur, true,  wq_s0 +  8, w_nxt); w_cur = w_mid; w_mid = w_nxt;
        do_step((ks0 << 9) + 128, sc_a, 1, w_cur, true,  wq_s0 + 12, w_nxt); w_cur = w_mid; w_mid = w_nxt;
        do_step((ks0 << 9) + 256, sc_a, 2, w_cur, true,  wq_s1 +  0, w_nxt); w_cur = w_mid; w_mid = w_nxt;
        do_step((ks0 << 9) + 384, sc_a, 3, w_cur, true,  wq_s1 +  4, w_nxt); w_cur = w_mid; w_mid = w_nxt;
        do_step((ks1 << 9) +   0, sc_b, 0, w_cur, true,  wq_s1 +  8, w_nxt); w_cur = w_mid; w_mid = w_nxt;
        do_step((ks1 << 9) + 128, sc_b, 1, w_cur, true,  wq_s1 + 12, w_nxt); w_cur = w_mid; w_mid = w_nxt;
        do_step((ks1 << 9) + 256, sc_b, 2, w_cur, false, 0,          w_nxt); w_cur = w_mid;
        do_step((ks1 << 9) + 384, sc_b, 3, w_cur, false, 0,          w_nxt);

        __syncthreads();
        smem.s_red[warp][groupID][g * 2 + 0] = acc[0];
        smem.s_red[warp][groupID][g * 2 + 1] = acc[1];
        if constexpr (!M_HALF) {
            smem.s_red[warp][groupID + 8][g * 2 + 0] = acc[2];
            smem.s_red[warp][groupID + 8][g * 2 + 1] = acc[3];
        }
        __syncthreads();

        const float g_scalar = PER_CHANNEL ? 1.0f : __ldg(gs_ptr);
        for (int idx = threadIdx.x; idx < M * BLOCK_N; idx += 192) {
            const int m = idx >> 3;
            const int nl = idx & 7;
            const int n = n_base + nl;
            float sum = smem.s_red[0][m][nl] + smem.s_red[1][m][nl] + smem.s_red[2][m][nl]
                      + smem.s_red[3][m][nl] + smem.s_red[4][m][nl] + smem.s_red[5][m][nl];
            const float gs = PER_CHANNEL ? __ldg(gs_ptr + n) : g_scalar;
            y_ptr[static_cast<int64_t>(m) * stride_ym + n] = __float2bfloat16_rn(sum * gs);
        }
    }
    pdl_finish_cta<USE_PDL>();
}

}  // namespace

// ============================================================================
// C ABI Entry Points (ctypes-safe, CUDA-graph capture safe)
// ============================================================================

extern "C" {

// Dense NVFP4 GEMV V2:
//   variant = 1: N_TILES=2 (BN=16), WARPS_K=4 (out_proj: 160 CTAs, 0-atomic!)
//   variant = 2: N_TILES=2 (BN=16), WARPS_K=6 (out_proj: 160 CTAs, 6 K-warps!)
//   variant = 3: N_TILES=4 (BN=32), WARPS_K=5 (in_proj_qkvz: 512 CTAs, 1 K512/warp!)
//   variant = 4: N_TILES=8 (BN=64), WARPS_K=5 (in_proj_qkvz: 256 CTAs, 1 K512/warp!)
//   variant = 5: N_TILES=4 (BN=32), WARPS_K=4 (out_proj: 80 CTAs)
int hb_sm120_nvfp4_gemv_bf16(
    uint64_t x_addr, uint64_t wq_addr, uint64_t bs_addr, uint64_t gs_addr,
    uint64_t y_addr, uint64_t y2_addr, uint64_t ws_addr, uint64_t cnt_addr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_qn, int64_t stride_sn,
    int64_t stride_ym, int64_t stride_y2m, int split_n,
    int per_channel, int variant, int use_pdl, uint64_t stream_addr) {

    (void)ws_addr; (void)cnt_addr;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* wq = reinterpret_cast<const uint8_t*>(wq_addr);
    const auto* bs = reinterpret_cast<const uint8_t*>(bs_addr);
    const auto* gs = reinterpret_cast<const float*>(gs_addr);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_addr);
    auto* y2 = reinterpret_cast<__nv_bfloat16*>(y2_addr ? y2_addr : y_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);

    if (M < 1 || M > 32 || N < 1 || K < 512 || (K & 511) != 0) {
        return -1;
    }
    if (variant == 0) {
        variant = (K >= 4096) ? 1 : 4;
    }
    // Host-side tile alignment guard prevents multi-tile OOB reads without adding
    // pointer-array register pressure (keeps 0 spills across all 346 kernels).
    const int req_align = (variant == 4) ? 64 : ((variant == 3 || variant == 5) ? 32 : 16);
    if ((N % req_align) != 0) {
        if ((N % 32) == 0)      variant = (K >= 4096) ? 5 : 3;
        else if ((N % 16) == 0) variant = 1;
        else                    return -1;
    }

    #define LNV(NT, WK, MT, MH, PC, P) \
        return launch_pdl_kernel( \
            nvfp4_gemv_v2_kernel<NT, WK, MT, MH, PC, P>, \
            dim3((N + NT * 8 - 1) / (NT * 8), 1, 1), dim3(WK * 32, 1, 1), 0, stream, P, \
            x, wq, bs, gs, y, y2, M, N, K, stride_xm, stride_qn, stride_sn, stride_ym, stride_y2m, split_n)

    #define DNV_PC(NT, WK, MT, MH) \
        do { \
            if (per_channel) { if (pdl) LNV(NT, WK, MT, MH, true, true); else LNV(NT, WK, MT, MH, true, false); } \
            else             { if (pdl) LNV(NT, WK, MT, MH, false, true); else LNV(NT, WK, MT, MH, false, false); } \
        } while (0)

    #define DNV(NT, WK) \
        do { \
            if (M <= 8)       DNV_PC(NT, WK, 1, true); \
            else if (M <= 16) DNV_PC(NT, WK, 1, false); \
            else              DNV_PC(NT, WK, 2, false); \
        } while (0)

    if (variant == 1)      DNV(2, 4);
    else if (variant == 2) {
        if (M <= 8)       DNV_PC(2, 6, 1, true);
        else if (M <= 16) DNV_PC(2, 6, 1, false);
        else              DNV_PC(2, 4, 2, false);
    }
    else if (variant == 3) DNV(4, 5);
    else if (variant == 4) DNV(8, 5);
    else if (variant == 5) DNV(4, 4);

    #undef DNV
    #undef DNV_PC
    #undef LNV
    return -1;
}

int hb_sm120_hc_k0_stats_apply(
    uint64_t x_out_addr, uint64_t norm_w_addr, uint64_t inv_rms_addr,
    uint64_t normed_addr, uint64_t t_raw_addr,
    uint64_t inject_w_addr, uint64_t gate_partials_addr,
    uint64_t apply_resid_addr, uint64_t apply_block_addr, uint64_t apply_part_addr,
    uint64_t apply_shared_addr, uint64_t apply_sgate_addr,
    int num_rows, int lowrank, int prev_splits, float eps,
    int fuse_apply, int fuse_shared, int fuse_gate, int zero_traw,
    int use_pdl, uint64_t stream_addr) {

    auto* x_out = reinterpret_cast<__nv_bfloat16*>(x_out_addr);
    const auto* nw = reinterpret_cast<const __nv_bfloat16*>(norm_w_addr);
    auto* inv_rms = reinterpret_cast<float*>(inv_rms_addr);
    auto* normed = reinterpret_cast<__nv_bfloat16*>(normed_addr);
    auto* t_raw = reinterpret_cast<float*>(t_raw_addr);
    const auto* inj = reinterpret_cast<const __nv_bfloat16*>(inject_w_addr);
    auto* gp = reinterpret_cast<float*>(gate_partials_addr);
    const auto* ar = reinterpret_cast<const __nv_bfloat16*>(apply_resid_addr);
    const auto* ab = reinterpret_cast<const __nv_bfloat16*>(apply_block_addr);
    const auto* ap = reinterpret_cast<const float*>(apply_part_addr);
    const auto* ash = reinterpret_cast<const __nv_bfloat16*>(apply_shared_addr);
    const auto* asg = reinterpret_cast<const float*>(apply_sgate_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    dim3 grid(num_rows * 4, 1, 1);
    dim3 block(320, 1, 1);

    #define LK0(FA, FS, FG, ZT, P) \
        return launch_pdl_kernel( \
            hc_k0_stats_apply_2560_kernel<FA, FS, FG, ZT, P>, \
            grid, block, 0, stream, P, \
            x_out, nw, inv_rms, normed, t_raw, inj, gp, ar, ab, ap, ash, asg, \
            num_rows, lowrank, prev_splits, eps)

    #define DK0_P(FA, FS, FG, ZT) do { if (pdl) LK0(FA, FS, FG, ZT, true); else LK0(FA, FS, FG, ZT, false); } while (0)
    #define DK0_Z(FA, FS, FG) do { if (zero_traw) DK0_P(FA, FS, FG, true); else DK0_P(FA, FS, FG, false); } while (0)
    #define DK0_G(FA, FS) do { if (fuse_gate) DK0_Z(FA, FS, true); else DK0_Z(FA, FS, false); } while (0)

    if (fuse_apply) {
        if (fuse_shared) DK0_G(true, true);
        else             DK0_G(true, false);
    } else {
        DK0_G(false, false);
    }
    #undef DK0_G
    #undef DK0_Z
    #undef DK0_P
    #undef LK0
    return -1;
}

int hb_sm120_hc_k1_down_nvfp4(
    uint64_t normed_addr, uint64_t wq_addr, uint64_t bs_addr, uint64_t gs_addr,
    uint64_t t_act_addr, uint64_t ws_addr, uint64_t cnt_addr,
    int M, int K, int lowrank, float inv_hc,
    int variant, int use_pdl, uint64_t stream_addr) {

    (void)variant;
    const auto* normed = reinterpret_cast<const __nv_bfloat16*>(normed_addr);
    const auto* wq = reinterpret_cast<const uint8_t*>(wq_addr);
    const auto* bs = reinterpret_cast<const uint8_t*>(bs_addr);
    const auto* gs = reinterpret_cast<const float*>(gs_addr);
    auto* t_act = reinterpret_cast<__nv_bfloat16*>(t_act_addr);
    auto* ws = reinterpret_cast<float*>(ws_addr);
    auto* cnt = reinterpret_cast<int*>(cnt_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const int gn = (lowrank + 7) / 8;  // 40

    #define LK1(MT, MH, P) \
        return launch_pdl_kernel( \
            hc_k1_down_nvfp4_v2_kernel<MT, MH, P>, \
            dim3(gn, 4, 1), dim3(160, 1, 1), 0, stream, P, \
            normed, wq, bs, gs, t_act, ws, cnt, M, K, lowrank, inv_hc)

    if (M <= 8)       { if (pdl) LK1(1, true, true); else LK1(1, true, false); }
    else if (M <= 16) { if (pdl) LK1(1, false, true); else LK1(1, false, false); }
    else              { if (pdl) LK1(2, false, true); else LK1(2, false, false); }
    #undef LK1
    return -1;
}

int hb_sm120_hc_k1_down_fp8(
    uint64_t normed_addr, uint64_t w8_addr, uint64_t s8_addr,
    uint64_t t_act_addr, uint64_t ws_addr, uint64_t cnt_addr,
    int M, int K, int lowrank, float inv_hc,
    int variant, int use_pdl, uint64_t stream_addr) {

    (void)variant;
    const auto* normed = reinterpret_cast<const __nv_bfloat16*>(normed_addr);
    const auto* w8 = reinterpret_cast<const uint8_t*>(w8_addr);
    const auto* s8 = reinterpret_cast<const float*>(s8_addr);
    auto* t_act = reinterpret_cast<__nv_bfloat16*>(t_act_addr);
    auto* ws = reinterpret_cast<float*>(ws_addr);
    auto* cnt = reinterpret_cast<int*>(cnt_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const int gn = (lowrank + 7) / 8;  // 40

    #define LK1F(MT, MH, P) \
        return launch_pdl_kernel( \
            hc_k1_down_fp8_v2_kernel<MT, MH, P>, \
            dim3(gn, 4, 1), dim3(160, 1, 1), 0, stream, P, \
            normed, w8, s8, t_act, ws, cnt, M, K, lowrank, inv_hc)

    if (M <= 8)       { if (pdl) LK1F(1, true, true); else LK1F(1, true, false); }
    else if (M <= 16) { if (pdl) LK1F(1, false, true); else LK1F(1, false, false); }
    else              { if (pdl) LK1F(2, false, true); else LK1F(2, false, false); }
    #undef LK1F
    return -1;
}

int hb_sm120_hc_k2_up_fp8_perm(
    uint64_t normed_addr, uint64_t w_up_perm_addr, uint64_t t_in_addr,
    uint64_t s_up_perm_addr, uint64_t out_addr,
    int M, int K, int HS, int lowrank, float inv_hc,
    int warps_per_cta, int t_raw_f32, int use_pdl, uint64_t stream_addr) {

    const auto* normed = reinterpret_cast<const __nv_bfloat16*>(normed_addr);
    const auto* w_up = reinterpret_cast<const uint8_t*>(w_up_perm_addr);
    const void* t_in = reinterpret_cast<const void*>(t_in_addr);
    const auto* s_up = reinterpret_cast<const float*>(s_up_perm_addr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const bool raw = (t_raw_f32 != 0);
    if (warps_per_cta != 2 && warps_per_cta != 4) warps_per_cta = 4;

    #define LK2(MT, MH, W, RAW, P) \
        return launch_pdl_kernel( \
            hc_k2_up_fp8_perm_v2_kernel<MT, MH, W, RAW, P>, \
            dim3(HS / (4 * W), 1, 1), dim3(W * 32, 1, 1), 0, stream, P, \
            normed, w_up, t_in, s_up, out, M, K, HS, lowrank, inv_hc)

    #define DK2_R(W, RAW) \
        do { \
            if (M <= 8)       { if (pdl) LK2(1, true, W, RAW, true); else LK2(1, true, W, RAW, false); } \
            else if (M <= 16) { if (pdl) LK2(1, false, W, RAW, true); else LK2(1, false, W, RAW, false); } \
            else              { if (pdl) LK2(2, false, W, RAW, true); else LK2(2, false, W, RAW, false); } \
        } while (0)

    #define DK2(W) do { if (raw) DK2_R(W, true); else DK2_R(W, false); } while (0)

    if (warps_per_cta == 2) DK2(2);
    else DK2(4);
    #undef DK2
    #undef DK2_R
    #undef LK2
    return -1;
}

int hb_sm120_fused_router_512x2560_top10(
    uint64_t x_addr, uint64_t w_addr, uint64_t partial_ws_addr,
    uint64_t logits_ws_addr, uint64_t cnt_addr,
    uint64_t vt_lens_addr, int vt_bs,
    uint64_t out_weights_addr, uint64_t out_ids_addr,
    int M, int use_pdl, uint64_t stream_addr) {

    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(w_addr);
    auto* pws = reinterpret_cast<float*>(partial_ws_addr);
    auto* lws = reinterpret_cast<__nv_bfloat16*>(logits_ws_addr);
    auto* cnt = reinterpret_cast<int*>(cnt_addr);
    const auto* vt = reinterpret_cast<const int*>(vt_lens_addr);
    auto* ow = reinterpret_cast<float*>(out_weights_addr);
    auto* oi = reinterpret_cast<int*>(out_ids_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);

    #define LRT(MT, MH, P) \
        return launch_pdl_kernel( \
            fused_router_512x2560_tc_kernel<MT, MH, P>, \
            dim3(32, 5, 1), dim3(128, 1, 1), 0, stream, P, \
            x, w, pws, lws, cnt, vt, vt_bs, ow, oi, M)

    if (M <= 8)       { if (pdl) LRT(1, true, true); else LRT(1, true, false); }
    else if (M <= 16) { if (pdl) LRT(1, false, true); else LRT(1, false, false); }
    else              { if (pdl) LRT(2, false, true); else LRT(2, false, false); }
    #undef LRT
    return -1;
}

int hb_sm120_shared_gate_up_silu_sgate(
    uint64_t x_addr, uint64_t w8_addr, uint64_t s8_addr, uint64_t sgate_w_addr,
    uint64_t mid_out_addr, uint64_t sgate_out_addr,
    int M, int I, int K, int per_channel, int warps_k, int use_pdl, uint64_t stream_addr) {

    (void)warps_k;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* w8 = reinterpret_cast<const uint8_t*>(w8_addr);
    const auto* s8 = reinterpret_cast<const float*>(s8_addr);
    const auto* sgw = reinterpret_cast<const __nv_bfloat16*>(sgate_w_addr);
    auto* mid = reinterpret_cast<__nv_bfloat16*>(mid_out_addr);
    auto* sgo = reinterpret_cast<float*>(sgate_out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    int grid_x = (I >> 3) + ((sgw != nullptr && sgo != nullptr) ? 1 : 0);

    #define LSE(MT, MH, PC, P) \
        return launch_pdl_kernel( \
            shared_gate_up_silu_sgate_v2_kernel<MT, MH, PC, P>, \
            dim3(grid_x, 1, 1), dim3(160, 1, 1), 0, stream, P, \
            x, w8, s8, sgw, mid, sgo, M, I, K)

    #define DSE_PC(MT, MH) \
        do { \
            if (per_channel) { if (pdl) LSE(MT, MH, true, true); else LSE(MT, MH, true, false); } \
            else             { if (pdl) LSE(MT, MH, false, true); else LSE(MT, MH, false, false); } \
        } while (0)

    if (M <= 8)       DSE_PC(1, true);
    else if (M <= 16) DSE_PC(1, false);
    else              DSE_PC(2, false);

    #undef DSE_PC
    #undef LSE
    return -1;
}

int hb_sm120_fp8_gemv_bf16(
    uint64_t x_addr, uint64_t w8_addr, uint64_t s8_addr,
    uint64_t y_addr, uint64_t y2_addr, uint64_t ws_addr, uint64_t cnt_addr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_ym, int64_t stride_y2m, int split_n,
    int per_channel, int warps_k, int split_k, int use_pdl, uint64_t stream_addr) {

    (void)ws_addr; (void)cnt_addr; (void)split_k;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* w8 = reinterpret_cast<const uint8_t*>(w8_addr);
    const auto* s8 = reinterpret_cast<const float*>(s8_addr);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_addr);
    auto* y2 = reinterpret_cast<__nv_bfloat16*>(y2_addr ? y2_addr : y_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);

    #define LFP8(NT, WK, MT, MH, PC, P) \
        return launch_pdl_kernel( \
            fp8_gemv_v2_kernel<NT, WK, MT, MH, PC, P>, \
            dim3((N + NT * 8 - 1) / (NT * 8), 1, 1), dim3(WK * 32, 1, 1), 0, stream, P, \
            x, w8, s8, y, y2, M, N, K, stride_xm, stride_ym, stride_y2m, split_n)

    #define DFP8_PC(NT, WK, MT, MH) \
        do { \
            if (per_channel) { if (pdl) LFP8(NT, WK, MT, MH, true, true); else LFP8(NT, WK, MT, MH, true, false); } \
            else             { if (pdl) LFP8(NT, WK, MT, MH, false, true); else LFP8(NT, WK, MT, MH, false, false); } \
        } while (0)

    #define DFP8(NT, WK) \
        do { \
            if (M <= 8)       DFP8_PC(NT, WK, 1, true); \
            else if (M <= 16) DFP8_PC(NT, WK, 1, false); \
            else              DFP8_PC(NT, WK, 2, false); \
        } while (0)

    if (warps_k == 5) DFP8(2, 5);
    else DFP8(2, 4);

    #undef DFP8
    #undef DFP8_PC
    #undef LFP8
    return -1;
}

int hb_sm120_bf16_gemv_ba(
    uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint64_t y2_addr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_ym, int64_t stride_y2m, int split_n,
    int use_pdl, uint64_t stream_addr) {

    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(w_addr);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_addr);
    auto* y2 = reinterpret_cast<__nv_bfloat16*>(y2_addr ? y2_addr : y_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);

    #define LBA(MT, MH, P) \
        return launch_pdl_kernel( \
            bf16_gemv_ba_v2_kernel<MT, MH, P>, \
            dim3((N + 7) / 8, 1, 1), dim3(160, 1, 1), 0, stream, P, \
            x, w, y, y2, M, N, K, stride_xm, stride_ym, stride_y2m, split_n)

    if (M <= 8)       { if (pdl) LBA(1, true, true); else LBA(1, true, false); }
    else if (M <= 16) { if (pdl) LBA(1, false, true); else LBA(1, false, false); }
    else              { if (pdl) LBA(2, false, true); else LBA(2, false, false); }
    #undef LBA
    return -1;
}

int hb_sm120_router_2k_top10(
    uint64_t x_addr, uint64_t w_addr, uint64_t partial_ws_addr,
    uint64_t logits_ws_addr, uint64_t cnt_addr,
    uint64_t vt_lens_addr, int vt_bs,
    uint64_t out_weights_addr, uint64_t out_ids_addr,
    int M, int use_pdl, uint64_t stream_addr) {

    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(w_addr);
    auto* pws = reinterpret_cast<float*>(partial_ws_addr);
    auto* lws = reinterpret_cast<__nv_bfloat16*>(logits_ws_addr);
    auto* cnt = reinterpret_cast<int*>(cnt_addr);
    const auto* vt = reinterpret_cast<const int*>(vt_lens_addr);
    auto* ow = reinterpret_cast<float*>(out_weights_addr);
    auto* oi = reinterpret_cast<int*>(out_ids_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);

    int err = 0;
    #define LRG(MT, MH, P) \
        err = launch_pdl_kernel( \
            router_gemv_512x2560_tc_kernel<MT, MH, P>, \
            dim3(32, 5, 1), dim3(128, 1, 1), 0, stream, P, \
            x, w, pws, lws, cnt, M)

    if (M <= 8)       { if (pdl) LRG(1, true, true); else LRG(1, true, false); }
    else if (M <= 16) { if (pdl) LRG(1, false, true); else LRG(1, false, false); }
    else              { if (pdl) LRG(2, false, true); else LRG(2, false, false); }
    #undef LRG
    if (err != 0) return err;

    if (pdl) {
        return launch_pdl_kernel(
            router_softmax_top10_vt_kernel<true>,
            dim3(M, 1, 1), dim3(32, 1, 1), 0, stream, true,
            lws, vt, vt_bs, ow, oi, M);
    }
    return launch_pdl_kernel(
        router_softmax_top10_vt_kernel<false>,
        dim3(M, 1, 1), dim3(32, 1, 1), 0, stream, false,
        lws, vt, vt_bs, ow, oi, M);
}

int hb_sm120_router_softmax_top10_vt(
    uint64_t logits_addr, uint64_t vt_lens_addr, int vt_bs,
    uint64_t out_weights_addr, uint64_t out_ids_addr,
    int M, int use_pdl, uint64_t stream_addr) {

    const auto* lg = reinterpret_cast<const __nv_bfloat16*>(logits_addr);
    const auto* vt = reinterpret_cast<const int*>(vt_lens_addr);
    auto* ow = reinterpret_cast<float*>(out_weights_addr);
    auto* oi = reinterpret_cast<int*>(out_ids_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    if (pdl) {
        return launch_pdl_kernel(
            router_softmax_top10_vt_kernel<true>,
            dim3(M, 1, 1), dim3(32, 1, 1), 0, stream, true,
            lg, vt, vt_bs, ow, oi, M);
    }
    return launch_pdl_kernel(
        router_softmax_top10_vt_kernel<false>,
        dim3(M, 1, 1), dim3(32, 1, 1), 0, stream, false,
        lg, vt, vt_bs, ow, oi, M);
}

int hb_sm120_gdn_wy_output_only(
    uint64_t q_addr, uint64_t k_addr, uint64_t v_addr,
    uint64_t a_addr, uint64_t b_addr,
    uint64_t a_log_addr, uint64_t dt_bf16_addr, uint64_t dt_f32_addr,
    uint64_t h0_addr, uint64_t h0_idx64_addr, uint64_t h0_idx32_addr,
    uint64_t out_addr,
    int B, int T, int HK, int HV,
    int64_t q_sb, int64_t q_st, int64_t q_sh,
    int64_t k_sb, int64_t k_st, int64_t k_sh,
    int64_t v_sb, int64_t v_st, int64_t v_sh,
    int64_t a_sb, int64_t a_st,
    int64_t b_sb, int64_t b_st,
    float q_scale, int v_split, int use_pdl, uint64_t stream_addr) {

    const auto* q = reinterpret_cast<const __nv_bfloat16*>(q_addr);
    const auto* k = reinterpret_cast<const __nv_bfloat16*>(k_addr);
    const auto* v = reinterpret_cast<const __nv_bfloat16*>(v_addr);
    const auto* a = reinterpret_cast<const __nv_bfloat16*>(a_addr);
    const auto* b = reinterpret_cast<const __nv_bfloat16*>(b_addr);
    const auto* a_log = reinterpret_cast<const float*>(a_log_addr);
    const auto* dt_bf = reinterpret_cast<const __nv_bfloat16*>(dt_bf16_addr);
    const auto* dt_f32 = reinterpret_cast<const float*>(dt_f32_addr);
    const auto* h0 = reinterpret_cast<const __nv_bfloat16*>(h0_addr);
    const auto* idx64 = reinterpret_cast<const int64_t*>(h0_idx64_addr);
    const auto* idx32 = reinterpret_cast<const int32_t*>(h0_idx32_addr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);

    #define LGDN(VS, P) \
        return launch_pdl_kernel( \
            gdn_wy_output_only_v2_kernel<VS, P>, \
            dim3(VS, HV, B), dim3(128, 1, 1), 0, stream, P, \
            q, k, v, a, b, a_log, dt_bf, dt_f32, h0, idx64, idx32, out, \
            B, T, HK, HV, q_sb, q_st, q_sh, k_sb, k_st, k_sh, v_sb, v_st, v_sh, \
            a_sb, a_st, b_sb, b_st, q_scale)

    if (v_split == 2) {
        if (pdl) LGDN(2, true); else LGDN(2, false);
    } else {
        if (pdl) LGDN(4, true); else LGDN(4, false);
    }
    #undef LGDN
    return -1;
}

int hb_sm120_nvfp4_outproj_v3(
    uint64_t x_addr, uint64_t wq_addr, uint64_t bs_addr, uint64_t gs_addr,
    uint64_t y_addr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_qn, int64_t stride_sn, int64_t stride_ym,
    int per_channel, int use_pdl, uint64_t stream_addr) {

    if (M < 1 || M > 16 || K != 6144 || (N & 15) != 0) return -1;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* wq = reinterpret_cast<const uint8_t*>(wq_addr);
    const auto* bs = reinterpret_cast<const uint8_t*>(bs_addr);
    const auto* gs = reinterpret_cast<const float*>(gs_addr);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const dim3 grid(N >> 4, 1, 1);
    const dim3 block(192, 1, 1);

    #define LOP(MH, PC, P) \
        return launch_pdl_kernel( \
            nvfp4_outproj_v3_kernel<MH, PC, P>, \
            grid, block, 0, stream, P, \
            x, wq, bs, gs, y, M, N, K, stride_xm, stride_qn, stride_sn, stride_ym)

    if (M <= 8) {
        if (per_channel) { if (pdl) LOP(true, true, true); else LOP(true, true, false); }
        else             { if (pdl) LOP(true, false, true); else LOP(true, false, false); }
    } else {
        if (per_channel) { if (pdl) LOP(false, true, true); else LOP(false, true, false); }
        else             { if (pdl) LOP(false, false, true); else LOP(false, false, false); }
    }
    #undef LOP
    return -1;
}

int hb_sm120_hc_k2_up_mxfp6_perm(
    uint64_t normed_addr, uint64_t wq4_addr, uint64_t wq2_addr, uint64_t sf_addr,
    uint64_t t_in_addr, uint64_t out_addr,
    int M, int K, int HS, int lowrank, float inv_hc,
    int warps_per_cta, int t_raw_f32, int use_pdl, uint64_t stream_addr) {

    const auto* normed = reinterpret_cast<const __nv_bfloat16*>(normed_addr);
    const auto* wq4 = reinterpret_cast<const uint8_t*>(wq4_addr);
    const auto* wq2 = reinterpret_cast<const uint8_t*>(wq2_addr);
    const auto* sf = reinterpret_cast<const uint8_t*>(sf_addr);
    const void* t_in = reinterpret_cast<const void*>(t_in_addr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const bool raw = (t_raw_f32 != 0);
    if (warps_per_cta != 2 && warps_per_cta != 4) warps_per_cta = 4;

    #define LK2M(MT, MH, W, RAW, P) \
        return launch_pdl_kernel( \
            hc_k2_up_mxfp6_perm_kernel<MT, MH, W, RAW, P>, \
            dim3(HS / (4 * W), 1, 1), dim3(W * 32, 1, 1), 0, stream, P, \
            normed, wq4, wq2, sf, t_in, out, M, K, HS, lowrank, inv_hc)

    #define DK2M_R(W, RAW) \
        do { \
            if (M <= 8)       { if (pdl) LK2M(1, true, W, RAW, true); else LK2M(1, true, W, RAW, false); } \
            else if (M <= 16) { if (pdl) LK2M(1, false, W, RAW, true); else LK2M(1, false, W, RAW, false); } \
            else              { if (pdl) LK2M(2, false, W, RAW, true); else LK2M(2, false, W, RAW, false); } \
        } while (0)

    #define DK2M(W) do { if (raw) DK2M_R(W, true); else DK2M_R(W, false); } while (0)

    if (warps_per_cta == 2) DK2M(2);
    else DK2M(4);
    #undef DK2M
    #undef DK2M_R
    #undef LK2M
    return -1;
}

int hb_sm120_hc_k1_k2_fused_mxfp6(
    uint64_t normed_addr,
    uint64_t wd_q_addr, uint64_t wd_bs_addr, uint64_t wd_gs_addr,
    uint64_t wu_q4_addr, uint64_t wu_q2_addr, uint64_t wu_sf_addr,
    uint64_t inject_w_addr, uint64_t gate_partials_addr,
    uint64_t t_act_addr, uint64_t ws_addr, uint64_t cnt_addr, uint64_t bar_addr,
    uint64_t out_addr,
    int M, int K, int HS, int lowrank, float inv_hc,
    int use_pdl, uint64_t stream_addr) {

    if (M < 1 || M > 16 || K != 10240 || HS != 2560 || lowrank != 320) return -1;
    const auto* normed = reinterpret_cast<const __nv_bfloat16*>(normed_addr);
    const auto* wd_q = reinterpret_cast<const uint8_t*>(wd_q_addr);
    const auto* wd_bs = reinterpret_cast<const uint8_t*>(wd_bs_addr);
    const auto* wd_gs = reinterpret_cast<const float*>(wd_gs_addr);
    const auto* wu_q4 = reinterpret_cast<const uint8_t*>(wu_q4_addr);
    const auto* wu_q2 = reinterpret_cast<const uint8_t*>(wu_q2_addr);
    const auto* wu_sf = reinterpret_cast<const uint8_t*>(wu_sf_addr);
    const auto* inj_w = reinterpret_cast<const __nv_bfloat16*>(inject_w_addr);
    auto* gpart = reinterpret_cast<float*>(gate_partials_addr);
    auto* t_act = reinterpret_cast<__nv_bfloat16*>(t_act_addr);
    auto* ws = reinterpret_cast<float*>(ws_addr);
    auto* cnt = reinterpret_cast<int*>(cnt_addr);
    auto* bar = reinterpret_cast<int*>(bar_addr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const int grid_x = (inj_w != nullptr && gpart != nullptr) ? 168 : 160;

    #define LFHC(MH, P) \
        return launch_pdl_kernel( \
            hc_k1_k2_fused_mxfp6_kernel<MH, P>, \
            dim3(grid_x, 1, 1), dim3(160, 1, 1), 0, stream, P, \
            normed, wd_q, wd_bs, wd_gs, wu_q4, wu_q2, wu_sf, inj_w, gpart, \
            t_act, ws, cnt, bar, out, M, K, HS, lowrank, inv_hc)

    if (M <= 8) { if (pdl) LFHC(true, true); else LFHC(true, false); }
    else        { if (pdl) LFHC(false, true); else LFHC(false, false); }
    #undef LFHC
    return -1;
}

int hb_sm120_hc_k1_k2_fused_fp8(
    uint64_t normed_addr,
    uint64_t wd_q_addr, uint64_t wd_bs_addr, uint64_t wd_gs_addr,
    uint64_t wu_fp8_addr, uint64_t su_fp8_addr,
    uint64_t inject_w_addr, uint64_t gate_partials_addr,
    uint64_t t_act_addr, uint64_t ws_addr, uint64_t cnt_addr, uint64_t bar_addr,
    uint64_t out_addr,
    int M, int K, int HS, int lowrank, float inv_hc,
    int use_pdl, uint64_t stream_addr) {

    if (M < 1 || M > 16 || K != 10240 || HS != 2560 || lowrank != 320) return -1;
    const auto* normed = reinterpret_cast<const __nv_bfloat16*>(normed_addr);
    const auto* wd_q = reinterpret_cast<const uint8_t*>(wd_q_addr);
    const auto* wd_bs = reinterpret_cast<const uint8_t*>(wd_bs_addr);
    const auto* wd_gs = reinterpret_cast<const float*>(wd_gs_addr);
    const auto* wu_fp8 = reinterpret_cast<const uint8_t*>(wu_fp8_addr);
    const auto* su_fp8 = reinterpret_cast<const float*>(su_fp8_addr);
    const auto* inj_w = reinterpret_cast<const __nv_bfloat16*>(inject_w_addr);
    auto* gpart = reinterpret_cast<float*>(gate_partials_addr);
    auto* t_act = reinterpret_cast<__nv_bfloat16*>(t_act_addr);
    auto* ws = reinterpret_cast<float*>(ws_addr);
    auto* cnt = reinterpret_cast<int*>(cnt_addr);
    auto* bar = reinterpret_cast<int*>(bar_addr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const int grid_x = (inj_w != nullptr && gpart != nullptr) ? 168 : 160;

    #define LFHCF(MH, P) \
        return launch_pdl_kernel( \
            hc_k1_k2_fused_fp8_kernel<MH, P>, \
            dim3(grid_x, 1, 1), dim3(160, 1, 1), 0, stream, P, \
            normed, wd_q, wd_bs, wd_gs, wu_fp8, su_fp8, inj_w, gpart, \
            t_act, ws, cnt, bar, out, M, K, HS, lowrank, inv_hc)

    if (M <= 8) { if (pdl) LFHCF(true, true); else LFHCF(true, false); }
    else        { if (pdl) LFHCF(false, true); else LFHCF(false, false); }
    #undef LFHCF
    return -1;
}

int hb_sm120_hc_k1_k2_fused_nvfp4(
    uint64_t normed_addr,
    uint64_t wd_q_addr, uint64_t wd_bs_addr, uint64_t wd_gs_addr,
    uint64_t wu_q_addr, uint64_t wu_bs_addr, uint64_t wu_gs_addr,
    uint64_t inject_w_addr, uint64_t gate_partials_addr,
    uint64_t t_act_addr, uint64_t ws_addr, uint64_t cnt_addr, uint64_t bar_addr,
    uint64_t out_addr,
    int M, int K, int HS, int lowrank, float inv_hc,
    int use_pdl, uint64_t stream_addr) {

    if (M < 1 || M > 16 || K != 10240 || HS != 2560 || lowrank != 320) return -1;
    const auto* normed = reinterpret_cast<const __nv_bfloat16*>(normed_addr);
    const auto* wd_q = reinterpret_cast<const uint8_t*>(wd_q_addr);
    const auto* wd_bs = reinterpret_cast<const uint8_t*>(wd_bs_addr);
    const auto* wd_gs = reinterpret_cast<const float*>(wd_gs_addr);
    const auto* wu_q = reinterpret_cast<const uint8_t*>(wu_q_addr);
    const auto* wu_bs = reinterpret_cast<const uint8_t*>(wu_bs_addr);
    const auto* wu_gs = reinterpret_cast<const float*>(wu_gs_addr);
    const auto* inj_w = reinterpret_cast<const __nv_bfloat16*>(inject_w_addr);
    auto* gpart = reinterpret_cast<float*>(gate_partials_addr);
    auto* t_act = reinterpret_cast<__nv_bfloat16*>(t_act_addr);
    auto* ws = reinterpret_cast<float*>(ws_addr);
    auto* cnt = reinterpret_cast<int*>(cnt_addr);
    auto* bar = reinterpret_cast<int*>(bar_addr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const int grid_x = (inj_w != nullptr && gpart != nullptr) ? 168 : 160;

    #define LFHCN(MH, P) \
        return launch_pdl_kernel( \
            hc_k1_k2_fused_nvfp4_kernel<MH, P>, \
            dim3(grid_x, 1, 1), dim3(160, 1, 1), 0, stream, P, \
            normed, wd_q, wd_bs, wd_gs, wu_q, wu_bs, wu_gs, inj_w, gpart, \
            t_act, ws, cnt, bar, out, M, K, HS, lowrank, inv_hc)

    if (M <= 8) { if (pdl) LFHCN(true, true); else LFHCN(true, false); }
    else        { if (pdl) LFHCN(false, true); else LFHCN(false, false); }
    #undef LFHCN
    return -1;
}

int hb_sm120_hc_k2_up_nvfp4_perm(
    uint64_t normed_addr, uint64_t wq_addr, uint64_t bs_addr, uint64_t gs_addr,
    uint64_t t_in_addr, uint64_t out_addr,
    int M, int K, int HS, int lowrank, float inv_hc,
    int warps_per_cta, int t_raw_f32, int use_pdl, uint64_t stream_addr) {

    const auto* normed = reinterpret_cast<const __nv_bfloat16*>(normed_addr);
    const auto* wq = reinterpret_cast<const uint8_t*>(wq_addr);
    const auto* bs = reinterpret_cast<const uint8_t*>(bs_addr);
    const auto* gs = reinterpret_cast<const float*>(gs_addr);
    const void* t_in = reinterpret_cast<const void*>(t_in_addr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const bool raw = (t_raw_f32 != 0);
    if (warps_per_cta != 2 && warps_per_cta != 4) warps_per_cta = 4;

    #define LK2N(MT, MH, W, RAW, P) \
        return launch_pdl_kernel( \
            hc_k2_up_nvfp4_perm_kernel<MT, MH, W, RAW, P>, \
            dim3(HS / (4 * W), 1, 1), dim3(W * 32, 1, 1), 0, stream, P, \
            normed, wq, bs, gs, t_in, out, M, K, HS, lowrank, inv_hc)

    #define DK2N_R(W, RAW) \
        do { \
            if (M <= 8)       { if (pdl) LK2N(1, true, W, RAW, true); else LK2N(1, true, W, RAW, false); } \
            else if (M <= 16) { if (pdl) LK2N(1, false, W, RAW, true); else LK2N(1, false, W, RAW, false); } \
            else              { if (pdl) LK2N(2, false, W, RAW, true); else LK2N(2, false, W, RAW, false); } \
        } while (0)

    #define DK2N(W) do { if (raw) DK2N_R(W, true); else DK2N_R(W, false); } while (0)

    if (warps_per_cta == 2) DK2N(2);
    else DK2N(4);
    #undef DK2N
    #undef DK2N_R
    #undef LK2N
    return -1;
}

int hb_sm120_shared_gate_up_mxfp6_silu_sgate(
    uint64_t x_addr, uint64_t wq4_addr, uint64_t wq2_addr, uint64_t sf_addr,
    uint64_t sgate_w_addr, uint64_t mid_out_addr, uint64_t sgate_out_addr,
    int M, int I, int K, int use_pdl, uint64_t stream_addr) {

    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* wq4 = reinterpret_cast<const uint8_t*>(wq4_addr);
    const auto* wq2 = reinterpret_cast<const uint8_t*>(wq2_addr);
    const auto* sf = reinterpret_cast<const uint8_t*>(sf_addr);
    const auto* sgw = reinterpret_cast<const __nv_bfloat16*>(sgate_w_addr);
    auto* mid = reinterpret_cast<__nv_bfloat16*>(mid_out_addr);
    auto* sgo = reinterpret_cast<float*>(sgate_out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const int grid_x = (I >> 3) + ((sgw != nullptr && sgo != nullptr) ? 1 : 0);

    #define LSEM(MT, MH, P) \
        return launch_pdl_kernel( \
            shared_gate_up_mxfp6_silu_sgate_kernel<MT, MH, P>, \
            dim3(grid_x, 1, 1), dim3(160, 1, 1), 0, stream, P, \
            x, wq4, wq2, sf, sgw, mid, sgo, M, I, K)

    if (M <= 8)       { if (pdl) LSEM(1, true, true); else LSEM(1, true, false); }
    else if (M <= 16) { if (pdl) LSEM(1, false, true); else LSEM(1, false, false); }
    else              { if (pdl) LSEM(2, false, true); else LSEM(2, false, false); }
    #undef LSEM
    return -1;
}

int hb_sm120_mxfp6_gemv_bf16(
    uint64_t x_addr, uint64_t wq4_addr, uint64_t wq2_addr, uint64_t sf_addr,
    uint64_t y_addr, uint64_t y2_addr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_ym, int64_t stride_y2m, int split_n,
    int warps_k, int use_pdl, uint64_t stream_addr) {

    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* wq4 = reinterpret_cast<const uint8_t*>(wq4_addr);
    const auto* wq2 = reinterpret_cast<const uint8_t*>(wq2_addr);
    const auto* sf = reinterpret_cast<const uint8_t*>(sf_addr);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_addr);
    auto* y2 = reinterpret_cast<__nv_bfloat16*>(y2_addr ? y2_addr : y_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);

    #define LMX(NT, WK, MT, MH, P) \
        return launch_pdl_kernel( \
            mxfp6_gemv_bf16_kernel<NT, WK, MT, MH, P>, \
            dim3((N + NT * 8 - 1) / (NT * 8), 1, 1), dim3(WK * 32, 1, 1), 0, stream, P, \
            x, wq4, wq2, sf, y, y2, M, N, K, stride_xm, stride_ym, stride_y2m, split_n)

    #define DMX(NT, WK) \
        do { \
            if (M <= 8)       { if (pdl) LMX(NT, WK, 1, true, true); else LMX(NT, WK, 1, true, false); } \
            else if (M <= 16) { if (pdl) LMX(NT, WK, 1, false, true); else LMX(NT, WK, 1, false, false); } \
            else              { if (pdl) LMX(NT, WK, 2, false, true); else LMX(NT, WK, 2, false, false); } \
        } while (0)

    if (warps_k == 5) DMX(2, 5);
    else DMX(2, 4);
    #undef DMX
    #undef LMX
    return -1;
}

int hb_sm120_shared_gate_up_nvfp4_silu_sgate(
    uint64_t x_addr, uint64_t wq_addr, uint64_t bs_addr, uint64_t gs_addr,
    uint64_t sgate_w_addr, uint64_t mid_out_addr, uint64_t sgate_out_addr,
    int M, int I, int K, int per_channel, int use_pdl, uint64_t stream_addr) {

    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* wq = reinterpret_cast<const uint8_t*>(wq_addr);
    const auto* bs = reinterpret_cast<const uint8_t*>(bs_addr);
    const auto* gs = reinterpret_cast<const float*>(gs_addr);
    const auto* sgw = reinterpret_cast<const __nv_bfloat16*>(sgate_w_addr);
    auto* mid = reinterpret_cast<__nv_bfloat16*>(mid_out_addr);
    auto* sgo = reinterpret_cast<float*>(sgate_out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const int grid_x = (I >> 3) + ((sgw != nullptr && sgo != nullptr) ? 1 : 0);

    #define LSEN(MT, MH, PC, P) \
        return launch_pdl_kernel( \
            shared_gate_up_nvfp4_silu_sgate_kernel<MT, MH, PC, P>, \
            dim3(grid_x, 1, 1), dim3(160, 1, 1), 0, stream, P, \
            x, wq, bs, gs, sgw, mid, sgo, M, I, K)

    #define DSEN_PC(MT, MH) \
        do { \
            if (per_channel) { if (pdl) LSEN(MT, MH, true, true); else LSEN(MT, MH, true, false); } \
            else             { if (pdl) LSEN(MT, MH, false, true); else LSEN(MT, MH, false, false); } \
        } while (0)

    if (M <= 8)       DSEN_PC(1, true);
    else if (M <= 16) DSEN_PC(1, false);
    else              DSEN_PC(2, false);
    #undef DSEN_PC
    #undef LSEN
    return -1;
}

int hb_sm120_nvfp4_gemv_k64_bf16(
    uint64_t x_addr, uint64_t wq_addr, uint64_t bs_addr, uint64_t gs_addr,
    uint64_t y_addr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_qn, int64_t stride_sn, int64_t stride_ym,
    int per_channel, int warps_k, int use_pdl, uint64_t stream_addr) {

    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* wq = reinterpret_cast<const uint8_t*>(wq_addr);
    const auto* bs = reinterpret_cast<const uint8_t*>(bs_addr);
    const auto* gs = reinterpret_cast<const float*>(gs_addr);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);

    #define LN64(NT, WK, MT, MH, PC, P) \
        return launch_pdl_kernel( \
            nvfp4_gemv_k64_bf16_kernel<NT, WK, MT, MH, PC, P>, \
            dim3((N + NT * 8 - 1) / (NT * 8), 1, 1), dim3(WK * 32, 1, 1), 0, stream, P, \
            x, wq, bs, gs, y, M, N, K, stride_xm, stride_qn, stride_sn, stride_ym)

    #define DN64_PC(NT, WK, MT, MH) \
        do { \
            if (per_channel) { if (pdl) LN64(NT, WK, MT, MH, true, true); else LN64(NT, WK, MT, MH, true, false); } \
            else             { if (pdl) LN64(NT, WK, MT, MH, false, true); else LN64(NT, WK, MT, MH, false, false); } \
        } while (0)

    #define DN64(NT, WK) \
        do { \
            if (M <= 8)       DN64_PC(NT, WK, 1, true); \
            else if (M <= 16) DN64_PC(NT, WK, 1, false); \
            else              DN64_PC(NT, WK, 2, false); \
        } while (0)

    if (warps_k == 5) DN64(2, 5);
    else DN64(2, 4);
    #undef DN64
    #undef DN64_PC
    #undef LN64
    return -1;
}

int hb_sm120_se_fused_nvfp4(
    uint64_t x_addr,
    uint64_t gu_wq_addr, uint64_t gu_bs_addr, uint64_t gu_gs_addr,
    uint64_t dn_wq_addr, uint64_t dn_bs_addr, uint64_t dn_gs_addr,
    uint64_t sgate_w_addr,
    uint64_t mid_addr, uint64_t ws_addr, uint64_t cnt_addr, uint64_t bar_addr,
    uint64_t out_addr, uint64_t sgate_out_addr,
    int M, int I, int K, int per_channel, int use_pdl, uint64_t stream_addr) {

    if (M < 1 || M > 16 || I != 640 || K != 2560) return -1;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* gu_wq = reinterpret_cast<const uint8_t*>(gu_wq_addr);
    const auto* gu_bs = reinterpret_cast<const uint8_t*>(gu_bs_addr);
    const auto* gu_gs = reinterpret_cast<const float*>(gu_gs_addr);
    const auto* dn_wq = reinterpret_cast<const uint8_t*>(dn_wq_addr);
    const auto* dn_bs = reinterpret_cast<const uint8_t*>(dn_bs_addr);
    const auto* dn_gs = reinterpret_cast<const float*>(dn_gs_addr);
    const auto* sgw = reinterpret_cast<const __nv_bfloat16*>(sgate_w_addr);
    auto* mid = reinterpret_cast<__nv_bfloat16*>(mid_addr);
    auto* ws = reinterpret_cast<float*>(ws_addr);
    auto* cnt = reinterpret_cast<int*>(cnt_addr);
    auto* bar = reinterpret_cast<int*>(bar_addr);
    auto* out = reinterpret_cast<__nv_bfloat16*>(out_addr);
    auto* sgo = reinterpret_cast<float*>(sgate_out_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const int grid_x = (sgw != nullptr && sgo != nullptr) ? 161 : 160;

    #define LSEF(MH, PC, P) \
        return launch_pdl_kernel( \
            se_fused_nvfp4_kernel<MH, PC, P>, \
            dim3(grid_x, 1, 1), dim3(160, 1, 1), 0, stream, P, \
            x, gu_wq, gu_bs, gu_gs, dn_wq, dn_bs, dn_gs, sgw, \
            mid, ws, cnt, bar, out, sgo, M, I, K)

    #define DSEF_PC(MH) \
        do { \
            if (per_channel) { if (pdl) LSEF(MH, true, true); else LSEF(MH, true, false); } \
            else             { if (pdl) LSEF(MH, false, true); else LSEF(MH, false, false); } \
        } while (0)

    if (M <= 8) DSEF_PC(true);
    else        DSEF_PC(false);
    #undef DSEF_PC
    #undef LSEF
    return -1;
}

int hb_sm120_nvfp4_qkvz_ba_fused(
    uint64_t x_addr,
    uint64_t qkvz_wq_addr, uint64_t qkvz_bs_addr, uint64_t qkvz_gs_addr,
    uint64_t ba_w_addr,
    uint64_t out_qkv_addr, uint64_t out_z_addr,
    uint64_t out_b_addr, uint64_t out_a_addr,
    int M, int N_qkvz, int split_qkv, int N_ba, int split_ba, int K,
    int64_t stride_xm, int64_t stride_qn, int64_t stride_sn,
    int64_t stride_qkv_m, int64_t stride_z_m,
    int64_t stride_b_m, int64_t stride_a_m,
    int per_channel, int variant, int use_pdl, uint64_t stream_addr) {

    if (M < 1 || M > 16 || K != 2560 || (N_qkvz & 63) != 0 || (N_ba & 7) != 0) return -1;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* qw = reinterpret_cast<const uint8_t*>(qkvz_wq_addr);
    const auto* qb = reinterpret_cast<const uint8_t*>(qkvz_bs_addr);
    const auto* qg = reinterpret_cast<const float*>(qkvz_gs_addr);
    const auto* baw = reinterpret_cast<const __nv_bfloat16*>(ba_w_addr);
    auto* oqkv = reinterpret_cast<__nv_bfloat16*>(out_qkv_addr);
    auto* oz = reinterpret_cast<__nv_bfloat16*>(out_z_addr);
    auto* ob = reinterpret_cast<__nv_bfloat16*>(out_b_addr);
    auto* oa = reinterpret_cast<__nv_bfloat16*>(out_a_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const int ba_ctas = (N_ba + 7) >> 3;

    #define LQB(NT, MH, PC, P) \
        do { \
            const int q_ctas = (N_qkvz + (NT * 8) - 1) / (NT * 8); \
            return launch_pdl_kernel( \
                nvfp4_qkvz_ba_fused_kernel<NT, MH, PC, P>, \
                dim3(q_ctas + ba_ctas, 1, 1), dim3(160, 1, 1), 0, stream, P, \
                x, qw, qb, qg, baw, oqkv, oz, ob, oa, \
                M, N_qkvz, split_qkv, N_ba, split_ba, K, \
                stride_xm, stride_qn, stride_sn, stride_qkv_m, stride_z_m, stride_b_m, stride_a_m, \
                q_ctas); \
        } while (0)

    #define DQB_PC(NT, MH) \
        do { \
            if (per_channel) { if (pdl) LQB(NT, MH, true, true); else LQB(NT, MH, true, false); } \
            else             { if (pdl) LQB(NT, MH, false, true); else LQB(NT, MH, false, false); } \
        } while (0)

    #define DQB(NT) \
        do { \
            if (M <= 8) DQB_PC(NT, true); \
            else        DQB_PC(NT, false); \
        } while (0)

    if (variant == 1)      DQB(4);  // 512+12 = 524 CTAs (4 CTAs/SM, 1 wave!)
    else if (variant == 2) DQB(2);  // 1024+12 = 1036 CTAs (6 CTAs/SM, 1 wave!)
    else                   DQB(8);  // 256+12 = 268 CTAs
    #undef DQB
    #undef DQB_PC
    #undef LQB
    return -1;
}

int hb_sm120_nvfp4_outproj_v4(
    uint64_t x_addr, uint64_t wq_addr, uint64_t bs_addr, uint64_t gs_addr,
    uint64_t ws_addr, uint64_t cnt_addr, uint64_t y_addr,
    int M, int N, int K,
    int64_t stride_xm, int64_t stride_qn, int64_t stride_sn, int64_t stride_ym,
    int per_channel, int split_k, int use_pdl, uint64_t stream_addr) {

    if (M < 1 || M > 16 || K != 6144 || (N & 7) != 0) return -1;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_addr);
    const auto* wq = reinterpret_cast<const uint8_t*>(wq_addr);
    const auto* bs = reinterpret_cast<const uint8_t*>(bs_addr);
    const auto* gs = reinterpret_cast<const float*>(gs_addr);
    auto* ws = reinterpret_cast<float*>(ws_addr);
    auto* cnt = reinterpret_cast<int*>(cnt_addr);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_addr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_addr);
    const bool pdl = (use_pdl != 0);
    const int n_ctas = (N + 7) >> 3;

    #define LOP4(SK, MH, PC, P) \
        return launch_pdl_kernel( \
            nvfp4_outproj_v4_kernel<SK, MH, PC, P>, \
            dim3(n_ctas, SK, 1), dim3(192, 1, 1), 0, stream, P, \
            x, wq, bs, gs, ws, cnt, y, M, N, K, stride_xm, stride_qn, stride_sn, stride_ym)

    #define DOP4_PC(SK, MH) \
        do { \
            if (per_channel) { if (pdl) LOP4(SK, MH, true, true); else LOP4(SK, MH, true, false); } \
            else             { if (pdl) LOP4(SK, MH, false, true); else LOP4(SK, MH, false, false); } \
        } while (0)

    #define DOP4(SK) \
        do { \
            if (M <= 8) DOP4_PC(SK, true); \
            else        DOP4_PC(SK, false); \
        } while (0)

    if (split_k == 2) DOP4(2);
    else              DOP4(1);
    #undef DOP4
    #undef DOP4_PC
    #undef LOP4
    return -1;
}

}  // extern "C"
