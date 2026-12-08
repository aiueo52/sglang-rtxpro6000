// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 aiueo52 and contributors

// Blackwell sm_120a zero-SMEM warp-shuffle RHT-256 kernels with PDL.
//
// Each warp (32 threads x 8 bf16 = 256 elements) performs:
//   - 128-bit vectorized uint4 loads/stores (LDG.E.128 / STG.E.128)
//   - GDN per-128-head RMSNorm via 4 half-warp __shfl_xor_sync ops (zero SMEM, zero __syncthreads)
//   - Exact 256-point Sylvester-Hadamard FWHT via 3 in-register + 5 warp-shuffle butterflies
//   - Optional SM90+/SM120 Programmatic Dependent Launch (griddepcontrol)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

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

template <bool USE_PDL>
__device__ __forceinline__ void pdl_finish_cta() {
    if constexpr (USE_PDL) {
        __threadfence();
        __syncthreads();
        pdl_trigger_dev(true);
    }
}

__device__ __forceinline__ void load_bf16x8_to_f32(const __nv_bfloat16* ptr, float v[8]) {
    uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(h[0]);
    float2 f1 = __bfloat1622float2(h[1]);
    float2 f2 = __bfloat1622float2(h[2]);
    float2 f3 = __bfloat1622float2(h[3]);
    v[0] = f0.x; v[1] = f0.y;
    v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y;
    v[6] = f3.x; v[7] = f3.y;
}

__device__ __forceinline__ void store_f32_to_bf16x8(__nv_bfloat16* ptr, const float v[8]) {
    uint4 out_u4;
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    h[0] = __floats2bfloat162_rn(v[0], v[1]);
    h[1] = __floats2bfloat162_rn(v[2], v[3]);
    h[2] = __floats2bfloat162_rn(v[4], v[5]);
    h[3] = __floats2bfloat162_rn(v[6], v[7]);
    *reinterpret_cast<uint4*>(ptr) = out_u4;
}

__device__ __forceinline__ void fwht256_warp_butterflies(float v[8], int lane) {
    // 3 in-register butterflies (strides 1, 2, 4)
    float a, b;
    a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
    a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
    a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;

    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
    a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
    a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;

    a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
    a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
    a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
    a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;

    // 5 warp-shuffle butterflies (strides 8, 16, 32, 64, 128)
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float peer = __shfl_xor_sync(0xffffffffu, v[k], mask);
            v[k] = hi ? (peer - v[k]) : (v[k] + peer);
        }
    }

    // Normalize by 1 / sqrt(256) = 0.0625f
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] *= 0.0625f;
    }
}

__device__ __forceinline__ void fwht256_warp_presigned(float v[8], float4 s0, float4 s1, int lane) {
    v[0] *= s0.x; v[1] *= s0.y; v[2] *= s0.z; v[3] *= s0.w;
    v[4] *= s1.x; v[5] *= s1.y; v[6] *= s1.z; v[7] *= s1.w;
    fwht256_warp_butterflies(v, lane);
}

template <int WARPS_PER_CTA, bool USE_PDL>
__global__ void rht256_forward_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const float* __restrict__ signs_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int total_blocks,
    int blocks_per_row,
    int64_t stride_xm,
    int64_t stride_om
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_id = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (blk_id < total_blocks) {
        const int64_t m = blk_id / blocks_per_row;
        const int64_t b = blk_id - m * blocks_per_row;
        const int64_t col = b * 256 + lane * 8;

        const float4* s4 = reinterpret_cast<const float4*>(signs_ptr);
        float4 s0 = s4[lane * 2];
        float4 s1 = s4[lane * 2 + 1];

        pdl_wait_dev(USE_PDL);
        float v[8];
        load_bf16x8_to_f32(x_ptr + m * stride_xm + col, v);
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s0.z; v[3] *= s0.w;
        v[4] *= s1.x; v[5] *= s1.y; v[6] *= s1.z; v[7] *= s1.w;
        fwht256_warp_butterflies(v, lane);
        store_f32_to_bf16x8(out_ptr + m * stride_om + col, v);
    }
    pdl_finish_cta<USE_PDL>();
}

template <int WARPS_PER_CTA, bool SIGMOID_GATE, bool NW_FP32, bool USE_PDL, bool HAS_Z_SCALE = false>
__global__ void fused_gated_rmsnorm_rht256_bf16_kernel(
    const __nv_bfloat16* x_ptr,
    const __nv_bfloat16* __restrict__ z_ptr,
    const void* __restrict__ nw_ptr,
    const float* __restrict__ signs_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    __nv_bfloat16* normed_ptr,
    const float* __restrict__ z_scale_ptr,
    int total_blocks,
    int blocks_per_row,
    int64_t stride_xm,
    int64_t stride_zm,
    int64_t stride_om,
    int64_t stride_nm,
    float eps
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_id = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (blk_id < total_blocks) {
        const int64_t m = blk_id / blocks_per_row;
        const int64_t b = blk_id - m * blocks_per_row;
        const int64_t col = b * 256 + lane * 8;

        // Independent weight & sign loads hoisted before pdl_wait
        const float4* s4 = reinterpret_cast<const float4*>(signs_ptr);
        float4 s0 = s4[lane * 2];
        float4 s1 = s4[lane * 2 + 1];
        float nw[8];
        if constexpr (NW_FP32) {
            const float4* nw4 = reinterpret_cast<const float4*>(nw_ptr);
            const int hlane = lane & 15;
            float4 a = nw4[hlane * 2];
            float4 b4 = nw4[hlane * 2 + 1];
            nw[0] = a.x; nw[1] = a.y; nw[2] = a.z; nw[3] = a.w;
            nw[4] = b4.x; nw[5] = b4.y; nw[6] = b4.z; nw[7] = b4.w;
        } else {
            load_bf16x8_to_f32(reinterpret_cast<const __nv_bfloat16*>(nw_ptr) + ((lane & 15) * 8), nw);
        }

        pdl_wait_dev(USE_PDL);
        float x[8], z[8];
        load_bf16x8_to_f32(x_ptr + m * stride_xm + col, x);
        load_bf16x8_to_f32(z_ptr + m * stride_zm + col, z);
        if constexpr (HAS_Z_SCALE) {
            const float zs = __bfloat162float(__float2bfloat16_rn(z_scale_ptr[m]));
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                z[k] = __bfloat162float(__float2bfloat16_rn(z[k] * zs));
            }
        }

        // 2 independent 128-element heads: lanes 0..15 and lanes 16..31
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum_sq = fmaf(x[k], x[k], sum_sq);
        }
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 1);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 2);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 4);
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 8);
        const float rstd = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);

        float yn[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sig = 1.0f / (1.0f + expf(-z[k]));
            float g = SIGMOID_GATE ? sig : (z[k] * sig);
            float val = x[k] * rstd * nw[k] * g;
            // Match baseline BF16 precision before rotation
            yn[k] = __bfloat162float(__float2bfloat16_rn(val));
        }

        if (normed_ptr != nullptr) {
            store_f32_to_bf16x8(normed_ptr + m * stride_nm + col, yn);
        }
        fwht256_warp_presigned(yn, s0, s1, lane);
        store_f32_to_bf16x8(out_ptr + m * stride_om + col, yn);
    }
    pdl_finish_cta<USE_PDL>();
}

template <int WARPS_PER_CTA, bool USE_PDL>
__global__ void fused_sigmoid_mul_rht256_bf16_kernel(
    __nv_bfloat16* __restrict__ out_ptr,
    __nv_bfloat16* gated_ptr,
    const __nv_bfloat16* attn_ptr,
    const __nv_bfloat16* __restrict__ gate_ptr,
    const float* __restrict__ signs_ptr,
    int total_blocks,
    int num_heads,
    int64_t attn_stride_row,
    int64_t out_stride_row,
    int64_t gated_stride_row,
    int64_t gate_stride_row,
    int64_t gate_stride_head
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk_id = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (blk_id < total_blocks) {
        const int64_t row = blk_id / num_heads;
        const int64_t head = blk_id - row * num_heads;
        const int64_t lane_off = lane * 8;

        const float4* s4 = reinterpret_cast<const float4*>(signs_ptr);
        float4 s0 = s4[lane * 2];
        float4 s1 = s4[lane * 2 + 1];

        pdl_wait_dev(USE_PDL);
        float a[8], g[8];
        load_bf16x8_to_f32(attn_ptr + row * attn_stride_row + head * 256 + lane_off, a);
        load_bf16x8_to_f32(gate_ptr + row * gate_stride_row + head * gate_stride_head + lane_off, g);

        float yn[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float val = a[k] / (1.0f + expf(-g[k]));
            yn[k] = __bfloat162float(__float2bfloat16_rn(val));
        }

        if (gated_ptr != nullptr) {
            store_f32_to_bf16x8(gated_ptr + row * gated_stride_row + head * 256 + lane_off, yn);
        }
        fwht256_warp_presigned(yn, s0, s1, lane);
        store_f32_to_bf16x8(out_ptr + row * out_stride_row + head * 256 + lane_off, yn);
    }
    pdl_finish_cta<USE_PDL>();
}

template <typename KernelFn, typename... Args>
inline int launch_kernel_ex(
    KernelFn kernel,
    int grid_x,
    int block_x,
    int use_pdl,
    cudaStream_t stream,
    Args... args
) {
    cudaLaunchConfig_t config = {};
    config.gridDim = dim3(grid_x, 1, 1);
    config.blockDim = dim3(block_x, 1, 1);
    config.dynamicSmemBytes = 0;
    config.stream = stream;

    cudaLaunchAttribute attr[1];
    if (use_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        config.attrs = attr;
        config.numAttrs = 1;
    } else {
        config.attrs = nullptr;
        config.numAttrs = 0;
    }
    cudaError_t err = cudaLaunchKernelEx(&config, kernel, args...);
    return static_cast<int>(err);
}

}  // namespace

extern "C" {

int hb_rht256_forward_bf16(
    uint64_t x_ptr,
    uint64_t signs_ptr,
    uint64_t out_ptr,
    int m,
    int blocks_per_row,
    int64_t stride_xm,
    int64_t stride_om,
    int warps_per_cta,
    int use_pdl,
    uint64_t stream_u64
) {
    const int total = m * blocks_per_row;
    if (total <= 0) return 0;
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const auto* sp = reinterpret_cast<const float*>(signs_ptr);
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);

    if (warps_per_cta == 1) {
        int grid = total;
        return use_pdl
            ? launch_kernel_ex(rht256_forward_bf16_kernel<1, true>, grid, 32, 1, stream, xp, sp, op, total, blocks_per_row, stride_xm, stride_om)
            : launch_kernel_ex(rht256_forward_bf16_kernel<1, false>, grid, 32, 0, stream, xp, sp, op, total, blocks_per_row, stride_xm, stride_om);
    } else if (warps_per_cta == 2) {
        int grid = (total + 1) / 2;
        return use_pdl
            ? launch_kernel_ex(rht256_forward_bf16_kernel<2, true>, grid, 64, 1, stream, xp, sp, op, total, blocks_per_row, stride_xm, stride_om)
            : launch_kernel_ex(rht256_forward_bf16_kernel<2, false>, grid, 64, 0, stream, xp, sp, op, total, blocks_per_row, stride_xm, stride_om);
    } else {
        int grid = (total + 3) / 4;
        return use_pdl
            ? launch_kernel_ex(rht256_forward_bf16_kernel<4, true>, grid, 128, 1, stream, xp, sp, op, total, blocks_per_row, stride_xm, stride_om)
            : launch_kernel_ex(rht256_forward_bf16_kernel<4, false>, grid, 128, 0, stream, xp, sp, op, total, blocks_per_row, stride_xm, stride_om);
    }
}

int hb_fused_gated_rmsnorm_rht256_bf16(
    uint64_t x_ptr,
    uint64_t z_ptr,
    uint64_t nw_ptr,
    uint64_t signs_ptr,
    uint64_t out_ptr,
    uint64_t normed_ptr,
    int m,
    int blocks_per_row,
    int64_t stride_xm,
    int64_t stride_zm,
    int64_t stride_om,
    int64_t stride_nm,
    float eps,
    int sigmoid_gate,
    int nw_fp32,
    int warps_per_cta,
    int use_pdl,
    uint64_t stream_u64
) {
    const int total = m * blocks_per_row;
    if (total <= 0) return 0;
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const auto* zp = reinterpret_cast<const __nv_bfloat16*>(z_ptr);
    const void* nwp = reinterpret_cast<const void*>(nw_ptr);
    const auto* sp = reinterpret_cast<const float*>(signs_ptr);
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    auto* np = reinterpret_cast<__nv_bfloat16*>(normed_ptr);
    const float* zsp = nullptr;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);

#define DISPATCH_NORM(W, SG, NWF, PDL_B) \
    launch_kernel_ex( \
        fused_gated_rmsnorm_rht256_bf16_kernel<W, SG, NWF, PDL_B, false>, \
        (total + (W) - 1) / (W), (W) * 32, (PDL_B) ? 1 : 0, stream, \
        xp, zp, nwp, sp, op, np, zsp, total, blocks_per_row, stride_xm, stride_zm, stride_om, stride_nm, eps)

#define DISPATCH_W(W) \
    if (sigmoid_gate) { \
        if (nw_fp32) return use_pdl ? DISPATCH_NORM(W, true, true, true) : DISPATCH_NORM(W, true, true, false); \
        else return use_pdl ? DISPATCH_NORM(W, true, false, true) : DISPATCH_NORM(W, true, false, false); \
    } else { \
        if (nw_fp32) return use_pdl ? DISPATCH_NORM(W, false, true, true) : DISPATCH_NORM(W, false, true, false); \
        else return use_pdl ? DISPATCH_NORM(W, false, false, true) : DISPATCH_NORM(W, false, false, false); \
    }

    if (warps_per_cta == 1) { DISPATCH_W(1) }
    else if (warps_per_cta == 2) { DISPATCH_W(2) }
    else { DISPATCH_W(4) }
#undef DISPATCH_W
#undef DISPATCH_NORM
}

int hb_fused_gated_rmsnorm_rht256_zscale_bf16(
    uint64_t x_ptr,
    uint64_t z_ptr,
    uint64_t nw_ptr,
    uint64_t signs_ptr,
    uint64_t out_ptr,
    uint64_t normed_ptr,
    uint64_t z_scale_ptr,
    int m,
    int blocks_per_row,
    int64_t stride_xm,
    int64_t stride_zm,
    int64_t stride_om,
    int64_t stride_nm,
    float eps,
    int sigmoid_gate,
    int nw_fp32,
    int warps_per_cta,
    int use_pdl,
    uint64_t stream_u64
) {
    const int total = m * blocks_per_row;
    if (total <= 0) return 0;
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const auto* zp = reinterpret_cast<const __nv_bfloat16*>(z_ptr);
    const void* nwp = reinterpret_cast<const void*>(nw_ptr);
    const auto* sp = reinterpret_cast<const float*>(signs_ptr);
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    auto* np = reinterpret_cast<__nv_bfloat16*>(normed_ptr);
    const auto* zsp = reinterpret_cast<const float*>(z_scale_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);

#define DISPATCH_NORM_ZS(W, SG, NWF, PDL_B) \
    launch_kernel_ex( \
        fused_gated_rmsnorm_rht256_bf16_kernel<W, SG, NWF, PDL_B, true>, \
        (total + (W) - 1) / (W), (W) * 32, (PDL_B) ? 1 : 0, stream, \
        xp, zp, nwp, sp, op, np, zsp, total, blocks_per_row, stride_xm, stride_zm, stride_om, stride_nm, eps)

#define DISPATCH_W_ZS(W) \
    if (sigmoid_gate) { \
        if (nw_fp32) return use_pdl ? DISPATCH_NORM_ZS(W, true, true, true) : DISPATCH_NORM_ZS(W, true, true, false); \
        else return use_pdl ? DISPATCH_NORM_ZS(W, true, false, true) : DISPATCH_NORM_ZS(W, true, false, false); \
    } else { \
        if (nw_fp32) return use_pdl ? DISPATCH_NORM_ZS(W, false, true, true) : DISPATCH_NORM_ZS(W, false, true, false); \
        else return use_pdl ? DISPATCH_NORM_ZS(W, false, false, true) : DISPATCH_NORM_ZS(W, false, false, false); \
    }

    if (warps_per_cta == 1) { DISPATCH_W_ZS(1) }
    else if (warps_per_cta == 2) { DISPATCH_W_ZS(2) }
    else { DISPATCH_W_ZS(4) }
#undef DISPATCH_W_ZS
#undef DISPATCH_NORM_ZS
}

int hb_fused_sigmoid_mul_rht256_bf16(
    uint64_t out_ptr,
    uint64_t gated_ptr,
    uint64_t attn_ptr,
    uint64_t gate_ptr,
    uint64_t signs_ptr,
    int m,
    int num_heads,
    int64_t attn_stride_row,
    int64_t out_stride_row,
    int64_t gated_stride_row,
    int64_t gate_stride_row,
    int64_t gate_stride_head,
    int warps_per_cta,
    int use_pdl,
    uint64_t stream_u64
) {
    const int total = m * num_heads;
    if (total <= 0) return 0;
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    auto* gop = reinterpret_cast<__nv_bfloat16*>(gated_ptr);
    const auto* ap = reinterpret_cast<const __nv_bfloat16*>(attn_ptr);
    const auto* gp = reinterpret_cast<const __nv_bfloat16*>(gate_ptr);
    const auto* sp = reinterpret_cast<const float*>(signs_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);

    if (warps_per_cta == 1) {
        int grid = total;
        return use_pdl
            ? launch_kernel_ex(fused_sigmoid_mul_rht256_bf16_kernel<1, true>, grid, 32, 1, stream, op, gop, ap, gp, sp, total, num_heads, attn_stride_row, out_stride_row, gated_stride_row, gate_stride_row, gate_stride_head)
            : launch_kernel_ex(fused_sigmoid_mul_rht256_bf16_kernel<1, false>, grid, 32, 0, stream, op, gop, ap, gp, sp, total, num_heads, attn_stride_row, out_stride_row, gated_stride_row, gate_stride_row, gate_stride_head);
    } else if (warps_per_cta == 2) {
        int grid = (total + 1) / 2;
        return use_pdl
            ? launch_kernel_ex(fused_sigmoid_mul_rht256_bf16_kernel<2, true>, grid, 64, 1, stream, op, gop, ap, gp, sp, total, num_heads, attn_stride_row, out_stride_row, gated_stride_row, gate_stride_row, gate_stride_head)
            : launch_kernel_ex(fused_sigmoid_mul_rht256_bf16_kernel<2, false>, grid, 64, 0, stream, op, gop, ap, gp, sp, total, num_heads, attn_stride_row, out_stride_row, gated_stride_row, gate_stride_row, gate_stride_head);
    } else {
        int grid = (total + 3) / 4;
        return use_pdl
            ? launch_kernel_ex(fused_sigmoid_mul_rht256_bf16_kernel<4, true>, grid, 128, 1, stream, op, gop, ap, gp, sp, total, num_heads, attn_stride_row, out_stride_row, gated_stride_row, gate_stride_row, gate_stride_head)
            : launch_kernel_ex(fused_sigmoid_mul_rht256_bf16_kernel<4, false>, grid, 128, 0, stream, op, gop, ap, gp, sp, total, num_heads, attn_stride_row, out_stride_row, gated_stride_row, gate_stride_row, gate_stride_head);
    }
}

}  // extern "C"
