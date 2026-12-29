#pragma once

#include "common-context.cuh"
#include "common-math.cuh"
#include "convert.cuh"

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        anet_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = anet_cuda_cast<float2>(v[0]);
        const float2 hi = anet_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

void anet_cuda_op_norm(anet_backend_cuda_context & ctx,
                       anet_tensor *               dst,
                       anet_tensor *               mul = nullptr,
                       anet_tensor *               add = nullptr);

void anet_cuda_op_group_norm(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_rms_norm(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_rms_norm_fused(anet_backend_cuda_context & ctx, anet_tensor * dst, anet_tensor * mul_tensor);

void anet_cuda_op_rms_norm_scale_fused(anet_backend_cuda_context & ctx, anet_tensor * dst, anet_tensor * scale_tensor);

void anet_cuda_op_rms_norm_fused_add(anet_backend_cuda_context & ctx,
                                     anet_tensor *               dst,
                                     anet_tensor *               mul_tensor,
                                     anet_tensor *               add_tensor);

void anet_cuda_op_rms_norm_back(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_l2_norm(anet_backend_cuda_context & ctx, anet_tensor * dst);

// [MUL by w ->] L2_NORM -> SCALE [-> MUL by f], w broadcasts over the rows, f is one value per channel/sample
void anet_cuda_op_l2_clip(anet_backend_cuda_context & ctx, const anet_tensor * x, const anet_tensor * w, const anet_tensor * l2_norm,
        const anet_tensor * scale, const anet_tensor * f, anet_tensor * dst);
