#pragma once

#include "common-context.cuh"

bool anet_cuda_mul_mat_fp8(
        anet_backend_cuda_context & ctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst,
        const anet_tensor * weight_scale = nullptr);
