#pragma once

#include "common-context.cuh"

// matmul with a tiny inner dimension, e.g. the hyper-connection stream mixing of NemoChonk (K = 3)
#define MM_SMALL_K_MAX_K 8
#define MM_SMALL_K_MAX_M 16

bool anet_cuda_should_use_mm_small_k(const anet_tensor * src0, const anet_tensor * src1, const anet_tensor * dst);

void anet_cuda_mul_mat_small_k(anet_backend_cuda_context & ctx, const anet_tensor * src0, const anet_tensor * src1, anet_tensor * dst);
