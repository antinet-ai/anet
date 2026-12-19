#pragma once
#include "common.cuh"

#define CUDA_CONV2D_BLOCK_SIZE 256
void anet_cuda_op_conv2d(anet_backend_cuda_context & ctx, anet_tensor * dst);
