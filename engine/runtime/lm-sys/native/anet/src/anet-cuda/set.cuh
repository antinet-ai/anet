#pragma once

#include "common-context.cuh"

#define CUDA_SET_BLOCK_SIZE 256

void anet_cuda_op_set(anet_backend_cuda_context & ctx, anet_tensor * dst);
