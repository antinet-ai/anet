#include "common.cuh"

#define CUDA_POOL2D_BLOCK_SIZE 256

void anet_cuda_op_pool2d(anet_backend_cuda_context & ctx, anet_tensor * dst);
