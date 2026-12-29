#include "common-context.cuh"

#define CUDA_SOFT_MAX_BLOCK_SIZE 1024

void anet_cuda_op_soft_max(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_soft_max_back(anet_backend_cuda_context & ctx, anet_tensor * dst);
