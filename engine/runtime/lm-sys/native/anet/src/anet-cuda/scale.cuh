#include "common-context.cuh"

#define CUDA_SCALE_BLOCK_SIZE 256

void anet_cuda_op_scale(anet_backend_cuda_context & ctx, anet_tensor * dst);
