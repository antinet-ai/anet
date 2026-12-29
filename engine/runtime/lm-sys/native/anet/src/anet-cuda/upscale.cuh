#include "common-context.cuh"

#define CUDA_UPSCALE_BLOCK_SIZE 256

void anet_cuda_op_upscale(anet_backend_cuda_context & ctx, anet_tensor * dst);
