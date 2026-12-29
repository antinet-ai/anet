#include "common-context.cuh"

#define CUDA_TRI_BLOCK_SIZE 256

void anet_cuda_op_tri(anet_backend_cuda_context & ctx, anet_tensor * dst);
