#include "common-context.cuh"

#define CUDA_CPY_BLOCK_SIZE 64

void anet_cuda_cpy(anet_backend_cuda_context & ctx, const anet_tensor * src0, anet_tensor * src1);

void anet_cuda_dup(anet_backend_cuda_context & ctx, anet_tensor * dst);
