#include "common-context.cuh"

#define CUDA_PAD_REFLECT_1D_BLOCK_SIZE 256

void anet_cuda_op_pad_reflect_1d(anet_backend_cuda_context & ctx, anet_tensor * dst);
