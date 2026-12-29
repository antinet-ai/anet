#include "common-context.cuh"

#define CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE 256

void anet_cuda_op_conv_transpose_1d(anet_backend_cuda_context & ctx, anet_tensor * dst);
