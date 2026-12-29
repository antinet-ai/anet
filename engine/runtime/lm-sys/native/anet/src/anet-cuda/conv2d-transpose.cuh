#include "common-context.cuh"

#define CUDA_CONV2D_TRANSPOSE_BLOCK_SIZE 256

void anet_cuda_conv_2d_transpose_p0(anet_backend_cuda_context & ctx, anet_tensor * dst);
