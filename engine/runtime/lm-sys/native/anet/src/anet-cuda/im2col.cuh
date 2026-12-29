#include "common-context.cuh"

#define CUDA_IM2COL_BLOCK_SIZE 256

void anet_cuda_op_im2col(anet_backend_cuda_context & ctx, anet_tensor * dst);
void anet_cuda_op_im2col_3d(anet_backend_cuda_context & ctx, anet_tensor * dst);
