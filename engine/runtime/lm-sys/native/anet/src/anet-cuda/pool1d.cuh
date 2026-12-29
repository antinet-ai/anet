#include "common-context.cuh"

#define CUDA_POOL1D_BLOCK_SIZE 256
#define CUDA_POOL1D_ROW_MIN_IW 256

void anet_cuda_op_pool1d(anet_backend_cuda_context & ctx, anet_tensor * dst);
