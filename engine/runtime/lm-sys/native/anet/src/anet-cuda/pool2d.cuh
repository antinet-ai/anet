#include "common-context.cuh"

#define CUDA_POOL2D_BLOCK_SIZE 256
#define CUDA_POOL2D_WARP_KERNEL_MIN_WINDOW 32

void anet_cuda_op_pool2d(anet_backend_cuda_context & ctx, anet_tensor * dst);
