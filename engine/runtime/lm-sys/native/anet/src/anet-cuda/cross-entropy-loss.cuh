#include "common-context.cuh"

#define CUDA_CROSS_ENTROPY_LOSS_BLOCK_SIZE 256

void anet_cuda_cross_entropy_loss(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_cross_entropy_loss_back(anet_backend_cuda_context & ctx, anet_tensor * dst);
