#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void anet_cuda_op_rope(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_rope_back(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_rope_fused(anet_backend_cuda_context & ctx, anet_tensor * dst, anet_tensor * set_rows);
