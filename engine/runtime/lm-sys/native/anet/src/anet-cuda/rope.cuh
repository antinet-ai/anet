#include "common-context.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void anet_cuda_op_rope(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_rope_back(anet_backend_cuda_context & ctx, anet_tensor * dst);

// out: the SET_ROWS or CPY that takes the rope result
void anet_cuda_op_rope_fused(anet_backend_cuda_context & ctx, anet_tensor * dst, anet_tensor * out);

void anet_cuda_op_rms_norm_mul_rope_fused(anet_backend_cuda_context & ctx, anet_tensor * rms_norm, anet_tensor * mul, anet_tensor * rope, anet_tensor * out);
