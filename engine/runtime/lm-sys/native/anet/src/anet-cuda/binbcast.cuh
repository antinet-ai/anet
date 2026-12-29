#include "common-context.cuh"

void anet_cuda_op_repeat(anet_backend_cuda_context & ctx, anet_tensor * dst);
void anet_cuda_op_add(anet_backend_cuda_context & ctx, anet_tensor * dst);
void anet_cuda_op_sub(anet_backend_cuda_context & ctx, anet_tensor * dst);
void anet_cuda_op_mul(anet_backend_cuda_context & ctx, anet_tensor * dst);
void anet_cuda_op_div(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_repeat_back(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_fused_add(anet_backend_cuda_context & ctx, anet_tensor * dst, int n_fuse);
void anet_cuda_op_fused_mul(anet_backend_cuda_context & ctx, anet_tensor * dst, int n_fuse);
