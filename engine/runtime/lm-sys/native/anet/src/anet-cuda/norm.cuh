#include "common.cuh"

void anet_cuda_op_norm(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_group_norm(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_rms_norm(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_rms_norm_fused(anet_backend_cuda_context & ctx, anet_tensor * dst, anet_tensor * mul_tensor);

void anet_cuda_op_rms_norm_fused_add(anet_backend_cuda_context & ctx,
                                     anet_tensor *               dst,
                                     anet_tensor *               mul_tensor,
                                     anet_tensor *               add_tensor);

void anet_cuda_op_rms_norm_back(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_l2_norm(anet_backend_cuda_context & ctx, anet_tensor * dst);
