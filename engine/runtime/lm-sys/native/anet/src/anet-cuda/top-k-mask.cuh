#include "common-context.cuh"

void anet_cuda_op_top_k_mask(anet_backend_cuda_context & ctx, anet_tensor * dst);

void anet_cuda_op_top_k_rows(anet_backend_cuda_context & ctx, anet_tensor * dst);
