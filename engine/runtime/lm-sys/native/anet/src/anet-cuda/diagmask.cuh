#include "common.cuh"

#define CUDA_DIAG_MASK_INF_BLOCK_SIZE 32

void anet_cuda_op_diag_mask_inf(anet_backend_cuda_context & ctx, anet_tensor * dst);
