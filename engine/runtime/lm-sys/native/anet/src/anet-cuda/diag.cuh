#include "common-context.cuh"

#define CUDA_DIAG_BLOCK_SIZE 256

void anet_cuda_op_diag(anet_backend_cuda_context & ctx, anet_tensor * dst);
