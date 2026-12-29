#include "common-context.cuh"

#define CUDA_OPT_STEP_ADAMW_BLOCK_SIZE 256

void anet_cuda_opt_step_adamw(anet_backend_cuda_context & ctx, anet_tensor * dst);
