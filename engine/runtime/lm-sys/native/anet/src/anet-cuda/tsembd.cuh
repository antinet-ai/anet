#include "common-context.cuh"

#define CUDA_TIMESTEP_EMBEDDING_BLOCK_SIZE 256

void anet_cuda_op_timestep_embedding(anet_backend_cuda_context & ctx, anet_tensor * dst);
