#include "common-context.cuh"

#define CUDA_SOFTCAP_BLOCK_SIZE 256

void anet_cuda_op_softcap(anet_backend_cuda_context & ctx, anet_tensor * dst, anet_tensor * src);
