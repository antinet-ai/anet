#include "common-context.cuh"

#define CUDA_COUNT_EQUAL_CHUNK_SIZE 128

void anet_cuda_count_equal(anet_backend_cuda_context & ctx, anet_tensor * dst);
