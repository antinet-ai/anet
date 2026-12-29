#include "common-context.cuh"

void sum_f32_cuda(anet_cuda_pool & pool, const float * x, float * dst, const int64_t ne, cudaStream_t stream);

void anet_cuda_op_sum(anet_backend_cuda_context & ctx, anet_tensor * dst);
