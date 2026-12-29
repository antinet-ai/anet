#include "common-context.cuh"

void sum_rows_f32_cuda(const float * x, float * dst, const int ncols, const int nrows, cudaStream_t stream);
void anet_cuda_op_sum_rows(anet_backend_cuda_context & ctx, anet_tensor * dst);
