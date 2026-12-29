#include "common-context.cuh"

#define CUDA_ARGSORT_BLOCK_SIZE 1024

void anet_cuda_op_argsort(anet_backend_cuda_context & ctx, anet_tensor * dst);

int anet_cuda_chunk_nrows(const size_t row_bytes, const int64_t nrows);

#ifdef ANET_CUDA_USE_CUB
void argsort_f32_i32_cuda_cub(anet_cuda_pool & pool,
                              const float *    x,
                              int *            dst,
                              const int        ncols,
                              const int        nrows,
                              anet_sort_order  order,
                              cudaStream_t     stream);
#endif  // ANET_CUDA_USE_CUB
void argsort_f32_i32_cuda_bitonic(const float *   x,
                                  int *           dst,
                                  const int       ncols,
                                  const int       nrows,
                                  anet_sort_order order,
                                  cudaStream_t    stream);
