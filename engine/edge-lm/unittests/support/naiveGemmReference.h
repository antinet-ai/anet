#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

/*!
 * @brief GEMM/GEMV reference code (matrix-matrix multiplication)
 *
 *
 * @param in_feats Input features [M, K]
 * @param weight weight matrix [K, N]
 * @param out_feats Output features [M, N]
 * @param m Batch size
 * @param n Output dimension
 * @param k Input dimension
 * @param stream CUDA stream
 */
void naive_gemm_forward(half* in_feats, half* weight, half* out_feats, int m, int n, int k, cudaStream_t stream);