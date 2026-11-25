#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

namespace anet_edge_llm
{
namespace kernel
{

// Authoritative tile/template constraints for gemm_forward_cuda_new and gemv_forward_cuda_new.
// The plugin dispatcher (Int4GroupwiseGemmPlugin::enqueue) routes between the two kernels based
// on M and N alignment; keep these names referenced on both sides instead of hard-coding.
constexpr int32_t kGemmCtaN = 128; // gemm_forward_cuda_new requires N % kGemmCtaN == 0
constexpr int32_t kGemvMaxM = 6;   // gemv_forward_cuda_new has template instantiations for M=1..6

/*!
 * @brief INT4 group-wise quantized GEMV (matrix-vector multiplication)
 *
 * Optimized for batch size 1~4 (M=1~4). Performs: out = in @ W_dequantized
 * where W is INT4 quantized with group-wise scaling factors.
 *
 * @param in_feats Input features [M, K] (Primarily optimized for M ~ [1, 4])
 * @param kernel INT4 quantized weight matrix [N/2, K] in int8 (packed int4 format)
 * @param scaling_factors Group-wise scales [K/group_size, N]
 * @param out_feats Output features [M, N]
 * @param m Batch size
 * @param n Output dimension
 * @param k Input dimension
 * @param group_size Quantization group size
 * @param stream CUDA stream
 * @throws std::runtime_error if group or batch size are unsupported
 */
void gemv_forward_cuda_new(half const* in_feats, int8_t const* kernel, half const* scaling_factors, half* out_feats,
    int m, int n, int k, int group_size, cudaStream_t stream);

/*!
 * @brief INT4 group-wise quantized GEMM (matrix-matrix multiplication)
 *
 * Optimized for batch size > 1. Performs: out = in @ W_dequantized
 * where W is INT4 quantized with group-wise scaling factors.
 *
 * @param in_feats Input features [M, K]
 * @param kernel INT4 quantized weight matrix [N/2, K] in int8 (packed int4 format)
 * @param scaling_factors Group-wise scales [K/group_size, N]
 * @param out_feats Output features [M, N]
 * @param m Batch size
 * @param n Output dimension
 * @param k Input dimension
 * @param group_size Quantization group size
 * @param stream CUDA stream
 */
void gemm_forward_cuda_new(half const* in_feats, int8_t const* kernel, half const* scaling_factors, half* out_feats,
    int m, int n, int k, int group_size, cudaStream_t stream) noexcept;
} // namespace kernel
} // namespace anet_edge_llm
