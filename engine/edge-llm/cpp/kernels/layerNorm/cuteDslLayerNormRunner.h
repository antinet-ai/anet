#pragma once

#if defined(CUTE_DSL_LAYERNORM_ENABLED)

#include "kernels/cuteDslModuleLoader.h"

#if defined(CUTE_DSL_CUDA_ERROR_CHECK)
#undef CUTE_DSL_CUDA_ERROR_CHECK
#endif
#define CUTE_DSL_CUDA_ERROR_CHECK(error) ::anet_edge_llm::detail::recordCuteDslCudaError(static_cast<cudaError_t>(error))
#include "cutedsl_layernorm_all.h"
#undef CUTE_DSL_CUDA_ERROR_CHECK

#include "common/dataType.h"

#include <cstdint>
#include <cuda_runtime.h>
#include <limits>

namespace anet_edge_llm
{

//! Per-launch parameters for LayerNorm over a flattened [rows, hiddenSize] tensor.
//!
//! Input, gamma, and beta have one homogeneous FP16 or BF16 type. The kernel converts them to FP32 for the mean,
//! variance, normalization, and affine computation, then casts the final result to the input type.
struct CuteDslLayerNormParams
{
    void const* input{};
    void const* gamma{};
    void const* beta{};
    void* output{};
    int32_t rows{};
    int32_t hiddenSize{};
    float epsilon{};
    anet_edge_llm::DataType dataType{anet_edge_llm::DataType::kHALF};
};

//! Dispatches the homogeneous FP16/BF16 CuTe DSL LayerNorm AOT variants.
class CuteDslLayerNormRunner
{
public:
    CuteDslLayerNormRunner() = delete;

    static constexpr int32_t kMinRows{1};
    static constexpr int32_t kMaxRows{std::numeric_limits<int32_t>::max()};

    static constexpr bool isSupportedHiddenSize(int32_t hiddenSize) noexcept
    {
        return hiddenSize == 4096 || hiddenSize == 4097 || hiddenSize == 5120 || hiddenSize == 7168
            || hiddenSize == 8192;
    }

    static bool canImplement(
        int32_t rows, int32_t hiddenSize, int32_t smVersion, anet_edge_llm::DataType dataType) noexcept;
    static int32_t run(CuteDslLayerNormParams const& params, cudaStream_t stream) noexcept;

private:
    enum class Variant : int32_t
    {
        kNone,
        kFp16H4096,
        kFp16H4097,
        kFp16H5120,
        kFp16H7168,
        kFp16H8192,
        kBf16H4096,
        kBf16H4097,
        kBf16H5120,
        kBf16H7168,
        kBf16H8192,
    };

    static Variant selectVariant(int32_t hiddenSize, anet_edge_llm::DataType dataType) noexcept;
    static bool ensureKernelModule(Variant variant, cudaStream_t stream) noexcept;

    static detail::LazyKernelModule<layernorm_fp16_h4096_Kernel_Module_t> sFp16H4096Module;
    static detail::LazyKernelModule<layernorm_fp16_h4097_Kernel_Module_t> sFp16H4097Module;
    static detail::LazyKernelModule<layernorm_fp16_h5120_Kernel_Module_t> sFp16H5120Module;
    static detail::LazyKernelModule<layernorm_fp16_h7168_Kernel_Module_t> sFp16H7168Module;
    static detail::LazyKernelModule<layernorm_fp16_h8192_Kernel_Module_t> sFp16H8192Module;
    static detail::LazyKernelModule<layernorm_bf16_h4096_Kernel_Module_t> sBf16H4096Module;
    static detail::LazyKernelModule<layernorm_bf16_h4097_Kernel_Module_t> sBf16H4097Module;
    static detail::LazyKernelModule<layernorm_bf16_h5120_Kernel_Module_t> sBf16H5120Module;
    static detail::LazyKernelModule<layernorm_bf16_h7168_Kernel_Module_t> sBf16H7168Module;
    static detail::LazyKernelModule<layernorm_bf16_h8192_Kernel_Module_t> sBf16H8192Module;
};

} // namespace anet_edge_llm

#endif // defined(CUTE_DSL_LAYERNORM_ENABLED)
