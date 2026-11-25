#pragma once

#if defined(CUTE_DSL_RMSNORM_ENABLED)

#include "kernels/cuteDslModuleLoader.h"

#if defined(CUTE_DSL_CUDA_ERROR_CHECK)
#undef CUTE_DSL_CUDA_ERROR_CHECK
#endif
#define CUTE_DSL_CUDA_ERROR_CHECK(error) ::anet_edge_llm::detail::recordCuteDslCudaError(static_cast<cudaError_t>(error))
#include "cutedsl_rmsnorm_all.h"
#undef CUTE_DSL_CUDA_ERROR_CHECK

#include "common/dataType.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace anet_edge_llm
{

//! Per-launch parameters for RMSNorm over a flattened [rows, hiddenSize] tensor.
struct CuteDslRmsNormParams
{
    void const* input{};
    void const* gamma{};
    void* output{};
    int32_t rows{};
    int32_t hiddenSize{};
    float rmsNormEps{};
    int32_t weightBeforeCast{};
    anet_edge_llm::DataType dataType{anet_edge_llm::DataType::kHALF};
};

//! Dispatches the homogeneous FP16/BF16 CuTe DSL RMSNorm AOT variants.
class CuteDslRmsNormRunner
{
public:
    CuteDslRmsNormRunner() = delete;

    static constexpr int32_t kMinRows{1};
    static constexpr int32_t kMaxRows{65536};

    static constexpr bool isSupportedHiddenSize(int32_t hiddenSize) noexcept
    {
        return hiddenSize == 4096 || hiddenSize == 5120 || hiddenSize == 7168 || hiddenSize == 8192;
    }

    static bool canImplement(
        int32_t rows, int32_t hiddenSize, int32_t smVersion, anet_edge_llm::DataType dataType) noexcept;
    static int32_t run(CuteDslRmsNormParams const& params, cudaStream_t stream) noexcept;

private:
    enum class Variant : int32_t
    {
        kNone,
        kFp16H4096Wbc0,
        kFp16H4096Wbc1,
        kFp16H5120Wbc0,
        kFp16H5120Wbc1,
        kFp16H7168Wbc0,
        kFp16H7168Wbc1,
        kFp16H8192Wbc0,
        kFp16H8192Wbc1,
        kBf16H4096Wbc0,
        kBf16H4096Wbc1,
        kBf16H5120Wbc0,
        kBf16H5120Wbc1,
        kBf16H7168Wbc0,
        kBf16H7168Wbc1,
        kBf16H8192Wbc0,
        kBf16H8192Wbc1,
    };

    static Variant selectVariant(int32_t hiddenSize, anet_edge_llm::DataType dataType, int32_t weightBeforeCast) noexcept;
    static bool ensureKernelModule(Variant variant, cudaStream_t stream) noexcept;

    static detail::LazyKernelModule<rmsnorm_fp16_h4096_wbc0_Kernel_Module_t> sFp16H4096Wbc0Module;
    static detail::LazyKernelModule<rmsnorm_fp16_h4096_wbc1_Kernel_Module_t> sFp16H4096Wbc1Module;
    static detail::LazyKernelModule<rmsnorm_fp16_h5120_wbc0_Kernel_Module_t> sFp16H5120Wbc0Module;
    static detail::LazyKernelModule<rmsnorm_fp16_h5120_wbc1_Kernel_Module_t> sFp16H5120Wbc1Module;
    static detail::LazyKernelModule<rmsnorm_fp16_h7168_wbc0_Kernel_Module_t> sFp16H7168Wbc0Module;
    static detail::LazyKernelModule<rmsnorm_fp16_h7168_wbc1_Kernel_Module_t> sFp16H7168Wbc1Module;
    static detail::LazyKernelModule<rmsnorm_fp16_h8192_wbc0_Kernel_Module_t> sFp16H8192Wbc0Module;
    static detail::LazyKernelModule<rmsnorm_fp16_h8192_wbc1_Kernel_Module_t> sFp16H8192Wbc1Module;
    static detail::LazyKernelModule<rmsnorm_bf16_h4096_wbc0_Kernel_Module_t> sBf16H4096Wbc0Module;
    static detail::LazyKernelModule<rmsnorm_bf16_h4096_wbc1_Kernel_Module_t> sBf16H4096Wbc1Module;
    static detail::LazyKernelModule<rmsnorm_bf16_h5120_wbc0_Kernel_Module_t> sBf16H5120Wbc0Module;
    static detail::LazyKernelModule<rmsnorm_bf16_h5120_wbc1_Kernel_Module_t> sBf16H5120Wbc1Module;
    static detail::LazyKernelModule<rmsnorm_bf16_h7168_wbc0_Kernel_Module_t> sBf16H7168Wbc0Module;
    static detail::LazyKernelModule<rmsnorm_bf16_h7168_wbc1_Kernel_Module_t> sBf16H7168Wbc1Module;
    static detail::LazyKernelModule<rmsnorm_bf16_h8192_wbc0_Kernel_Module_t> sBf16H8192Wbc0Module;
    static detail::LazyKernelModule<rmsnorm_bf16_h8192_wbc1_Kernel_Module_t> sBf16H8192Wbc1Module;
};

} // namespace anet_edge_llm

#endif // defined(CUTE_DSL_RMSNORM_ENABLED)
