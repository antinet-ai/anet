#pragma once

// Shared CACHE_ELEM_ENUM protocol for the host JIT compiler and NVRTC-compiled XQA source.
// Keep these as macros so kernel source can use them in preprocessor conditions.
#define ANET_EDGE_LLM_XQA_CACHE_ELEM_INPUT 0
#define ANET_EDGE_LLM_XQA_CACHE_ELEM_INT8 1
#define ANET_EDGE_LLM_XQA_CACHE_ELEM_FP8_E4M3 2

namespace xqa
{
namespace kernels
{

enum Data_type
{
    DATA_TYPE_BOOL,
    DATA_TYPE_FP16,
    DATA_TYPE_FP32,
    DATA_TYPE_INT4,
    DATA_TYPE_INT8,
    DATA_TYPE_INT32,
    DATA_TYPE_BF16,
    DATA_TYPE_E4M3,
    DATA_TYPE_E5M2
};

struct XQAKernelMetaInfo
{
    enum XQAKernelVariant
    {
        KERNEL_VARIANT_STANDARD,
        KERNEL_VARIANT_FULL_SMEM_HEAD_DIM512,
        KERNEL_VARIANT_FULL_SMEM_HEAD_DIM512_ROW_MAX_METHOD4,
        KERNEL_VARIANT_TILED_QKV_STAGING_HEAD_DIM512,
        KERNEL_VARIANT_2CTA_HEAD_DIM512,
    };
};

constexpr int kKV_CACHE_ELEM_INPUT{ANET_EDGE_LLM_XQA_CACHE_ELEM_INPUT};
constexpr int kKV_CACHE_ELEM_INT8{ANET_EDGE_LLM_XQA_CACHE_ELEM_INT8};
constexpr int kKV_CACHE_ELEM_FP8_E4M3{ANET_EDGE_LLM_XQA_CACHE_ELEM_FP8_E4M3};

} // namespace kernels
} // namespace xqa
