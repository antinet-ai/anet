#include "common/trtInterop.h"

#define ANET_EDGE_LLM_CHECK_TRT_DATATYPE(name)                                                                               \
    static_assert(static_cast<int32_t>(anet_edge_llm::DataType::name) == static_cast<int32_t>(nvinfer1::DataType::name))
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kFLOAT);
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kHALF);
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kINT8);
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kINT32);
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kBOOL);
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kUINT8);
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kFP8);
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kBF16);
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kINT64);
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kINT4);
#if IS_TRT_RTX || NV_TENSORRT_MAJOR >= 11 || (NV_TENSORRT_MAJOR == 10 && NV_TENSORRT_MINOR >= 8)
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kFP4);
#endif
#if IS_TRT_RTX || NV_TENSORRT_MAJOR >= 11 || (NV_TENSORRT_MAJOR == 10 && NV_TENSORRT_MINOR >= 12)
ANET_EDGE_LLM_CHECK_TRT_DATATYPE(kE8M0);
static_assert(nvinfer1::EnumMax<nvinfer1::DataType>() == 12, "Add the new nvinfer1::DataType to anet_edge_llm::DataType");
#endif
#undef ANET_EDGE_LLM_CHECK_TRT_DATATYPE

namespace anet_edge_llm
{

static_assert(static_cast<int32_t>(logger::Severity::kINTERNAL_ERROR)
    == static_cast<int32_t>(nvinfer1::ILogger::Severity::kINTERNAL_ERROR));
static_assert(
    static_cast<int32_t>(logger::Severity::kERROR) == static_cast<int32_t>(nvinfer1::ILogger::Severity::kERROR));
static_assert(
    static_cast<int32_t>(logger::Severity::kWARNING) == static_cast<int32_t>(nvinfer1::ILogger::Severity::kWARNING));
static_assert(
    static_cast<int32_t>(logger::Severity::kINFO) == static_cast<int32_t>(nvinfer1::ILogger::Severity::kINFO));
static_assert(
    static_cast<int32_t>(logger::Severity::kVERBOSE) == static_cast<int32_t>(nvinfer1::ILogger::Severity::kVERBOSE));

TrtLogger& TrtLogger::instance() noexcept
{
    static TrtLogger* sInstance = new TrtLogger();
    return *sInstance;
}

} // namespace anet_edge_llm
