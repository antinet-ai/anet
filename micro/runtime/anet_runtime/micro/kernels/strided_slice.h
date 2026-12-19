#ifndef ANET_RUNTIME_MICRO_KERNELS_STRIDED_SLICE_H_
#define ANET_RUNTIME_MICRO_KERNELS_STRIDED_SLICE_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
constexpr int kStridedSliceInputTensor = 0;
constexpr int kStridedSliceBeginTensor = 1;
constexpr int kStridedSliceEndTensor = 2;
constexpr int kStridedSliceStridesTensor = 3;
constexpr int kStridedSliceOutputTensor = 0;

void* StridedSliceInit(AnetRuntimeContext* context, const char* buffer,
                       size_t length);

AnetRuntimeStatus StridedSlicePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro

using micro::kStridedSliceBeginTensor;
using micro::kStridedSliceEndTensor;
using micro::kStridedSliceInputTensor;
using micro::kStridedSliceOutputTensor;
using micro::kStridedSliceStridesTensor;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_STRIDED_SLICE_H_
