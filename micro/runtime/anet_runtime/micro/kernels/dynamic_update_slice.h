#ifndef ANET_RUNTIME_MICRO_KERNELS_DYNAMIC_UPDATE_SLICE_H_
#define ANET_RUNTIME_MICRO_KERNELS_DYNAMIC_UPDATE_SLICE_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
constexpr int kDynamicUpdateSliceOperandTensor = 0;
constexpr int kDynamicUpdateSliceUpdateTensor = 1;
constexpr int kDynamicUpdateSliceStartIndicesTensor = 2;
constexpr int kDynamicUpdateSliceOutputTensor = 0;

AnetRuntimeStatus PrepareDynamicUpdateSlice(AnetRuntimeContext* context,
                                       AnetRuntimeNode* node);

ANET_MICRO_RUNTIMERegistration Register_DYNAMIC_UPDATE_SLICE();

}  // namespace micro

using micro::kDynamicUpdateSliceOperandTensor;
using micro::kDynamicUpdateSliceOutputTensor;
using micro::kDynamicUpdateSliceStartIndicesTensor;
using micro::kDynamicUpdateSliceUpdateTensor;
using micro::Register_DYNAMIC_UPDATE_SLICE;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_DYNAMIC_UPDATE_SLICE_H_
