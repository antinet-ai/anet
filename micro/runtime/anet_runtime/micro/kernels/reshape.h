#ifndef ANET_RUNTIME_MICRO_KERNELS_RESHAPE_H_
#define ANET_RUNTIME_MICRO_KERNELS_RESHAPE_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
constexpr int kReshapeInputTensor = 0;
constexpr int kReshapeOutputTensor = 0;

AnetRuntimeStatus PrepareReshapeReference(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro

using micro::kReshapeInputTensor;
using micro::kReshapeOutputTensor;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_RESHAPE_H_
