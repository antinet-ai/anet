#ifndef ANET_RUNTIME_MICRO_KERNELS_HARD_SWISH_H_
#define ANET_RUNTIME_MICRO_KERNELS_HARD_SWISH_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
extern const int kHardSwishInputTensor;
extern const int kHardSwishOutputTensor;

AnetRuntimeStatus HardSwishPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_HARD_SWISH_H_
