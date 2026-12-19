#ifndef ANET_RUNTIME_MICRO_KERNELS_LOGICAL_H_
#define ANET_RUNTIME_MICRO_KERNELS_LOGICAL_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
// Input/output tensor index.
extern const int kLogicalInputTensor1;
extern const int kLogicalInputTensor2;
extern const int kLogicalOutputTensor;

AnetRuntimeStatus LogicalPrepare(AnetRuntimeContext* context,
                                 AnetRuntimeNode* node);

AnetRuntimeStatus LogicalImpl(AnetRuntimeContext* context, AnetRuntimeNode* node,
                         bool (*func)(bool, bool));

bool LogicalOr(bool x, bool y);
bool LogicalAnd(bool x, bool y);

}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_LOGICAL_H_
