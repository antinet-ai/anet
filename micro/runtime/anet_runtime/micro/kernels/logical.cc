#include "anet_runtime/micro/kernels/logical.h"

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/reference/binary_function.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus LogicalOrEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return LogicalImpl(context, node, LogicalOr);
}

AnetRuntimeStatus LogicalAndEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return LogicalImpl(context, node, LogicalAnd);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_LOGICAL_OR() {
  return anet_runtime::micro::RegisterOp(nullptr, LogicalPrepare,
                                         LogicalOrEval);
}

ANET_MICRO_RUNTIMERegistration Register_LOGICAL_AND() {
  return anet_runtime::micro::RegisterOp(nullptr, LogicalPrepare,
                                         LogicalAndEval);
}

}  // namespace micro
}  // namespace anet_runtime
