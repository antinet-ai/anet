#include "anet_runtime/micro/kernels/maximum_minimum.h"

#include <cstdint>

#include "anet_runtime/micro/kernels/internal/reference/maximum_minimum.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

template <typename OpType>
AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpContext op_context(context, node);

  switch (op_context.output->type) {
    case kAnetRuntimeFloat32:
      AnetRuntimeOperation<float, OpType>(context, node, op_context);
      break;
    case kAnetRuntimeInt8:
      AnetRuntimeOperation<int8_t, OpType>(context, node, op_context);
      break;
    case kAnetRuntimeInt16:
      AnetRuntimeOperation<int16_t, OpType>(context, node, op_context);
      break;
    case kAnetRuntimeInt32:
      AnetRuntimeOperation<int32_t, OpType>(context, node, op_context);
      break;
    case kAnetRuntimeInt64:
      AnetRuntimeOperation<int64_t, OpType>(context, node, op_context);
      break;
    default:
      MicroPrintf("Type %s (%d) is not supported by Maximum/Minimum.",
                  AnetRuntimeTypeGetName(op_context.output->type),
                  op_context.output->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_MAXIMUM() {
  return anet_runtime::micro::RegisterOp(nullptr, MaximumMinimumPrepare,
                                         Eval<MaximumOp>);
}

ANET_MICRO_RUNTIMERegistration Register_MINIMUM() {
  return anet_runtime::micro::RegisterOp(nullptr, MaximumMinimumPrepare,
                                         Eval<MinimumOp>);
}

}  // namespace micro
}  // namespace anet_runtime
