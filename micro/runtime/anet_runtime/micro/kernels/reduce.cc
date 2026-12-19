#include "anet_runtime/micro/kernels/internal/reference/reduce.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/mean.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/reduce.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

void* InitReduce(AnetRuntimeContext* context, const char* buffer, size_t length) {
  void* op_data =
      context->AllocatePersistentBuffer(context, sizeof(OpDataReduce));
  return new (op_data) OpDataReduce();
}

AnetRuntimeStatus PrepareMinMax(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return PrepareMinMaxHelper(context, node,
                             static_cast<OpDataReduce*>(node->user_data));
}

AnetRuntimeStatus PrepareMeanOrSum(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return PrepareMeanOrSumHelper(context, node,
                                static_cast<OpDataReduce*>(node->user_data));
}

AnetRuntimeStatus PrepareAll(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return PrepareAllHelper(context, node,
                          static_cast<OpDataReduce*>(node->user_data));
}

AnetRuntimeStatus EvalMean(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return EvalMeanHelper(context, node,
                        static_cast<OpDataReduce*>(node->user_data));
}

AnetRuntimeStatus EvalMax(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpDataReduce* op_data = static_cast<OpDataReduce*>(node->user_data);
  return EvalMaxHelper(context, node, op_data);
}

AnetRuntimeStatus EvalMin(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpDataReduce* op_data = static_cast<OpDataReduce*>(node->user_data);
  return EvalMinHelper(context, node, op_data);
}

AnetRuntimeStatus EvalSum(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return EvalSumHelper(context, node,
                       static_cast<OpDataReduce*>(node->user_data));
}

AnetRuntimeStatus EvalAll(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpDataReduce* op_data = static_cast<OpDataReduce*>(node->user_data);
  return EvalAllHelper(context, node, op_data);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_MEAN() {
  return anet_runtime::micro::RegisterOp(InitReduce, PrepareMeanOrSum, EvalMean);
}

ANET_MICRO_RUNTIMERegistration Register_REDUCE_MAX() {
  return anet_runtime::micro::RegisterOp(InitReduce, PrepareMinMax, EvalMax);
}

ANET_MICRO_RUNTIMERegistration Register_REDUCE_MIN() {
  return anet_runtime::micro::RegisterOp(InitReduce, PrepareMinMax, EvalMin);
}

ANET_MICRO_RUNTIMERegistration Register_SUM() {
  return anet_runtime::micro::RegisterOp(InitReduce, PrepareMeanOrSum, EvalSum);
}

ANET_MICRO_RUNTIMERegistration Register_REDUCE_ALL() {
  return anet_runtime::micro::RegisterOp(InitReduce, PrepareAll, EvalAll);
}

}  // namespace micro
}  // namespace anet_runtime
