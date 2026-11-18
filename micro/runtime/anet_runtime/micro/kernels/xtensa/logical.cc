#include "anet_runtime/micro/kernels/logical.h"

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/reference/binary_function.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
AnetRuntimeStatus HiFiLogicalImpl(AnetRuntimeContext* context, AnetRuntimeNode* node,
                             bool (*func)(bool, bool)) {
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kLogicalInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kLogicalInputTensor2);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kLogicalOutputTensor);

  int err = 0;
  const int8_t *input1_data_ptr, *input2_data_ptr;
  int8_t* output_data_ptr;
  RuntimeShape input1_shape = anet_runtime::micro::GetTensorShape(input1);
  RuntimeShape input2_shape = anet_runtime::micro::GetTensorShape(input2);
  RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);
  const int flat_size =
      MatchingFlatSize(input1_shape, input2_shape, output_shape);

  input1_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(input1);
  input2_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(input2);
  output_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(output);

  if (func == LogicalAnd) {
    err = xa_nn_elm_logicaland_boolxbool_bool(output_data_ptr, input1_data_ptr,
                                              input2_data_ptr, flat_size);
    ANET_RUNTIME_ENSURE(context, err == 0);
  } else if (func == LogicalOr) {
    err = xa_nn_elm_logicalor_boolxbool_bool(output_data_ptr, input1_data_ptr,
                                             input2_data_ptr, flat_size);
    ANET_RUNTIME_ENSURE(context, err == 0);
  } else {
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

AnetRuntimeStatus LogicalOrEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kLogicalInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kLogicalInputTensor2);

  if (anet_runtime::micro::HaveSameShapes(input1, input2)) {
    return HiFiLogicalImpl(context, node, LogicalOr);
  } else {
    return LogicalImpl(context, node, LogicalOr);
  }
#else
  return LogicalImpl(context, node, LogicalOr);
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
}

AnetRuntimeStatus LogicalAndEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFI4) || defined(HIFI5)
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kLogicalInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kLogicalInputTensor2);

  if (anet_runtime::micro::HaveSameShapes(input1, input2)) {
    return HiFiLogicalImpl(context, node, LogicalAnd);
  } else {
    return LogicalImpl(context, node, LogicalAnd);
  }
#else
  return LogicalImpl(context, node, LogicalAnd);
#endif  // defined(HIFI4) || defined(HIFI5)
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
