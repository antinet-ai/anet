#include "anet_runtime/micro/kernels/comparisons.h"

#include <cstdint>

#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
using XaCompareInt8Kernel = WORD32 (*)(WORD8*, const WORD8*, WORD32, WORD32,
                                       WORD32, const WORD8*, WORD32, WORD32,
                                       WORD32, WORD32, WORD32);

AnetRuntimeStatus EvalComparisonInt8NoBroadcastHiFi(AnetRuntimeContext* context,
                                               AnetRuntimeNode* node,
                                               const AnetRuntimeEvalTensor* input1,
                                               const AnetRuntimeEvalTensor* input2,
                                               XaCompareInt8Kernel xa_kernel) {
  static_assert(sizeof(bool) == sizeof(int8_t),
                "NNLib comparison kernels write 1-byte boolean outputs.");
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const auto* data = static_cast<const OpDataComparisons*>(node->user_data);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kComparisonsOutputTensor);
  if (!anet_runtime::micro::HaveSameShapes(input1, output)) {
    return kAnetRuntimeError;
  }

  const int flat_size = anet_runtime::micro::GetTensorShape(input1).FlatSize();

  int err = xa_kernel(
      anet_runtime::micro::GetTensorData<int8_t>(output),
      anet_runtime::micro::GetTensorData<int8_t>(input1), data->params.input1_offset,
      data->params.input1_shift, data->params.input1_multiplier,
      anet_runtime::micro::GetTensorData<int8_t>(input2), data->params.input2_offset,
      data->params.input2_shift, data->params.input2_multiplier,
      data->params.left_shift, flat_size);
  if (err != 0) {
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

AnetRuntimeStatus EqualEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor2);
  if (input1->type == kAnetRuntimeInt8 &&
      anet_runtime::micro::HaveSameShapes(input1, input2)) {
    return EvalComparisonInt8NoBroadcastHiFi(context, node, input1, input2,
                                             xa_nn_elm_equal_asym8sxasym8s);
  }
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return EqualEvalReference(context, node);
}

AnetRuntimeStatus NotEqualEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor2);
  if (input1->type == kAnetRuntimeInt8 &&
      anet_runtime::micro::HaveSameShapes(input1, input2)) {
    return EvalComparisonInt8NoBroadcastHiFi(context, node, input1, input2,
                                             xa_nn_elm_notequal_asym8sxasym8s);
  }
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return NotEqualEvalReference(context, node);
}

AnetRuntimeStatus GreaterEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor2);
  if (input1->type == kAnetRuntimeInt8 &&
      anet_runtime::micro::HaveSameShapes(input1, input2)) {
    return EvalComparisonInt8NoBroadcastHiFi(context, node, input1, input2,
                                             xa_nn_elm_greater_asym8sxasym8s);
  }
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return GreaterEvalReference(context, node);
}

AnetRuntimeStatus GreaterEqualEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor2);
  if (input1->type == kAnetRuntimeInt8 &&
      anet_runtime::micro::HaveSameShapes(input1, input2)) {
    return EvalComparisonInt8NoBroadcastHiFi(
        context, node, input1, input2, xa_nn_elm_greaterequal_asym8sxasym8s);
  }
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return GreaterEqualEvalReference(context, node);
}

AnetRuntimeStatus LessEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor2);
  if (input1->type == kAnetRuntimeInt8 &&
      anet_runtime::micro::HaveSameShapes(input1, input2)) {
    return EvalComparisonInt8NoBroadcastHiFi(context, node, input1, input2,
                                             xa_nn_elm_less_asym8sxasym8s);
  }
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return LessEvalReference(context, node);
}

AnetRuntimeStatus LessEqualEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  const AnetRuntimeEvalTensor* input1 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor1);
  const AnetRuntimeEvalTensor* input2 =
      anet_runtime::micro::GetEvalInput(context, node, kComparisonsInputTensor2);
  if (input1->type == kAnetRuntimeInt8 &&
      anet_runtime::micro::HaveSameShapes(input1, input2)) {
    return EvalComparisonInt8NoBroadcastHiFi(context, node, input1, input2,
                                             xa_nn_elm_lessequal_asym8sxasym8s);
  }
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return LessEqualEvalReference(context, node);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_EQUAL() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   EqualEval);
}

ANET_MICRO_RUNTIMERegistration Register_NOT_EQUAL() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   NotEqualEval);
}

ANET_MICRO_RUNTIMERegistration Register_GREATER() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   GreaterEval);
}

ANET_MICRO_RUNTIMERegistration Register_GREATER_EQUAL() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   GreaterEqualEval);
}

ANET_MICRO_RUNTIMERegistration Register_LESS() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   LessEval);
}

ANET_MICRO_RUNTIMERegistration Register_LESS_EQUAL() {
  return anet_runtime::micro::RegisterOp(ComparisonsInit, ComparisonsPrepare,
                                   LessEqualEval);
}

}  // namespace micro
}  // namespace anet_runtime
