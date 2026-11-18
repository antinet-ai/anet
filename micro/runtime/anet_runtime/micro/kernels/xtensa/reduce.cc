#include "anet_runtime/micro/kernels/internal/reference/reduce.h"

#include <new>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/mean.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_reduce.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

void* XtensaInitReduce(AnetRuntimeContext* context, const char* buffer,
                       size_t length) {
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(XtensaReduceOpData));

#if defined(VISION_P6)
  if (InitXtensaContext() != 0) {
    return nullptr;
  }
#endif
  return new (data) XtensaReduceOpData();
}

AnetRuntimeStatus XtensaPrepareMax(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  ANET_RUNTIME_ENSURE_OK(context, PrepareMinMaxHelper(context, node, op_data));
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  ANET_RUNTIME_ENSURE_OK(context, ReducePrepareMaxHifi(context, node));
#elif defined(VISION_P6)
  ANET_RUNTIME_ENSURE_OK(context, ReducePrepareVision(context, node));
#endif
  return kAnetRuntimeOk;
}

AnetRuntimeStatus XtensaPrepareMin(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  ANET_RUNTIME_ENSURE_OK(context, PrepareMinMaxHelper(context, node, op_data));
  // P6 FLK library does not support REDUCE_MIN
  return kAnetRuntimeOk;
}

AnetRuntimeStatus XtensaPrepareMean(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  ANET_RUNTIME_ENSURE_OK(context, PrepareMeanOrSumHelper(context, node, op_data));
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  ANET_RUNTIME_ENSURE_OK(context, ReducePrepareMeanHifi(context, node));
#endif
  return kAnetRuntimeOk;
}

AnetRuntimeStatus XtensaPrepareSum(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  return PrepareMeanOrSumHelper(context, node, op_data);
}

AnetRuntimeStatus XtensaPrepareAll(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  ANET_RUNTIME_ENSURE_OK(context, PrepareAllHelper(context, node, op_data));
  return kAnetRuntimeOk;
}

AnetRuntimeStatus XtensaEvalMean(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  XtensaReduceOpData* op_data_xtensa =
      static_cast<XtensaReduceOpData*>(node->user_data);
  OpDataReduce* op_data = &(op_data_xtensa->reference_op_data);
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  if (op_data_xtensa->is_hifi_supported) {
    return ReduceEvalMeanHifi(context, node, *op_data_xtensa);
  }
#endif
  return EvalMeanHelper(context, node, op_data);
}

AnetRuntimeStatus XtensaEvalMax(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  XtensaReduceOpData* op_data_xtensa =
      static_cast<XtensaReduceOpData*>(node->user_data);
  OpDataReduce* op_data = &(op_data_xtensa->reference_op_data);

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  if (op_data_xtensa->is_hifi_supported) {
    return ReduceEvalMaxHifi(context, node, *op_data_xtensa);
  }
  return EvalMaxHelper(context, node, op_data);
#elif defined(VISION_P6)
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kReduceInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kReduceOutputTensor);

  switch (input->type) {
    case kAnetRuntimeInt8:
      return ReduceEvalVision(*op_data_xtensa, input, output);
    default:
      // Use the reference EvalMax for all other cases.
      return EvalMaxHelper(context, node, op_data);
  }
#else
  return EvalMaxHelper(context, node, op_data);
#endif
}

AnetRuntimeStatus XtensaEvalMin(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  XtensaReduceOpData* op_data_xtensa =
      static_cast<XtensaReduceOpData*>(node->user_data);
  OpDataReduce* op_data = &(op_data_xtensa->reference_op_data);
  // P6 FLK library does not support REDUCE_MIN
  return EvalMinHelper(context, node, op_data);
}

AnetRuntimeStatus XtensaEvalSum(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpDataReduce* op_data =
      &(static_cast<XtensaReduceOpData*>(node->user_data)->reference_op_data);
  return EvalSumHelper(context, node, op_data);
}

AnetRuntimeStatus XtensaEvalAll(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  XtensaReduceOpData* op_data_xtensa =
      static_cast<XtensaReduceOpData*>(node->user_data);
  OpDataReduce* op_data = &(op_data_xtensa->reference_op_data);
  // P6 FLK library does not support REDUCE_MIN
  return EvalAllHelper(context, node, op_data);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_MEAN() {
  return anet_runtime::micro::RegisterOp(XtensaInitReduce, XtensaPrepareMean,
                                   XtensaEvalMean);
}

ANET_MICRO_RUNTIMERegistration Register_REDUCE_MAX() {
  return anet_runtime::micro::RegisterOp(XtensaInitReduce, XtensaPrepareMax,
                                   XtensaEvalMax);
}

ANET_MICRO_RUNTIMERegistration Register_REDUCE_MIN() {
  return anet_runtime::micro::RegisterOp(XtensaInitReduce, XtensaPrepareMin,
                                   XtensaEvalMin);
}

ANET_MICRO_RUNTIMERegistration Register_SUM() {
  return anet_runtime::micro::RegisterOp(XtensaInitReduce, XtensaPrepareSum,
                                   XtensaEvalSum);
}

ANET_MICRO_RUNTIMERegistration Register_REDUCE_ALL() {
  return anet_runtime::micro::RegisterOp(XtensaInitReduce, XtensaPrepareAll,
                                   XtensaEvalAll);
}

}  // namespace micro
}  // namespace anet_runtime
