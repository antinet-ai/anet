#ifndef ANET_RUNTIME_MICRO_KERNELS_MAXIMUM_MINIMUM_H_
#define ANET_RUNTIME_MICRO_KERNELS_MAXIMUM_MINIMUM_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/maximum_minimum.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
// This file has a reference implementation of TFMaximum/TFMinimum.
inline constexpr int kMaximumMinimumInputTensor1 = 0;
inline constexpr int kMaximumMinimumInputTensor2 = 1;
inline constexpr int kMaximumMinimumOutputTensor = 0;

struct OpContext {
  OpContext(AnetRuntimeContext* context, AnetRuntimeNode* node) {
    input1 =
        anet_runtime::micro::GetEvalInput(context, node, kMaximumMinimumInputTensor1);
    input2 =
        anet_runtime::micro::GetEvalInput(context, node, kMaximumMinimumInputTensor2);
    output = anet_runtime::micro::GetEvalOutput(context, node,
                                          kMaximumMinimumOutputTensor);
  }
  const AnetRuntimeEvalTensor* input1;
  const AnetRuntimeEvalTensor* input2;
  AnetRuntimeEvalTensor* output;
};

struct MaximumOp {
  template <typename data_type>
  static data_type op(data_type el1, data_type el2) {
    return el1 > el2 ? el1 : el2;
  }
};

struct MinimumOp {
  template <typename data_type>
  static data_type op(data_type el1, data_type el2) {
    return el1 < el2 ? el1 : el2;
  }
};

inline AnetRuntimeStatus MaximumMinimumPrepare(AnetRuntimeContext* context,
                                               AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input1 =
      micro_context->AllocateTempInputTensor(node, kMaximumMinimumInputTensor1);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 =
      micro_context->AllocateTempInputTensor(node, kMaximumMinimumInputTensor2);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(
      node, kMaximumMinimumOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, output->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input2->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckBroadcastOutputShape(context, input1, input2, output));
  micro_context->DeallocateTempAnetRuntimeTensor(input1);
  micro_context->DeallocateTempAnetRuntimeTensor(input2);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

template <typename data_type, typename op_type>
void AnetRuntimeOperation(AnetRuntimeContext* context, AnetRuntimeNode* node,
                     const OpContext& op_context) {
  reference_ops::MaximumMinimumBroadcastSlow(
      anet_runtime::micro::GetTensorShape(op_context.input1),
      anet_runtime::micro::GetTensorData<data_type>(op_context.input1),
      anet_runtime::micro::GetTensorShape(op_context.input2),
      anet_runtime::micro::GetTensorData<data_type>(op_context.input2),
      anet_runtime::micro::GetTensorShape(op_context.output),
      anet_runtime::micro::GetTensorData<data_type>(op_context.output),
      op_type::template op<data_type>);
}

ANET_MICRO_RUNTIMERegistration Register_MAXIMUM();

ANET_MICRO_RUNTIMERegistration Register_MINIMUM();

#if defined(CMSIS_NN)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8.
ANET_MICRO_RUNTIMERegistration Register_MAXIMUM_INT8();

// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8.
ANET_MICRO_RUNTIMERegistration Register_MINIMUM_INT8();

#else
// Note that while this block gets used for both reference and optimized kernels
// that do not have any specialized implementations, the only goal here is to
// define fallback implementation that allow reference kernels to still be used
// from applications that call a more specific kernel variant.
inline ANET_MICRO_RUNTIMERegistration Register_MAXIMUM_INT8() { return Register_MAXIMUM(); }

inline ANET_MICRO_RUNTIMERegistration Register_MINIMUM_INT8() { return Register_MINIMUM(); }

#endif

}  // namespace micro

using micro::kMaximumMinimumInputTensor1;
using micro::kMaximumMinimumInputTensor2;
using micro::kMaximumMinimumOutputTensor;

using micro::MaximumOp;
using micro::MinimumOp;
using micro::OpContext;
using micro::Register_MAXIMUM;
using micro::Register_MAXIMUM_INT8;
using micro::Register_MINIMUM;
using micro::Register_MINIMUM_INT8;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_MAXIMUM_MINIMUM_H_
