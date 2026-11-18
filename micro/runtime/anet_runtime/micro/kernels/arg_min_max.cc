#include "anet_runtime/micro/kernels/internal/reference/arg_min_max.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/reference/comparisons.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputTensor = 0;
constexpr int kAxis = 1;
constexpr int kOutputTensor = 0;

template <typename T1, typename T2, typename T3>
inline void ArgMinMaxHelper(const RuntimeShape& input1_shape,
                            const T1* input1_data, const T3* input2_data,
                            const RuntimeShape& output_shape, T2* output_data,
                            bool is_arg_max) {
  // Use Greater/Less from comparisons.h (formerly from kernels/micro_utils.h
  // which was deprecated). Same as gtl::Greater but used here to reduce
  // dependencies and binary size for micro environment.
  if (is_arg_max) {
    reference_ops::ArgMinMax(input1_shape, input1_data, input2_data,
                             output_shape, output_data,
                             reference_ops::GreaterFn<T1>());
  } else {
    reference_ops::ArgMinMax(input1_shape, input1_data, input2_data,
                             output_shape, output_data,
                             reference_ops::LessFn<T1>());
  }
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node, bool is_arg_max) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* axis =
      anet_runtime::micro::GetEvalInput(context, node, kAxis);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

#define ANET_RUNTIME_ARG_MIN_MAX(data_type, axis_type, output_type)       \
  ArgMinMaxHelper(anet_runtime::micro::GetTensorShape(input),              \
                  anet_runtime::micro::GetTensorData<data_type>(input),    \
                  anet_runtime::micro::GetTensorData<axis_type>(axis),     \
                  anet_runtime::micro::GetTensorShape(output),             \
                  anet_runtime::micro::GetTensorData<output_type>(output), \
                  is_arg_max)
  if (axis->type == kAnetRuntimeInt32) {
    if (output->type == kAnetRuntimeInt32) {
      switch (input->type) {
        case kAnetRuntimeFloat32:
          ANET_RUNTIME_ARG_MIN_MAX(float, int32_t, int32_t);
          break;
        case kAnetRuntimeInt8:
          ANET_RUNTIME_ARG_MIN_MAX(int8_t, int32_t, int32_t);
          break;
        default:
          MicroPrintf(
              "Only float32, uint8_t and int8_t are "
              "supported currently, got %s.",
              AnetRuntimeTypeGetName(input->type));
          return kAnetRuntimeError;
      }
    } else {
      MicroPrintf("Only int32_t are supported currently, got %s.",
                  AnetRuntimeTypeGetName(output->type));
      return kAnetRuntimeError;
    }
  } else {
    MicroPrintf("Only int32_t are supported currently, got %s.",
                AnetRuntimeTypeGetName(axis->type));
    return kAnetRuntimeError;
  }

#undef ANET_RUNTIME_ARG_MIN_MAX

  return kAnetRuntimeOk;
}

AnetRuntimeStatus ArgMinMaxPrepare(AnetRuntimeContext* context,
                                   AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* axis = micro_context->AllocateTempInputTensor(node, kAxis);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, axis->type, kAnetRuntimeInt32);
  ANET_RUNTIME_ENSURE(context, NumElements(axis) >= 1);
  const int input_rank = NumDimensions(input);
  ANET_RUNTIME_ENSURE(context, input_rank >= 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), input_rank - 1);
  if (IsConstantTensor(axis)) {
    int reduced_axis = GetTensorData<int32_t>(axis)[0];
    if (reduced_axis < 0) {
      reduced_axis += input_rank;
    }
    ANET_RUNTIME_ENSURE(context,
                        reduced_axis >= 0 && reduced_axis < input_rank);
    for (int input_dim = 0, output_dim = 0; input_dim < input_rank;
         ++input_dim) {
      if (input_dim == reduced_axis) {
        continue;
      }
      ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(input, input_dim),
                             SizeOfDimension(output, output_dim));
      ++output_dim;
    }
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ArgMinEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return Eval(context, node, false);
}

AnetRuntimeStatus ArgMaxEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return Eval(context, node, true);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_ARG_MAX() {
  return anet_runtime::micro::RegisterOp(nullptr, ArgMinMaxPrepare, ArgMaxEval);
}

ANET_MICRO_RUNTIMERegistration Register_ARG_MIN() {
  return anet_runtime::micro::RegisterOp(nullptr, ArgMinMaxPrepare, ArgMinEval);
}

}  // namespace micro
}  // namespace anet_runtime
