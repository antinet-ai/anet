#include "anet_runtime/micro/kernels/internal/reference/log_softmax.h"

#include <cstddef>
#include <cstdint>

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

// used only with quantized data
struct LogSoftmaxOpData {
  int32_t input_multiplier;
  int32_t input_left_shift;
  int32_t reverse_scaling_divisor;
  int32_t reverse_scaling_right_shift;
  int diff_min;
  size_t outer_size;  // number of tensor elements skipping computation axis
  size_t depth;       // number of tensor elements on computation axis
};

// input/output tensor index
constexpr int kInputTensor = 0;
constexpr int kOutputTensor = 0;

AnetRuntimeStatus CalculateOpData(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);

  ANET_RUNTIME_ENSURE(context, HaveSameShapes(input, output));
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= 1);

  if (input->type == kAnetRuntimeInt8) {
    node->user_data =
        context->AllocatePersistentBuffer(context, sizeof(LogSoftmaxOpData));
    ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
    auto data = static_cast<LogSoftmaxOpData*>(node->user_data);

    // quantization datum
    constexpr int32_t kOutputZeroPoint = 127;
    constexpr float kOutputScale = 16.0 / 256;
    constexpr double kBeta = 1.0;
    constexpr int kScaledDiffIntegerBits = 5;

    ANET_RUNTIME_ENSURE(context, output->params.scale == kOutputScale);
    ANET_RUNTIME_ENSURE(context, output->params.zero_point == kOutputZeroPoint);

    int input_left_shift;
    int reverse_scaling_right_shift;
    ANET_RUNTIME_ENSURE_STATUS(
        anet_runtime::micro::PreprocessLogSoftmaxScalingExp(
            kBeta, static_cast<double>(input->params.scale),
            kScaledDiffIntegerBits, &data->input_multiplier, &input_left_shift,
            &data->reverse_scaling_divisor, &reverse_scaling_right_shift));
    data->input_left_shift = static_cast<int32_t>(input_left_shift);
    data->reverse_scaling_right_shift =
        static_cast<int32_t>(-reverse_scaling_right_shift);
    // diff_min has a negative value, and is used to limit the maximum magnitude
    // of the diffs, which are <= 0.
    data->diff_min = -anet_runtime::micro::CalculateInputRadius(
        kScaledDiffIntegerBits, input_left_shift);

    RuntimeShape input_shape = GetTensorShape(input);
    const int trailing_dim = input_shape.DimensionsCount() - 1;
    data->outer_size =
        static_cast<size_t>(FlatSizeSkipDim(input_shape, trailing_dim));
    data->depth = static_cast<size_t>(input_shape.Dims(trailing_dim));
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus LogSoftmaxPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  return CalculateOpData(context, node);
}

AnetRuntimeStatus LogSoftmaxEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const LogSoftmaxOpData* data =
      static_cast<LogSoftmaxOpData*>(node->user_data);
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  switch (input->type) {
    case kAnetRuntimeFloat32: {
      SoftmaxParams op_params = {};
      reference_ops::LogSoftmax(op_params, anet_runtime::micro::GetTensorShape(input),
                                anet_runtime::micro::GetTensorData<float>(input),
                                anet_runtime::micro::GetTensorShape(output),
                                anet_runtime::micro::GetTensorData<float>(output));
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8: {
      SoftmaxParams op_params = {};
      op_params.input_multiplier = data->input_multiplier;
      op_params.input_left_shift = data->input_left_shift;
      op_params.reverse_scaling_divisor = data->reverse_scaling_divisor;
      op_params.reverse_scaling_right_shift = data->reverse_scaling_right_shift;
      op_params.diff_min = data->diff_min;
      reference_ops::LogSoftmax(op_params, data->outer_size, data->depth,
                                anet_runtime::micro::GetTensorShape(input),
                                anet_runtime::micro::GetTensorData<int8_t>(input),
                                anet_runtime::micro::GetTensorShape(output),
                                anet_runtime::micro::GetTensorData<int8_t>(output));
      return kAnetRuntimeOk;
    }
    default:
      MicroPrintf("LOG_SOFTMAX only supports float32, int8, got %s.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_LOG_SOFTMAX() {
  return anet_runtime::micro::RegisterOp(nullptr, LogSoftmaxPrepare, LogSoftmaxEval);
}

}  // namespace micro
}  // namespace anet_runtime
