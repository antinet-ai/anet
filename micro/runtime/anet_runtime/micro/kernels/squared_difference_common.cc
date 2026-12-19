#include <algorithm>
#include <cstdint>
#include <limits>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/binary_function.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/add.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/squared_difference.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
namespace {

template <typename T>
T SquaredDifference(T input1, T input2) {
  const T difference = input1 - input2;
  return difference * difference;
}

AnetRuntimeStatus PrepareQuantized(
    const AnetRuntimeQuantizationParams& input1_quantization_params,
    const AnetRuntimeQuantizationParams& input2_quantization_params,
    const AnetRuntimeQuantizationParams& output_quantization_params,
    const int left_shift, const int32_t quantized_activation_min,
    const int32_t quantized_activation_max, OpDataSquaredDifference* data) {
  data->arithmetic_params.input1_offset =
      -input1_quantization_params.zero_point;
  data->arithmetic_params.input2_offset =
      -input2_quantization_params.zero_point;
  data->arithmetic_params.output_offset = output_quantization_params.zero_point;
  data->arithmetic_params.left_shift = left_shift;
  const double twice_max_input_scale =
      2.0 * static_cast<double>(std::max(input1_quantization_params.scale,
                                         input2_quantization_params.scale));
  const double real_input1_multiplier =
      static_cast<double>(input1_quantization_params.scale) /
      twice_max_input_scale;
  double real_input2_multiplier =
      static_cast<double>(input2_quantization_params.scale) /
      twice_max_input_scale;
  const double real_output_multiplier =
      (twice_max_input_scale * twice_max_input_scale) /
      (static_cast<double>(1 << data->arithmetic_params.left_shift * 2) *
       static_cast<double>(output_quantization_params.scale));
  ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
      real_input1_multiplier, &data->arithmetic_params.input1_multiplier,
      &data->arithmetic_params.input1_shift));
  ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplierSmallerThanOneExp(
      real_input2_multiplier, &data->arithmetic_params.input2_multiplier,
      &data->arithmetic_params.input2_shift));
  ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(
      real_output_multiplier, &data->arithmetic_params.output_multiplier,
      &data->arithmetic_params.output_shift));
  data->arithmetic_params.quantized_activation_min = quantized_activation_min;
  data->arithmetic_params.quantized_activation_max = quantized_activation_max;
  return kAnetRuntimeOk;
}

template <typename T>
T SquaredDifference(T x, T y, const ArithmeticParams& params) {
  const int32_t input1_val = params.input1_offset + x;
  const int32_t input2_val = params.input2_offset + y;
  const int32_t shifted_input1_val = input1_val * (1 << params.left_shift);
  const int32_t shifted_input2_val = input2_val * (1 << params.left_shift);
  const int32_t scaled_input1_val =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input1_val, params.input1_multiplier, params.input1_shift);
  const int32_t scaled_input2_val =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input2_val, params.input2_multiplier, params.input2_shift);
  const int32_t raw_diff = scaled_input1_val - scaled_input2_val;

  // Max of this is 32767^2 * (1 << 0), so won't overflow 32 bits.
  const int32_t squared_raw_diff = raw_diff * raw_diff;
  const int32_t raw_output =
      MultiplyByQuantizedMultiplier(squared_raw_diff, params.output_multiplier,
                                    params.output_shift) +
      params.output_offset;
  const int32_t clamped_output =
      std::clamp(raw_output, params.quantized_activation_min,
                 params.quantized_activation_max);
  return static_cast<T>(clamped_output);
}

}  // namespace

void* SquaredDifferenceInitReference(AnetRuntimeContext* context, const char* buffer,
                                     size_t length) {
  return context->AllocatePersistentBuffer(context,
                                           sizeof(OpDataSquaredDifference));
}

AnetRuntimeStatus SquaredDifferencePrepareReference(AnetRuntimeContext* context,
                                               AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  OpDataSquaredDifference* data =
      static_cast<OpDataSquaredDifference*>(node->user_data);
  data->requires_broadcast = false;

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input1 = micro_context->AllocateTempInputTensor(
      node, kSquaredDifferenceInputTensor1);
  ANET_RUNTIME_ENSURE(context, input1 != nullptr);
  AnetRuntimeTensor* input2 = micro_context->AllocateTempInputTensor(
      node, kSquaredDifferenceInputTensor2);
  ANET_RUNTIME_ENSURE(context, input2 != nullptr);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(
      node, kSquaredDifferenceOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, input2->type);
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input1->type, output->type);
  ANET_RUNTIME_ENSURE_STATUS(
      CheckBroadcastOutputShape(context, input1, input2, output));

  const AnetRuntimeQuantizationParams& input1_quantization_params = input1->params;
  const AnetRuntimeQuantizationParams& input2_quantization_params = input2->params;
  const AnetRuntimeQuantizationParams& output_quantization_params = output->params;
  if (input1->type == kAnetRuntimeInt8) {
    const int32_t integer_type_min = INT8_MIN;
    const int32_t integer_type_max = INT8_MAX;
    ANET_RUNTIME_ENSURE(context,
                   input1_quantization_params.zero_point >= integer_type_min);
    ANET_RUNTIME_ENSURE(context,
                   input1_quantization_params.zero_point <= integer_type_max);
    ANET_RUNTIME_ENSURE(context,
                   input2_quantization_params.zero_point >= integer_type_min);
    ANET_RUNTIME_ENSURE(context,
                   input2_quantization_params.zero_point <= integer_type_max);
    ANET_RUNTIME_ENSURE(context,
                   output_quantization_params.zero_point >= integer_type_min);
    ANET_RUNTIME_ENSURE(context,
                   output_quantization_params.zero_point <= integer_type_max);
    // leftshift = 7 is selected so that maximum shifted result 255^2 * (1 << (7
    // * 2 )) does not overflow signed 32-bit integer
    ANET_RUNTIME_ENSURE_STATUS(
        PrepareQuantized(input1_quantization_params, input2_quantization_params,
                         output_quantization_params, /*left_shift=*/7,
                         /*quantized_activation_min*/ integer_type_min,
                         /*quantized_activation_max*/ integer_type_max, data));
  } else if (input1->type == kAnetRuntimeInt16) {
    const int32_t integer_type_min = std::numeric_limits<int16_t>::min();
    const int32_t integer_type_max = std::numeric_limits<int16_t>::max();
    ANET_RUNTIME_ENSURE(context, input1_quantization_params.zero_point == 0);
    ANET_RUNTIME_ENSURE(context, input2_quantization_params.zero_point == 0);
    ANET_RUNTIME_ENSURE(context, output_quantization_params.zero_point == 0);

    // leftshift = 0 as number is already 16-bit. so that maximum shifted result
    // 32767^2 * (1 << (0 * 2 ))
    ANET_RUNTIME_ENSURE_STATUS(
        PrepareQuantized(input1_quantization_params, input2_quantization_params,
                         output_quantization_params, /*left_shift=*/0,
                         /*quantized_activation_min*/ integer_type_min,
                         /*quantized_activation_max*/ integer_type_max, data));
  }

  data->requires_broadcast = !HaveSameShapes(input1, input2);

  micro_context->DeallocateTempAnetRuntimeTensor(input1);
  micro_context->DeallocateTempAnetRuntimeTensor(input2);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

template <typename T>
void EvalQuantizedSquaredDifferenceReference(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const OpDataSquaredDifference* data, const AnetRuntimeEvalTensor* input1,
    const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output) {
  if (data->requires_broadcast) {
    reference_integer_ops::BroadcastBinaryFunction4DSlow(
        data->arithmetic_params, anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<T>(input1),
        anet_runtime::micro::GetTensorShape(input2),
        anet_runtime::micro::GetTensorData<T>(input2),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<T>(output),
        reference_integer_ops::CheckArithmeticParams, SquaredDifference);
  } else {
    const int flat_size = anet_runtime::micro::GetTensorShape(input1).FlatSize();
    reference_integer_ops::ElementWise(
        flat_size, data->arithmetic_params,
        anet_runtime::micro::GetTensorData<T>(input1),
        anet_runtime::micro::GetTensorData<T>(input2),
        anet_runtime::micro::GetTensorData<T>(output),
        reference_integer_ops::CheckArithmeticParams, SquaredDifference);
  }
}

template <typename T>
void EvalSquaredDifferenceReference(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                    const OpDataSquaredDifference* data,
                                    const AnetRuntimeEvalTensor* input1,
                                    const AnetRuntimeEvalTensor* input2,
                                    AnetRuntimeEvalTensor* output) {
  if (data->requires_broadcast) {
    reference_ops::BroadcastBinaryFunction4DSlow<T, T, T>(
        anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<T>(input1),
        anet_runtime::micro::GetTensorShape(input2),
        anet_runtime::micro::GetTensorData<T>(input2),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<T>(output), SquaredDifference<T>);
  } else {
    reference_ops::BinaryFunction<T, T, T>(
        anet_runtime::micro::GetTensorShape(input1),
        anet_runtime::micro::GetTensorData<T>(input1),
        anet_runtime::micro::GetTensorShape(input2),
        anet_runtime::micro::GetTensorData<T>(input2),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<T>(output), SquaredDifference<T>);
  }
}

template void EvalQuantizedSquaredDifferenceReference<int8_t>(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const OpDataSquaredDifference* data, const AnetRuntimeEvalTensor* input1,
    const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output);
template void EvalQuantizedSquaredDifferenceReference<int16_t>(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const OpDataSquaredDifference* data, const AnetRuntimeEvalTensor* input1,
    const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output);
template void EvalSquaredDifferenceReference<float>(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const OpDataSquaredDifference* data, const AnetRuntimeEvalTensor* input1,
    const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output);
template void EvalSquaredDifferenceReference<int32_t>(
    AnetRuntimeContext* context, AnetRuntimeNode* node,
    const OpDataSquaredDifference* data, const AnetRuntimeEvalTensor* input1,
    const AnetRuntimeEvalTensor* input2, AnetRuntimeEvalTensor* output);

}  // namespace micro
}  // namespace anet_runtime
