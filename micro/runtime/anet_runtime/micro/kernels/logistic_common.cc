#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/logistic.h"
#include "anet_runtime/micro/kernels/internal/reference/logistic.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/logistic.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus CalculateArithmeticOpDataLogisticImpl(AnetRuntimeContext* context,
                                                   const AnetRuntimeTensor* input,
                                                   const AnetRuntimeTensor* output,
                                                   OpDataLogistic* data) {
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE(context, HaveSameShapes(input, output));

  if (input->type == kAnetRuntimeInt8) {
    ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point,
                      std::numeric_limits<int8_t>::min());

    static constexpr int kInputIntegerBits = 4;
    const double input_real_multiplier =
        static_cast<double>(input->params.scale) *
        static_cast<double>(1 << (31 - kInputIntegerBits));

    data->input_zero_point = input->params.zero_point;

    const double q = std::frexp(input_real_multiplier, &data->input_left_shift);
    data->input_multiplier = static_cast<int32_t>(AnetRuntimeRound(q * (1ll << 31)));

    // The shift drives the 32-bit MultiplyByQuantizedMultiplier and a
    // 64-bit power of two in CalculateInputRadius.
    ANET_RUNTIME_ENSURE(
        context, data->input_left_shift >= 0 && data->input_left_shift <= 31);
    data->input_range_radius =
        CalculateInputRadius(kInputIntegerBits, data->input_left_shift, 31);
  } else if (input->type == kAnetRuntimeInt16) {
    static constexpr int kInputIntegerBits = 3;
    static constexpr int kOutputFractionalBits = 15;

    // See comments in TanhPrepare about requiring zero_point==0
    // and a power-of-two ("POT") scale.

    ANET_RUNTIME_ENSURE_EQ(context, input->params.zero_point, 0);
    ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point, 0);
    // The power-of-two scale checks below take the logarithm of each scale,
    // which only a quantized tensor gives a positive value.
    ANET_RUNTIME_ENSURE_EQ(context, input->quantization.type,
                           kAnetRuntimeAffineQuantization);
    ANET_RUNTIME_ENSURE_EQ(context, output->quantization.type,
                           kAnetRuntimeAffineQuantization);

    int input_scale_log2_rounded;
    bool param_scale_pot =
        CheckedLog2(input->params.scale, &input_scale_log2_rounded);

    data->input_left_shift =
        (15 - kInputIntegerBits) + input_scale_log2_rounded;
    param_scale_pot &= (data->input_left_shift == 0);

    if (param_scale_pot) {
      data->input_multiplier = 0;
    } else {
      // Calculate multiplier to change input scale to 1/(3*4096)
      // as required by the table lookup.
      // In this scaling +/-2^17 represents +/-10.7
      double multiplier =
          static_cast<double>(input->params.scale) * 4096.0 * 3.0;

      data->input_left_shift = 0;

      while (multiplier <= 32767.0 / 2.0 && data->input_left_shift <= 30) {
        data->input_left_shift++;
        multiplier = multiplier * 2.0;
      }

      // Evaluation multiplies int16 inputs by this in an int32_t.
      ANET_RUNTIME_ENSURE(context, multiplier <= 32767.0);
      data->input_multiplier = static_cast<int32_t>(multiplier);
    }
    ANET_RUNTIME_DCHECK_LE(data->input_multiplier, 32767);
    int output_scale_log2_rounded;
    ANET_RUNTIME_ENSURE(
        context, CheckedLog2(output->params.scale, &output_scale_log2_rounded));
    ANET_RUNTIME_ENSURE_EQ(context, output_scale_log2_rounded,
                      -kOutputFractionalBits);
  } else if (input->type != kAnetRuntimeFloat32) {
    MicroPrintf("Input %s, output %s not supported.",
                AnetRuntimeTypeGetName(input->type),
                AnetRuntimeTypeGetName(output->type));
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeStatus CalculateArithmeticOpDataLogistic(AnetRuntimeContext* context,
                                               AnetRuntimeNode* node,
                                               OpDataLogistic* data) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kLogisticInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kLogisticOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_OK(context, CalculateArithmeticOpDataLogisticImpl(
                                 context, input, output, data));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

void* LogisticInitReference(AnetRuntimeContext* context, const char* buffer,
                            size_t length) {
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(OpDataLogistic));
  if (data == nullptr) {
    return nullptr;
  }
  return new (data) OpDataLogistic();
}

AnetRuntimeStatus LogisticPrepareReference(AnetRuntimeContext* context,
                                      AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  OpDataLogistic* data = static_cast<OpDataLogistic*>(node->user_data);

  return CalculateArithmeticOpDataLogistic(context, node, data);
}

template <>
void LogisticEvalReference<float>(const OpDataLogistic& /*data*/,
                                  const AnetRuntimeEvalTensor* input,
                                  AnetRuntimeEvalTensor* output) {
  reference_ops::Logistic(anet_runtime::micro::GetTensorShape(input),
                          anet_runtime::micro::GetTensorData<float>(input),
                          anet_runtime::micro::GetTensorShape(output),
                          anet_runtime::micro::GetTensorData<float>(output));
}

template <>
void LogisticEvalReference<int16_t>(const OpDataLogistic& data,
                                    const AnetRuntimeEvalTensor* input,
                                    AnetRuntimeEvalTensor* output) {
  reference_integer_ops::Logistic(
      data.input_multiplier, data.input_left_shift, NumElements(input->dims),
      anet_runtime::micro::GetTensorData<int16_t>(input),
      anet_runtime::micro::GetTensorData<int16_t>(output));
}

template <>
void LogisticEvalReference<int8_t>(const OpDataLogistic& data,
                                   const AnetRuntimeEvalTensor* input,
                                   AnetRuntimeEvalTensor* output) {
  reference_integer_ops::Logistic(
      data.input_zero_point, data.input_range_radius, data.input_multiplier,
      data.input_left_shift, NumElements(input->dims),
      anet_runtime::micro::GetTensorData<int8_t>(input),
      anet_runtime::micro::GetTensorData<int8_t>(output));
}

}  // namespace micro
}  // namespace anet_runtime
