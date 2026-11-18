#include <cmath>
#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/tanh.h"
#include "anet_runtime/micro/kernels/internal/reference/tanh.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/tanh.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus CalculateArithmeticOpDataTanhImpl(AnetRuntimeContext* context,
                                               const AnetRuntimeTensor* input,
                                               const AnetRuntimeTensor* output,
                                               OpDataTanh* data) {
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE(context, HaveSameShapes(input, output));

  data->input_zero_point = input->params.zero_point;

  if (input->type == kAnetRuntimeInt8) {
    static constexpr int kInputIntegerBits = 4;
    const double input_real_multiplier =
        static_cast<double>(input->params.scale) *
        static_cast<double>(1 << (31 - kInputIntegerBits));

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

    // These operators are implemented in fixed-point arithmetic,
    // which intrinsically wants symmetric ranges (zero_point==0)
    // and power-of-two scales (power-of-two is abbreviated below as POT).
    // While more general support would be possible by means of rescaling,
    // that would add some overhead and some loss of accuracy and wouldn't
    // be used at the moment as current quantized LSTM applications are
    // happy with symmetric, power-of-two-scales quantization. So we just
    // implement that narrow case only for now.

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
    param_scale_pot &=
        (data->input_left_shift == 0 || data->input_left_shift == 1);

    if (param_scale_pot) {
      data->input_multiplier = 0;
    } else {
      // Calculate multiplier to change input scale to 1/(3*4096)
      // as required by the table lookup.
      // The number 3.0 in the multiplier comes from here,
      // because the interval is [-10.7, 10.7] instead of [-8, 8].
      // So, in this scaling +/-2^17 represents +/-10.7.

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

AnetRuntimeStatus CalculateArithmeticOpDataTanh(AnetRuntimeContext* context,
                                           AnetRuntimeNode* node, OpDataTanh* data) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kTanhInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kTanhOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_OK(
      context, CalculateArithmeticOpDataTanhImpl(context, input, output, data));

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return kAnetRuntimeOk;
}

template <>
void TanhEvalReference<float>(const OpDataTanh& /*data*/,
                              const AnetRuntimeEvalTensor* input,
                              AnetRuntimeEvalTensor* output) {
  reference_ops::Tanh(anet_runtime::micro::GetTensorShape(input),
                      anet_runtime::micro::GetTensorData<float>(input),
                      anet_runtime::micro::GetTensorShape(output),
                      anet_runtime::micro::GetTensorData<float>(output));
}

template <>
void TanhEvalReference<int16_t>(const OpDataTanh& data,
                                const AnetRuntimeEvalTensor* input,
                                AnetRuntimeEvalTensor* output) {
  reference_integer_ops::Tanh(data.input_multiplier, data.input_left_shift,
                              anet_runtime::micro::GetTensorShape(input),
                              anet_runtime::micro::GetTensorData<int16_t>(input),
                              anet_runtime::micro::GetTensorShape(output),
                              anet_runtime::micro::GetTensorData<int16_t>(output));
}

template <>
void TanhEvalReference<int8_t>(const OpDataTanh& data,
                               const AnetRuntimeEvalTensor* input,
                               AnetRuntimeEvalTensor* output) {
  reference_integer_ops::Tanh(data.input_zero_point, data.input_range_radius,
                              data.input_multiplier, data.input_left_shift,
                              anet_runtime::micro::GetTensorShape(input),
                              anet_runtime::micro::GetTensorData<int8_t>(input),
                              anet_runtime::micro::GetTensorShape(output),
                              anet_runtime::micro::GetTensorData<int8_t>(output));
}

}  // namespace micro
}  // namespace anet_runtime
