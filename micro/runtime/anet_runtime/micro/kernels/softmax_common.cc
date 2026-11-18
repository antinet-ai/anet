#include <new>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/softmax.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
namespace {
// Softmax parameter data that persists in user_data
const int kInt16LUTArraySize = LUTSize<int16_t>();

AnetRuntimeStatus InitializeLutForInt16(AnetRuntimeContext* context,
                                   const AnetRuntimeTensor* input,
                                   AnetRuntimeTensor* output,
                                   SoftmaxParams* op_data) {
  // Only allocate LUTs for KAnetRuntimeInt16 data type
  if (input->type == kAnetRuntimeInt16) {
    void* raw_exp_lut = context->AllocatePersistentBuffer(
        context, sizeof(int16_t) * kInt16LUTArraySize);
    ANET_RUNTIME_ENSURE(context, raw_exp_lut != nullptr);
    op_data->exp_lut = reinterpret_cast<int16_t*>(raw_exp_lut);
    void* one_over_one_plus_x_lut = context->AllocatePersistentBuffer(
        context, sizeof(int16_t) * kInt16LUTArraySize);
    ANET_RUNTIME_ENSURE(context, one_over_one_plus_x_lut != nullptr);
    op_data->one_over_one_plus_x_lut =
        reinterpret_cast<int16_t*>(one_over_one_plus_x_lut);
  }

  if (output->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE(context,
                   input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16);
  } else {
    ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);
  }

  // Populate LUT if required
  if (input->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point, 0);
    // exp LUT only used on negative values
    // we consider exp(-10.0) is insignificant to accumulation
    const int32_t range = std::numeric_limits<int16_t>::max() -
                          std::numeric_limits<int16_t>::min();
    LUTPopulate<int16_t>(
        10.0f / range, std::numeric_limits<int16_t>::max(), 2.0f / range, 0,
        [](float value) { return std::exp(value); }, op_data->exp_lut);

    LUTPopulate<int16_t>(
        1.0f / range, std::numeric_limits<int16_t>::min(), 2.0f / range, 0,
        [](float value) { return 1.0f / (1.0f + value); },
        op_data->one_over_one_plus_x_lut);

    op_data->zero_point = output->params.zero_point;
    op_data->scale = output->params.scale;
  }

  return kAnetRuntimeOk;
}

}  // namespace

AnetRuntimeStatus CalculateSoftmaxParams(AnetRuntimeContext* context,
                                    const AnetRuntimeTensor* input,
                                    AnetRuntimeTensor* output,
                                    const AnetRuntimeSoftmaxParams* params,
                                    SoftmaxParams* op_data) {
  if (InitializeLutForInt16(context, input, output, op_data) != kAnetRuntimeOk) {
    return kAnetRuntimeError;
  }

  if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    if (input->type == kAnetRuntimeInt16) {
      ANET_RUNTIME_ENSURE_EQ(context, input->params.zero_point, 0);
      ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point, 0);
      ANET_RUNTIME_ENSURE_NEAR(context, output->params.scale, 1.f / 32768,
                          (0.001f * 1.f / 32768));
    } else {  // input->type == kAnetRuntimeInt8
      ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeInt8);
      if (output->type == kAnetRuntimeInt16) {
        ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point, -32768);
        ANET_RUNTIME_ENSURE_NEAR(context, output->params.scale, 1.f / 65536,
                            (0.001f * 1.f / 65536));
      } else {  // output->type == kAnetRuntimeint8
        ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeInt8);
        ANET_RUNTIME_ENSURE_EQ(context, output->params.zero_point, -128);
        ANET_RUNTIME_ENSURE(context, output->params.scale == 1.f / 256);
      }
    }

    static const int kScaledDiffIntegerBits = 5;

    // Calculate input_multiplier and input_left_shift
    if (input->type == kAnetRuntimeInt16) {
      int input_left_shift;
      double input_scale_beta_rescale =
          static_cast<double>(input->params.scale) *
          static_cast<double>(params->beta) /
          (10.0 / 65535.0);  // scale the input_diff such that [-65535, 0]
                             // correspond to [-10.0, 0.0]
      ANET_RUNTIME_ENSURE_STATUS(QuantizeMultiplier(input_scale_beta_rescale,
                                                    &op_data->input_multiplier,
                                                    &input_left_shift));
      op_data->input_left_shift = input_left_shift;
    } else {
      int input_left_shift;
      ANET_RUNTIME_ENSURE_STATUS(anet_runtime::micro::PreprocessSoftmaxScaling(
          static_cast<double>(params->beta),
          static_cast<double>(input->params.scale), kScaledDiffIntegerBits,
          &op_data->input_multiplier, &input_left_shift));
      op_data->input_left_shift = input_left_shift;
      op_data->diff_min =
          -1.0 * anet_runtime::micro::CalculateInputRadius(kScaledDiffIntegerBits,
                                                     op_data->input_left_shift);
    }
  } else {
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeFloat32);
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, output->type, kAnetRuntimeFloat32);
    op_data->beta = static_cast<double>(params->beta);
  }
  return kAnetRuntimeOk;
}

void* SoftmaxInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(SoftmaxParams));
  if (data == nullptr) {
    return nullptr;
  }
  return new (data) SoftmaxParams();
}

AnetRuntimeStatus SoftmaxPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kSoftmaxInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= 1);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kSoftmaxOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_STATUS(
      CheckElementwiseOutputShape(context, input, output));
  // Evaluation walks rows of the innermost dimension through both tensors.
  ANET_RUNTIME_ENSURE(context, NumDimensions(output) >= 1);
  ANET_RUNTIME_ENSURE_EQ(context,
                         SizeOfDimension(input, NumDimensions(input) - 1),
                         SizeOfDimension(output, NumDimensions(output) - 1));

  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  SoftmaxParams* op_data = static_cast<SoftmaxParams*>(node->user_data);

  auto* params = static_cast<AnetRuntimeSoftmaxParams*>(node->builtin_data);
  auto ret_val =
      CalculateSoftmaxParams(context, input, output, params, op_data);

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return ret_val;
}

}  // namespace micro
}  // namespace anet_runtime
