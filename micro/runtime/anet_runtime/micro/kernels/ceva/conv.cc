#include "anet_runtime/micro/kernels/internal/reference/conv.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/ceva/ceva_common.h"
#include "anet_runtime/micro/kernels/ceva/ceva_anet_micro_runtime_lib.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/conv.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

#ifdef MCPS_MEASUREMENT
#include "anet_runtime/micro/kernels/ceva/mcps_macros.h"
#endif

namespace anet_runtime {
namespace micro {
namespace {

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataConv));
}

void EvalQuantizedPerChannel(AnetRuntimeContext* context, AnetRuntimeNode* node,
                             AnetRuntimeConvParams* params, const OpDataConv& data,
                             const AnetRuntimeEvalTensor* input,
                             const AnetRuntimeEvalTensor* filter,
                             const AnetRuntimeEvalTensor* bias,
                             AnetRuntimeEvalTensor* output,
                             AnetRuntimeEvalTensor* im2col) {
  // TODO(b/154032858): Investigate removing extra copies.

  ConvParams op_params = ConvParamsQuantized(*params, data);
  const int32_t input_offset = op_params.input_offset;  // r = s(q - Z)
  const int32_t output_offset = op_params.output_offset;

  const int8_t *input_data, *filter_data;
  const int32_t* bias_data;
  int8_t* output_data;

  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
  const RuntimeShape& bias_shape = anet_runtime::micro::GetTensorShape(bias);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  const RuntimeShape& im2col_shape = anet_runtime::micro::GetTensorShape(im2col);

  const int stride_width = op_params.stride_width;
  const int stride_height = op_params.stride_height;
  const int dilation_width_factor = op_params.dilation_width_factor;
  const int dilation_height_factor = op_params.dilation_height_factor;
  const int pad_width = op_params.padding_values.width;
  const int pad_height = op_params.padding_values.height;
  ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);
  ANET_RUNTIME_DCHECK_EQ(filter_shape.DimensionsCount(), 4);
  ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);

  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int input_depth = MatchingDim(input_shape, 3, filter_shape, 3);
  const int output_depth = MatchingDim(filter_shape, 0, output_shape, 3);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int input_depth_Dims3 = input_shape.Dims(3);
  const int filter_height = filter_shape.Dims(1);
  const int filter_width = filter_shape.Dims(2);
  const int filter_depth = filter_shape.Dims(3);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);
  const int output_depth_Dims3 = output_shape.Dims(3);

  input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
  filter_data = anet_runtime::micro::GetTensorData<int8_t>(filter);
  bias_data = anet_runtime::micro::GetTensorData<int32_t>(bias);
  output_data = anet_runtime::micro::GetTensorData<int8_t>(output);

  int sizeof_scratch = filter_depth;
  if (sizeof_scratch < output_depth_Dims3) sizeof_scratch = output_depth_Dims3;

  if (sizeof_scratch > CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH_SIZE_VAL) {
    MicroPrintf("Scratch size (%d) less that required (%d)",
                CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH_SIZE_VAL, sizeof_scratch);
  }

#ifdef MCPS_MEASUREMENT
  MCPS_START_ONE;
#endif
  for (int k = 0; k < batches; k++) {
    CEVA_ANET_MICRO_RUNTIME_ConvPerChannel_Int8(

        stride_width, stride_height, pad_width,
        pad_height,  // const int depth_multiplier,
        input_offset, output_offset, data.per_channel_output_multiplier,
        data.per_channel_output_shift, input_height, input_width,
        input_depth_Dims3, input_depth,

        &input_data[k * input_height * input_width * input_depth_Dims3],
        filter_height, filter_width, filter_depth, filter_data, bias_data,
        output_height, output_width, output_depth_Dims3, output_depth,

        &output_data[k * output_height * output_width * output_depth_Dims3],
        CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH, dilation_width_factor,
        dilation_height_factor, data.output_activation_min,
        data.output_activation_max);
  }
#ifdef MCPS_MEASUREMENT
  MCPS_STOP_ONE(
      "Test params:Call CEVA_ANET_MICRO_RUNTIME_ConvPerChannel_Int8 %d times, inetrnal loop "
      "= %dx%dx%dx%dx%dx%d",
      batches, output_height, output_width, filter_height, filter_width,
      output_depth, input_depth);
#endif
}

void EvalFloat(AnetRuntimeContext* context, AnetRuntimeNode* node,
               AnetRuntimeConvParams* params, const OpDataConv& data,
               const AnetRuntimeEvalTensor* input, const AnetRuntimeEvalTensor* filter,
               const AnetRuntimeEvalTensor* bias, AnetRuntimeEvalTensor* im2col,
               AnetRuntimeEvalTensor* hwcn_weights, AnetRuntimeEvalTensor* output) {
  float output_activation_min, output_activation_max;
  CalculateActivationRange(params->activation, &output_activation_min,
                           &output_activation_max);
  // TODO(b/154032858): Investigate removing extra copies.
  ConvParams op_params = ConvParamsFloat(*params, data);

  const float *input_data, *filter_data, *bias_data, *im2col_data;
  float* output_data;

  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
  const RuntimeShape& bias_shape = anet_runtime::micro::GetTensorShape(bias);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  const RuntimeShape& im2col_shape = anet_runtime::micro::GetTensorShape(im2col);

  const int stride_width = op_params.stride_width;
  const int stride_height = op_params.stride_height;
  const int dilation_width_factor = op_params.dilation_width_factor;
  const int dilation_height_factor = op_params.dilation_height_factor;
  const int pad_width = op_params.padding_values.width;
  const int pad_height = op_params.padding_values.height;

  ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);
  ANET_RUNTIME_DCHECK_EQ(filter_shape.DimensionsCount(), 4);
  ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);

  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int input_depth = MatchingDim(input_shape, 3, filter_shape, 3);
  const int output_depth = MatchingDim(filter_shape, 0, output_shape, 3);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int input_depth_Dims3 = input_shape.Dims(3);
  const int filter_height = filter_shape.Dims(1);
  const int filter_width = filter_shape.Dims(2);
  const int filter_depth = filter_shape.Dims(3);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);
  const int output_depth_Dims3 = output_shape.Dims(3);

  input_data = anet_runtime::micro::GetTensorData<float>(input);
  filter_data = anet_runtime::micro::GetTensorData<float>(filter);
  bias_data = anet_runtime::micro::GetTensorData<float>(bias);
  output_data = anet_runtime::micro::GetTensorData<float>(output);
  im2col_data = anet_runtime::micro::GetTensorData<float>(im2col);

#ifdef MCPS_MEASUREMENT
  MCPS_START_ONE;
#endif
  for (int k = 0; k < batches; k++) {
    CEVA_ANET_MICRO_RUNTIME_Conv_Float32(
        stride_width, stride_height, pad_width, pad_height, input_height,
        input_width, input_depth_Dims3, input_depth,
        &input_data[k * input_height * input_width * input_depth_Dims3],
        filter_height, filter_width, filter_depth, filter_data, bias_data,
        output_height, output_width, output_depth_Dims3, output_depth,
        &output_data[k * output_height * output_width * output_depth_Dims3],
        dilation_width_factor, dilation_height_factor, output_activation_min,
        output_activation_max

    );
  }
#ifdef MCPS_MEASUREMENT
  MCPS_STOP_ONE(
      "Test params:Call CEVA_ANET_MICRO_RUNTIME_Conv_Float32 %d times, inetrnal loop = "
      "%dx%dx%dx%dx%dx%d",
      batches, output_height, output_width, filter_height, filter_width,
      output_depth, input_depth);
#endif
}

AnetRuntimeStatus EvalCEVA(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data);

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kConvInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kConvWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 3)
          ? anet_runtime::micro::GetEvalInput(context, node, kConvBiasTensor)
          : nullptr;
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kConvOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataConv& data = *(static_cast<const OpDataConv*>(node->user_data));

  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_MSG(context, input->type == filter->type,
                     "Hybrid models are not supported on Antinet micro runtime.");

  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeFloat32:
      EvalFloat(context, node, params, data, input, filter, bias, nullptr,
                nullptr, output);
      break;
    case kAnetRuntimeInt8:
      EvalQuantizedPerChannel(context, node, params, data, input, filter, bias,
                              output, nullptr);
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}
AnetRuntimeStatus ConvEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(CEVA_BX1) || defined(CEVA_SP500)
  return EvalCEVA(context, node);
#else
  return Eval(context, node);  // reference fallback
#endif
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_CONV_2D() {
  return anet_runtime::micro::RegisterOp(Init, ConvPrepare, ConvEval);
}

}  // namespace micro
}  // namespace anet_runtime
