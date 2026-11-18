#include "anet_runtime/micro/kernels/internal/reference/integer_ops/depthwise_conv.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/ceva/ceva_common.h"
#include "anet_runtime/micro/kernels/ceva/ceva_anet_micro_runtime_lib.h"
#include "anet_runtime/micro/kernels/depthwise_conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/depthwiseconv_float.h"
#include "anet_runtime/micro/kernels/internal/reference/depthwiseconv_uint8.h"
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

void EvalFloat(AnetRuntimeContext* context, AnetRuntimeNode* node,
               AnetRuntimeDepthwiseConvParams* params, const OpDataConv& data,
               const AnetRuntimeEvalTensor* input, const AnetRuntimeEvalTensor* filter,
               const AnetRuntimeEvalTensor* bias, AnetRuntimeEvalTensor* output) {
  float output_activation_min, output_activation_max;
  CalculateActivationRange(params->activation, &output_activation_min,
                           &output_activation_max);

  anet_runtime::micro::DepthwiseParams op_params =
      DepthwiseConvParamsFloat(*params, data);

  const float *input_data, *filter_data, *bias_data;
  float* output_data;
  input_data = anet_runtime::micro::GetTensorData<float>(input);
  filter_data = anet_runtime::micro::GetTensorData<float>(filter);
  bias_data = anet_runtime::micro::GetTensorData<float>(bias);
  output_data = anet_runtime::micro::GetTensorData<float>(output);

  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
  const RuntimeShape& bias_shape = anet_runtime::micro::GetTensorShape(bias);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);

  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int input_depth = input_shape.Dims(3);

  const int filter_height = filter_shape.Dims(1);
  const int filter_width = filter_shape.Dims(2);
  const int filter_depth = filter_shape.Dims(3);

  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);
  const int output_depth = output_shape.Dims(3);

  const int stride_width = params->stride_width;
  const int stride_height = params->stride_height;
  const int pad_width = data.padding.width;
  const int pad_height = data.padding.height;
  const int depth_multiplier = params->depth_multiplier;

  const int dilation_width_factor = params->dilation_width_factor;
  const int dilation_height_factor = params->dilation_height_factor;

#ifdef MCPS_MEASUREMENT
  MCPS_START_ONE;
#endif
  for (int k = 0; k < batches; k++) {
    CEVA_ANET_MICRO_RUNTIME_DepthwiseConv_Float32(
        // 1,
        stride_width, stride_height, pad_width, pad_height, depth_multiplier,
        input_height, input_width, input_depth,
        &input_data[k * input_height * input_width * input_depth],
        filter_height, filter_width, filter_depth, filter_data, bias_data,
        output_height, output_width, output_depth,
        &output_data[k * output_height * output_width * output_depth],
        dilation_width_factor, dilation_height_factor, output_activation_min,
        output_activation_max

    );
  }
#ifdef MCPS_MEASUREMENT
  MCPS_STOP_ONE(
      "Test params:Call CEVA_ANET_MICRO_RUNTIME_DepthwiseConv_Float32 %d times, inetrnal "
      "loop = %dx%dx%dx%dx%dx%d",
      batches, output_height, output_width, filter_height, filter_width,
      output_depth, input_depth);
#endif
}

void EvalQuantizedPerChannel(AnetRuntimeContext* context, AnetRuntimeNode* node,
                             AnetRuntimeDepthwiseConvParams* params,
                             const OpDataConv& data,
                             const AnetRuntimeEvalTensor* input,
                             const AnetRuntimeEvalTensor* filter,
                             const AnetRuntimeEvalTensor* bias,
                             AnetRuntimeEvalTensor* output) {
  DepthwiseParams op_params = DepthwiseConvParamsQuantized(*params, data);

  op_params.quantized_activation_min = std::numeric_limits<int8_t>::min();
  op_params.quantized_activation_max = std::numeric_limits<int8_t>::max();
  const int8_t* input_data;
  const int8_t* filter_data;
  const int32_t* bias_data;
  int8_t* output_data;
  const int32_t input_offset = op_params.input_offset;
  const int32_t output_offset = op_params.output_offset;

  input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
  filter_data = anet_runtime::micro::GetTensorData<int8_t>(filter);
  bias_data = anet_runtime::micro::GetTensorData<int32_t>(bias);
  output_data = anet_runtime::micro::GetTensorData<int8_t>(output);

  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
  const RuntimeShape& bias_shape = anet_runtime::micro::GetTensorShape(bias);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);

  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int input_depth = input_shape.Dims(3);

  const int filter_height = filter_shape.Dims(1);
  const int filter_width = filter_shape.Dims(2);
  const int filter_depth = filter_shape.Dims(3);

  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);
  const int output_depth = output_shape.Dims(3);

  const int stride_width = params->stride_width;
  const int stride_height = params->stride_height;
  const int pad_width = data.padding.width;
  const int pad_height = data.padding.height;
  const int depth_multiplier = params->depth_multiplier;

  const int dilation_width_factor = params->dilation_width_factor;
  const int dilation_height_factor = params->dilation_height_factor;

  if ((input_depth * 4) > CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH_SIZE_VAL) {
    MicroPrintf("Scratch size (%d) less that required (%d)",
                CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH_SIZE_VAL, (input_depth * 4));
  }

#ifdef MCPS_MEASUREMENT
  MCPS_START_ONE;
#endif
  for (int k = 0; k < batches; k++) {
    CEVA_ANET_MICRO_RUNTIME_DepthwiseConvPerChannel_int8(
        // 1,
        stride_width, stride_height, pad_width, pad_height, depth_multiplier,
        input_offset, output_offset, data.per_channel_output_multiplier,
        data.per_channel_output_shift, input_height, input_width, input_depth,
        &input_data[k * input_height * input_width * input_depth],
        filter_height, filter_width, filter_depth, filter_data, bias_data,
        output_height, output_width, output_depth,
        &output_data[k * output_height * output_width * output_depth],
        CEVA_ANET_MICRO_RUNTIME_KERNELS_SCRATCH, dilation_width_factor,
        dilation_height_factor, op_params.quantized_activation_min,
        op_params.quantized_activation_max

    );
  }
#ifdef MCPS_MEASUREMENT
  MCPS_STOP_ONE(
      "Test params:Call CEVA_ANET_MICRO_RUNTIME_DepthwiseConvPerChannel_int8 %d times, "
      "inetrnal loop = %dx%dx%dx%dx%dx%d",
      batches, output_height, output_width, filter_height, filter_width,
      output_depth, input_depth);
#endif
}

AnetRuntimeStatus EvalCEVA(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  auto* params =
      reinterpret_cast<AnetRuntimeDepthwiseConvParams*>(node->builtin_data);
  const OpDataConv& data = *(static_cast<const OpDataConv*>(node->user_data));

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kDepthwiseConvOutputTensor);
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kDepthwiseConvInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kDepthwiseConvWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 3)
          ? anet_runtime::micro::GetEvalInput(context, node, kDepthwiseConvBiasTensor)
          : nullptr;

  // TODO(aselle): Consider whether float conv and quantized conv should be
  // separate ops to avoid dispatch overhead here.
  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeFloat32:
      EvalFloat(context, node, params, data, input, filter, bias, output);
      break;
    case kAnetRuntimeInt8:
      EvalQuantizedPerChannel(context, node, params, data, input, filter, bias,
                              output);
      break;
    case kAnetRuntimeInt16: {
      switch (filter->type) {
        case kAnetRuntimeInt8: {
          reference_integer_ops::DepthwiseConvPerChannel(
              DepthwiseConvParamsQuantized(*params, data),
              data.per_channel_output_multiplier, data.per_channel_output_shift,
              anet_runtime::micro::GetTensorShape(input),
              anet_runtime::micro::GetTensorData<int16_t>(input),
              anet_runtime::micro::GetTensorShape(filter),
              anet_runtime::micro::GetTensorData<int8_t>(filter),
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int64_t>(bias),
              anet_runtime::micro::GetTensorShape(output),
              anet_runtime::micro::GetTensorData<int16_t>(output));
          break;
        }
        default:
          MicroPrintf("Filter type %s (%d) for input type %s not supported.",
                      AnetRuntimeTypeGetName(filter->type), filter->type,
                      AnetRuntimeTypeGetName(input->type));
          return kAnetRuntimeError;
      }
      break;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus DepthWiseConvEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(CEVA_BX1) || defined(CEVA_SP500)
  return EvalCEVA(context, node);
#else
  return Eval(context, node);  // reference fallback
#endif
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_DEPTHWISE_CONV_2D() {
  return anet_runtime::micro::RegisterOp(Init, DepthwiseConvPrepare,
                                   DepthWiseConvEval);
}

}  // namespace micro
}  // namespace anet_runtime
