#include "anet_runtime/micro/kernels/transpose_conv.h"

#include <cstdint>
#include <limits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/transpose_conv.h"
#include "anet_runtime/micro/kernels/internal/reference/transpose_conv.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "arm_nnfunctions.h"

namespace anet_runtime {
namespace micro {
namespace {

// For the AnetRuntime transpose_conv implementation, input tensor 0 corresponds to
// the OutputShapeTensor. However, since ANET_MICRO_RUNTIME does not support dynamic tensors,
// the ANET_MICRO_RUNTIME implementation ignores input tensor 0 and the only inputs we care
// about are kFilterTensor, kInputTensor and kBiasTensor.
constexpr int kFilterTensor = 1;
constexpr int kInputTensor = 2;
constexpr int kBiasTensor = 3;
constexpr int kOutputTensor = 0;

// Conv is quantized along dimension 0:
// removed-link
constexpr int kConvQuantizedDimension = 0;

struct OpData {
  ConvParams params;

  // Scratch buffers are required for quantized implementations.
  int scratch_buffer_index;
  int scratch_buffer_output_index;

  // TODO(b/192090531): Remove this once all 8x16 transpose conv models use
  // 64-bit biases.
  int bias_converted_buffer_index;

  // Multiplier and shift arrays are required for the int8 implementation.
  int32_t* per_channel_output_multiplier;
  int32_t* per_channel_output_shift;
};

AnetRuntimeStatus CalculateOpData(AnetRuntimeContext* context, AnetRuntimeNode* node,
                             const AnetRuntimeTransposeConvParams* params, int width,
                             int height, int filter_width, int filter_height,
                             const AnetRuntimeType data_type, OpData* data) {
  bool has_bias = node->inputs->size == 4;
  // Check number of inputs/outputs
  ANET_RUNTIME_ENSURE(context, has_bias || node->inputs->size == 3);
  ANET_RUNTIME_ENSURE_EQ(context, node->outputs->size, 1);

  // Matching GetWindowedOutputSize in reference framework.
  auto padding = params->padding;
  int pad_output_width;
  int pad_output_height;

  AnetRuntimePaddingValues padding_values;
  ANET_RUNTIME_ENSURE_STATUS(ComputePaddingHeightWidthChecked(
      params->stride_height, params->stride_width, 1,
      1,  // Dilation height and width are always 1 for transpose_conv.
      height, width, filter_height, filter_width, padding, &pad_output_height,
      &pad_output_width, &padding_values));

  data->params.padding_type = RuntimePaddingType(padding);
  data->params.padding_values.width = padding_values.width;
  data->params.padding_values.height = padding_values.height;
  data->params.padding_values.width_offset =
      padding_values.width_offset + padding_values.width;
  data->params.padding_values.height_offset =
      padding_values.height_offset + padding_values.height;

  // Note that quantized inference requires that all tensors have their
  // parameters set. This is usually done during quantized training.
  if (data_type != kAnetRuntimeFloat32) {
    MicroContext* micro_context = GetMicroContext(context);

    AnetRuntimeTensor* input =
        micro_context->AllocateTempInputTensor(node, kInputTensor);
    ANET_RUNTIME_ENSURE(context, input != nullptr);
    AnetRuntimeTensor* filter =
        micro_context->AllocateTempInputTensor(node, kFilterTensor);
    ANET_RUNTIME_ENSURE(context, filter != nullptr);
    AnetRuntimeTensor* bias =
        micro_context->AllocateTempInputTensor(node, kBiasTensor);
    AnetRuntimeTensor* output =
        micro_context->AllocateTempOutputTensor(node, kOutputTensor);
    ANET_RUNTIME_ENSURE(context, output != nullptr);
    int output_channels = filter->dims->data[kConvQuantizedDimension];

    ANET_RUNTIME_ENSURE_STATUS(PopulateConvolutionQuantizationParams(
        context, input, filter, bias, output, kAnetRuntimeActNone,
        &data->params.output_multiplier, &data->params.output_shift,
        &data->params.quantized_activation_min,
        &data->params.quantized_activation_max,
        data->per_channel_output_multiplier, data->per_channel_output_shift,
        output_channels));

    // TODO(b/192090531): Remove this once all 8x16 transpose conv models use
    // 64-bit biases.
    if (input->type == kAnetRuntimeInt16) {
      ANET_RUNTIME_DCHECK(filter->type == kAnetRuntimeInt8);
      ANET_RUNTIME_DCHECK(output->type == kAnetRuntimeInt16);
      if (bias != nullptr && bias->type == kAnetRuntimeInt16) {
        ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
            context, GetTensorShape(bias).FlatSize() * sizeof(std::int64_t),
            &(data->bias_converted_buffer_index)));
      }
    }

    micro_context->DeallocateTempAnetRuntimeTensor(input);
    micro_context->DeallocateTempAnetRuntimeTensor(filter);
    micro_context->DeallocateTempAnetRuntimeTensor(output);
    if (bias != nullptr) {
      micro_context->DeallocateTempAnetRuntimeTensor(bias);
    }
  }
  return kAnetRuntimeOk;
}

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  OpData* data = static_cast<OpData*>(node->user_data);
  const auto params =
      static_cast<const AnetRuntimeTransposeConvParams*>(node->builtin_data);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter =
      micro_context->AllocateTempInputTensor(node, kFilterTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);

  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);
  ANET_RUNTIME_ENSURE_MSG(context,
                     input->type == kAnetRuntimeFloat32 ||
                         input->type == kAnetRuntimeInt16 ||
                         input->type == kAnetRuntimeInt8,
                     "Input data type not supported");
  ANET_RUNTIME_ENSURE_MSG(
      context,
      (input->type == kAnetRuntimeFloat32 && filter->type == kAnetRuntimeFloat32) ||
          (input->type == kAnetRuntimeInt16 && filter->type == kAnetRuntimeInt8) ||
          (input->type == kAnetRuntimeInt8 && filter->type == kAnetRuntimeInt8),
      "Hybrid models are not supported on Antinet micro runtime.");
  AnetRuntimeTensor* bias_for_shape_check =
      micro_context->AllocateTempInputTensor(node, kBiasTensor);
  ANET_RUNTIME_ENSURE_STATUS(CheckTransposeConvShapes(
      context, input, filter, bias_for_shape_check, output));
  // Evaluation places each input position at position * stride in an int.
  ANET_RUNTIME_ENSURE(context, static_cast<int64_t>(SizeOfDimension(input, 1)) *
                                       params->stride_height <=
                                   std::numeric_limits<int32_t>::max());
  ANET_RUNTIME_ENSURE(context, static_cast<int64_t>(SizeOfDimension(input, 2)) *
                                       params->stride_width <=
                                   std::numeric_limits<int32_t>::max());
  if (bias_for_shape_check != nullptr) {
    micro_context->DeallocateTempAnetRuntimeTensor(bias_for_shape_check);
  }

  // Get height and width of the output.
  const int width = SizeOfDimension(output, 2);
  const int height = SizeOfDimension(output, 1);
  const int filter_width = SizeOfDimension(filter, 2);
  const int filter_height = SizeOfDimension(filter, 1);

  // Dynamically allocate per-channel quantization parameters.
  const int num_channels = filter->dims->data[kConvQuantizedDimension];
  data->per_channel_output_multiplier =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));
  data->per_channel_output_shift =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));

  if (input->type == kAnetRuntimeInt8) {
    RuntimeShape input_shape = GetTensorShape(input);
    RuntimeShape output_shape = GetTensorShape(output);
    RuntimeShape filter_shape = GetTensorShape(filter);

    const int batch_size = MatchingDim(input_shape, 0, output_shape, 0);
    const int output_depth = MatchingDim(filter_shape, 0, output_shape, 3);

    cmsis_nn_dims output_dims;
    output_dims.n = batch_size;
    output_dims.h = output_shape.Dims(1);
    output_dims.w = output_shape.Dims(2);
    output_dims.c = output_depth;

    cmsis_nn_transpose_conv_params conv_params;
    conv_params.stride.w = params->stride_width;
    conv_params.stride.h = params->stride_height;

    const int input_depth = MatchingDim(input_shape, 3, filter_shape, 3);

    cmsis_nn_dims input_dims;
    input_dims.n = batch_size;
    input_dims.h = input_shape.Dims(1);
    input_dims.w = input_shape.Dims(2);
    input_dims.c = input_depth;

    cmsis_nn_dims filter_dims;
    filter_dims.n = output_depth;
    filter_dims.h = filter_shape.Dims(1);
    filter_dims.w = filter_shape.Dims(2);
    filter_dims.c = input_depth;

    const size_t buf_size = arm_transpose_conv_s8_get_buffer_size(
        &conv_params, &input_dims, &filter_dims, &output_dims);
    ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, buf_size, &(data->scratch_buffer_index)));

    // Quantized 8-bit kernels use a second scratch buffer for reversing the
    // filter for certain configurations.
    const size_t reverse_buf_size =
        arm_transpose_conv_s8_get_reverse_conv_buffer_size(
            &conv_params, &input_dims, &filter_dims);
    ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, reverse_buf_size, &(data->scratch_buffer_output_index)));
  }

  // Quantized 16x8 kernels use an int64 scratch buffer.
  if (input->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, GetTensorShape(output).FlatSize() * sizeof(std::int64_t),
        &(data->scratch_buffer_index)));
  }

  // All per-channel quantized tensors need valid zero point and scale arrays.
  if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE_EQ(context, filter->quantization.type,
                      kAnetRuntimeAffineQuantization);

    const auto* affine_quantization =
        static_cast<AnetRuntimeAffineQuantization*>(filter->quantization.params);
    ANET_RUNTIME_ENSURE(context, affine_quantization);
    ANET_RUNTIME_ENSURE(context, affine_quantization->scale);
    ANET_RUNTIME_ENSURE(context, affine_quantization->zero_point);

    ANET_RUNTIME_ENSURE(context,
                   affine_quantization->scale->size == 1 ||
                       affine_quantization->scale->size ==
                           filter->dims->data[kConvQuantizedDimension]);
    ANET_RUNTIME_ENSURE_EQ(context, affine_quantization->scale->size,
                      affine_quantization->zero_point->size);
  }

  ANET_RUNTIME_ENSURE_STATUS(CalculateOpData(context, node, params, width, height,
                                        filter_width, filter_height,
                                        input->type, data));

  // The 16x8 path runs the reference kernel, which accumulates in 64 bits and
  // rescales with the 64-bit MultiplyByQuantizedMultiplier.
  if (input->type == kAnetRuntimeInt16) {
    for (int channel = 0; channel < num_channels; ++channel) {
      ANET_RUNTIME_ENSURE(context,
                          data->per_channel_output_shift[channel] <=
                              kMaxInt64MultiplyByQuantizedMultiplierShift);
    }
  }

  // Offsets (zero points)
  data->params.input_offset = -input->params.zero_point;
  data->params.weights_offset = -filter->params.zero_point;
  data->params.output_offset = output->params.zero_point;

  // Stride
  data->params.stride_width = params->stride_width;
  data->params.stride_height = params->stride_height;

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalQuantizedPerChannel(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                     const AnetRuntimeConvParams& params,
                                     const OpData& data,
                                     const AnetRuntimeEvalTensor* input,
                                     const AnetRuntimeEvalTensor* filter,
                                     const AnetRuntimeEvalTensor* bias,
                                     AnetRuntimeEvalTensor* output) {
  cmsis_nn_transpose_conv_params conv_params;
  conv_params.dilation.h = 1;
  conv_params.dilation.w = 1;

  // Initialize cmsis_nn convolution parameters
  conv_params.input_offset = data.params.input_offset;
  conv_params.output_offset = data.params.output_offset;
  conv_params.stride.h = params.stride_height;
  conv_params.stride.w = params.stride_width;
  conv_params.padding.h = data.params.padding_values.height;
  conv_params.padding.w = data.params.padding_values.width;
  conv_params.padding_offsets.h = data.params.padding_values.height_offset;
  conv_params.padding_offsets.w = data.params.padding_values.width_offset;
  conv_params.activation.min = data.params.quantized_activation_min;
  conv_params.activation.max = data.params.quantized_activation_max;

  // Initialize cmsis_nn per channel quantization parameters
  cmsis_nn_per_channel_quant_params quant_params;
  quant_params.multiplier =
      const_cast<int32_t*>(data.per_channel_output_multiplier);
  quant_params.shift = const_cast<int32_t*>(data.per_channel_output_shift);

  RuntimeShape filter_shape = anet_runtime::micro::GetTensorShape(filter);
  RuntimeShape input_shape = anet_runtime::micro::GetTensorShape(input);
  RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);
  RuntimeShape bias_shape = anet_runtime::micro::GetTensorShape(bias);

  // Consistency check.
  ANET_RUNTIME_DCHECK_LE(conv_params.activation.min, conv_params.activation.max);
  ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);
  ANET_RUNTIME_DCHECK_EQ(filter_shape.DimensionsCount(), 4);
  ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);
  const int batch_size = MatchingDim(input_shape, 0, output_shape, 0);
  const int input_depth = MatchingDim(input_shape, 3, filter_shape, 3);
  const int output_depth = MatchingDim(filter_shape, 0, output_shape, 3);
  if (anet_runtime::micro::GetOptionalTensorData<int32_t>(bias)) {
    ANET_RUNTIME_DCHECK_EQ(bias_shape.FlatSize(), output_depth);
  }

  cmsis_nn_dims input_dims;
  input_dims.n = batch_size;
  input_dims.h = input_shape.Dims(1);
  input_dims.w = input_shape.Dims(2);
  input_dims.c = input_depth;

  cmsis_nn_dims filter_dims;
  filter_dims.n = output_depth;
  filter_dims.h = filter_shape.Dims(1);
  filter_dims.w = filter_shape.Dims(2);
  filter_dims.c = input_depth;

  cmsis_nn_dims bias_dims;
  bias_dims.n = 1;
  bias_dims.h = 1;
  bias_dims.w = 1;
  bias_dims.c = output_depth;

  cmsis_nn_dims output_dims;
  output_dims.n = batch_size;
  output_dims.h = output_shape.Dims(1);
  output_dims.w = output_shape.Dims(2);
  output_dims.c = output_depth;

  cmsis_nn_context ctx;
  ctx.size = 0;  // Note: ctx.size is currently not used in cmsis_nn.
  ctx.buf = context->GetScratchBuffer(context, data.scratch_buffer_index);

  cmsis_nn_context scratch_output_ctx;
  scratch_output_ctx.size =
      0;  // Note: ctx.size is currently not used in cmsis_nn.
  scratch_output_ctx.buf =
      context->GetScratchBuffer(context, data.scratch_buffer_output_index);

  ANET_RUNTIME_DCHECK_EQ(
      arm_transpose_conv_wrapper_s8(
          &ctx, &scratch_output_ctx, &conv_params, &quant_params, &input_dims,
          anet_runtime::micro::GetTensorData<int8_t>(input), &filter_dims,
          anet_runtime::micro::GetTensorData<int8_t>(filter), &bias_dims,
          anet_runtime::micro::GetOptionalTensorData<int32_t>(bias), &output_dims,
          anet_runtime::micro::GetTensorData<int8_t>(output)),
      ARM_CMSIS_NN_SUCCESS);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kFilterTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 4)
          ? anet_runtime::micro::GetEvalInput(context, node, kBiasTensor)
          : nullptr;
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);
  const auto& params =
      *(reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data));

  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeFloat32: {
      ConvParams op_params = data.params;
      CalculateActivationRange(params.activation,
                               &op_params.float_activation_min,
                               &op_params.float_activation_max);

      reference_ops::TransposeConv(
          op_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(filter),
          anet_runtime::micro::GetTensorData<float>(filter),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(bias),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output), RuntimeShape(), nullptr);
      break;
    }
    case kAnetRuntimeInt8: {
      return EvalQuantizedPerChannel(context, node, params, data, input, filter,
                                     bias, output);
      break;
    }
    case kAnetRuntimeInt16: {
      std::int64_t* scratch_buffer = static_cast<int64_t*>(
          context->GetScratchBuffer(context, data.scratch_buffer_index));
      // TODO(b/192090531): Remove this once all 8x16 transpose conv models use
      // 64-bit biases.
      if (bias != nullptr && bias->type == kAnetRuntimeInt16) {
        std::int64_t* bias_converted_buffer =
            static_cast<int64_t*>(context->GetScratchBuffer(
                context, data.bias_converted_buffer_index));
        for (int i = 0; i < anet_runtime::micro::GetTensorShape(bias).FlatSize();
             i++) {
          bias_converted_buffer[i] = bias->data.i16[i];
        }
        reference_integer_ops::TransposeConv(
            data.params, data.per_channel_output_multiplier,
            data.per_channel_output_shift, anet_runtime::micro::GetTensorShape(input),
            anet_runtime::micro::GetTensorData<int16_t>(input),
            anet_runtime::micro::GetTensorShape(filter),
            anet_runtime::micro::GetTensorData<int8_t>(filter),
            anet_runtime::micro::GetTensorShape(bias), bias_converted_buffer,
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int16_t>(output), RuntimeShape(),
            nullptr, scratch_buffer);
      } else {
        reference_integer_ops::TransposeConv(
            data.params, data.per_channel_output_multiplier,
            data.per_channel_output_shift, anet_runtime::micro::GetTensorShape(input),
            anet_runtime::micro::GetTensorData<int16_t>(input),
            anet_runtime::micro::GetTensorShape(filter),
            anet_runtime::micro::GetTensorData<int8_t>(filter),
            anet_runtime::micro::GetTensorShape(bias),
            anet_runtime::micro::GetOptionalTensorData<std::int64_t>(bias),
            anet_runtime::micro::GetTensorShape(output),
            anet_runtime::micro::GetTensorData<int16_t>(output), RuntimeShape(),
            nullptr, scratch_buffer);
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

AnetRuntimeStatus EvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kFilterTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 4)
          ? anet_runtime::micro::GetEvalInput(context, node, kBiasTensor)
          : nullptr;
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  const auto& params =
      *(reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data));

  return EvalQuantizedPerChannel(context, node, params, data, input, filter,
                                 bias, output);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_TRANSPOSE_CONV() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

ANET_MICRO_RUNTIMERegistration Register_TRANSPOSE_CONV_INT8() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, EvalInt8);
}

}  // namespace micro
}  // namespace anet_runtime
