#include "anet_runtime/micro/kernels/internal/reference/transpose_conv.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/transpose_conv.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/kernels/transpose_conv.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

struct OpData {
  ConvParams params;

  // A scratch buffer is required for quantized implementations.
  int scratch_buffer_index;

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // scratch buffers for compressed tensors
  int filter_scratch_index;
  int bias_scratch_index;

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Index to the converted 64-bit bias buffer from 16-bit bias. This is
  // required to handle 16x8 transpose convolutions where a 16-bit bias is
  // provided, whereas the kernel expects 64-bit biases.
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
  int unused_output_width;
  int unused_output_height;
  AnetRuntimePaddingValues padding_values;
  ANET_RUNTIME_ENSURE_STATUS(ComputePaddingHeightWidthChecked(
      params->stride_height, params->stride_width, 1,
      1,  // Dilation height and width are always 1 for transpose_conv.
      height, width, filter_height, filter_width, padding,
      &unused_output_height, &unused_output_width, &padding_values));

  data->params.padding_type = RuntimePaddingType(padding);
  data->params.padding_values.width = padding_values.width;
  data->params.padding_values.height = padding_values.height;

  // Note that quantized inference requires that all tensors have their
  // parameters set. This is usually done during quantized training.
  if (data_type != kAnetRuntimeFloat32) {
    MicroContext* micro_context = GetMicroContext(context);

    AnetRuntimeTensor* input =
        micro_context->AllocateTempInputTensor(node, kTransposeConvInputTensor);
    ANET_RUNTIME_ENSURE(context, input != nullptr);
    AnetRuntimeTensor* filter = micro_context->AllocateTempInputTensor(
        node, kTransposeConvFilterTensor);
    ANET_RUNTIME_ENSURE(context, filter != nullptr);
    AnetRuntimeTensor* bias =
        micro_context->AllocateTempInputTensor(node, kTransposeConvBiasTensor);
    AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(
        node, kTransposeConvOutputTensor);
    ANET_RUNTIME_ENSURE(context, output != nullptr);
    int output_channels = filter->dims->data[kTransposeConvQuantizedDimension];

    ANET_RUNTIME_ENSURE_STATUS(PopulateConvolutionQuantizationParams(
        context, input, filter, bias, output, params->activation,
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
      // Handle the case where the bias is 16 bits for 16x8 transpose
      // convolution where the kernel actually expects 64-bit biases.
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

void* TransposeConvInit(AnetRuntimeContext* context, const char* buffer,
                        size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus TransposeConvPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  OpData* data = static_cast<OpData*>(node->user_data);
  const auto params =
      static_cast<const AnetRuntimeTransposeConvParams*>(node->builtin_data);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kTransposeConvOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kTransposeConvInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* filter =
      micro_context->AllocateTempInputTensor(node, kTransposeConvFilterTensor);
  ANET_RUNTIME_ENSURE(context, filter != nullptr);

  ANET_RUNTIME_ENSURE_MSG(
      context,
      input->type == filter->type ||
          (input->type == kAnetRuntimeInt16 && filter->type == kAnetRuntimeInt8),
      "Hybrid models are not supported on Antinet micro runtime.");
  AnetRuntimeTensor* bias_for_shape_check =
      micro_context->AllocateTempInputTensor(node, kTransposeConvBiasTensor);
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
  const int num_channels = filter->dims->data[kTransposeConvQuantizedDimension];
  data->per_channel_output_multiplier =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));
  data->per_channel_output_shift =
      static_cast<int32_t*>(context->AllocatePersistentBuffer(
          context, num_channels * sizeof(int32_t)));

  // Quantized kernels use an int32 scratch buffer.
  if (input->type == kAnetRuntimeInt8) {
    ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, GetTensorShape(output).FlatSize() * sizeof(int32_t),
        &(data->scratch_buffer_index)));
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

    ANET_RUNTIME_ENSURE(
        context, affine_quantization->scale->size == 1 ||
                     affine_quantization->scale->size ==
                         filter->dims->data[kTransposeConvQuantizedDimension]);
    ANET_RUNTIME_ENSURE_EQ(context, affine_quantization->scale->size,
                      affine_quantization->zero_point->size);
  }

  ANET_RUNTIME_ENSURE_STATUS(CalculateOpData(context, node, params, width, height,
                                        filter_width, filter_height,
                                        input->type, data));

  // The 16x8 evaluation accumulates in 64 bits and rescales with the 64-bit
  // MultiplyByQuantizedMultiplier.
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

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Compression scratch buffers.
  // These will only be allocated if the tensor is compressed.
  data->filter_scratch_index =
      micro_context->AllocateDecompressionScratchBuffer(
          node, kTransposeConvFilterTensor);
  data->bias_scratch_index = micro_context->AllocateDecompressionScratchBuffer(
      node, kTransposeConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(filter);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus TransposeConvEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kTransposeConvInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kTransposeConvFilterTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 4)
          ? anet_runtime::micro::GetEvalInput(context, node, kTransposeConvBiasTensor)
          : nullptr;
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kTransposeConvOutputTensor);

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* filter_comp_td =
      micro_context->GetTensorCompressionData(node, kTransposeConvFilterTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kTransposeConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& data = *(static_cast<const OpData*>(node->user_data));

  ANET_RUNTIME_ENSURE_EQ(context, input->type, output->type);

  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeFloat32: {
      const auto& params =
          *(reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data));
      ConvParams op_params = data.params;
      CalculateActivationRange(params.activation,
                               &op_params.float_activation_min,
                               &op_params.float_activation_max);

      reference_ops::TransposeConv(
          op_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(
              micro_context, filter, filter_comp_td, data.filter_scratch_index),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(
              micro_context, bias, bias_comp_td, data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(filter),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output), RuntimeShape(), nullptr);
      break;
    }
    case kAnetRuntimeInt8: {
      int32_t* scratch_buffer = static_cast<int32_t*>(
          context->GetScratchBuffer(context, data.scratch_buffer_index));
      reference_integer_ops::TransposeConv(
          data.params, data.per_channel_output_multiplier,
          data.per_channel_output_shift, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int8_t>(input),
          anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int8_t>(
              micro_context, filter, filter_comp_td, data.filter_scratch_index),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<int32_t>(
              micro_context, bias, bias_comp_td, data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<int8_t>(filter),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int8_t>(output), RuntimeShape(), nullptr,
          scratch_buffer);
      break;
    }
    case kAnetRuntimeInt16: {
      auto* scratch_buffer = static_cast<int64_t*>(
          context->GetScratchBuffer(context, data.scratch_buffer_index));
      if (bias != nullptr && bias->type == kAnetRuntimeInt16) {
        auto* bias_converted_buffer =
            static_cast<int64_t*>(context->GetScratchBuffer(
                context, data.bias_converted_buffer_index));
        const int16_t* const bias_int16_data =
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
            anet_runtime::micro::GetTensorData<int16_t>(
                micro_context, bias, bias_comp_td, data.bias_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
            static_cast<int16_t*>(bias->data.data);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
        for (int i = 0; i < anet_runtime::micro::GetTensorShape(bias).FlatSize();
             i++) {
          bias_converted_buffer[i] = bias_int16_data[i];
        }
        reference_integer_ops::TransposeConv(
            data.params, data.per_channel_output_multiplier,
            data.per_channel_output_shift, anet_runtime::micro::GetTensorShape(input),
            anet_runtime::micro::GetTensorData<int16_t>(input),
            anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
            anet_runtime::micro::GetTensorData<int8_t>(micro_context, filter,
                                                 filter_comp_td,
                                                 data.filter_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
            anet_runtime::micro::GetTensorData<int8_t>(filter),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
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
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
            anet_runtime::micro::GetTensorData<int8_t>(micro_context, filter,
                                                 filter_comp_td,
                                                 data.filter_scratch_index),
            anet_runtime::micro::GetTensorShape(bias),
            anet_runtime::micro::GetOptionalTensorData<int64_t>(
                micro_context, bias, bias_comp_td, data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
            anet_runtime::micro::GetTensorData<int8_t>(filter),
            anet_runtime::micro::GetTensorShape(bias),
            anet_runtime::micro::GetOptionalTensorData<int64_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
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

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_TRANSPOSE_CONV() {
  return anet_runtime::micro::RegisterOp(TransposeConvInit, TransposeConvPrepare,
                                   TransposeConvEval);
}

}  // namespace micro
}  // namespace anet_runtime
