#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_fully_connected.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus XtensaEvalFullyConnectedQuantizedInt8(
    AnetRuntimeContext* context, AnetRuntimeNode* node, const OpDataFullyConnected& data,
    const AnetRuntimeEvalTensor* input, const AnetRuntimeEvalTensor* filter,
    const AnetRuntimeEvalTensor* bias, AnetRuntimeEvalTensor* output) {
#if !defined(VISION_P6)

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* weights_comp_td =
      micro_context->GetTensorCompressionData(node,
                                              kFullyConnectedWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kFullyConnectedBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  const int32_t* bias_data =
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetOptionalTensorData<int32_t>(
          micro_context, bias, bias_comp_td, data.bias_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetOptionalTensorData<int32_t>(bias);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  const int8_t* filter_data =
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorData<int8_t>(
          micro_context, filter, weights_comp_td, data.weights_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorData<int8_t>(filter);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  // P6 Vision will handle INT4 filters as a reference operation.
  // For all other architectures, unpack INT4 here.
#if defined(HIFI5) || defined(HIFI_IQ)
  void* p_scratch = nullptr;
#endif

  if (filter->type == kAnetRuntimeInt4) {
#if defined(HIFI5) || defined(HIFI_IQ)
    p_scratch = static_cast<void*>(
        context->GetScratchBuffer(context, data.filter_buffer_index));
#else
    int8_t* unpacked_filter_data = static_cast<int8_t*>(
        context->GetScratchBuffer(context, data.filter_buffer_index));

    anet_runtime::micro::tensor_utils::UnpackDenseInt4IntoInt8(
        anet_runtime::micro::GetTensorData<int8_t>(filter),
        anet_runtime::micro::GetTensorShape(filter).FlatSize(), unpacked_filter_data);
    filter_data = unpacked_filter_data;
#endif
  }

#endif  // !defined(VISION_P6)

#if defined(HIFIMINI)
  FullyConnectedEvalHifimini(FullyConnectedParamsQuantized(data),
                             anet_runtime::micro::GetTensorShape(input),
                             anet_runtime::micro::GetTensorData<int8_t>(input),
                             anet_runtime::micro::GetTensorShape(filter), filter_data,
                             anet_runtime::micro::GetTensorShape(bias), bias_data,
                             anet_runtime::micro::GetTensorShape(output),
                             anet_runtime::micro::GetTensorData<int8_t>(output));
#elif defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  const int num_batches =
      FlatSizeSkipDim(output_shape, output_shape.DimensionsCount() - 1);
  const int output_depth =
      output_shape.Dims(output_shape.DimensionsCount() - 1);

  const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);

  FullyConnectedParams op_params = FullyConnectedParamsQuantized(data);
  if (data.is_per_channel) {
    ANET_RUNTIME_ENSURE_EQ(
        context,
        xa_nn_matmul_v2_per_chan_sym8sxasym8s_asym8s(
            anet_runtime::micro::GetTensorData<int8_t>(output), filter_data,
            anet_runtime::micro::GetTensorData<int8_t>(input), bias_data,
            output_depth, accum_depth, accum_depth, num_batches, accum_depth,
            output_depth, 1, op_params.input_offset,
            data.per_channel_output_multiplier, data.per_channel_output_shift,
            op_params.output_offset, data.output_activation_min,
            data.output_activation_max, nullptr),
        0);
  } else {
    if (num_batches == 1) {
#if defined(HIFI5) || defined(HIFI_IQ)
      if (filter->type == kAnetRuntimeInt4) {
        ANET_RUNTIME_ENSURE_EQ(
            context,
            xa_nn_fully_connected_v2_asym4sxasym8s_asym8s(
                anet_runtime::micro::GetTensorData<int8_t>(output), filter_data,
                anet_runtime::micro::GetTensorData<int8_t>(input), bias_data,
                accum_depth, output_depth, op_params.input_offset,
                op_params.weights_offset, op_params.output_multiplier,
                op_params.output_shift, op_params.output_offset, p_scratch,
                data.output_activation_min, data.output_activation_max,
                nullptr),
            0);
      } else {
#endif
        ANET_RUNTIME_ENSURE_EQ(
            context,
            xa_nn_fully_connected_v2_asym8sxasym8s_asym8s(
                anet_runtime::micro::GetTensorData<int8_t>(output), filter_data,
                anet_runtime::micro::GetTensorData<int8_t>(input), bias_data,
                accum_depth, output_depth, op_params.input_offset,
                op_params.weights_offset, op_params.output_multiplier,
                op_params.output_shift, op_params.output_offset,
                data.output_activation_min, data.output_activation_max,
                nullptr),
            0);
#if defined(HIFI5) || defined(HIFI_IQ)
      }
#endif
    } else {
#if defined(HIFI5) || defined(HIFI_IQ)
      if (filter->type == kAnetRuntimeInt4) {
        for (int b = 0; b < num_batches; ++b) {
          int8_t* base_input =
              const_cast<int8_t*>(anet_runtime::micro::GetTensorData<int8_t>(input));
          int8_t* input_ptr = base_input + (b * accum_depth);
          int8_t* base_output = anet_runtime::micro::GetTensorData<int8_t>(output);
          int8_t* output_ptr = base_output + (b * output_depth);
          ANET_RUNTIME_ENSURE_EQ(
              context,
              xa_nn_fully_connected_v2_asym4sxasym8s_asym8s(
                  output_ptr, filter_data, input_ptr, bias_data, accum_depth,
                  output_depth, op_params.input_offset,
                  op_params.weights_offset, op_params.output_multiplier,
                  op_params.output_shift, op_params.output_offset, p_scratch,
                  data.output_activation_min, data.output_activation_max,
                  nullptr),
              0);
        }
      } else {
#endif
        ANET_RUNTIME_ENSURE_EQ(
            context,
            xa_nn_matmul_v2_asym8sxasym8s_asym8s(
                anet_runtime::micro::GetTensorData<int8_t>(output), filter_data,
                anet_runtime::micro::GetTensorData<int8_t>(input), bias_data,
                output_depth, accum_depth, accum_depth, num_batches,
                accum_depth, output_depth, 1, op_params.weights_offset,
                op_params.input_offset, op_params.output_multiplier,
                op_params.output_shift, op_params.output_offset,
                data.output_activation_min, data.output_activation_max,
                nullptr),
            0);
#if defined(HIFI5) || defined(HIFI_IQ)
      }
#endif
    }
  }
#elif defined(VISION_P6)
  const auto& params =
      *(reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data));
  const auto& op_data =
      *(reinterpret_cast<XtensaFullyConnectedOpData*>(node->user_data));
  FullyConnectedEvalVision(context, node, params, op_data, input, filter, bias,
                           output);
#else
  if (data.is_per_channel) {
    anet_runtime::micro::reference_integer_ops::FullyConnectedPerChannel(
        FullyConnectedParamsQuantized(data), data.per_channel_output_multiplier,
        reinterpret_cast<const int*>(data.per_channel_output_shift),
        anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int8_t>(input),
        anet_runtime::micro::GetTensorShape(filter), filter_data,
        anet_runtime::micro::GetTensorShape(bias), bias_data,
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int8_t>(output));
  } else {
    anet_runtime::micro::reference_integer_ops::FullyConnected(
        FullyConnectedParamsQuantized(data),
        anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int8_t>(input),
        anet_runtime::micro::GetTensorShape(filter), filter_data,
        anet_runtime::micro::GetTensorShape(bias), bias_data,
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int8_t>(output));
  }
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)

  return kAnetRuntimeOk;
}

namespace {

AnetRuntimeStatus EvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const auto& data =
      *(static_cast<const OpDataFullyConnected*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  return XtensaEvalFullyConnectedQuantizedInt8(context, node, data, input,
                                               filter, bias, output);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT8() {
  return anet_runtime::micro::RegisterOp(XtensaInitFullyConnected,
                                   XtensaPrepareFullyConnected, EvalInt8);
}

}  // namespace micro
}  // namespace anet_runtime
