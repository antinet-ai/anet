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

AnetRuntimeStatus XtensaEvalFullyConnectedQuantizedInt16(
    AnetRuntimeContext* context, AnetRuntimeNode* node, const OpDataFullyConnected& data,
    const AnetRuntimeEvalTensor* input, const AnetRuntimeEvalTensor* filter,
    const AnetRuntimeEvalTensor* bias, AnetRuntimeEvalTensor* output) {
  if (bias != nullptr && bias->type != kAnetRuntimeInt64) {
    MicroPrintf("Bias type %s (%d) not supported.",
                AnetRuntimeTypeGetName(bias->type), bias->type);
    return kAnetRuntimeError;
  }

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* weights_comp_td =
      micro_context->GetTensorCompressionData(node,
                                              kFullyConnectedWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kFullyConnectedBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  const int64_t* bias_data =
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetOptionalTensorData<int64_t>(
          micro_context, bias, bias_comp_td, data.bias_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetOptionalTensorData<int64_t>(bias);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  const int8_t* filter_data =
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorData<int8_t>(
          micro_context, filter, weights_comp_td, data.weights_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorData<int8_t>(filter);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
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
        xa_nn_matmul_v2_per_chan_sym8sxsym16s_sym16s(
            anet_runtime::micro::GetTensorData<int16_t>(output), filter_data,
            anet_runtime::micro::GetTensorData<int16_t>(input), bias_data,
            output_depth, accum_depth, accum_depth, num_batches, accum_depth,
            output_depth, 1, op_params.input_offset,
            data.per_channel_output_multiplier, data.per_channel_output_shift,
            op_params.output_offset, data.output_activation_min,
            data.output_activation_max, nullptr),
        0);
  } else {
    if (num_batches == 1) {
      ANET_RUNTIME_ENSURE_EQ(
          context,
          xa_nn_fully_connected_v2_sym8sxsym16s_sym16s(
              anet_runtime::micro::GetTensorData<int16_t>(output), filter_data,
              anet_runtime::micro::GetTensorData<int16_t>(input), bias_data,
              accum_depth, output_depth, op_params.output_multiplier,
              op_params.output_shift, data.output_activation_min,
              data.output_activation_max, nullptr),
          0);
    } else {
      ANET_RUNTIME_ENSURE_EQ(
          context,
          xa_nn_matmul_v2_sym8sxsym16s_sym16s(
              anet_runtime::micro::GetTensorData<int16_t>(output), filter_data,
              anet_runtime::micro::GetTensorData<int16_t>(input), bias_data,
              output_depth, accum_depth, accum_depth, num_batches, accum_depth,
              output_depth, 1, op_params.input_offset,
              op_params.output_multiplier, op_params.output_shift,
              op_params.output_offset, data.output_activation_min,
              data.output_activation_max, nullptr),
          0);
    }
  }
#else   // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  if (data.is_per_channel) {
    anet_runtime::micro::reference_integer_ops::FullyConnectedPerChannel(
        FullyConnectedParamsQuantized(data), data.per_channel_output_multiplier,
        reinterpret_cast<const int*>(data.per_channel_output_shift),
        anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int16_t>(input),
        anet_runtime::micro::GetTensorShape(filter), filter_data,
        anet_runtime::micro::GetTensorShape(bias), bias_data,
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int16_t>(output));
  } else {
    anet_runtime::micro::reference_integer_ops::FullyConnected(
        FullyConnectedParamsQuantized(data),
        anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int16_t>(input),
        anet_runtime::micro::GetTensorShape(filter), filter_data,
        anet_runtime::micro::GetTensorShape(bias), bias_data,
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int16_t>(output));
  }
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

  return kAnetRuntimeOk;
}

namespace {

AnetRuntimeStatus EvalInt16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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

  return XtensaEvalFullyConnectedQuantizedInt16(context, node, data, input,
                                                filter, bias, output);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_INT16() {
  return anet_runtime::micro::RegisterOp(XtensaInitFullyConnected,
                                   XtensaPrepareFullyConnected, EvalInt16);
}

}  // namespace micro
}  // namespace anet_runtime
