#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_fully_connected.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

AnetRuntimeStatus XtensaEvalFullyConnectedFloat32(
    AnetRuntimeContext* context, AnetRuntimeNode* node, const OpDataFullyConnected& data,
    const AnetRuntimeEvalTensor* input, const AnetRuntimeEvalTensor* filter,
    const AnetRuntimeEvalTensor* bias, AnetRuntimeEvalTensor* output) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  const auto* params =
      static_cast<const AnetRuntimeFullyConnectedParams*>(node->builtin_data);

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* weights_comp_td =
      micro_context->GetTensorCompressionData(node,
                                              kFullyConnectedWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kFullyConnectedBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  const float* bias_data =
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetOptionalTensorData<float>(
          micro_context, bias, bias_comp_td, data.bias_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetOptionalTensorData<float>(bias);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  const float* filter_data =
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorData<float>(
          micro_context, filter, weights_comp_td, data.weights_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorData<float>(filter);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

#if defined(INCLUDE_FLOAT_OPT) && \
    (defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ))
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  const int num_batches =
      FlatSizeSkipDim(output_shape, output_shape.DimensionsCount() - 1);
  const int output_depth =
      output_shape.Dims(output_shape.DimensionsCount() - 1);

  const RuntimeShape& filter_shape = anet_runtime::micro::GetTensorShape(filter);
  const int filter_dim_count = filter_shape.DimensionsCount();
  const int accum_depth = filter_shape.Dims(filter_dim_count - 1);

  FullyConnectedParams op_params =
      FullyConnectedParamsFloat(params->activation);
#if !defined(HIFI_IQ)
  if (num_batches == 1) {
    ANET_RUNTIME_ENSURE_EQ(
        context,
        xa_nn_fully_connected_f32(anet_runtime::micro::GetTensorData<float>(output),
                                  filter_data,
                                  anet_runtime::micro::GetTensorData<float>(input),
                                  bias_data, accum_depth, output_depth),
        0);
  } else {
    ANET_RUNTIME_ENSURE_EQ(
        context,
        xa_nn_matmul_f32xf32_f32(
            anet_runtime::micro::GetTensorData<float>(output), filter_data,
            anet_runtime::micro::GetTensorData<float>(input), bias_data, output_depth,
            accum_depth, accum_depth, num_batches, accum_depth, output_depth,
            1),
        0);
  }
  float* output_arr = anet_runtime::micro::GetTensorData<float>(output);
  ANET_RUNTIME_ENSURE_EQ(
      context,
      xa_nn_vec_activation_min_max_f32_f32(
          output_arr, output_arr, op_params.float_activation_min,
          op_params.float_activation_max, num_batches * output_depth),
      0);
#else   // !defined(HIFI_IQ)
  if (num_batches == 1) {
    ANET_RUNTIME_ENSURE_EQ(
        context,
        xa_nn_fully_connected_v2_f32(
            anet_runtime::micro::GetTensorData<float>(output), filter_data,
            anet_runtime::micro::GetTensorData<float>(input), bias_data, accum_depth,
            output_depth, op_params.float_activation_min,
            op_params.float_activation_max, nullptr),
        0);
  } else {
    ANET_RUNTIME_ENSURE_EQ(
        context,
        xa_nn_matmul_v2_f32xf32_f32(
            anet_runtime::micro::GetTensorData<float>(output), filter_data,
            anet_runtime::micro::GetTensorData<float>(input), bias_data, output_depth,
            accum_depth, accum_depth, num_batches, accum_depth, output_depth, 1,
            op_params.float_activation_min, op_params.float_activation_max,
            nullptr),
        0);
  }
#endif  // !defined(HIFI_IQ)
#else   // defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ))
  anet_runtime::micro::reference_ops::FullyConnected(
      FullyConnectedParamsFloat(params->activation),
      anet_runtime::micro::GetTensorShape(input),
      anet_runtime::micro::GetTensorData<float>(input),
      anet_runtime::micro::GetTensorShape(filter), filter_data,
      anet_runtime::micro::GetTensorShape(bias), bias_data,
      anet_runtime::micro::GetTensorShape(output),
      anet_runtime::micro::GetTensorData<float>(output));
#endif  // defined(INCLUDE_FLOAT_OPT) && (defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ))

  return kAnetRuntimeOk;
}

namespace {

AnetRuntimeStatus EvalFloat32(AnetRuntimeContext* context, AnetRuntimeNode* node) {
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

  return XtensaEvalFullyConnectedFloat32(context, node, data, input, filter,
                                         bias, output);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED_FLOAT32() {
  return anet_runtime::micro::RegisterOp(XtensaInitFullyConnected,
                                   XtensaPrepareFullyConnected, EvalFloat32);
}

}  // namespace micro
}  // namespace anet_runtime
