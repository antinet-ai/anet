#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/conv.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/conv.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
AnetRuntimeStatus ConvReferenceEvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  const auto& params =
      *(reinterpret_cast<AnetRuntimeConvParams*>(node->builtin_data));
  const auto& op_data = *(reinterpret_cast<OpDataConv*>(node->user_data));

  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kConvOutputTensor);
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kConvInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kConvWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 3)
          ? anet_runtime::micro::GetEvalInput(context, node, kConvBiasTensor)
          : nullptr;

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* weights_comp_td =
      micro_context->GetTensorCompressionData(node, kConvWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  const int8_t* filter_data;
  if (filter->type == kAnetRuntimeInt4) {
    int8_t* unpacked_filter_data = static_cast<int8_t*>(
        context->GetScratchBuffer(context, op_data.filter_buffer_index));
    anet_runtime::micro::tensor_utils::UnpackDenseInt4IntoInt8(
        anet_runtime::micro::GetTensorData<int8_t>(filter),
        anet_runtime::micro::GetTensorShape(filter).FlatSize(), unpacked_filter_data);
    filter_data = unpacked_filter_data;
  } else {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    filter_data = anet_runtime::micro::GetTensorData<int8_t>(
        micro_context, filter, weights_comp_td, op_data.weights_scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
    filter_data = anet_runtime::micro::GetTensorData<int8_t>(filter);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  }

  reference_integer_ops::ConvPerChannel(
      ConvParamsQuantized(params, op_data),
      op_data.per_channel_output_multiplier, op_data.per_channel_output_shift,
      anet_runtime::micro::GetTensorShape(input),
      anet_runtime::micro::GetTensorData<int8_t>(input),
      anet_runtime::micro::GetTensorShape(filter), filter_data,
      anet_runtime::micro::GetTensorShape(bias),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetOptionalTensorData<int32_t>(
          micro_context, bias, bias_comp_td, op_data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
      anet_runtime::micro::GetTensorShape(output),
      anet_runtime::micro::GetTensorData<int8_t>(output));

  return kAnetRuntimeOk;
}

// TODO(b/189981943): This variant can be used for a smaller binary
// since the optimized conv implementation currently adds a lot to
// the binary size (~30KB to text section).
ANET_MICRO_RUNTIMERegistration Register_CONV_2D_INT8REF() {
  return anet_runtime::micro::RegisterOp(ConvInit, ConvPrepare,
                                   ConvReferenceEvalInt8);
}

}  // namespace micro
}  // namespace anet_runtime
