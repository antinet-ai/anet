#include "anet_runtime/micro/kernels/depthwise_conv.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/portable_tensor_utils.h"
#include "anet_runtime/micro/kernels/internal/reference/depthwiseconv_float.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/depthwise_conv.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

void* DepthwiseConvInit(AnetRuntimeContext* context, const char* buffer,
                        size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataConv));
}

AnetRuntimeStatus DepthwiseConvEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);

  auto& params =
      *(reinterpret_cast<AnetRuntimeDepthwiseConvParams*>(node->builtin_data));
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

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  MicroContext* micro_context = GetMicroContext(context);

  const CompressionTensorData* filter_comp_td =
      micro_context->GetTensorCompressionData(node,
                                              kDepthwiseConvWeightsTensor);
  const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kDepthwiseConvBiasTensor);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeFloat32: {
      anet_runtime::micro::reference_ops::DepthwiseConv(
          DepthwiseConvParamsFloat(params, data),
          anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(micro_context, filter,
                                              filter_comp_td,
                                              data.weights_scratch_index),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(
              micro_context, bias, bias_comp_td, data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorData<float>(filter),
          anet_runtime::micro::GetTensorShape(bias),
          anet_runtime::micro::GetOptionalTensorData<float>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output));
      break;
    }
    case kAnetRuntimeInt8: {
      switch (filter->type) {
        case kAnetRuntimeInt4: {
          int8_t* unpacked_filter_data = static_cast<int8_t*>(
              context->GetScratchBuffer(context, data.filter_buffer_index));
          anet_runtime::micro::tensor_utils::UnpackDenseInt4IntoInt8(
              anet_runtime::micro::GetTensorData<int8_t>(filter),
              anet_runtime::micro::GetTensorShape(filter).FlatSize(),
              unpacked_filter_data);
          reference_integer_ops::DepthwiseConvPerChannel(
              DepthwiseConvParamsQuantized(params, data),
              data.per_channel_output_multiplier, data.per_channel_output_shift,
              anet_runtime::micro::GetTensorShape(input),
              anet_runtime::micro::GetTensorData<int8_t>(input),
              anet_runtime::micro::GetTensorShape(filter), unpacked_filter_data,
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
              anet_runtime::micro::GetTensorShape(output),
              anet_runtime::micro::GetTensorData<int8_t>(output));
          break;
        }
        case kAnetRuntimeInt8: {
          reference_integer_ops::DepthwiseConvPerChannel(
              DepthwiseConvParamsQuantized(params, data),
              data.per_channel_output_multiplier, data.per_channel_output_shift,
              anet_runtime::micro::GetTensorShape(input),
              anet_runtime::micro::GetTensorData<int8_t>(input),
              anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorData<int8_t>(micro_context, filter,
                                                   filter_comp_td,
                                                   data.weights_scratch_index),
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int32_t>(
                  micro_context, bias, bias_comp_td, data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorData<int8_t>(filter),
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorShape(output),
              anet_runtime::micro::GetTensorData<int8_t>(output));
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
    case kAnetRuntimeInt16: {
      switch (filter->type) {
        case kAnetRuntimeInt8: {
          reference_integer_ops::DepthwiseConvPerChannel(
              DepthwiseConvParamsQuantized(params, data),
              data.per_channel_output_multiplier, data.per_channel_output_shift,
              anet_runtime::micro::GetTensorShape(input),
              anet_runtime::micro::GetTensorData<int16_t>(input),
              anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorData<int8_t>(micro_context, filter,
                                                   filter_comp_td,
                                                   data.weights_scratch_index),
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int64_t>(
                  micro_context, bias, bias_comp_td, data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorData<int8_t>(filter),
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int64_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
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
      MicroPrintf("Input type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(input->type), input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_DEPTHWISE_CONV_2D() {
  return anet_runtime::micro::RegisterOp(DepthwiseConvInit, DepthwiseConvPrepare,
                                   DepthwiseConvEval);
}

}  // namespace micro
}  // namespace anet_runtime
