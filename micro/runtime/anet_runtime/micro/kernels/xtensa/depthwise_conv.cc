#include "anet_runtime/micro/kernels/depthwise_conv.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/depthwiseconv_float.h"
#include "anet_runtime/micro/kernels/internal/reference/depthwiseconv_uint8.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/depthwise_conv.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_depthwise_conv.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  void* data = context->AllocatePersistentBuffer(
      context, sizeof(XtensaDepthwiseConvOpData));
#if defined(VISION_P6)
  if (InitXtensaContext()) {
    return nullptr;
  }
#endif  // defined(VISION_P6)
  return data;
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_OK(context, DepthwiseConvPrepare(context, node));
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kConvInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
#ifndef HIFI5
  // Int16 input is only supported by HIFI5 for now.
  // So there is no need to prepare the Hifi/Vision kernel for other targets.
  if (input->type == kAnetRuntimeInt16) {
    micro_context->DeallocateTempAnetRuntimeTensor(input);
    return kAnetRuntimeOk;
  }
#endif
  micro_context->DeallocateTempAnetRuntimeTensor(input);

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
  ANET_RUNTIME_ENSURE_OK(context, DepthwiseConvPrepareHifi(context, node));
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)

#if defined(VISION_P6)
  ANET_RUNTIME_ENSURE_OK(context, DepthwiseConvPrepareVision(context, node));
#endif  // VISION_P6
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  const auto& params =
      *(reinterpret_cast<AnetRuntimeDepthwiseConvParams*>(node->builtin_data));
  const auto& op_data =
      *(reinterpret_cast<XtensaDepthwiseConvOpData*>(node->user_data));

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

  AnetRuntimeEvalTensor filter_int8 = anet_runtime::micro::MakeUnpackedInt4Tensor(
      context, op_data.reference_op_data.filter_buffer_index, filter);

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  [[maybe_unused]] MicroContext* micro_context = GetMicroContext(context);

  [[maybe_unused]] const CompressionTensorData* filter_comp_td =
      micro_context->GetTensorCompressionData(node,
                                              kDepthwiseConvWeightsTensor);
  [[maybe_unused]] const CompressionTensorData* bias_comp_td =
      micro_context->GetTensorCompressionData(node, kDepthwiseConvBiasTensor);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  switch (input->type) {  // Already know in/out types are same.
    case kAnetRuntimeInt8: {
      switch (filter_int8.type) {
        case kAnetRuntimeInt8: {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
          DepthwiseConvEvalHifiInt8(context, node, params, op_data, input,
                                    &filter_int8, bias, output);
#elif defined(VISION_P6)
          DepthwiseConvEvalVision(context, node, params, op_data, input,
                                  &filter_int8, bias, output);
#else
          reference_integer_ops::DepthwiseConvPerChannel(
              DepthwiseConvParamsQuantized(params, op_data.reference_op_data),
              op_data.reference_op_data.per_channel_output_multiplier,
              op_data.reference_op_data.per_channel_output_shift,
              anet_runtime::micro::GetTensorShape(input),
              anet_runtime::micro::GetTensorData<int8_t>(input),
              anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorData<int8_t>(
                  micro_context, &filter_int8, filter_comp_td,
                  op_data.reference_op_data.weights_scratch_index),
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int32_t>(
                  micro_context, bias, bias_comp_td,
                  op_data.reference_op_data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorData<int8_t>(&filter_int8),
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int32_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorShape(output),
              anet_runtime::micro::GetTensorData<int8_t>(output));
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
          break;
        }
        default:
          MicroPrintf("Filter type %s (%d) not supported.",
                      AnetRuntimeTypeGetName(filter->type), filter->type);
          return kAnetRuntimeError;
      }
      break;
    }
    case kAnetRuntimeInt16: {
      switch (filter->type) {
        case kAnetRuntimeInt8: {
#if defined(HIFI5)
          DepthwiseConvEvalHifiInt16(context, node, params, op_data, input,
                                     filter, bias, output);
#else
          reference_integer_ops::DepthwiseConvPerChannel(
              DepthwiseConvParamsQuantized(params, op_data.reference_op_data),
              op_data.reference_op_data.per_channel_output_multiplier,
              op_data.reference_op_data.per_channel_output_shift,
              anet_runtime::micro::GetTensorShape(input),
              anet_runtime::micro::GetTensorData<int16_t>(input),
              anet_runtime::micro::GetTensorShape(filter),
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorData<int8_t>(
                  micro_context, &filter_int8, filter_comp_td,
                  op_data.reference_op_data.weights_scratch_index),
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int64_t>(
                  micro_context, bias, bias_comp_td,
                  op_data.reference_op_data.bias_scratch_index),
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorData<int8_t>(&filter_int8),
              anet_runtime::micro::GetTensorShape(bias),
              anet_runtime::micro::GetOptionalTensorData<int64_t>(bias),
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
              anet_runtime::micro::GetTensorShape(output),
              anet_runtime::micro::GetTensorData<int16_t>(output));
#endif  // defined(HIFI5)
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

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_DEPTHWISE_CONV_2D() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
