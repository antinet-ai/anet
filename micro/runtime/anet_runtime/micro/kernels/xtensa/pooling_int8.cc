#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/pooling.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_pooling.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus AverageEvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  // Inputs and outputs share the same type, guaranteed by the converter.
  switch (input->type) {
    case kAnetRuntimeInt8: {
#if defined(HIFI5)
      auto* op_data = static_cast<const XtensaOpDataPooling*>(node->user_data);
      AverageEvalQuantizedHifi(context, node, params, op_data, input, output);
#elif defined(VISION_P6)
      const auto& op_data =
          *(reinterpret_cast<XtensaOpDataPooling*>(node->user_data));
      PoolEvalVision(context, node, *params, op_data, input, output);
#else
      const OpDataPooling* reference_op_data =
          static_cast<const OpDataPooling*>(node->user_data);
      AveragePoolingEvalQuantized<int8_t>(context, node, params,
                                          reference_op_data, input, output);
#endif
      break;
    }
    default: {
      MicroPrintf("Input type %s is not currently supported",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MaxEvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  switch (input->type) {
    case kAnetRuntimeInt8: {
#if defined(HIFI5)
      auto* op_data = static_cast<const XtensaOpDataPooling*>(node->user_data);
      MaxEvalQuantizedHifi(context, node, params, op_data, input, output);
#elif defined(VISION_P6)
      const auto& op_data =
          *(reinterpret_cast<XtensaOpDataPooling*>(node->user_data));
      PoolEvalVision(context, node, *params, op_data, input, output);
#else
      const OpDataPooling* reference_op_data =
          static_cast<const OpDataPooling*>(node->user_data);
      MaxPoolingEvalQuantized<int8_t>(context, node, params, reference_op_data,
                                      input, output);
#endif
      break;
    }
    default: {
      MicroPrintf("Type %s not currently supported.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}

}  // namespace

#if defined(HIFI5)

AnetRuntimeStatus AveragePrepareHifi(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_STATUS(PoolingPrepare(context, node));
  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kPoolingInputTensor);

  if (input->type == kAnetRuntimeInt8) {
    const RuntimeShape& input_shape = GetTensorShape(input);
    AnetRuntimeTensor* output =
        micro_context->AllocateTempInputTensor(node, kPoolingOutputTensor);
    const RuntimeShape& output_shape = GetTensorShape(output);
    micro_context->DeallocateTempAnetRuntimeTensor(output);

    const int depth = MatchingDim(input_shape, 3, output_shape, 3);
    const int input_height = input_shape.Dims(1);
    const int input_width = input_shape.Dims(2);
    const int output_height = output_shape.Dims(1);
    const int output_width = output_shape.Dims(2);

    auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);
    auto* data = static_cast<XtensaOpDataPooling*>(node->user_data);

    int required_scratch = xa_nn_avgpool_getsize(
        depth, PREC_8, PREC_8, input_height, input_width, params->filter_height,
        params->filter_width,
        params->stride_width,                    // x_stride,
        params->stride_height,                   // y_stride,
        data->reference_op_data.padding.width,   // x_padding,
        data->reference_op_data.padding.height,  // y_padding,
        output_height, output_width, 0 /*NHWC input */, 0 /* NHWC output */);

    if (required_scratch <= 0) {
      MicroPrintf("Averagepool: xa_nn_avgpool_getsize failed");
      return kAnetRuntimeError;
    }

    ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, required_scratch, &(data->scratch_tensor_index)));
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus AverageEvalQuantizedHifi(AnetRuntimeContext* context,
                                      const AnetRuntimeNode* node,
                                      const AnetRuntimePoolParams* params,
                                      const XtensaOpDataPooling* data,
                                      const AnetRuntimeEvalTensor* input,
                                      AnetRuntimeEvalTensor* output) {
  ANET_RUNTIME_DCHECK(input->type == kAnetRuntimeInt8);

  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int depth = MatchingDim(input_shape, 3, output_shape, 3);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);

  void* p_scratch = static_cast<void*>(
      context->GetScratchBuffer(context, data->scratch_tensor_index));

  const int8_t* inp_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(input);
  int8_t* out_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(output);

  for (int batch = 0; batch < batches; ++batch) {
    ANET_RUNTIME_ENSURE_EQ(
        context,
        xa_nn_avgpool_8(
            &out_data_ptr[output_height * output_width * depth * batch],
            const_cast<int8_t*>(
                &inp_data_ptr[output_height * output_width * depth * batch]),
            input_height, input_width, depth, params->filter_height,
            params->filter_width, params->stride_width, params->stride_height,
            data->reference_op_data.padding.width,
            data->reference_op_data.padding.height, output_height, output_width,
            0, 0, p_scratch),
        0);
  }

  const int out_length = batches * output_height * output_width * depth;
  ANET_RUNTIME_ENSURE_EQ(
      context,
      xa_nn_vec_activation_min_max_8_8(
          out_data_ptr, out_data_ptr, data->reference_op_data.activation_min,
          data->reference_op_data.activation_max, out_length),
      0);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus MaxPrepareHifi(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_STATUS(PoolingPrepare(context, node));

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kPoolingInputTensor);

  if (input->type == kAnetRuntimeInt8) {
    auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);
    auto* data = static_cast<XtensaOpDataPooling*>(node->user_data);

    const RuntimeShape& input_shape = GetTensorShape(input);
    AnetRuntimeTensor* output =
        micro_context->AllocateTempOutputTensor(node, kPoolingOutputTensor);
    const RuntimeShape& output_shape = GetTensorShape(output);
    micro_context->DeallocateTempAnetRuntimeTensor(output);

    const int depth = MatchingDim(input_shape, 3, output_shape, 3);
    const int input_height = input_shape.Dims(1);
    const int input_width = input_shape.Dims(2);
    const int output_height = output_shape.Dims(1);
    const int output_width = output_shape.Dims(2);

    int required_scratch = xa_nn_maxpool_getsize(
        depth, PREC_8, PREC_8, input_height, input_width, params->filter_height,
        params->filter_width,
        params->stride_width,                    // x_stride,
        params->stride_height,                   // y_stride,
        data->reference_op_data.padding.width,   // x_padding,
        data->reference_op_data.padding.height,  // y_padding,
        output_height, output_width, 0 /* NHWC inpput */, 0 /* NHWC output */);

    if (required_scratch <= 0) {
      MicroPrintf("Maxpool: xa_nn_maxpool_getsize failed");
      return kAnetRuntimeError;
    }

    ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, required_scratch, &(data->scratch_tensor_index)));
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MaxEvalQuantizedHifi(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                  AnetRuntimePoolParams* params,
                                  const XtensaOpDataPooling* data,
                                  const AnetRuntimeEvalTensor* input,
                                  AnetRuntimeEvalTensor* output) {
  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int depth = MatchingDim(input_shape, 3, output_shape, 3);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);

  void* p_scratch = static_cast<void*>(
      context->GetScratchBuffer(context, data->scratch_tensor_index));

  const int8_t* inp_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(input);
  int8_t* out_data_ptr = anet_runtime::micro::GetTensorData<int8_t>(output);

  for (int batch = 0; batch < batches; ++batch) {
    ANET_RUNTIME_ENSURE_EQ(
        context,
        xa_nn_maxpool_8(
            &out_data_ptr[output_height * output_width * depth * batch],
            const_cast<int8_t*>(
                &inp_data_ptr[output_height * output_width * depth * batch]),
            input_height, input_width, depth, params->filter_height,
            params->filter_width, params->stride_width, params->stride_height,
            data->reference_op_data.padding.width,
            data->reference_op_data.padding.height, output_height, output_width,
            0, 0, p_scratch),
        0);
  }

  const int out_length = batches * output_height * output_width * depth;
  ANET_RUNTIME_ENSURE_EQ(
      context,
      xa_nn_vec_activation_min_max_8_8(
          out_data_ptr, out_data_ptr, data->reference_op_data.activation_min,
          data->reference_op_data.activation_max, out_length),
      0);

  return kAnetRuntimeOk;
}

#endif  // defined(HIFI5)

void* XtensaPoolingInit(AnetRuntimeContext* context, const char* buffer,
                        size_t length) {
#if defined(HIFI5)
  return context->AllocatePersistentBuffer(context,
                                           sizeof(XtensaOpDataPooling));
#elif defined(VISION_P6)
  if (InitXtensaContext()) {
    return nullptr;
  }
  return context->AllocatePersistentBuffer(context,
                                           sizeof(XtensaOpDataPooling));
#else
  return context->AllocatePersistentBuffer(context, sizeof(OpDataPooling));
#endif
}

ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D_INT8() {
#if defined(HIFI5)
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, AveragePrepareHifi,
                                   AverageEvalInt8);
#elif defined(VISION_P6)
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, AvgPoolingPrepareVision,
                                   AverageEvalInt8);
#else
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, PoolingPrepare,
                                   AverageEvalInt8);
#endif
}

ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D_INT8() {
#if defined(HIFI5)
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, MaxPrepareHifi,
                                   MaxEvalInt8);
#elif defined(VISION_P6)
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, MaxPoolingPrepareVision,
                                   MaxEvalInt8);
#else
  return anet_runtime::micro::RegisterOp(XtensaPoolingInit, PoolingPrepare,
                                   MaxEvalInt8);
#endif
}

}  // namespace micro
}  // namespace anet_runtime
