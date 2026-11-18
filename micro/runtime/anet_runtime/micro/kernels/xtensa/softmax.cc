#include "anet_runtime/micro/kernels/softmax.h"

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/softmax.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_softmax.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
AnetRuntimeStatus EvalHifiInt8(const XtensaSoftmaxOpData& op_data,
                          const AnetRuntimeEvalTensor* input,
                          AnetRuntimeEvalTensor* output, AnetRuntimeContext* context) {
  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const int8_t* input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  int8_t* output_data = anet_runtime::micro::GetTensorData<int8_t>(output);
  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);

  void* p_scratch =
      context->GetScratchBuffer(context, op_data.scratch_tensor_index);
  if (p_scratch == nullptr) {
    return kAnetRuntimeError;
  }

  if (op_data.softmax_lut != nullptr) {
    int err = xa_nn_vec_batch_softmax_lut_asym8s_asym8s(
        output_data, input_data, op_data.softmax_lut, depth, outer_size,
        p_scratch);
    if (err != 0) {
      return kAnetRuntimeError;
    }
  } else {
    for (int i = 0; i < outer_size; ++i) {
      int err = xa_nn_vec_softmax_asym8s_asym8s(
          &output_data[i * depth], &input_data[i * depth],
          op_data.params.diff_min, op_data.params.input_left_shift,
          op_data.params.input_multiplier, depth, p_scratch);
      if (err != 0) {
        return kAnetRuntimeError;
      }
    }
  }
  return kAnetRuntimeOk;
}
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)

#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
AnetRuntimeStatus EvalHifiInt16(const XtensaSoftmaxOpData& op_data,
                           const AnetRuntimeEvalTensor* input,
                           AnetRuntimeEvalTensor* output) {
  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const int16_t* input_data = anet_runtime::micro::GetTensorData<int16_t>(input);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  int16_t* output_data = anet_runtime::micro::GetTensorData<int16_t>(output);
  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);

  int err = xa_nn_vec_batch_softmax_sym16s_16(
      output_data, input_data, op_data.params.input_left_shift,
      op_data.params.input_multiplier, depth, outer_size);
  if (err != 0) {
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

AnetRuntimeStatus EvalInt8Impl(AnetRuntimeContext* context, AnetRuntimeNode* node,
                          const AnetRuntimeEvalTensor* input,
                          AnetRuntimeEvalTensor* output) {
  const auto& op_data =
      *static_cast<const XtensaSoftmaxOpData*>(node->user_data);
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return EvalHifiInt8(op_data, input, output, context);
#elif defined(VISION_P6)
  return SoftmaxEvalVision(context, node, op_data, input, output);
#else
  anet_runtime::micro::reference_ops::Softmax(
      op_data.params, anet_runtime::micro::GetTensorShape(input),
      anet_runtime::micro::GetTensorData<int8_t>(input),
      anet_runtime::micro::GetTensorShape(output),
      anet_runtime::micro::GetTensorData<int8_t>(output));
  return kAnetRuntimeOk;
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)
}

AnetRuntimeStatus EvalInt16Impl(const AnetRuntimeNode* node,
                           const AnetRuntimeEvalTensor* input,
                           AnetRuntimeEvalTensor* output) {
  const auto& op_data =
      *static_cast<const XtensaSoftmaxOpData*>(node->user_data);
#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return EvalHifiInt16(op_data, input, output);
#else
  anet_runtime::micro::reference_ops::SoftmaxInt16(
      op_data.params, anet_runtime::micro::GetTensorShape(input),
      anet_runtime::micro::GetTensorData<int16_t>(input),
      anet_runtime::micro::GetTensorShape(output),
      anet_runtime::micro::GetTensorData<int16_t>(output));
  return kAnetRuntimeOk;
#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
}

AnetRuntimeStatus EvalFloat32Impl(const AnetRuntimeNode* node,
                             const AnetRuntimeEvalTensor* input,
                             AnetRuntimeEvalTensor* output) {
  const auto& op_data =
      *static_cast<const XtensaSoftmaxOpData*>(node->user_data);
  anet_runtime::micro::reference_ops::Softmax(
      op_data.params, anet_runtime::micro::GetTensorShape(input),
      anet_runtime::micro::GetTensorData<float>(input),
      anet_runtime::micro::GetTensorShape(output),
      anet_runtime::micro::GetTensorData<float>(output));
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);

  if (input->type == kAnetRuntimeInt8 && output->type == kAnetRuntimeInt16) {
    return XtensaEvalSoftmaxInt8Int16(context, node);
  }

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  if (input->type == kAnetRuntimeInt8 && output->type == kAnetRuntimeInt8) {
    return EvalInt8Impl(context, node, input, output);
  }

  if (input->type == kAnetRuntimeInt16 && output->type == kAnetRuntimeInt16) {
    return EvalInt16Impl(node, input, output);
  }

  if (input->type == kAnetRuntimeFloat32 && output->type == kAnetRuntimeFloat32) {
    return EvalFloat32Impl(node, input, output);
  }

  MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
              input->type);
  return kAnetRuntimeError;
}

AnetRuntimeStatus EvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);
  return EvalInt8Impl(context, node, input, output);
}

AnetRuntimeStatus EvalInt16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);
  return EvalInt16Impl(node, input, output);
}

AnetRuntimeStatus EvalFloat32(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);
  return EvalFloat32Impl(node, input, output);
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX() {
  return anet_runtime::micro::RegisterOp(XtensaInitSoftmax, XtensaPrepareSoftmax,
                                   Eval);
}

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT8() {
  return anet_runtime::micro::RegisterOp(
      XtensaInitSoftmax, XtensaPrepareSoftmaxTyped<kAnetRuntimeInt8, kAnetRuntimeInt8>,
      EvalInt8);
}

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT16() {
  return anet_runtime::micro::RegisterOp(
      XtensaInitSoftmax, XtensaPrepareSoftmaxTyped<kAnetRuntimeInt16, kAnetRuntimeInt16>,
      EvalInt16);
}

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_FLOAT32() {
  return anet_runtime::micro::RegisterOp(
      XtensaInitSoftmax,
      XtensaPrepareSoftmaxTyped<kAnetRuntimeFloat32, kAnetRuntimeFloat32>, EvalFloat32);
}

}  // namespace micro
}  // namespace anet_runtime
