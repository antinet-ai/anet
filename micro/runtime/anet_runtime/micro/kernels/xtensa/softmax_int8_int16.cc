#include <cstddef>
#include <cstdint>
#include <new>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/softmax.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/softmax.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_softmax.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"

namespace anet_runtime {
namespace micro {
namespace {

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
AnetRuntimeStatus PrepareHifi(AnetRuntimeContext* context, const AnetRuntimeTensor* input,
                         const AnetRuntimeTensor* output,
                         XtensaSoftmaxOpData* data) {
  const RuntimeShape& input_shape = GetTensorShape(input);
  const RuntimeShape& output_shape = GetTensorShape(output);
  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);

  data->softmax_lut = nullptr;

  if (input->type == kAnetRuntimeInt8) {
    if (output->type == kAnetRuntimeInt8 &&
        (outer_size * depth) > kInt8SoftmaxLutThreshold) {
      const int depth_aligned = (depth + 7) & ~7;
      const int required_scratch = 16 * depth_aligned;
      ANET_RUNTIME_ENSURE(context, required_scratch > 0);
      ANET_RUNTIME_ENSURE_OK(context, context->RequestScratchBufferInArena(
                                     context, required_scratch,
                                     &(data->scratch_tensor_index)));

      data->softmax_lut =
          static_cast<int32_t*>(context->AllocatePersistentBuffer(
              context, kInt8SoftmaxLutSize * sizeof(int32_t)));
      ANET_RUNTIME_ENSURE(context, data->softmax_lut != nullptr);
      ANET_RUNTIME_ENSURE_EQ(
          context,
          xa_nn_init_lut_asym8s_softmax(
              data->softmax_lut, data->params.diff_min,
              data->params.input_multiplier, data->params.input_left_shift),
          0);
    } else {
      const int out_precision =
          (output->type == kAnetRuntimeInt16) ? PREC_SYM16S : PREC_ASYM8S;
      const int required_scratch =
          get_softmax_scratch_size(PREC_ASYM8S, out_precision, depth);
      ANET_RUNTIME_ENSURE(context, required_scratch > 0);
      ANET_RUNTIME_ENSURE_OK(context, context->RequestScratchBufferInArena(
                                     context, required_scratch,
                                     &(data->scratch_tensor_index)));
    }
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus EvalHifi(const XtensaSoftmaxOpData& op_data,
                      const AnetRuntimeEvalTensor* input, AnetRuntimeEvalTensor* output,
                      AnetRuntimeContext* context) {
  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const int8_t* input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  int16_t* output_data = anet_runtime::micro::GetTensorData<int16_t>(output);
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

  for (int i = 0; i < outer_size; ++i) {
    int err = xa_nn_vec_softmax_asym8s_16(
        &output_data[i * depth], &input_data[i * depth],
        op_data.params.diff_min, op_data.params.input_left_shift,
        op_data.params.input_multiplier, depth, p_scratch);
    if (err != 0) {
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)

}  // namespace

void* XtensaInitSoftmax(AnetRuntimeContext* context, const char* buffer,
                        size_t length) {
#if defined(VISION_P6)
  if (InitXtensaContext()) {
    return nullptr;
  }
#endif  // defined(VISION_P6)
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(XtensaSoftmaxOpData));
  if (data == nullptr) {
    return nullptr;
  }
  return new (data) XtensaSoftmaxOpData();
}

AnetRuntimeStatus XtensaPrepareSoftmax(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kSoftmaxInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= 1);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kSoftmaxOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);

  auto* data = static_cast<XtensaSoftmaxOpData*>(node->user_data);
  auto* params = static_cast<AnetRuntimeSoftmaxParams*>(node->builtin_data);
  ANET_RUNTIME_ENSURE_OK(context, CalculateSoftmaxParams(context, input, output,
                                                    params, &data->params));
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  ANET_RUNTIME_ENSURE_OK(context, PrepareHifi(context, input, output, data));
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

#if defined(VISION_P6)
  ANET_RUNTIME_ENSURE_OK(context, SoftmaxPrepareVision(context, node));
#endif  // defined(VISION_P6)
  return kAnetRuntimeOk;
}

AnetRuntimeStatus XtensaEvalSoftmaxInt8Int16(AnetRuntimeContext* context,
                                        AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const auto& op_data =
      *static_cast<const XtensaSoftmaxOpData*>(node->user_data);

#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
  return EvalHifi(op_data, input, output, context);
#else
  anet_runtime::micro::reference_ops::Softmax(
      op_data.params, anet_runtime::micro::GetTensorShape(input),
      anet_runtime::micro::GetTensorData<int8_t>(input),
      anet_runtime::micro::GetTensorShape(output),
      anet_runtime::micro::GetTensorData<int16_t>(output));
  return kAnetRuntimeOk;
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5) ||
        // defined(HIFI_IQ)
}

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT8_INT16() {
  return anet_runtime::micro::RegisterOp(
      XtensaInitSoftmax, XtensaPrepareSoftmaxTyped<kAnetRuntimeInt8, kAnetRuntimeInt16>,
      XtensaEvalSoftmaxInt8Int16);
}

}  // namespace micro
}  // namespace anet_runtime
