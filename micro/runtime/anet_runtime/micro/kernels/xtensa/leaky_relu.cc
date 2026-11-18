#include "anet_runtime/micro/kernels/internal/reference/leaky_relu.h"

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/process_broadcast_shapes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/leaky_relu.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
template <typename T>
void QuantizeLeakyRelu(const LeakyReluOpData& data,
                       const AnetRuntimeEvalTensor* input,
                       AnetRuntimeEvalTensor* output) {
  LeakyReluParams op_params = {};

  op_params.input_offset = data.input_zero_point;
  op_params.output_offset = data.output_zero_point;
  op_params.output_multiplier_alpha = data.output_multiplier_alpha;
  op_params.output_shift_alpha = data.output_shift_alpha;
  op_params.output_multiplier_identity = data.output_multiplier_identity;
  op_params.output_shift_identity = data.output_shift_identity;
  reference_ops::QuantizeLeakyRelu(op_params,
                                   anet_runtime::micro::GetTensorShape(input),
                                   anet_runtime::micro::GetTensorData<T>(input),
                                   anet_runtime::micro::GetTensorShape(output),
                                   anet_runtime::micro::GetTensorData<T>(output));
}

void* LeakyReluInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(LeakyReluOpData));
}

AnetRuntimeStatus LeakyReluEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputTensor);
  const LeakyReluOpData& data = *static_cast<LeakyReluOpData*>(node->user_data);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      LeakyReluParams op_params = {};
      const auto* params =
          static_cast<AnetRuntimeLeakyReluParams*>(node->builtin_data);

      op_params.alpha = params->alpha;
      reference_ops::LeakyRelu(op_params, anet_runtime::micro::GetTensorShape(input),
                               anet_runtime::micro::GetTensorData<float>(input),
                               anet_runtime::micro::GetTensorShape(output),
                               anet_runtime::micro::GetTensorData<float>(output));
      return kAnetRuntimeOk;
    } break;
    case kAnetRuntimeInt8: {
      QuantizeLeakyRelu<int8_t>(data, input, output);
      return kAnetRuntimeOk;
    } break;
    case kAnetRuntimeInt16: {
#if defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
      const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
      const int flat_size = MatchingFlatSize(input_shape, output_shape);
      int32_t err = xa_nn_vec_leaky_relu_asym16s_asym16s(
          anet_runtime::micro::GetTensorData<int16_t>(output),
          anet_runtime::micro::GetTensorData<int16_t>(input), data.input_zero_point,
          data.output_multiplier_alpha, data.output_shift_alpha,
          data.output_multiplier_identity, data.output_shift_identity,
          data.output_zero_point, flat_size);
      if (err != 0) return kAnetRuntimeError;
#else
      QuantizeLeakyRelu<int16_t>(data, input, output);
#endif  // defined(HIFI3) || defined(HIFI4) || defined(HIFI5)
      return kAnetRuntimeOk;
    } break;
    default:
      MicroPrintf("Only float32, int8 are supported by LEAKY_RELU, got %s.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeError;
}

ANET_MICRO_RUNTIMERegistration Register_LEAKY_RELU() {
  return anet_runtime::micro::RegisterOp(LeakyReluInit, LeakyReluPrepare,
                                   LeakyReluEval);
}

}  // namespace micro
}  // namespace anet_runtime
