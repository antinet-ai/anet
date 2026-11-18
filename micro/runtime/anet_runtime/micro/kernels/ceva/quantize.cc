#include "anet_runtime/micro/kernels/internal/reference/quantize.h"

#include "anet_runtime/micro/kernels/ceva/ceva_anet_micro_runtime_lib.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/requantize.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/quantize.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"
#ifdef MCPS_MEASUREMENT
#include "anet_runtime/micro/kernels/ceva/mcps_macros.h "
#endif

namespace anet_runtime {
namespace micro {
namespace {

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context,
                                           sizeof(OpDataQuantizeReference));
}

AnetRuntimeStatus EvalCEVA(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  auto* data = static_cast<OpDataQuantizeReference*>(node->user_data);

  const AnetRuntimeEvalTensor* input = anet_runtime::micro::GetEvalInput(context, node, 0);
  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);

  if (input->type == kAnetRuntimeFloat32 && output->type == kAnetRuntimeInt8) {
    const float* input_data = anet_runtime::micro::GetTensorData<float>(input);
    int8_t* output_data = anet_runtime::micro::GetTensorData<int8_t>(output);
    const int flat_size =
        MatchingFlatSize(anet_runtime::micro::GetTensorShape(input),
                         anet_runtime::micro::GetTensorShape(output));

#ifdef MCPS_MEASUREMENT
    MCPS_START_ONE;
#endif
    CEVA_ANET_MICRO_RUNTIME_AffineQuantize_Int8(input_data, output_data, flat_size,
                                  data->quantization_params.scale,
                                  data->quantization_params.zero_point);
#ifdef MCPS_MEASUREMENT
    MCPS_STOP_ONE("Test params:CEVA_ANET_MICRO_RUNTIME_AffineQuantize_Int8 loop = %d",
                  flat_size);
#endif
  } else
    return EvalQuantizeReference(context, node);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
#if defined(CEVA_BX1) || defined(CEVA_SP500)
  return EvalCEVA(context, node);
#else
  return EvalQuantizeReference(context, node);
#endif
}

}  // namespace

// This Op (QUANTIZE) quantizes the input and produces quantized output.
// AffineQuantize takes scale and zero point and quantizes the float value to
// quantized output, in int8_t or uint8_t format.
ANET_MICRO_RUNTIMERegistration Register_QUANTIZE() {
  return anet_runtime::micro::RegisterOp(Init, PrepareQuantizeReference, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
