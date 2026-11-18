#include "anet_runtime/micro/kernels/logistic.h"

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/ceva/ceva_common.h"
#include "anet_runtime/micro/kernels/ceva/ceva_anet_micro_runtime_lib.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

#ifdef MCPS_MEASUREMENT
#include "anet_runtime/micro/kernels/ceva/mcps_macros.h"
#endif

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus LogisticEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kLogisticInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kLogisticOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataLogistic* data =
      static_cast<const OpDataLogistic*>(node->user_data);

  if (input->type == kAnetRuntimeFloat32) {
#if defined(CEVA_BX1) || defined(CEVA_SP500)
    const float* input_data = anet_runtime::micro::GetTensorData<float>(input);
    float* output_data = anet_runtime::micro::GetTensorData<float>(output);
    const int flat_size =
        MatchingFlatSize(anet_runtime::micro::GetTensorShape(input),
                         anet_runtime::micro::GetTensorShape(output));
#ifdef MCPS_MEASUREMENT
    MCPS_START_ONE;
#endif
    CEVA_ANET_MICRO_RUNTIME_Logistic_float32(input_data, output_data, flat_size);
#ifdef MCPS_MEASUREMENT
    MCPS_STOP_ONE("Test params:CEVA_ANET_MICRO_RUNTIME_Logistic_float32 loop = %d",
                  flat_size);
#endif
#else
    LogisticEvalReference<float>(*data, input, output);
#endif  // ceva platform
    return kAnetRuntimeOk;
  } else if (input->type == kAnetRuntimeInt8) {
#if defined(CEVA_BX1) || defined(CEVA_SP500)
    int32_t input_zero_point = data->input_zero_point;
    int32_t input_range_radius = data->input_range_radius;
    int32_t input_multiplier = data->input_multiplier;
    int32_t input_left_shift = data->input_left_shift;
    int32_t input_size = NumElements(input->dims);
    const int8_t* input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
    int8_t* output_data = anet_runtime::micro::GetTensorData<int8_t>(output);

#ifdef MCPS_MEASUREMENT
    MCPS_START_ONE;
#endif
    CEVA_ANET_MICRO_RUNTIME_Logistic_Int8(input_zero_point, input_range_radius,
                            input_multiplier, input_left_shift, input_size,
                            input_data, output_data);
#ifdef MCPS_MEASUREMENT
    MCPS_STOP_ONE("Test params:CEVA_ANET_MICRO_RUNTIME_Logistic_Int8 loop = %d", input_size);
#endif
#else
    LogisticEvalReference<int8_t>(*data, input, output);
#endif  // ceva platform
    return kAnetRuntimeOk;
  } else if (input->type == kAnetRuntimeInt16) {
    LogisticEvalReference<int16_t>(*data, input, output);
    return kAnetRuntimeOk;
  } else {
    MicroPrintf("Input %s, output %s not supported.",
                AnetRuntimeTypeGetName(input->type),
                AnetRuntimeTypeGetName(output->type));
    return kAnetRuntimeError;
  }
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_LOGISTIC() {
  return anet_runtime::micro::RegisterOp(LogisticInitReference,
                                   LogisticPrepareReference, LogisticEval);
}
}  // namespace micro
}  // namespace anet_runtime
