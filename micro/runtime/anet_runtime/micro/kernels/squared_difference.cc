#include "anet_runtime/micro/kernels/squared_difference.h"

#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus SquaredDifferenceEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataSquaredDifference* data =
      static_cast<const OpDataSquaredDifference*>(node->user_data);

  const AnetRuntimeEvalTensor* input1 = anet_runtime::micro::GetEvalInput(
      context, node, kSquaredDifferenceInputTensor1);
  const AnetRuntimeEvalTensor* input2 = anet_runtime::micro::GetEvalInput(
      context, node, kSquaredDifferenceInputTensor2);
  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(
      context, node, kSquaredDifferenceOutputTensor);

  if (output->type == kAnetRuntimeFloat32) {
    EvalSquaredDifferenceReference<float>(context, node, data, input1, input2,
                                          output);
  } else if (output->type == kAnetRuntimeInt32) {
    EvalSquaredDifferenceReference<int32_t>(context, node, data, input1, input2,
                                            output);
  } else if (output->type == kAnetRuntimeInt8) {
    EvalQuantizedSquaredDifferenceReference<int8_t>(context, node, data, input1,
                                                    input2, output);
  } else if (output->type == kAnetRuntimeInt16) {
    EvalQuantizedSquaredDifferenceReference<int16_t>(context, node, data,
                                                     input1, input2, output);
  } else {
    MicroPrintf(
        "SquaredDifference only supports FLOAT32, INT32 , INT16 and INT8 now, "
        "got %d.",
        output->type);
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SQUARED_DIFFERENCE() {
  return anet_runtime::micro::RegisterOp(SquaredDifferenceInitReference,
                                   SquaredDifferencePrepareReference,
                                   SquaredDifferenceEval);
}

}  // namespace micro
}  // namespace anet_runtime
