#include "anet_runtime/micro/kernels/internal/reference/transpose.h"

#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/transpose.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus TransposeEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* perm_tensor =
      anet_runtime::micro::GetEvalInput(context, node, kTransposePermTensor);
  const int32_t* perm_data = perm_tensor->data.i32;
  const int size = perm_tensor->dims->data[0];
  TransposeParams params;
  params.perm_count = size;
  for (int i = 0; i < size; ++i) {
    params.perm[i] = perm_data[i];
  }

  // Transpose kernel only does rearranging values not numeric evaluations
  // on each cell. It's safe to implement per size of scalar type and this
  // trick keeps the total code size in a reasonable range.
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kTransposeInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kTransposeOutputTensor);
  switch (input->type) {
    case kAnetRuntimeFloat32:
      reference_ops::Transpose(params, anet_runtime::micro::GetTensorShape(input),
                               anet_runtime::micro::GetTensorData<float>(input),
                               anet_runtime::micro::GetTensorShape(output),
                               anet_runtime::micro::GetTensorData<float>(output));
      break;
    case kAnetRuntimeInt8:
      reference_ops::Transpose(params, anet_runtime::micro::GetTensorShape(input),
                               anet_runtime::micro::GetTensorData<int8_t>(input),
                               anet_runtime::micro::GetTensorShape(output),
                               anet_runtime::micro::GetTensorData<int8_t>(output));
      break;
    case kAnetRuntimeInt16:
      reference_ops::Transpose(params, anet_runtime::micro::GetTensorShape(input),
                               anet_runtime::micro::GetTensorData<int16_t>(input),
                               anet_runtime::micro::GetTensorShape(output),
                               anet_runtime::micro::GetTensorData<int16_t>(output));
      break;
    default:
      MicroPrintf(
          "Type %s is currently not supported by Transpose. "
          "Only float32, int8 and int16 are supported",
          AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_TRANSPOSE() {
  return anet_runtime::micro::RegisterOp(nullptr, TransposePrepare, TransposeEval);
}
}  // namespace micro
}  // namespace anet_runtime
