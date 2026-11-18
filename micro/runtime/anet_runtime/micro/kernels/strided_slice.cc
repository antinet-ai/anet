#include "anet_runtime/micro/kernels/internal/reference/strided_slice.h"

#include <cstdint>
#include <cstring>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/strided_slice.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus StridedSliceEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const StridedSliceParams& op_params =
      *(static_cast<const StridedSliceParams*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kStridedSliceInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kStridedSliceOutputTensor);
  switch (output->type) {
    case kAnetRuntimeFloat32:
      reference_ops::StridedSlice(op_params,
                                  anet_runtime::micro::GetTensorShape(input),
                                  anet_runtime::micro::GetTensorData<float>(input),
                                  anet_runtime::micro::GetTensorShape(output),
                                  anet_runtime::micro::GetTensorData<float>(output));
      break;
    case kAnetRuntimeInt8:
      reference_ops::StridedSlice(op_params,
                                  anet_runtime::micro::GetTensorShape(input),
                                  anet_runtime::micro::GetTensorData<int8_t>(input),
                                  anet_runtime::micro::GetTensorShape(output),
                                  anet_runtime::micro::GetTensorData<int8_t>(output));
      break;
    case kAnetRuntimeInt16:
      reference_ops::StridedSlice(
          op_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int16_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int16_t>(output));
      break;
    case kAnetRuntimeInt32:
      reference_ops::StridedSlice(
          op_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int32_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int32_t>(output));
      break;
    case kAnetRuntimeBool:
      reference_ops::StridedSlice(op_params,
                                  anet_runtime::micro::GetTensorShape(input),
                                  anet_runtime::micro::GetTensorData<bool>(input),
                                  anet_runtime::micro::GetTensorShape(output),
                                  anet_runtime::micro::GetTensorData<bool>(output));
      break;
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_STRIDED_SLICE() {
  return anet_runtime::micro::RegisterOp(StridedSliceInit, StridedSlicePrepare,
                                   StridedSliceEval);
}

}  // namespace micro
}  // namespace anet_runtime
