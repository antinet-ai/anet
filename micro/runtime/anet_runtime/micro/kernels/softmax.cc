#include "anet_runtime/micro/kernels/softmax.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/softmax.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

void SoftmaxQuantized(const AnetRuntimeEvalTensor* input, AnetRuntimeEvalTensor* output,
                      const SoftmaxParams& op_data) {
  if (input->type == kAnetRuntimeInt8) {
    if (output->type == kAnetRuntimeInt16) {
      anet_runtime::micro::reference_ops::Softmax(
          op_data, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int8_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int16_t>(output));
    } else {
      anet_runtime::micro::reference_ops::Softmax(
          op_data, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int8_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int8_t>(output));
    }
  } else {
    anet_runtime::micro::reference_ops::SoftmaxInt16(
        op_data, anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int16_t>(input),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int16_t>(output));
  }
}

AnetRuntimeStatus SoftmaxEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const SoftmaxParams& op_data =
      *static_cast<const SoftmaxParams*>(node->user_data);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      anet_runtime::micro::reference_ops::Softmax(
          op_data, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output));
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8:
    case kAnetRuntimeInt16: {
      SoftmaxQuantized(input, output, op_data);
      return kAnetRuntimeOk;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
}
}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX() {
  return anet_runtime::micro::RegisterOp(SoftmaxInit, SoftmaxPrepare, SoftmaxEval);
}

}  // namespace micro
}  // namespace anet_runtime
