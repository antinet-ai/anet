#include "anet_runtime/micro/kernels/activations.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

void* ReluInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(ReluOpData));
}

AnetRuntimeStatus ReluEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const ReluOpData& data = *(static_cast<const ReluOpData*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kActivationsInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kActivationsOutputTensor);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      ReluFloat(anet_runtime::micro::GetTensorShape(input),
                anet_runtime::micro::GetTensorData<float>(input),
                anet_runtime::micro::GetTensorShape(output),
                anet_runtime::micro::GetTensorData<float>(output));

      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8: {
      ReluQuantized<int8_t>(data, anet_runtime::micro::GetTensorShape(input),
                            anet_runtime::micro::GetTensorShape(output),
                            anet_runtime::micro::GetTensorData<int8_t>(input),
                            anet_runtime::micro::GetTensorData<int8_t>(output));
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt16: {
      ReluQuantized<int16_t>(data, anet_runtime::micro::GetTensorShape(input),
                             anet_runtime::micro::GetTensorShape(output),
                             anet_runtime::micro::GetTensorData<int16_t>(input),
                             anet_runtime::micro::GetTensorData<int16_t>(output));
      return kAnetRuntimeOk;
    }
    default: {
      MicroPrintf("Only float32/int8/int16 is supported currently, got %s",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
    }
  }
}

void* Relu6Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(Relu6OpData));
}

AnetRuntimeStatus Relu6Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  const Relu6OpData& data = *(static_cast<const Relu6OpData*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kActivationsInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kActivationsOutputTensor);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      Relu6Float(anet_runtime::micro::GetTensorShape(input),
                 anet_runtime::micro::GetTensorData<float>(input),
                 anet_runtime::micro::GetTensorShape(output),
                 anet_runtime::micro::GetTensorData<float>(output));

      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8: {
      Relu6Quantized<int8_t>(data.zero, data.six,
                             anet_runtime::micro::GetTensorShape(input),
                             anet_runtime::micro::GetTensorData<int8_t>(input),
                             anet_runtime::micro::GetTensorShape(output),
                             anet_runtime::micro::GetTensorData<int8_t>(output));
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt16: {
      Relu6Quantized<int16_t>(data.zero, data.six,
                              anet_runtime::micro::GetTensorShape(input),
                              anet_runtime::micro::GetTensorData<int16_t>(input),
                              anet_runtime::micro::GetTensorShape(output),
                              anet_runtime::micro::GetTensorData<int16_t>(output));
      return kAnetRuntimeOk;
    }
    default: {
      MicroPrintf("Only float32/int8/int16 is supported currently, got %s",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
    }
  }
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_RELU() {
  return anet_runtime::micro::RegisterOp(ReluInit, ReluPrepare, ReluEval);
}

ANET_MICRO_RUNTIMERegistration Register_RELU6() {
  return anet_runtime::micro::RegisterOp(Relu6Init, Relu6Prepare, Relu6Eval);
}

}  // namespace micro
}  // namespace anet_runtime
