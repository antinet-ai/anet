#include "anet_runtime/micro/kernels/fully_connected.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_fully_connected.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedInputTensor);
  const AnetRuntimeEvalTensor* filter =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedWeightsTensor);
  const AnetRuntimeEvalTensor* bias =
      anet_runtime::micro::GetEvalInput(context, node, kFullyConnectedBiasTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kFullyConnectedOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  const auto& data =
      *(static_cast<const OpDataFullyConnected*>(node->user_data));

  // Checks in Prepare ensure input, output and filter types are all the same.
  switch (input->type) {
    case kAnetRuntimeFloat32: {
      return XtensaEvalFullyConnectedFloat32(context, node, data, input, filter,
                                             bias, output);
    }

    case kAnetRuntimeInt8: {
      switch (filter->type) {
        case kAnetRuntimeInt8: {
          return XtensaEvalFullyConnectedQuantizedInt8(
              context, node, data, input, filter, bias, output);
        }
        case kAnetRuntimeInt4: {
          return XtensaEvalFullyConnectedQuantizedInt8(
              context, node, data, input, filter, bias, output);
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      AnetRuntimeTypeGetName(filter->type), input->type);
          return kAnetRuntimeError;
        }
      }
      break;
    }

    case kAnetRuntimeInt16: {
      switch (filter->type) {
        case kAnetRuntimeInt8: {
          return XtensaEvalFullyConnectedQuantizedInt16(
              context, node, data, input, filter, bias, output);
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      AnetRuntimeTypeGetName(filter->type), input->type);
          return kAnetRuntimeError;
        }
      }
      break;
    }

    default: {
      MicroPrintf("Input type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(input->type), input->type);
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_FULLY_CONNECTED() {
  return anet_runtime::micro::RegisterOp(XtensaInitFullyConnected,
                                   XtensaPrepareFullyConnected, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
