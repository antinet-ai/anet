#include "anet_runtime/micro/kernels/svdf.h"

#include <math.h>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/activation_utils.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

void* InitSvdf(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataSvdf));
}

AnetRuntimeStatus EvalSvdf(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  auto* params = reinterpret_cast<AnetRuntimeSVDFParams*>(node->builtin_data);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataSvdf& data = *(static_cast<const OpDataSvdf*>(node->user_data));

  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfInputTensor);
  const AnetRuntimeEvalTensor* weights_feature =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfWeightsFeatureTensor);
  const AnetRuntimeEvalTensor* weights_time =
      anet_runtime::micro::GetEvalInput(context, node, kSvdfWeightsTimeTensor);
  // TODO(#1751): account for optional bias tensor
  const AnetRuntimeEvalTensor* bias =
      (NumInputs(node) == 5)
          ? anet_runtime::micro::GetEvalInput(context, node, kSvdfBiasTensor)
          : nullptr;
  AnetRuntimeEvalTensor* activation_state = anet_runtime::micro::GetMutableEvalInput(
      context, node, kSvdfInputActivationStateTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSvdfOutputTensor);

  switch (weights_feature->type) {
    case kAnetRuntimeFloat32: {
      EvalFloatSvdfReference(
          context, node, input, weights_feature, weights_time, bias, params,
          data.scratch_tensor_index, activation_state, output);
      break;
    }

    case kAnetRuntimeInt8: {
      switch (weights_time->type) {
        case kAnetRuntimeInt16: {
          EvalInt16SvdfReference(context, node, input, weights_feature,
                                 weights_time, bias, params, activation_state,
                                 output, data);
          break;
        }
        case kAnetRuntimeInt8: {
          EvalInt8SvdfReference(context, node, input, weights_feature,
                                weights_time, bias, params, activation_state,
                                output, data);
          break;
        }
        default:
          MicroPrintf("Type %s not currently supported.",
                      AnetRuntimeTypeGetName(weights_time->type));
          return kAnetRuntimeError;
      }
      break;
    }

    default:
      MicroPrintf("Type %s not currently supported.",
                  AnetRuntimeTypeGetName(weights_feature->type));
      return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SVDF() {
  return anet_runtime::micro::RegisterOp(InitSvdf, PrepareSvdf, EvalSvdf);
}

}  // namespace micro
}  // namespace anet_runtime
