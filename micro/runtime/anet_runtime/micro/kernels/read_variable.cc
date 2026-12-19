#include <stddef.h>

#include <cstring>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_graph.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_resource_variable.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputVariableId = 0;
constexpr int kOutputValue = 0;

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input_resource_id_tensor =
      micro_context->AllocateTempInputTensor(node, kInputVariableId);

  ANET_RUNTIME_ENSURE(context, input_resource_id_tensor != nullptr);
  ANET_RUNTIME_ENSURE(context,
                      input_resource_id_tensor->type == kAnetRuntimeResource);
  ANET_RUNTIME_ENSURE(context, NumElements(input_resource_id_tensor) == 1);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  micro_context->DeallocateTempAnetRuntimeTensor(input_resource_id_tensor);

  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input_resource_id_tensor =
      anet_runtime::micro::GetEvalInput(context, node, kInputVariableId);
  ANET_RUNTIME_DCHECK(input_resource_id_tensor != nullptr);

  AnetRuntimeEvalTensor* output_value =
      anet_runtime::micro::GetEvalOutput(context, node, kOutputValue);
  ANET_RUNTIME_DCHECK(output_value != nullptr);

  anet_runtime::MicroContext* micro_context = anet_runtime::GetMicroContext(context);
  MicroGraph& graph_info = micro_context->graph();

  MicroResourceVariables* resources = graph_info.GetResourceVariables();
  if (resources == nullptr) {
    MicroPrintf(
        "READ_VARIABLE requires resource variables. Please create "
        "ResourceVariables and pass it to the interpreter.");
    return kAnetRuntimeError;
  }
  ANET_RUNTIME_ENSURE_OK(
      context,
      resources->Read(input_resource_id_tensor->data.i32[0], output_value));
  return kAnetRuntimeOk;
}

}  // namespace.

ANET_MICRO_RUNTIMERegistration Register_READ_VARIABLE() {
  return anet_runtime::micro::RegisterOp(nullptr, Prepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
