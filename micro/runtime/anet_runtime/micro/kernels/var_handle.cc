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

struct OpData {
  int32_t resource_id;
};

void* VarHandleInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus VarHandlePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpData* op_data = reinterpret_cast<OpData*>(node->user_data);
  const auto* params =
      reinterpret_cast<const AnetRuntimeVarHandleParams*>(node->builtin_data);

  anet_runtime::MicroContext* micro_context = anet_runtime::GetMicroContext(context);
  MicroGraph& graph_info = micro_context->graph();

  MicroResourceVariables* resources = graph_info.GetResourceVariables();
  if (resources == nullptr) {
    MicroPrintf(
        "VAR_HANDLE requires resource variables. Please create "
        "ResourceVariables and pass it to the interpreter.");
    return kAnetRuntimeError;
  }
  op_data->resource_id =
      resources->CreateIdIfNoneFound(params->container, params->shared_name);
  if (op_data->resource_id < 0) {
    return kAnetRuntimeError;
  }

  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);
  ANET_RUNTIME_DCHECK(output != nullptr);

  // Assign saved resource_id so this output tensor will always return the
  // correct resource id.
  output->data.i32 = &op_data->resource_id;

  return kAnetRuntimeOk;
}

AnetRuntimeStatus VarHandleEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpData* op_data = reinterpret_cast<OpData*>(node->user_data);

  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);
  ANET_RUNTIME_DCHECK(output != nullptr);

  // Assign saved resource_id so this output tensor will always return the
  // correct resource id.
  output->data.i32 = &op_data->resource_id;
  return kAnetRuntimeOk;
}

}  // namespace.

ANET_MICRO_RUNTIMERegistration Register_VAR_HANDLE() {
  return anet_runtime::micro::RegisterOp(VarHandleInit, VarHandlePrepare,
                                   VarHandleEval);
}

}  // namespace micro
}  // namespace anet_runtime
