#include <stddef.h>

#include <cstring>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_graph.h"

namespace anet_runtime {
namespace micro {
namespace {

struct OpData {
  int init_subgraph_index;
  bool has_run;
};

void* CallOnceInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus CallOncePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpData* op_data = reinterpret_cast<OpData*>(node->user_data);
  const auto* params =
      reinterpret_cast<const AnetRuntimeCallOnceParams*>(node->builtin_data);
  op_data->init_subgraph_index = params->init_subgraph_index;
  op_data->has_run = false;

  ANET_RUNTIME_ENSURE(context, NumInputs(node) == 0);
  ANET_RUNTIME_ENSURE(context, NumOutputs(node) == 0);

  anet_runtime::MicroContext* micro_context = anet_runtime::GetMicroContext(context);
  MicroGraph& graph_info = micro_context->graph();

  ANET_RUNTIME_ENSURE(context,
                 op_data->init_subgraph_index < graph_info.NumSubgraphs());

  return kAnetRuntimeOk;
}

AnetRuntimeStatus CallOnceEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpData* op_data = reinterpret_cast<OpData*>(node->user_data);

  // Call once only runs one time then is a no-op for every subsequent call.
  if (op_data->has_run) {
    return kAnetRuntimeOk;
  }

  anet_runtime::MicroContext* micro_context = anet_runtime::GetMicroContext(context);
  MicroGraph& graph_info = micro_context->graph();

  ANET_RUNTIME_ENSURE_OK(context,
                    graph_info.InvokeSubgraph(op_data->init_subgraph_index));

  op_data->has_run = true;

  return kAnetRuntimeOk;
}

}  // namespace.

ANET_MICRO_RUNTIMERegistration Register_CALL_ONCE() {
  return anet_runtime::micro::RegisterOp(CallOnceInit, CallOncePrepare, CallOnceEval);
}

}  // namespace micro
}  // namespace anet_runtime
