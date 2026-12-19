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

constexpr int kCondTensor = 0;

struct OpData {
  int then_subgraph_index;
  int else_subgraph_index;
};

void* IfInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus IfPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpData* op_data = reinterpret_cast<OpData*>(node->user_data);
  const auto* params =
      reinterpret_cast<const AnetRuntimeIfParams*>(node->builtin_data);
  op_data->then_subgraph_index = params->then_subgraph_index;
  op_data->else_subgraph_index = params->else_subgraph_index;

  ANET_RUNTIME_ENSURE(context, node->inputs->size > 0);

  // The first input is the condition.
  anet_runtime::MicroContext* micro_context = anet_runtime::GetMicroContext(context);
  AnetRuntimeTensor* cond =
      micro_context->AllocateTempInputTensor(node, kCondTensor);

  ANET_RUNTIME_ENSURE(context, cond != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, cond->type, kAnetRuntimeBool);
  ANET_RUNTIME_ENSURE_EQ(context, NumElements(cond), 1);

  micro_context->DeallocateTempAnetRuntimeTensor(cond);

  // The first input of the node is the condition. The rest of inputs are
  // passed to the branch subgraphs. Therefore, the number of subgraph inputs
  // will be the number of node inputs - 1.
  size_t num_inputs = node->inputs->size - 1;
  size_t num_outputs = NumOutputs(node);

  MicroGraph& graph_info = micro_context->graph();

  ANET_RUNTIME_ENSURE(context,
                 op_data->then_subgraph_index < graph_info.NumSubgraphs());
  ANET_RUNTIME_ENSURE(context,
                 op_data->else_subgraph_index < graph_info.NumSubgraphs());

  ANET_RUNTIME_ENSURE_EQ(context, num_inputs,
                    graph_info.NumSubgraphInputs(op_data->then_subgraph_index));
  ANET_RUNTIME_ENSURE_EQ(
      context, num_outputs,
      graph_info.NumSubgraphOutputs(op_data->then_subgraph_index));
  // Either branch may run, and IF's outputs take the values of whichever did (specs/0076, FUP-20).
  ANET_RUNTIME_ENSURE_EQ(context, num_inputs,
                    graph_info.NumSubgraphInputs(op_data->else_subgraph_index));
  ANET_RUNTIME_ENSURE_EQ(
      context, num_outputs,
      graph_info.NumSubgraphOutputs(op_data->else_subgraph_index));

  return kAnetRuntimeOk;
}

AnetRuntimeStatus IfEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const OpData* op_data = reinterpret_cast<OpData*>(node->user_data);

  anet_runtime::MicroContext* micro_context = anet_runtime::GetMicroContext(context);
  const AnetRuntimeEvalTensor* cond =
      anet_runtime::micro::GetEvalInput(context, node, kCondTensor);
  ANET_RUNTIME_ENSURE(context, cond != nullptr);
  const bool cond_value = cond->data.b[0];

  MicroGraph* graph_info = &micro_context->graph();
  // Currently we copy the input / output between the subgraphs.
  int active_branch_subgraph_index =
      cond_value ? op_data->then_subgraph_index : op_data->else_subgraph_index;

  ANET_RUNTIME_ENSURE_OK(context,
                    anet_runtime::micro::CopyOpInputsToSubgraphInputs(
                        context, node, graph_info, active_branch_subgraph_index,
                        /*first_tensor_idx=*/1));

  ANET_RUNTIME_ENSURE_OK(context,
                    graph_info->InvokeSubgraph(active_branch_subgraph_index));

  ANET_RUNTIME_ENSURE_OK(
      context, anet_runtime::micro::CopySubgraphOutputsToOpOutputs(
                   context, node, graph_info, active_branch_subgraph_index));

  return kAnetRuntimeOk;
}

}  // namespace.

ANET_MICRO_RUNTIMERegistration Register_IF() {
  return anet_runtime::micro::RegisterOp(IfInit, IfPrepare, IfEval);
}

}  // namespace micro
}  // namespace anet_runtime
