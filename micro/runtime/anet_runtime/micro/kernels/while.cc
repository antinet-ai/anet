#include <stddef.h>

#include <cstring>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_graph.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

struct OpData {
  int cond_subgraph_index;
  int body_subgraph_index;
};

void* WhileInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus WhilePrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  OpData* op_data = reinterpret_cast<OpData*>(node->user_data);
  const auto* params =
      reinterpret_cast<const AnetRuntimeWhileParams*>(node->builtin_data);

  op_data->cond_subgraph_index = params->cond_subgraph_index;
  op_data->body_subgraph_index = params->body_subgraph_index;

  // The first input is the condition.
  anet_runtime::MicroContext* micro_context = anet_runtime::GetMicroContext(context);

  size_t num_inputs = node->inputs->size;
  size_t num_outputs = node->outputs->size;

  MicroGraph& graph_info = micro_context->graph();

  ANET_RUNTIME_ENSURE(context,
                 op_data->cond_subgraph_index < graph_info.NumSubgraphs());
  ANET_RUNTIME_ENSURE(context,
                 op_data->body_subgraph_index < graph_info.NumSubgraphs());

  ANET_RUNTIME_ENSURE_EQ(context, num_inputs,
                    graph_info.NumSubgraphInputs(op_data->cond_subgraph_index));
  ANET_RUNTIME_ENSURE_EQ(context, num_inputs,
                    graph_info.NumSubgraphInputs(op_data->body_subgraph_index));
  ANET_RUNTIME_ENSURE_EQ(context, num_inputs, num_outputs);
  ANET_RUNTIME_ENSURE_EQ(
      context, num_outputs,
      graph_info.NumSubgraphOutputs(op_data->body_subgraph_index));

  return kAnetRuntimeOk;
}

AnetRuntimeStatus WhileEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const OpData* op_data = reinterpret_cast<OpData*>(node->user_data);

  anet_runtime::MicroContext* micro_context = anet_runtime::GetMicroContext(context);
  MicroGraph* graph_info = &micro_context->graph();

  ANET_RUNTIME_ENSURE_OK(context,
                    anet_runtime::micro::CopyOpInputsToSubgraphInputs(
                        context, node, graph_info, op_data->cond_subgraph_index,
                        /*first_tensor_idx=*/0));

  // Preserve the op inputs by copying to op outputs, prior to invoking
  // a subgraph which could invalidate the memory of one or more op inputs.
  // This is possible when using the output of the DECODE operator as input to
  // the WHILE op, in the presence of alternate decompression memory.
  ANET_RUNTIME_ENSURE_OK(context,
                    anet_runtime::micro::CopyOpInputsToOpOutputs(context, node));

  ANET_RUNTIME_ENSURE_OK(context,
                    graph_info->InvokeSubgraph(op_data->cond_subgraph_index));

  AnetRuntimeEvalTensor* cond_subgraph_output = graph_info->GetSubgraphOutput(
      op_data->cond_subgraph_index, /*tensor_idx=*/0);
  bool cond_value = cond_subgraph_output->data.b[0];

  while (cond_value == true) {
    // Copy output of this iteration back to the body input.
    ANET_RUNTIME_ENSURE_OK(
        context, anet_runtime::micro::CopyOpOutputsToSubgraphInputs(
                     context, node, graph_info, op_data->body_subgraph_index));
    ANET_RUNTIME_ENSURE_OK(context,
                      graph_info->InvokeSubgraph(op_data->body_subgraph_index));

    ANET_RUNTIME_ENSURE_OK(
        context, anet_runtime::micro::CopySubgraphOutputsToOpOutputs(
                     context, node, graph_info, op_data->body_subgraph_index));
    ANET_RUNTIME_ENSURE_OK(
        context, anet_runtime::micro::CopyOpOutputsToSubgraphInputs(
                     context, node, graph_info, op_data->cond_subgraph_index));
    ANET_RUNTIME_ENSURE_OK(context,
                      graph_info->InvokeSubgraph(op_data->cond_subgraph_index));

    cond_subgraph_output = graph_info->GetSubgraphOutput(
        op_data->cond_subgraph_index, /*tensor_idx=*/0);
    cond_value = cond_subgraph_output->data.b[0];
  }

  return kAnetRuntimeOk;
}

}  // namespace.

ANET_MICRO_RUNTIMERegistration Register_WHILE() {
  return anet_runtime::micro::RegisterOp(WhileInit, WhilePrepare, WhileEval);
}

}  // namespace micro
}  // namespace anet_runtime
