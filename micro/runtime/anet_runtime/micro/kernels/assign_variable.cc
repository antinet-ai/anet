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
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kInputVariableId = 0;
constexpr int kInputValue = 1;

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

struct OpData {
  // scratch buffer for compressed input tensor
  int scratch_index;
};

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 2);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 0);

  // This must be a AnetRuntimeEvalTensor despite this being in Prepare, because
  // CreateTensor allocates a temp tensor from the flatbuffer, which does not
  // contain the correct ID generated within the VAR_HANDLE op. EvalTensors are
  // all allocated during StartModelAllocation which happens before
  // init/prepare, and VAR_HANDLE Prepare() references its own op_data in the
  // AnetRuntimeEvalTensor, so reading the ID here is valid.
  const AnetRuntimeEvalTensor* input_resource_id_tensor =
      anet_runtime::micro::GetEvalInput(context, node, kInputVariableId);
  ANET_RUNTIME_ENSURE(context, input_resource_id_tensor != nullptr);
  ANET_RUNTIME_ENSURE(context, (input_resource_id_tensor->type == kAnetRuntimeResource ||
                           input_resource_id_tensor->type == kAnetRuntimeInt32));
  ANET_RUNTIME_ENSURE_EQ(context, NumElements(input_resource_id_tensor->dims), 1);

  anet_runtime::MicroContext* micro_context = anet_runtime::GetMicroContext(context);
  AnetRuntimeTensor* input_value =
      micro_context->AllocateTempInputTensor(node, kInputValue);
  ANET_RUNTIME_ENSURE(context, input_value != nullptr);

  MicroGraph& graph_info = micro_context->graph();

  MicroResourceVariables* resources = graph_info.GetResourceVariables();
  // If the data field of this tensor is nullptr, we assume that this is a case
  // of using resource variables in another subgraph, and the resource_id
  // will be valid during Eval time. In case it wasn't valid, this will
  // still be caught during Invoke. More info in b/277231654.
  if (input_resource_id_tensor->data.i32 != nullptr) {
    ANET_RUNTIME_ENSURE_OK(context,
                      resources->Allocate(input_resource_id_tensor->data.i32[0],
                                          context, input_value));
  }

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  OpData* data = static_cast<OpData*>(node->user_data);
  // Compression scratch buffers.
  // These will only be allocated if the tensor is compressed.
  data->scratch_index =
      micro_context->AllocateDecompressionScratchBuffer(node, kInputValue);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  micro_context->DeallocateTempAnetRuntimeTensor(input_value);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input_id =
      anet_runtime::micro::GetEvalInput(context, node, kInputVariableId);
  ANET_RUNTIME_DCHECK(input_id != nullptr);

  const AnetRuntimeEvalTensor* input_value =
      anet_runtime::micro::GetEvalInput(context, node, kInputValue);
  ANET_RUNTIME_DCHECK(input_value != nullptr);

  anet_runtime::MicroContext* micro_context = anet_runtime::GetMicroContext(context);
  MicroGraph& graph_info = micro_context->graph();

  MicroResourceVariables* resources = graph_info.GetResourceVariables();
  if (resources == nullptr) {
    MicroPrintf(
        "ASSIGN_VARIABLE requires resource variables. Please create "
        "ResourceVariables and pass it to the interpreter.");
    return kAnetRuntimeError;
  }

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  OpData* data = static_cast<OpData*>(node->user_data);
  const CompressionTensorData* comp_td =
      micro_context->GetTensorCompressionData(node, kInputValue);
  const void* buffer = anet_runtime::micro::GetTensorData<void>(
      micro_context, input_value, comp_td, data->scratch_index);
#else   // USE_ANET_MICRO_RUNTIME_COMPRESSION
  const void* buffer = anet_runtime::micro::GetTensorData<void>(input_value);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  ANET_RUNTIME_ENSURE_OK(context,
                    resources->Assign(input_id->data.i32[0],
                                      EvalTensorBytes(input_value), buffer));
  return kAnetRuntimeOk;
}

}  // namespace.

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

ANET_MICRO_RUNTIMERegistration Register_ASSIGN_VARIABLE() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);

#else  // USE_ANET_MICRO_RUNTIME_COMPRESSION

ANET_MICRO_RUNTIMERegistration Register_ASSIGN_VARIABLE() {
  return anet_runtime::micro::RegisterOp(nullptr, Prepare, Eval);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
}

}  // namespace micro
}  // namespace anet_runtime
