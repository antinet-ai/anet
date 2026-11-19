#include "anet_runtime/micro/micro_interpreter_graph.h"

#include <algorithm>

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_profiler.h"

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

namespace anet_runtime {
namespace micro {
namespace {

const char* OpNameFromRegistration(const ANET_MICRO_RUNTIMERegistration* registration) {
  if (registration->builtin_code == BuiltinOperator_CUSTOM) {
    return registration->custom_name;
  } else {
    return EnumNameBuiltinOperator(BuiltinOperator(registration->builtin_code));
  }
}

// Check tensor shapes to determine if there are dynamic tensors present.
// Returns the index of the first dynamic tensor found, otherwise returns -1.
int CheckDynamicTensors(const AnetRuntimeIntArray* const tensor_indices,
                        const AnetRuntimeEvalTensor* const eval_tensors) {
  // some operators have no tensors, so node->inputs and/or node->outputs
  // can be <nullptr>.  This occurs in the MicroInterpreter unit tests.
  if (tensor_indices == nullptr) {
    return -1;
  }

  for (int i = 0; i < tensor_indices->size; i++) {
    const int tensor_index = tensor_indices->data[i];
    // Skip optional tensors
    if (tensor_index < 0) {
      continue;
    }

    // Check shape for dims <= 0.
    const AnetRuntimeEvalTensor* const tp = eval_tensors + tensor_index;
    if (tp->dims->size == 1 && tp->dims->data[0] == 0) {
      // Legacy scalar shapes (dims->size == 1 && dims->data[0] == 0)
      continue;
    }
    // This code can handle scalar tensors (dims->size == 0)
    if (!std::all_of(tp->dims->data, tp->dims->data + tp->dims->size,
                     [](int dim) { return dim > 0; })) {
      return tensor_index;
    }
  }

  return -1;
}

AnetRuntimeStatus EveryOutputWasPrepared(const MicroContext& micro_context,
                                         const AnetRuntimeNode& node,
                                         const ANET_MICRO_RUNTIMERegistration* registration) {
  // A custom kernel's outputs are its own contract (an NPU operator need not prepare them), and IF
  // and WHILE write theirs by copying a subgraph's, whose count their prepare checks.
  const int32_t code = registration->builtin_code;
  if (node.outputs == nullptr || code == BuiltinOperator_CUSTOM || code == BuiltinOperator_IF ||
      code == BuiltinOperator_WHILE) {
    return kAnetRuntimeOk;
  }
  for (int index = 0; index < node.outputs->size; ++index) {
    if (node.outputs->data[index] >= 0 && !micro_context.OutputWasPrepared(index)) {
      MicroPrintf("Node %s lists output %d, which its kernel never prepares",
                  OpNameFromRegistration(registration), index);
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}

}  // namespace

MicroInterpreterGraph::MicroInterpreterGraph(
    AnetRuntimeContext* context, const Model* model, MicroAllocator* allocator,
    MicroResourceVariables* resource_variables,
    MicroProfilerInterface* profiler)
    : context_(context),
      model_(model),
      allocator_(allocator),
      current_subgraph_index_(0),
      current_operator_index_(0),
      resource_variables_(resource_variables),
      profiler_(profiler) {
  if (model != nullptr) {
    subgraphs_ = model->subgraphs();
  }
}

MicroInterpreterGraph::~MicroInterpreterGraph() {}

AnetRuntimeStatus MicroInterpreterGraph::InitSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;
  uint32_t previous_operator_idx = current_operator_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (current_operator_index_ = 0; current_operator_index_ < operators_size;
         ++current_operator_index_) {
      AnetRuntimeNode* node = &(subgraph_allocations_[subgraph_idx]
                               .node_and_registrations[current_operator_index_]
                               .node);
      const ANET_MICRO_RUNTIMERegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[current_operator_index_]
              .registration;
      size_t init_data_size;
      const char* init_data;
      if (registration->builtin_code == BuiltinOperator_CUSTOM) {
        init_data = reinterpret_cast<const char*>(node->custom_initial_data);
        init_data_size = node->custom_initial_data_size;
      } else {
        init_data = reinterpret_cast<const char*>(node->builtin_data);
        init_data_size = 0;
      }
      if (registration->init) {
        node->user_data =
            registration->init(context_, init_data, init_data_size);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;
  current_operator_index_ = previous_operator_idx;
  subgraphs_initialized_ = true;

  return kAnetRuntimeOk;
}

AnetRuntimeStatus MicroInterpreterGraph::PrepareSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;
  uint32_t previous_operator_idx = current_operator_index_;
  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (current_operator_index_ = 0; current_operator_index_ < operators_size;
         ++current_operator_index_) {
      AnetRuntimeNode* node = &(subgraph_allocations_[subgraph_idx]
                               .node_and_registrations[current_operator_index_]
                               .node);
      const ANET_MICRO_RUNTIMERegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[current_operator_index_]
              .registration;
      GetMicroContext(context_)->ForgetPreparedOutputs();
      if (registration->prepare != nullptr) {
        AnetRuntimeStatus prepare_status = registration->prepare(context_, node);
        if (prepare_status != kAnetRuntimeOk) {
          MicroPrintf("Node %s (number %u) failed to prepare with status %d",
                      OpNameFromRegistration(registration),
                      current_operator_index_, prepare_status);
          return kAnetRuntimeError;
        }
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
        GetMicroContext(context_)->ResetDecompressionMemoryAllocations();
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
      }

      ANET_RUNTIME_ENSURE_STATUS(
          EveryOutputWasPrepared(*GetMicroContext(context_), *node, registration));

      const int dynamic_tensor_index = CheckDynamicTensors(
          node->outputs, subgraph_allocations_[subgraph_idx].tensors);
      if (dynamic_tensor_index != -1) {
        MicroPrintf(
            "Op#%u (%s) of subgraph %u has dynamic tensor #%d\n"
            "Dynamic tensors are not supported",
            current_operator_index_, OpNameFromRegistration(registration),
            current_subgraph_index_, dynamic_tensor_index);
        return kAnetRuntimeError;
      }

      allocator_->FinishPrepareNodeAllocations(
          /*node_id=*/current_operator_index_);
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;
  current_operator_index_ = previous_operator_idx;
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MicroInterpreterGraph::ResetSubgraphs() {
  int previous_subgraph_idx = current_subgraph_index_;
  uint32_t previous_operator_idx = current_operator_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (current_operator_index_ = 0; current_operator_index_ < operators_size;
         ++current_operator_index_) {
      AnetRuntimeNode* node = &(subgraph_allocations_[subgraph_idx]
                               .node_and_registrations[current_operator_index_]
                               .node);
      const ANET_MICRO_RUNTIMERegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[current_operator_index_]
              .registration;
      // registration is allocated outside the interpreter, so double check to
      // make sure it's not nullptr;
      if (registration != nullptr && registration->reset != nullptr) {
        registration->reset(context_, node->user_data);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;
  current_operator_index_ = previous_operator_idx;

  return kAnetRuntimeOk;
}

AnetRuntimeStatus MicroInterpreterGraph::FreeSubgraphs() {
  if (!subgraphs_initialized_) {
    return kAnetRuntimeOk;
  }
  int previous_subgraph_idx = current_subgraph_index_;
  uint32_t previous_operator_idx = current_operator_index_;

  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    current_subgraph_index_ = subgraph_idx;
    uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
    for (current_operator_index_ = 0; current_operator_index_ < operators_size;
         ++current_operator_index_) {
      AnetRuntimeNode* node = &(subgraph_allocations_[subgraph_idx]
                               .node_and_registrations[current_operator_index_]
                               .node);
      const ANET_MICRO_RUNTIMERegistration* registration =
          subgraph_allocations_[subgraph_idx]
              .node_and_registrations[current_operator_index_]
              .registration;
      // registration is allocated outside the interpreter, so double check to
      // make sure it's not nullptr;
      if (registration != nullptr && registration->free != nullptr) {
        registration->free(context_, node->user_data);
      }
    }
  }
  current_subgraph_index_ = previous_subgraph_idx;
  current_operator_index_ = previous_operator_idx;

  return kAnetRuntimeOk;
}

AnetRuntimeStatus MicroInterpreterGraph::InvokeSubgraph(int subgraph_idx) {
  int previous_subgraph_idx = current_subgraph_index_;
  uint32_t previous_operator_idx = current_operator_index_;
  current_subgraph_index_ = subgraph_idx;

  if (static_cast<size_t>(subgraph_idx) >= subgraphs_->size()) {
    MicroPrintf("Accessing subgraph %d but only %d subgraphs found",
                subgraph_idx, subgraphs_->size());
    return kAnetRuntimeError;
  }
  AnetRuntimeStatus invoke_status = kAnetRuntimeOk;
  uint32_t operators_size = NumSubgraphOperators(model_, subgraph_idx);
  for (current_operator_index_ = 0; current_operator_index_ < operators_size;
       ++current_operator_index_) {
    AnetRuntimeNode* node = &(subgraph_allocations_[subgraph_idx]
                             .node_and_registrations[current_operator_index_]
                             .node);
    const ANET_MICRO_RUNTIMERegistration* registration =
        subgraph_allocations_[subgraph_idx]
            .node_and_registrations[current_operator_index_]
            .registration;

// This ifdef is needed (even though ScopedMicroProfiler itself is a no-op with
// -DANET_RUNTIME_STRIP_ERROR_STRINGS) because the function OpNameFromRegistration is
// only defined for builds with the error strings.
#if !defined(ANET_RUNTIME_STRIP_ERROR_STRINGS)
    ScopedMicroProfiler scoped_profiler(OpNameFromRegistration(registration),
                                        profiler_);
#endif

    ANET_RUNTIME_DCHECK(registration->invoke);
    invoke_status = registration->invoke(context_, node);
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    GetMicroContext(context_)->ResetDecompressionMemoryAllocations();
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

    // All AnetRuntimeTensor structs used in the kernel are allocated from temp
    // memory in the allocator. This creates a chain of allocations in the
    // temp section. The call below resets the chain of allocations to
    // prepare for the next call.
    allocator_->ResetTempAllocations();

    if (invoke_status != kAnetRuntimeOk) {
      if (invoke_status != kAnetRuntimeAbort) {
        MicroPrintf("Node %s (number %d) failed to invoke with status %d",
                    OpNameFromRegistration(registration),
                    current_operator_index_, invoke_status);
      }
      // make sure to restore subgraph and operator indices
      break;
    }
  }

  current_subgraph_index_ = previous_subgraph_idx;
  current_operator_index_ = previous_operator_idx;

  return invoke_status;
}

AnetRuntimeStatus MicroInterpreterGraph::ResetVariableTensors() {
  for (size_t subgraph_idx = 0; subgraph_idx < subgraphs_->size();
       subgraph_idx++) {
    const SubGraph* subgraph = (*subgraphs_)[subgraph_idx];
    for (size_t i = 0; i < subgraph->tensors()->size(); ++i) {
      auto* tensor = subgraph->tensors()->Get(i);
      if (tensor->is_variable()) {
        ANET_RUNTIME_ENSURE_STATUS(ResetTensorData(
            tensor, &subgraph_allocations_[subgraph_idx].tensors[i]));
      }
    }
  }
  if (resource_variables_ != nullptr) {
    resource_variables_->ResetAll();
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus MicroInterpreterGraph::ResetVariableTensor(int tensor_index,
                                                        int subgraph_index) {
  if (static_cast<size_t>(subgraph_index) >= subgraphs_->size()) {
    MicroPrintf("Accessing subgraph %d but only %d subgraphs found",
                subgraph_index, subgraphs_->size());
    return kAnetRuntimeError;
  }
  const SubGraph* subgraph = (*subgraphs_)[subgraph_index];
  if (subgraph->tensors() == nullptr ||
      static_cast<size_t>(tensor_index) >= subgraph->tensors()->size()) {
    MicroPrintf(
        "Accessing tensor %d but only %d tensors found in subgraph %d",
        tensor_index,
        (subgraph->tensors() != nullptr ? subgraph->tensors()->size() : 0),
        subgraph_index);
    return kAnetRuntimeError;
  }
  auto* tensor = subgraph->tensors()->Get(tensor_index);
  if (!tensor->is_variable()) {
    MicroPrintf("Accessing tensor %d in subgraph %d which is not a variable",
                tensor_index, subgraph_index);
    return kAnetRuntimeError;
  }

  return ResetTensorData(
      tensor, &subgraph_allocations_[subgraph_index].tensors[tensor_index]);
}

AnetRuntimeStatus MicroInterpreterGraph::ResetTensorData(
    const anet_runtime::Tensor* tensor, AnetRuntimeEvalTensor* eval_tensor) {
  size_t buffer_size;
  ANET_RUNTIME_ENSURE_STATUS(AnetRuntimeEvalTensorByteLength(eval_tensor, &buffer_size));

  int value = 0;
  if (tensor->type() == anet_runtime::TensorType_INT8 && tensor->quantization() &&
      tensor->quantization()->zero_point() &&
      tensor->quantization()->zero_point()->size() > 0) {
    value = tensor->quantization()->zero_point()->Get(0);
  }
  memset(eval_tensor->data.raw, value, buffer_size);

  return kAnetRuntimeOk;
}

int MicroInterpreterGraph::NumSubgraphs() {
  return model_->subgraphs()->size();
}

void MicroInterpreterGraph::SetSubgraphAllocations(
    SubgraphAllocations* subgraph_allocations) {
  subgraph_allocations_ = subgraph_allocations;
}

size_t MicroInterpreterGraph::NumSubgraphInputs(int subgraph_idx) {
  return model_->subgraphs()->Get(subgraph_idx)->inputs()->size();
}

AnetRuntimeEvalTensor* MicroInterpreterGraph::GetSubgraphInput(int subgraph_idx,
                                                          int input_idx) {
  int tensor_idx =
      model_->subgraphs()->Get(subgraph_idx)->inputs()->Get(input_idx);
  return &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
}

size_t MicroInterpreterGraph::NumSubgraphOutputs(int subgraph_idx) {
  return model_->subgraphs()->Get(subgraph_idx)->outputs() == nullptr
             ? 0
             : model_->subgraphs()->Get(subgraph_idx)->outputs()->size();
}

AnetRuntimeEvalTensor* MicroInterpreterGraph::GetSubgraphOutput(int subgraph_idx,
                                                           int output_idx) {
  int tensor_idx =
      model_->subgraphs()->Get(subgraph_idx)->outputs()->Get(output_idx);
  return &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
}

}  // namespace micro
}  // namespace anet_runtime
