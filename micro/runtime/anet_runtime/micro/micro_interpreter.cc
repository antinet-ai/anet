#include "anet_runtime/micro/micro_interpreter.h"

#include <cstdarg>
#include <cstddef>
#include <cstdint>

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "anet_runtime/micro/flatbuffer_conversions.h"
#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_interpreter_context.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_op_resolver.h"
#include "anet_runtime/micro/micro_profiler_interface.h"

namespace anet_runtime {
namespace micro {
namespace {
MemoryPlannerType FlagToMemoryPlannerType(bool preserve_all_tensors) {
  if (preserve_all_tensors) {
    return MemoryPlannerType::kLinear;
  } else {
    return MemoryPlannerType::kGreedy;
  }
}
}  // namespace

MicroInterpreter::MicroInterpreter(const Model* model,
                                   const MicroOpResolver& op_resolver,
                                   uint8_t* tensor_arena,
                                   size_t tensor_arena_size,
                                   MicroResourceVariables* resource_variables,
                                   MicroProfilerInterface* profiler,
                                   bool preserve_all_tensors)
    : model_(model),
      op_resolver_(op_resolver),
      allocator_(*MicroAllocator::Create(
          tensor_arena, tensor_arena_size,
          FlagToMemoryPlannerType(preserve_all_tensors))),
      graph_(&context_, model, &allocator_, resource_variables, profiler),
      tensors_allocated_(false),
      initialization_status_(kAnetRuntimeError),
      input_tensors_(nullptr),
      output_tensors_(nullptr),
      micro_context_(&allocator_, model_, &graph_) {
  Init(profiler);
}

MicroInterpreter::MicroInterpreter(const Model* model,
                                   const MicroOpResolver& op_resolver,
                                   MicroAllocator* allocator,
                                   MicroResourceVariables* resource_variables,
                                   MicroProfilerInterface* profiler)
    : model_(model),
      op_resolver_(op_resolver),
      allocator_(*allocator),
      graph_(&context_, model, allocator, resource_variables, profiler),
      tensors_allocated_(false),
      initialization_status_(kAnetRuntimeError),
      input_tensors_(nullptr),
      output_tensors_(nullptr),
      micro_context_(&allocator_, model_, &graph_) {
  Init(profiler);
}

MicroInterpreter::~MicroInterpreter() {
  if (graph_.GetAllocations() != nullptr) {
    graph_.FreeSubgraphs();
  }
}

void MicroInterpreter::Init([[maybe_unused]] MicroProfilerInterface* profiler) {
  micro_context_.SetInterpreterState(
      MicroInterpreterContext::InterpreterState::kInit);
  micro_context_.InitAnetRuntimeContext(&context_);

  initialization_status_ = kAnetRuntimeOk;
}

AnetRuntimeStatus MicroInterpreter::PrepareNodeAndRegistrationDataFromFlatbuffer() {
  for (int subgraph_idx = 0; subgraph_idx < graph_.NumSubgraphs();
       subgraph_idx++) {
    const SubGraph* subgraph = model_->subgraphs()->Get(subgraph_idx);
    ANET_RUNTIME_DCHECK(subgraph != nullptr);

    auto* opcodes = model_->operator_codes();
    AnetRuntimeBridgeBuiltinDataAllocator* builtin_data_allocator =
        allocator_.GetBuiltinDataAllocator();
    uint32_t operators_size = NumSubgraphOperators(subgraph);
    for (size_t i = 0; i < operators_size; ++i) {
      const auto* op = subgraph->operators()->Get(i);
      const size_t index = op->opcode_index();
      if (index >= opcodes->size()) {
        MicroPrintf("Missing registration for opcode_index %d\n", index);
        return kAnetRuntimeError;
      }
      const auto* opcode = opcodes->Get(index);
      AnetRuntimeStatus status =
          GetRegistrationFromOpCode(opcode, op_resolver_,
                                    &(graph_.GetAllocations()[subgraph_idx]
                                          .node_and_registrations[i]
                                          .registration));
      if (status != kAnetRuntimeOk) {
        MicroPrintf("Failed to get registration from op code %s\n ",
                    EnumNameBuiltinOperator(micro::GetBuiltinCode(opcode)));
        return status;
      }
      const auto* registration = graph_.GetAllocations()[subgraph_idx]
                                     .node_and_registrations[i]
                                     .registration;
      if (registration == nullptr) {
        MicroPrintf("Skipping op for opcode_index %d\n", index);
        return kAnetRuntimeError;
      }
      BuiltinOperator op_type =
          static_cast<BuiltinOperator>(registration->builtin_code);

      const char* custom_data = nullptr;
      size_t custom_data_size = 0;
      unsigned char* builtin_data = nullptr;

      if (op_type == BuiltinOperator_CUSTOM) {
        // Custom Ops may or may not have a non-null custom_options field.
        if (op->custom_options() != nullptr) {
          custom_data =
              reinterpret_cast<const char*>(op->custom_options()->data());
          custom_data_size = op->custom_options()->size();
        }
      } else {
        if (op->custom_options() != nullptr) {
          MicroPrintf(
              "Unsupported behavior: found builtin operator %s with custom "
              "options.\n",
              EnumNameBuiltinOperator(op_type));
          return kAnetRuntimeError;
        }

        AnetRuntimeBridgeBuiltinParseFunction parser =
            op_resolver_.GetOpDataParser(op_type);
        if (parser == nullptr) {
          MicroPrintf("Did not find a parser for %s",
                      EnumNameBuiltinOperator(op_type));

          return kAnetRuntimeError;
        }
        ANET_RUNTIME_ENSURE_STATUS(CallBuiltinParseFunction(
            parser, op, builtin_data_allocator, (void**)(&builtin_data)));
      }

      AnetRuntimeIntArray* inputs_array =
          FlatBufferVectorToAnetRuntimeTypeArray(op->inputs());
      AnetRuntimeIntArray* outputs_array =
          FlatBufferVectorToAnetRuntimeTypeArray(op->outputs());

      AnetRuntimeNode* node = &(
          graph_.GetAllocations()[subgraph_idx].node_and_registrations[i].node);
      *node = {};
      node->inputs = inputs_array;
      node->outputs = outputs_array;
      node->builtin_data = reinterpret_cast<void*>(builtin_data);
      node->custom_initial_data = custom_data;
      node->custom_initial_data_size = custom_data_size;

      if (op->intermediates() && (op->intermediates()->size() > 0)) {
        node->intermediates =
            FlatBufferVectorToAnetRuntimeTypeArray(op->intermediates());
      }
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MicroInterpreter::AllocateTensors() {
  SubgraphAllocations* allocations = allocator_.StartModelAllocation(model_);

  if (allocations == nullptr) {
    MicroPrintf("Failed starting model allocation.\n");
    initialization_status_ = kAnetRuntimeError;
    return kAnetRuntimeError;
  }

  graph_.SetSubgraphAllocations(allocations);

  ANET_RUNTIME_ENSURE_STATUS(PrepareNodeAndRegistrationDataFromFlatbuffer());

  micro_context_.SetInterpreterState(
      MicroInterpreterContext::InterpreterState::kInit);
  ANET_RUNTIME_ENSURE_STATUS(graph_.InitSubgraphs());
  if (micro_context_.PersistentAllocationFailed()) {
    MicroPrintf("A kernel could not allocate its persistent data.");
    return kAnetRuntimeError;
  }

  micro_context_.SetInterpreterState(
      MicroInterpreterContext::InterpreterState::kPrepare);

  ANET_RUNTIME_ENSURE_STATUS(graph_.PrepareSubgraphs());
  if (micro_context_.PersistentAllocationFailed()) {
    MicroPrintf("A kernel could not allocate its persistent data.");
    return kAnetRuntimeError;
  }

  micro_context_.SetInterpreterState(
      MicroInterpreterContext::InterpreterState::kMemoryPlanning);

  ANET_RUNTIME_ENSURE_STATUS(allocator_.FinishModelAllocation(
      model_, graph_.GetAllocations(), &scratch_buffer_handles_));

  micro_context_.SetScratchBufferHandles(scratch_buffer_handles_);

  // TODO(b/162311891): Drop these allocations when the interpreter supports
  // handling buffers from AnetRuntimeEvalTensor.
  input_tensors_ =
      reinterpret_cast<AnetRuntimeTensor**>(allocator_.AllocatePersistentBuffer(
          sizeof(AnetRuntimeTensor*) * inputs_size()));
  if (input_tensors_ == nullptr) {
    MicroPrintf(
        "Failed to allocate memory for context->input_tensors_, "
        "%d bytes required",
        sizeof(AnetRuntimeTensor*) * inputs_size());
    return kAnetRuntimeError;
  }

  for (size_t i = 0; i < inputs_size(); ++i) {
    input_tensors_[i] = allocator_.AllocatePersistentAnetRuntimeTensor(
        model_, graph_.GetAllocations(), inputs().Get(i), 0);
    if (input_tensors_[i] == nullptr) {
      MicroPrintf("Failed to initialize input tensor %d", i);
      return kAnetRuntimeError;
    }
  }

  // TODO(b/162311891): Drop these allocations when the interpreter supports
  // handling buffers from AnetRuntimeEvalTensor.
  output_tensors_ =
      reinterpret_cast<AnetRuntimeTensor**>(allocator_.AllocatePersistentBuffer(
          sizeof(AnetRuntimeTensor*) * outputs_size()));
  if (output_tensors_ == nullptr) {
    MicroPrintf(
        "Failed to allocate memory for context->output_tensors_, "
        "%d bytes required",
        sizeof(AnetRuntimeTensor*) * outputs_size());
    return kAnetRuntimeError;
  }

  for (size_t i = 0; i < outputs_size(); ++i) {
    output_tensors_[i] = allocator_.AllocatePersistentAnetRuntimeTensor(
        model_, graph_.GetAllocations(), outputs().Get(i), 0);
    if (output_tensors_[i] == nullptr) {
      MicroPrintf("Failed to initialize output tensor %d", i);
      return kAnetRuntimeError;
    }
  }

  ANET_RUNTIME_ENSURE_STATUS(Reset());

  tensors_allocated_ = true;
  micro_context_.SetInterpreterState(
      MicroInterpreterContext::InterpreterState::kInvoke);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MicroInterpreter::Invoke() {
  if (initialization_status_ != kAnetRuntimeOk) {
    MicroPrintf("Invoke() called after initialization failed\n");
    return kAnetRuntimeError;
  }

  // Ensure tensors are allocated before the interpreter is invoked to avoid
  // difficult to debug segfaults.
  if (!tensors_allocated_) {
    ANET_RUNTIME_ENSURE_STATUS(AllocateTensors());
  }
  return graph_.InvokeSubgraph(0);
}

AnetRuntimeTensor* MicroInterpreter::input(size_t index) {
  const size_t length = inputs_size();
  if (index >= length) {
    MicroPrintf("Input index %d out of range (length is %d)", index, length);
    return nullptr;
  }
  return input_tensors_[index];
}

AnetRuntimeTensor* MicroInterpreter::output(size_t index) {
  const size_t length = outputs_size();
  if (index >= length) {
    MicroPrintf("Output index %d out of range (length is %d)", index, length);
    return nullptr;
  }
  return output_tensors_[index];
}

AnetRuntimeStatus MicroInterpreter::Reset() {
  AnetRuntimeStatus status = graph_.ResetSubgraphs();
  if (status != kAnetRuntimeOk) {
    return status;
  }
  return graph_.ResetVariableTensors();
}

AnetRuntimeEvalTensor* MicroInterpreter::GetTensor(int tensor_index,
                                              int subgraph_index) {
  if (!allocator_.preserves_all_tensor()) {
    MicroPrintf("GetTensor requires all tensors to be preserved");
    return nullptr;
  }
  return &graph_.GetAllocations()[subgraph_index].tensors[tensor_index];
}

AnetRuntimeStatus MicroInterpreter::ResetVariableTensor(int tensor_index,
                                                   int subgraph_index) {
  return graph_.ResetVariableTensor(tensor_index, subgraph_index);
}

AnetRuntimeStatus MicroInterpreter::SetMicroExternalContext(
    void* external_context_payload) {
  return micro_context_.set_external_context(external_context_payload);
}

AnetRuntimeStatus MicroInterpreter::SetAlternateProfiler(
    MicroProfilerInterface* alt_profiler) {
  return micro_context_.SetAlternateProfiler(alt_profiler);
}

AnetRuntimeStatus MicroInterpreter::SetDecompressionMemory(
    const MicroContext::AlternateMemoryRegion* regions, size_t count) {
  return micro_context_.SetDecompressionMemory(regions, count);
}

AnetRuntimeStatus MicroInterpreter::SetCustomDecodeRegistrations(
    const MicroContext::CustomDecodeRegistration* registrations, size_t count) {
  return micro_context_.SetCustomDecodeRegistrations(registrations, count);
}

}  // namespace micro
}  // namespace anet_runtime
