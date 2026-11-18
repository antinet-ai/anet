#include "anet_runtime/micro/micro_interpreter_context.h"

#include <algorithm>
#include <cstdint>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {

namespace {

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

int GetInputTensorIndex(const AnetRuntimeNode* node, const int index) {
  if (index >= 0 && index < node->inputs->size) {
    const int tensor_index = node->inputs->data[index];
    if (tensor_index != kAnetRuntimeOptionalTensor) {
      return tensor_index;
    }
  }
  return -1;
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

}  // namespace

MicroInterpreterContext::MicroInterpreterContext(MicroAllocator* allocator,
                                                 const Model* model,
                                                 MicroInterpreterGraph* graph)
    : allocator_(*allocator),
      graph_(*graph),
      model_(model),
      state_(InterpreterState::kInit) {}

MicroInterpreterContext::~MicroInterpreterContext() {}

void* MicroInterpreterContext::AllocatePersistentBuffer(size_t bytes) {
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kPrepare ||
                state_ == InterpreterState::kInit);
  void* buffer = allocator_.AllocatePersistentBuffer(bytes);
  if (buffer == nullptr) {
    persistent_allocation_failed_ = true;
  }
  return buffer;
}

AnetRuntimeStatus MicroInterpreterContext::RequestScratchBufferInArena(
    size_t bytes, int* buffer_idx) {
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kPrepare);
  return allocator_.RequestScratchBufferInArena(
      bytes, graph_.GetCurrentSubgraphIndex(), buffer_idx);
}

void* MicroInterpreterContext::GetScratchBuffer(int buffer_idx) {
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kInvoke);
  ScratchBufferHandle* handle = scratch_buffer_handles_ + buffer_idx;
  return handle->data;
}

AnetRuntimeTensor* MicroInterpreterContext::AllocateTempAnetRuntimeTensor(
    int tensor_idx) {
  return allocator_.AllocateTempAnetRuntimeTensor(model_, graph_.GetAllocations(),
                                             tensor_idx,
                                             graph_.GetCurrentSubgraphIndex());
}

void MicroInterpreterContext::DeallocateTempAnetRuntimeTensor(AnetRuntimeTensor* tensor) {
  return allocator_.DeallocateTempAnetRuntimeTensor(tensor);
}

uint8_t* MicroInterpreterContext::AllocateTempBuffer(size_t size,
                                                     size_t alignment) {
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kPrepare);
  return allocator_.AllocateTempBuffer(size, alignment);
}

void MicroInterpreterContext::DeallocateTempBuffer(uint8_t* buffer) {
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kPrepare);
  allocator_.DeallocateTempBuffer(buffer);
}

AnetRuntimeEvalTensor* MicroInterpreterContext::GetEvalTensor(int tensor_idx) {
  return &graph_.GetAllocations()[graph_.GetCurrentSubgraphIndex()]
              .tensors[tensor_idx];
}

void MicroInterpreterContext::SetScratchBufferHandles(
    ScratchBufferHandle* scratch_buffer_handles) {
  scratch_buffer_handles_ = scratch_buffer_handles;
}

AnetRuntimeStatus MicroInterpreterContext::set_external_context(
    void* external_context_payload) {
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kInit ||
                state_ == InterpreterState::kPrepare ||
                state_ == InterpreterState::kInvoke);
  if (external_context_payload == nullptr ||
      external_context_payload_ != nullptr) {
    MicroPrintf(
        "Attempting to set external context to %x but it was %x already",
        external_context_payload, external_context_payload_);
    return kAnetRuntimeError;
  }

  external_context_payload_ = external_context_payload;
  return kAnetRuntimeOk;
}

void MicroInterpreterContext::SetInterpreterState(InterpreterState state) {
  state_ = state;
}

MicroInterpreterContext::InterpreterState
MicroInterpreterContext::GetInterpreterState() const {
  return state_;
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

// Available during Prepare & Eval. Returns false if tensor is not
// compressed.
bool MicroInterpreterContext::IsTensorCompressed(const AnetRuntimeNode* node,
                                                 int tensor_idx) {
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kPrepare ||
                state_ == InterpreterState::kInvoke);

  const SubgraphAllocations* allocations =
      &graph_.GetAllocations()[graph_.GetCurrentSubgraphIndex()];
  if (allocations->compressed.tensors == nullptr) {
    return false;
  }
  int index = GetInputTensorIndex(node, tensor_idx);
  if (index == -1) {
    return false;
  }
  return allocations->compressed.tensors[index] != nullptr;
}

// Only available during Prepare. The kernel is responsible for storing the
// scratch buffer handle.
int MicroInterpreterContext::AllocateDecompressionScratchBuffer(
    const AnetRuntimeNode* node, int tensor_idx) {
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kPrepare);

  const SubgraphAllocations* allocations =
      &graph_.GetAllocations()[graph_.GetCurrentSubgraphIndex()];
  if (allocations->compressed.tensors == nullptr) {
    return -1;
  }
  int index = GetInputTensorIndex(node, tensor_idx);
  if (index == -1 || allocations->compressed.tensors[index] == nullptr) {
    return -1;
  }
  const AnetRuntimeEvalTensor* tensor = &allocations->tensors[index];
  const size_t byte_count = EvalTensorBytes(tensor);

  if (AllocateDecompressionMemory(byte_count, MicroArenaBufferAlignment()) !=
      nullptr) {
    // Tensor fits in alternate decompression memory, no need to allocate
    // scratch buffer.
    return -1;
  }

  int scratch_index = -1;
  AnetRuntimeStatus result = RequestScratchBufferInArena(byte_count, &scratch_index);
  ANET_RUNTIME_DCHECK(scratch_index != -1 && result == kAnetRuntimeOk);

  return scratch_index;
}

// Available during Prepare & Eval. Returns nullptr if tensor is not
// compressed.
const CompressionTensorData* MicroInterpreterContext::GetTensorCompressionData(
    const AnetRuntimeNode* node, int tensor_idx) {
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kPrepare ||
                state_ == InterpreterState::kInvoke);

  const SubgraphAllocations* allocations =
      &graph_.GetAllocations()[graph_.GetCurrentSubgraphIndex()];
  if (allocations->compressed.tensors == nullptr) {
    return nullptr;
  }
  int index = GetInputTensorIndex(node, tensor_idx);
  if (index == -1) {
    return nullptr;
  }
  return allocations->compressed.tensors[index];
}

// Only available during Prepare & Eval. Returns nullptr on failure, otherwise
// returns a pointer to the buffer.
void* MicroInterpreterContext::DecompressTensorToBuffer(
    const AnetRuntimeEvalTensor& tensor,
    const CompressionTensorData& compression_data, void* buffer) {
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kPrepare ||
                state_ == InterpreterState::kInvoke);

  return MicroContext::DecompressTensorToBuffer(tensor, compression_data,
                                                buffer);
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

AnetRuntimeStatus MicroInterpreterContext::SetDecompressionMemory(
    const AlternateMemoryRegion* regions, size_t count) {
  if (state_ != InterpreterState::kInit) {
    return kAnetRuntimeError;
  }

  return MicroContext::SetDecompressionMemory(regions, count);
}

void* MicroInterpreterContext::AllocateDecompressionMemory(size_t bytes,
                                                           size_t alignment) {
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kPrepare ||
                state_ == InterpreterState::kInvoke);
#else
  ANET_RUNTIME_DCHECK(state_ == InterpreterState::kPrepare);
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  return MicroContext::AllocateDecompressionMemory(bytes, alignment);
}

AnetRuntimeStatus MicroInterpreterContext::SetAlternateProfiler(
    anet_runtime::MicroProfilerInterface* alt_profiler) {
  alt_profiler_ = alt_profiler;
  return kAnetRuntimeOk;
}

MicroProfilerInterface* MicroInterpreterContext::GetAlternateProfiler() const {
  return alt_profiler_;
}

AnetRuntimeStatus MicroInterpreterContext::SetCustomDecodeRegistrations(
    const CustomDecodeRegistration* registrations, size_t count) {
  if (state_ != InterpreterState::kInit) {
    return kAnetRuntimeError;
  }
  return MicroContext::SetCustomDecodeRegistrations(registrations, count);
}

}  // namespace micro
}  // namespace anet_runtime
