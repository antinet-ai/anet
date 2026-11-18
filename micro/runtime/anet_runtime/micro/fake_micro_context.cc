#include "anet_runtime/micro/fake_micro_context.h"

#include "anet_runtime/micro/arena_allocator/single_arena_buffer_allocator.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/micro_arena_constants.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {

FakeMicroContext::FakeMicroContext(
    AnetRuntimeTensor* tensors, SingleArenaBufferAllocator* allocator,
    MicroGraph* micro_graph
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    ,
    const CompressedTensorList* compressed_tensors
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
    )
    : graph_(*micro_graph),
      tensors_(tensors),
      allocator_(allocator)
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
      ,
      compressed_tensors_(compressed_tensors)
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
{
}

AnetRuntimeTensor* FakeMicroContext::AllocateTempAnetRuntimeTensor(int tensor_index) {
  allocated_temp_count_++;
  return &tensors_[tensor_index];
}

void FakeMicroContext::DeallocateTempAnetRuntimeTensor(AnetRuntimeTensor* tensor) {
  allocated_temp_count_--;
}

bool FakeMicroContext::IsAllTempAnetRuntimeTensorDeallocated() {
  return !allocated_temp_count_;
}

uint8_t* FakeMicroContext::AllocateTempBuffer(size_t size, size_t alignment) {
  allocated_temp_count_++;
  return allocator_->AllocateTemp(size, alignment);
}

void FakeMicroContext::DeallocateTempBuffer(uint8_t* buffer) {
  allocated_temp_count_--;
  allocator_->DeallocateTemp(buffer);
}

AnetRuntimeEvalTensor* FakeMicroContext::GetEvalTensor(int tensor_index) {
  AnetRuntimeEvalTensor* eval_tensor =
      reinterpret_cast<AnetRuntimeEvalTensor*>(allocator_->AllocateTemp(
          sizeof(AnetRuntimeEvalTensor), alignof(AnetRuntimeEvalTensor)));
  ANET_RUNTIME_DCHECK(eval_tensor != nullptr);

  // In unit tests, the AnetRuntimeTensor pointer contains the source of truth for
  // buffers and values:
  eval_tensor->data = tensors_[tensor_index].data;
  eval_tensor->dims = tensors_[tensor_index].dims;
  eval_tensor->type = tensors_[tensor_index].type;
  return eval_tensor;
}

void* FakeMicroContext::AllocatePersistentBuffer(size_t bytes) {
  // FakeMicroContext use SingleArenaBufferAllocator, which does not
  // automatically apply the buffer alignment like MicroAllocator. The buffer
  // alignment is potentially wasteful but allows the fake_micro_context to work
  // correctly with optimized kernels.
  return allocator_->AllocatePersistentBuffer(bytes,
                                              MicroArenaBufferAlignment());
}

AnetRuntimeStatus FakeMicroContext::RequestScratchBufferInArena(size_t bytes,
                                                           int* buffer_index) {
  ANET_RUNTIME_DCHECK(buffer_index != nullptr);

  if (scratch_buffer_count_ == kNumScratchBuffers_) {
    MicroPrintf("Exceeded the maximum number of scratch tensors allowed (%d).",
                kNumScratchBuffers_);
    return kAnetRuntimeError;
  }

  // For tests, we allocate scratch buffers from the tail and keep them around
  // for the lifetime of model. This means that the arena size in the tests will
  // be more than what we would have if the scratch buffers could share memory.
  scratch_buffers_[scratch_buffer_count_] =
      allocator_->AllocatePersistentBuffer(bytes, MicroArenaBufferAlignment());
  ANET_RUNTIME_DCHECK(scratch_buffers_[scratch_buffer_count_] != nullptr);

  *buffer_index = scratch_buffer_count_++;
  return kAnetRuntimeOk;
}

void* FakeMicroContext::GetScratchBuffer(int buffer_index) {
  ANET_RUNTIME_DCHECK(scratch_buffer_count_ <= kNumScratchBuffers_);
  if (buffer_index >= scratch_buffer_count_) {
    return nullptr;
  }
  return scratch_buffers_[buffer_index];
}

AnetRuntimeStatus FakeMicroContext::set_external_context(
    void* external_context_payload) {
  return kAnetRuntimeError;
}

void* FakeMicroContext::external_context() { return nullptr; }

MicroGraph& FakeMicroContext::graph() { return graph_; }

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

// Available during Prepare & Eval. Returns false if tensor is not
// compressed.
bool FakeMicroContext::IsTensorCompressed(const AnetRuntimeNode* node,
                                          int tensor_idx) {
  if (compressed_tensors_ != nullptr && tensor_idx < node->inputs->size) {
    int index = node->inputs->data[tensor_idx];
    if (index >= 0 && compressed_tensors_->tensors[index] != nullptr) {
      return true;
    }
  }

  return false;
}

// Only available during Prepare. The kernel is responsible for storing the
// scratch buffer handle.
int FakeMicroContext::AllocateDecompressionScratchBuffer(const AnetRuntimeNode* node,
                                                         int tensor_idx) {
  if (compressed_tensors_ == nullptr || tensor_idx >= node->inputs->size) {
    return -1;
  }
  int index = node->inputs->data[tensor_idx];
  if (index < 0 || compressed_tensors_->tensors[index] == nullptr) {
    return -1;
  }
  AnetRuntimeTensor* tensor = &tensors_[index];
  int scratch_index = -1;
  AnetRuntimeStatus result =
      RequestScratchBufferInArena(tensor->bytes, &scratch_index);
  if (result != kAnetRuntimeOk) {
    return -1;
  }

  return scratch_index;
}

// Available during Prepare & Eval. Returns nullptr if tensor is not
// compressed.
const CompressionTensorData* FakeMicroContext::GetTensorCompressionData(
    const AnetRuntimeNode* node, int tensor_idx) {
  if (compressed_tensors_ == nullptr || tensor_idx >= node->inputs->size) {
    return nullptr;
  }

  int index = node->inputs->data[tensor_idx];
  if (index < 0) {
    return nullptr;
  }

  return compressed_tensors_->tensors[index];
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

}  // namespace micro
}  // namespace anet_runtime
