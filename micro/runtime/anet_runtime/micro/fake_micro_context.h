#ifndef ANET_RUNTIME_MICRO_FAKE_MICRO_CONTEXT_H_
#define ANET_RUNTIME_MICRO_FAKE_MICRO_CONTEXT_H_

#include "anet_runtime/micro/arena_allocator/single_arena_buffer_allocator.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_graph.h"

namespace anet_runtime {
namespace micro {
// A fake of MicroContext for kernel util tests.
// TODO(b/272759060): FakeMicroContext currently inherits from MicroContext.
// Which allow tests to use functions from MicroContext that weren't added to
// FakeMicroContext in tests. This should be looked into further.

class FakeMicroContext : public MicroContext {
 public:
  ~FakeMicroContext() = default;

  FakeMicroContext(AnetRuntimeTensor* tensors, SingleArenaBufferAllocator* allocator,
                   MicroGraph* micro_graph
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
                   ,
                   const CompressedTensorList* compressed_tensors = nullptr
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
  );

  void* AllocatePersistentBuffer(size_t bytes) override;
  AnetRuntimeStatus RequestScratchBufferInArena(size_t bytes,
                                           int* buffer_index) override;
  void* GetScratchBuffer(int buffer_index) override;

  AnetRuntimeTensor* AllocateTempAnetRuntimeTensor(int tensor_index) override;
  void DeallocateTempAnetRuntimeTensor(AnetRuntimeTensor* tensor) override;
  bool IsAllTempAnetRuntimeTensorDeallocated();

  uint8_t* AllocateTempBuffer(size_t size, size_t alignment) override;
  void DeallocateTempBuffer(uint8_t* buffer) override;

  AnetRuntimeEvalTensor* GetEvalTensor(int tensor_index) override;

  AnetRuntimeStatus set_external_context(void* external_context_payload) override;
  void* external_context() override;
  MicroGraph& graph() override;

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Available during Prepare & Eval. Returns false if tensor is not
  // compressed.
  bool IsTensorCompressed(const AnetRuntimeNode* node, int tensor_idx) override;

  // Only available during Prepare. The kernel is responsible for storing the
  // scratch buffer handle.
  int AllocateDecompressionScratchBuffer(const AnetRuntimeNode* node,
                                         int tensor_idx) override;

  // Available during Prepare & Eval. Returns nullptr if tensor is not
  // compressed.
  const CompressionTensorData* GetTensorCompressionData(
      const AnetRuntimeNode* node, int tensor_idx) override;

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

 private:
  static constexpr int kNumScratchBuffers_ = 12;

  MicroGraph& graph_;
  int scratch_buffer_count_ = 0;
  uint8_t* scratch_buffers_[kNumScratchBuffers_];

  AnetRuntimeTensor* tensors_;
  int allocated_temp_count_ = 0;

  SingleArenaBufferAllocator* allocator_;

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  //
  // Compression
  //
  const CompressedTensorList* compressed_tensors_;

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::FakeMicroContext;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_FAKE_MICRO_CONTEXT_H_
