#ifndef ANET_RUNTIME_MICRO_MICRO_INTERPRETER_CONTEXT_H_
#define ANET_RUNTIME_MICRO_MICRO_INTERPRETER_CONTEXT_H_

#include <cstddef>
#include <initializer_list>

#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_context.h"
#include "anet_runtime/micro/micro_interpreter_graph.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {

// A full implementation of the MicroContext, to be used by the
// MicroInterpreter. Kernels should not depend on this directly. Instead they
// should only depend on the MicroContext.
class MicroInterpreterContext : public MicroContext {
 public:
  // Enum that allows MicroContext to keep track of the stages different memory
  // planning APIs are available to kernels.
  enum class InterpreterState {
    kInit,
    kPrepare,
    kMemoryPlanning,
    kInvoke,
  };

  // Does not take any ownership, and all pointers must refer to valid objects
  // that outlive the one constructed.
  MicroInterpreterContext(MicroAllocator* allocator, const Model* model,
                          MicroInterpreterGraph* graph);
  virtual ~MicroInterpreterContext();

  // Allocate persistent buffer which has the same life time as the interpreter.
  // Returns nullptr on failure.
  // The memory is allocated from the tail.
  // This method is only available in Init or Prepare stage.
  // Virtual so that it can be faked for kernel tests.
  virtual void* AllocatePersistentBuffer(size_t bytes) override;

  // True once a kernel's AllocatePersistentBuffer has returned nullptr.
  // Kernel Init functions cannot report an error, and many keep the result
  // as their user data without a check, so the interpreter refuses the model
  // instead of preparing kernels on missing memory.
  bool PersistentAllocationFailed() const {
    return persistent_allocation_failed_;
  }

  // Request a scratch buffer in the arena through static memory planning.
  // This method is only available in Prepare stage and the buffer is allocated
  // by the interpreter between Prepare and Eval stage. In Eval stage,
  // GetScratchBuffer API can be used to fetch the address.
  // Virtual so that it can be faked for kernel tests.
  virtual AnetRuntimeStatus RequestScratchBufferInArena(size_t bytes,
                                                   int* buffer_idx) override;

  // Get the scratch buffer pointer.
  // This method is only available in Eval stage.
  // Virtual so that it can be faked for kernel tests.
  virtual void* GetScratchBuffer(int buffer_idx) override;

  // Returns a temporary AnetRuntimeTensor struct for a given index.
  // Virtual so that it can be faked for kernel tests.
  virtual AnetRuntimeTensor* AllocateTempAnetRuntimeTensor(int tensor_idx) override;

  // Deallocates a temp AnetRuntimeTensor.
  // Virtual so that it can be faked for kernel tests.
  virtual void DeallocateTempAnetRuntimeTensor(AnetRuntimeTensor* tensor) override;

  // Returns a pointer to a temporary buffer (from the arena).
  // This API is only valid from the kernel's Prepare function and
  // the buffer's lifetime is also that of the Prepare function.
  // Virtual so that it can be faked for kernel tests.
  virtual uint8_t* AllocateTempBuffer(size_t size, size_t alignment) override;

  // Signals that the temporary buffer is no longer needed.
  // Virtual so that it can be faked for kernel tests.
  virtual void DeallocateTempBuffer(uint8_t* buffer) override;

  // Returns a AnetRuntimeEvalTensor struct for a given index.
  // Virtual so that it can be faked for kernel tests.
  virtual AnetRuntimeEvalTensor* GetEvalTensor(int tensor_idx) override;

  // Sets the State of MemoryPlanning MicroInterpreterContext
  void SetInterpreterState(InterpreterState state);

  // Sets the State of MemoryPlanning MicroInterpreterContext
  InterpreterState GetInterpreterState() const;

  // Does not take ownership of the pointer and the pointer must refer to valid
  // an object that outlive this class instance.
  // This can only be called once to set one external context.
  AnetRuntimeStatus set_external_context(void* external_context_payload) override;

  void* external_context() override { return external_context_payload_; }

  MicroGraph& graph() override { return graph_; }

  // Sets the pointer to a list of ScratchBufferHandle instances.
  // Not API between ANET_MICRO_RUNTIME and kernels. Primarily used by the framework for
  // housekeeping in MicroInterpreterContext.
  void SetScratchBufferHandles(ScratchBufferHandle* scratch_buffer_handles);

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

  // Only available during Prepare & Eval. Returns nullptr on failure, otherwise
  // returns a pointer to the buffer.
  void* DecompressTensorToBuffer(const AnetRuntimeEvalTensor& tensor,
                                 const CompressionTensorData& compression_data,
                                 void* buffer) override;

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Set the alternate decompression memory regions.
  // Can only be called during the MicroInterpreter kInit state.
  AnetRuntimeStatus SetDecompressionMemory(const AlternateMemoryRegion* regions,
                                      size_t count) override;

  // Return a pointer to memory that can be used for decompression.
  // The pointer will be aligned to the <alignment> value.
  // Return nullptr if the requested size is not available.
  // Can be called during kPrepare state.
  void* AllocateDecompressionMemory(size_t bytes, size_t alignment) override;

  // Set the alternate MicroProfilerInterface.
  // This can be used to profile subsystems simultaneously with the profiling
  // of kernels during the Eval phase.  See (b/379584353).
  // The alternate MicroProfilerInterface is currently used by the tensor
  // decompression subsystem.
  AnetRuntimeStatus SetAlternateProfiler(
      MicroProfilerInterface* alt_profiler) override;

  // Get the alternate MicroProfilerInterface.
  // This can be used to profile subsystems simultaneously with the profiling
  // of kernels during the Eval phase.  See (b/379584353).
  // The alternate MicroProfilerInterface is currently used by the tensor
  // decompression subsystem.
  MicroProfilerInterface* GetAlternateProfiler() const override;

  // Set the DECODE operator custom registrations.
  // Can only be called during the kInit state.
  AnetRuntimeStatus SetCustomDecodeRegistrations(
      const CustomDecodeRegistration* registrations, size_t count) override;

 private:
  MicroAllocator& allocator_;
  MicroInterpreterGraph& graph_;
  const Model* model_;
  InterpreterState state_;
  bool persistent_allocation_failed_ = false;

  ScratchBufferHandle* scratch_buffer_handles_ = nullptr;
  void* external_context_payload_ = nullptr;
  MicroProfilerInterface* alt_profiler_ = nullptr;

  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::MicroInterpreterContext;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_INTERPRETER_CONTEXT_H_
