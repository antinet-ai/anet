#ifndef ANET_RUNTIME_MICRO_MICRO_CONTEXT_H_
#define ANET_RUNTIME_MICRO_MICRO_CONTEXT_H_

#include <cstddef>
#include <cstdint>
#include <utility>

#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_graph.h"
#include "anet_runtime/micro/micro_profiler_interface.h"

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

#include "anet_runtime/micro/compression.h"

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

namespace anet_runtime {
namespace micro {

class DecodeState;  // can't use decode_state.h due to circular include

// MicroContext is the API between ANET_MICRO_RUNTIME and the kernels.
class MicroContext {
 public:
  virtual ~MicroContext() = default;

  // Allocate persistent buffer which has the same life time as the interpreter.
  // Returns nullptr on failure.
  // The memory is allocated from the tail.
  // This method is only available in Init or Prepare stage.
  virtual void* AllocatePersistentBuffer(size_t bytes) = 0;

  // Request a scratch buffer in the arena through static memory planning.
  // This method is only available in Prepare stage and the buffer is allocated
  // by the interpreter between Prepare and Eval stage. In Eval stage,
  // GetScratchBuffer API can be used to fetch the address.
  virtual AnetRuntimeStatus RequestScratchBufferInArena(size_t bytes,
                                                   int* buffer_idx) = 0;

  // Get the scratch buffer pointer.
  // This method is only available in Eval stage.
  virtual void* GetScratchBuffer(int buffer_idx) = 0;

  // Returns a temporary AnetRuntimeTensor struct for a given index.
  virtual AnetRuntimeTensor* AllocateTempAnetRuntimeTensor(int tensor_idx) = 0;

  // Returns a temporary AnetRuntimeTensor struct for the specified input tensor of a
  // given mode. This is the recommended API over the deprecated
  // GetInput/GetInputSafe to get a temp input tensor. The returned tensor shall
  // be freed via calling DeallocateTempAnetRuntimeTensor.
  AnetRuntimeTensor* AllocateTempInputTensor(const AnetRuntimeNode* node, int index);

  // Returns a temporary AnetRuntimeTensor struct for the specified output tensor of
  // a given mode. This is the recommended API over the deprecated
  // GetOutput/GetOutputSafe to get a temp output tensor. The returned tensor
  // shall be freed via calling DeallocateTempAnetRuntimeTensor.
  AnetRuntimeTensor* AllocateTempOutputTensor(const AnetRuntimeNode* node, int index);

  // Which outputs the operator being prepared has asked for. A kernel writes only the outputs it
  // prepares, so an output it never asks for would keep whatever the arena held (specs/0076,
  // FUP-20).
  static constexpr int kLargestTrackedOutputCount = 64;
  void ForgetPreparedOutputs() { prepared_outputs_ = 0; }
  bool OutputWasPrepared(int index) const {
    return index >= 0 && index < kLargestTrackedOutputCount &&
           (prepared_outputs_ >> index) & 1u;
  }

  // Returns a temporary AnetRuntimeTensor struct for the specified intermediate
  // tensor of a given mode. This is the recommended API over the deprecated
  // GetIntermediates/GetIntermediatesSafe to get a temp intermediate tensor.
  // The returned tensor shall be freed via calling DeallocateTempAnetRuntimeTensor.
  AnetRuntimeTensor* AllocateTempIntermediateTensor(const AnetRuntimeNode* node,
                                               int index);

  // Deallocates a temp AnetRuntimeTensor.
  virtual void DeallocateTempAnetRuntimeTensor(AnetRuntimeTensor* tensor) = 0;

  // Returns a pointer to a temporary buffer (from the arena).
  // This API is only valid from the kernel's Prepare function and
  // the buffer's lifetime is also that of the Prepare function.
  virtual uint8_t* AllocateTempBuffer(size_t size, size_t alignment) = 0;

  // Signals that the temporary buffer is no longer needed.
  virtual void DeallocateTempBuffer(uint8_t* buffer) = 0;

  // Returns a AnetRuntimeEvalTensor struct for a given index.
  virtual AnetRuntimeEvalTensor* GetEvalTensor(int tensor_idx) = 0;

  // Does not take ownership of the pointer and the pointer must refer to valid
  // an object that outlive this class instance.
  // This can only be called once to set one external context.
  virtual AnetRuntimeStatus set_external_context(void* external_context_payload) = 0;

  virtual void* external_context() = 0;

  virtual MicroGraph& graph() = 0;

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Available during Prepare & Eval. Returns false if tensor is not
  // compressed.
  virtual bool IsTensorCompressed(const AnetRuntimeNode* node, int tensor_idx) = 0;

  // Only available during Prepare. The kernel is responsible for storing the
  // scratch buffer handle.
  virtual int AllocateDecompressionScratchBuffer(const AnetRuntimeNode* node,
                                                 int tensor_idx) = 0;

  // Available during Prepare & Eval. Returns nullptr if tensor is not
  // compressed.
  virtual const CompressionTensorData* GetTensorCompressionData(
      const AnetRuntimeNode* node, int tensor_idx) = 0;

  // Only available during Prepare & Eval. Returns nullptr on failure, otherwise
  // returns a pointer to the buffer.
  virtual void* DecompressTensorToBuffer(
      const AnetRuntimeEvalTensor& tensor,
      const CompressionTensorData& compression_data, void* buffer);

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  // Used for configuring alternate decompression memory
  struct AlternateMemoryRegion {
    void* address;
    size_t bytes;
  };

  // Set the alternate decompression memory regions.
  // Can only be called during the kInit state.
  virtual AnetRuntimeStatus SetDecompressionMemory(
      const AlternateMemoryRegion* regions, size_t count);

  // Return a pointer to memory that can be used for decompression.
  // The pointer will be aligned to the <alignment> value.
  // Return nullptr if the requested size is not available.
  // Can be called during kPrepare state.
  virtual void* AllocateDecompressionMemory(size_t bytes, size_t alignment);

  // Reset all allocation tracking.
  // Can be called during kPrepare state.
  virtual void ResetDecompressionMemoryAllocations();

  // Set the alternate MicroProfilerInterface.
  // This can be used to profile subsystems simultaneously with the profiling
  // of kernels during the Eval phase.  See (b/379584353).
  // The alternate MicroProfilerInterface is currently used by the tensor
  // decompression subsystem.
  virtual AnetRuntimeStatus SetAlternateProfiler(
      MicroProfilerInterface* alt_profiler) {
    return kAnetRuntimeError;
  }

  // Get the alternate MicroProfilerInterface.
  // This can be used to profile subsystems simultaneously with the profiling
  // of kernels during the Eval phase.  See (b/379584353).
  // The alternate MicroProfilerInterface is currently used by the tensor
  // decompression subsystem.
  virtual MicroProfilerInterface* GetAlternateProfiler() const {
    return nullptr;
  }

  struct CustomDecodeRegistration {
    anet_runtime::micro::DecodeState* (*create_state)(const CustomDecodeRegistration&,
                                                const AnetRuntimeContext&,
                                                MicroProfilerInterface*);
    uint8_t type;  // custom decode type
  };

  // Set the DECODE operator custom registrations.
  // Can only be called during the kInit state.
  virtual AnetRuntimeStatus SetCustomDecodeRegistrations(
      const CustomDecodeRegistration* registrations, size_t count);

  // Get the custom DECODE operator registrations.
  std::pair<const CustomDecodeRegistration*, size_t /*count*/>
  GetCustomDecodeRegistrations() const {
    return std::make_pair(custom_decode_registrations_,
                          custom_decode_registrations_size_);
  }

  // Initializes the AnetRuntimeContext impl_ pointer to bind to this MicroContext
  // instance.
  void InitAnetRuntimeContext(AnetRuntimeContext* context);

 private:
  const AlternateMemoryRegion* decompress_regions_ = nullptr;
  size_t decompress_regions_size_ = 0;
  // array of size_t elements with length equal to decompress_regions_size_
  size_t* decompress_regions_allocations_ = nullptr;

  const CustomDecodeRegistration* custom_decode_registrations_ = nullptr;
  size_t custom_decode_registrations_size_ = 0;

  uint64_t prepared_outputs_ = 0;

  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

inline MicroContext* GetMicroContext(const AnetRuntimeContext* context) {
  return reinterpret_cast<MicroContext*>(context->impl_);
}

}  // namespace micro

using micro::GetMicroContext;
using micro::MicroContext;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_CONTEXT_H_
