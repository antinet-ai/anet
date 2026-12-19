#ifndef ANET_RUNTIME_MICRO_RECORDING_MICRO_ALLOCATOR_H_
#define ANET_RUNTIME_MICRO_RECORDING_MICRO_ALLOCATOR_H_

#include "anet_runtime/micro/arena_allocator/recording_single_arena_buffer_allocator.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/micro_allocator.h"

namespace anet_runtime {
namespace micro {

// List of buckets currently recorded by this class. Each type keeps a list of
// allocated information during model initialization.
// TODO(b/169834511): Add tracking for scratch buffer allocations.
enum class RecordedAllocationType {
  kAnetRuntimeEvalTensorData,
  kPersistentAnetRuntimeTensorData,
  kPersistentAnetRuntimeTensorQuantizationData,
  kPersistentBufferData,
  kAnetRuntimeTensorVariableBufferData,
  kNodeAndRegistrationArray,
  kOpData,
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  kCompressionData,
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  kNumAllocationTypes,  // must be last
};

// Container for holding information about allocation recordings by a given
// type. Each recording contains the number of bytes requested, the actual bytes
// allocated (can defer from requested by alignment), and the number of items
// allocated.
struct RecordedAllocation {
  size_t requested_bytes;
  size_t used_bytes;
  size_t count;
};

// Utility subclass of MicroAllocator that records all allocations
// inside the arena. A summary of allocations can be logged through the
// ErrorReporter by invoking LogAllocations(). This special allocator requires
// an instance of RecordingSingleArenaBufferAllocator to capture allocations in
// the head and tail. Arena allocation recording can be retrieved by type
// through the GetRecordedAllocation() function. This class should only be used
// for auditing memory usage or integration testing.
class RecordingMicroAllocator : public MicroAllocator {
 public:
  static RecordingMicroAllocator* Create(uint8_t* tensor_arena,
                                         size_t arena_size);

  // Returns the fixed amount of memory overhead of RecordingMicroAllocator.
  static size_t GetDefaultTailUsage();

  // Returns the recorded allocations information for a given allocation type.
  RecordedAllocation GetRecordedAllocation(
      RecordedAllocationType allocation_type) const;

  const RecordingSingleArenaBufferAllocator* GetSimpleMemoryAllocator() const;

  // Logs out through the ErrorReporter all allocation recordings by type
  // defined in RecordedAllocationType.
  void PrintAllocations() const;

  void* AllocatePersistentBuffer(size_t bytes) override;

 protected:
  AnetRuntimeStatus AllocateNodeAndRegistrations(
      const Model* model, SubgraphAllocations* subgraph_allocations) override;
  AnetRuntimeStatus AllocateAnetRuntimeEvalTensors(
      const Model* model, SubgraphAllocations* subgraph_allocations) override;
  AnetRuntimeStatus AllocateVariables(
      const SubGraph* subgraph, AnetRuntimeEvalTensor* eval_tensors,
      const int32_t* offline_planner_offsets) override;
  // TODO(b/162311891): Once all kernels have been updated to the new API drop
  // this method. It is only used to record AnetRuntimeTensor persistent allocations.
  AnetRuntimeTensor* AllocatePersistentAnetRuntimeTensorInternal() override;

  // TODO(b/162311891): Once all kernels have been updated to the new API drop
  // this function since all allocations for quantized data will take place in
  // the temp section.
  AnetRuntimeStatus PopulateAnetRuntimeTensorFromFlatbuffer(const Model* model,
                                                  AnetRuntimeTensor* tensor,
                                                  int tensor_index,
                                                  int subgraph_index,
                                                  bool allocate_temp) override;

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  AnetRuntimeStatus AllocateCompressedTensorsList(
      const Model* model, SubgraphAllocations* subgraph_allocations) override;

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

 private:
  RecordingMicroAllocator(RecordingSingleArenaBufferAllocator* memory_allocator,
                          MicroMemoryPlanner* memory_planner);

  void PrintRecordedAllocation(RecordedAllocationType allocation_type,
                               const char* allocation_name,
                               const char* allocation_description) const;

  RecordedAllocation SnapshotAllocationUsage() const;
  void RecordAllocationUsage(const RecordedAllocation& snapshotted_allocation,
                             RecordedAllocation& recorded_allocation);

  const RecordingSingleArenaBufferAllocator* recording_memory_allocator_;

  RecordedAllocation recorded_anet_runtime_eval_tensor_data_ = {};
  RecordedAllocation recorded_persistent_anet_runtime_tensor_data_ = {};
  RecordedAllocation recorded_persistent_anet_runtime_tensor_quantization_data_ = {};
  RecordedAllocation recorded_persistent_buffer_data_ = {};
  RecordedAllocation recorded_anet_runtime_tensor_variable_buffer_data_ = {};
  RecordedAllocation recorded_node_and_registration_array_data_ = {};
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
  RecordedAllocation recorded_compression_data_ = {};
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

  // TODO(b/187993291): Re-enable OpData allocating tracking.
  RecordedAllocation recorded_op_data_ = {};

  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::RecordedAllocation;
using micro::RecordedAllocationType;
using micro::RecordingMicroAllocator;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_RECORDING_MICRO_ALLOCATOR_H_
