#include "anet_runtime/micro/recording_micro_allocator.h"

#include "anet_runtime/micro/arena_allocator/recording_single_arena_buffer_allocator.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/memory_planner/greedy_memory_planner.h"
#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {

size_t RecordingMicroAllocator::GetDefaultTailUsage() {
  // RecordingMicroAllocator inherits from MicroAllocator and its tail usage is
  // similar with MicroAllocator with SingleArenaBufferAllocator and
  // MicroAllocator being replaced.
  return MicroAllocator::GetDefaultTailUsage(
             /*is_memory_planner_given=*/false) +
         AlignSizeUp<RecordingSingleArenaBufferAllocator>() -
         AlignSizeUp<SingleArenaBufferAllocator>() +
         AlignSizeUp<RecordingMicroAllocator>() - AlignSizeUp<MicroAllocator>();
}

RecordingMicroAllocator::RecordingMicroAllocator(
    RecordingSingleArenaBufferAllocator* recording_memory_allocator,
    MicroMemoryPlanner* memory_planner)
    : MicroAllocator(recording_memory_allocator, memory_planner),
      recording_memory_allocator_(recording_memory_allocator) {}

RecordingMicroAllocator* RecordingMicroAllocator::Create(uint8_t* tensor_arena,
                                                         size_t arena_size) {
  RecordingSingleArenaBufferAllocator* simple_memory_allocator =
      RecordingSingleArenaBufferAllocator::Create(tensor_arena, arena_size);
  ANET_RUNTIME_DCHECK(simple_memory_allocator != nullptr);

  uint8_t* memory_planner_buffer =
      simple_memory_allocator->AllocatePersistentBuffer(
          sizeof(GreedyMemoryPlanner), alignof(GreedyMemoryPlanner));
  GreedyMemoryPlanner* memory_planner =
      new (memory_planner_buffer) GreedyMemoryPlanner();

  uint8_t* allocator_buffer = simple_memory_allocator->AllocatePersistentBuffer(
      sizeof(RecordingMicroAllocator), alignof(RecordingMicroAllocator));
  RecordingMicroAllocator* allocator = new (allocator_buffer)
      RecordingMicroAllocator(simple_memory_allocator, memory_planner);
  return allocator;
}

RecordedAllocation RecordingMicroAllocator::GetRecordedAllocation(
    RecordedAllocationType allocation_type) const {
  switch (allocation_type) {
    case RecordedAllocationType::kAnetRuntimeEvalTensorData:
      return recorded_anet_runtime_eval_tensor_data_;
    case RecordedAllocationType::kPersistentAnetRuntimeTensorData:
      return recorded_persistent_anet_runtime_tensor_data_;
    case RecordedAllocationType::kPersistentAnetRuntimeTensorQuantizationData:
      return recorded_persistent_anet_runtime_tensor_quantization_data_;
    case RecordedAllocationType::kPersistentBufferData:
      return recorded_persistent_buffer_data_;
    case RecordedAllocationType::kAnetRuntimeTensorVariableBufferData:
      return recorded_anet_runtime_tensor_variable_buffer_data_;
    case RecordedAllocationType::kNodeAndRegistrationArray:
      return recorded_node_and_registration_array_data_;
    case RecordedAllocationType::kOpData:
      return recorded_op_data_;
#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION
    case RecordedAllocationType::kCompressionData:
      return recorded_compression_data_;
#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
    default:
      break;
  }
  MicroPrintf("Invalid allocation type supplied: %d", allocation_type);
  return RecordedAllocation();
}

const RecordingSingleArenaBufferAllocator*
RecordingMicroAllocator::GetSimpleMemoryAllocator() const {
  return recording_memory_allocator_;
}

void RecordingMicroAllocator::PrintAllocations() const {
  MicroPrintf("[RecordingMicroAllocator] Arena allocation total %d bytes",
              recording_memory_allocator_->GetUsedBytes());
  MicroPrintf("[RecordingMicroAllocator] Arena allocation head %d bytes",
              recording_memory_allocator_->GetNonPersistentUsedBytes());
  MicroPrintf("[RecordingMicroAllocator] Arena allocation tail %d bytes",
              recording_memory_allocator_->GetPersistentUsedBytes());
  PrintRecordedAllocation(RecordedAllocationType::kAnetRuntimeEvalTensorData,
                          "AnetRuntimeEvalTensor data", "allocations");
  PrintRecordedAllocation(RecordedAllocationType::kPersistentAnetRuntimeTensorData,
                          "Persistent AnetRuntimeTensor data", "tensors");
  PrintRecordedAllocation(
      RecordedAllocationType::kPersistentAnetRuntimeTensorQuantizationData,
      "Persistent AnetRuntimeTensor quantization data", "allocations");
  PrintRecordedAllocation(RecordedAllocationType::kPersistentBufferData,
                          "Persistent buffer data", "allocations");
  PrintRecordedAllocation(
      RecordedAllocationType::kAnetRuntimeTensorVariableBufferData,
      "AnetRuntimeTensor variable buffer data", "allocations");
  PrintRecordedAllocation(RecordedAllocationType::kNodeAndRegistrationArray,
                          "NodeAndRegistration struct",
                          "NodeAndRegistration structs");
  PrintRecordedAllocation(RecordedAllocationType::kOpData,
                          "Operator runtime data", "OpData structs");

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

  PrintRecordedAllocation(RecordedAllocationType::kCompressionData,
                          "Persistent compression data", "allocations");

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION
}

void* RecordingMicroAllocator::AllocatePersistentBuffer(size_t bytes) {
  RecordedAllocation allocations = SnapshotAllocationUsage();
  void* buffer = MicroAllocator::AllocatePersistentBuffer(bytes);
  RecordAllocationUsage(allocations, recorded_persistent_buffer_data_);

  return buffer;
}

void RecordingMicroAllocator::PrintRecordedAllocation(
    RecordedAllocationType allocation_type, const char* allocation_name,
    const char* allocation_description) const {
#ifndef ANET_RUNTIME_STRIP_ERROR_STRINGS
  RecordedAllocation allocation = GetRecordedAllocation(allocation_type);
  if (allocation.used_bytes > 0 || allocation.requested_bytes > 0) {
    MicroPrintf(
        "[RecordingMicroAllocator] '%s' used %d bytes with alignment overhead "
        "(requested %d bytes for %d %s)",
        allocation_name, allocation.used_bytes, allocation.requested_bytes,
        allocation.count, allocation_description);
  }
#endif
}

AnetRuntimeStatus RecordingMicroAllocator::AllocateNodeAndRegistrations(
    const Model* model, SubgraphAllocations* subgraph_allocations) {
  RecordedAllocation allocations = SnapshotAllocationUsage();

  AnetRuntimeStatus status =
      MicroAllocator::AllocateNodeAndRegistrations(model, subgraph_allocations);

  RecordAllocationUsage(allocations,
                        recorded_node_and_registration_array_data_);

  for (size_t subgraph_idx = 0; subgraph_idx < model->subgraphs()->size();
       subgraph_idx++) {
    // The allocation count in SingleArenaBufferAllocator will only be 1. To
    // provide better logging, decrement by 1 and add in the actual number of
    // operators used in the graph: The allocation for this recording will
    // always be 1. This is because the parent class mallocs one large
    // allocation for the number of nodes in the graph (e.g.
    // sizeof(NodeAndRegistration) * num_nodes). To prevent extra overhead and
    // potential for fragmentation, manually adjust the accounting by
    // decrementing by 1 and adding the actual number of nodes used in the
    // graph:
    if (model->subgraphs()->Get(subgraph_idx)->operators()) {
      recorded_node_and_registration_array_data_.count +=
          model->subgraphs()->Get(subgraph_idx)->operators()->size() - 1;
    } else {
      recorded_node_and_registration_array_data_.count -= 1;
    }
  }
  return status;
}

AnetRuntimeStatus RecordingMicroAllocator::AllocateAnetRuntimeEvalTensors(
    const Model* model, SubgraphAllocations* subgraph_allocations) {
  RecordedAllocation allocations = SnapshotAllocationUsage();

  AnetRuntimeStatus status =
      MicroAllocator::AllocateAnetRuntimeEvalTensors(model, subgraph_allocations);

  RecordAllocationUsage(allocations, recorded_anet_runtime_eval_tensor_data_);

  for (size_t subgraph_idx = 0; subgraph_idx < model->subgraphs()->size();
       subgraph_idx++) {
    // The allocation for this recording will always be 1. This is because the
    // parent class mallocs one large allocation for the number of tensors in
    // the graph (e.g. sizeof(AnetRuntimeEvalTensor) * num_tensors). To prevent extra
    // overhead and potential for fragmentation, manually adjust the accounting
    // by decrementing by 1 and adding the actual number of tensors used in the
    // graph:
    recorded_anet_runtime_eval_tensor_data_.count +=
        model->subgraphs()->Get(subgraph_idx)->tensors()->size() - 1;
  }
  return status;
}

AnetRuntimeStatus RecordingMicroAllocator::AllocateVariables(
    const SubGraph* subgraph, AnetRuntimeEvalTensor* eval_tensors,
    const int32_t* offline_planner_offsets) {
  RecordedAllocation allocations = SnapshotAllocationUsage();

  AnetRuntimeStatus status = MicroAllocator::AllocateVariables(
      subgraph, eval_tensors, offline_planner_offsets);

  RecordAllocationUsage(allocations,
                        recorded_anet_runtime_tensor_variable_buffer_data_);
  return status;
}

AnetRuntimeTensor*
RecordingMicroAllocator::AllocatePersistentAnetRuntimeTensorInternal() {
  RecordedAllocation allocations = SnapshotAllocationUsage();

  AnetRuntimeTensor* result =
      MicroAllocator::AllocatePersistentAnetRuntimeTensorInternal();

  RecordAllocationUsage(allocations, recorded_persistent_anet_runtime_tensor_data_);
  return result;
}

AnetRuntimeStatus RecordingMicroAllocator::PopulateAnetRuntimeTensorFromFlatbuffer(
    const Model* model, AnetRuntimeTensor* tensor, int tensor_index,
    int subgraph_index, bool allocate_temp) {
  RecordedAllocation allocations = SnapshotAllocationUsage();

  AnetRuntimeStatus status = MicroAllocator::PopulateAnetRuntimeTensorFromFlatbuffer(
      model, tensor, tensor_index, subgraph_index, allocate_temp);

  RecordAllocationUsage(allocations,
                        recorded_persistent_anet_runtime_tensor_quantization_data_);
  return status;
}

#ifdef USE_ANET_MICRO_RUNTIME_COMPRESSION

AnetRuntimeStatus RecordingMicroAllocator::AllocateCompressedTensorsList(
    const Model* model, SubgraphAllocations* subgraph_allocations) {
  RecordedAllocation allocations = SnapshotAllocationUsage();

  AnetRuntimeStatus status = MicroAllocator::AllocateCompressedTensorsList(
      model, subgraph_allocations);

  RecordAllocationUsage(allocations, recorded_compression_data_);
  return status;
}

#endif  // USE_ANET_MICRO_RUNTIME_COMPRESSION

RecordedAllocation RecordingMicroAllocator::SnapshotAllocationUsage() const {
  return {/*requested_bytes=*/recording_memory_allocator_->GetRequestedBytes(),
          /*used_bytes=*/recording_memory_allocator_->GetUsedBytes(),
          /*count=*/recording_memory_allocator_->GetAllocatedCount()};
}

void RecordingMicroAllocator::RecordAllocationUsage(
    const RecordedAllocation& snapshotted_allocation,
    RecordedAllocation& recorded_allocation) {
  recorded_allocation.requested_bytes +=
      recording_memory_allocator_->GetRequestedBytes() -
      snapshotted_allocation.requested_bytes;
  recorded_allocation.used_bytes +=
      recording_memory_allocator_->GetUsedBytes() -
      snapshotted_allocation.used_bytes;
  recorded_allocation.count +=
      recording_memory_allocator_->GetAllocatedCount() -
      snapshotted_allocation.count;
}

}  // namespace micro
}  // namespace anet_runtime
