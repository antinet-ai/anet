#include "anet_runtime/micro/memory_planner/non_persistent_buffer_planner_shim.h"

#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {

NonPersistentMemoryPlannerShim::NonPersistentMemoryPlannerShim(
    const BufferPlan* buffer_plan)
    : buffer_plan_(buffer_plan), buffer_request_count_(0) {}

NonPersistentMemoryPlannerShim::~NonPersistentMemoryPlannerShim() {}

AnetRuntimeStatus NonPersistentMemoryPlannerShim::AddBuffer(int size,
                                                       int first_time_used,
                                                       int last_time_used) {
  buffer_request_count_++;
  if (buffer_request_count_ > buffer_plan_->buffer_count) {
    MicroPrintf(
        "Attempting to add buffer %d, but only %d buffers in given buffer "
        "plan.",
        buffer_request_count_, buffer_plan_->buffer_count);
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

size_t NonPersistentMemoryPlannerShim::GetMaximumMemorySize() {
  // Simply return 0 to let the framework accept this memory plan
  // because the client ensure validity of the memory plan.
  return 0;
}

// How many buffers are in the given memory plan.
int NonPersistentMemoryPlannerShim::GetBufferCount() {
  return buffer_plan_->buffer_count;
}

AnetRuntimeStatus NonPersistentMemoryPlannerShim::GetOffsetForBuffer(
    int buffer_request_index, int* offset) {
  if (buffer_request_index >= buffer_plan_->buffer_count) {
    MicroPrintf(
        "Attempting to get offset for buffer %d, but only %d buffers in given "
        "buffer plan.",
        buffer_request_index, buffer_plan_->buffer_count);
    return kAnetRuntimeError;
  }
  *offset = buffer_plan_->buffer_plan_entries[buffer_request_index].offset;
  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
