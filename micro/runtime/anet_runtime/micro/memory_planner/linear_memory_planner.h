#ifndef ANET_RUNTIME_MICRO_MEMORY_PLANNER_LINEAR_MEMORY_PLANNER_H_
#define ANET_RUNTIME_MICRO_MEMORY_PLANNER_LINEAR_MEMORY_PLANNER_H_

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/memory_planner/micro_memory_planner.h"

namespace anet_runtime {
namespace micro {

// The simplest possible memory planner that just lays out all buffers at
// increasing offsets without trying to reuse memory.
class LinearMemoryPlanner : public MicroMemoryPlanner {
 public:
  LinearMemoryPlanner();
  ~LinearMemoryPlanner() override;

  AnetRuntimeStatus AddBuffer(int size, int first_time_used,
                         int last_time_used) override;

  size_t GetMaximumMemorySize() override;
  int GetBufferCount() override;
  AnetRuntimeStatus GetOffsetForBuffer(int buffer_index, int* offset) override;

  // Returns True because the LinearMemoryPlanner preserves all tensors after
  // invocation.
  bool preserves_all_tensors() const override { return true; }

 private:
  static constexpr int kMaxBufferCount = 1024;
  size_t buffer_offsets_[kMaxBufferCount];
  int current_buffer_count_;
  size_t next_free_offset_;

  ANET_RUNTIME_REMOVE_VIRTUAL_DELETE
};

}  // namespace micro

using micro::LinearMemoryPlanner;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MEMORY_PLANNER_LINEAR_MEMORY_PLANNER_H_
