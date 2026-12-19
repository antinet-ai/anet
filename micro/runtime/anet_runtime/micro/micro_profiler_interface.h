#ifndef ANET_RUNTIME_MICRO_MICRO_PROFILER_INTERFACE_H_
#define ANET_RUNTIME_MICRO_MICRO_PROFILER_INTERFACE_H_

#include <cstdint>

namespace anet_runtime {
namespace micro {

// Interface class that the ANET_MICRO_RUNTIME framework relies on for profiling.
class MicroProfilerInterface {
 public:
  virtual ~MicroProfilerInterface() {}

  // Marks the start of a new event and returns an event handle that can be used
  // to mark the end of the event via EndEvent.
  virtual uint32_t BeginEvent(const char* tag) = 0;

  // Marks the end of an event associated with event_handle.
  virtual void EndEvent(uint32_t event_handle) = 0;
};

}  // namespace micro

using micro::MicroProfilerInterface;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_PROFILER_INTERFACE_H_
