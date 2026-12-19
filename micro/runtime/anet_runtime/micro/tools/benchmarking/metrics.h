#ifndef ANET_RUNTIME_MICRO_TOOLS_BENCHMARKING_METRICS_H_
#define ANET_RUNTIME_MICRO_TOOLS_BENCHMARKING_METRICS_H_

#include "anet_runtime/micro/micro_profiler.h"
#include "anet_runtime/micro/recording_micro_allocator.h"

namespace anet_runtime {
namespace micro {

// Defines how formatted data is printed to stdout.
enum class PrettyPrintType {
  // Prints as a CSV file.
  kCsv,
  // Prints as a formatted table.
  kTable,
};

// Logs the allocation events. Prints out two tables, one for the arena
// allocations, and one for each type of ANET_MICRO_RUNTIME allocation type.
// Args:
//   - allocator: The recording micro allocator used during the invocation
//       process.
//   - type: Which print format should be used to output the allocation data to
//       stdout.
void LogAllocatorEvents(const anet_runtime::RecordingMicroAllocator& allocator,
                        PrettyPrintType type);
}  // namespace micro

using micro::LogAllocatorEvents;
using micro::PrettyPrintType;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_TOOLS_BENCHMARKING_METRICS_H_
