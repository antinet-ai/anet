#ifndef ANET_RUNTIME_MICRO_MICRO_TIME_H_
#define ANET_RUNTIME_MICRO_MICRO_TIME_H_

#include <cstdint>

namespace anet_runtime {
namespace micro {

// These functions should be implemented by each target platform, and provide an
// accurate tick count along with how many ticks there are per second.
uint32_t ticks_per_second();

// Return time in ticks.  The meaning of a tick varies per platform.
uint32_t GetCurrentTimeTicks();

inline uint32_t TicksToMs(int32_t ticks) {
  uint32_t _ticks_per_second = ticks_per_second();
  _ticks_per_second =
      _ticks_per_second > 0 ? _ticks_per_second : 1;  // zero divide prevention
  return static_cast<uint32_t>(1000.0f * static_cast<float>(ticks) /
                               static_cast<float>(_ticks_per_second));
}

}  // namespace micro

using micro::GetCurrentTimeTicks;
using micro::ticks_per_second;
using micro::TicksToMs;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_TIME_H_
