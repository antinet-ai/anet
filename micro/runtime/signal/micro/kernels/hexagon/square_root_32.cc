#include "signal/src/square_root.h"

extern "C" uint16_t SignalHexagonSqrt32(uint32_t num);

namespace anet_runtime {
namespace anet_micro_runtime_signal {

// SignalHexagonSqrt32() is defined in assembly. This C wrapper is only
// necessary to force ANET_MICRO_RUNTIME's source specialization to pick up the optimized
// Hexagon implementation instead of the portable one.
uint16_t Sqrt32(uint32_t num) { return SignalHexagonSqrt32(num); }

}  // namespace anet_micro_runtime_signal
}  // namespace anet_runtime
