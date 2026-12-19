#ifndef ANET_RUNTIME_MICRO_MICRO_ARENA_CONSTANTS_H_
#define ANET_RUNTIME_MICRO_MICRO_ARENA_CONSTANTS_H_

namespace anet_runtime {
namespace micro {

// The default buffer alignment requirement.
// We align tensor buffers to 16-byte boundaries, since this is a common
// requirement for SIMD extensions.
constexpr int MicroArenaBufferAlignment() { return 16; }

}  // namespace micro

using micro::MicroArenaBufferAlignment;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_ARENA_CONSTANTS_H_
