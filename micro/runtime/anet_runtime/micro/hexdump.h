#ifndef ANET_RUNTIME_MICRO_HEXDUMP_H_
#define ANET_RUNTIME_MICRO_HEXDUMP_H_

#include <cstddef>
#include <cstdint>

#include "anet_runtime/micro/span.h"

namespace anet_runtime {
namespace micro {

// Displays the contents of a memory region, formatted in hexadecimal and ASCII
// in a style matching Python's hexdump module, using DebugLog().
void hexdump(Span<const uint8_t> region);

// Writes the contents of a memory region, formatted in hexadecimal and ASCII
// in a style matching Python's hexdump module, to a buffer. Returns the portion
// of the buffer written.
Span<char> hexdump(Span<const uint8_t> region, Span<char> buffer);

}  // namespace micro

using micro::hexdump;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_HEXDUMP_H_
