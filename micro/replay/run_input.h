#ifndef ANET_MICRO_REPLAY_RUN_INPUT_H
#define ANET_MICRO_REPLAY_RUN_INPUT_H

#include <cstddef>
#include <cstdint>

#include "anet_micro.h"

// What the fuzz target and the replay program do with one input, so that an input found on the
// host runs the same way on the device (specs/0070 HRD-10, specs/0076 FUP-11).
namespace anet_micro_replay {

constexpr size_t kLargestModelBytes = 1024 * 1024;
constexpr size_t kDigestBytes = 32;

struct InputResult {
  anet_micro_status load_status;
  bool invoked;
  anet_micro_status invoke_status;
  size_t output_count;
  // A chained SHA-256 over every output's read status and bytes, filled only when the outputs
  // were asked for and the model ran.
  uint8_t outputs_digest[kDigestBytes];
  // The library answered with a status its interface never gives for these calls.
  bool unexpected_status;
  // Bytes just outside the arena, the model copy or an input or output buffer were written.
  bool guard_written;
};

// Accepts 1 to kLargestModelBytes bytes; anything else is not an input.
bool IsAnInput(size_t size);

// Starts from the same buffer contents as every other input, loads the bytes as a model, fills
// every input tensor from the bytes, runs the model, optionally digests its outputs, unloads it,
// and checks the guard bytes around every buffer.
InputResult RunInput(const uint8_t* data, size_t size, bool digest_outputs);

}  // namespace anet_micro_replay

#endif
