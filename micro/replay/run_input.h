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

// What the arena holds before every load. A model's statuses and outputs must not depend on it,
// so the replay runs every input once with each fill and compares them (specs/0076, FUP-19).
constexpr uint8_t kArenaFill = 0xA5;
constexpr uint8_t kOtherArenaFill = 0x3C;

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

// A byte range of the model that nothing may read once it has loaded; the fuzz targets that build
// models leave one after each constant (specs/0076, FUP-2).
struct ModelRedZone {
  size_t start;
  size_t end;
};

struct ModelRun {
  const uint8_t* model;
  size_t model_size;
  // Every input tensor is filled from these bytes, repeated as needed; with none, the inputs keep
  // the reset pattern.
  const uint8_t* input_source;
  size_t input_source_size;
  const ModelRedZone* red_zones;
  size_t red_zone_count;
  bool digest_outputs;
  uint8_t arena_fill;
};

// Accepts 1 to kLargestModelBytes bytes; anything else is not an input.
bool IsAnInput(size_t size);

// The aligned buffer of kLargestModelBytes that RunModel loads every model from. The replay
// program reads each file straight into it, so the device holds one copy of a model, not two.
uint8_t* ModelBuffer();

// Starts from the same buffer contents as every other run, loads the model from an aligned copy,
// fills every input tensor, runs the model, optionally digests its outputs, unloads it, and
// checks the guard bytes around every buffer. Under AddressSanitizer, the copy's unused tail and,
// after the load, the red zones are poisoned. The model size must be an input's (IsAnInput).
InputResult RunModel(const ModelRun& run);

// Runs fuzz bytes as both the model and the source of its inputs.
InputResult RunInput(const uint8_t* data, size_t size, bool digest_outputs, uint8_t arena_fill);

}  // namespace anet_micro_replay

#endif
