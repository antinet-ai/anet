// libFuzzer entry point: arbitrary bytes are loaded as a model and, when they load, every input
// is filled from the remaining bytes and the model is run (specs/0069, MIC-17). The steps are
// shared with the replay program, which runs the same inputs on the device (specs/0076, FUP-11).
#include <cstddef>
#include <cstdint>

#include "run_input.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (!anet_micro_replay::IsAnInput(size)) {
    return -1;
  }
  const anet_micro_replay::InputResult result =
      anet_micro_replay::RunInput(data, size, /*digest_outputs=*/false,
                                  anet_micro_replay::kArenaFill);
  if (result.unexpected_status || result.guard_written) {
    __builtin_trap();
  }
  return 0;
}
