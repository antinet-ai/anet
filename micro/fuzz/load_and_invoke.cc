// libFuzzer entry point: arbitrary bytes are loaded as a model and, when they load, every input
// is filled from the remaining bytes and the model is run (specs/0069, MIC-17).
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "anet_micro.h"

namespace {

constexpr size_t kArenaBytes = 512 * 1024;
constexpr size_t kLargestModelBytes = 1024 * 1024;
constexpr size_t kLargestInputBytes = 64 * 1024;

// Every input starts from these same contents, so a finding never depends on what an earlier
// input left behind and always reproduces alone (specs/0070, HRD-10).
constexpr uint8_t kResetPattern = 0xA5;

alignas(16) uint8_t arena[kArenaBytes];
alignas(16) uint8_t model_bytes[kLargestModelBytes];
uint8_t input_bytes[kLargestInputBytes];
size_t previous_model_size = kLargestModelBytes;

void ResetSharedBuffers(size_t model_size) {
  std::memset(arena, kResetPattern, sizeof(arena));
  std::memset(input_bytes, kResetPattern, sizeof(input_bytes));
  if (previous_model_size > model_size) {
    std::memset(model_bytes + model_size, kResetPattern, previous_model_size - model_size);
  }
  previous_model_size = model_size;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size == 0 || size > kLargestModelBytes) {
    return -1;
  }
  ResetSharedBuffers(size);
  // The runtime reads the model in place, so it is copied to an aligned buffer first, exactly
  // as firmware keeps a model in aligned flash.
  std::memcpy(model_bytes, data, size);
  anet_micro_model* model = nullptr;
  if (anet_micro_load(model_bytes, size, arena, kArenaBytes, &model, nullptr) != ANET_MICRO_OK) {
    return 0;
  }
  size_t input_count = 0;
  if (anet_micro_input_count(model, &input_count) != ANET_MICRO_OK) {
    __builtin_trap();
  }
  for (size_t index = 0; index < input_count; ++index) {
    anet_micro_tensor_info info;
    if (anet_micro_input_info(model, index, &info) != ANET_MICRO_OK ||
        info.byte_size > kLargestInputBytes) {
      continue;
    }
    for (size_t byte = 0; byte < info.byte_size; ++byte) {
      input_bytes[byte] = data[byte % size];
    }
    // A type the API cannot name is refused here, which is the behaviour under test.
    const anet_micro_status written =
        anet_micro_write_input(model, index, info.type, input_bytes, info.byte_size);
    if (written != ANET_MICRO_OK && written != ANET_MICRO_ERROR_TENSOR_MISMATCH) {
      __builtin_trap();
    }
  }
  anet_micro_digest digest;
  const anet_micro_status invoked = anet_micro_invoke(model, &digest);
  if (invoked != ANET_MICRO_OK && invoked != ANET_MICRO_ERROR_INVOKE_FAILED) {
    __builtin_trap();
  }
  if (anet_micro_unload(model) != ANET_MICRO_OK) {
    __builtin_trap();
  }
  return 0;
}
