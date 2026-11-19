#include "run_input.h"

#include <cstring>

#include "sha256.h"

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ANET_MICRO_REPLAY_HAS_ADDRESS_SANITIZER 1
#include <sanitizer/asan_interface.h>
#endif
#endif

namespace anet_micro_replay {
namespace {

constexpr size_t kArenaBytes = 512 * 1024;
// An input tensor lives in the arena, so one that loaded always fits here and is always written.
constexpr size_t kLargestInputBytes = kArenaBytes;
constexpr size_t kLargestOutputBytes = 64 * 1024;
constexpr size_t kGuardBytes = 64;

// Every input starts from these same contents, so a result never depends on what an earlier
// input left behind and always reproduces alone (specs/0070, HRD-10).
constexpr uint8_t kResetPattern = 0xA5;
constexpr uint8_t kGuardPattern = 0x5C;

// The device has no memory protection inside its RAM, so writes just past a buffer are caught by
// checking bytes placed there on purpose.
template <size_t Size>
struct alignas(16) GuardedBuffer {
  uint8_t before[kGuardBytes];
  alignas(16) uint8_t bytes[Size];
  uint8_t after[kGuardBytes];

  void SetGuards() {
    std::memset(before, kGuardPattern, sizeof(before));
    std::memset(after, kGuardPattern, sizeof(after));
  }
  bool GuardsAreIntact() const {
    for (size_t index = 0; index < kGuardBytes; ++index) {
      if (before[index] != kGuardPattern || after[index] != kGuardPattern) {
        return false;
      }
    }
    return true;
  }
};

GuardedBuffer<kArenaBytes> arena;
GuardedBuffer<kLargestModelBytes> model_bytes;
GuardedBuffer<kLargestInputBytes> input_bytes;
GuardedBuffer<kLargestOutputBytes> output_bytes;
size_t previous_model_size = kLargestModelBytes;

void ResetSharedBuffers(size_t model_size, uint8_t arena_fill) {
  std::memset(arena.bytes, arena_fill, sizeof(arena.bytes));
  std::memset(input_bytes.bytes, kResetPattern, sizeof(input_bytes.bytes));
  std::memset(output_bytes.bytes, kResetPattern, sizeof(output_bytes.bytes));
  if (previous_model_size > model_size) {
    std::memset(model_bytes.bytes + model_size, kResetPattern, previous_model_size - model_size);
  }
  previous_model_size = model_size;
  arena.SetGuards();
  model_bytes.SetGuards();
  input_bytes.SetGuards();
  output_bytes.SetGuards();
}

void PoisonModelBytes(size_t start, size_t end) {
#if defined(ANET_MICRO_REPLAY_HAS_ADDRESS_SANITIZER)
  ASAN_POISON_MEMORY_REGION(model_bytes.bytes + start, end - start);
#else
  (void)start;
  (void)end;
#endif
}

void UnpoisonModelBytes() {
#if defined(ANET_MICRO_REPLAY_HAS_ADDRESS_SANITIZER)
  ASAN_UNPOISON_MEMORY_REGION(model_bytes.bytes, sizeof(model_bytes.bytes));
#endif
}

bool GuardsAreIntact() {
  return arena.GuardsAreIntact() && model_bytes.GuardsAreIntact() &&
         input_bytes.GuardsAreIntact() && output_bytes.GuardsAreIntact();
}

// Which bit pattern an operation gives a NaN is not the same on every processor (x86 sets the
// sign bit, Arm does not), so every float NaN is digested as one pattern; any other difference
// in a value still changes the digest (specs/0076, FUP-12).
void CanonicalizeNotANumbers(uint8_t* bytes, size_t size) {
  constexpr uint32_t kExponentMask = 0x7F800000u;
  constexpr uint32_t kFractionMask = 0x007FFFFFu;
  constexpr uint32_t kCanonicalNotANumber = 0x7FC00000u;
  for (size_t offset = 0; offset + sizeof(uint32_t) <= size; offset += sizeof(uint32_t)) {
    uint32_t bits;
    std::memcpy(&bits, bytes + offset, sizeof(bits));
    if ((bits & kExponentMask) == kExponentMask && (bits & kFractionMask) != 0) {
      std::memcpy(bytes + offset, &kCanonicalNotANumber, sizeof(kCanonicalNotANumber));
    }
  }
}

// Folds one output into the running digest: SHA-256(previous digest, read status, output digest).
void FoldOutput(uint8_t running[kDigestBytes], anet_micro_status read_status,
                const uint8_t* bytes, size_t size) {
  uint8_t chained[kDigestBytes + 1 + kDigestBytes] = {};
  std::memcpy(chained, running, kDigestBytes);
  chained[kDigestBytes] = static_cast<uint8_t>(read_status);
  if (read_status == ANET_MICRO_OK) {
    anet_micro::Sha256(bytes, size, chained + kDigestBytes + 1);
  }
  anet_micro::Sha256(chained, sizeof(chained), running);
}

bool DigestOutputs(const anet_micro_model* model, InputResult& result) {
  if (anet_micro_output_count(model, &result.output_count) != ANET_MICRO_OK) {
    return false;
  }
  std::memset(result.outputs_digest, 0, kDigestBytes);
  for (size_t index = 0; index < result.output_count; ++index) {
    anet_micro_tensor_info info;
    if (anet_micro_output_info(model, index, &info) != ANET_MICRO_OK) {
      return false;
    }
    if (info.byte_size > kLargestOutputBytes) {
      FoldOutput(result.outputs_digest, ANET_MICRO_ERROR_ARGUMENT, nullptr, 0);
      continue;
    }
    const anet_micro_status read =
        anet_micro_read_output(model, index, info.type, output_bytes.bytes, info.byte_size);
    if (read != ANET_MICRO_OK && read != ANET_MICRO_ERROR_TENSOR_MISMATCH) {
      return false;
    }
    if (read == ANET_MICRO_OK && info.type == ANET_MICRO_TYPE_FLOAT32) {
      CanonicalizeNotANumbers(output_bytes.bytes, info.byte_size);
    }
    FoldOutput(result.outputs_digest, read, output_bytes.bytes, info.byte_size);
  }
  return true;
}

}  // namespace

bool IsAnInput(size_t size) { return size > 0 && size <= kLargestModelBytes; }

uint8_t* ModelBuffer() {
  UnpoisonModelBytes();
  return model_bytes.bytes;
}

InputResult RunModel(const ModelRun& run) {
  InputResult result = {};
  UnpoisonModelBytes();
  ResetSharedBuffers(run.model_size, run.arena_fill);
  // The runtime reads the model in place, so it is copied to an aligned buffer first, exactly as
  // firmware keeps a model in aligned flash.
  if (run.model != model_bytes.bytes) {
    std::memcpy(model_bytes.bytes, run.model, run.model_size);
  }
  PoisonModelBytes(run.model_size, kLargestModelBytes);
  anet_micro_model* model = nullptr;
  result.load_status =
      anet_micro_load(model_bytes.bytes, run.model_size, arena.bytes, kArenaBytes, &model, nullptr);
  if (result.load_status != ANET_MICRO_OK) {
    result.guard_written = !GuardsAreIntact();
    return result;
  }
  // Only now: a successful load ends by hashing every byte of the model, red zones included.
  for (size_t zone = 0; zone < run.red_zone_count; ++zone) {
    PoisonModelBytes(run.red_zones[zone].start, run.red_zones[zone].end);
  }
  size_t input_count = 0;
  if (anet_micro_input_count(model, &input_count) != ANET_MICRO_OK) {
    result.unexpected_status = true;
  }
  for (size_t index = 0; index < input_count; ++index) {
    anet_micro_tensor_info info;
    if (anet_micro_input_info(model, index, &info) != ANET_MICRO_OK ||
        info.byte_size > kLargestInputBytes) {
      continue;
    }
    if (run.input_source_size > 0) {
      for (size_t byte = 0; byte < info.byte_size; ++byte) {
        input_bytes.bytes[byte] = run.input_source[byte % run.input_source_size];
      }
    }
    // A type the API cannot name is refused here, which is part of the behaviour under test.
    const anet_micro_status written =
        anet_micro_write_input(model, index, info.type, input_bytes.bytes, info.byte_size);
    if (written != ANET_MICRO_OK && written != ANET_MICRO_ERROR_TENSOR_MISMATCH) {
      result.unexpected_status = true;
    }
  }
  anet_micro_digest model_digest;
  result.invoked = true;
  result.invoke_status = anet_micro_invoke(model, &model_digest);
  if (result.invoke_status != ANET_MICRO_OK && result.invoke_status != ANET_MICRO_ERROR_INVOKE_FAILED) {
    result.unexpected_status = true;
  }
  if (run.digest_outputs && result.invoke_status == ANET_MICRO_OK &&
      !DigestOutputs(model, result)) {
    result.unexpected_status = true;
  }
  if (anet_micro_unload(model) != ANET_MICRO_OK) {
    result.unexpected_status = true;
  }
  result.guard_written = !GuardsAreIntact();
  return result;
}

InputResult RunInput(const uint8_t* data, size_t size, bool digest_outputs, uint8_t arena_fill) {
  return RunModel({data, size, data, size, nullptr, 0, digest_outputs, arena_fill});
}

}  // namespace anet_micro_replay
