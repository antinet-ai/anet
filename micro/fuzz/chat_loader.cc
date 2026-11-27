// libFuzzer entry point for the chat model file's loader (specs/0113, ES3C-11). The input is a
// model file: its CRC-32 is written into the header first, as a signed file would carry the right
// one, so the shape, offset and tokenizer checks behind it see fuzzed bytes. Whatever loads has
// its tokenizer checked, a piece of text encoded and decoded, and, when its state is small, one
// forward step run.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "anet_chat.h"
#include "anet_chat_tok.h"

namespace {

constexpr size_t kCrcOffset = 68;
constexpr size_t kStateLimitBytes = 8 * 1024 * 1024;
constexpr size_t kComputeLimit = 4 * 1024 * 1024;

uint32_t ReadU32(const uint8_t* bytes) {
  return static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
         (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
}

void WriteU32(uint8_t* bytes, uint32_t value) {
  for (int index = 0; index < 4; ++index) {
    bytes[index] = static_cast<uint8_t>(value >> (8 * index));
  }
}

// One forward step costs about the weights' size; a fuzzed header can name enormous shapes that
// pass every check, which would only make the fuzzer slow.
size_t ForwardCost(const anet_chat_model& model) {
  const anet_chat_header& header = model.h;
  return static_cast<size_t>(header.n_layers) * static_cast<size_t>(header.dim) *
             (static_cast<size_t>(header.hidden) * 3 +
              static_cast<size_t>(header.n_heads) * static_cast<size_t>(header.head_dim) * 4) +
         static_cast<size_t>(header.vocab) * static_cast<size_t>(header.dim);
}

void Exercise(const anet_chat_model& model) {
  if (model.tok_blob != nullptr) {
    anet_chat_tok tokenizer;
    if (anet_chat_tok_init(&tokenizer, model.tok_blob, model.tok_len) == 0) {
      static const char kText[] = "Hello, pump 7 at 42 bar!";
      uint16_t ids[sizeof(kText)];
      const int count =
          anet_chat_tok_encode(&tokenizer, kText, sizeof(kText) - 1, ids, sizeof(kText));
      for (int index = 0; index < count; ++index) {
        uint8_t bytes[256];
        if (anet_chat_tok_decode(&tokenizer, ids[index], bytes, sizeof(bytes)) < 0) {
          std::abort();
        }
      }
    }
  }
  if (anet_chat_state_bytes(&model, 2) > kStateLimitBytes || ForwardCost(model) > kComputeLimit) {
    return;
  }
  anet_chat_state state;
  if (anet_chat_state_alloc(&state, &model, 2) != 0) {
    return;
  }
  const int forwarded = anet_chat_forward(&model, &state, 0, 0);
  (void)forwarded;
  anet_chat_state_free(&state);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  // The loader needs the image 64-byte aligned, as the board's flash mapping is.
  uint8_t* image = static_cast<uint8_t*>(std::aligned_alloc(64, (size + 64) / 64 * 64));
  std::memcpy(image, data, size);
  if (size >= kCrcOffset + 4) {
    const uint64_t payload_end =
        static_cast<uint64_t>(ReadU32(image + 60)) + static_cast<uint64_t>(ReadU32(image + 64));
    if (payload_end <= size) {
      WriteU32(image + kCrcOffset, 0);
      WriteU32(image + kCrcOffset,
               anet_chat_crc32(0, image, static_cast<size_t>(payload_end)));
    }
  }
  anet_chat_model model;
  if (anet_chat_model_init(&model, image, size) == 0) {
    Exercise(model);
  }
  // The tokenizer's own checks on raw bytes, which a model file frames but does not validate.
  // aligned_alloc refuses alignments below a pointer's size on macOS; 16 also meets the blob's 4.
  uint8_t* blob = static_cast<uint8_t*>(std::aligned_alloc(16, (size + 16) / 16 * 16));
  std::memcpy(blob, data, size);
  anet_chat_tok tokenizer;
  const int loaded = anet_chat_tok_init(&tokenizer, blob, size);
  (void)loaded;
  std::free(blob);
  std::free(image);
  return 0;
}
