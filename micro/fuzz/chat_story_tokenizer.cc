// libFuzzer entry point for the scored-piece tokenizer blob (specs/0122, E32-10): the input is a
// whole blob as a model file would carry it. A blob the parser takes must encode text and decode
// every id it gives without reading outside the blob; the text is a fixed sentence and the
// input's own bytes.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "anet_chat.h"
#include "anet_chat_stok.h"

namespace {

[[noreturn]] void Fail(const char* message) {
  std::fprintf(stderr, "chat story tokenizer fuzz: %s\n", message);
  std::abort();
}

void EncodeAndDecode(const anet_chat_stok& tokenizer, const char* text, size_t size) {
  if (size > ANET_CHAT_STOK_MAX_TEXT) {
    size = ANET_CHAT_STOK_MAX_TEXT;
  }
  std::vector<uint16_t> ids(size + 1);
  const int count = anet_chat_stok_encode(&tokenizer, text, size, ids.data(), static_cast<int>(ids.size()));
  if (count < 0 || static_cast<size_t>(count) > size + 1) {
    Fail("encoding did not fit a capacity of one id a byte and the leading space");
  }
  for (int index = 0; index < count; ++index) {
    uint8_t bytes[ANET_CHAT_STOK_MAX_PIECE];
    if (anet_chat_stok_decode(&tokenizer, ids[index], bytes, sizeof(bytes)) < 0) {
      Fail("an encoded id does not decode");
    }
  }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  // The blob is checked where the loader leaves it: aligned, exactly its own length. macOS's
  // aligned_alloc takes no alignment under 8, so 16 is asked for.
  uint8_t* blob = static_cast<uint8_t*>(std::aligned_alloc(16, (size + 16) / 16 * 16));
  if (blob == nullptr) {
    Fail("no memory for the blob");
  }
  if (size > 0) {
    std::memcpy(blob, data, size);
  }
  anet_chat_stok tokenizer;
  if (anet_chat_stok_init(&tokenizer, blob, size) == 0) {
    static const char kSentence[] = "  Once upon a time, Tom  saw a big red ball. \xC3\xA9\xE2\x98\x95 ";
    EncodeAndDecode(tokenizer, kSentence, sizeof(kSentence) - 1);
    EncodeAndDecode(tokenizer, reinterpret_cast<const char*>(data), size);
  }
  std::free(blob);
  return 0;
}
