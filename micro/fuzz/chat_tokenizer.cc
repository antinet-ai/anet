// libFuzzer entry point for Antinet Codon's tokenizer on user text (specs/0113, ES3C-11): the
// input is a message as a host would send it. Encoding must fit the capacity its contract names,
// every id must decode, and when the vocabulary holds every byte the decoded bytes must be the
// message again. The tokenizer is read from the model file named by ANET_CHAT_FUZZ_MODEL.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include "anet_chat.h"
#include "anet_chat_tok.h"

namespace {

anet_chat_tok tokenizer;
bool every_byte_has_a_token = false;
uint8_t* image = nullptr;

[[noreturn]] void Fail(const char* message) {
  std::fprintf(stderr, "chat tokenizer fuzz: %s\n", message);
  std::abort();
}

}  // namespace

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  const char* path = std::getenv("ANET_CHAT_FUZZ_MODEL");
  if (path == nullptr) {
    Fail("ANET_CHAT_FUZZ_MODEL must name the chat model file");
  }
  std::ifstream file(path, std::ios::binary);
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                                   std::istreambuf_iterator<char>());
  if (bytes.empty()) {
    Fail("the chat model file cannot be read");
  }
  image = static_cast<uint8_t*>(std::aligned_alloc(64, (bytes.size() + 64) / 64 * 64));
  std::memcpy(image, bytes.data(), bytes.size());
  static anet_chat_model model;
  if (anet_chat_model_init(&model, image, bytes.size()) != 0 || model.tok_blob == nullptr ||
      anet_chat_tok_init(&tokenizer, model.tok_blob, model.tok_len) != 0) {
    Fail("the chat model or its tokenizer does not load");
  }
  every_byte_has_a_token = true;
  for (int byte = 0; byte < 256; ++byte) {
    every_byte_has_a_token = every_byte_has_a_token && tokenizer.byte_ids[byte] != 0xFFFF;
  }
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  std::vector<uint16_t> ids(size + 1);
  const int count = anet_chat_tok_encode(&tokenizer, reinterpret_cast<const char*>(data), size,
                                         ids.data(), static_cast<int>(ids.size()));
  if (count < 0 || static_cast<size_t>(count) > size) {
    Fail("encoding did not fit a capacity of one id a byte");
  }
  std::vector<uint8_t> decoded;
  for (int index = 0; index < count; ++index) {
    uint8_t bytes[256];
    const int length = anet_chat_tok_decode(&tokenizer, ids[index], bytes, sizeof(bytes));
    if (length < 0) {
      Fail("an encoded id does not decode");
    }
    decoded.insert(decoded.end(), bytes, bytes + length);
  }
  if (every_byte_has_a_token &&
      (decoded.size() != size || (size > 0 && std::memcmp(decoded.data(), data, size) != 0))) {
    Fail("the decoded ids are not the message");
  }
  return 0;
}
