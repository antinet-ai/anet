// libFuzzer entry point for the chat firmware's side of the link (specs/0113, ES3C-11): the input
// is raw bytes as they would arrive on the port, fed to the service in pieces whose sizes come from
// the input. The first byte picks the board: with its low bit set, the board starts with Antinet
// Codon stored and signed by the test key, so chat requests reach the runtime; otherwise it starts
// empty. Replies are capped at four tokens to keep each run short. The model file is named by
// ANET_CHAT_FUZZ_MODEL.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "chat_link.h"
#include "memory_board.h"

namespace {

std::vector<uint8_t> model;
uint8_t signature[ANET_MICRO_SIGNATURE_BYTES];
uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES];

}  // namespace

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  const char* path = std::getenv("ANET_CHAT_FUZZ_MODEL");
  if (path == nullptr) {
    std::fprintf(stderr, "chat link fuzz: ANET_CHAT_FUZZ_MODEL must name the chat model file\n");
    std::abort();
  }
  model = anet_chat_host::ReadFile(path);
  uint8_t seed[32];
  for (size_t index = 0; index < sizeof(seed); ++index) {
    seed[index] = static_cast<uint8_t>(index + 1);
  }
  anet_chat_host::SignModel(seed, model.data(), model.size(), signature, device_key);
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size == 0) {
    return 0;
  }
  anet_chat_host::MemoryBoardOptions options;
  options.max_reply_tokens = 4;
  anet_chat_host::MemoryBoard board(options);
  if ((data[0] & 1) != 0) {
    board.StoreModel(model.data(), model.size(), signature);
  }
  const anet_chat_link_platform platform = board.Platform(device_key);
  void* storage = std::aligned_alloc(16, (anet_chat_link_size() + 15) / 16 * 16);
  anet_chat_link* link = anet_chat_link_start(storage, &platform);
  size_t offset = 1;
  while (offset < size) {
    // A piece's size is the next byte plus one, so frames arrive split at any point.
    const size_t piece = static_cast<size_t>(data[offset]) + 1;
    ++offset;
    const size_t count = piece < size - offset ? piece : size - offset;
    size_t used = 0;
    while (used < count) {
      size_t consumed = 0;
      anet_chat_link_feed(link, data + offset + used, count - used, &consumed);
      used += consumed;
    }
    board.TakeSent();
    offset += count;
  }
  anet_chat_link_stop(link);
  std::free(storage);
  return 0;
}
