// A chat service over a board in memory, for the chat tests (specs/0113, ES3C-4 to ES3C-8).
#ifndef ANET_CHAT_TESTS_CHAT_SESSION_H_
#define ANET_CHAT_TESTS_CHAT_SESSION_H_

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "link/bytes.h"
#include "memory_board.h"

namespace anet_chat_test {

using anet_chat_host::MemoryBoard;
using anet_chat_host::MemoryBoardOptions;
using anet_chat_host::SentFrame;

extern int failures;

#define CHAT_CHECK(expression)                                                              \
  do {                                                                                      \
    if (!(expression)) {                                                                    \
      std::fprintf(stderr, "  %s:%d: check failed: %s\n", __FILE__, __LINE__, #expression); \
      ++::anet_chat_test::failures;                                                         \
      return;                                                                               \
    }                                                                                       \
  } while (0)

// The Codon Beta file, read once by main.
const std::vector<uint8_t>& Model();

// The test keys: each seed makes one Ed25519 key.
constexpr uint8_t kSiteSeed = 1;
constexpr uint8_t kOtherSeed = 2;

struct Signed {
  uint8_t signature[ANET_MICRO_SIGNATURE_BYTES];
  uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES];
};

Signed SignWith(uint8_t seed_byte, const std::vector<uint8_t>& model);

class Session {
 public:
  explicit Session(const MemoryBoardOptions& options);
  ~Session();

  // Starts the service over the board, verifying with the site key.
  void Start();
  void Stop();
  std::vector<SentFrame> Send(uint8_t type, const std::vector<uint8_t>& payload);
  std::vector<SentFrame> SendRaw(const std::vector<uint8_t>& bytes);
  // Uploads `model` in chunks with `signature`; stops after `chunks` chunks when it is not -1.
  std::vector<SentFrame> Upload(const std::vector<uint8_t>& model,
                                const uint8_t signature[ANET_MICRO_SIGNATURE_BYTES],
                                int chunks = -1);

  MemoryBoard board;
  anet_chat_link* link = nullptr;
  uint32_t sequence = 1;

 private:
  void* storage_ = nullptr;
  uint8_t device_key_[ANET_MICRO_DEVICE_KEY_BYTES];
};

// The error frame's code, or 0 when the frame is not an error.
uint16_t ErrorCode(const SentFrame& frame);
std::string ErrorMessage(const SentFrame& frame);

struct Reply {
  std::string text;
  bool recorded = false;
  // The prompt part (specs/0073, DGW-13): seen once, before any text.
  int prompt_parts = 0;
  uint32_t announced_prompt_tokens = 0;
  uint32_t announced_context_used = 0;
  uint32_t prompt_tokens = 0;
  uint32_t reply_tokens = 0;
  uint32_t tokens_per_second_times_1000 = 0;
  uint32_t context_used = 0;
  uint32_t context_size = 0;
  uint32_t dropped_turns = 0;
  uint8_t end = 0xFF;
  uint32_t history_fnv1a = 0;
  uint8_t model_sha256[32] = {};
  std::string target;
};

// Decodes a chat answer's parts; `parts_in_order` is false if a part follows the record.
Reply DecodeReply(const std::vector<SentFrame>& frames, bool* parts_in_order);

struct Info {
  uint8_t model_state = 0xFF;
  uint32_t model_size = 0;
  uint32_t context_size = 0;
  uint32_t context_used = 0;
  std::string reason;
  uint8_t screen = 0xFF;
  uint8_t text_mode = 0xFF;
};

Info DecodeInfo(const SentFrame& frame);

}  // namespace anet_chat_test

#endif  // ANET_CHAT_TESTS_CHAT_SESSION_H_
