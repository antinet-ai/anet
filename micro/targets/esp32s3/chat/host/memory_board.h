// A chat board in host memory (specs/0113, ES3C-10 to ES3C-12): model storage, two state
// copies, the C heap for the model's state, and the answers the service sends collected in
// order. The parity tool, the chat tests and the chat fuzz target run the service over it.
#ifndef ANET_CHAT_HOST_MEMORY_BOARD_H_
#define ANET_CHAT_HOST_MEMORY_BOARD_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "chat_link.h"
#include "link/frames.h"
#include "link/service.h"

namespace anet_chat_host {

// One answer frame the service sent, decoded.
struct SentFrame {
  uint8_t type;
  uint32_t sequence;
  std::vector<uint8_t> payload;
};

// One event the service told the board's observer (specs/0121), copied.
struct ObservedEvent {
  anet_chat_link_event_kind kind;
  uint8_t model_state;
  std::string reason;
  std::string text;
  uint32_t tokens_per_second_times_1000;
  uint32_t context_used;
  uint32_t context_size;
};

struct MemoryBoardOptions {
  size_t model_capacity = 16 * 1024 * 1024;
  // The most bytes the model's state may take on the heap; a model that needs more is refused.
  size_t state_byte_limit = 256 * 1024 * 1024;
  int max_reply_tokens = 256;
  // The clock: real time, or one microsecond more each time it is read.
  bool real_clock = false;
  // The host's stop byte arrives after this many steps of every reply; 0 never.
  uint32_t stop_after_steps = 0;
  // Whether the platform has an observer, which records every event in `observed`.
  bool observe = true;
  // The screen state the platform reports; none leaves the platform without a screen.
  uint8_t screen_state = ANET_CHAT_LINK_SCREEN_NONE;
};

class MemoryBoard {
 public:
  explicit MemoryBoard(const MemoryBoardOptions& options);
  ~MemoryBoard();
  MemoryBoard(const MemoryBoard&) = delete;
  MemoryBoard& operator=(const MemoryBoard&) = delete;

  // A platform over this board, whose device key is `device_key`.
  anet_chat_link_platform Platform(const uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES]);

  // Stores a model and a state record naming it, as a finished upload leaves them.
  void StoreModel(const uint8_t* model, size_t size,
                  const uint8_t signature[ANET_MICRO_SIGNATURE_BYTES],
                  uint8_t kind = ANET_MICRO_MODEL_CHAT);
  uint8_t* ModelBytes() { return model_; }

  // Every frame sent since the last call, decoded; frames that fail to decode end the test.
  std::vector<SentFrame> TakeSent();

  uint32_t watch_begins = 0;
  uint32_t watch_steps = 0;
  uint32_t watch_ends = 0;
  uint32_t steps_this_reply = 0;
  int fail_next_state_write = 0;
  int fail_sends = 0;
  std::vector<ObservedEvent> observed;

 private:
  static MemoryBoard* Of(void* context) { return static_cast<MemoryBoard*>(context); }
  static int BeginWrite(void* context);
  static int Write(void* context, size_t offset, const uint8_t* data, size_t size);
  static const uint8_t* View(void* context, size_t size);
  static void DropView(void* context);
  static int StateRead(void* context, int copy, uint8_t* bytes);
  static int StateWrite(void* context, int copy, const uint8_t* bytes);
  static uint64_t Now(void* context);
  static void WatchBegin(void* context);
  static void WatchStep(void* context);
  static void WatchEnd(void* context);
  static int Send(void* context, const uint8_t* frame, size_t size);
  static int StopRequested(void* context);
  static int Stage(void* context, anet_chat_model* model, anet_chat_state* state,
                   uint16_t** history, anet_chat_link_staging* staging, char* reason,
                   size_t reason_size);
  static void Unstage(void* context, anet_chat_model* model, anet_chat_state* state,
                      uint16_t* history);
  static void Observe(void* context, const anet_chat_link_event* event);
  static uint8_t ScreenState(void* context);

  MemoryBoardOptions options_;
  uint8_t* model_;
  uint8_t state_copies_[2][ANET_MICRO_STATE_COPY_BYTES];
  uint64_t clock_ = 0;
  std::vector<uint8_t> sent_;
};

// Signs `model` with the Ed25519 key made from `seed`, as anet-sign micro-model does, and gives
// the device key that verifies it.
void SignModel(const uint8_t seed[32], const uint8_t* model, size_t size,
               uint8_t signature[ANET_MICRO_SIGNATURE_BYTES],
               uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES]);

// Encodes one request frame.
std::vector<uint8_t> Request(uint8_t type, uint32_t sequence, const std::vector<uint8_t>& payload);

// Reads a whole file; a file that cannot be read ends the program with a message.
std::vector<uint8_t> ReadFile(const std::string& path);

}  // namespace anet_chat_host

#endif  // ANET_CHAT_HOST_MEMORY_BOARD_H_
