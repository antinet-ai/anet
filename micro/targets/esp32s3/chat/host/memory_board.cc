#include "memory_board.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

#include "link/state_record.h"
#include "monocypher-ed25519.h"
#include "monocypher.h"

namespace anet_chat_host {
namespace {

constexpr char kSignatureDomain[] = "anet micro model v1\n";
constexpr size_t kModelAlignment = 64;

[[noreturn]] void Stop(const char* message) {
  std::fprintf(stderr, "anet-chat host: %s\n", message);
  std::exit(2);
}

}  // namespace

MemoryBoard::MemoryBoard(const MemoryBoardOptions& options) : options_(options) {
  const size_t rounded =
      (options_.model_capacity + kModelAlignment - 1) / kModelAlignment * kModelAlignment;
  model_ = static_cast<uint8_t*>(std::aligned_alloc(kModelAlignment, rounded));
  if (model_ == nullptr) {
    Stop("the model storage could not be allocated");
  }
  std::memset(model_, 0xFF, rounded);
  std::memset(state_copies_, 0xFF, sizeof(state_copies_));
}

MemoryBoard::~MemoryBoard() { std::free(model_); }

anet_chat_link_platform MemoryBoard::Platform(
    const uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES]) {
  anet_chat_link_platform platform{};
  platform.context = this;
  platform.model_capacity = options_.model_capacity;
  platform.model_begin_write = BeginWrite;
  platform.model_write = Write;
  platform.model_view = View;
  platform.model_drop_view = DropView;
  platform.state_read = StateRead;
  platform.state_write = StateWrite;
  platform.now_microseconds = Now;
  platform.watch_begin = WatchBegin;
  platform.watch_step = WatchStep;
  platform.watch_end = WatchEnd;
  platform.send = Send;
  platform.stop_requested = StopRequested;
  platform.stage = Stage;
  platform.unstage = Unstage;
  platform.observe = options_.observe ? Observe : nullptr;
  platform.screen_state =
      options_.screen_state == ANET_CHAT_LINK_SCREEN_NONE ? nullptr : ScreenState;
  platform.max_reply_tokens = options_.max_reply_tokens;
  std::memcpy(platform.device_key, device_key, ANET_MICRO_DEVICE_KEY_BYTES);
  platform.target_name = "host";
  platform.kernels_name = "anet-chat portable";
  platform.firmware_name = "anet-chat host board (specs/0113)";
  return platform;
}

void MemoryBoard::StoreModel(const uint8_t* model, size_t size,
                             const uint8_t signature[ANET_MICRO_SIGNATURE_BYTES], uint8_t kind) {
  if (size > options_.model_capacity) {
    Stop("the model is larger than the board's storage");
  }
  std::memcpy(model_, model, size);
  anet_micro_link::StateRecord record;
  record.active_slot = 0;
  record.slots[0].present = true;
  record.slots[0].kind = kind;
  record.slots[0].size = static_cast<uint32_t>(size);
  std::memcpy(record.slots[0].signature, signature, ANET_MICRO_SIGNATURE_BYTES);
  int newest_copy = -1;
  const anet_micro_link::StateStorage storage{this, StateRead, StateWrite};
  if (!anet_micro_link::WriteStateRecord(storage, &record, &newest_copy)) {
    Stop("the state record could not be written");
  }
}

void MemoryBoard::Observe(void* context, const anet_chat_link_event* event) {
  ObservedEvent copy{event->kind,
                     event->model_state,
                     event->reason != nullptr ? event->reason : "",
                     std::string(reinterpret_cast<const char*>(event->text), event->text_size),
                     event->tokens_per_second_times_1000,
                     event->context_used,
                     event->context_size};
  Of(context)->observed.push_back(copy);
}

uint8_t MemoryBoard::ScreenState(void* context) { return Of(context)->options_.screen_state; }

std::vector<SentFrame> MemoryBoard::TakeSent() {
  std::vector<SentFrame> frames;
  std::vector<uint8_t> buffer(ANET_MICRO_LINK_MAX_FRAME);
  anet_micro_link_parser parser;
  anet_micro_link_parser_init(&parser, buffer.data());
  size_t offset = 0;
  while (offset < sent_.size()) {
    size_t used = 0;
    anet_micro_link_frame frame;
    const anet_micro_link_parse_status status =
        anet_micro_link_parse(&parser, sent_.data() + offset, sent_.size() - offset, &used, &frame);
    offset += used;
    if (status == ANET_MICRO_LINK_PARSE_FRAME) {
      frames.push_back(
          SentFrame{frame.type, frame.sequence,
                    std::vector<uint8_t>(frame.payload, frame.payload + frame.payload_size)});
    } else if (status != ANET_MICRO_LINK_PARSE_PENDING) {
      Stop("the service sent a frame that does not decode");
    }
  }
  sent_.clear();
  return frames;
}

int MemoryBoard::BeginWrite(void* context) {
  MemoryBoard* board = Of(context);
  std::memset(board->model_, 0xFF, board->options_.model_capacity);
  return 0;
}

int MemoryBoard::Write(void* context, size_t offset, const uint8_t* data, size_t size) {
  MemoryBoard* board = Of(context);
  if (offset > board->options_.model_capacity || size > board->options_.model_capacity - offset) {
    return 1;
  }
  std::memcpy(board->model_ + offset, data, size);
  return 0;
}

const uint8_t* MemoryBoard::View(void* context, size_t size) {
  MemoryBoard* board = Of(context);
  return size > board->options_.model_capacity ? nullptr : board->model_;
}

void MemoryBoard::DropView(void*) {}

int MemoryBoard::StateRead(void* context, int copy, uint8_t* bytes) {
  std::memcpy(bytes, Of(context)->state_copies_[copy], ANET_MICRO_STATE_COPY_BYTES);
  return 0;
}

int MemoryBoard::StateWrite(void* context, int copy, const uint8_t* bytes) {
  MemoryBoard* board = Of(context);
  if (board->fail_next_state_write != 0) {
    board->fail_next_state_write = 0;
    return 1;
  }
  std::memcpy(board->state_copies_[copy], bytes, ANET_MICRO_STATE_COPY_BYTES);
  return 0;
}

uint64_t MemoryBoard::Now(void* context) {
  MemoryBoard* board = Of(context);
  if (board->options_.real_clock) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
  }
  return ++board->clock_;
}

void MemoryBoard::WatchBegin(void* context) {
  MemoryBoard* board = Of(context);
  ++board->watch_begins;
  board->steps_this_reply = 0;
}

void MemoryBoard::WatchStep(void* context) {
  MemoryBoard* board = Of(context);
  ++board->watch_steps;
  ++board->steps_this_reply;
}

void MemoryBoard::WatchEnd(void* context) { ++Of(context)->watch_ends; }

int MemoryBoard::Send(void* context, const uint8_t* frame, size_t size) {
  MemoryBoard* board = Of(context);
  if (board->fail_sends != 0) {
    return 1;
  }
  board->sent_.insert(board->sent_.end(), frame, frame + size);
  return 0;
}

int MemoryBoard::StopRequested(void* context) {
  MemoryBoard* board = Of(context);
  return board->options_.stop_after_steps != 0 &&
                 board->steps_this_reply >= board->options_.stop_after_steps
             ? 1
             : 0;
}

int MemoryBoard::Stage(void* context, anet_chat_model* model, anet_chat_state* state,
                       uint16_t** history, anet_chat_link_staging* staging, char* reason,
                       size_t reason_size) {
  MemoryBoard* board = Of(context);
  const int context_tokens = model->h.seq_len;
  const size_t state_bytes = anet_chat_state_bytes(model, context_tokens);
  if (state_bytes > board->options_.state_byte_limit) {
    std::snprintf(reason, reason_size, "the model's state needs %zu bytes, more than %zu",
                  state_bytes, board->options_.state_byte_limit);
    return 1;
  }
  if (anet_chat_state_alloc(state, model, context_tokens) != 0) {
    std::snprintf(reason, reason_size, "the model's state could not be allocated");
    return 1;
  }
  *history =
      static_cast<uint16_t*>(std::calloc(static_cast<size_t>(context_tokens), sizeof(uint16_t)));
  if (*history == nullptr) {
    anet_chat_state_free(state);
    std::snprintf(reason, reason_size, "the conversation's history could not be allocated");
    return 1;
  }
  staging->moved_bytes = 0;
  staging->stored_bytes = static_cast<size_t>(model->h.payload_off) + model->h.payload_len;
  return 0;
}

void MemoryBoard::Unstage(void*, anet_chat_model*, anet_chat_state* state, uint16_t* history) {
  anet_chat_state_free(state);
  std::free(history);
}

void SignModel(const uint8_t seed[32], const uint8_t* model, size_t size,
               uint8_t signature[ANET_MICRO_SIGNATURE_BYTES],
               uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES]) {
  uint8_t seed_copy[32];
  std::memcpy(seed_copy, seed, sizeof(seed_copy));
  uint8_t secret[64];
  crypto_ed25519_key_pair(secret, device_key, seed_copy);
  uint8_t message[sizeof(kSignatureDomain) - 1 + 64];
  std::memcpy(message, kSignatureDomain, sizeof(kSignatureDomain) - 1);
  crypto_sha512(message + sizeof(kSignatureDomain) - 1, model, size);
  crypto_ed25519_sign(signature, secret, message, sizeof(message));
  crypto_wipe(secret, sizeof(secret));
}

std::vector<uint8_t> Request(uint8_t type, uint32_t sequence, const std::vector<uint8_t>& payload) {
  std::vector<uint8_t> frame(ANET_MICRO_LINK_HEADER_BYTES + payload.size() +
                             ANET_MICRO_LINK_CRC_BYTES);
  const size_t size = anet_micro_link_encode(type, sequence, payload.data(), payload.size(),
                                             frame.data(), frame.size());
  if (size == 0) {
    Stop("a request does not fit in a frame");
  }
  frame.resize(size);
  return frame;
}

std::vector<uint8_t> ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    std::fprintf(stderr, "anet-chat host: %s cannot be read\n", path.c_str());
    std::exit(2);
  }
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(file),
                              std::istreambuf_iterator<char>());
}

}  // namespace anet_chat_host
