// The chat service's state and the steps its requests share (specs/0113). Private to
// micro/targets/esp32s3/chat/link.
#ifndef ANET_CHAT_LINK_INTERNAL_H_
#define ANET_CHAT_LINK_INTERNAL_H_

#include <cstddef>
#include <cstdint>

#include "anet_chat_tok.h"
#include "anet_dialogue.h"
#include "chat_link.h"
#include "link/bytes.h"
#include "link/service.h"
#include "link/state_record.h"
#include "sha256.h"

namespace anet_chat_service {

// The chat model is always the record's first slot: the flash holds one (ES3C-8).
constexpr int kModelSlot = 0;
// Every answer but an upload's is a record, a short refusal or one token's text.
constexpr size_t kAnswerPayloadBytes = 1024;
constexpr size_t kReasonBytes = 96;

struct Failure {
  uint16_t code;
  const char* message;
};

}  // namespace anet_chat_service

struct anet_chat_link {
  anet_chat_link_platform platform;
  anet_micro_link::StateRecord state;
  int newest_copy = -1;
  uint32_t last_sequence = 0;
  bool send_failed = false;

  anet_micro_link_parser parser;
  alignas(16) uint8_t frame_buffer[ANET_MICRO_LINK_MAX_FRAME];
  alignas(16) uint8_t answer_payload[anet_chat_service::kAnswerPayloadBytes];
  alignas(16) uint8_t
      answer_frame[ANET_MICRO_LINK_HEADER_BYTES + anet_chat_service::kAnswerPayloadBytes +
                   ANET_MICRO_LINK_CRC_BYTES];

  bool uploading = false;
  uint32_t upload_size = 0;
  uint32_t upload_written = 0;
  uint8_t upload_signature[ANET_MICRO_SIGNATURE_BYTES] = {};

  uint8_t model_state = ANET_CHAT_LINK_MODEL_NONE;
  // Why the model is not served, kept for every refusal until a model is served (ES3C-4).
  char reason[anet_chat_service::kReasonBytes] = {};
  uint8_t model_sha256[anet_micro::kSha256DigestBytes] = {};
  uint32_t model_size = 0;

  bool serving = false;
  uint32_t load_microseconds = 0;
  anet_chat_link_staging staging{};
  anet_chat_model model{};
  anet_chat_state buffers{};
  anet_chat_tok tokenizer{};
  anet_dialogue dialogue{};
  uint16_t* history = nullptr;
};

namespace anet_chat_service {

inline anet_micro_link::StateStorage StateStorageOf(const anet_chat_link_platform& platform) {
  return anet_micro_link::StateStorage{platform.context, platform.state_read, platform.state_write};
}

uint32_t ElapsedMicroseconds(const anet_chat_link_platform& platform, uint64_t since);
void SetReason(::anet_chat_link* link, const char* reason);
void WriteRecordOrigin(const ::anet_chat_link* link, anet_micro_link::ByteWriter* writer);
// Encodes an answer to the request with `sequence` and sends it; false when the host is gone.
bool SendAnswer(::anet_chat_link* link, uint8_t type, uint32_t sequence, size_t payload_size);

// Tells the platform's observer, when it has one, of `event` (specs/0121).
void Observe(const ::anet_chat_link* link, const anet_chat_link_event& event);
// Tells the observer the model's state and why it is not served.
void ObserveModel(const ::anet_chat_link* link);

bool HandleChat(::anet_chat_link* link, uint32_t sequence, anet_micro_link::ByteReader* reader,
                Failure* failure);
bool HandleChatReset(::anet_chat_link* link, uint32_t sequence, anet_micro_link::ByteReader* reader,
                     Failure* failure);

}  // namespace anet_chat_service

#endif  // ANET_CHAT_LINK_INTERNAL_H_
