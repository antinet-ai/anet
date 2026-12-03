#include <cstdio>
#include <cstring>
#include <new>

#include "chat_link_internal.h"

namespace anet_chat_service {

using anet_micro_link::ByteReader;
using anet_micro_link::ByteWriter;
using anet_micro_link::SlotRecord;
using anet_micro_link::StateRecord;

uint32_t ElapsedMicroseconds(const anet_chat_link_platform& platform, uint64_t since) {
  const uint64_t elapsed = platform.now_microseconds(platform.context) - since;
  return elapsed > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(elapsed);
}

void SetReason(::anet_chat_link* link, const char* reason) {
  std::snprintf(link->reason, sizeof(link->reason), "%s", reason);
}

void WriteRecordOrigin(const ::anet_chat_link* link, ByteWriter* writer) {
  writer->Name(link->platform.target_name);
  writer->Name(link->platform.kernels_name);
}

bool SendAnswer(::anet_chat_link* link, uint8_t type, uint32_t sequence, size_t payload_size) {
  const size_t frame_size =
      anet_micro_link_encode(type, sequence, link->answer_payload, payload_size, link->answer_frame,
                             sizeof(link->answer_frame));
  if (frame_size == 0 ||
      link->platform.send(link->platform.context, link->answer_frame, frame_size) != 0) {
    link->send_failed = true;
    return false;
  }
  return true;
}

void Observe(const ::anet_chat_link* link, const anet_chat_link_event& event) {
  if (link->platform.observe != nullptr) {
    link->platform.observe(link->platform.context, &event);
  }
}

void ObserveModel(const ::anet_chat_link* link) {
  anet_chat_link_event event{};
  event.kind = ANET_CHAT_LINK_EVENT_MODEL;
  event.model_state = link->model_state;
  event.reason = link->reason;
  event.context_used = link->serving ? static_cast<uint32_t>(link->dialogue.n_hist) : 0;
  event.context_size = link->serving ? static_cast<uint32_t>(link->buffers.seq_len) : 0;
  Observe(link, event);
}

namespace {

void Unload(::anet_chat_link* link) {
  if (link->serving) {
    link->platform.unstage(link->platform.context, &link->model, &link->buffers, link->history);
    link->history = nullptr;
    link->serving = false;
  }
  link->platform.model_drop_view(link->platform.context);
}

// Refuses the stored model: nothing of it is served, and every request says why (ES3C-4).
bool Refuse(::anet_chat_link* link, uint16_t code, const char* reason, Failure* failure) {
  Unload(link);
  link->model_state = ANET_CHAT_LINK_MODEL_REFUSED;
  SetReason(link, reason);
  *failure = {code, link->reason};
  return false;
}

// Verifies the stored model's signature and loads it; no byte of it reaches the chat runtime
// unless the signature verifies (ES3C-4).
bool LoadModel(::anet_chat_link* link, const SlotRecord& record, Failure* failure) {
  const anet_chat_link_platform& platform = link->platform;
  const uint64_t started = platform.now_microseconds(platform.context);
  link->model_size = record.size;
  std::memset(link->model_sha256, 0, sizeof(link->model_sha256));
  const uint8_t* bytes = platform.model_view(platform.context, record.size);
  if (bytes == nullptr) {
    return Refuse(link, ANET_MICRO_LINK_ERROR_STORAGE, "the stored model could not be read",
                  failure);
  }
  anet_micro_verified_model verified;
  if (anet_micro_verify_model(bytes, record.size, record.signature, platform.device_key,
                              &verified) != ANET_MICRO_SIGNATURE_OK) {
    return Refuse(link, ANET_MICRO_LINK_ERROR_SIGNATURE, "the model's signature does not verify",
                  failure);
  }
  anet_micro::Sha256(bytes, record.size, link->model_sha256);
  char reason[kReasonBytes];
  const int initialised = anet_chat_model_init(&link->model, bytes, record.size);
  if (initialised != 0) {
    std::snprintf(reason, sizeof(reason), "the chat runtime refused the model file (code %d)",
                  initialised);
    return Refuse(link, ANET_MICRO_LINK_ERROR_MODEL, reason, failure);
  }
  if (link->model.tok_blob == nullptr) {
    return Refuse(link, ANET_MICRO_LINK_ERROR_MODEL, "the model file carries no tokenizer",
                  failure);
  }
  const int tokenizer =
      anet_chat_tok_init(&link->tokenizer, link->model.tok_blob, link->model.tok_len);
  if (tokenizer != 0) {
    std::snprintf(reason, sizeof(reason), "the model's tokenizer is damaged (code %d)", tokenizer);
    return Refuse(link, ANET_MICRO_LINK_ERROR_MODEL, reason, failure);
  }
  link->staging = anet_chat_link_staging{};
  if (platform.stage(platform.context, &link->model, &link->buffers, &link->history, &link->staging,
                     reason, sizeof(reason)) != 0) {
    return Refuse(link, ANET_MICRO_LINK_ERROR_MODEL, reason, failure);
  }
  link->serving = true;
  const int dialogue = anet_dialogue_init(&link->dialogue, &link->model, &link->buffers,
                                          &link->tokenizer, link->history, link->buffers.seq_len);
  if (dialogue != 0) {
    std::snprintf(reason, sizeof(reason), "the conversation could not start (code %d)", dialogue);
    return Refuse(link, ANET_MICRO_LINK_ERROR_MODEL, reason, failure);
  }
  link->dialogue.max_new = platform.max_reply_tokens;
  link->model_state = ANET_CHAT_LINK_MODEL_SERVED;
  link->reason[0] = '\0';
  link->load_microseconds = ElapsedMicroseconds(platform, started);
  return true;
}

void WriteLoadRecord(const ::anet_chat_link* link, ByteWriter* writer) {
  WriteRecordOrigin(link, writer);
  writer->Bytes(link->model_sha256, sizeof(link->model_sha256));
  writer->U32(link->model_size);
  writer->U32(link->load_microseconds);
  writer->U32(static_cast<uint32_t>(link->buffers.seq_len));
  writer->U32(static_cast<uint32_t>(link->dialogue.n_hist));
  writer->U32(static_cast<uint32_t>(link->staging.moved_bytes));
  writer->U32(static_cast<uint32_t>(link->staging.stored_bytes));
}

bool HandleInfo(::anet_chat_link* link, uint32_t sequence, ByteReader* reader, Failure* failure) {
  if (!reader->AtEnd()) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "an information request carries no payload"};
    return false;
  }
  const anet_chat_link_platform& platform = link->platform;
  ByteWriter writer(link->answer_payload, sizeof(link->answer_payload));
  writer.U16(ANET_CHAT_LINK_INFO_VERSION);
  writer.Name(platform.target_name);
  writer.Name(platform.kernels_name);
  writer.Name(platform.firmware_name);
  writer.U32(platform.reset_reason);
  writer.U8(platform.reset_was_watchdog);
  writer.U8(link->model_state);
  writer.U32(link->model_state == ANET_CHAT_LINK_MODEL_NONE ? 0 : link->model_size);
  writer.Bytes(link->model_sha256, sizeof(link->model_sha256));
  writer.U32(link->serving ? static_cast<uint32_t>(link->buffers.seq_len) : 0);
  writer.U32(link->serving ? static_cast<uint32_t>(link->dialogue.n_hist) : 0);
  writer.Bytes(platform.device_key, sizeof(platform.device_key));
  writer.Name(link->reason);
  writer.U8(platform.screen_state != nullptr ? platform.screen_state(platform.context)
                                             : static_cast<uint8_t>(ANET_CHAT_LINK_SCREEN_NONE));
  anet_chat_link_text_mode text_mode = ANET_CHAT_LINK_TEXT_NONE;
  if (link->model_state == ANET_CHAT_LINK_MODEL_SERVED) {
    text_mode = link->dialogue.completion ? ANET_CHAT_LINK_TEXT_COMPLETION : ANET_CHAT_LINK_TEXT_CHAT;
  }
  writer.U8(static_cast<uint8_t>(text_mode));
  SendAnswer(link, anet_micro_link_answer_type(ANET_MICRO_LINK_INFO), sequence, writer.Size());
  return true;
}

// An upload marks the slot empty in the state record before the first byte is written, so a
// stopped upload leaves the board serving nothing rather than a part-written model (ES3C-8).
bool HandlePutBegin(::anet_chat_link* link, uint32_t sequence, ByteReader* reader,
                    Failure* failure) {
  const uint8_t kind = reader->U8();
  const uint8_t zero[3] = {reader->U8(), reader->U8(), reader->U8()};
  const uint32_t size = reader->U32();
  uint8_t signature[ANET_MICRO_SIGNATURE_BYTES];
  reader->Bytes(signature, sizeof(signature));
  if (reader->Failed() || !reader->AtEnd() || kind != ANET_MICRO_MODEL_CHAT || zero[0] != 0 ||
      zero[1] != 0 || zero[2] != 0 || size == 0 || size > link->platform.model_capacity) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD,
                "the upload is not a chat model of a size the board can store"};
    return false;
  }
  Unload(link);
  link->uploading = false;
  link->model_state = ANET_CHAT_LINK_MODEL_NONE;
  SetReason(link, "no chat model has been uploaded");
  std::memset(link->model_sha256, 0, sizeof(link->model_sha256));
  if (link->state.active_slot != anet_micro_link::kNoSlot ||
      link->state.slots[kModelSlot].present) {
    StateRecord emptied = link->state;
    emptied.active_slot = anet_micro_link::kNoSlot;
    emptied.slots[kModelSlot] = SlotRecord{};
    if (!anet_micro_link::WriteStateRecord(StateStorageOf(link->platform), &emptied,
                                           &link->newest_copy)) {
      *failure = {ANET_MICRO_LINK_ERROR_STORAGE, "the state record could not be written"};
      return false;
    }
    link->state = emptied;
  }
  if (link->platform.model_begin_write(link->platform.context) != 0) {
    *failure = {ANET_MICRO_LINK_ERROR_STORAGE, "the model storage could not be prepared"};
    return false;
  }
  link->uploading = true;
  link->upload_size = size;
  link->upload_written = 0;
  std::memcpy(link->upload_signature, signature, sizeof(signature));
  link->model_state = ANET_CHAT_LINK_MODEL_UPLOADING;
  SetReason(link, "an upload is in progress");
  ByteWriter writer(link->answer_payload, sizeof(link->answer_payload));
  writer.U8(static_cast<uint8_t>(kModelSlot));
  SendAnswer(link, anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_BEGIN), sequence, writer.Size());
  return true;
}

bool HandlePutChunk(::anet_chat_link* link, uint32_t sequence, ByteReader* reader,
                    Failure* failure) {
  const uint32_t offset = reader->U32();
  size_t count = 0;
  const uint8_t* data = reader->Rest(&count);
  if (!link->uploading) {
    *failure = {ANET_MICRO_LINK_ERROR_NO_UPLOAD, "no upload has begun"};
    return false;
  }
  if (reader->Failed() || count == 0 || offset != link->upload_written ||
      count > link->upload_size - link->upload_written) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "the chunk is not the next part of the upload"};
    return false;
  }
  if (link->platform.model_write(link->platform.context, offset, data, count) != 0) {
    link->uploading = false;
    link->model_state = ANET_CHAT_LINK_MODEL_NONE;
    SetReason(link, "the upload could not be written; upload the model again");
    *failure = {ANET_MICRO_LINK_ERROR_STORAGE, "the model storage could not be written"};
    return false;
  }
  link->upload_written += static_cast<uint32_t>(count);
  ByteWriter writer(link->answer_payload, sizeof(link->answer_payload));
  writer.U32(link->upload_written);
  SendAnswer(link, anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_CHUNK), sequence, writer.Size());
  return true;
}

bool HandlePutEnd(::anet_chat_link* link, uint32_t sequence, ByteReader* reader, Failure* failure) {
  if (!reader->AtEnd()) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "the upload's end carries a payload"};
    return false;
  }
  if (!link->uploading || link->upload_written != link->upload_size) {
    *failure = {ANET_MICRO_LINK_ERROR_NO_UPLOAD, "no complete upload is waiting"};
    return false;
  }
  link->uploading = false;
  StateRecord served = link->state;
  served.active_slot = static_cast<uint8_t>(kModelSlot);
  SlotRecord& entry = served.slots[kModelSlot];
  entry.present = true;
  entry.kind = ANET_MICRO_MODEL_CHAT;
  entry.size = link->upload_size;
  std::memcpy(entry.signature, link->upload_signature, sizeof(entry.signature));
  if (!LoadModel(link, entry, failure)) {
    return false;
  }
  // The record names the model only once it is served, so a restart never serves a refused one.
  if (!anet_micro_link::WriteStateRecord(StateStorageOf(link->platform), &served,
                                         &link->newest_copy)) {
    return Refuse(link, ANET_MICRO_LINK_ERROR_STORAGE, "the state record could not be written",
                  failure);
  }
  link->state = served;
  ByteWriter writer(link->answer_payload, sizeof(link->answer_payload));
  WriteLoadRecord(link, &writer);
  SendAnswer(link, anet_micro_link_answer_type(ANET_MICRO_LINK_PUT_END), sequence, writer.Size());
  return true;
}

bool HandleInfer(::anet_chat_link*, uint32_t, ByteReader*, Failure* failure) {
  *failure = {ANET_MICRO_LINK_ERROR_UNKNOWN_REQUEST,
              "this firmware serves chat only; flash the decision firmware to run decision models"};
  return false;
}

bool HandleRollback(::anet_chat_link*, uint32_t, ByteReader*, Failure* failure) {
  *failure = {ANET_MICRO_LINK_ERROR_NO_MODEL,
              "the board keeps no earlier chat model; upload the earlier signed version"};
  return false;
}

using Handler = bool (*)(::anet_chat_link*, uint32_t, ByteReader*, Failure*);

Handler HandlerFor(uint8_t type) {
  switch (type) {
    case ANET_MICRO_LINK_INFO: return HandleInfo;
    case ANET_MICRO_LINK_PUT_BEGIN: return HandlePutBegin;
    case ANET_MICRO_LINK_PUT_CHUNK: return HandlePutChunk;
    case ANET_MICRO_LINK_PUT_END: return HandlePutEnd;
    case ANET_MICRO_LINK_INFER: return HandleInfer;
    case ANET_MICRO_LINK_ROLLBACK: return HandleRollback;
    case ANET_MICRO_LINK_CHAT: return HandleChat;
    case ANET_MICRO_LINK_CHAT_RESET: return HandleChatReset;
    default: return nullptr;
  }
}

void SendError(::anet_chat_link* link, uint32_t sequence, const Failure& failure) {
  ByteWriter writer(link->answer_payload, sizeof(link->answer_payload));
  writer.U16(failure.code);
  writer.U32(link->last_sequence + 1);
  writer.Name(failure.message);
  SendAnswer(link, ANET_MICRO_LINK_ERROR, sequence, writer.Size());
}

void Answer(::anet_chat_link* link, const anet_micro_link_frame& frame) {
  if (frame.sequence != link->last_sequence + 1) {
    SendError(link, frame.sequence,
              {ANET_MICRO_LINK_ERROR_SEQUENCE, "the request is out of sequence"});
    return;
  }
  const Handler handler = HandlerFor(frame.type);
  if (handler == nullptr) {
    SendError(link, frame.sequence,
              {ANET_MICRO_LINK_ERROR_UNKNOWN_REQUEST, "the request type is unknown"});
    return;
  }
  // The request is accepted: whatever its handler answers, the next one follows it.
  link->last_sequence = frame.sequence;
  link->send_failed = false;
  const uint8_t model_state_before = link->model_state;
  ByteReader reader(frame.payload, frame.payload_size);
  Failure failure{0, nullptr};
  if (!handler(link, frame.sequence, &reader, &failure)) {
    SendError(link, frame.sequence, failure);
  }
  // Uploads are the only requests that change the model's state; a screen hears of each change
  // once, after its answer has gone to the host.
  if (link->model_state != model_state_before) {
    ObserveModel(link);
  }
}

}  // namespace
}  // namespace anet_chat_service

extern "C" size_t anet_chat_link_size(void) { return sizeof(anet_chat_link); }

extern "C" anet_chat_link* anet_chat_link_start(void* storage,
                                                const anet_chat_link_platform* platform) {
  if (storage == nullptr || platform == nullptr || reinterpret_cast<uintptr_t>(storage) % 16 != 0 ||
      platform->max_reply_tokens < 1) {
    return nullptr;
  }
  auto* link = new (storage) anet_chat_link();
  link->platform = *platform;
  anet_micro_link_parser_init(&link->parser, link->frame_buffer);
  anet_micro_link::ReadStateRecord(anet_chat_service::StateStorageOf(link->platform), &link->state,
                                   &link->newest_copy);
  anet_chat_service::SetReason(link, "no chat model has been uploaded");
  const anet_micro_link::SlotRecord& record = link->state.slots[anet_chat_service::kModelSlot];
  if (link->state.active_slot == anet_chat_service::kModelSlot && record.present &&
      record.kind == ANET_MICRO_MODEL_CHAT) {
    anet_chat_service::Failure failure;
    anet_chat_service::LoadModel(link, record, &failure);
  } else if (link->state.active_slot != anet_micro_link::kNoSlot) {
    link->model_state = ANET_CHAT_LINK_MODEL_REFUSED;
    anet_chat_service::SetReason(link, "the stored model is not a chat model; upload a chat model");
  }
  anet_chat_service::ObserveModel(link);
  return link;
}

extern "C" void anet_chat_link_feed(anet_chat_link* link, const uint8_t* data, size_t size,
                                    size_t* consumed) {
  *consumed = 0;
  while (*consumed < size) {
    size_t used = 0;
    anet_micro_link_frame frame;
    const anet_micro_link_parse_status status =
        anet_micro_link_parse(&link->parser, data + *consumed, size - *consumed, &used, &frame);
    *consumed += used;
    if (status == ANET_MICRO_LINK_PARSE_PENDING || status == ANET_MICRO_LINK_PARSE_BAD_MAGIC) {
      continue;
    }
    if (status == ANET_MICRO_LINK_PARSE_FRAME) {
      anet_chat_service::Answer(link, frame);
    } else {
      anet_chat_service::SendError(
          link, 0, {ANET_MICRO_LINK_ERROR_FRAME, anet_micro_link_parse_status_name(status)});
    }
    return;
  }
}

extern "C" void anet_chat_link_stop(anet_chat_link* link) {
  anet_chat_service::Unload(link);
  link->~anet_chat_link();
}
