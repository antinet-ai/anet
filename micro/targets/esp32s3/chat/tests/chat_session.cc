#include "chat_session.h"

#include <cstdlib>
#include <cstring>

namespace anet_chat_test {

int failures = 0;

namespace {

std::string ReadName(anet_micro_link::ByteReader* reader) {
  std::string name(reader->U8(), '\0');
  reader->Bytes(reinterpret_cast<uint8_t*>(name.data()), name.size());
  return name;
}

}  // namespace

Signed SignWith(uint8_t seed_byte, const std::vector<uint8_t>& model) {
  uint8_t seed[32];
  std::memset(seed, seed_byte, sizeof(seed));
  Signed made;
  anet_chat_host::SignModel(seed, model.data(), model.size(), made.signature, made.device_key);
  return made;
}

Session::Session(const MemoryBoardOptions& options) : board(options) {
  // The device key is the site key's, whichever key a test signs with.
  uint8_t seed[32];
  std::memset(seed, kSiteSeed, sizeof(seed));
  const uint8_t empty = 0;
  uint8_t unused_signature[ANET_MICRO_SIGNATURE_BYTES];
  anet_chat_host::SignModel(seed, &empty, 1, unused_signature, device_key_);
}

Session::~Session() { Stop(); }

void Session::Start() {
  Stop();
  const anet_chat_link_platform platform = board.Platform(device_key_);
  storage_ = std::aligned_alloc(16, (anet_chat_link_size() + 15) / 16 * 16);
  link = anet_chat_link_start(storage_, &platform);
  sequence = 1;
}

void Session::Stop() {
  if (link != nullptr) {
    anet_chat_link_stop(link);
    link = nullptr;
  }
  std::free(storage_);
  storage_ = nullptr;
}

std::vector<SentFrame> Session::Send(uint8_t type, const std::vector<uint8_t>& payload) {
  return SendRaw(anet_chat_host::Request(type, sequence++, payload));
}

std::vector<SentFrame> Session::SendRaw(const std::vector<uint8_t>& bytes) {
  size_t offset = 0;
  while (offset < bytes.size()) {
    size_t consumed = 0;
    anet_chat_link_feed(link, bytes.data() + offset, bytes.size() - offset, &consumed);
    offset += consumed;
  }
  return board.TakeSent();
}

std::vector<SentFrame> Session::Upload(const std::vector<uint8_t>& model,
                                       const uint8_t signature[ANET_MICRO_SIGNATURE_BYTES],
                                       int chunks) {
  std::vector<uint8_t> begin = {ANET_MICRO_MODEL_CHAT, 0, 0, 0};
  const uint32_t size = static_cast<uint32_t>(model.size());
  for (int shift = 0; shift < 32; shift += 8) {
    begin.push_back(static_cast<uint8_t>(size >> shift));
  }
  begin.insert(begin.end(), signature, signature + ANET_MICRO_SIGNATURE_BYTES);
  std::vector<SentFrame> answers = Send(ANET_MICRO_LINK_PUT_BEGIN, begin);
  if (answers.size() != 1 || ErrorCode(answers[0]) != 0) {
    return answers;
  }
  constexpr size_t kChunkBytes = ANET_MICRO_LINK_MAX_PAYLOAD - 4;
  int sent_chunks = 0;
  for (size_t offset = 0; offset < model.size(); offset += kChunkBytes) {
    if (chunks >= 0 && sent_chunks == chunks) {
      return answers;
    }
    std::vector<uint8_t> chunk;
    for (int shift = 0; shift < 32; shift += 8) {
      chunk.push_back(static_cast<uint8_t>(offset >> shift));
    }
    const size_t count = model.size() - offset < kChunkBytes ? model.size() - offset : kChunkBytes;
    chunk.insert(chunk.end(), model.begin() + static_cast<long>(offset),
                 model.begin() + static_cast<long>(offset + count));
    answers = Send(ANET_MICRO_LINK_PUT_CHUNK, chunk);
    if (answers.size() != 1 || ErrorCode(answers[0]) != 0) {
      return answers;
    }
    ++sent_chunks;
  }
  return Send(ANET_MICRO_LINK_PUT_END, {});
}

uint16_t ErrorCode(const SentFrame& frame) {
  if (frame.type != ANET_MICRO_LINK_ERROR || frame.payload.size() < 2) {
    return 0;
  }
  return static_cast<uint16_t>(frame.payload[0] | (frame.payload[1] << 8));
}

std::string ErrorMessage(const SentFrame& frame) {
  anet_micro_link::ByteReader reader(frame.payload.data(), frame.payload.size());
  reader.U8();
  reader.U8();
  reader.U32();
  return ReadName(&reader);
}

Reply DecodeReply(const std::vector<SentFrame>& frames, bool* parts_in_order) {
  Reply reply;
  *parts_in_order = true;
  for (const SentFrame& frame : frames) {
    if (frame.type != anet_micro_link_answer_type(ANET_MICRO_LINK_CHAT) || frame.payload.empty() ||
        reply.recorded) {
      *parts_in_order = false;
      continue;
    }
    if (frame.payload[0] == 2) {
      anet_micro_link::ByteReader prompt(frame.payload.data() + 1, frame.payload.size() - 1);
      reply.announced_prompt_tokens = prompt.U32();
      reply.announced_context_used = prompt.U32();
      if (prompt.Failed() || !prompt.AtEnd() || reply.prompt_parts > 0 || !reply.text.empty()) {
        *parts_in_order = false;
      }
      ++reply.prompt_parts;
      continue;
    }
    if (frame.payload[0] == 0) {
      if (reply.prompt_parts == 0) {
        *parts_in_order = false;
      }
      reply.text.append(frame.payload.begin() + 1, frame.payload.end());
      continue;
    }
    if (reply.prompt_parts != 1) {
      *parts_in_order = false;
    }
    reply.recorded = true;
    anet_micro_link::ByteReader reader(frame.payload.data() + 1, frame.payload.size() - 1);
    reply.target = ReadName(&reader);
    ReadName(&reader);
    reader.Bytes(reply.model_sha256, sizeof(reply.model_sha256));
    reply.prompt_tokens = reader.U32();
    reply.reply_tokens = reader.U32();
    reader.U32();
    reader.U32();
    reply.tokens_per_second_times_1000 = reader.U32();
    reply.context_used = reader.U32();
    reply.context_size = reader.U32();
    reply.dropped_turns = reader.U32();
    reply.end = reader.U8();
    reply.history_fnv1a = reader.U32();
    if (reader.Failed() || !reader.AtEnd()) {
      *parts_in_order = false;
    }
  }
  return reply;
}

Info DecodeInfo(const SentFrame& frame) {
  Info info;
  anet_micro_link::ByteReader reader(frame.payload.data(), frame.payload.size());
  const uint8_t version_low = reader.U8();
  const uint8_t version_high = reader.U8();
  if (version_low != ANET_CHAT_LINK_INFO_VERSION || version_high != 0) {
    return info;
  }
  ReadName(&reader);
  ReadName(&reader);
  ReadName(&reader);
  reader.U32();
  reader.U8();
  info.model_state = reader.U8();
  info.model_size = reader.U32();
  uint8_t sha256[32];
  reader.Bytes(sha256, sizeof(sha256));
  info.context_size = reader.U32();
  info.context_used = reader.U32();
  uint8_t key[32];
  reader.Bytes(key, sizeof(key));
  info.reason = ReadName(&reader);
  info.screen = reader.U8();
  info.text_mode = reader.U8();
  if (reader.Failed() || !reader.AtEnd()) {
    info.model_state = 0xFF;
  }
  return info;
}

}  // namespace anet_chat_test
