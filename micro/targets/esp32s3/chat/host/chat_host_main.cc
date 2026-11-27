// The host side of the chat parity check (specs/0113, ES3C-10): runs the chat service over a
// board in memory, with the same runtime the firmware builds, and answers each prompt of a file
// in a new conversation. Each reply is one JSON line with the fields `anet-micro-link chat
// --json` prints for the board, so the two outputs compare field by field.
//
//   anet-chat-host --model <model file> --prompts <file with one prompt a line>
//
// The model is signed in memory with a key made for this run, since the check is of the
// replies; the board's own signature check is specs/0113 ES3C-4's.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "link/bytes.h"
#include "memory_board.h"

namespace {

using anet_chat_host::MemoryBoard;
using anet_chat_host::SentFrame;

[[noreturn]] void Fail(const std::string& message) {
  std::fprintf(stderr, "anet-chat-host: %s\n", message.c_str());
  std::exit(2);
}

std::string JsonString(const std::vector<uint8_t>& bytes) {
  std::string out = "\"";
  for (uint8_t byte : bytes) {
    if (byte == '"' || byte == '\\') {
      out += '\\';
      out += static_cast<char>(byte);
    } else if (byte < 0x20 || byte == 0x7F) {
      char escaped[8];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", byte);
      out += escaped;
    } else {
      out += static_cast<char>(byte);
    }
  }
  return out + "\"";
}

std::string Hex(const uint8_t* bytes, size_t size) {
  std::string out;
  char digits[3];
  for (size_t index = 0; index < size; ++index) {
    std::snprintf(digits, sizeof(digits), "%02x", bytes[index]);
    out += digits;
  }
  return out;
}

void SkipName(anet_micro_link::ByteReader* reader) {
  std::vector<uint8_t> name(reader->U8());
  reader->Bytes(name.data(), name.size());
}

const char* EndName(uint8_t end) {
  switch (end) {
    case ANET_CHAT_LINK_END_OF_TURN: return "end of turn";
    case ANET_CHAT_LINK_END_TOKEN_LIMIT: return "reply token limit";
    case ANET_CHAT_LINK_END_FULL_CONTEXT: return "full context";
    case ANET_CHAT_LINK_END_STOP_REQUEST: return "stop request";
    default: Fail("the reply record names an unknown end");
  }
}

// Sends one request and gives the frames it was answered with.
std::vector<SentFrame> Exchange(anet_chat_link* link, MemoryBoard* board, uint8_t type,
                                uint32_t sequence, const std::vector<uint8_t>& payload) {
  const std::vector<uint8_t> request = anet_chat_host::Request(type, sequence, payload);
  size_t consumed = 0;
  anet_chat_link_feed(link, request.data(), request.size(), &consumed);
  if (consumed != request.size()) {
    Fail("the service did not take the whole request");
  }
  std::vector<SentFrame> frames = board->TakeSent();
  for (const SentFrame& frame : frames) {
    if (frame.type == ANET_MICRO_LINK_ERROR) {
      anet_micro_link::ByteReader reader(frame.payload.data(), frame.payload.size());
      const uint16_t code = static_cast<uint16_t>(reader.U8() | (reader.U8() << 8));
      reader.U32();
      std::vector<uint8_t> message(reader.U8());
      reader.Bytes(message.data(), message.size());
      Fail("the service refused a request (code " + std::to_string(code) +
           "): " + std::string(message.begin(), message.end()));
    }
  }
  return frames;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string prompts_path;
  for (int index = 1; index + 1 < argc; index += 2) {
    if (std::strcmp(argv[index], "--model") == 0) {
      model_path = argv[index + 1];
    } else if (std::strcmp(argv[index], "--prompts") == 0) {
      prompts_path = argv[index + 1];
    } else {
      Fail(std::string("unknown option ") + argv[index]);
    }
  }
  if (model_path.empty() || prompts_path.empty() || argc != 5) {
    Fail("usage: anet-chat-host --model <model file> --prompts <file>");
  }
  const std::vector<uint8_t> model = anet_chat_host::ReadFile(model_path);
  uint8_t seed[32];
  for (size_t index = 0; index < sizeof(seed); ++index) {
    seed[index] = static_cast<uint8_t>(index + 1);
  }
  uint8_t signature[ANET_MICRO_SIGNATURE_BYTES];
  uint8_t device_key[ANET_MICRO_DEVICE_KEY_BYTES];
  anet_chat_host::SignModel(seed, model.data(), model.size(), signature, device_key);

  anet_chat_host::MemoryBoardOptions options;
  options.real_clock = true;
  MemoryBoard board(options);
  board.StoreModel(model.data(), model.size(), signature);
  const anet_chat_link_platform platform = board.Platform(device_key);
  void* storage = std::aligned_alloc(16, (anet_chat_link_size() + 15) / 16 * 16);
  anet_chat_link* link = anet_chat_link_start(storage, &platform);
  if (link == nullptr) {
    Fail("the service could not start");
  }
  uint32_t sequence = 1;
  Exchange(link, &board, ANET_MICRO_LINK_INFO, sequence++, {});

  std::ifstream prompts(prompts_path);
  if (!prompts) {
    Fail(prompts_path + " cannot be read");
  }
  std::string prompt;
  while (std::getline(prompts, prompt)) {
    if (prompt.empty()) {
      continue;
    }
    Exchange(link, &board, ANET_MICRO_LINK_CHAT_RESET, sequence++, {});
    const std::vector<SentFrame> frames =
        Exchange(link, &board, ANET_MICRO_LINK_CHAT, sequence++,
                 std::vector<uint8_t>(prompt.begin(), prompt.end()));
    std::vector<uint8_t> reply;
    bool recorded = false;
    for (const SentFrame& frame : frames) {
      if (frame.payload.empty() || recorded) {
        Fail("the reply's parts are out of order");
      }
      if (frame.payload[0] == 2) {
        continue;
      }
      if (frame.payload[0] == 0) {
        reply.insert(reply.end(), frame.payload.begin() + 1, frame.payload.end());
        continue;
      }
      recorded = true;
      anet_micro_link::ByteReader reader(frame.payload.data() + 1, frame.payload.size() - 1);
      SkipName(&reader);
      SkipName(&reader);
      uint8_t sha256[32];
      reader.Bytes(sha256, sizeof(sha256));
      const uint32_t prompt_tokens = reader.U32();
      const uint32_t reply_tokens = reader.U32();
      reader.U32();
      reader.U32();
      const uint32_t rate = reader.U32();
      const uint32_t context_used = reader.U32();
      const uint32_t context_size = reader.U32();
      const uint32_t dropped = reader.U32();
      const uint8_t end = reader.U8();
      const uint32_t fnv = reader.U32();
      if (reader.Failed() || !reader.AtEnd()) {
        Fail("the reply record does not decode");
      }
      std::printf(
          "{\"prompt\":%s,\"reply\":%s,\"reply_hex\":\"%s\",\"prompt_tokens\":%u,"
          "\"reply_tokens\":%u,\"tokens_per_second\":%.3f,\"context_used\":%u,"
          "\"context_size\":%u,\"dropped_turns\":%u,\"end\":\"%s\",\"history_fnv1a\":\"%08x\","
          "\"model_sha256\":\"%s\"}\n",
          JsonString(std::vector<uint8_t>(prompt.begin(), prompt.end())).c_str(),
          JsonString(reply).c_str(), Hex(reply.data(), reply.size()).c_str(), prompt_tokens,
          reply_tokens, rate / 1000.0, context_used, context_size, dropped, EndName(end), fnv,
          Hex(sha256, sizeof(sha256)).c_str());
      std::fflush(stdout);
    }
    if (!recorded) {
      Fail("a reply ended without its record");
    }
  }
  anet_chat_link_stop(link);
  std::free(storage);
  return 0;
}
