// Runs the chat runtime directly on a model file, for the converter's checks (specs/0122, E32-9):
//
//   anet-chat-probe encode <model file>            text on stdin -> its token ids, one line
//   anet-chat-probe logits <model file> <id>...    the logits after each id, one line a position
//
// The model is read as it is, without a signature: the checks are of the runtime's arithmetic
// and tokenizer, and the board's signature check is E32-5's.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "anet_chat.h"
#include "anet_chat_tok.h"

namespace {

[[noreturn]] void Fail(const std::string& message) {
  std::fprintf(stderr, "anet-chat-probe: %s\n", message.c_str());
  std::exit(2);
}

struct LoadedModel {
  uint8_t* image = nullptr;
  anet_chat_model model{};
  anet_chat_tok tokenizer{};
};

void Load(const char* path, LoadedModel* loaded) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    Fail(std::string("cannot read ") + path);
  }
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)),
                                   std::istreambuf_iterator<char>());
  const size_t rounded = (bytes.size() + 63) / 64 * 64;
  loaded->image = static_cast<uint8_t*>(std::aligned_alloc(64, rounded));
  if (loaded->image == nullptr) {
    Fail("no memory for the model");
  }
  std::memcpy(loaded->image, bytes.data(), bytes.size());
  const int model = anet_chat_model_init(&loaded->model, loaded->image, bytes.size());
  if (model != 0) {
    Fail("the runtime refused the model (code " + std::to_string(model) + ")");
  }
  if (loaded->model.tok_blob == nullptr) {
    Fail("the model carries no tokenizer");
  }
  const int tokenizer =
      anet_chat_tok_init(&loaded->tokenizer, loaded->model.tok_blob, loaded->model.tok_len);
  if (tokenizer != 0) {
    Fail("the runtime refused the tokenizer (code " + std::to_string(tokenizer) + ")");
  }
}

int Encode(const LoadedModel& loaded) {
  const std::string text((std::istreambuf_iterator<char>(std::cin.rdbuf())),
                         std::istreambuf_iterator<char>());
  std::vector<uint16_t> ids(text.size() + 2);
  const int count = anet_chat_tok_encode(&loaded.tokenizer, text.data(), text.size(), ids.data(),
                                         static_cast<int>(ids.size()));
  if (count < 0) {
    Fail("the text could not be encoded");
  }
  for (int index = 0; index < count; ++index) {
    std::printf(index == 0 ? "%u" : " %u", static_cast<unsigned>(ids[index]));
  }
  std::printf("\n");
  return 0;
}

int Logits(const LoadedModel& loaded, int count, char** arguments) {
  anet_chat_state state{};
  if (anet_chat_state_alloc(&state, &loaded.model, loaded.model.h.seq_len) != 0) {
    Fail("no memory for the state");
  }
  if (count > loaded.model.h.seq_len) {
    Fail("more ids than the context holds");
  }
  for (int position = 0; position < count; ++position) {
    char* end = nullptr;
    const long id = std::strtol(arguments[position], &end, 10);
    if (end == arguments[position] || *end != '\0') {
      Fail(std::string("not a token id: ") + arguments[position]);
    }
    const int forwarded = anet_chat_forward(&loaded.model, &state, static_cast<int>(id), position);
    if (forwarded != 0) {
      Fail("the forward pass failed (code " + std::to_string(forwarded) + ")");
    }
    for (int token = 0; token < loaded.model.h.vocab; ++token) {
      std::printf(token == 0 ? "%.9g" : " %.9g", static_cast<double>(state.logits[token]));
    }
    std::printf("\n");
  }
  anet_chat_state_free(&state);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    Fail("usage: anet-chat-probe encode <model file> | logits <model file> <id>...");
  }
  LoadedModel loaded;
  Load(argv[2], &loaded);
  if (std::strcmp(argv[1], "encode") == 0 && argc == 3) {
    return Encode(loaded);
  }
  if (std::strcmp(argv[1], "logits") == 0 && argc > 3) {
    return Logits(loaded, argc - 3, argv + 3);
  }
  Fail(std::string("unknown command or arguments: ") + argv[1]);
}
