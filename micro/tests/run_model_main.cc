// anet_micro_run: runs one model on the host's kernels and prints its outputs, the reference a
// board's answers are compared with (specs/0112, ES3-17).
//
// Usage: anet_micro_run <model.tflite> <input file>
//
// The input file holds every input tensor's bytes in order. The output is one JSON object: the
// arena bytes used and, per output tensor, its type code and its bytes in hex.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "anet_micro.h"

namespace {

constexpr size_t kArenaBytes = 8 * 1024 * 1024;

bool ReadFile(const char* path, std::vector<uint8_t>* bytes) {
  std::FILE* file = std::fopen(path, "rb");
  if (file == nullptr) {
    return false;
  }
  uint8_t buffer[4096];
  size_t count = 0;
  while ((count = std::fread(buffer, 1, sizeof(buffer), file)) > 0) {
    bytes->insert(bytes->end(), buffer, buffer + count);
  }
  const bool failed = std::ferror(file) != 0;
  std::fclose(file);
  return !failed;
}

int Fail(const char* message, const char* detail) {
  std::fprintf(stderr, "anet_micro_run: %s%s\n", message, detail);
  return 1;
}

}  // namespace

int main(int argument_count, char** arguments) {
  if (argument_count != 3) {
    return Fail("usage: anet_micro_run <model.tflite> <input file>", "");
  }
  std::vector<uint8_t> file;
  std::vector<uint8_t> input;
  if (!ReadFile(arguments[1], &file)) {
    return Fail("could not read ", arguments[1]);
  }
  if (!ReadFile(arguments[2], &input)) {
    return Fail("could not read ", arguments[2]);
  }
  // The model is copied to an aligned buffer, as the loader requires.
  std::vector<uint64_t> model_storage((file.size() + 7) / 8 + 2);
  uint8_t* model_bytes = reinterpret_cast<uint8_t*>(model_storage.data());
  std::memcpy(model_bytes, file.data(), file.size());
  std::vector<uint64_t> arena_storage(kArenaBytes / 8);
  anet_micro_model* model = nullptr;
  anet_micro_failure failure;
  if (anet_micro_load(model_bytes, file.size(), reinterpret_cast<uint8_t*>(arena_storage.data()),
                      kArenaBytes, &model, &failure) != ANET_MICRO_OK) {
    return Fail("the model was refused", "");
  }
  size_t input_count = 0;
  size_t output_count = 0;
  size_t arena_used = 0;
  if (anet_micro_input_count(model, &input_count) != ANET_MICRO_OK ||
      anet_micro_output_count(model, &output_count) != ANET_MICRO_OK ||
      anet_micro_arena_used_bytes(model, &arena_used) != ANET_MICRO_OK) {
    return Fail("the model's tensors could not be read", "");
  }
  size_t offset = 0;
  for (size_t index = 0; index < input_count; ++index) {
    anet_micro_tensor_info info;
    if (anet_micro_input_info(model, index, &info) != ANET_MICRO_OK ||
        info.byte_size > input.size() - offset ||
        anet_micro_write_input(model, index, info.type, input.data() + offset, info.byte_size) !=
            ANET_MICRO_OK) {
      return Fail("the input does not match the model's inputs", "");
    }
    offset += info.byte_size;
  }
  if (offset != input.size()) {
    return Fail("the input is longer than the model's inputs", "");
  }
  anet_micro_digest digest;
  if (anet_micro_invoke(model, &digest) != ANET_MICRO_OK) {
    return Fail("the model failed while running", "");
  }
  std::printf("{\"arena_bytes\": %zu, \"outputs\": [", arena_used);
  for (size_t index = 0; index < output_count; ++index) {
    anet_micro_tensor_info info;
    if (anet_micro_output_info(model, index, &info) != ANET_MICRO_OK) {
      return Fail("an output could not be read", "");
    }
    std::vector<uint8_t> bytes(info.byte_size);
    if (anet_micro_read_output(model, index, info.type, bytes.data(), bytes.size()) !=
        ANET_MICRO_OK) {
      return Fail("an output could not be read", "");
    }
    std::printf("%s{\"type\": %d, \"hex\": \"", index == 0 ? "" : ", ", static_cast<int>(info.type));
    for (uint8_t byte : bytes) {
      std::printf("%02x", byte);
    }
    std::printf("\"}");
  }
  std::printf("]}\n");
  return anet_micro_unload(model) == ANET_MICRO_OK ? 0 : 1;
}
