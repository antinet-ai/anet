// Runs every file named in a list as one fuzz input and prints, per file, the load and invoke
// statuses and a digest of the outputs. The same list run on the host and on the device must
// print the same lines (specs/0076, FUP-11 and FUP-12).
//
// Host: anet_micro_replay <list file>. Device: the list is replay-inputs.txt in the directory
// QEMU runs in, read through semihosting. A file larger than the buffer reports its size and is
// not run, as the fuzz target does not run it. Exit status 0 when no input gave an unexpected
// status or wrote outside a buffer, 1 otherwise, 2 when a file cannot be read.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "run_input.h"

namespace {

constexpr size_t kLargestListBytes = 512 * 1024;
constexpr size_t kLargestPathBytes = 512;

char list_text[kLargestListBytes + 1];
alignas(16) uint8_t file_bytes[anet_micro_replay::kLargestModelBytes + 1];

}  // namespace

#if defined(ANET_MICRO_DEVICE)
extern "C" void anet_device_write(const char* text);
extern "C" int anet_device_read_file(const char* path, uint8_t* buffer, size_t capacity,
                                     size_t* size);

namespace {
void Write(const char* text) { anet_device_write(text); }

bool ReadWholeFile(const char* path, uint8_t* buffer, size_t capacity, size_t* size) {
  return anet_device_read_file(path, buffer, capacity, size) == 0;
}

const char* ListPath(int, char**) { return "replay-inputs.txt"; }
}  // namespace
#else
namespace {
void Write(const char* text) { std::fputs(text, stdout); }

bool ReadWholeFile(const char* path, uint8_t* buffer, size_t capacity, size_t* size) {
  std::FILE* file = std::fopen(path, "rb");
  if (file == nullptr) {
    return false;
  }
  bool read = std::fseek(file, 0, SEEK_END) == 0;
  const long length = read ? std::ftell(file) : -1;
  read = length >= 0 && std::fseek(file, 0, SEEK_SET) == 0;
  if (read) {
    *size = static_cast<size_t>(length);
    read = *size > capacity || std::fread(buffer, 1, *size, file) == *size;
  }
  std::fclose(file);
  return read;
}

const char* ListPath(int argument_count, char** arguments) {
  return argument_count == 2 ? arguments[1] : nullptr;
}
}  // namespace
#endif

namespace {

void WriteHex(const uint8_t* bytes, size_t size) {
  static const char kDigits[] = "0123456789abcdef";
  char text[2 * anet_micro_replay::kDigestBytes + 1];
  for (size_t index = 0; index < size; ++index) {
    text[2 * index] = kDigits[bytes[index] >> 4];
    text[2 * index + 1] = kDigits[bytes[index] & 0x0F];
  }
  text[2 * size] = '\0';
  Write(text);
}

bool ResultsMatch(const anet_micro_replay::InputResult& first,
                  const anet_micro_replay::InputResult& second) {
  return first.load_status == second.load_status && first.invoked == second.invoked &&
         first.invoke_status == second.invoke_status &&
         first.output_count == second.output_count &&
         std::memcmp(first.outputs_digest, second.outputs_digest,
                     anet_micro_replay::kDigestBytes) == 0;
}

void WriteResult(const char* path, size_t size, const anet_micro_replay::InputResult& result,
                 bool arena_dependent) {
  static char line[kLargestPathBytes + 128];
  if (!anet_micro_replay::IsAnInput(size)) {
    std::snprintf(line, sizeof(line), "%s size=%u not-an-input\n", path,
                  static_cast<unsigned>(size));
    Write(line);
    return;
  }
  std::snprintf(line, sizeof(line), "%s load=%d", path, static_cast<int>(result.load_status));
  Write(line);
  if (result.invoked) {
    std::snprintf(line, sizeof(line), " invoke=%d", static_cast<int>(result.invoke_status));
    Write(line);
  }
  if (result.invoked && result.invoke_status == ANET_MICRO_OK) {
    std::snprintf(line, sizeof(line), " outputs=%u digest=",
                  static_cast<unsigned>(result.output_count));
    Write(line);
    WriteHex(result.outputs_digest, anet_micro_replay::kDigestBytes);
  }
  if (result.unexpected_status) {
    Write(" UNEXPECTED-STATUS");
  }
  if (result.guard_written) {
    Write(" GUARD-WRITTEN");
  }
  if (arena_dependent) {
    Write(" ARENA-DEPENDENT");
  }
  Write("\n");
}

}  // namespace

int main(int argument_count, char** arguments) {
  const char* list_path = ListPath(argument_count, arguments);
  size_t list_size = 0;
  if (list_path == nullptr ||
      !ReadWholeFile(list_path, reinterpret_cast<uint8_t*>(list_text), kLargestListBytes,
                     &list_size) ||
      list_size > kLargestListBytes) {
    Write("replay: cannot read the list of inputs\n");
    return 2;
  }
  list_text[list_size] = '\0';

  size_t replayed = 0;
  size_t failed = 0;
  char* line = list_text;
  while (*line != '\0') {
    char* end = std::strchr(line, '\n');
    if (end != nullptr) {
      *end = '\0';
    }
    if (*line != '\0') {
      if (std::strlen(line) >= kLargestPathBytes) {
        Write("replay: a path in the list is too long\n");
        return 2;
      }
      size_t size = 0;
      if (!ReadWholeFile(line, file_bytes, sizeof(file_bytes), &size)) {
        Write("replay: cannot read ");
        Write(line);
        Write("\n");
        return 2;
      }
      anet_micro_replay::InputResult result = {};
      bool arena_dependent = false;
      if (anet_micro_replay::IsAnInput(size)) {
        result = anet_micro_replay::RunInput(file_bytes, size, /*digest_outputs=*/true,
                                             anet_micro_replay::kArenaFill);
        const anet_micro_replay::InputResult other_fill = anet_micro_replay::RunInput(
            file_bytes, size, /*digest_outputs=*/true, anet_micro_replay::kOtherArenaFill);
        arena_dependent = !ResultsMatch(result, other_fill);
        result.unexpected_status = result.unexpected_status || other_fill.unexpected_status;
        result.guard_written = result.guard_written || other_fill.guard_written;
      }
      WriteResult(line, size, result, arena_dependent);
      ++replayed;
      if (result.unexpected_status || result.guard_written || arena_dependent) {
        ++failed;
      }
    }
    if (end == nullptr) {
      break;
    }
    line = end + 1;
  }
  static char summary[96];
  std::snprintf(summary, sizeof(summary), "replayed %u inputs, %u failed\n",
                static_cast<unsigned>(replayed), static_cast<unsigned>(failed));
  Write(summary);
  return failed == 0 ? 0 : 1;
}
