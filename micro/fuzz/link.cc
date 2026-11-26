// libFuzzer entry point for the device side of the serial link (specs/0112, ES3-8). The first byte
// picks how the rest is used:
//   even: raw bytes fed to the service as they would arrive on the port, in pieces whose sizes
//         come from the input, so damaged, partial and out-of-sequence frames all reach it;
//   odd:  a model upload: the second byte picks the kind, the next bytes up to the first 0xFF
//         0xFF pair are the model, signed here with the test key so the signature passes and the
//         runtime or tree loader reads the fuzzed bytes, and what follows is an inference input,
//         then a rollback, a restart of the service and the same inference again.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "link/frames.h"
#include "link/service.h"
#include "monocypher-ed25519.h"
#include "monocypher.h"

namespace {

constexpr size_t kSlotBytes = 256 * 1024;
constexpr size_t kInternalArena = 32 * 1024;
constexpr size_t kExternalArena = 256 * 1024;
constexpr uint8_t kSeed[32] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
                               17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32};

alignas(16) uint8_t slots[2][kSlotBytes];
uint8_t states[2][ANET_MICRO_STATE_COPY_BYTES];
alignas(16) uint8_t internal_arena[kInternalArena];
alignas(16) uint8_t external_arena[kExternalArena];
alignas(16) uint8_t service_storage[256 * 1024];
uint8_t answer[ANET_MICRO_LINK_MAX_FRAME];
uint64_t clock_now = 0;

int Erase(void*, int slot, size_t size) {
  if (size > kSlotBytes) return 1;
  std::memset(slots[slot], 0xFF, kSlotBytes);
  return 0;
}
int Write(void*, int slot, size_t offset, const uint8_t* data, size_t size) {
  if (offset > kSlotBytes || size > kSlotBytes - offset) return 1;
  std::memcpy(slots[slot] + offset, data, size);
  return 0;
}
const uint8_t* View(void*, int slot, size_t size) { return size > kSlotBytes ? nullptr : slots[slot]; }
int StateRead(void*, int copy, uint8_t* bytes) {
  std::memcpy(bytes, states[copy], ANET_MICRO_STATE_COPY_BYTES);
  return 0;
}
int StateWrite(void*, int copy, const uint8_t* bytes) {
  std::memcpy(states[copy], bytes, ANET_MICRO_STATE_COPY_BYTES);
  return 0;
}
uint64_t Now(void*) { return ++clock_now; }
void Watch(void*) {}

void Sign(const uint8_t* model, size_t size, uint8_t signature[64], uint8_t key[32]) {
  uint8_t seed[32];
  std::memcpy(seed, kSeed, sizeof(seed));
  uint8_t secret[64];
  crypto_ed25519_key_pair(secret, key, seed);
  static const char kDomain[] = "anet micro model v1\n";
  uint8_t message[sizeof(kDomain) - 1 + 64];
  std::memcpy(message, kDomain, sizeof(kDomain) - 1);
  crypto_sha512(message + sizeof(kDomain) - 1, model, size);
  crypto_ed25519_sign(signature, secret, message, sizeof(message));
}

anet_micro_device_platform MakePlatform() {
  anet_micro_device_platform platform{};
  platform.slot_capacity = kSlotBytes;
  platform.slot_erase = Erase;
  platform.slot_write = Write;
  platform.slot_view = View;
  platform.state_read = StateRead;
  platform.state_write = StateWrite;
  platform.now_microseconds = Now;
  platform.watch_begin = Watch;
  platform.watch_end = Watch;
  platform.internal_arena = internal_arena;
  platform.internal_arena_size = kInternalArena;
  platform.external_arena = external_arena;
  platform.external_arena_size = kExternalArena;
  uint8_t unused_signature[64];
  Sign(reinterpret_cast<const uint8_t*>(""), 0, unused_signature, platform.device_key);
  platform.target_name = "fuzz";
  platform.kernels_name = "host";
  platform.firmware_name = "link fuzz";
  return platform;
}

void Feed(anet_micro_device_service* service, const uint8_t* data, size_t size) {
  size_t offset = 0;
  while (offset < size) {
    size_t consumed = 0;
    size_t answer_size = 0;
    anet_micro_device_service_feed(service, data + offset, size - offset, &consumed, answer,
                                   sizeof(answer), &answer_size);
    if (consumed == 0) {
      __builtin_trap();
    }
    offset += consumed;
  }
}

void Send(anet_micro_device_service* service, uint8_t type, uint32_t* sequence,
          const uint8_t* payload, size_t size) {
  static uint8_t frame[ANET_MICRO_LINK_MAX_FRAME];
  const size_t frame_size = anet_micro_link_encode(type, ++*sequence, payload, size, frame, sizeof(frame));
  if (frame_size > 0) {
    Feed(service, frame, frame_size);
  }
}

void Upload(anet_micro_device_service* service, uint32_t* sequence, uint8_t kind,
            const uint8_t* model, size_t size, const uint8_t key[32]) {
  std::vector<uint8_t> begin(72, 0);
  begin[0] = kind;
  const uint32_t size32 = static_cast<uint32_t>(size);
  std::memcpy(begin.data() + 4, &size32, 4);
  uint8_t signer_key[32];
  Sign(model, size, begin.data() + 8, signer_key);
  if (std::memcmp(signer_key, key, 32) != 0) {
    __builtin_trap();
  }
  Send(service, ANET_MICRO_LINK_PUT_BEGIN, sequence, begin.data(), begin.size());
  std::vector<uint8_t> chunk(4 + 4096);
  for (size_t offset = 0; offset < size; offset += 4096) {
    const size_t count = size - offset < 4096 ? size - offset : 4096;
    const uint32_t offset32 = static_cast<uint32_t>(offset);
    std::memcpy(chunk.data(), &offset32, 4);
    std::memcpy(chunk.data() + 4, model + offset, count);
    Send(service, ANET_MICRO_LINK_PUT_CHUNK, sequence, chunk.data(), 4 + count);
  }
  Send(service, ANET_MICRO_LINK_PUT_END, sequence, nullptr, 0);
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size < 2 || size > 200 * 1024) {
    return -1;
  }
  std::memset(slots, 0xFF, sizeof(slots));
  std::memset(states, 0xFF, sizeof(states));
  const anet_micro_device_platform platform = MakePlatform();
  anet_micro_device_service* service = anet_micro_device_service_start(service_storage, &platform);
  if (service == nullptr || anet_micro_device_service_size() > sizeof(service_storage)) {
    __builtin_trap();
  }
  if (data[0] % 2 == 0) {
    size_t offset = 1;
    while (offset < size) {
      const size_t piece = 1 + data[offset] % 64;
      const size_t count = piece < size - offset ? piece : size - offset;
      Feed(service, data + offset, count);
      offset += count;
    }
    return 0;
  }
  const uint8_t kind = data[1] % 2;
  size_t model_end = 2;
  while (model_end + 1 < size && !(data[model_end] == 0xFF && data[model_end + 1] == 0xFF)) {
    ++model_end;
  }
  if (model_end == 2) {
    return 0;
  }
  // The loaders need the model aligned, as a slot is.
  std::vector<uint8_t> model(data + 2, data + model_end);
  uint32_t sequence = 0;
  Upload(service, &sequence, kind, model.data(), model.size(), platform.device_key);
  const size_t input_start = model_end + 2 < size ? model_end + 2 : size;
  Send(service, ANET_MICRO_LINK_INFER, &sequence, data + input_start, size - input_start);
  Send(service, ANET_MICRO_LINK_ROLLBACK, &sequence, nullptr, 0);
  Send(service, ANET_MICRO_LINK_INFO, &sequence, nullptr, 0);
  service = anet_micro_device_service_start(service_storage, &platform);
  sequence = 0;
  Send(service, ANET_MICRO_LINK_INFER, &sequence, data + input_start, size - input_start);
  return 0;
}
