#include "link_platform.h"

#include <cstring>

#include "check.h"
#include "fixtures.h"
#include "monocypher-ed25519.h"
#include "monocypher.h"

namespace anet_micro_test {
namespace {

ANET_MICRO_LARGE_BUFFER alignas(16) uint8_t slots[ANET_MICRO_SLOT_COUNT][kLinkSlotBytes];
uint8_t state_copies[2][ANET_MICRO_STATE_COPY_BYTES];

constexpr uint8_t kFixtureSeed[32] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                                      12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                                      23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
constexpr char kDomain[] = "anet micro model v1\n";

LinkBoard* BoardOf(void* context) { return static_cast<LinkBoard*>(context); }

int SlotErase(void*, int slot, size_t size) {
  if (slot < 0 || slot >= ANET_MICRO_SLOT_COUNT || size > kLinkSlotBytes) {
    return 1;
  }
  std::memset(slots[slot], 0xFF, kLinkSlotBytes);
  return 0;
}

int SlotWrite(void*, int slot, size_t offset, const uint8_t* data, size_t size) {
  if (slot < 0 || slot >= ANET_MICRO_SLOT_COUNT || offset > kLinkSlotBytes ||
      size > kLinkSlotBytes - offset) {
    return 1;
  }
  std::memcpy(slots[slot] + offset, data, size);
  return 0;
}

const uint8_t* SlotView(void*, int slot, size_t size) {
  if (slot < 0 || slot >= ANET_MICRO_SLOT_COUNT || size > kLinkSlotBytes) {
    return nullptr;
  }
  return slots[slot];
}

int StateRead(void*, int copy, uint8_t* bytes) {
  std::memcpy(bytes, state_copies[copy], ANET_MICRO_STATE_COPY_BYTES);
  return 0;
}

int StateWrite(void* context, int copy, const uint8_t* bytes) {
  LinkBoard* board = BoardOf(context);
  if (board->fail_next_state_write != 0) {
    board->fail_next_state_write = 0;
    return 1;
  }
  std::memcpy(state_copies[copy], bytes, ANET_MICRO_STATE_COPY_BYTES);
  return 0;
}

uint64_t Now(void* context) { return ++BoardOf(context)->clock; }

void WatchBegin(void* context) { ++BoardOf(context)->watch_begins; }

void WatchEnd(void* context) { ++BoardOf(context)->watch_ends; }

void FixtureDeviceKey(uint8_t key[32]) {
  uint8_t seed[32];
  std::memcpy(seed, kFixtureSeed, sizeof(seed));
  uint8_t secret[64];
  crypto_ed25519_key_pair(secret, key, seed);
  crypto_wipe(secret, sizeof(secret));
}

}  // namespace

void ResetLinkBoard(LinkBoard* board, size_t internal_arena_size) {
  std::memset(slots, 0xFF, sizeof(slots));
  std::memset(state_copies, 0xFF, sizeof(state_copies));
  std::memset(board, 0, sizeof(*board));
  anet_micro_device_platform& platform = board->platform;
  platform.context = board;
  platform.slot_capacity = kLinkSlotBytes;
  platform.slot_erase = SlotErase;
  platform.slot_write = SlotWrite;
  platform.slot_view = SlotView;
  platform.state_read = StateRead;
  platform.state_write = StateWrite;
  platform.now_microseconds = Now;
  platform.watch_begin = WatchBegin;
  platform.watch_end = WatchEnd;
  platform.internal_arena = Arena();
  platform.internal_arena_size = internal_arena_size;
  platform.external_arena = Arena() + internal_arena_size;
  platform.external_arena_size = kArenaBytes - internal_arena_size;
  FixtureDeviceKey(platform.device_key);
  platform.target_name = "test";
  platform.kernels_name = "host";
  platform.firmware_name = "link tests";
}

uint8_t* LinkSlotBytes(int slot) { return slots[slot]; }

void SignWithFixtureKey(const uint8_t* model, size_t size, uint8_t signature[64]) {
  uint8_t seed[32];
  std::memcpy(seed, kFixtureSeed, sizeof(seed));
  uint8_t secret[64];
  uint8_t key[32];
  crypto_ed25519_key_pair(secret, key, seed);
  uint8_t message[sizeof(kDomain) - 1 + 64];
  std::memcpy(message, kDomain, sizeof(kDomain) - 1);
  crypto_sha512(message + sizeof(kDomain) - 1, model, size);
  crypto_ed25519_sign(signature, secret, message, sizeof(message));
  crypto_wipe(secret, sizeof(secret));
}

}  // namespace anet_micro_test
