// An in-memory board for the link's tests and fuzz target (specs/0112, ES3-6 to ES3-9): two model
// slots, two state copies, a clock that advances by one microsecond a read, and the test arena.
// Models are signed at run time with the fixture's test key (seed 1 to 32), whose agreement with
// anet-sign is shown by test_model_signature.cc.
#ifndef ANET_MICRO_TESTS_LINK_PLATFORM_H
#define ANET_MICRO_TESTS_LINK_PLATFORM_H

#include <cstddef>
#include <cstdint>

#include "link/service.h"

namespace anet_micro_test {

constexpr size_t kLinkSlotBytes = 320 * 1024;

struct LinkBoard {
  anet_micro_device_platform platform;
  uint32_t watch_begins;
  uint32_t watch_ends;
  uint64_t clock;
  int fail_next_state_write;
};

// Erases both slots and both state copies and fills `board` with a platform over them.
// internal_arena_size bytes of the test arena are the internal arena, the rest the external one.
void ResetLinkBoard(LinkBoard* board, size_t internal_arena_size);

// The slot's bytes, so a test can damage a stored model.
uint8_t* LinkSlotBytes(int slot);

// Signs model with the fixture key into signature.
void SignWithFixtureKey(const uint8_t* model, size_t size, uint8_t signature[64]);

}  // namespace anet_micro_test

#endif
