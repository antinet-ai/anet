// The record that names the active model slot and holds each slot's size, kind and signature
// (specs/0112, ES3-7). It is kept twice; a change writes the copy that does not hold the newest
// record, with the next generation, so a write cut short by a power loss leaves the other copy.
#ifndef ANET_MICRO_LINK_STATE_RECORD_H_
#define ANET_MICRO_LINK_STATE_RECORD_H_

#include <cstddef>
#include <cstdint>

#include "service.h"

namespace anet_micro_link {

constexpr uint8_t kNoSlot = 0xFF;

struct SlotRecord {
  bool present = false;
  uint8_t kind = 0;
  uint32_t size = 0;
  uint8_t signature[ANET_MICRO_SIGNATURE_BYTES] = {};
};

struct StateRecord {
  uint32_t generation = 0;
  uint8_t active_slot = kNoSlot;
  SlotRecord slots[ANET_MICRO_SLOT_COUNT];
};

// Where a firmware keeps the record's two copies, each ANET_MICRO_STATE_COPY_BYTES.
struct StateStorage {
  void* context;
  int (*read)(void* context, int copy, uint8_t* bytes);
  int (*write)(void* context, int copy, const uint8_t* bytes);
};

inline StateStorage StorageOf(const anet_micro_device_platform& platform) {
  return StateStorage{platform.context, platform.state_read, platform.state_write};
}

// Reads both copies and keeps the valid one with the higher generation; with neither valid, the
// record is empty (no active slot, no slot present) and *newest_copy is -1.
void ReadStateRecord(const StateStorage& storage, StateRecord* record, int* newest_copy);

// Writes record, with the generation after the newest copy's, into the other copy.
bool WriteStateRecord(const StateStorage& storage, StateRecord* record, int* newest_copy);

}  // namespace anet_micro_link

#endif  // ANET_MICRO_LINK_STATE_RECORD_H_
