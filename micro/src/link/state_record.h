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

// Reads both copies and keeps the valid one with the higher generation; with neither valid, the
// record is empty (no active slot, no slot present) and *newest_copy is -1.
void ReadStateRecord(const anet_micro_device_platform& platform, StateRecord* record,
                     int* newest_copy);

// Writes record, with the generation after the newest copy's, into the other copy.
bool WriteStateRecord(const anet_micro_device_platform& platform, StateRecord* record,
                      int* newest_copy);

}  // namespace anet_micro_link

#endif  // ANET_MICRO_LINK_STATE_RECORD_H_
