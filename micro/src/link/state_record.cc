#include "state_record.h"

#include <cstring>

#include "bytes.h"

namespace anet_micro_link {
namespace {

constexpr uint8_t kMagic[4] = {'A', 'N', 'M', 'S'};
constexpr uint16_t kVersion = 1;
constexpr size_t kSlotBytes = 4 + 4 + ANET_MICRO_SIGNATURE_BYTES;
constexpr size_t kCoveredBytes = 16 + ANET_MICRO_SLOT_COUNT * kSlotBytes;

bool Decode(const uint8_t* bytes, StateRecord* record) {
  if (std::memcmp(bytes, kMagic, sizeof(kMagic)) != 0) {
    return false;
  }
  ByteReader crc_reader(bytes + kCoveredBytes, 4);
  if (crc_reader.U32() != anet_micro_link_crc32(bytes, kCoveredBytes)) {
    return false;
  }
  ByteReader reader(bytes + 4, kCoveredBytes - 4);
  const uint32_t version_and_zero = reader.U32();
  if (version_and_zero != kVersion) {
    return false;
  }
  record->generation = reader.U32();
  const uint32_t active_and_zero = reader.U32();
  record->active_slot = static_cast<uint8_t>(active_and_zero);
  if ((active_and_zero >> 8) != 0 ||
      (record->active_slot != kNoSlot && record->active_slot >= ANET_MICRO_SLOT_COUNT)) {
    return false;
  }
  for (SlotRecord& slot : record->slots) {
    const uint8_t present = reader.U8();
    slot.kind = reader.U8();
    const uint8_t zero_one = reader.U8();
    const uint8_t zero_two = reader.U8();
    slot.size = reader.U32();
    reader.Bytes(slot.signature, sizeof(slot.signature));
    if (present > 1 || zero_one != 0 || zero_two != 0 || slot.kind > ANET_MICRO_MODEL_TREES) {
      return false;
    }
    slot.present = present == 1;
  }
  if (record->active_slot != kNoSlot && !record->slots[record->active_slot].present) {
    return false;
  }
  return !reader.Failed() && reader.AtEnd();
}

void Encode(const StateRecord& record, uint8_t* bytes) {
  std::memset(bytes, 0, ANET_MICRO_STATE_COPY_BYTES);
  ByteWriter writer(bytes, kCoveredBytes);
  writer.Bytes(kMagic, sizeof(kMagic));
  writer.U32(kVersion);
  writer.U32(record.generation);
  writer.U32(record.active_slot);
  for (const SlotRecord& slot : record.slots) {
    writer.U8(slot.present ? 1 : 0);
    writer.U8(slot.kind);
    writer.U8(0);
    writer.U8(0);
    writer.U32(slot.size);
    writer.Bytes(slot.signature, sizeof(slot.signature));
  }
  ByteWriter crc_writer(bytes + kCoveredBytes, 4);
  crc_writer.U32(anet_micro_link_crc32(bytes, kCoveredBytes));
}

}  // namespace

void ReadStateRecord(const anet_micro_device_platform& platform, StateRecord* record,
                     int* newest_copy) {
  *record = StateRecord{};
  *newest_copy = -1;
  static uint8_t bytes[ANET_MICRO_STATE_COPY_BYTES];
  for (int copy = 0; copy < 2; ++copy) {
    StateRecord candidate;
    if (platform.state_read(platform.context, copy, bytes) != 0 || !Decode(bytes, &candidate)) {
      continue;
    }
    if (*newest_copy == -1 || candidate.generation > record->generation) {
      *record = candidate;
      *newest_copy = copy;
    }
  }
}

bool WriteStateRecord(const anet_micro_device_platform& platform, StateRecord* record,
                      int* newest_copy) {
  static uint8_t bytes[ANET_MICRO_STATE_COPY_BYTES];
  const int target_copy = *newest_copy == 0 ? 1 : 0;
  record->generation += 1;
  Encode(*record, bytes);
  if (platform.state_write(platform.context, target_copy, bytes) != 0) {
    record->generation -= 1;
    return false;
  }
  *newest_copy = target_copy;
  return true;
}

}  // namespace anet_micro_link
