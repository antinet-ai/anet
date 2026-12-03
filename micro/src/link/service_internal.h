// The service's state and the steps its requests share (specs/0112, ES3-6 to ES3-9). Private to
// micro/src/link.
#ifndef ANET_MICRO_LINK_SERVICE_INTERNAL_H_
#define ANET_MICRO_LINK_SERVICE_INTERNAL_H_

#include <cstddef>
#include <cstdint>

#include "anet_micro.h"
#include "anet_micro_trees.h"
#include "bytes.h"
#include "service.h"
#include "sha256.h"
#include "state_record.h"

namespace anet_micro_link {

constexpr uint8_t kArenaInternal = 0;
constexpr uint8_t kArenaExternal = 1;
constexpr uint8_t kArenaNone = 2;

enum SlotStatus : uint8_t { kEmpty = 0, kVerified = 1, kRefused = 2, kNotChecked = 3 };

struct Failure {
  uint16_t code;
  const char* message;
};

}  // namespace anet_micro_link

struct anet_micro_device_service {
  anet_micro_device_platform platform;
  anet_micro_link::StateRecord state;
  int newest_copy = -1;
  uint32_t last_sequence = 0;

  anet_micro_link_parser parser;
  alignas(16) uint8_t frame_buffer[ANET_MICRO_LINK_MAX_FRAME];
  alignas(16) uint8_t answer_payload[ANET_MICRO_LINK_MAX_PAYLOAD];
  alignas(16) uint8_t input_scratch[ANET_MICRO_LINK_MAX_PAYLOAD];
  // A tree's outputs and sums are computed here, aligned for their element type, and then copied
  // into the answer, where they follow names of any length.
  alignas(16) uint8_t output_scratch[ANET_MICRO_LINK_MAX_PAYLOAD];

  bool uploading = false;
  int upload_slot = 0;
  uint8_t upload_kind = 0;
  uint32_t upload_size = 0;
  uint32_t upload_written = 0;
  uint8_t upload_signature[ANET_MICRO_SIGNATURE_BYTES] = {};

  // Holds a refusal's text when it names something only known at run time, such as a missing
  // operator.
  char failure_text[96] = {};

  bool serving = false;
  int serving_slot = 0;
  uint8_t serving_kind = 0;
  uint8_t serving_precision = 0;
  uint8_t serving_arena = anet_micro_link::kArenaNone;
  size_t serving_arena_used = 0;
  uint32_t serving_load_microseconds = 0;
  anet_micro_model* model = nullptr;
  anet_micro_trees_model trees{};

  uint8_t slot_status[ANET_MICRO_SLOT_COUNT] = {anet_micro_link::kEmpty, anet_micro_link::kEmpty};
  uint8_t slot_sha256[ANET_MICRO_SLOT_COUNT][anet_micro::kSha256DigestBytes] = {};
};

namespace anet_micro_link {

uint32_t ElapsedMicroseconds(const anet_micro_device_platform& platform, uint64_t since);
void Unload(anet_micro_device_service* service);
bool LoadSlot(anet_micro_device_service* service, int slot, Failure* failure);
void WriteRecordOrigin(const anet_micro_device_service* service, ByteWriter* writer);
void WriteLoadRecord(const anet_micro_device_service* service, ByteWriter* writer);
bool HandlePutBegin(anet_micro_device_service* service, ByteReader* reader, Failure* failure,
                    ByteWriter* writer);
bool HandlePutChunk(anet_micro_device_service* service, ByteReader* reader, Failure* failure,
                    ByteWriter* writer);
bool HandlePutEnd(anet_micro_device_service* service, ByteReader* reader, Failure* failure,
                  ByteWriter* writer);
bool HandleRollback(anet_micro_device_service* service, ByteReader* reader, Failure* failure,
                    ByteWriter* writer);

}  // namespace anet_micro_link

#endif  // ANET_MICRO_LINK_SERVICE_INTERNAL_H_
