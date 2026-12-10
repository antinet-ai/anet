#include "service_internal.h"

#include <cstdio>
#include <cstring>

namespace anet_micro_link {

uint32_t ElapsedMicroseconds(const anet_micro_device_platform& platform, uint64_t since) {
  const uint64_t elapsed = platform.now_microseconds(platform.context) - since;
  return elapsed > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(elapsed);
}

void Unload(anet_micro_device_service* service) {
  if (service->model != nullptr) {
    anet_micro_status unloaded = anet_micro_unload(service->model);
    (void)unloaded;
    service->model = nullptr;
  }
  service->serving = false;
  service->serving_arena = kArenaNone;
}

// Verifies the slot's signature and loads it; nothing of the slot reaches the runtime or the tree
// loader unless the signature verifies (ES3-6).
bool LoadSlot(anet_micro_device_service* service, int slot, Failure* failure) {
  const anet_micro_device_platform& platform = service->platform;
  const anet_micro_link::SlotRecord& record = service->state.slots[slot];
  if (!record.present) {
    *failure = {ANET_MICRO_LINK_ERROR_NO_MODEL, "the slot holds no model"};
    return false;
  }
  // A record the chat firmware wrote names a chat model, which this firmware does not run.
  if (record.kind != ANET_MICRO_MODEL_RUNTIME && record.kind != ANET_MICRO_MODEL_TREES) {
    service->slot_status[slot] = kRefused;
    *failure = {ANET_MICRO_LINK_ERROR_MODEL, "the slot holds a model this firmware does not run"};
    return false;
  }
  const uint64_t started = platform.now_microseconds(platform.context);
  const uint8_t* bytes = platform.slot_view(platform.context, slot, record.size);
  if (bytes == nullptr) {
    *failure = {ANET_MICRO_LINK_ERROR_STORAGE, "the slot could not be read"};
    return false;
  }
  anet_micro_verified_model verified;
  if (anet_micro_verify_model(bytes, record.size, record.signature, platform.device_key,
                              &verified) != ANET_MICRO_SIGNATURE_OK) {
    service->slot_status[slot] = kRefused;
    *failure = {ANET_MICRO_LINK_ERROR_SIGNATURE, "the model's signature does not verify"};
    return false;
  }
  service->slot_status[slot] = kVerified;
  anet_micro::Sha256(bytes, record.size, service->slot_sha256[slot]);
  if (record.kind == ANET_MICRO_MODEL_TREES) {
    const char* reason = nullptr;
    if (anet_micro_trees_load(bytes, record.size, &service->trees, &reason) !=
        ANET_MICRO_TREES_OK) {
      *failure = {ANET_MICRO_LINK_ERROR_MODEL, reason};
      return false;
    }
    service->serving_precision = service->trees.element_bits == 32
                                     ? static_cast<uint8_t>(ANET_MICRO_TYPE_FLOAT32)
                                     : static_cast<uint8_t>(ANET_MICRO_LINK_TYPE_FLOAT64);
    service->serving_arena = kArenaNone;
    service->serving_arena_used = 0;
  } else {
    // The internal RAM is tried first, because a model whose arena fits there runs faster than one
    // in external RAM; the arena it ends up in is part of the load record.
    anet_micro_failure load_failure;
    anet_micro_status status = anet_micro_load(bytes, record.size, platform.internal_arena,
                                               platform.internal_arena_size, &service->model,
                                               &load_failure);
    service->serving_arena = kArenaInternal;
    if (status == ANET_MICRO_ERROR_ARENA_TOO_SMALL && platform.external_arena != nullptr) {
      status = anet_micro_load(bytes, record.size, platform.external_arena,
                               platform.external_arena_size, &service->model, &load_failure);
      service->serving_arena = kArenaExternal;
    }
    if (status != ANET_MICRO_OK) {
      service->model = nullptr;
      service->serving_arena = kArenaNone;
      if (status == ANET_MICRO_ERROR_OPERATOR_UNAVAILABLE) {
        // The refusal names the operator and the list, so a site knows which firmware to build
        // (specs/0133 BDG-2).
        std::snprintf(service->failure_text, sizeof(service->failure_text),
                      "the board's operator list %s lacks %s", anet_micro_operator_list_name(),
                      load_failure.operator_name[0] != '\0' ? load_failure.operator_name
                                                             : "an operator the model needs");
        *failure = {ANET_MICRO_LINK_ERROR_MODEL, service->failure_text};
        return false;
      }
      *failure = {ANET_MICRO_LINK_ERROR_MODEL,
                  status == ANET_MICRO_ERROR_ARENA_TOO_SMALL
                      ? "the model needs a larger arena than the board has"
                      : "the runtime refused the model"};
      return false;
    }
    anet_micro_tensor_info first_input;
    if (anet_micro_arena_used_bytes(service->model, &service->serving_arena_used) !=
            ANET_MICRO_OK ||
        anet_micro_input_info(service->model, 0, &first_input) != ANET_MICRO_OK) {
      Unload(service);
      *failure = {ANET_MICRO_LINK_ERROR_MODEL, "the model has no input"};
      return false;
    }
    service->serving_precision = static_cast<uint8_t>(first_input.type);
  }
  service->serving = true;
  service->serving_slot = slot;
  service->serving_kind = record.kind;
  service->serving_load_microseconds = ElapsedMicroseconds(platform, started);
  return true;
}

void WriteRecordOrigin(const anet_micro_device_service* service, ByteWriter* writer) {
  writer->Name(service->platform.target_name);
  writer->Name(service->platform.kernels_name);
}

void WriteLoadRecord(const anet_micro_device_service* service, ByteWriter* writer) {
  WriteRecordOrigin(service, writer);
  writer->U8(static_cast<uint8_t>(service->serving_slot));
  writer->U8(service->serving_kind);
  writer->U8(service->serving_precision);
  writer->U8(service->serving_arena);
  writer->Bytes(service->slot_sha256[service->serving_slot], anet_micro::kSha256DigestBytes);
  writer->U32(static_cast<uint32_t>(service->serving_arena_used));
  writer->U32(service->serving_load_microseconds);
  writer->U32(service->state.slots[service->serving_slot].size);
}

namespace {

// Makes `slot` the served one, keeping the earlier model served when anything fails.
bool SwitchTo(anet_micro_device_service* service, int slot, Failure* failure) {
  const bool was_serving = service->serving;
  const int previous_slot = service->serving_slot;
  Unload(service);
  if (LoadSlot(service, slot, failure)) {
    StateRecord updated = service->state;
    updated.active_slot = static_cast<uint8_t>(slot);
    if (anet_micro_link::WriteStateRecord(StorageOf(service->platform), &updated,
                                          &service->newest_copy)) {
      service->state = updated;
      return true;
    }
    *failure = {ANET_MICRO_LINK_ERROR_STORAGE, "the state record could not be written"};
    Unload(service);
  }
  if (was_serving) {
    Failure reload_failure;
    if (!LoadSlot(service, previous_slot, &reload_failure)) {
      Unload(service);
    }
  }
  return false;
}

// The slot an upload erases, whose model is lost if the upload is cut off: the one not served while
// a model is served; while none is, the active slot, whose model did not load, so a verified model
// in the other slot stays for a rollback (specs/0144, LCF-28).
int UploadSlot(const anet_micro_device_service& service) {
  const uint8_t active = service.state.active_slot;
  if (active == kNoSlot) {
    return 0;
  }
  if (service.serving) {
    return active == 0 ? 1 : 0;
  }
  return active;
}

}  // namespace

bool HandlePutBegin(anet_micro_device_service* service, ByteReader* reader, Failure* failure,
                    ByteWriter* writer) {
  const uint8_t kind = reader->U8();
  const uint8_t zero[3] = {reader->U8(), reader->U8(), reader->U8()};
  const uint32_t size = reader->U32();
  uint8_t signature[ANET_MICRO_SIGNATURE_BYTES];
  reader->Bytes(signature, sizeof(signature));
  if (reader->Failed() || !reader->AtEnd() || kind > ANET_MICRO_MODEL_TREES || zero[0] != 0 ||
      zero[1] != 0 || zero[2] != 0 || size == 0 || size > service->platform.slot_capacity) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "the upload's kind or size is not acceptable"};
    return false;
  }
  const int slot = UploadSlot(*service);
  // The slot's old entry goes first, so the record never names bytes that are being erased.
  if (service->state.slots[slot].present) {
    StateRecord updated = service->state;
    updated.slots[slot] = anet_micro_link::SlotRecord{};
    if (!anet_micro_link::WriteStateRecord(StorageOf(service->platform), &updated,
                                           &service->newest_copy)) {
      *failure = {ANET_MICRO_LINK_ERROR_STORAGE, "the state record could not be written"};
      return false;
    }
    service->state = updated;
  }
  service->slot_status[slot] = kEmpty;
  if (service->platform.slot_erase(service->platform.context, slot, size) != 0) {
    service->uploading = false;
    *failure = {ANET_MICRO_LINK_ERROR_STORAGE, "the slot could not be erased"};
    return false;
  }
  service->uploading = true;
  service->upload_slot = slot;
  service->upload_kind = kind;
  service->upload_size = size;
  service->upload_written = 0;
  std::memcpy(service->upload_signature, signature, sizeof(signature));
  writer->U8(static_cast<uint8_t>(slot));
  return true;
}

bool HandlePutChunk(anet_micro_device_service* service, ByteReader* reader, Failure* failure,
                    ByteWriter* writer) {
  const uint32_t offset = reader->U32();
  size_t count = 0;
  const uint8_t* data = reader->Rest(&count);
  if (!service->uploading) {
    *failure = {ANET_MICRO_LINK_ERROR_NO_UPLOAD, "no upload has begun"};
    return false;
  }
  if (reader->Failed() || count == 0 || offset != service->upload_written ||
      count > service->upload_size - service->upload_written) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "the chunk is not the next part of the upload"};
    return false;
  }
  if (service->platform.slot_write(service->platform.context, service->upload_slot, offset, data,
                                   count) != 0) {
    service->uploading = false;
    *failure = {ANET_MICRO_LINK_ERROR_STORAGE, "the slot could not be written"};
    return false;
  }
  service->upload_written += static_cast<uint32_t>(count);
  writer->U32(service->upload_written);
  return true;
}

bool HandlePutEnd(anet_micro_device_service* service, ByteReader* reader, Failure* failure,
                  ByteWriter* writer) {
  if (!reader->AtEnd()) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "the upload's end carries a payload"};
    return false;
  }
  if (!service->uploading || service->upload_written != service->upload_size) {
    *failure = {ANET_MICRO_LINK_ERROR_NO_UPLOAD, "no complete upload is waiting"};
    return false;
  }
  service->uploading = false;
  const int slot = service->upload_slot;
  StateRecord before = service->state;
  anet_micro_link::SlotRecord& entry = service->state.slots[slot];
  entry.present = true;
  entry.kind = service->upload_kind;
  entry.size = service->upload_size;
  std::memcpy(entry.signature, service->upload_signature, sizeof(entry.signature));
  if (!SwitchTo(service, slot, failure)) {
    service->state = before;
    return false;
  }
  WriteLoadRecord(service, writer);
  return true;
}

bool HandleRollback(anet_micro_device_service* service, ByteReader* reader, Failure* failure,
                    ByteWriter* writer) {
  if (!reader->AtEnd()) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "a rollback carries no payload"};
    return false;
  }
  const int other = service->state.active_slot == 0 ? 1 : 0;
  if (service->state.active_slot == kNoSlot || !service->state.slots[other].present) {
    *failure = {ANET_MICRO_LINK_ERROR_NO_MODEL, "there is no earlier model to go back to"};
    return false;
  }
  if (!SwitchTo(service, other, failure)) {
    return false;
  }
  WriteLoadRecord(service, writer);
  return true;
}

}  // namespace anet_micro_link
