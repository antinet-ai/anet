#include <cstring>
#include <new>

#include "service_internal.h"

namespace anet_micro_link {
namespace {

// Version 5 adds the largest request payload, the arena bytes and the operator list to version 1
// (specs/0133 BDG-7); the chat firmware's records are versions 2 to 4.
constexpr uint16_t kInfoVersion = 5;

bool HandleInfo(anet_micro_device_service* service, ByteReader* reader, Failure* failure,
                ByteWriter* writer) {
  if (!reader->AtEnd()) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "an information request carries no payload"};
    return false;
  }
  const anet_micro_device_platform& platform = service->platform;
  writer->U16(kInfoVersion);
  writer->Name(platform.target_name);
  writer->Name(platform.kernels_name);
  writer->Name(platform.firmware_name);
  writer->U32(platform.reset_reason);
  writer->U8(platform.reset_was_watchdog);
  writer->U8(service->state.active_slot);
  writer->U8(service->serving ? 1 : 0);
  for (int slot = 0; slot < ANET_MICRO_SLOT_COUNT; ++slot) {
    const SlotRecord& record = service->state.slots[slot];
    writer->U8(record.present ? service->slot_status[slot] : static_cast<uint8_t>(kEmpty));
    writer->U8(record.kind);
    writer->U32(record.present ? record.size : 0);
    writer->Bytes(service->slot_sha256[slot], anet_micro::kSha256DigestBytes);
  }
  writer->U32(static_cast<uint32_t>(platform.internal_arena_size));
  writer->U32(static_cast<uint32_t>(platform.external_arena_size));
  writer->U32(ANET_MICRO_LINK_MAX_PAYLOAD - 4);
  writer->Bytes(platform.device_key, sizeof(platform.device_key));
  writer->U32(ANET_MICRO_LINK_MAX_PAYLOAD);
  writer->U32(static_cast<uint32_t>(platform.internal_arena_size + platform.external_arena_size));
  writer->Name(anet_micro_operator_list_name());
  writer->Bytes(anet_micro_operator_list_digest(), ANET_MICRO_OPERATOR_LIST_DIGEST_BYTES);
  return true;
}

bool InferWithRuntime(anet_micro_device_service* service, const uint8_t* input, size_t input_size,
                      Failure* failure, ByteWriter* writer) {
  anet_micro_model* model = service->model;
  size_t input_count = 0;
  size_t output_count = 0;
  if (anet_micro_input_count(model, &input_count) != ANET_MICRO_OK ||
      anet_micro_output_count(model, &output_count) != ANET_MICRO_OK) {
    *failure = {ANET_MICRO_LINK_ERROR_INFERENCE, "the model's tensors could not be read"};
    return false;
  }
  size_t offset = 0;
  for (size_t index = 0; index < input_count; ++index) {
    anet_micro_tensor_info info;
    if (anet_micro_input_info(model, index, &info) != ANET_MICRO_OK ||
        info.byte_size > input_size - offset ||
        anet_micro_write_input(model, index, info.type, input + offset, info.byte_size) !=
            ANET_MICRO_OK) {
      *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "the inputs do not match the model's tensors"};
      return false;
    }
    offset += info.byte_size;
  }
  if (offset != input_size) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "the inputs do not match the model's tensors"};
    return false;
  }
  const anet_micro_device_platform& platform = service->platform;
  anet_micro_digest digest;
  const uint64_t started = platform.now_microseconds(platform.context);
  platform.watch_begin(platform.context);
  const anet_micro_status invoked = anet_micro_invoke(model, &digest);
  platform.watch_end(platform.context);
  const uint32_t elapsed = ElapsedMicroseconds(platform, started);
  if (invoked != ANET_MICRO_OK) {
    *failure = {ANET_MICRO_LINK_ERROR_INFERENCE, "the model failed while running"};
    return false;
  }
  WriteRecordOrigin(service, writer);
  writer->Bytes(digest.bytes, sizeof(digest.bytes));
  writer->U8(static_cast<uint8_t>(service->serving_slot));
  writer->U8(service->serving_precision);
  writer->U32(elapsed);
  writer->U32(static_cast<uint32_t>(output_count));
  for (size_t index = 0; index < output_count; ++index) {
    anet_micro_tensor_info info;
    if (anet_micro_output_info(model, index, &info) != ANET_MICRO_OK) {
      *failure = {ANET_MICRO_LINK_ERROR_INFERENCE, "the model's outputs could not be read"};
      return false;
    }
    writer->U8(static_cast<uint8_t>(info.type));
    writer->U32(static_cast<uint32_t>(info.byte_size));
    uint8_t* bytes = writer->Reserve(info.byte_size);
    if (bytes == nullptr) {
      *failure = {ANET_MICRO_LINK_ERROR_ANSWER_TOO_LARGE, "the outputs do not fit in one answer"};
      return false;
    }
    if (anet_micro_read_output(model, index, info.type, bytes, info.byte_size) != ANET_MICRO_OK) {
      *failure = {ANET_MICRO_LINK_ERROR_INFERENCE, "the model's outputs could not be read"};
      return false;
    }
  }
  return true;
}

bool InferWithTrees(anet_micro_device_service* service, const uint8_t* input, size_t input_size,
                    Failure* failure, ByteWriter* writer) {
  const anet_micro_trees_model& trees = service->trees;
  const size_t element_bytes = trees.element_bits / 8;
  const size_t outputs = anet_micro_trees_output_count(&trees);
  if (input_size != size_t{trees.feature_count} * element_bytes) {
    *failure = {ANET_MICRO_LINK_ERROR_PAYLOAD, "the inputs are not one row of the model's features"};
    return false;
  }
  // The frame's payload is aligned to 4 bytes only; doubles are read from an aligned copy.
  std::memcpy(service->input_scratch, input, input_size);
  WriteRecordOrigin(service, writer);
  writer->Bytes(service->slot_sha256[service->serving_slot], anet_micro::kSha256DigestBytes);
  writer->U8(static_cast<uint8_t>(service->serving_slot));
  writer->U8(service->serving_precision);
  uint8_t* elapsed_at = writer->Reserve(4);
  writer->U32(2);
  const uint8_t type = service->serving_precision;
  writer->U8(type);
  writer->U32(static_cast<uint32_t>(outputs * element_bytes));
  uint8_t* output = writer->Reserve(outputs * element_bytes);
  writer->U8(type);
  writer->U32(static_cast<uint32_t>(outputs * element_bytes));
  uint8_t* raw = writer->Reserve(outputs * element_bytes);
  if (elapsed_at == nullptr || output == nullptr || raw == nullptr) {
    *failure = {ANET_MICRO_LINK_ERROR_ANSWER_TOO_LARGE, "the outputs do not fit in one answer"};
    return false;
  }
  const size_t output_bytes = outputs * element_bytes;
  if (2 * output_bytes > sizeof(service->output_scratch)) {
    *failure = {ANET_MICRO_LINK_ERROR_ANSWER_TOO_LARGE, "the outputs do not fit in one answer"};
    return false;
  }
  uint8_t* aligned_output = service->output_scratch;
  uint8_t* aligned_raw = service->output_scratch + output_bytes;
  const anet_micro_device_platform& platform = service->platform;
  const uint64_t started = platform.now_microseconds(platform.context);
  platform.watch_begin(platform.context);
  anet_micro_trees_status status;
  if (trees.element_bits == 32) {
    status = anet_micro_trees_predict_f32(
        &trees, reinterpret_cast<const float*>(service->input_scratch), trees.feature_count,
        reinterpret_cast<float*>(aligned_output), outputs, reinterpret_cast<float*>(aligned_raw));
  } else {
    status = anet_micro_trees_predict_f64(
        &trees, reinterpret_cast<const double*>(service->input_scratch), trees.feature_count,
        reinterpret_cast<double*>(aligned_output), outputs,
        reinterpret_cast<double*>(aligned_raw));
  }
  platform.watch_end(platform.context);
  ByteWriter elapsed_writer(elapsed_at, 4);
  elapsed_writer.U32(ElapsedMicroseconds(platform, started));
  if (status != ANET_MICRO_TREES_OK) {
    *failure = {ANET_MICRO_LINK_ERROR_INFERENCE, "the tree model could not predict"};
    return false;
  }
  std::memcpy(output, aligned_output, output_bytes);
  std::memcpy(raw, aligned_raw, output_bytes);
  return true;
}

bool HandleInfer(anet_micro_device_service* service, ByteReader* reader, Failure* failure,
                 ByteWriter* writer) {
  size_t input_size = 0;
  const uint8_t* input = reader->Rest(&input_size);
  if (!service->serving) {
    *failure = {ANET_MICRO_LINK_ERROR_NO_MODEL, "no model is served"};
    return false;
  }
  if (service->serving_kind == ANET_MICRO_MODEL_TREES) {
    return InferWithTrees(service, input, input_size, failure, writer);
  }
  return InferWithRuntime(service, input, input_size, failure, writer);
}

using Handler = bool (*)(anet_micro_device_service*, ByteReader*, Failure*, ByteWriter*);

Handler HandlerFor(uint8_t type) {
  switch (type) {
    case ANET_MICRO_LINK_INFO: return HandleInfo;
    case ANET_MICRO_LINK_PUT_BEGIN: return HandlePutBegin;
    case ANET_MICRO_LINK_PUT_CHUNK: return HandlePutChunk;
    case ANET_MICRO_LINK_PUT_END: return HandlePutEnd;
    case ANET_MICRO_LINK_INFER: return HandleInfer;
    case ANET_MICRO_LINK_ROLLBACK: return HandleRollback;
    default: return nullptr;
  }
}

size_t EncodeError(anet_micro_device_service* service, uint32_t sequence, const Failure& failure,
                   uint8_t* answer, size_t answer_capacity) {
  ByteWriter writer(service->answer_payload, sizeof(service->answer_payload));
  writer.U16(failure.code);
  writer.U32(service->last_sequence + 1);
  writer.Name(failure.message);
  return anet_micro_link_encode(ANET_MICRO_LINK_ERROR, sequence, service->answer_payload,
                                writer.Size(), answer, answer_capacity);
}

size_t Answer(anet_micro_device_service* service, const anet_micro_link_frame& frame,
              uint8_t* answer, size_t answer_capacity) {
  if (frame.sequence != service->last_sequence + 1) {
    return EncodeError(service, frame.sequence,
                       {ANET_MICRO_LINK_ERROR_SEQUENCE, "the request is out of sequence"}, answer,
                       answer_capacity);
  }
  const Handler handler = HandlerFor(frame.type);
  if (handler == nullptr) {
    return EncodeError(service, frame.sequence,
                       {ANET_MICRO_LINK_ERROR_UNKNOWN_REQUEST, "the request type is unknown"},
                       answer, answer_capacity);
  }
  // The request is accepted: whatever its handler answers, the next one follows it.
  service->last_sequence = frame.sequence;
  ByteReader reader(frame.payload, frame.payload_size);
  ByteWriter writer(service->answer_payload, sizeof(service->answer_payload));
  Failure failure{0, nullptr};
  if (!handler(service, &reader, &failure, &writer)) {
    return EncodeError(service, frame.sequence, failure, answer, answer_capacity);
  }
  if (writer.Failed()) {
    return EncodeError(service, frame.sequence,
                       {ANET_MICRO_LINK_ERROR_ANSWER_TOO_LARGE, "the answer does not fit"},
                       answer, answer_capacity);
  }
  return anet_micro_link_encode(anet_micro_link_answer_type(frame.type),
                                frame.sequence, service->answer_payload, writer.Size(), answer,
                                answer_capacity);
}

}  // namespace
}  // namespace anet_micro_link

extern "C" size_t anet_micro_device_service_size(void) {
  return sizeof(anet_micro_device_service);
}

extern "C" anet_micro_device_service* anet_micro_device_service_start(
    void* storage, const anet_micro_device_platform* platform) {
  if (storage == nullptr || platform == nullptr ||
      reinterpret_cast<uintptr_t>(storage) % 16 != 0) {
    return nullptr;
  }
  auto* service = new (storage) anet_micro_device_service();
  service->platform = *platform;
  anet_micro_link_parser_init(&service->parser, service->frame_buffer);
  anet_micro_link::ReadStateRecord(anet_micro_link::StorageOf(service->platform), &service->state,
                                   &service->newest_copy);
  for (int slot = 0; slot < ANET_MICRO_SLOT_COUNT; ++slot) {
    service->slot_status[slot] = service->state.slots[slot].present
                                     ? static_cast<uint8_t>(anet_micro_link::kNotChecked)
                                     : static_cast<uint8_t>(anet_micro_link::kEmpty);
  }
  if (service->state.active_slot != anet_micro_link::kNoSlot) {
    anet_micro_link::Failure failure;
    if (!anet_micro_link::LoadSlot(service, service->state.active_slot, &failure)) {
      anet_micro_link::Unload(service);
    }
  }
  return service;
}

extern "C" void anet_micro_device_service_feed(anet_micro_device_service* service,
                                               const uint8_t* data, size_t size, size_t* consumed,
                                               uint8_t* answer, size_t answer_capacity,
                                               size_t* answer_size) {
  *answer_size = 0;
  *consumed = 0;
  while (*consumed < size) {
    size_t used = 0;
    anet_micro_link_frame frame;
    const anet_micro_link_parse_status status = anet_micro_link_parse(
        &service->parser, data + *consumed, size - *consumed, &used, &frame);
    *consumed += used;
    if (status == ANET_MICRO_LINK_PARSE_PENDING || status == ANET_MICRO_LINK_PARSE_BAD_MAGIC) {
      continue;
    }
    if (status == ANET_MICRO_LINK_PARSE_FRAME) {
      *answer_size = anet_micro_link::Answer(service, frame, answer, answer_capacity);
    } else {
      *answer_size = anet_micro_link::EncodeError(
          service, 0, {ANET_MICRO_LINK_ERROR_FRAME, anet_micro_link_parse_status_name(status)},
          answer, answer_capacity);
    }
    return;
  }
}
