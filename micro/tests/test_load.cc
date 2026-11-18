#include <cstring>

#include "check.h"
#include "fixtures.h"
#include "sha256.h"
#include "anet_runtime/micro/schema/schema_generated.h"
#include "test_list.h"

namespace anet_micro_test {
namespace {

void WriteLittleEndian32(uint8_t* bytes, uint32_t value) {
  bytes[0] = static_cast<uint8_t>(value);
  bytes[1] = static_cast<uint8_t>(value >> 8);
  bytes[2] = static_cast<uint8_t>(value >> 16);
  bytes[3] = static_cast<uint8_t>(value >> 24);
}

// Generated tables inherit privately from flatbuffers::Table, which they are in memory.
const uint8_t* FieldAddress(const void* table, flatbuffers::voffset_t field) {
  return reinterpret_cast<const flatbuffers::Table*>(table)->GetAddressOf(field);
}

size_t OffsetInModel(const uint8_t* model_bytes, const void* field) {
  return static_cast<size_t>(static_cast<const uint8_t*>(field) - model_bytes);
}

anet_micro_status LoadDamagedCopy(uint8_t* copy) {
  anet_micro_model* model = nullptr;
  const anet_micro_status status = LoadModel(copy, anet_test_person_model_size, &model, nullptr);
  if (status == ANET_MICRO_OK) {
    anet_micro_unload(model);
  }
  return status;
}

}  // namespace

void TheTestModelLoadsAndCarriesItsDigest() {
  anet_micro_model* model = nullptr;
  anet_micro_failure failure;
  ANET_CHECK(LoadModel(anet_test_person_model, anet_test_person_model_size, &model, &failure) ==
             ANET_MICRO_OK);
  anet_micro_digest digest;
  ANET_CHECK(anet_micro_model_digest(model, &digest) == ANET_MICRO_OK);
  uint8_t expected[32];
  anet_micro::Sha256(anet_test_person_model, anet_test_person_model_size, expected);
  ANET_CHECK(BytesEqual(digest.bytes, expected, sizeof(expected)));
  size_t used_bytes = 0;
  ANET_CHECK(anet_micro_arena_used_bytes(model, &used_bytes) == ANET_MICRO_OK);
  ANET_CHECK(used_bytes > 0 && used_bytes <= kArenaBytes);
  Print("    arena used: %u bytes\n", static_cast<unsigned int>(used_bytes));
  ANET_CHECK(anet_micro_unload(model) == ANET_MICRO_OK);
}

void NullAndMisalignedArgumentsAreRefused() {
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(nullptr, anet_test_person_model_size, &model, nullptr) ==
             ANET_MICRO_ERROR_ARGUMENT);
  ANET_CHECK(LoadModel(anet_test_person_model, 0, &model, nullptr) == ANET_MICRO_ERROR_ARGUMENT);
  ANET_CHECK(anet_micro_load(anet_test_person_model, anet_test_person_model_size, nullptr,
                             kArenaBytes, &model, nullptr) == ANET_MICRO_ERROR_ARGUMENT);
  ANET_CHECK(LoadModel(anet_test_person_model, anet_test_person_model_size, nullptr, nullptr) ==
             ANET_MICRO_ERROR_ARGUMENT);
  ANET_CHECK(LoadModel(anet_test_person_model + 1, anet_test_person_model_size - 1, &model,
                       nullptr) == ANET_MICRO_ERROR_ARGUMENT);
  ANET_CHECK(model == nullptr);
}

void ATruncatedModelIsRefused() {
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(anet_test_person_model, anet_test_person_model_size / 2, &model, nullptr) ==
             ANET_MICRO_ERROR_MODEL_INVALID);
  ANET_CHECK(LoadModel(anet_test_person_model, 7, &model, nullptr) ==
             ANET_MICRO_ERROR_MODEL_INVALID);
}

void AWrongFileIdentifierIsRefused() {
  uint8_t* copy = PersonModelCopy();
  ANET_CHECK(copy != nullptr);
  std::memcpy(copy + 4, "XXXX", 4);
  ANET_CHECK(LoadDamagedCopy(copy) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void AWrongSchemaVersionIsRefused() {
  uint8_t* copy = PersonModelCopy();
  ANET_CHECK(copy != nullptr);
  const anet_runtime::Model* parsed = anet_runtime::GetModel(copy);
  const uint8_t* version_field = FieldAddress(parsed, anet_runtime::Model::VT_VERSION);
  ANET_CHECK(version_field != nullptr);
  WriteLittleEndian32(copy + OffsetInModel(copy, version_field), 4);
  ANET_CHECK(LoadDamagedCopy(copy) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void AVectorLengthPastTheEndIsRefused() {
  uint8_t* copy = PersonModelCopy();
  ANET_CHECK(copy != nullptr);
  const anet_runtime::Model* parsed = anet_runtime::GetModel(copy);
  // A flatbuffer vector starts with its element count.
  WriteLittleEndian32(copy + OffsetInModel(copy, parsed->buffers()), 0x7fffffffu);
  ANET_CHECK(LoadDamagedCopy(copy) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void ATensorBufferIndexOutOfRangeIsRefused() {
  uint8_t* copy = PersonModelCopy();
  ANET_CHECK(copy != nullptr);
  const anet_runtime::Model* parsed = anet_runtime::GetModel(copy);
  const uint8_t* buffer_field = nullptr;
  for (const anet_runtime::Tensor* tensor : *parsed->subgraphs()->Get(0)->tensors()) {
    buffer_field = FieldAddress(tensor, anet_runtime::Tensor::VT_BUFFER);
    if (buffer_field != nullptr) {
      break;
    }
  }
  ANET_CHECK(buffer_field != nullptr);
  WriteLittleEndian32(copy + OffsetInModel(copy, buffer_field), parsed->buffers()->size() + 5);
  ANET_CHECK(LoadDamagedCopy(copy) == ANET_MICRO_ERROR_MODEL_INVALID);
}

void ASmallArenaIsRefusedWithTheShortfall() {
  anet_micro_model* model = nullptr;
  anet_micro_failure failure;
  const size_t small_arena_bytes = 16 * 1024;
  ANET_CHECK(anet_micro_load(anet_test_person_model, anet_test_person_model_size, Arena(),
                             small_arena_bytes, &model, &failure) ==
             ANET_MICRO_ERROR_ARENA_TOO_SMALL);
  ANET_CHECK(failure.missing_arena_bytes > 0);
  ANET_CHECK(model == nullptr);
  ANET_CHECK(anet_micro_load(anet_test_person_model, anet_test_person_model_size, Arena(), 64,
                             &model, &failure) == ANET_MICRO_ERROR_ARENA_TOO_SMALL);
  ANET_CHECK(failure.missing_arena_bytes > 0);
}

void CallsOnAnUnloadedModelAreRefused() {
  anet_micro_model* model = nullptr;
  ANET_CHECK(LoadModel(anet_test_person_model, anet_test_person_model_size, &model, nullptr) ==
             ANET_MICRO_OK);
  ANET_CHECK(anet_micro_unload(model) == ANET_MICRO_OK);
  anet_micro_digest digest;
  size_t count = 0;
  ANET_CHECK(anet_micro_unload(model) == ANET_MICRO_ERROR_ARGUMENT);
  ANET_CHECK(anet_micro_invoke(model, &digest) == ANET_MICRO_ERROR_ARGUMENT);
  ANET_CHECK(anet_micro_model_digest(model, &digest) == ANET_MICRO_ERROR_ARGUMENT);
  ANET_CHECK(anet_micro_input_count(model, &count) == ANET_MICRO_ERROR_ARGUMENT);
  ANET_CHECK(anet_micro_invoke(nullptr, &digest) == ANET_MICRO_ERROR_ARGUMENT);
}

}  // namespace anet_micro_test
