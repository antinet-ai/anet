#include "anet_micro.h"

#include <cstring>
#include <new>

#include "model_check.h"
#include "operators.h"
#include "sha256.h"
#include "anet_runtime/micro/arena_allocator/single_arena_buffer_allocator.h"
#include "anet_runtime/micro/memory_planner/greedy_memory_planner.h"
#include "anet_runtime/micro/micro_allocator.h"
#include "anet_runtime/micro/micro_interpreter.h"

// The model's state sits at the start of the caller's arena; the runtime's allocator, planner
// and interpreter live inside it so that the arena is the model's whole memory budget.
struct anet_micro_model {
  uint32_t loaded_marker;
  anet_micro_digest digest;
  anet_micro::OperatorResolver resolver;
  anet_runtime::SingleArenaBufferAllocator buffer_allocator;
  anet_runtime::GreedyMemoryPlanner memory_planner;
  alignas(anet_runtime::MicroInterpreter) unsigned char interpreter_storage[sizeof(
      anet_runtime::MicroInterpreter)];
  anet_runtime::MicroInterpreter* interpreter;

  anet_micro_model(uint8_t* runtime_arena, size_t runtime_arena_size)
      : loaded_marker(0),
        digest{},
        buffer_allocator(runtime_arena, runtime_arena_size),
        interpreter(nullptr) {}
};

namespace {

// Written on a successful load and cleared on unload, so a call on an unloaded or never-loaded
// model is recognised and refused rather than read as a live interpreter.
constexpr uint32_t kLoadedMarker = 0x414E4D4Cu;

constexpr size_t kRuntimeArenaAlignment = 16;

uint8_t* AlignUp(uint8_t* pointer, size_t alignment) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
  const uintptr_t aligned = (address + alignment - 1) & ~static_cast<uintptr_t>(alignment - 1);
  return reinterpret_cast<uint8_t*>(aligned);
}

bool IsLoaded(const anet_micro_model* model) {
  return model != nullptr && model->loaded_marker == kLoadedMarker && model->interpreter != nullptr;
}

anet_micro_type ToPublicType(AnetRuntimeType type) {
  switch (type) {
    case kAnetRuntimeFloat32:
      return ANET_MICRO_TYPE_FLOAT32;
    case kAnetRuntimeInt32:
      return ANET_MICRO_TYPE_INT32;
    case kAnetRuntimeUInt8:
      return ANET_MICRO_TYPE_UINT8;
    case kAnetRuntimeInt64:
      return ANET_MICRO_TYPE_INT64;
    case kAnetRuntimeBool:
      return ANET_MICRO_TYPE_BOOL;
    case kAnetRuntimeInt16:
      return ANET_MICRO_TYPE_INT16;
    case kAnetRuntimeInt8:
      return ANET_MICRO_TYPE_INT8;
    case kAnetRuntimeFloat16:
      return ANET_MICRO_TYPE_FLOAT16;
    default:
      return ANET_MICRO_TYPE_OTHER;
  }
}

anet_micro_status DescribeTensor(const AnetRuntimeTensor* tensor, anet_micro_tensor_info* info) {
  if (tensor == nullptr || tensor->dims == nullptr ||
      tensor->dims->size > ANET_MICRO_MAX_DIMENSIONS || tensor->dims->size < 0) {
    return ANET_MICRO_ERROR_TENSOR_MISMATCH;
  }
  *info = anet_micro_tensor_info{};
  info->type = ToPublicType(tensor->type);
  info->byte_size = tensor->bytes;
  info->dimension_count = static_cast<uint32_t>(tensor->dims->size);
  for (int dimension = 0; dimension < tensor->dims->size; ++dimension) {
    info->dimensions[dimension] = tensor->dims->data[dimension];
  }
  if (tensor->quantization.type == kAnetRuntimeAffineQuantization) {
    const auto* affine = static_cast<const AnetRuntimeAffineQuantization*>(tensor->quantization.params);
    if (affine != nullptr && affine->scale != nullptr && affine->scale->size == 1) {
      info->scale = tensor->params.scale;
      info->zero_point = tensor->params.zero_point;
    }
  }
  return ANET_MICRO_OK;
}

// The interpreter's tensor accessors index without a range check, so every index is checked
// against the subgraph's count first.
AnetRuntimeTensor* InputTensor(anet_micro_model* model, size_t index) {
  if (index >= model->interpreter->inputs_size()) {
    return nullptr;
  }
  return model->interpreter->input(index);
}

AnetRuntimeTensor* OutputTensor(const anet_micro_model* model, size_t index) {
  if (index >= model->interpreter->outputs_size()) {
    return nullptr;
  }
  return model->interpreter->output(index);
}

// Kernels read a bool tensor as C++ bool, for which any byte other than 0 or 1 is undefined
// (specs/0070, HRD-8).
bool EveryByteIsABool(const uint8_t* bytes, size_t size) {
  for (size_t index = 0; index < size; ++index) {
    if (bytes[index] > 1) {
      return false;
    }
  }
  return true;
}

bool TensorAccepts(const AnetRuntimeTensor* tensor, anet_micro_type type, size_t size) {
  return tensor != nullptr && tensor->data.raw != nullptr && ToPublicType(tensor->type) == type &&
         type != ANET_MICRO_TYPE_OTHER && tensor->bytes == size;
}

anet_micro_status RefuseLoad(anet_micro_model* model, anet_micro_status status) {
  if (model->interpreter != nullptr) {
    model->interpreter->~MicroInterpreter();
  }
  model->~anet_micro_model();
  return status;
}

}  // namespace

extern "C" {

anet_micro_status anet_micro_load(const uint8_t* model_bytes, size_t model_size, uint8_t* arena,
                                  size_t arena_size, anet_micro_model** model_out,
                                  anet_micro_failure* failure) {
  anet_micro_failure ignored_failure;
  anet_micro_failure& reported = failure != nullptr ? *failure : ignored_failure;
  reported = anet_micro_failure{};
  if (model_bytes == nullptr || arena == nullptr || model_out == nullptr || model_size == 0 ||
      reinterpret_cast<uintptr_t>(model_bytes) % ANET_MICRO_MODEL_ALIGNMENT != 0) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  *model_out = nullptr;

  if (!anet_micro::ModelStructureIsValid(model_bytes, model_size)) {
    return ANET_MICRO_ERROR_MODEL_INVALID;
  }
  const anet_runtime::Model* flatbuffer_model = anet_runtime::GetModel(model_bytes);

  uint8_t* const state_start = AlignUp(arena, alignof(anet_micro_model));
  uint8_t* const runtime_start = AlignUp(state_start + sizeof(anet_micro_model),
                                         kRuntimeArenaAlignment);
  const size_t fixed_bytes = static_cast<size_t>(runtime_start - arena);
  if (arena_size <= fixed_bytes) {
    reported.missing_arena_bytes = fixed_bytes - arena_size + 1;
    return ANET_MICRO_ERROR_ARENA_TOO_SMALL;
  }
  const size_t runtime_size = arena_size - fixed_bytes;
  anet_micro_model* model = new (state_start) anet_micro_model(runtime_start, runtime_size);

  if (!anet_micro::RegisterOperators(model->resolver)) {
    return RefuseLoad(model, ANET_MICRO_ERROR_OPERATOR_UNAVAILABLE);
  }
  if (!anet_micro::ModelOperatorsAreAvailable(*flatbuffer_model, model->resolver, reported)) {
    return RefuseLoad(model, ANET_MICRO_ERROR_OPERATOR_UNAVAILABLE);
  }

  // MicroAllocator::Create places itself in the arena and does not check that the placement
  // succeeded, so the room for it is checked here first.
  const size_t allocator_bytes = sizeof(anet_runtime::MicroAllocator) + alignof(anet_runtime::MicroAllocator);
  const size_t available_bytes =
      model->buffer_allocator.GetAvailableMemory(alignof(anet_runtime::MicroAllocator));
  if (available_bytes < allocator_bytes) {
    reported.missing_arena_bytes = allocator_bytes - available_bytes;
    return RefuseLoad(model, ANET_MICRO_ERROR_ARENA_TOO_SMALL);
  }
  anet_runtime::MicroAllocator* allocator =
      anet_runtime::MicroAllocator::Create(&model->buffer_allocator, &model->memory_planner);
  model->interpreter = new (model->interpreter_storage)
      anet_runtime::MicroInterpreter(flatbuffer_model, model->resolver, allocator);
  const bool allocated = model->interpreter->initialization_status() == kAnetRuntimeOk &&
                         model->interpreter->AllocateTensors() == kAnetRuntimeOk;
  if (!allocated) {
    const size_t shortfall = model->buffer_allocator.GetLargestShortfallBytes();
    if (shortfall > 0) {
      reported.missing_arena_bytes = shortfall;
      return RefuseLoad(model, ANET_MICRO_ERROR_ARENA_TOO_SMALL);
    }
    return RefuseLoad(model, ANET_MICRO_ERROR_MODEL_INVALID);
  }

  anet_micro::Sha256(model_bytes, model_size, model->digest.bytes);
  model->loaded_marker = kLoadedMarker;
  *model_out = model;
  return ANET_MICRO_OK;
}

anet_micro_status anet_micro_unload(anet_micro_model* model) {
  if (!IsLoaded(model)) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  model->loaded_marker = 0;
  model->interpreter->~MicroInterpreter();
  model->interpreter = nullptr;
  model->~anet_micro_model();
  return ANET_MICRO_OK;
}

anet_micro_status anet_micro_model_digest(const anet_micro_model* model,
                                          anet_micro_digest* digest) {
  if (!IsLoaded(model) || digest == nullptr) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  *digest = model->digest;
  return ANET_MICRO_OK;
}

anet_micro_status anet_micro_arena_used_bytes(const anet_micro_model* model, size_t* used_bytes) {
  if (!IsLoaded(model) || used_bytes == nullptr) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  const uint8_t* arena_start = reinterpret_cast<const uint8_t*>(model);
  const uint8_t* runtime_start =
      AlignUp(const_cast<uint8_t*>(arena_start) + sizeof(anet_micro_model), kRuntimeArenaAlignment);
  *used_bytes = static_cast<size_t>(runtime_start - arena_start) +
                model->interpreter->arena_used_bytes();
  return ANET_MICRO_OK;
}

anet_micro_status anet_micro_input_count(const anet_micro_model* model, size_t* count) {
  if (!IsLoaded(model) || count == nullptr) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  *count = model->interpreter->inputs_size();
  return ANET_MICRO_OK;
}

anet_micro_status anet_micro_output_count(const anet_micro_model* model, size_t* count) {
  if (!IsLoaded(model) || count == nullptr) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  *count = model->interpreter->outputs_size();
  return ANET_MICRO_OK;
}

anet_micro_status anet_micro_input_info(const anet_micro_model* model, size_t index,
                                        anet_micro_tensor_info* info) {
  if (!IsLoaded(model) || info == nullptr) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  return DescribeTensor(InputTensor(const_cast<anet_micro_model*>(model), index), info);
}

anet_micro_status anet_micro_output_info(const anet_micro_model* model, size_t index,
                                         anet_micro_tensor_info* info) {
  if (!IsLoaded(model) || info == nullptr) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  return DescribeTensor(OutputTensor(model, index), info);
}

anet_micro_status anet_micro_write_input(anet_micro_model* model, size_t index,
                                         anet_micro_type type, const void* data, size_t size) {
  if (!IsLoaded(model) || data == nullptr) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  AnetRuntimeTensor* tensor = InputTensor(model, index);
  if (!TensorAccepts(tensor, type, size)) {
    return ANET_MICRO_ERROR_TENSOR_MISMATCH;
  }
  if (type == ANET_MICRO_TYPE_BOOL && !EveryByteIsABool(static_cast<const uint8_t*>(data), size)) {
    return ANET_MICRO_ERROR_TENSOR_MISMATCH;
  }
  std::memcpy(tensor->data.raw, data, size);
  return ANET_MICRO_OK;
}

anet_micro_status anet_micro_read_output(const anet_micro_model* model, size_t index,
                                         anet_micro_type type, void* data, size_t size) {
  if (!IsLoaded(model) || data == nullptr) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  const AnetRuntimeTensor* tensor = OutputTensor(model, index);
  if (!TensorAccepts(tensor, type, size)) {
    return ANET_MICRO_ERROR_TENSOR_MISMATCH;
  }
  std::memcpy(data, tensor->data.raw, size);
  return ANET_MICRO_OK;
}

anet_micro_status anet_micro_invoke(anet_micro_model* model, anet_micro_digest* model_digest) {
  if (!IsLoaded(model) || model_digest == nullptr) {
    return ANET_MICRO_ERROR_ARGUMENT;
  }
  if (model->interpreter->Invoke() != kAnetRuntimeOk) {
    return ANET_MICRO_ERROR_INVOKE_FAILED;
  }
  *model_digest = model->digest;
  return ANET_MICRO_OK;
}

const char* anet_micro_operator_list_name(void) { return anet_micro::kOperatorListName; }

const uint8_t* anet_micro_operator_list_digest(void) { return anet_micro::kOperatorListDigest; }

}  // extern "C"
