#include "anet_runtime/micro/micro_resource_variable.h"

#include <cstring>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {

MicroResourceVariables* MicroResourceVariables::Create(
    MicroAllocator* allocator, int max_num_variables) {
  ANET_RUNTIME_DCHECK(allocator != nullptr);

  uint8_t* allocator_buffer = static_cast<uint8_t*>(
      allocator->AllocatePersistentBuffer(sizeof(MicroResourceVariables)));
  MicroResourceVariable* variable_array =
      static_cast<MicroResourceVariable*>(allocator->AllocatePersistentBuffer(
          sizeof(MicroResourceVariable) * max_num_variables));
  MicroResourceVariables* variables = new (allocator_buffer)
      MicroResourceVariables(variable_array, max_num_variables);
  return variables;
}

int MicroResourceVariables::CreateIdIfNoneFound(const char* container,
                                                const char* shared_name) {
  if (container == nullptr) {
    container = "";
  }
  if (shared_name == nullptr) {
    shared_name = "";
  }
  int resource_id = FindId(container, shared_name);
  if (resource_id >= 0) {
    return resource_id;
  }

  // no existing variable found for the given container and shared name pair.
  if (num_resource_variables_ >= max_variable_count_) {
    MicroPrintf(
        "Failed to allocate resource variable. Maximum resource variable count "
        "(%d) "
        "reached.",
        max_variable_count_);
    return -1;
  }

  resource_id = num_resource_variables_++;
  resource_variables_[resource_id].container = container;
  resource_variables_[resource_id].shared_name = shared_name;
  resource_variables_[resource_id].resource_buffer = nullptr;
  resource_variables_[resource_id].bytes = 0;
  resource_variables_[resource_id].default_value = 0;
  return resource_id;
}

AnetRuntimeStatus MicroResourceVariables::Read(int id,
                                          const AnetRuntimeEvalTensor* tensor) {
  if (id < 0 || id >= num_resource_variables_) {
    MicroPrintf("Attempting to read non-existent resource variable %d", id);
    return kAnetRuntimeError;
  }
  MicroResourceVariable variable = resource_variables_[id];
  // The variable was sized by the tensor that assigned it, which need not be
  // the size of the tensor reading it.
  if (variable.resource_buffer == nullptr ||
      EvalTensorBytes(tensor) != variable.bytes) {
    MicroPrintf("Resource variable %d does not match the tensor reading it",
                id);
    return kAnetRuntimeError;
  }
  memcpy(tensor->data.raw, variable.resource_buffer, variable.bytes);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MicroResourceVariables::Allocate(int id, AnetRuntimeContext* context,
                                              const AnetRuntimeTensor* tensor) {
  if (id < 0 || id >= num_resource_variables_) {
    MicroPrintf("Attempting to read non-existent resource variable %d", id);
    return kAnetRuntimeError;
  }

  MicroResourceVariable& variable = resource_variables_[id];

  if (variable.resource_buffer == nullptr) {
    variable.bytes = tensor->bytes;
    variable.resource_buffer =
        context->AllocatePersistentBuffer(context, tensor->bytes);
    if (variable.resource_buffer == nullptr) {
      MicroPrintf("Failed to allocate resource buffer.");
      return kAnetRuntimeError;
    }
    // Set resource buffers to the zero_point by default. Buffers can be
    // initialized to nonzero values using ASSIGN_VARIABLE.
    // See comment#2 in b/269648474 for more details why we use zero_point.
    if (tensor->quantization.params != nullptr) {
      auto* quantization_data = reinterpret_cast<AnetRuntimeAffineQuantization*>(
          tensor->quantization.params);
      int8_t zero_point = quantization_data->zero_point[0].data[0];
      variable.default_value = zero_point;
    }
    // default_value is a single byte; only 1-byte quantized tensors carry a
    // non-zero zero_point (b/269669735).
    memset(variable.resource_buffer, variable.default_value, variable.bytes);
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus MicroResourceVariables::Assign(int id, size_t count_bytes,
                                            const void* input_buffer) {
  if (id < 0 || id >= num_resource_variables_) {
    MicroPrintf("Attempting to read non-existent resource variable %d", id);
    return kAnetRuntimeError;
  }
  MicroResourceVariable variable = resource_variables_[id];

  if (variable.resource_buffer == nullptr) {
    MicroPrintf(
        "Attempting to assign from a AnetRuntimeEvalTensor before the resource "
        "buffer has been allocated. Make sure to call AssignResourceVariable "
        "with a AnetRuntimeTensor first.");
    return kAnetRuntimeError;
  }
  if (count_bytes != variable.bytes || input_buffer == nullptr) {
    MicroPrintf("Resource variable %d does not match the tensor assigned to it",
                id);
    return kAnetRuntimeError;
  }
  memcpy(variable.resource_buffer, input_buffer, variable.bytes);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MicroResourceVariables::ResetAll() {
  for (int i = 0; i < num_resource_variables_; i++) {
    MicroResourceVariable variable = resource_variables_[i];
    if (variable.resource_buffer != nullptr) {
      // default_value is a single byte; only 1-byte quantized tensors carry a
      // non-zero zero_point (b/269669735).
      memset(variable.resource_buffer, variable.default_value, variable.bytes);
    }
  }
  return kAnetRuntimeOk;
}

int MicroResourceVariables::FindId(const char* container,
                                   const char* shared_name) {
  if (container == nullptr) {
    container = "";
  }
  if (shared_name == nullptr) {
    shared_name = "";
  }
  for (int i = 0; i < num_resource_variables_; i++) {
    // Some Antinet runtime flatbuffers contain null container names to save space.
    if (!strcmp(container, resource_variables_[i].container) &&
        !strcmp(shared_name, resource_variables_[i].shared_name)) {
      return i;
    }
  }
  return -1;
}

}  // namespace micro
}  // namespace anet_runtime
