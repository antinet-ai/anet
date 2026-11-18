#include "anet_runtime/micro/memory_helpers.h"

#include <cstddef>
#include <cstdint>

#include "flatbuffers/flatbuffers.h"  // from @flatbuffers
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/flatbuffer_conversions.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

uint8_t* AlignPointerUp(uint8_t* data, size_t alignment) {
  std::uintptr_t data_as_uintptr_t = reinterpret_cast<std::uintptr_t>(data);
  uint8_t* aligned_result = reinterpret_cast<uint8_t*>(
      ((data_as_uintptr_t + (alignment - 1)) / alignment) * alignment);
  return aligned_result;
}

uint8_t* AlignPointerDown(uint8_t* data, size_t alignment) {
  std::uintptr_t data_as_uintptr_t = reinterpret_cast<std::uintptr_t>(data);
  uint8_t* aligned_result =
      reinterpret_cast<uint8_t*>((data_as_uintptr_t / alignment) * alignment);
  return aligned_result;
}

size_t AlignSizeUp(size_t size, size_t alignment) {
  size_t aligned_size = (((size + (alignment - 1)) / alignment) * alignment);
  return aligned_size;
}

AnetRuntimeStatus AnetRuntimeTypeSizeOf(AnetRuntimeType type, size_t* size) {
  if (type == kAnetRuntimeResource) {
    *size = sizeof(int32_t);
    return kAnetRuntimeOk;
  } else if (type == kAnetRuntimeInt4) {
    *size = sizeof(int8_t);
    return kAnetRuntimeOk;
  }
  int bytes = AnetRuntimeTypeGetSize(type);
  if (bytes == 0) {
    return kAnetRuntimeError;
  }
  *size = bytes;
  return kAnetRuntimeOk;
}

AnetRuntimeStatus BytesRequiredForTensor(const anet_runtime::Tensor& flatbuffer_tensor,
                                    size_t* bytes, size_t* type_size) {
  int element_count = 1;
  // If flatbuffer_tensor.shape == nullptr, then flatbuffer_tensor is a scalar
  // so has 1 element.
  if (flatbuffer_tensor.shape() != nullptr) {
    for (size_t n = 0; n < flatbuffer_tensor.shape()->size(); ++n) {
      element_count *= flatbuffer_tensor.shape()->Get(n);
    }
  }

  AnetRuntimeType anet_runtime_type;
  ANET_RUNTIME_ENSURE_STATUS(
      ConvertTensorType(flatbuffer_tensor.type(), &anet_runtime_type));
  ANET_RUNTIME_ENSURE_STATUS(AnetRuntimeTypeSizeOf(anet_runtime_type, type_size));
  *bytes = element_count * (*type_size);
  return kAnetRuntimeOk;
}

AnetRuntimeStatus AnetRuntimeEvalTensorByteLength(const AnetRuntimeEvalTensor* eval_tensor,
                                        size_t* out_bytes) {
  ANET_RUNTIME_DCHECK(out_bytes != nullptr);

  int element_count = 1;
  // If eval_tensor->dims == nullptr, then tensor is a scalar so has 1 element.
  if (eval_tensor->dims != nullptr) {
    for (int n = 0; n < eval_tensor->dims->size; ++n) {
      element_count *= eval_tensor->dims->data[n];
    }
  }
  size_t type_size;
  ANET_RUNTIME_ENSURE_STATUS(AnetRuntimeTypeSizeOf(eval_tensor->type, &type_size));
  *out_bytes = element_count * type_size;
  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
