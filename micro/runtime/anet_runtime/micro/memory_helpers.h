#ifndef ANET_RUNTIME_MICRO_MEMORY_HELPERS_H_
#define ANET_RUNTIME_MICRO_MEMORY_HELPERS_H_

#include <cstddef>
#include <cstdint>

#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/schema/schema_generated.h"  // IWYU pragma: export

namespace anet_runtime {
namespace micro {

// Returns the next pointer address aligned to the given alignment.
uint8_t* AlignPointerUp(uint8_t* data, size_t alignment);

// Returns the previous pointer address aligned to the given alignment.
uint8_t* AlignPointerDown(uint8_t* data, size_t alignment);

// Returns an increased size that's a multiple of alignment.
size_t AlignSizeUp(size_t size, size_t alignment);

// Templated version of AlignSizeUp
// Returns an increased size that's a multiple of alignment.
template <typename T>
size_t AlignSizeUp(size_t count = 1) {
  return AlignSizeUp(sizeof(T) * count, alignof(T));
}

// Returns size in bytes for a given AnetRuntimeType.
AnetRuntimeStatus AnetRuntimeTypeSizeOf(AnetRuntimeType type, size_t* size);

// How many bytes are needed to hold a tensor's contents.
AnetRuntimeStatus BytesRequiredForTensor(const anet_runtime::Tensor& flatbuffer_tensor,
                                    size_t* bytes, size_t* type_size);

// How many bytes are used in a AnetRuntimeEvalTensor instance. The byte length is
// returned in out_bytes.
AnetRuntimeStatus AnetRuntimeEvalTensorByteLength(const AnetRuntimeEvalTensor* eval_tensor,
                                        size_t* out_bytes);

}  // namespace micro

using micro::AlignPointerDown;
using micro::AlignPointerUp;
using micro::AlignSizeUp;
using micro::BytesRequiredForTensor;
using micro::AnetRuntimeEvalTensorByteLength;
using micro::AnetRuntimeTypeSizeOf;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MEMORY_HELPERS_H_
