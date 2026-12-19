#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_TENSOR_CTYPES_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_TENSOR_CTYPES_H_

#include <cstddef>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

template <typename T>
inline T* GetTensorData(AnetRuntimeTensor* tensor) {
  return tensor != nullptr ? reinterpret_cast<T*>(tensor->data.raw) : nullptr;
}

template <typename T>
inline const T* GetTensorData(const AnetRuntimeTensor* tensor) {
  return tensor != nullptr ? reinterpret_cast<const T*>(tensor->data.raw)
                           : nullptr;
}

ANET_RUNTIME_NOINLINE RuntimeShape GetTensorShape(const AnetRuntimeTensor* tensor);
RuntimeShape GetTensorShape(std::nullptr_t);

}  // namespace micro

using micro::GetTensorData;
using micro::GetTensorShape;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_TENSOR_CTYPES_H_
