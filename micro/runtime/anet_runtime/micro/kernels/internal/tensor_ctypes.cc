#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"

#include <cstddef>

namespace anet_runtime {
namespace micro {

RuntimeShape GetTensorShape(const AnetRuntimeTensor* tensor) {
  if (tensor == nullptr) {
    return RuntimeShape();
  }

  AnetRuntimeIntArray* dims = tensor->dims;
  const int dims_size = dims->size;
  const int32_t* dims_data = reinterpret_cast<const int32_t*>(dims->data);
  return RuntimeShape(dims_size, dims_data);
}

RuntimeShape GetTensorShape(std::nullptr_t) { return RuntimeShape(); }

}  // namespace micro
}  // namespace anet_runtime
