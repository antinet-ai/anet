#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_MEMORY_COPY_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_MEMORY_COPY_H_

#include <cstddef>
#include <cstring>

namespace anet_runtime {
namespace micro {

// A tensor with no elements has no data pointer, and memcpy, memmove and memset are undefined for
// a null pointer even when they touch no bytes, so the kernels copy tensor data through these
// (specs/0076).
inline void CopyBytes(void* destination, const void* source, size_t byte_count) {
  if (byte_count != 0) {
    std::memcpy(destination, source, byte_count);
  }
}

inline void MoveBytes(void* destination, const void* source, size_t byte_count) {
  if (byte_count != 0) {
    std::memmove(destination, source, byte_count);
  }
}

inline void SetBytes(void* destination, int value, size_t byte_count) {
  if (byte_count != 0) {
    std::memset(destination, value, byte_count);
  }
}

}  // namespace micro
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_MEMORY_COPY_H_
