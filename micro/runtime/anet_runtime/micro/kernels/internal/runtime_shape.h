#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_RUNTIME_SHAPE_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_RUNTIME_SHAPE_H_

#include <cstring>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

namespace anet_runtime {
namespace micro {

template <int N>
struct Dims {
  int sizes[N];
  int strides[N];
};

class RuntimeShape {
 public:
  RuntimeShape& operator=(RuntimeShape const&) = delete;

  // RuntimeShape in ANET_MICRO_RUNTIME supports up to 6 dimensions.
  // The name kMaxSmallSize comes from the same file of the upstream
  // anet_framework lite repo and need to be kept the same for max reuse.
  static constexpr int kMaxSmallSize = 6;

  RuntimeShape() : size_(0) {}

  explicit RuntimeShape(int dimensions_count) : size_(dimensions_count) {
    ANET_RUNTIME_DCHECK_LE(dimensions_count, kMaxSmallSize);
  }

  RuntimeShape(int shape_size, int32_t value) : size_(shape_size) {
    ANET_RUNTIME_DCHECK_LE(shape_size, kMaxSmallSize);
    for (int i = 0; i < shape_size; ++i) {
      SetDim(i, value);
    }
  }

  RuntimeShape(int dimensions_count, const int32_t* dims_data)
      : size_(dimensions_count) {
    // check of dimensions_count handled by ReplaceWith()
    ReplaceWith(dimensions_count, dims_data);
  }

#ifdef ANET_RUNTIME_KERNELS_INTERNAL_RUNTIME_SHAPE_H_
  RuntimeShape(const ::anet_runtime::RuntimeShape& other)
      : RuntimeShape(other.DimensionsCount(), other.DimsData()) {}
  operator ::anet_runtime::RuntimeShape() const {
    return ::anet_runtime::RuntimeShape(DimensionsCount(), DimsData());
  }
#endif

  bool operator==(const RuntimeShape& comp) const {
    return this->size_ == comp.size_ &&
           std::memcmp(DimsData(), comp.DimsData(), size_ * sizeof(int32_t)) ==
               0;
  }

  ~RuntimeShape() {}

  int32_t DimensionsCount() const { return size_; }
  int32_t Dims(int i) const {
    ANET_RUNTIME_DCHECK_GE(i, 0);
    ANET_RUNTIME_DCHECK_LT(i, size_);
    return dims_[i];
  }
  void SetDim(int i, int32_t val) {
    ANET_RUNTIME_DCHECK_GE(i, 0);
    ANET_RUNTIME_DCHECK_LT(i, size_);
    dims_[i] = val;
  }

  static RuntimeShape ExtendedShape(int new_shape_size,
                                    const RuntimeShape& shape) {
    ANET_RUNTIME_DCHECK_LE(new_shape_size, kMaxSmallSize);
    return RuntimeShape(new_shape_size, shape, 1);
  }
  int32_t* DimsData() { return dims_; }
  const int32_t* DimsData() const { return dims_; }
  const int32_t* DimsDataUpTo5D() const { return dims_; }

  void ReplaceWith(int dimensions_count, const int32_t* dims_data) {
    ANET_RUNTIME_DCHECK_LE(dimensions_count, kMaxSmallSize);
    size_ = dimensions_count;
    int32_t* dst_dims = DimsData();
    anet_runtime::micro::CopyBytes(dst_dims, dims_data, dimensions_count * sizeof(int32_t));
  }

  // Returns the total count of elements, that is the size when flattened into a
  // vector.
  int FlatSize() const {
    int buffer_size = 1;
    const int* dims_data = reinterpret_cast<const int*>(DimsData());
    for (int i = 0; i < size_; i++) {
      buffer_size *= dims_data[i];
    }
    return buffer_size;
  }

 private:
  // For use only by ExtendedShape(), written to guarantee (return-value) copy
  // elision in C++17.
  // This creates a shape padded to the desired size with the specified value.
  RuntimeShape(int new_shape_size, const RuntimeShape& shape, int pad_value)
      : size_(new_shape_size) {
    // If the following check fails, it is likely because a 4D-only kernel is
    // being used with an array of larger dimension count.
    ANET_RUNTIME_CHECK_GE(new_shape_size, shape.DimensionsCount());
    const int size_increase = new_shape_size - shape.DimensionsCount();
    for (int i = 0; i < size_increase; ++i) {
      SetDim(i, pad_value);
    }
    anet_runtime::micro::CopyBytes(DimsData() + size_increase, shape.DimsData(),
                sizeof(int32_t) * shape.DimensionsCount());
  }

  int32_t size_;
  union {
    int32_t dims_[kMaxSmallSize];
  };
};

// Since tensors with '0' in their shape are valid in TF, these offset functions
// allow that as long as the corresponding index is also 0. It is upto the
// calling ops to ensure that they perform verification checks on tensor shapes
// if they don't support a particular behavior.

inline int Offset(const RuntimeShape& shape, int i0, int i1, int i2, int i3) {
  ANET_RUNTIME_DCHECK_EQ(shape.DimensionsCount(), 4);
  const int* dims_data = reinterpret_cast<const int*>(shape.DimsData());
  ANET_RUNTIME_DCHECK((dims_data[0] == 0 && i0 == 0) ||
                (i0 >= 0 && i0 < dims_data[0]));
  ANET_RUNTIME_DCHECK((dims_data[1] == 0 && i1 == 0) ||
                (i1 >= 0 && i1 < dims_data[1]));
  ANET_RUNTIME_DCHECK((dims_data[2] == 0 && i2 == 0) ||
                (i2 >= 0 && i2 < dims_data[2]));
  ANET_RUNTIME_DCHECK((dims_data[3] == 0 && i3 == 0) ||
                (i3 >= 0 && i3 < dims_data[3]));
  return ((i0 * dims_data[1] + i1) * dims_data[2] + i2) * dims_data[3] + i3;
}

inline int Offset(const RuntimeShape& shape, int i0, int i1, int i2, int i3,
                  int i4) {
  ANET_RUNTIME_DCHECK_EQ(shape.DimensionsCount(), 5);
  const int* dims_data = reinterpret_cast<const int*>(shape.DimsData());
  ANET_RUNTIME_DCHECK((dims_data[0] == 0 && i0 == 0) ||
                (i0 >= 0 && i0 < dims_data[0]));
  ANET_RUNTIME_DCHECK((dims_data[1] == 0 && i1 == 0) ||
                (i1 >= 0 && i1 < dims_data[1]));
  ANET_RUNTIME_DCHECK((dims_data[2] == 0 && i2 == 0) ||
                (i2 >= 0 && i2 < dims_data[2]));
  ANET_RUNTIME_DCHECK((dims_data[3] == 0 && i3 == 0) ||
                (i3 >= 0 && i3 < dims_data[3]));
  ANET_RUNTIME_DCHECK((dims_data[4] == 0 && i4 == 0) ||
                (i4 >= 0 && i4 < dims_data[4]));
  return (((i0 * dims_data[1] + i1) * dims_data[2] + i2) * dims_data[3] + i3) *
             dims_data[4] +
         i4;
}

}  // namespace micro

#ifndef ANET_RUNTIME_KERNELS_INTERNAL_RUNTIME_SHAPE_H_
#define ANET_RUNTIME_KERNELS_INTERNAL_RUNTIME_SHAPE_H_
using micro::Dims;
using micro::Offset;
using micro::RuntimeShape;
#endif  // ANET_RUNTIME_KERNELS_INTERNAL_RUNTIME_SHAPE_H_

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_RUNTIME_SHAPE_H_
