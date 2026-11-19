#ifndef ANET_RUNTIME_MICRO_KERNELS_INTERNAL_PORTABLE_TENSOR_H_
#define ANET_RUNTIME_MICRO_KERNELS_INTERNAL_PORTABLE_TENSOR_H_

#include <cstddef>
#include <cstring>

#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

namespace anet_runtime {
namespace micro {

// Writes randomly accessed values from `input` sequentially into `output`.
template <typename T>
class SequentialTensorWriter {
 public:
  SequentialTensorWriter(const AnetRuntimeTensor* input, AnetRuntimeTensor* output) {
    input_data_ = GetTensorData<T>(input);
    output_ptr_ = GetTensorData<T>(output);
  }
  SequentialTensorWriter(const T* input_data, T* output_data)
      : input_data_(input_data), output_ptr_(output_data) {}

  void Write(int position) { *output_ptr_++ = input_data_[position]; }
  void WriteN(int position, int len) {
    anet_runtime::micro::CopyBytes(output_ptr_, &input_data_[position], sizeof(T) * len);
    output_ptr_ += len;
  }

 private:
  const T* input_data_;
  T* output_ptr_;
};

}  // namespace micro

#ifndef ANET_RUNTIME_KERNELS_INTERNAL_PORTABLE_TENSOR_H_
#define ANET_RUNTIME_KERNELS_INTERNAL_PORTABLE_TENSOR_H_
using micro::SequentialTensorWriter;
#endif  // ANET_RUNTIME_KERNELS_INTERNAL_PORTABLE_TENSOR_H_

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_INTERNAL_PORTABLE_TENSOR_H_
