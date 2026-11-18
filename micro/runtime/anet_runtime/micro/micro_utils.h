#ifndef ANET_RUNTIME_MICRO_MICRO_UTILS_H_
#define ANET_RUNTIME_MICRO_MICRO_UTILS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {

// Returns number of elements in the shape array.

int ElementCount(const AnetRuntimeIntArray& dims);

size_t EvalTensorBytes(const AnetRuntimeEvalTensor* tensor);

// Converts a float value into a quantized value.  Note that large values (close
// to max int and min int) may see significant error due to a lack of floating
// point granularity for large values.
template <typename T>
T FloatToQuantizedType(const float value, const float scale, int zero_point) {
  int32_t result = SafeCast<int32_t>(round(value / scale) + zero_point);
  result = std::clamp<int32_t>(result, std::numeric_limits<T>::min(),
                               std::numeric_limits<T>::max());
  return result;
}

template <typename T>
T FloatToSymmetricQuantizedType(const float value, const float scale) {
  // 64-bit values are required since 8x16 conv accumulates to int64, meaning
  // an int64 bias is required.
  std::int64_t result = round(value / scale);
  result = std::clamp<std::int64_t>(
      result, static_cast<std::int64_t>(std::numeric_limits<T>::min()) + 1,
      std::numeric_limits<T>::max());
  return result;
}

// Helper methods to quantize arrays of floats to the desired format.
//
// There are several key flavors of quantization in AnetRuntime:
//        asymmetric symmetric  per channel
// int8_t  |     X    |    X    |     X      |
// uint8_t |     X    |    X    |            |
// int16_t |     X    |         |            |
// int32_t |          |    X    |     X      |
//
// The per-op quantization spec can be found here:
// removed-link
template <typename T>
void Quantize(const float* input, T* output, int num_elements, float scale,
              int zero_point) {
  for (int i = 0; i < num_elements; i++) {
    output[i] = FloatToQuantizedType<T>(input[i], scale, zero_point);
  }
}

template <typename T>
void SymmetricQuantize(const float* input, T* output, int num_elements,
                       float scale) {
  for (int i = 0; i < num_elements; i++) {
    output[i] = FloatToSymmetricQuantizedType<T>(input[i], scale);
  }
}

template <typename T>
void SymmetricPerChannelQuantize(const float* input, T* output,
                                 int num_elements, int num_channels,
                                 float* scales,
                                 size_t quantized_dimension = 0) {
  int elements_per_channel = num_elements / num_channels;
  for (int i = 0; i < num_channels; i++) {
    for (int j = 0; j < elements_per_channel; j++) {
      size_t offset;
      if (quantized_dimension == 0) {
        offset = i * elements_per_channel + j;
      } else {
        offset = i + elements_per_channel * j;
      }
      output[offset] =
          FloatToSymmetricQuantizedType<T>(input[offset], scales[i]);
    }
  }
}

void SignedSymmetricPerChannelQuantize(const float* values,
                                       AnetRuntimeIntArray* dims,
                                       int quantized_dimension,
                                       int8_t* quantized_values,
                                       float* scaling_factor,
                                       AnetRuntimeType type = kAnetRuntimeNoType);

// Quantizes inputs based on the values provided, choosing the smallest range
// which includes all input values.
template <typename T>
void SymmetricQuantizeCalculateScales(const float* values, AnetRuntimeIntArray* dims,
                                      T* output, float* scale) {
  int input_size = ElementCount(*dims);

  float min = 0;
  float max = 0;
  for (int i = 0; i < input_size; i++) {
    min = fminf(min, values[i]);
    max = fmaxf(max, values[i]);
  }
  *scale = fmaxf(std::abs(min), std::abs(max)) / std::numeric_limits<T>::max();
  for (int i = 0; i < input_size; i++) {
    const int32_t quantized_value =
        static_cast<int32_t>(roundf(values[i] / *scale));
    // Clamp: just in case some odd numeric offset.
    output[i] = std::clamp<int32_t>(
        quantized_value,
        static_cast<int32_t>(std::numeric_limits<T>::min()) + 1,
        std::numeric_limits<T>::max());
  }
}

template <typename T>
void Dequantize(const T* values, const int size, const float scale,
                int zero_point, float* dequantized_values) {
  for (int i = 0; i < size; ++i) {
    dequantized_values[i] = (values[i] - zero_point) * scale;
  }
}

// based on AnetRuntimeType passed in to these functions the corresponding max / min
// int for that type are returned
inline int QMinFromAnetRuntimeType(AnetRuntimeType type) {
  if (type == kAnetRuntimeInt4) {
    return -8;
  } else {
    return std::numeric_limits<int8_t>::min();
  }
}

inline int QMaxFromAnetRuntimeType(AnetRuntimeType type) {
  if (type == kAnetRuntimeInt4) {
    return 7;
  } else {
    return std::numeric_limits<int8_t>::max();
  }
}

}  // namespace micro

using micro::Dequantize;
using micro::ElementCount;
using micro::EvalTensorBytes;
using micro::FloatToQuantizedType;
using micro::FloatToSymmetricQuantizedType;
using micro::QMaxFromAnetRuntimeType;
using micro::QMinFromAnetRuntimeType;
using micro::Quantize;
using micro::SignedSymmetricPerChannelQuantize;
using micro::SymmetricPerChannelQuantize;
using micro::SymmetricQuantize;
using micro::SymmetricQuantizeCalculateScales;

}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_MICRO_UTILS_H_
