#include "anet_runtime/micro/micro_utils.h"

#include <cmath>
#include <cstdint>
#include <limits>

#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/memory_helpers.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {

int ElementCount(const AnetRuntimeIntArray& dims) {
  int result = 1;
  for (int i = 0; i < dims.size; ++i) {
    result *= dims.data[i];
  }
  return result;
}

size_t EvalTensorBytes(const AnetRuntimeEvalTensor* tensor) {
  size_t bytes;
  ANET_RUNTIME_DCHECK(kAnetRuntimeOk == AnetRuntimeEvalTensorByteLength(tensor, &bytes));
  return bytes;
}

void SignedSymmetricPerChannelQuantize(
    const float* values, AnetRuntimeIntArray* dims, int quantized_dimension,
    int8_t* quantized_values, float* scaling_factors, AnetRuntimeType type) {
  int input_size = ElementCount(*dims);
  int channel_count = dims->data[quantized_dimension];
  int per_channel_size = input_size / channel_count;

  int stride;
  int channel_stride;

  int qmin = QMinFromAnetRuntimeType(type);
  int qmax = QMaxFromAnetRuntimeType(type);

  if (quantized_dimension == 0) {
    stride = 1;
    channel_stride = per_channel_size;
  } else if (quantized_dimension == 3) {
    stride = channel_count;
    channel_stride = 1;
  } else {
    MicroPrintf("quantized dimension must be 0 or 3");
    ANET_RUNTIME_ABORT;
  }

  // Calculate scales for each channel.
  for (int channel = 0; channel < channel_count; channel++) {
    float min = 0;
    float max = 0;

    for (int i = 0; i < per_channel_size; i++) {
      int idx = channel * channel_stride + i * stride;
      min = fminf(min, values[idx]);
      max = fmaxf(max, values[idx]);
    }
    scaling_factors[channel] = fmaxf(fabs(min), fabs(max)) / qmax;
    for (int i = 0; i < per_channel_size; i++) {
      int idx = channel * channel_stride + i * stride;
      const int32_t quantized_value =
          static_cast<int32_t>(roundf(values[idx] / scaling_factors[channel]));
      // Clamp: just in case some odd numeric offset.
      quantized_values[idx] = fminf(qmax, fmaxf(qmin + 1, quantized_value));
    }
  }
}

}  // namespace micro
}  // namespace anet_runtime
