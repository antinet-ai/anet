#include "signal/src/overlap_add.h"

#include <stdio.h>
#include <string.h>

namespace anet_micro_runtime_signal {

void OverlapAdd(const int16_t* input, int16_t* buffer, int input_size,
                int16_t* output, int output_size) {
  for (int i = 0; i < input_size; ++i) {
    int32_t overlap_added_sample = input[i] + buffer[i];
    if (overlap_added_sample < INT16_MIN) {
      buffer[i] = INT16_MIN;
    } else if (overlap_added_sample > INT16_MAX) {
      buffer[i] = INT16_MAX;
    } else {
      buffer[i] = (int16_t)overlap_added_sample;
    }
  }
  memcpy(output, buffer, output_size * sizeof(output[0]));
  memmove(buffer, &buffer[output_size],
          (input_size - output_size) * sizeof(buffer[0]));
  memset(&buffer[input_size - output_size], 0, output_size * sizeof(buffer[0]));
}

void OverlapAdd(const float* input, float* buffer, int input_size,
                float* output, int output_size) {
  for (int i = 0; i < input_size; ++i) {
    buffer[i] += input[i];
  }
  memcpy(output, buffer, output_size * sizeof(output[0]));
  memmove(buffer, &buffer[output_size],
          (input_size - output_size) * sizeof(buffer[0]));
  memset(&buffer[input_size - output_size], 0, output_size * sizeof(buffer[0]));
}

}  // namespace anet_micro_runtime_signal
