#ifndef SIGNAL_SRC_OVERLAP_ADD_H_
#define SIGNAL_SRC_OVERLAP_ADD_H_

#include <stddef.h>
#include <stdint.h>

namespace anet_micro_runtime_signal {
// Adds (with saturation) the contents of `input` to the contents of `buffer`,
// both of size `input_size`, then copies the first `output_size` elements of
// `buffer` to `output`, shifts the last `input_size`-`output_size` elements of
// `buffer` to the beginning of `buffer` and fills the trailing `output_size`
// samples in `buffer` with zeros.
// input: {input[0] ... input[input_size-1]}
// buffer: {buffer[0] ... buffer[input_size-1]}
// After invocation:
// output: {saturate(input[0] + buffer[0]),
//          ... ,
//          saturate(input[output_size-1] + buffer[output_size-1])}
// buffer: {saturate(input[output_size] + buffer[output_size]),
//          ...
//          saturate(  input[input_size-output_size-1]
//                   + buffer[input_size-output_size-1]),
//          zeros(output_size)}
void OverlapAdd(const int16_t* input, int16_t* buffer, int input_size,
                int16_t* output, int output_size);

// The same as the int16_t variant above, but without saturation
void OverlapAdd(const float* input, float* buffer, int input_size,
                float* output, int output_size);

}  //  namespace anet_micro_runtime_signal
#endif  // SIGNAL_SRC_OVERLAP_ADD_H_
