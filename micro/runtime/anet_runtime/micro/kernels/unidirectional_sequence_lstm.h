#ifndef ANET_RUNTIME_MICRO_KERNELS_UNIDIRECTIONAL_SEQUENCE_LSTM_H_
#define ANET_RUNTIME_MICRO_KERNELS_UNIDIRECTIONAL_SEQUENCE_LSTM_H_

#include <cstdint>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/types.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
// This is the most generic ANET_MICRO_RUNTIMERegistration. The actual supported types
// may still be target dependent. The only requirement is that every
// implementation (reference or optimized) must define this function.
// TODO(b/230666079): resolve conflict with xtensa implementation
ANET_MICRO_RUNTIMERegistration Register_UNIDIRECTIONAL_SEQUENCE_LSTM();

#if defined(CMSIS_NN)
// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int8 activations and int8 weights and uses the latency optimized
// implementations.
ANET_MICRO_RUNTIMERegistration Register_UNIDIRECTIONAL_SEQUENCE_LSTM_INT8();

// Returns a ANET_MICRO_RUNTIMERegistration struct for kernel variant that only supports
// int16 activations and int8 weights and uses the latency optimized
// implementations.
ANET_MICRO_RUNTIMERegistration Register_UNIDIRECTIONAL_SEQUENCE_LSTM_INT16();

#else
inline ANET_MICRO_RUNTIMERegistration Register_UNIDIRECTIONAL_SEQUENCE_LSTM_INT8() {
  return Register_UNIDIRECTIONAL_SEQUENCE_LSTM();
}

inline ANET_MICRO_RUNTIMERegistration Register_UNIDIRECTIONAL_SEQUENCE_LSTM_INT16() {
  return Register_UNIDIRECTIONAL_SEQUENCE_LSTM();
}
#endif

}  // namespace micro
using micro::Register_UNIDIRECTIONAL_SEQUENCE_LSTM;
using micro::Register_UNIDIRECTIONAL_SEQUENCE_LSTM_INT16;
using micro::Register_UNIDIRECTIONAL_SEQUENCE_LSTM_INT8;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_UNIDIRECTIONAL_SEQUENCE_LSTM_H_
