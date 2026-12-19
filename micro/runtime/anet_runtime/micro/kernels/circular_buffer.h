#ifndef ANET_RUNTIME_MICRO_KERNELS_CIRCULAR_BUFFER_H_
#define ANET_RUNTIME_MICRO_KERNELS_CIRCULAR_BUFFER_H_

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/micro_common.h"

namespace anet_runtime {
namespace micro {
// The CircularBuffer op has one input and up to two output tensors.
// - Output 0: buffered history tensor (variable tensor).
// - Output 1 (optional): boolean scalar tensor indicating whether the buffer
//   period has elapsed and new outputs are valid.
extern const int kCircularBufferInputTensor;
extern const int kCircularBufferOutputTensor;
extern const int kCircularBufferValidOutputTensor;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
extern const int kCircularBufferCyclesMaxIndex;  // 'cycles_max'

// These fields control the stride period of a strided streaming model.
// For single-output models, this op returns kAnetRuntimeAbort until
// cycles_until_run-- reaches zero. For dual-output models, readiness is
// written to the valid output tensor and kAnetRuntimeOk is returned.
// In both cases, cycles_until_run is reset to cycles_max when ready.
struct OpDataCircularBuffer {
  int cycles_until_run;
  int cycles_max;
};

AnetRuntimeStatus CircularBufferPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node);

}  // namespace micro
using micro::OpDataCircularBuffer;
}  // namespace anet_runtime

#endif  // ANET_RUNTIME_MICRO_KERNELS_CIRCULAR_BUFFER_H_
