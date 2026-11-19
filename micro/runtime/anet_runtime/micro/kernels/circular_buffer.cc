#include "anet_runtime/micro/kernels/circular_buffer.h"

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/kernels/internal/memory_copy.h"

/*
 * The circular buffer custom operator is used to implement strided streaming
 * convolutions on Antinet micro runtime.  Each time this operator is invoked, it checks
 * whether or not to run, based on a predetermined stride in time.  If the op
 * runs, it inserts the input into the end of the output buffer and shifts the
 * output values towards the start of the buffer.  It discards the oldest value
 * in the output buffer.
 *
 * Input: [<input N+1]
 * Before shifting:
 * Output: [<input 1>, <input 2>, <input ...>, <input N>]
 *
 * After shifting:
 * Output: [<input 2>, <input 3>, <input ...>, <input N+1>]
 *
 * We make some assumptions in this custom operator:
 * - Input shape must be [1, 1, 1, depth]
 * - Output shape must be [1, num_slots, 1, depth]
 * - Input and output types must match.
 * - Input and output quantization params must be identical.
 */
namespace anet_runtime {
namespace micro {
void* CircularBufferInit(AnetRuntimeContext* context, const char* buffer,
                         size_t length) {
  OpDataCircularBuffer* op_data = static_cast<OpDataCircularBuffer*>(
      context->AllocatePersistentBuffer(context, sizeof(OpDataCircularBuffer)));
  if (op_data == nullptr) {
    return nullptr;
  }

  if (buffer != nullptr && length > 0) {
    const uint8_t* buffer_t = reinterpret_cast<const uint8_t*>(buffer);
    if (!anet_runtime::FlexbufferHoldsVectorOf(
            buffer_t, length, kCircularBufferCyclesMaxIndex + 1)) {
      return nullptr;
    }
    anet_runtime::FlexbufferWrapper wrapper(buffer_t, length);
    op_data->cycles_max = wrapper.ElementAsInt32(kCircularBufferCyclesMaxIndex);
  } else {
    op_data->cycles_max = 0;
  }

  return op_data;
}

// Shifts buffer over by the output depth, and write new input to end of buffer.
// num_slots is the number of samples stored in the output buffer.
// depth is the size of each sample.
void EvalInt8(const int8_t* input, int num_slots, int depth, int8_t* output) {
  anet_runtime::micro::MoveBytes(output, &output[depth], (num_slots - 1) * depth);
  anet_runtime::micro::CopyBytes(&output[(num_slots - 1) * depth], input, depth);
}

AnetRuntimeStatus CircularBufferEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kCircularBufferInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kCircularBufferOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  OpDataCircularBuffer* data =
      reinterpret_cast<OpDataCircularBuffer*>(node->user_data);

  int num_slots = output->dims->data[1];
  int depth = output->dims->data[2] * output->dims->data[3];

  if (input->type == kAnetRuntimeInt8) {
    EvalInt8(anet_runtime::micro::GetTensorData<int8_t>(input), num_slots, depth,
             anet_runtime::micro::GetTensorData<int8_t>(output));
  } else {
    MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                input->type);
    return kAnetRuntimeError;
  }

  const bool is_ready = (--data->cycles_until_run <= 0);
  if (is_ready) {
    data->cycles_until_run = data->cycles_max;
  }

  if (node->outputs->size == 2) {
    AnetRuntimeEvalTensor* valid_output = anet_runtime::micro::GetEvalOutput(
        context, node, kCircularBufferValidOutputTensor);
    *anet_runtime::micro::GetTensorData<bool>(valid_output) = is_ready;
    return kAnetRuntimeOk;
  }

  return is_ready ? kAnetRuntimeOk : kAnetRuntimeAbort;
}

// Restores period counter (cycles_until_run) on reset. Buffer memory cleanup
// is not needed here: because the output tensor is a variable tensor.
// ResetVariableTensors() automatically zero-points its memory upon reset.
void CircularBufferReset(AnetRuntimeContext* context, void* buffer) {
  ANET_RUNTIME_DCHECK(buffer != nullptr);
  OpDataCircularBuffer* data = static_cast<OpDataCircularBuffer*>(buffer);
  data->cycles_until_run = data->cycles_max;
}

ANET_MICRO_RUNTIMERegistration* Register_CIRCULAR_BUFFER() {
  static ANET_MICRO_RUNTIMERegistration r = anet_runtime::micro::RegisterOp(
      CircularBufferInit, CircularBufferPrepare, CircularBufferEval,
      /*free=*/nullptr, CircularBufferReset);
  return &r;
}

}  // namespace micro
}  // namespace anet_runtime
