#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/flatbuffer_utils.h"
#include "anet_runtime/micro/kernels/circular_buffer.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
// The CircularBuffer op has one input and up to two output tensors.
const int kCircularBufferInputTensor = 0;
const int kCircularBufferOutputTensor = 0;
const int kCircularBufferValidOutputTensor = 1;

// Indices into the init flexbuffer's vector.
// The parameter's name is in the comment that follows.
// Elements in the vectors are ordered alphabetically by parameter name.
const int kCircularBufferCyclesMaxIndex = 0;  // 'cycles_max'

AnetRuntimeStatus CircularBufferPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE(context, node->inputs->size == 1);
  ANET_RUNTIME_ENSURE(context, node->outputs->size == 1 || node->outputs->size == 2);
  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kCircularBufferInputTensor);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(
      node, kCircularBufferOutputTensor);

  OpDataCircularBuffer* op_data =
      static_cast<OpDataCircularBuffer*>(node->user_data);
  ANET_RUNTIME_ENSURE(context, op_data != nullptr);

  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 4);
  // Evaluation shifts num_slots - 1 samples along the output.
  ANET_RUNTIME_ENSURE(context, output->dims->data[1] >= 1);
  ANET_RUNTIME_ENSURE_EQ(context, input->dims->data[0], output->dims->data[0]);
  ANET_RUNTIME_ENSURE_EQ(context, 1, input->dims->data[1]);
  ANET_RUNTIME_ENSURE_EQ(context, input->dims->data[2], output->dims->data[2]);
  ANET_RUNTIME_ENSURE_EQ(context, output->dims->data[3], input->dims->data[3]);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);

  // The circular buffer custom operator currently only supports int8.
  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, kAnetRuntimeInt8);

  if (node->outputs->size == 2) {
    AnetRuntimeTensor* valid_output = micro_context->AllocateTempOutputTensor(
        node, kCircularBufferValidOutputTensor);
    ANET_RUNTIME_ENSURE(context, valid_output != nullptr);
    ANET_RUNTIME_ENSURE_TYPES_EQ(context, valid_output->type, kAnetRuntimeBool);
    ANET_RUNTIME_ENSURE_EQ(context, ElementCount(*valid_output->dims), 1);
    micro_context->DeallocateTempAnetRuntimeTensor(valid_output);
  }

  if (op_data->cycles_max <= 0) {
    // The last circular buffer layer simply accumulates outputs, and does not
    // run periodically.
    // TODO(b/150001379): Move this special case logic to the anet_runtime flatbuffer.
    static int cb_prepare_count = 0;
    cb_prepare_count++;
    // These checks specifically work for the only two streaming models
    // supported on ANET_MICRO_RUNTIME. They use the shape of the output tensor along with the
    // layer number to determine if the circular buffer period should be 1 or 2.

    // These models are outlined int the following documents:
    // https://docs.google.com/document/d/1lc_G2ZFhjiKFo02UHjBaljye1xsL0EkfybkaVELEE3Q/edit?usp=sharing
    // https://docs.google.com/document/d/1pGc42PuWyrk-Jy1-9qeqtggvsmHr1ifz8Lmqfpr2rKA/edit?usp=sharing
    if (output->dims->data[1] == 5 || output->dims->data[1] == 13 ||
        output->dims->data[1] == 25 ||
        (cb_prepare_count == 5 && output->dims->data[2] == 2 &&
         output->dims->data[3] == 96)) {
      op_data->cycles_max = 1;
      cb_prepare_count = 0;
    } else {
      op_data->cycles_max = 2;
    }
  }
  op_data->cycles_until_run = op_data->cycles_max;
  node->user_data = op_data;

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime
