#include "anet_runtime/micro/kernels/softmax.h"

#include "anet_runtime/micro/c/builtin_op_data.h"
#include "anet_runtime/micro/c/common.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/softmax.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/op_macros.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_log.h"

#include <esp_timer.h>

#if ESP_NN
#include <esp_nn.h>
#endif

long long softmax_total_time = 0;

namespace anet_runtime {
namespace micro {
namespace {
// Softmax parameter data that persists in user_data
const int kInt16LUTArraySize = 513;

struct NodeData {
  SoftmaxParams op_data;
#if ESP_NN
  int buffer_idx;
#endif
};

static void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  ANET_RUNTIME_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(NodeData));
}

void SoftmaxQuantized(AnetRuntimeContext* context, const AnetRuntimeEvalTensor* input,
                      AnetRuntimeEvalTensor* output, const NodeData* data) {
  if (input->type == kAnetRuntimeInt8) {
    if (output->type == kAnetRuntimeInt16) {
      anet_runtime::micro::reference_ops::Softmax(
          data->op_data, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int8_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int16_t>(output));
    } else {
#if ESP_NN
      const int32_t input_beta_multiplier = data->op_data.input_multiplier;
      const int32_t input_beta_left_shift = data->op_data.input_left_shift;
      const int diff_min = data->op_data.diff_min;
      const RuntimeShape input_shape = anet_runtime::micro::GetTensorShape(input);
      const RuntimeShape output_shape = anet_runtime::micro::GetTensorShape(output);
      const int trailing_dim = input_shape.DimensionsCount() - 1;
      const int outer_size =
          MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
      const int depth =
          MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);
      const int8_t *in_ptr = anet_runtime::micro::GetTensorData<int8_t>(input);
      int8_t *out_ptr = anet_runtime::micro::GetTensorData<int8_t>(output);
      void *scratch_buf = NULL;
      if (data->buffer_idx > -1) {
        scratch_buf = context->GetScratchBuffer(context, data->buffer_idx);
      }
      esp_nn_set_softmax_scratch_buf(scratch_buf);
      esp_nn_softmax_s8(in_ptr, outer_size, depth, input_beta_multiplier,
                        input_beta_left_shift, diff_min, out_ptr);
#else
      anet_runtime::micro::reference_ops::Softmax(
          data->op_data, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<int8_t>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<int8_t>(output));
#endif
    }
  } else {
    anet_runtime::micro::reference_ops::SoftmaxInt16(
        data->op_data, anet_runtime::micro::GetTensorShape(input),
        anet_runtime::micro::GetTensorData<int16_t>(input),
        anet_runtime::micro::GetTensorShape(output),
        anet_runtime::micro::GetTensorData<int16_t>(output));
  }
}

static AnetRuntimeStatus Eval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input = anet_runtime::micro::GetEvalInput(context, node, 0);
  AnetRuntimeEvalTensor* output = anet_runtime::micro::GetEvalOutput(context, node, 0);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  NodeData data = *static_cast<NodeData*>(node->user_data);

  long long start_time = esp_timer_get_time();
  switch (input->type) {
    case kAnetRuntimeFloat32: {
      anet_runtime::micro::reference_ops::Softmax(
          data.op_data, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output));
    }
    break;
    case kAnetRuntimeInt8:
    case kAnetRuntimeInt16: {
      SoftmaxQuantized(context, input, output, &data);
    }
    break;
    default:
      ANET_RUNTIME_KERNEL_LOG(context, "Type %s (%d) not supported.",
                         AnetRuntimeTypeGetName(input->type), input->type);
      return kAnetRuntimeError;
  }
  softmax_total_time += esp_timer_get_time() - start_time;
  return kAnetRuntimeOk;
}

static AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input = micro_context->AllocateTempInputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= 1);
  AnetRuntimeTensor* output = micro_context->AllocateTempOutputTensor(node, 0);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  NodeData* data = static_cast<NodeData*>(node->user_data);
  SoftmaxParams* op_data = static_cast<SoftmaxParams*>(&data->op_data);

  auto* params = static_cast<AnetRuntimeSoftmaxParams*>(node->builtin_data);
  auto ret_val =
      CalculateSoftmaxParams(context, input, output, params, op_data);

#if ESP_NN
  if (output->type == kAnetRuntimeInt8 && input->type == kAnetRuntimeInt8) {
    // Softmax runs over the LAST dimension: the kernel needs depth (its
    // "width") elements of scratch per row. Sizing from dims[1]/dims[2]
    // under-allocated for tensors whose trailing dim exceeds dims[1]
    // (e.g. yolo11n's [1, 4, 756, 16] DFL softmax) and the kernel then
    // wrote past its arena slice.
    const int32_t depth = input->dims->data[input->dims->size - 1];
    int32_t outer_size = 1;
    for (int i = 0; i < input->dims->size - 1; i++) {
      outer_size *= input->dims->data[i];
    }
    int scratch_buf_size = esp_nn_get_softmax_scratch_size(depth,
                                                           outer_size);
    if (scratch_buf_size > 0) {
      ANET_RUNTIME_ENSURE_STATUS(context->RequestScratchBufferInArena(
        context, scratch_buf_size, &data->buffer_idx));
    } else {
      data->buffer_idx = -1;
    }
  }
#endif

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return ret_val;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, Eval);
}

}  // namespace micro
}  // namespace anet_runtime
