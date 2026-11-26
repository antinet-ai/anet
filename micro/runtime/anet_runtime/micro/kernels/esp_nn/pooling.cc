#include "anet_runtime/micro/kernels/internal/reference/pooling.h"

#include "anet_runtime/micro/c/builtin_op_data.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/pooling.h"
#include "anet_runtime/micro/micro_log.h"

#if ESP_NN
#include <esp_nn.h>
#endif

#include <esp_timer.h>

long long pooling_total_time = 0;

namespace anet_runtime {
namespace micro {

namespace {
#if ESP_NN
void AverageEvalQuantized(AnetRuntimeContext* context, const AnetRuntimeNode* node,
                          const AnetRuntimePoolParams* params, const OpDataPooling* data,
                          const AnetRuntimeEvalTensor* input,
                          AnetRuntimeEvalTensor* output) {

  const int stride_height = params->stride_height;
  const int stride_width = params->stride_width;
  const int filter_height = params->filter_height;
  const int filter_width = params->filter_width;
  const int activation_min = data->activation_min;
  const int activation_max = data->activation_max;
  const int pad_height = data->padding.height;
  const int pad_width = data->padding.width;

  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  ANET_RUNTIME_DCHECK_LE(activation_min, activation_max);
  ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);
  ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);
  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int depth = MatchingDim(input_shape, 3, output_shape, 3);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);

  const int8_t *input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
  int8_t *output_data = anet_runtime::micro::GetTensorData<int8_t>(output);

  const int input_size = input_width * input_height * depth;
  const int output_size = output_width * output_height * depth;

  if (depth % 4 == 0) { // S3 version only supports channels multiple of 4
    for (int batch = 0; batch < batches; ++batch) {
      esp_nn_avg_pool_s8(input_data, input_width, input_height,
                         output_data, output_width, output_height,
                         stride_width, stride_height,
                         filter_width, filter_height,
                         pad_width, pad_height,
                         activation_min, activation_max, depth);
      input_data += input_size;
      output_data += output_size;
    }
  } else {
    for (int batch = 0; batch < batches; ++batch) {
      esp_nn_avg_pool_s8_ansi(input_data, input_width, input_height,
                              output_data, output_width, output_height,
                              stride_width, stride_height,
                              filter_width, filter_height,
                              pad_width, pad_height,
                              activation_min, activation_max, depth);
      input_data += input_size;
      output_data += output_size;
    }
  }
}

void MaxEvalQuantized(AnetRuntimeContext* context, AnetRuntimeNode* node,
                      AnetRuntimePoolParams* params, const OpDataPooling* data,
                      const AnetRuntimeEvalTensor* input, AnetRuntimeEvalTensor* output) {

  const int stride_height = params->stride_height;
  const int stride_width = params->stride_width;
  const int filter_height = params->filter_height;
  const int filter_width = params->filter_width;
  const int activation_min = data->activation_min;
  const int activation_max = data->activation_max;
  const int pad_height = data->padding.height;
  const int pad_width = data->padding.width;

  const RuntimeShape& input_shape = anet_runtime::micro::GetTensorShape(input);
  const RuntimeShape& output_shape = anet_runtime::micro::GetTensorShape(output);
  ANET_RUNTIME_DCHECK_LE(activation_min, activation_max);
  ANET_RUNTIME_DCHECK_EQ(input_shape.DimensionsCount(), 4);
  ANET_RUNTIME_DCHECK_EQ(output_shape.DimensionsCount(), 4);
  const int batches = MatchingDim(input_shape, 0, output_shape, 0);
  const int depth = MatchingDim(input_shape, 3, output_shape, 3);
  const int input_height = input_shape.Dims(1);
  const int input_width = input_shape.Dims(2);
  const int output_height = output_shape.Dims(1);
  const int output_width = output_shape.Dims(2);

  const int8_t *input_data = anet_runtime::micro::GetTensorData<int8_t>(input);
  int8_t *output_data = anet_runtime::micro::GetTensorData<int8_t>(output);

  const int input_size = input_width * input_height * depth;
  const int output_size = output_width * output_height * depth;
  if (depth % 4 == 0) { // S3 version only supports channels multiple of 4
    for (int batch = 0; batch < batches; ++batch) {
      esp_nn_max_pool_s8(input_data, input_width, input_height,
                         output_data, output_width, output_height,
                         stride_width, stride_height,
                         filter_width, filter_height,
                         pad_width, pad_height,
                         activation_min, activation_max, depth);
      input_data += input_size;
      output_data += output_size;
    }
  } else {
    for (int batch = 0; batch < batches; ++batch) {
      esp_nn_max_pool_s8_ansi(input_data, input_width, input_height,
                              output_data, output_width, output_height,
                              stride_width, stride_height,
                              filter_width, filter_height,
                              pad_width, pad_height,
                              activation_min, activation_max, depth);
      input_data += input_size;
      output_data += output_size;
    }
  }
}
#endif

AnetRuntimeStatus AverageEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataPooling* data =
      static_cast<const OpDataPooling*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  long long start_time = esp_timer_get_time();
  // Inputs and outputs share the same type, guaranteed by the converter.
  switch (input->type) {
    case kAnetRuntimeFloat32:
      AveragePoolingEvalFloat(context, node, params, data, input, output);
      break;
    case kAnetRuntimeInt8:
#if ESP_NN
      AverageEvalQuantized(context, node, params, data, input, output);
#else
      AveragePoolingEvalQuantized<int8_t>(context, node, params, data, input,
                                          output);
#endif
      break;
    case kAnetRuntimeInt16:
      AveragePoolingEvalQuantized<int16_t>(context, node, params, data, input,
                                           output);
      break;
    default:
      ANET_RUNTIME_KERNEL_LOG(context, "Input type %s is not currently supported",
                         AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }
  pooling_total_time += esp_timer_get_time() - start_time;
  return kAnetRuntimeOk;
}

AnetRuntimeStatus MaxEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataPooling* data =
      static_cast<const OpDataPooling*>(node->user_data);

  const AnetRuntimeEvalTensor* input =
      micro::GetEvalInput(context, node, kPoolingInputTensor);
  AnetRuntimeEvalTensor* output =
      micro::GetEvalOutput(context, node, kPoolingOutputTensor);

  long long start_time = esp_timer_get_time();
  switch (input->type) {
    case kAnetRuntimeFloat32:
      MaxPoolingEvalFloat(context, node, params, data, input, output);
      break;
    case kAnetRuntimeInt8:
#if ESP_NN
      MaxEvalQuantized(context, node, params, data, input, output);
#else
      MaxPoolingEvalQuantized<int8_t>(context, node, params, data, input,
                                      output);
#endif
      break;
    case kAnetRuntimeInt16:
      MaxPoolingEvalQuantized<int16_t>(context, node, params, data, input,
                                       output);
      break;
    default:
      MicroPrintf("Type %s not currently supported.",
                  AnetRuntimeTypeGetName(input->type));
      return kAnetRuntimeError;
  }
  pooling_total_time += esp_timer_get_time() - start_time;
  return kAnetRuntimeOk;
}

void* PoolInit(AnetRuntimeContext* context, const char* buffer, size_t length) {
  ANET_RUNTIME_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpDataPooling));
}

}  // namespace

// PoolingPrepare plus a non-empty window: the esp-nn average pool divides
// by the window's pixel count.
static AnetRuntimeStatus EspPoolPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_STATUS(PoolingPrepare(context, node));
  const auto* params = static_cast<const AnetRuntimePoolParams*>(node->builtin_data);
  ANET_RUNTIME_ENSURE(context, params->filter_width > 0);
  ANET_RUNTIME_ENSURE(context, params->filter_height > 0);
  return kAnetRuntimeOk;
}

ANET_MICRO_RUNTIMERegistration Register_AVERAGE_POOL_2D() {
  return anet_runtime::micro::RegisterOp(PoolInit, EspPoolPrepare, AverageEval);
}

ANET_MICRO_RUNTIMERegistration Register_MAX_POOL_2D() {
  return anet_runtime::micro::RegisterOp(PoolInit, EspPoolPrepare, MaxEval);
}

}  // namespace micro
}  // namespace anet_runtime
