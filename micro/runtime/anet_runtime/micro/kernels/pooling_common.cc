#include <cstdint>
#include <limits>

#include "anet_runtime/micro/builtin_op_data.h"
#include "anet_runtime/micro/kernels/internal/reference/integer_ops/pooling.h"
#include "anet_runtime/micro/kernels/internal/reference/pooling.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/padding.h"
#include "anet_runtime/micro/kernels/pooling.h"

namespace anet_runtime {
namespace micro {
const int kPoolingInputTensor = 0;
const int kPoolingOutputTensor = 0;

AnetRuntimeStatus CalculateOpDataPooling(AnetRuntimeContext* context,
                                         const AnetRuntimePoolParams* params,
                                         const AnetRuntimeTensor* input,
                                         const AnetRuntimeTensor* output,
                                         OpDataPooling* data) {
  // input: batch, height, width, channel
  int height = SizeOfDimension(input, 1);
  int width = SizeOfDimension(input, 2);

  int out_height, out_width;

  ANET_RUNTIME_ENSURE_STATUS(ComputePaddingHeightWidthChecked(
      params->stride_height, params->stride_width,
      /*dilation_rate_height=*/1,
      /*dilation_rate_width=*/1, height, width, params->filter_height,
      params->filter_width, params->padding, &out_height, &out_width,
      &data->padding));
  // Evaluation places each output row and column at position * stride in an
  // int, clipping the window to the input.
  ANET_RUNTIME_ENSURE(context,
                      static_cast<int64_t>(SizeOfDimension(output, 1)) *
                              params->stride_height <=
                          std::numeric_limits<int32_t>::max());
  ANET_RUNTIME_ENSURE(
      context,
      static_cast<int64_t>(SizeOfDimension(output, 2)) * params->stride_width <=
          std::numeric_limits<int32_t>::max());

  return kAnetRuntimeOk;
}

AnetRuntimeStatus PoolingPrepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  auto* params = reinterpret_cast<AnetRuntimePoolParams*>(node->builtin_data);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  OpDataPooling* data = static_cast<OpDataPooling*>(node->user_data);

  MicroContext* micro_context = GetMicroContext(context);

  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kPoolingInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kPoolingOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(input), 4);
  ANET_RUNTIME_ENSURE_EQ(context, NumDimensions(output), 4);
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(input, 0),
                         SizeOfDimension(output, 0));
  ANET_RUNTIME_ENSURE_EQ(context, SizeOfDimension(input, 3),
                         SizeOfDimension(output, 3));

  ANET_RUNTIME_ENSURE_STATUS(
      CalculateOpDataPooling(context, params, input, output, data));

  // check if input, output quantization params are same.
  if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    const double scale_diff =
        std::abs(static_cast<double>(input->params.scale) -
                 static_cast<double>(output->params.scale));
    ANET_RUNTIME_ENSURE(context, scale_diff <= 1.0e-6);
    ANET_RUNTIME_ENSURE(context,
                   input->params.zero_point == output->params.zero_point);
  }

  if (input->type == kAnetRuntimeFloat32) {
    CalculateActivationRange(params->activation, &data->activation_min_f32,
                             &data->activation_max_f32);
  } else if (input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) {
    CalculateActivationRangeQuantized(context, params->activation, output,
                                      &data->activation_min,
                                      &data->activation_max);
  } else {
    MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                input->type);
    return kAnetRuntimeError;
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);

  return kAnetRuntimeOk;
}

void AveragePoolingEvalFloat(const AnetRuntimeContext* context,
                             const AnetRuntimeNode* node,
                             const AnetRuntimePoolParams* params,
                             const OpDataPooling* data,
                             const AnetRuntimeEvalTensor* input,
                             AnetRuntimeEvalTensor* output) {
  PoolParams op_params;
  op_params.stride_height = params->stride_height;
  op_params.stride_width = params->stride_width;
  op_params.filter_height = params->filter_height;
  op_params.filter_width = params->filter_width;
  op_params.padding_values.height = data->padding.height;
  op_params.padding_values.width = data->padding.width;
  op_params.float_activation_min = data->activation_min_f32;
  op_params.float_activation_max = data->activation_max_f32;
  reference_ops::AveragePool(op_params, anet_runtime::micro::GetTensorShape(input),
                             anet_runtime::micro::GetTensorData<float>(input),
                             anet_runtime::micro::GetTensorShape(output),
                             anet_runtime::micro::GetTensorData<float>(output));
}

void MaxPoolingEvalFloat(AnetRuntimeContext* context, AnetRuntimeNode* node,
                         AnetRuntimePoolParams* params, const OpDataPooling* data,
                         const AnetRuntimeEvalTensor* input,
                         AnetRuntimeEvalTensor* output) {
  anet_runtime::micro::PoolParams op_params;
  op_params.stride_height = params->stride_height;
  op_params.stride_width = params->stride_width;
  op_params.filter_height = params->filter_height;
  op_params.filter_width = params->filter_width;
  op_params.padding_values.height = data->padding.height;
  op_params.padding_values.width = data->padding.width;
  op_params.float_activation_min = data->activation_min_f32;
  op_params.float_activation_max = data->activation_max_f32;
  reference_ops::MaxPool(op_params, anet_runtime::micro::GetTensorShape(input),
                         anet_runtime::micro::GetTensorData<float>(input),
                         anet_runtime::micro::GetTensorShape(output),
                         anet_runtime::micro::GetTensorData<float>(output));
}

}  // namespace micro
}  // namespace anet_runtime
