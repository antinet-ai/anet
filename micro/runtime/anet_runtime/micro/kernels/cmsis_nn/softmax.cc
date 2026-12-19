#include "anet_runtime/micro/kernels/softmax.h"

#include <new>

#include "arm_nnfunctions.h"
#include "anet_runtime/micro/compatibility.h"
#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/internal/reference/softmax.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"

namespace anet_runtime {
namespace micro {
namespace {

struct CMSISNNSoftmaxParams {
  SoftmaxParams softmax_params;
  int32_t num_rows;
  int32_t row_size;
};

void* Init(AnetRuntimeContext* context, const char* buffer, size_t length) {
  void* data =
      context->AllocatePersistentBuffer(context, sizeof(CMSISNNSoftmaxParams));
  if (data == nullptr) {
    return nullptr;
  }
  return new (data) CMSISNNSoftmaxParams();
}

AnetRuntimeStatus Prepare(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  MicroContext* micro_context = GetMicroContext(context);

  ANET_RUNTIME_ENSURE_EQ(context, NumInputs(node), 1);
  ANET_RUNTIME_ENSURE_EQ(context, NumOutputs(node), 1);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kSoftmaxInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  ANET_RUNTIME_ENSURE(context, NumDimensions(input) >= 1);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kSoftmaxOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);

  ANET_RUNTIME_ENSURE_MSG(
      context,
      input->type == output->type ||
          (input->type == kAnetRuntimeInt8 && output->type == kAnetRuntimeInt16),
      "Input and output data types are not supported together.");
  ANET_RUNTIME_ENSURE_MSG(context,
                     input->type == kAnetRuntimeFloat32 ||
                         input->type == kAnetRuntimeInt16 ||
                         input->type == kAnetRuntimeInt8,
                     "Input data type not supported");

  ANET_RUNTIME_ENSURE(context, node->user_data != nullptr);
  CMSISNNSoftmaxParams* op_data =
      static_cast<CMSISNNSoftmaxParams*>(node->user_data);

  auto* params = static_cast<AnetRuntimeSoftmaxParams*>(node->builtin_data);
  auto ret_val = CalculateSoftmaxParams(context, input, output, params,
                                        &op_data->softmax_params);

  const auto input_shape = GetTensorShape(input);
  const auto output_shape = GetTensorShape(output);
  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);
  op_data->num_rows = outer_size;
  op_data->row_size = depth;

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  return ret_val;
}

AnetRuntimeStatus SoftmaxEval(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const CMSISNNSoftmaxParams& op_data =
      *static_cast<const CMSISNNSoftmaxParams*>(node->user_data);

  switch (input->type) {
    case kAnetRuntimeFloat32: {
      anet_runtime::micro::reference_ops::Softmax(
          op_data.softmax_params, anet_runtime::micro::GetTensorShape(input),
          anet_runtime::micro::GetTensorData<float>(input),
          anet_runtime::micro::GetTensorShape(output),
          anet_runtime::micro::GetTensorData<float>(output));
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt8: {
      if (output->type == kAnetRuntimeInt8) {
        arm_softmax_s8(anet_runtime::micro::GetTensorData<int8_t>(input),
                       op_data.num_rows, op_data.row_size,
                       op_data.softmax_params.input_multiplier,
                       op_data.softmax_params.input_left_shift,
                       op_data.softmax_params.diff_min,
                       anet_runtime::micro::GetTensorData<int8_t>(output));
      } else {
        arm_softmax_s8_s16(anet_runtime::micro::GetTensorData<int8_t>(input),
                           op_data.num_rows, op_data.row_size,
                           op_data.softmax_params.input_multiplier,
                           op_data.softmax_params.input_left_shift,
                           op_data.softmax_params.diff_min,
                           anet_runtime::micro::GetTensorData<int16_t>(output));
      }
      return kAnetRuntimeOk;
    }
    case kAnetRuntimeInt16: {
      const cmsis_nn_softmax_lut_s16 softmax_params = {
          .exp_lut = op_data.softmax_params.exp_lut,
          .one_by_one_lut = op_data.softmax_params.one_over_one_plus_x_lut};

      if (arm_softmax_s16(
              anet_runtime::micro::GetTensorData<int16_t>(input), op_data.num_rows,
              op_data.row_size, op_data.softmax_params.input_multiplier,
              op_data.softmax_params.input_left_shift, &softmax_params,
              anet_runtime::micro::GetTensorData<int16_t>(output)) !=
          ARM_CMSIS_NN_SUCCESS) {
        return kAnetRuntimeError;
      }
      return kAnetRuntimeOk;
    }
    default:
      MicroPrintf("Type %s (%d) not supported.", AnetRuntimeTypeGetName(input->type),
                  input->type);
      return kAnetRuntimeError;
  }
}

AnetRuntimeStatus SoftmaxEvalInt8(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const CMSISNNSoftmaxParams& op_data =
      *static_cast<const CMSISNNSoftmaxParams*>(node->user_data);

  arm_softmax_s8(anet_runtime::micro::GetTensorData<int8_t>(input), op_data.num_rows,
                 op_data.row_size, op_data.softmax_params.input_multiplier,
                 op_data.softmax_params.input_left_shift,
                 op_data.softmax_params.diff_min,
                 anet_runtime::micro::GetTensorData<int8_t>(output));

  return kAnetRuntimeOk;
}

AnetRuntimeStatus SoftmaxEvalInt8_Int16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const CMSISNNSoftmaxParams& op_data =
      *static_cast<const CMSISNNSoftmaxParams*>(node->user_data);

  arm_softmax_s8_s16(
      anet_runtime::micro::GetTensorData<int8_t>(input), op_data.num_rows,
      op_data.row_size, op_data.softmax_params.input_multiplier,
      op_data.softmax_params.input_left_shift, op_data.softmax_params.diff_min,
      anet_runtime::micro::GetTensorData<int16_t>(output));

  return kAnetRuntimeOk;
}

AnetRuntimeStatus SoftmaxEvalInt16(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kSoftmaxInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kSoftmaxOutputTensor);

  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const CMSISNNSoftmaxParams& op_data =
      *static_cast<const CMSISNNSoftmaxParams*>(node->user_data);

  const cmsis_nn_softmax_lut_s16 softmax_params = {
      .exp_lut = op_data.softmax_params.exp_lut,
      .one_by_one_lut = op_data.softmax_params.one_over_one_plus_x_lut};

  if (arm_softmax_s16(anet_runtime::micro::GetTensorData<int16_t>(input),
                      op_data.num_rows, op_data.row_size,
                      op_data.softmax_params.input_multiplier,
                      op_data.softmax_params.input_left_shift, &softmax_params,
                      anet_runtime::micro::GetTensorData<int16_t>(output)) !=
      ARM_CMSIS_NN_SUCCESS) {
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, SoftmaxEval);
}

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT8() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, SoftmaxEvalInt8);
}

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT8_INT16() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, SoftmaxEvalInt8_Int16);
}

ANET_MICRO_RUNTIMERegistration Register_SOFTMAX_INT16() {
  return anet_runtime::micro::RegisterOp(Init, Prepare, SoftmaxEvalInt16);
}

}  // namespace micro
}  // namespace anet_runtime
