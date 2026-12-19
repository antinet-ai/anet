// Integer version of unidirectional sequence LSTM. Only the standard LSTM
// (defined in the keras LSTM layer, e.g., no peephole etc.) is supported here.
// Currently used by the 8 bits activation case only, except for fallbacks.

#include <algorithm>
#include <limits>

#include "arm_nnfunctions.h"
#include "anet_runtime/micro/kernels/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/lstm_eval.h"
#include "anet_runtime/micro/kernels/lstm_shared.h"
namespace anet_runtime {
namespace micro {
namespace {

struct OpData {
  OpDataLSTM params_ref;                 // Used for fallback implementation
  cmsis_nn_lstm_params params_cmsis_nn;  // Used for  CMSIS-NN implementation
};

LSTMBuffers<int16_t> CMSIS_NN_CreateLSTMBuffers(AnetRuntimeContext* context,
                                                const int* buffer_indices) {
  LSTMBuffers<int16_t> buffers;
  buffers.buffer0 = reinterpret_cast<int16_t*>(
      context->GetScratchBuffer(context, buffer_indices[0]));
  buffers.buffer1 = reinterpret_cast<int16_t*>(
      context->GetScratchBuffer(context, buffer_indices[1]));
  buffers.buffer2 = reinterpret_cast<int16_t*>(
      context->GetScratchBuffer(context, buffer_indices[2]));

  return buffers;
}

void CMSIS_NN_VectorSum(int32_t* kernel_sum, const int32_t size1,
                        const int32_t size2, const int8_t* weights,
                        const int32_t offset, const int32_t* biases) {
  arm_vector_sum_s8(kernel_sum, size1, size2, weights, offset, 0, biases);
}

void CMSIS_NN_VectorSum(int64_t* kernel_sum, const int32_t size1,
                        const int32_t size2, const int8_t* weights,
                        const int32_t offset, const int64_t* biases) {
  arm_vector_sum_s8_s64(kernel_sum, size1, size2, weights, offset, biases);
}

template <typename BiasType>
AnetRuntimeStatus CMSIS_NN_PortOpData(AnetRuntimeContext* context, OpDataLSTM* params_ref,
                                 const LSTMKernelContents& kernel_content,
                                 cmsis_nn_lstm_params* params_cmsis_nn) {
  // Unwrap pointers
  const BiasType* input_gate_bias =
      anet_runtime::micro::GetOptionalTensorData<BiasType>(
          kernel_content.GetInternalTensor(kLstmInputGateBiasTensor));
  const BiasType* forget_gate_bias =
      anet_runtime::micro::GetOptionalTensorData<BiasType>(
          kernel_content.GetInternalTensor(kLstmForgetGateBiasTensor));
  const BiasType* cell_gate_bias =
      anet_runtime::micro::GetOptionalTensorData<BiasType>(
          kernel_content.GetInternalTensor(kLstmCellGateBiasTensor));
  const BiasType* output_gate_bias =
      anet_runtime::micro::GetOptionalTensorData<BiasType>(
          kernel_content.GetInternalTensor(kLstmOutputGateBiasTensor));

  const int8_t* input_to_input_weights =
      anet_runtime::micro::GetOptionalTensorData<int8_t>(
          kernel_content.GetInternalTensor(kLstmInputToInputWeightsTensor));
  const int8_t* input_to_forget_weights =
      anet_runtime::micro::GetOptionalTensorData<int8_t>(
          kernel_content.GetInternalTensor(kLstmInputToForgetWeightsTensor));
  const int8_t* input_to_cell_weights =
      anet_runtime::micro::GetOptionalTensorData<int8_t>(
          kernel_content.GetInternalTensor(kLstmInputToCellWeightsTensor));
  const int8_t* input_to_output_weights =
      anet_runtime::micro::GetOptionalTensorData<int8_t>(
          kernel_content.GetInternalTensor(kLstmInputToOutputWeightsTensor));

  const int8_t* recurrent_to_input_weights =
      anet_runtime::micro::GetOptionalTensorData<int8_t>(
          kernel_content.GetInternalTensor(kLstmRecurrentToInputWeightsTensor));
  const int8_t* recurrent_to_forget_weights =
      anet_runtime::micro::GetOptionalTensorData<int8_t>(
          kernel_content.GetInternalTensor(
              kLstmRecurrentToForgetWeightsTensor));
  const int8_t* recurrent_to_cell_weights =
      anet_runtime::micro::GetOptionalTensorData<int8_t>(
          kernel_content.GetInternalTensor(kLstmRecurrentToCellWeightsTensor));
  const int8_t* recurrent_to_output_weights =
      anet_runtime::micro::GetOptionalTensorData<int8_t>(
          kernel_content.GetInternalTensor(
              kLstmRecurrentToOutputWeightsTensor));

  int32_t size_data = params_ref->size_info.input_dimension;
  int32_t size_hidden = params_ref->size_info.state_dimension;

  BiasType* input_data_kernel_sum{
      static_cast<BiasType*>(context->AllocatePersistentBuffer(
          context, size_hidden * sizeof(BiasType)))};
  BiasType* forget_data_kernel_sum{
      static_cast<BiasType*>(context->AllocatePersistentBuffer(
          context, size_hidden * sizeof(BiasType)))};
  BiasType* cell_data_kernel_sum{
      static_cast<BiasType*>(context->AllocatePersistentBuffer(
          context, size_hidden * sizeof(BiasType)))};
  BiasType* output_data_kernel_sum{
      static_cast<BiasType*>(context->AllocatePersistentBuffer(
          context, size_hidden * sizeof(BiasType)))};

  BiasType* input_hidden_kernel_sum{
      static_cast<BiasType*>(context->AllocatePersistentBuffer(
          context, size_hidden * sizeof(BiasType)))};
  BiasType* forget_hidden_kernel_sum{
      static_cast<BiasType*>(context->AllocatePersistentBuffer(
          context, size_hidden * sizeof(BiasType)))};
  BiasType* cell_hidden_kernel_sum = {
      static_cast<BiasType*>(context->AllocatePersistentBuffer(
          context, size_hidden * sizeof(BiasType)))};
  BiasType* output_hidden_kernel_sum = {
      static_cast<BiasType*>(context->AllocatePersistentBuffer(
          context, size_hidden * sizeof(BiasType)))};

  // Compute effective biases
  CMSIS_NN_VectorSum(
      input_data_kernel_sum, size_data, size_hidden, input_to_input_weights,
      params_ref->input_gate_parameters.input_fc_params.input_offset,
      input_gate_bias);

  CMSIS_NN_VectorSum(
      forget_data_kernel_sum, size_data, size_hidden, input_to_forget_weights,
      params_ref->forget_gate_parameters.input_fc_params.input_offset,
      forget_gate_bias);

  CMSIS_NN_VectorSum(
      cell_data_kernel_sum, size_data, size_hidden, input_to_cell_weights,
      params_ref->cell_gate_parameters.input_fc_params.input_offset,
      cell_gate_bias);

  CMSIS_NN_VectorSum(
      output_data_kernel_sum, size_data, size_hidden, input_to_output_weights,
      params_ref->output_gate_parameters.input_fc_params.input_offset,
      output_gate_bias);

  CMSIS_NN_VectorSum(
      input_hidden_kernel_sum, size_hidden, size_hidden,
      recurrent_to_input_weights,
      -params_ref->inter_gate_parameters.output_mul_params.output_offset,
      nullptr);

  CMSIS_NN_VectorSum(
      forget_hidden_kernel_sum, size_hidden, size_hidden,
      recurrent_to_forget_weights,
      -params_ref->inter_gate_parameters.output_mul_params.output_offset,
      nullptr);

  CMSIS_NN_VectorSum(
      cell_hidden_kernel_sum, size_hidden, size_hidden,
      recurrent_to_cell_weights,
      -params_ref->inter_gate_parameters.output_mul_params.output_offset,
      nullptr);

  CMSIS_NN_VectorSum(
      output_hidden_kernel_sum, size_hidden, size_hidden,
      recurrent_to_output_weights,
      -params_ref->inter_gate_parameters.output_mul_params.output_offset,
      nullptr);

  // Create input gate parameters
  cmsis_nn_lstm_gate gate_input{
      params_ref->input_gate_parameters.input_fc_params.output_multiplier,
      params_ref->input_gate_parameters.input_fc_params.output_shift,
      input_to_input_weights,
      input_data_kernel_sum,
      params_ref->input_gate_parameters.recurrent_fc_params.output_multiplier,
      params_ref->input_gate_parameters.recurrent_fc_params.output_shift,
      recurrent_to_input_weights,
      input_hidden_kernel_sum,
      input_gate_bias,
      ARM_SIGMOID};

  // Create forget gate parameters
  cmsis_nn_lstm_gate gate_forget{
      params_ref->forget_gate_parameters.input_fc_params.output_multiplier,
      params_ref->forget_gate_parameters.input_fc_params.output_shift,
      input_to_forget_weights,
      forget_data_kernel_sum,
      params_ref->forget_gate_parameters.recurrent_fc_params.output_multiplier,
      params_ref->forget_gate_parameters.recurrent_fc_params.output_shift,
      recurrent_to_forget_weights,
      forget_hidden_kernel_sum,
      forget_gate_bias,
      ARM_SIGMOID};

  auto cell_gate_nonlinear_type =
      (params_ref->cell_gate_nonlinear_type == kAnetRuntimeActTanh) ? ARM_TANH
                                                               : ARM_SIGMOID;
  // Create cell gate parameters
  cmsis_nn_lstm_gate gate_cell{
      params_ref->cell_gate_parameters.input_fc_params.output_multiplier,
      params_ref->cell_gate_parameters.input_fc_params.output_shift,
      input_to_cell_weights,
      cell_data_kernel_sum,
      params_ref->cell_gate_parameters.recurrent_fc_params.output_multiplier,
      params_ref->cell_gate_parameters.recurrent_fc_params.output_shift,
      recurrent_to_cell_weights,
      cell_hidden_kernel_sum,
      cell_gate_bias,
      cell_gate_nonlinear_type};

  // Create output gate parameters
  cmsis_nn_lstm_gate gate_output{
      params_ref->output_gate_parameters.input_fc_params.output_multiplier,
      params_ref->output_gate_parameters.input_fc_params.output_shift,
      input_to_output_weights,
      output_data_kernel_sum,
      params_ref->output_gate_parameters.recurrent_fc_params.output_multiplier,
      params_ref->output_gate_parameters.recurrent_fc_params.output_shift,
      recurrent_to_output_weights,
      output_hidden_kernel_sum,
      output_gate_bias,
      ARM_SIGMOID};

  // Create the complete lstm data struct
  *params_cmsis_nn = {
      params_ref->size_info.time_major,
      params_ref->size_info.batch_size,
      params_ref->size_info.time_steps,
      params_ref->size_info.input_dimension,
      params_ref->size_info.state_dimension,
      params_ref->forget_gate_parameters.input_fc_params.input_offset,
      params_ref->inter_gate_parameters.forget_cell_mul_params
          .output_multiplier,
      params_ref->inter_gate_parameters.forget_cell_mul_params.output_shift,
      params_ref->inter_gate_parameters.input_mul_params.output_multiplier,
      params_ref->inter_gate_parameters.input_mul_params.output_shift,
      params_ref->cell_state_info.quantized_cell_clip,
      params_ref->cell_state_info.cell_state_scale_power,
      params_ref->inter_gate_parameters.output_mul_params.output_multiplier,
      params_ref->inter_gate_parameters.output_mul_params.output_shift,
      params_ref->inter_gate_parameters.output_mul_params.output_offset,
      gate_forget,
      gate_input,
      gate_cell,
      gate_output};

  return kAnetRuntimeOk;
}

AnetRuntimeStatus CMSIS_NN_EvalInteger8x8_16Lstm(
    const OpData& op_data, const LSTMKernelContents& kernel_content,
    const LSTMBuffers<int16_t>& buffers) {
  ANET_RUNTIME_DCHECK(
      kernel_content.GetInternalTensor(kLstmInputTensor)->dims->size >= 2 &&
      kernel_content.GetInternalTensor(kLstmInputTensor)->dims->size <= 3);

  const int8_t* input = anet_runtime::micro::GetOptionalTensorData<int8_t>(
      kernel_content.GetInternalTensor(kLstmInputTensor));
  int8_t* output =
      anet_runtime::micro::GetTensorData<int8_t>(kernel_content.output_tensor);

  // Create lstm buffer struct
  cmsis_nn_lstm_context cmsis_buffers = {};
  cmsis_buffers.temp1 = reinterpret_cast<int16_t*>(buffers.buffer0);
  cmsis_buffers.temp2 = reinterpret_cast<int16_t*>(buffers.buffer1);
  cmsis_buffers.cell_state = reinterpret_cast<int16_t*>(buffers.buffer2);

  if (arm_lstm_unidirectional_s8(input, output, &op_data.params_cmsis_nn,
                                 &cmsis_buffers) != ARM_CMSIS_NN_SUCCESS) {
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus CMSIS_NN_EvalInteger16x8_16Lstm(
    const OpData& op_data, const LSTMKernelContents& kernel_content,
    const LSTMBuffers<int16_t>& buffers) {
  ANET_RUNTIME_DCHECK(
      kernel_content.GetInternalTensor(kLstmInputTensor)->dims->size >= 2 &&
      kernel_content.GetInternalTensor(kLstmInputTensor)->dims->size <= 3);

  const int16_t* input = anet_runtime::micro::GetOptionalTensorData<int16_t>(
      kernel_content.GetInternalTensor(kLstmInputTensor));
  int16_t* output =
      anet_runtime::micro::GetTensorData<int16_t>(kernel_content.output_tensor);

  // Create lstm buffer struct
  cmsis_nn_lstm_context cmsis_buffers = {};
  cmsis_buffers.temp1 = reinterpret_cast<int16_t*>(buffers.buffer0);
  cmsis_buffers.temp2 = reinterpret_cast<int16_t*>(buffers.buffer1);
  cmsis_buffers.cell_state = reinterpret_cast<int16_t*>(buffers.buffer2);

  if (arm_lstm_unidirectional_s16(input, output, &op_data.params_cmsis_nn,
                                  &cmsis_buffers) != ARM_CMSIS_NN_SUCCESS) {
    return kAnetRuntimeError;
  }

  return kAnetRuntimeOk;
}

/*Kernel functions*/
void* UnidirectionalSequenceLstmInit(AnetRuntimeContext* context, const char* buffer,
                                     size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

AnetRuntimeStatus UnidirectionalSequenceLstmPrepare(AnetRuntimeContext* context,
                                               AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, node->outputs->size, 1);
  ANET_RUNTIME_ENSURE_EQ(context, node->inputs->size, 24);

  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  OpData* op_data = reinterpret_cast<OpData*>(node->user_data);
  OpDataLSTM* op_data_lstm = &op_data->params_ref;

  const auto* builtin_data =
      static_cast<AnetRuntimeUnidirectionalSequenceLSTMParams*>(node->builtin_data);
  // All TempAnetRuntimeTensors will be deallocated through the destructor.
  LstmTensors lstm_tensors(context, node);
  ANET_RUNTIME_ENSURE_OK(context, lstm_tensors.ValidateTensorStatus(context));
  // Additional validation of weights and biases.
  // ValidateTensorStatus() ensures no tensor is <nullptr>.
  for (size_t i = 1; i < 9; i++) {
    // check weight
    ANET_RUNTIME_ENSURE(context,
                   IsConstantTensor(lstm_tensors.GetInternalTensor(i)));
  }
  for (size_t i = 12; i < 16; i++) {
    // check bias
    ANET_RUNTIME_ENSURE(context,
                   IsConstantTensor(lstm_tensors.GetInternalTensor(i)));
  }

  op_data_lstm->cell_gate_nonlinear_type = builtin_data->activation;
  ANET_RUNTIME_ENSURE(context, LstmShapesHaveSizeInfoRanks(
                                   lstm_tensors.GetInternalTensor(kLstmInputTensor)->dims,
                                   lstm_tensors.HiddenStateTensor()->dims));
  op_data_lstm->size_info =
      CreateLstmSizeInfo(builtin_data->time_major,
                         lstm_tensors.GetInternalTensor(kLstmInputTensor)->dims,
                         lstm_tensors.HiddenStateTensor()->dims);

  const AnetRuntimeTensor* input = lstm_tensors.GetInternalTensor(kLstmInputTensor);
  const auto activation_type = input->type;

  ANET_RUNTIME_ENSURE_OK(context, ValidateTensorSize(context, lstm_tensors,
                                                op_data_lstm->size_info));

  auto cell_state_type =
      lstm_tensors.GetInternalTensor(kLstmCellStateTensor)->type;
  if (cell_state_type == kAnetRuntimeFloat32) {
    op_data_lstm->cell_state_info =
        CreateLstmCellStateInfoFloat(builtin_data->cell_clip);
    ANET_RUNTIME_ENSURE_OK(context, PrepareGateParametersFloat(context, lstm_tensors,
                                                          op_data_lstm));
  } else if (cell_state_type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE(context, LstmCellStateIsRepresentable(
                                     lstm_tensors.CellStateTensor()->params.scale,
                                     builtin_data->cell_clip));
    op_data_lstm->cell_state_info = CreateLstmCellStateInfo(
        lstm_tensors.CellStateTensor()->params.scale, builtin_data->cell_clip);
    ANET_RUNTIME_ENSURE_OK(context, PrepareGateParametersInteger(
                                   context, lstm_tensors, op_data_lstm));
  } else {
    MicroPrintf(
        "Cell state type %s (%d) not supported. The quantized Unidirectional "
        "Sequence LSTM Op only support int16 cell state",
        AnetRuntimeTypeGetName(cell_state_type), cell_state_type);
    return kAnetRuntimeError;
  }

  size_t number_of_buffers;
  if (activation_type == kAnetRuntimeInt8 && cell_state_type == kAnetRuntimeInt16) {
    auto kernel_content = CreateLSTMKernelContent(context, node);
    number_of_buffers = 3;
    CMSIS_NN_PortOpData<int32_t>(context, op_data_lstm, kernel_content,
                                 &op_data->params_cmsis_nn);
  } else if (activation_type == kAnetRuntimeInt16 &&
             cell_state_type == kAnetRuntimeInt16) {
    auto kernel_content = CreateLSTMKernelContent(context, node);
    number_of_buffers = 3;
    CMSIS_NN_PortOpData<int64_t>(context, op_data_lstm, kernel_content,
                                 &op_data->params_cmsis_nn);
  } else {
    number_of_buffers = 4;
  }

  for (size_t i = 0; i < number_of_buffers; i++) {
    ANET_RUNTIME_ENSURE_OK(context, context->RequestScratchBufferInArena(
                                   context,
                                   op_data_lstm->size_info.batch_size *
                                       op_data_lstm->size_info.state_dimension *
                                       AnetRuntimeTypeGetSize(cell_state_type),
                                   &(op_data_lstm->buffer_indices[i])));
  }

  return kAnetRuntimeOk;
}

AnetRuntimeStatus UnidirectionalSequenceLstmEval(AnetRuntimeContext* context,
                                            AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& op_data = *reinterpret_cast<const OpData*>(node->user_data);
  const OpDataLSTM& op_data_lstm = op_data.params_ref;

  auto kernel_content = CreateLSTMKernelContent(context, node);

  const auto activation_type =
      kernel_content.internal_tensors[kLstmInputTensor]->type;
  const auto weight_type =
      kernel_content.internal_tensors[kLstmInputToInputWeightsTensor]->type;

  switch (activation_type) {
    case kAnetRuntimeFloat32: {
      LSTMBuffers<float> buffers =
          CreateLSTMBuffers<float>(context, op_data_lstm.buffer_indices);
      EvalLstm<float, float, float, float>(op_data_lstm, kernel_content,
                                           buffers);
      break;
    }
    case kAnetRuntimeInt8: {
      switch (weight_type) {
        case kAnetRuntimeInt8: {
          // 8(activation)x8(weight)->16(cell) LSTM with 32 bits bias
          LSTMBuffers<int16_t> buffers =
              CMSIS_NN_CreateLSTMBuffers(context, op_data_lstm.buffer_indices);
          CMSIS_NN_EvalInteger8x8_16Lstm(op_data, kernel_content, buffers);
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      AnetRuntimeTypeGetName(weight_type), activation_type);
          return kAnetRuntimeError;
        }
      }
      break;
    }
    case kAnetRuntimeInt16: {
      switch (weight_type) {
        case kAnetRuntimeInt8: {
          // 16(activation)x8(weight)->16(cell) LSTM with 64 bits bias
          LSTMBuffers<int16_t> buffers =
              CMSIS_NN_CreateLSTMBuffers(context, op_data_lstm.buffer_indices);
          CMSIS_NN_EvalInteger16x8_16Lstm(op_data, kernel_content, buffers);
          break;
        }
        default: {
          MicroPrintf("Filter type %s (%d) not supported.",
                      AnetRuntimeTypeGetName(weight_type), weight_type);
          return kAnetRuntimeError;
        }
      }
      break;
    }
    default: {
      MicroPrintf("Input type %s (%d) not supported.",
                  AnetRuntimeTypeGetName(activation_type), activation_type);
      return kAnetRuntimeError;
    }
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus UnidirectionalSequenceLstmEvalInt8(AnetRuntimeContext* context,
                                                AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& op_data = *reinterpret_cast<const OpData*>(node->user_data);
  const OpDataLSTM& op_data_lstm = op_data.params_ref;
  auto kernel_content = CreateLSTMKernelContent(context, node);
  const auto activation_type =
      kernel_content.internal_tensors[kLstmInputTensor]->type;
  const auto weight_type =
      kernel_content.internal_tensors[kLstmInputToInputWeightsTensor]->type;

  ANET_RUNTIME_DCHECK(weight_type == kAnetRuntimeInt16 &&
                "Only int16 filter type supported.");

  if (activation_type == kAnetRuntimeInt8) {
    LSTMBuffers<int16_t> buffers =
        CMSIS_NN_CreateLSTMBuffers(context, op_data_lstm.buffer_indices);

    return CMSIS_NN_EvalInteger8x8_16Lstm(op_data, kernel_content, buffers);
  } else {
    MicroPrintf("Input type %s (%d) not supported.",
                AnetRuntimeTypeGetName(activation_type), activation_type);
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus UnidirectionalSequenceLstmEvalInt16(AnetRuntimeContext* context,
                                                 AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpData& op_data = *reinterpret_cast<const OpData*>(node->user_data);
  const OpDataLSTM& op_data_lstm = op_data.params_ref;
  auto kernel_content = CreateLSTMKernelContent(context, node);
  const auto activation_type =
      kernel_content.internal_tensors[kLstmInputTensor]->type;
  const auto weight_type =
      kernel_content.internal_tensors[kLstmInputToInputWeightsTensor]->type;

  ANET_RUNTIME_DCHECK(weight_type == kAnetRuntimeInt16 &&
                "Only int16 filter type supported.");

  if (activation_type == kAnetRuntimeInt16) {
    LSTMBuffers<int16_t> buffers =
        CMSIS_NN_CreateLSTMBuffers(context, op_data_lstm.buffer_indices);

    return CMSIS_NN_EvalInteger16x8_16Lstm(op_data, kernel_content, buffers);
  } else {
    MicroPrintf("Input type %s (%d) not supported.",
                AnetRuntimeTypeGetName(activation_type), activation_type);
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_UNIDIRECTIONAL_SEQUENCE_LSTM() {
  return anet_runtime::micro::RegisterOp(UnidirectionalSequenceLstmInit,
                                   UnidirectionalSequenceLstmPrepare,
                                   UnidirectionalSequenceLstmEval);
}

ANET_MICRO_RUNTIMERegistration Register_UNIDIRECTIONAL_SEQUENCE_LSTM_INT8() {
  return anet_runtime::micro::RegisterOp(UnidirectionalSequenceLstmInit,
                                   UnidirectionalSequenceLstmPrepare,
                                   UnidirectionalSequenceLstmEvalInt8);
}

ANET_MICRO_RUNTIMERegistration Register_UNIDIRECTIONAL_SEQUENCE_LSTM_INT16() {
  return anet_runtime::micro::RegisterOp(UnidirectionalSequenceLstmInit,
                                   UnidirectionalSequenceLstmPrepare,
                                   UnidirectionalSequenceLstmEvalInt16);
}

}  // namespace micro
}  // namespace anet_runtime
