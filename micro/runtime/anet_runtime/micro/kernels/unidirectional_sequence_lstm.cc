// Integer version of unidirectional sequence lstm. Only the standard LSTM
// (defined in the keras LSTM layer, e.g., no peephole etc.) is supported here.
// Currently used by the 16 bits activation case only

#include <algorithm>
#include <limits>

#include "anet_runtime/micro/kernels/fully_connected.h"
#include "anet_runtime/micro/kernels/internal/quantization_util.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/lstm_eval.h"
#include "anet_runtime/micro/kernels/lstm_shared.h"

namespace anet_runtime {
namespace micro {
namespace {
/*Helper Functions*/

/*Kernel functions*/

void* UnidirectionalSequenceLstmInit(AnetRuntimeContext* context, const char* buffer,
                                     size_t length) {
  return context->AllocatePersistentBuffer(context, sizeof(OpDataLSTM));
}

AnetRuntimeStatus UnidirectionalSequenceLstmPrepare(AnetRuntimeContext* context,
                                               AnetRuntimeNode* node) {
  ANET_RUNTIME_ENSURE_EQ(context, node->outputs->size, 1);
  ANET_RUNTIME_ENSURE_EQ(context, node->inputs->size, 24);

  ANET_RUNTIME_DCHECK(node->builtin_data != nullptr);
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);

  OpDataLSTM* op_data = reinterpret_cast<OpDataLSTM*>(node->user_data);
  const auto* builtin_data =
      static_cast<AnetRuntimeUnidirectionalSequenceLSTMParams*>(node->builtin_data);
  // All TempAnetRuntimeTensors will be deallocated through the destructor.
  LstmTensors lstm_tensors(context, node);
  ANET_RUNTIME_ENSURE_OK(context, lstm_tensors.ValidateTensorStatus(context));

  op_data->cell_gate_nonlinear_type = builtin_data->activation;
  ANET_RUNTIME_ENSURE(context, LstmShapesHaveSizeInfoRanks(
                                   lstm_tensors.GetInternalTensor(kLstmInputTensor)->dims,
                                   lstm_tensors.HiddenStateTensor()->dims));
  op_data->size_info =
      CreateLstmSizeInfo(builtin_data->time_major,
                         lstm_tensors.GetInternalTensor(kLstmInputTensor)->dims,
                         lstm_tensors.HiddenStateTensor()->dims);
  ANET_RUNTIME_ENSURE_OK(
      context, ValidateTensorSize(context, lstm_tensors, op_data->size_info));

  // Create cell state information and gate parameters (Fully Connected and Mul)
  auto cell_state_type =
      lstm_tensors.GetInternalTensor(kLstmCellStateTensor)->type;
  if (cell_state_type == kAnetRuntimeFloat32) {
    op_data->cell_state_info =
        CreateLstmCellStateInfoFloat(builtin_data->cell_clip);
    ANET_RUNTIME_ENSURE_OK(
        context, PrepareGateParametersFloat(context, lstm_tensors, op_data));
  } else if (cell_state_type == kAnetRuntimeInt16) {
    ANET_RUNTIME_ENSURE(context, LstmCellStateIsRepresentable(
                                     lstm_tensors.CellStateTensor()->params.scale,
                                     builtin_data->cell_clip));
    op_data->cell_state_info = CreateLstmCellStateInfo(
        lstm_tensors.CellStateTensor()->params.scale, builtin_data->cell_clip);
    ANET_RUNTIME_ENSURE_OK(
        context, PrepareGateParametersInteger(context, lstm_tensors, op_data));
  } else {
    MicroPrintf(
        "Cell state type %s (%d) not supported. The quantized Unidirectional "
        "Sequence LSTM Op only support int16 cell state",
        AnetRuntimeTypeGetName(cell_state_type), cell_state_type);
    return kAnetRuntimeError;
  }
  // request buffers (four buffers)
  for (size_t i = 0; i < 4; i++) {
    ANET_RUNTIME_ENSURE_OK(context, context->RequestScratchBufferInArena(
                                   context,
                                   op_data->size_info.batch_size *
                                       op_data->size_info.state_dimension *
                                       AnetRuntimeTypeGetSize(cell_state_type),
                                   &(op_data->buffer_indices[i])));
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus UnidirectionalSequenceLstmEval(AnetRuntimeContext* context,
                                            AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  const OpDataLSTM& op_data = *reinterpret_cast<OpDataLSTM*>(node->user_data);
  auto kernel_content = CreateLSTMKernelContent(context, node);

  const auto activation_type =
      kernel_content.internal_tensors[kLstmInputTensor]->type;
  const auto weight_type =
      kernel_content.internal_tensors[kLstmInputToInputWeightsTensor]->type;

  switch (activation_type) {
    case kAnetRuntimeFloat32: {
      LSTMBuffers<float> buffers =
          CreateLSTMBuffers<float>(context, op_data.buffer_indices);
      EvalLstm<float, float, float, float>(op_data, kernel_content, buffers);
      break;
    }
    case kAnetRuntimeInt8: {
      switch (weight_type) {
        case kAnetRuntimeInt8: {
          // 8(activation)x8(weight)->16(cell) LSTM with 32 bits bias
          LSTMBuffers<int16_t> buffers =
              CreateLSTMBuffers<int16_t>(context, op_data.buffer_indices);
          EvalLstm<int8_t, int8_t, int16_t, int32_t>(op_data, kernel_content,
                                                     buffers);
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
              CreateLSTMBuffers<int16_t>(context, op_data.buffer_indices);
          EvalLstm<int16_t, int8_t, int16_t, int64_t>(op_data, kernel_content,
                                                      buffers);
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

}  // namespace

ANET_MICRO_RUNTIMERegistration Register_UNIDIRECTIONAL_SEQUENCE_LSTM() {
  return anet_runtime::micro::RegisterOp(UnidirectionalSequenceLstmInit,
                                   UnidirectionalSequenceLstmPrepare,
                                   UnidirectionalSequenceLstmEval);
}
}  // namespace micro
}  // namespace anet_runtime
