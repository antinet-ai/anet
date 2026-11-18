#if defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)

#include <algorithm>
#include <cstdint>

#include "anet_runtime/micro/kernels/internal/common.h"
#include "anet_runtime/micro/kernels/internal/reference/reduce.h"
#include "anet_runtime/micro/kernels/internal/tensor_ctypes.h"
#include "anet_runtime/micro/kernels/kernel_util.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa.h"
#include "anet_runtime/micro/kernels/xtensa/xtensa_reduce.h"
#include "anet_runtime/micro/micro_common.h"
#include "anet_runtime/micro/micro_log.h"
#include "anet_runtime/micro/micro_utils.h"

namespace anet_runtime {
namespace micro {
namespace {

constexpr int kMaxSupportedDimsHifi = 4;

bool HasPositiveDims(const AnetRuntimeIntArray* dims) {
  for (int i = 0; i < dims->size; ++i) {
    if (dims->data[i] <= 0) {
      return false;
    }
  }
  return true;
}

bool CanUseHifiReduce(const AnetRuntimeTensor* input, const AnetRuntimeTensor* output,
                      const AnetRuntimeTensor* axis, XtensaReduceOpData* xt_data) {
  if (input->dims->size < 1 || input->dims->size > kMaxSupportedDimsHifi ||
      output->dims->size < 0 || output->dims->size > kMaxSupportedDimsHifi) {
    return false;
  }
  if (!HasPositiveDims(input->dims) || !HasPositiveDims(output->dims)) {
    return false;
  }
  if (!IsConstantTensor(axis)) {
    return false;
  }

  const int num_axis = ElementCount(*axis->dims);
  int num_resolved_axis = 0;
  if (!reference_ops::ResolveAxis(
          input->dims->size, anet_runtime::micro::GetTensorData<int>(axis), num_axis,
          xt_data->resolved_axis, &num_resolved_axis)) {
    return false;
  }
  if (num_resolved_axis <= 0 || num_resolved_axis > kMaxSupportedDimsHifi) {
    return false;
  }
  xt_data->num_resolved_axis = num_resolved_axis;
  return true;
}

}  // namespace

AnetRuntimeStatus ReducePrepareMaxHifi(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  auto* xt_data = static_cast<XtensaReduceOpData*>(node->user_data);
  xt_data->is_hifi_supported = false;

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kReduceInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kReduceOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* axis =
      micro_context->AllocateTempInputTensor(node, kReduceAxisTensor);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);
  if (input->type == kAnetRuntimeInt8) {
    const OpDataReduce& op_data = xt_data->reference_op_data;
    ANET_RUNTIME_ENSURE_EQ(context, static_cast<double>(op_data.input_scale),
                      static_cast<double>(op_data.output_scale));
    ANET_RUNTIME_ENSURE_EQ(context, op_data.input_zp, op_data.output_zp);
  }

  AnetRuntimeStatus status = kAnetRuntimeOk;
  if (input->type == kAnetRuntimeInt8 &&
      CanUseHifiReduce(input, output, axis, xt_data)) {
    const int required_scratch = xa_nn_reduce_getsize_nhwc(
        PREC_ASYM8S, input->dims->data, input->dims->size,
        xt_data->resolved_axis, xt_data->num_resolved_axis, REDUCE_MAX);
    if (required_scratch <= 0) {
      MicroPrintf("reduce_max_4D_asym8: xa_nn_reduce_getsize_nhwc failed");
      status = kAnetRuntimeError;
    } else {
      status = context->RequestScratchBufferInArena(
          context, required_scratch, &xt_data->scratch_tensor_index);
      if (status == kAnetRuntimeOk) {
        xt_data->is_hifi_supported = true;
      }
    }
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  return status;
}

AnetRuntimeStatus ReducePrepareMeanHifi(AnetRuntimeContext* context, AnetRuntimeNode* node) {
  ANET_RUNTIME_DCHECK(node->user_data != nullptr);
  auto* xt_data = static_cast<XtensaReduceOpData*>(node->user_data);
  const OpDataReduce& op_data = xt_data->reference_op_data;
  xt_data->is_hifi_supported = false;

  MicroContext* micro_context = GetMicroContext(context);
  AnetRuntimeTensor* input =
      micro_context->AllocateTempInputTensor(node, kReduceInputTensor);
  ANET_RUNTIME_ENSURE(context, input != nullptr);
  AnetRuntimeTensor* output =
      micro_context->AllocateTempOutputTensor(node, kReduceOutputTensor);
  ANET_RUNTIME_ENSURE(context, output != nullptr);
  AnetRuntimeTensor* axis =
      micro_context->AllocateTempInputTensor(node, kReduceAxisTensor);
  ANET_RUNTIME_ENSURE(context, axis != nullptr);

  ANET_RUNTIME_ENSURE_TYPES_EQ(context, input->type, output->type);

  AnetRuntimeStatus status = kAnetRuntimeOk;
  if ((input->type == kAnetRuntimeInt8 || input->type == kAnetRuntimeInt16) &&
      CanUseHifiReduce(input, output, axis, xt_data)) {
    int64_t num_elements_in_axis = 0;
    if (reduce_utils::CheckedReducedElementCount(
            input->dims->data, input->dims->size, xt_data->resolved_axis,
            xt_data->num_resolved_axis, num_elements_in_axis) &&
        num_elements_in_axis > 0) {
      int shift =
          63 - CountLeadingZeros(static_cast<uint64_t>(num_elements_in_axis));
      shift = std::min(shift, 32);
      shift = std::min(shift, 31 + op_data.shift);
      xt_data->updated_multiplier = static_cast<int32_t>(
          (static_cast<int64_t>(op_data.multiplier) << shift) /
          num_elements_in_axis);
      xt_data->updated_shift = op_data.shift - shift;

      // Guard NNLib parameter bounds and the rare case where updated_multiplier
      // == 0x40000000 && updated_shift == 1 with non-zero matching zero points
      // across >1 reduced elements (where NNLib's same_quant shortcut omits
      // zero-point adjustment).
      const bool valid_nnlib_quant =
          xt_data->updated_multiplier >= 0 && xt_data->updated_shift >= -31 &&
          xt_data->updated_shift <= 31 &&
          !(num_elements_in_axis > 1 && op_data.input_zp != 0 &&
            op_data.input_zp == op_data.output_zp &&
            xt_data->updated_multiplier == 0x40000000 &&
            xt_data->updated_shift == 1);

      if (valid_nnlib_quant) {
        const int inp_precision =
            (input->type == kAnetRuntimeInt16) ? PREC_ASYM16S : PREC_ASYM8S;
        const int required_scratch = xa_nn_reduce_getsize_nhwc(
            inp_precision, input->dims->data, input->dims->size,
            xt_data->resolved_axis, xt_data->num_resolved_axis, REDUCE_MEAN);
        if (required_scratch <= 0) {
          MicroPrintf("reduce_mean_4D: xa_nn_reduce_getsize_nhwc failed");
          status = kAnetRuntimeError;
        } else {
          status = context->RequestScratchBufferInArena(
              context, required_scratch, &xt_data->scratch_tensor_index);
          if (status == kAnetRuntimeOk) {
            xt_data->is_hifi_supported = true;
          }
        }
      }
    }
  }

  micro_context->DeallocateTempAnetRuntimeTensor(input);
  micro_context->DeallocateTempAnetRuntimeTensor(output);
  micro_context->DeallocateTempAnetRuntimeTensor(axis);
  return status;
}

AnetRuntimeStatus ReduceEvalMeanHifi(AnetRuntimeContext* context, AnetRuntimeNode* node,
                                const XtensaReduceOpData& data) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kReduceInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kReduceOutputTensor);

  void* p_scratch =
      context->GetScratchBuffer(context, data.scratch_tensor_index);
  if (p_scratch == nullptr) {
    return kAnetRuntimeError;
  }

  const int scalar_out_dims[1] = {1};
  const int num_out_dims = (output->dims->size == 0) ? 1 : output->dims->size;
  const int* out_dims_ptr =
      (output->dims->size == 0) ? scalar_out_dims : output->dims->data;
  const OpDataReduce& op_data = data.reference_op_data;

  int err = 0;
  if (input->type == kAnetRuntimeInt8) {
    err = xa_nn_reduce_mean_4D_asym8s_asym8s(
        anet_runtime::micro::GetTensorData<int8_t>(output), out_dims_ptr,
        anet_runtime::micro::GetTensorData<int8_t>(input), input->dims->data,
        data.resolved_axis, num_out_dims, input->dims->size,
        data.num_resolved_axis, op_data.input_zp, data.updated_multiplier,
        data.updated_shift, op_data.output_zp, p_scratch);
  } else if (input->type == kAnetRuntimeInt16) {
    err = xa_nn_reduce_mean_4D_asym16s_asym16s(
        anet_runtime::micro::GetTensorData<int16_t>(output), out_dims_ptr,
        anet_runtime::micro::GetTensorData<int16_t>(input), input->dims->data,
        data.resolved_axis, num_out_dims, input->dims->size,
        data.num_resolved_axis, op_data.input_zp, data.updated_multiplier,
        data.updated_shift, op_data.output_zp, p_scratch);
  } else {
    return kAnetRuntimeError;
  }

  if (err != 0) {
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

AnetRuntimeStatus ReduceEvalMaxHifi(AnetRuntimeContext* context, AnetRuntimeNode* node,
                               const XtensaReduceOpData& data) {
  const AnetRuntimeEvalTensor* input =
      anet_runtime::micro::GetEvalInput(context, node, kReduceInputTensor);
  AnetRuntimeEvalTensor* output =
      anet_runtime::micro::GetEvalOutput(context, node, kReduceOutputTensor);

  void* p_scratch =
      context->GetScratchBuffer(context, data.scratch_tensor_index);
  if (p_scratch == nullptr) {
    return kAnetRuntimeError;
  }

  const int scalar_out_dims[1] = {1};
  const int num_out_dims = (output->dims->size == 0) ? 1 : output->dims->size;
  const int* out_dims_ptr =
      (output->dims->size == 0) ? scalar_out_dims : output->dims->data;

  int err = xa_nn_reduce_max_4D_asym8s_asym8s(
      anet_runtime::micro::GetTensorData<int8_t>(output), out_dims_ptr,
      anet_runtime::micro::GetTensorData<int8_t>(input), input->dims->data,
      data.resolved_axis, num_out_dims, input->dims->size,
      data.num_resolved_axis, p_scratch);
  if (err != 0) {
    return kAnetRuntimeError;
  }
  return kAnetRuntimeOk;
}

}  // namespace micro
}  // namespace anet_runtime

#endif  // defined(HIFI4) || defined(HIFI5) || defined(HIFI_IQ)
